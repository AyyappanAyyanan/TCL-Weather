import os, time, math, random, json, psutil
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def make_forecasting_missing_sensor_data(seq_len=48, n_channels=12, horizon=4, n_samples=960, missing_rate=0.25):
    t = torch.linspace(0, 8 * math.pi, seq_len)
    X_clean = torch.zeros(n_samples, seq_len, n_channels)

    for i in range(n_samples):
        regime = i % 6
        a, b = (2 * regime) % n_channels, (2 * regime + 1) % n_channels
        sign = 1.0 if regime < 3 else -1.0
        f1 = 1.2 + 0.25 * regime
        f2 = 2.1 - 0.15 * regime
        p1, p2 = torch.rand(1).item() * 2 * math.pi, torch.rand(1).item() * 2 * math.pi

        for c in range(n_channels):
            X_clean[i, :, c] = 0.5 * torch.sin(f1 * t + p1 + 0.4 * c) + 0.3 * torch.cos(f2 * t + p2)

        coupling = torch.sin(f1 * t + p1) * torch.cos(f2 * t + p2)
        X_clean[i, :, a] += 0.9 * coupling
        X_clean[i, :, b] += sign * 0.9 * coupling

    noisy = X_clean + 0.30 * torch.randn_like(X_clean)
    keep_mask = (torch.rand(n_samples, seq_len - horizon, n_channels) > missing_rate).float()
    X_in = noisy[:, :-horizon, :] * keep_mask
    Y_target = X_clean[:, -horizon:, :]

    n_tr = int(0.8 * n_samples)
    return X_in[:n_tr], Y_target[:n_tr], X_in[n_tr:], Y_target[n_tr:]

class CausalTokenAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        return self.out((F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, N, D))

class ConfigurableITFA(nn.Module):
    def __init__(self, d_model: int, n_groups: int = 8, slot_dim: int = 16,
                 use_context: bool = True, use_warp: bool = True):
        super().__init__()
        self.n_groups = n_groups
        self.slot_dim = slot_dim
        self.g_size = d_model // n_groups
        self.use_context = use_context
        self.use_warp = use_warp

        self.slot_in = nn.Linear(self.g_size, slot_dim, bias=False)
        nn.init.orthogonal_(self.slot_in.weight)
        self.slot_id = nn.Parameter(torch.randn(1, 1, n_groups, slot_dim) * 0.02)
        self.fqkv = nn.Linear(slot_dim, 3 * slot_dim, bias=False)
        if use_context:
            self.ctx_fused = nn.Linear(d_model, 2 * slot_dim + d_model, bias=False)
        self.slot_out = nn.Linear(slot_dim, self.g_size, bias=False)
        self.alpha = nn.Parameter(torch.zeros(d_model))
        self.last_att = None
        self.intervention_mode = None

    @staticmethod
    def warp(u):
        return F.silu(u) + 0.25 * u

    def forward_slots(self, x_norm):
        B, N, D = x_norm.shape
        z = self.slot_in(x_norm.view(B, N, self.n_groups, self.g_size)) + self.slot_id
        return self.fqkv(z).chunk(3, dim=-1)

    def fuse(self, q, k, v, tok_ctx):
        B, N, D = tok_ctx.shape
        if self.use_context:
            gq, gk, gate = self.ctx_fused(tok_ctx).split([self.slot_dim, self.slot_dim, D], dim=-1)
            q_mod = q * (1.0 + torch.tanh(gq).unsqueeze(2))
            k_mod = k * (1.0 + torch.tanh(gk).unsqueeze(2))
        else:
            q_mod, k_mod = q, k

        if self.use_warp:
            qw, kw = self.warp(q_mod), self.warp(k_mod)
            att = (qw @ kw.transpose(-2, -1)) / math.sqrt(self.slot_dim * self.n_groups)
        else:
            att = F.softmax((q_mod @ k_mod.transpose(-2, -1)) / math.sqrt(self.slot_dim), dim=-1)

        if self.intervention_mode == "identity":
            eye = torch.eye(self.n_groups, device=att.device).view(1, 1, self.n_groups, self.n_groups)
            att = eye.expand_as(att)
        elif self.intervention_mode == "shuffle_tokens":
            perm = torch.roll(torch.arange(N, device=att.device), shifts=N // 2)
            att = att[:, perm, :, :]

        self.last_att = att.detach()
        y = self.slot_out(att @ v).reshape(B, N, D)
        if self.use_context:
            y = F.silu(gate) * y
        return self.alpha * y

class AblationBlock(nn.Module):
    def __init__(self, cfg: str, layer_idx: int, n_layers: int, d_model: int = 128):
        super().__init__()
        self.cfg = cfg
        self.ln1 = nn.LayerNorm(d_model)
        self.tok_attn = CausalTokenAttention(d_model, n_heads=4)

        use_itfa = False
        if cfg in ("v5-Full", "Abl-NoCtx", "Abl-Seq", "Abl-Softmax"):
            use_itfa = layer_idx in (0, n_layers - 1)
        elif cfg == "Abl-AllLayers":
            use_itfa = True

        self.use_itfa = use_itfa
        if use_itfa:
            self.feat = ConfigurableITFA(
                d_model, n_groups=8, slot_dim=16,
                use_context=(cfg != "Abl-NoCtx"),
                use_warp=(cfg != "Abl-Softmax")
            )

        self.ln2 = nn.LayerNorm(d_model)
        if cfg == "Base-StdTrans":
            self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        else:
            h_dim = int(d_model * 2.55) if use_itfa else int(d_model * 2.85)
            self.w12 = nn.Linear(d_model, 2 * h_dim, bias=False)
            self.w3 = nn.Linear(h_dim, d_model, bias=False)

    def forward(self, x):
        xn = self.ln1(x)
        tok_out = self.tok_attn(xn)
        if self.use_itfa:
            if self.cfg == "Abl-Seq":
                c_mid = x + tok_out
                q, k, v = self.feat.forward_slots(self.ln1(c_mid))
                c = c_mid + self.feat.fuse(q, k, v, tok_out)
            else:
                q, k, v = self.feat.forward_slots(xn)
                c = x + tok_out + self.feat.fuse(q, k, v, tok_out)
        else:
            c = x + tok_out

        h2 = self.ln2(c)
        if self.cfg == "Base-StdTrans":
            return c + self.ffn(h2)
        g, u = self.w12(h2).chunk(2, dim=-1)
        return c + self.w3(F.silu(g) * u)

class ForecasterModel(nn.Module):
    def __init__(self, cfg: str, in_channels: int = 12, d_model: int = 128, n_layers: int = 3, horizon: int = 4):
        super().__init__()
        self.horizon = horizon
        self.in_channels = in_channels
        self.in_proj = nn.Linear(in_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.blocks = nn.ModuleList([AblationBlock(cfg, i, n_layers, d_model) for i in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon * in_channels)

    def forward(self, x):
        B, N, _ = x.shape
        h = self.in_proj(x) + self.pos_emb[:, :N, :]
        for blk in self.blocks:
            h = blk(h)
        out = self.head(self.ln_f(h)[:, -1, :])
        return out.view(B, self.horizon, self.in_channels)

def run_p1_p4():
    configs = ["Base-StdTrans", "Base-SwiGLU", "Abl-NoCtx", "Abl-Seq", "Abl-Softmax", "Abl-AllLayers", "v5-Full"]
    seeds = [42, 43, 44, 45, 46]
    res = {c: {"mse": [], "ms": [], "params": 0} for c in configs}
    interventions = {"normal": [], "identity_clamp": [], "token_shuffle": []}
    attn_stats = {}

    for seed in seeds:
        print(f"[*] Running Seed {seed}/46...", flush=True)
        set_seed(seed)
        Xtr, Ytr, Xte, Yte = make_forecasting_missing_sensor_data()
        for cfg in configs:
            set_seed(seed)
            m = ForecasterModel(cfg, in_channels=12, d_model=128, n_layers=3, horizon=4)
            res[cfg]["params"] = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

            t0 = time.perf_counter()
            for _ in range(35):
                m.train()
                perm = torch.randperm(Xtr.size(0))
                for s in range(0, Xtr.size(0), 192):
                    idx = perm[s:s+192]
                    opt.zero_grad()
                    F.mse_loss(m(Xtr[idx]), Ytr[idx]).backward()
                    opt.step()
                sched.step()
            ms_ep = (time.perf_counter() - t0) * 1000.0 / 35.0

            m.eval()
            with torch.no_grad():
                pred = m(Xte)
                mse = F.mse_loss(pred, Yte).item()
                res[cfg]["mse"].append(mse)
                res[cfg]["ms"].append(ms_ep)

                if cfg == "v5-Full":
                    interventions["normal"].append(mse)
                    att_map = m.blocks[-1].feat.last_att[0]
                    if seed == 42:
                        attn_stats = {
                            "div_t2_vs_t40": torch.norm(att_map[2] - att_map[40]).item(),
                            "A_t2": att_map[2].numpy().round(3).tolist(),
                            "A_t40": att_map[40].numpy().round(3).tolist(),
                        }
                    for mode, key in [("identity", "identity_clamp"), ("shuffle_tokens", "token_shuffle")]:
                        for blk in m.blocks:
                            if blk.use_itfa:
                                blk.feat.intervention_mode = mode
                        interventions[key].append(F.mse_loss(m(Xte), Yte).item())
                        for blk in m.blocks:
                            if blk.use_itfa:
                                blk.feat.intervention_mode = None

    rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    print(f"\n### Priority 1: Component-Wise Ablation on Multivariate Missing-Sensor Forecasting (L=3, d=128, 5 Seeds, Peak RSS={rss:.1f} MB)")
    print("| Variant | Removed / Changed Component | Params | Forecast MSE (Mean ± Std) | ms/ep | Delta MSE vs v5-Full | Holm p vs v5-Full |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    full_mse = np.array(res["v5-Full"]["mse"])
    raw_p = {c: stats.ttest_rel(np.array(res[c]["mse"]), full_mse)[1] for c in configs if c != "v5-Full"}
    ordered = sorted(raw_p.items(), key=lambda x: x[1])
    holm_p = {c: min(1.0, p * (len(ordered) - i)) for i, (c, p) in enumerate(ordered)}

    desc = {
        "Base-StdTrans": "Standard GELU Transformer Baseline",
        "Base-SwiGLU": "Iso-Parameter SwiGLU Baseline",
        "Abl-NoCtx": "Ablate Context Gate (lambda=0)",
        "Abl-Seq": "Ablate Parallelism (Sequential Order)",
        "Abl-Softmax": "Ablate Signed Warp (Softmax Attn)",
        "Abl-AllLayers": "Ablate Boundary Placement (All 3 Layers)",
        "v5-Full": "Complete v5 Architecture (Reference)"
    }
    for c in configs:
        arr = np.array(res[c]["mse"])
        ms = np.array(res[c]["ms"]).mean()
        delta = arr.mean() - full_mse.mean()
        hp = "ref" if c == "v5-Full" else f"{holm_p[c]:.4f}"
        print(f"| {c} | {desc[c]} | {res[c]['params']:,} | {arr.mean():.4f} ± {arr.std(ddof=1):.4f} | {ms:.1f} | {delta:+.4f} | {hp} |")

    print("\n### Priority 4: Controlled Routing Interventions on v5-Full (5 Seeds)")
    norm_arr = np.array(interventions["normal"])
    for key, label in [("normal", "Unperturbed Learned Routing A_t^f"),
                       ("identity_clamp", "Intervention 1: Identity Clamp (A_t^f = I, zero cross-slot mixing)"),
                       ("token_shuffle", "Intervention 2: Temporal Shuffle (swap A_t^f across tokens)")]:
        arr = np.array(interventions[key])
        p_val = 1.0 if key == "normal" else stats.ttest_rel(arr, norm_arr)[1]
        print(f"- {label}: MSE = {arr.mean():.4f} ± {arr.std(ddof=1):.4f} (Delta = {arr.mean()-norm_arr.mean():+.4f}, paired p = {p_val:.4f})")
    print(f"- Token Routing Divergence ||A_2^f - A_40^f||_F (Seed 42): {attn_stats['div_t2_vs_t40']:.4f}")

    Path("/home/ayyappan-ayyanan/research_swarm/runs/latest/p1_p4_results.json").write_text(
        json.dumps({"attn_stats": attn_stats, "interventions": {k: [round(x, 5) for x in v] for k, v in interventions.items()}}, indent=2)
    )

if __name__ == "__main__":
    run_p1_p4()
