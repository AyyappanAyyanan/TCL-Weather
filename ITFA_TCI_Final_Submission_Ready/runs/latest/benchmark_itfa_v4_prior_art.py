import os, json, time, math, random, psutil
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

def make_regime_switching_multichannel_data(seq_len=32, n_channels=12, n_classes=10, n_samples=1000):
    """
    Non-saturated 10-class multi-channel regime-switching benchmark (sigma=0.42):
    - Early context window (t=2..6) encodes which sensor pair (a, b) is active.
    - Mid-sequence regime switch (t=16) flips the cross-channel phase coupling rule.
    - High distractor harmonics + Gaussian sensor noise (sigma=0.42) prevent saturation
      and test whether per-token causal feature routing beats global pooled channel attention (XCiT/Restormer).
    """
    t = torch.linspace(0, 6 * math.pi, seq_len)
    labels = torch.randint(0, n_classes, (n_samples,))
    X = 0.42 * torch.randn(n_samples, seq_len, n_channels)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (0, 6), (2, 8), (4, 10), (1, 11)]

    for i in range(n_samples):
        cls = labels[i].item()
        ch_a, ch_b = pairs[cls]
        sign = 1.0 if cls % 2 == 0 else -1.0

        for c in range(n_channels):
            ph_bg = torch.rand(1).item() * 2 * math.pi
            X[i, :, c] += 0.60 * torch.sin((1.3 + 0.35 * (c % 5)) * t + ph_bg)

        # Context cue at t=2..6
        X[i, 2:7, ch_a] += 1.25
        X[i, 2:7, ch_b] -= 1.25

        # Coupled signal at t=17..31
        ph = torch.rand(1).item() * 2 * math.pi
        carrier = torch.sin(2.4 * t[17:] + ph)
        quad = torch.cos(2.4 * t[17:] + ph)
        X[i, 17:, ch_a] += 1.05 * carrier
        X[i, 17:, ch_b] += sign * 1.05 * quad

    n_tr = int(0.8 * n_samples)
    return X[:n_tr], labels[:n_tr], X[n_tr:], labels[n_tr:]

class CausalTokenAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.out(y)

class ITFATCIv4Branch(nn.Module):
    """
    Implements Measures 1-3:
    - Measure 1: Semantic Slot Grouping (G=8, O(N*G^2) complexity)
    - Measure 2: Multiplicative Q/K Context Gating + L2-Normalized Cosine Attention + Learnable Temp
    - Measure 3: Orthogonal Slot Projection + Zero-Initialized ReZero Context-SwiGLU Fusion
    """
    def __init__(self, d_model: int, n_groups: int = 8, slot_dim: int = 16, n_fheads: int = 2, use_context: bool = True):
        super().__init__()
        self.n_groups = n_groups
        self.slot_dim = slot_dim
        self.n_fheads = n_fheads
        self.fhead_dim = slot_dim // n_fheads
        self.g_size = d_model // n_groups
        self.use_context = use_context

        self.slot_in = nn.Linear(self.g_size, slot_dim)
        nn.init.orthogonal_(self.slot_in.weight)
        self.slot_id = nn.Parameter(torch.randn(1, 1, n_groups, slot_dim) * 0.02)

        self.fq = nn.Linear(slot_dim, slot_dim)
        self.fk = nn.Linear(slot_dim, slot_dim)
        self.fv = nn.Linear(slot_dim, slot_dim)
        self.temp = nn.Parameter(torch.ones(1, 1, n_fheads, 1, 1) * 4.0)
        self.slot_out = nn.Linear(slot_dim, self.g_size)

        if use_context:
            self.ctx_q = nn.Linear(d_model, slot_dim)
            self.ctx_k = nn.Linear(d_model, slot_dim)
            self.ctx_gate = nn.Linear(d_model, d_model)
            self.lam = nn.Parameter(torch.tensor(0.75))

        self.rezero_alpha = nn.Parameter(torch.zeros(d_model))
        self.last_attn = None

    def forward(self, x_norm, c):
        B, N, D = x_norm.shape
        xg = x_norm.view(B, N, self.n_groups, self.g_size)
        z = self.slot_in(xg) + self.slot_id
        q, k, v = self.fq(z), self.fk(z), self.fv(z)

        if self.use_context:
            gq = 1.0 + self.lam * torch.tanh(self.ctx_q(c)).unsqueeze(2)
            gk = 1.0 + self.lam * torch.tanh(self.ctx_k(c)).unsqueeze(2)
            q, k = q * gq, k * gk

        q = F.normalize(q.view(B, N, self.n_groups, self.n_fheads, self.fhead_dim).permute(0, 1, 3, 2, 4), dim=-1)
        k = F.normalize(k.view(B, N, self.n_groups, self.n_fheads, self.fhead_dim).permute(0, 1, 3, 2, 4), dim=-1)
        v = v.view(B, N, self.n_groups, self.n_fheads, self.fhead_dim).permute(0, 1, 3, 2, 4)

        att = F.softmax(self.temp * (q @ k.transpose(-2, -1)), dim=-1)
        self.last_attn = att.detach()
        y = (att @ v).permute(0, 1, 3, 2, 4).contiguous().view(B, N, self.n_groups, self.slot_dim)
        y = self.slot_out(y).reshape(B, N, D)

        if self.use_context:
            y = F.silu(self.ctx_gate(c)) * y
        return self.rezero_alpha * y

class GlobalPooledChannelAttn(nn.Module):
    """
    Model G: XCiT / Restormer MDTA-style Transposed Channel Attention.
    Computes a single sequence-pooled GxG channel covariance map shared across all tokens.
    """
    def __init__(self, d_model: int, n_groups: int = 8):
        super().__init__()
        self.n_groups = n_groups
        self.g_size = d_model // n_groups
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.temp = nn.Parameter(torch.tensor(4.0))
        self.proj = nn.Linear(d_model, d_model)
        self.alpha = nn.Parameter(torch.zeros(d_model))

    def forward(self, x_norm):
        B, N, D = x_norm.shape
        q, k, v = self.qkv(x_norm).chunk(3, dim=-1)
        # Pool covariance across sequence length N (global channel map)
        qg = F.normalize(q.view(B, N, self.n_groups, self.g_size).permute(0, 2, 1, 3).reshape(B, self.n_groups, N * self.g_size), dim=-1)
        kg = F.normalize(k.view(B, N, self.n_groups, self.g_size).permute(0, 2, 1, 3).reshape(B, self.n_groups, N * self.g_size), dim=-1)
        vg = v.view(B, N, self.n_groups, self.g_size).permute(0, 2, 1, 3).reshape(B, self.n_groups, N * self.g_size)
        att = F.softmax(self.temp * (qg @ kg.transpose(-2, -1)), dim=-1)  # (B, G, G) shared across all N tokens
        out = (att @ vg).view(B, self.n_groups, N, self.g_size).permute(0, 2, 1, 3).contiguous().view(B, N, D)
        return self.alpha * self.proj(out)

class FiLMBranch(nn.Module):
    """Model D: Diagonal affine modulation (Perez et al., AAAI 2018)."""
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 2 * d_model)
        self.alpha = nn.Parameter(torch.zeros(d_model))

    def forward(self, x_norm, c):
        gamma, beta = self.proj(c).chunk(2, dim=-1)
        return self.alpha * (torch.tanh(gamma) * x_norm + beta)

class UnifiedBlock(nn.Module):
    def __init__(self, variant: str, d_model: int = 128):
        super().__init__()
        self.variant = variant
        self.ln1 = nn.LayerNorm(d_model)
        self.tok_attn = CausalTokenAttention(d_model, n_heads=4)
        self.ln_feat = nn.LayerNorm(d_model)

        if variant in ("B", "C"):
            self.feat = ITFATCIv4Branch(d_model, n_groups=8, slot_dim=16, n_fheads=2, use_context=(variant == "C"))
        elif variant == "D":
            self.feat = FiLMBranch(d_model)
        elif variant == "G":
            self.feat = GlobalPooledChannelAttn(d_model, n_groups=8)

        # Iso-parameter SwiGLU FFN for Model E vs standard GELU FFN
        self.ln2 = nn.LayerNorm(d_model)
        if variant == "E":
            h_dim = int(d_model * 3.15)  # 3 linear layers -> matched parameter count
            self.w1 = nn.Linear(d_model, h_dim)
            self.w2 = nn.Linear(d_model, h_dim)
            self.w3 = nn.Linear(h_dim, d_model)
        else:
            h_dim = d_model * 4
            self.ffn = nn.Sequential(nn.Linear(d_model, h_dim), nn.GELU(), nn.Linear(h_dim, d_model))

    def forward(self, x):
        c = x + self.tok_attn(self.ln1(x))
        if self.variant in ("B", "C", "D"):
            c = c + self.feat(self.ln_feat(c), c)
        elif self.variant == "G":
            c = c + self.feat(self.ln_feat(c))

        h2 = self.ln2(c)
        if self.variant == "E":
            out = c + self.w3(F.silu(self.w1(h2)) * self.w2(h2))
        else:
            out = c + self.ffn(h2)
        return out

class PriorArtBenchmarkModel(nn.Module):
    def __init__(self, variant: str, in_channels: int = 12, d_model: int = 128, n_layers: int = 2, n_classes: int = 10):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.blocks = nn.ModuleList([UnifiedBlock(variant, d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        B, N, _ = x.shape
        h = self.in_proj(x) + self.pos_emb[:, :N, :]
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h)[:, -1, :])

def run_v4():
    variants = ["A", "B", "D", "G", "E", "C"]
    seeds = list(range(42, 52))  # 10 random seeds for higher statistical power
    results = {v: {"loss": [], "acc": [], "ms": [], "params": 0} for v in variants}
    attn_export = {}

    for seed in seeds:
        set_seed(seed)
        Xtr, Ytr, Xte, Yte = make_regime_switching_multichannel_data()
        for v in variants:
            set_seed(seed)
            m = PriorArtBenchmarkModel(v, in_channels=12, d_model=128, n_layers=2, n_classes=10)
            results[v]["params"] = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)

            t0 = time.perf_counter()
            for _ in range(45):
                m.train(); opt.zero_grad()
                F.cross_entropy(m(Xtr), Ytr).backward()
                opt.step()
                sched.step()
            ms_ep = (time.perf_counter() - t0) * 1000.0 / 45.0

            m.eval()
            with torch.no_grad():
                logits = m(Xte)
                results[v]["loss"].append(F.cross_entropy(logits, Yte).item())
                results[v]["acc"].append((logits.argmax(dim=-1) == Yte).float().mean().item())
                results[v]["ms"].append(ms_ep)

                # Verify invariants and export attention matrix shift on seed 42
                if v == "C" and seed == 42:
                    Xp = Xte[:1].clone()
                    Xp[0, 16, 0] += 2.0
                    # Check that token representation before t=16 is strictly invariant
                    h_orig = m.in_proj(Xte[:1]) + m.pos_emb[:, :32, :]
                    h_pert = m.in_proj(Xp) + m.pos_emb[:, :32, :]
                    for blk in m.blocks:
                        h_orig = blk(h_orig)
                        h_pert = blk(h_pert)
                    leakage = torch.max(torch.abs(h_orig[:, :16, :] - h_pert[:, :16, :])).item()
                    att_map = m.blocks[-1].feat.last_attn[0, :, 0]  # (N=32, G=8, G=8) head 0
                    div_pre_post = torch.norm(att_map[1] - att_map[22]).item()
                    attn_export = {
                        "causality_leakage": leakage,
                        "attn_divergence_t1_vs_t22": div_pre_post,
                        "A_token_1_pre_cue": att_map[1].numpy().round(3).tolist(),
                        "A_token_22_post_cue": att_map[22].numpy().round(3).tolist()
                    }

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    print(f"\n=== INVARIANT VERIFICATION (ITFA-TCI v4, Seed 42) ===")
    print(f"Causality Leakage (t < 16): {attn_export['causality_leakage']:.2e} | Per-Token Divergence ||A_1 - A_22||_F: {attn_export['attn_divergence_t1_vs_t22']:.4f}")

    print(f"\n### ITFA-TCI v4 vs. Prior Art Baselines (L=2, d=128, 10 Seeds, Peak RSS={rss_mb:.1f} MB)")
    print("| Model | Architecture / Prior Art | Params | Test Loss (Mean ± Std) | Accuracy (Mean ± Std) | ms/ep | Raw p vs C | Holm p (m=5) |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    names = {
        "A": "Standard Causal Transformer",
        "B": "Context-Free Cosine-ITFA (lambda=0)",
        "D": "FiLM Context Modulation (Perez et al.)",
        "G": "Global Channel Attn (XCiT / Restormer)",
        "E": "Iso-Parameter SwiGLU FFN",
        "C": "ITFA-TCI v4 (Ours: Grouped + Cosine + ReZero)"
    }
    c_loss = np.array(results["C"]["loss"])
    raw_p = {}
    for v in ["A", "B", "D", "G", "E"]:
        _, p = stats.ttest_rel(np.array(results[v]["loss"]), c_loss)
        raw_p[v] = p
    ordered = sorted(raw_p.items(), key=lambda x: x[1])
    holm_p = {v: min(1.0, p * (len(ordered) - idx)) for idx, (v, p) in enumerate(ordered)}

    for v in variants:
        la = np.array(results[v]["loss"])
        aa = np.array(results[v]["acc"])
        ma = np.array(results[v]["ms"])
        pr = "ref" if v == "C" else f"{raw_p[v]:.4f}"
        ph = "ref" if v == "C" else f"{holm_p[v]:.4f}"
        print(f"| Model {v} | {names[v]} | {results[v]['params']} | {la.mean():.4f} ± {la.std(ddof=1):.4f} | {aa.mean()*100:.2f}% ± {aa.std(ddof=1)*100:.2f}% | {ma.mean():.1f} | {pr} | {ph} |")

    out_path = Path("/home/ayyappan-ayyanan/research_swarm/runs/latest/itfa_v4_attention_shift.json")
    out_path.write_text(json.dumps({"attn_shift": attn_export, "raw_p": raw_p, "holm_p": holm_p}, indent=2))
    print(f"\n[+] Saved mechanistic routing matrices & stats to {out_path}")

if __name__ == "__main__":
    run_v4()
