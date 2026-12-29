import os, time, math, random, psutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def make_inhibitory_multihop_data(seq_len=32, n_channels=12, n_classes=12, n_samples=1200):
    """
    Harder 12-class benchmark with inhibitory (signed) cross-channel interference:
    - Early cue (t=1..5) selects active channel pair (a, b) AND inhibitory distractor channel c.
    - Late window (t=16..31) encodes signed phase difference across (a, b) masked by distractor c.
    """
    t = torch.linspace(0, 6 * math.pi, seq_len)
    labels = torch.randint(0, n_classes, (n_samples,))
    X = 0.50 * torch.randn(n_samples, seq_len, n_channels)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11),
             (0, 6), (1, 7), (2, 8), (3, 9), (4, 10), (5, 11)]

    for i in range(n_samples):
        cls = labels[i].item()
        ch_a, ch_b = pairs[cls]
        ch_dist = (ch_b + 2) % n_channels
        sign = 1.0 if cls < 6 else -1.0

        for c in range(n_channels):
            ph_bg = torch.rand(1).item() * 2 * math.pi
            X[i, :, c] += 0.65 * torch.sin((1.2 + 0.4 * (c % 5)) * t + ph_bg)

        # Context cue at t=1..5
        X[i, 1:6, ch_a] += 1.3
        X[i, 1:6, ch_b] -= 1.3
        X[i, 1:6, ch_dist] += 0.9

        # Coupled signal at t=16..31 + correlated distractor
        ph = torch.rand(1).item() * 2 * math.pi
        carrier = torch.sin(2.5 * t[16:] + ph)
        quad = torch.cos(2.5 * t[16:] + ph)
        X[i, 16:, ch_a] += 1.0 * carrier
        X[i, 16:, ch_b] += sign * 1.0 * quad
        X[i, 16:, ch_dist] += 0.9 * carrier

    n_tr = int(0.8 * n_samples)
    return X[:n_tr], labels[:n_tr], X[n_tr:], labels[n_tr:]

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

class ParallelWarpedITFA(nn.Module):
    """
    v5 Fast Parallel & Signed-Warped Intra-Token Feature Attention:
    - Fused single-matmul QKV & Context projections (eliminates sequential launch overhead)
    - Signed SiLU-Linear kernel warp (supports inhibitory negative routing, zero softmax bottleneck)
    - Runs in parallel alongside CausalTokenAttention
    """
    def __init__(self, d_model: int, n_groups: int = 8, slot_dim: int = 16):
        super().__init__()
        self.n_groups = n_groups
        self.slot_dim = slot_dim
        self.g_size = d_model // n_groups

        self.slot_in = nn.Linear(self.g_size, slot_dim, bias=False)
        nn.init.orthogonal_(self.slot_in.weight)
        self.slot_id = nn.Parameter(torch.randn(1, 1, n_groups, slot_dim) * 0.02)

        # Fused QKV projection + fused context modulation projection
        self.fqkv = nn.Linear(slot_dim, 3 * slot_dim, bias=False)
        self.ctx_fused = nn.Linear(d_model, 2 * slot_dim + d_model, bias=False)
        self.slot_out = nn.Linear(slot_dim, self.g_size, bias=False)
        self.alpha = nn.Parameter(torch.zeros(d_model))

    @staticmethod
    def warp(u):
        # Signed smooth polynomial-like warp preserving high-frequency & negative phase couplings
        return F.silu(u) + 0.25 * u

    def forward_slots(self, x_norm):
        B, N, D = x_norm.shape
        z = self.slot_in(x_norm.view(B, N, self.n_groups, self.g_size)) + self.slot_id
        return self.fqkv(z).chunk(3, dim=-1)

    def fuse_with_context(self, q, k, v, tok_ctx):
        B, N, D = tok_ctx.shape
        gq, gk, gate = self.ctx_fused(tok_ctx).split([self.slot_dim, self.slot_dim, D], dim=-1)
        qw = self.warp(q * (1.0 + torch.tanh(gq).unsqueeze(2)))
        kw = self.warp(k * (1.0 + torch.tanh(gk).unsqueeze(2)))
        # Signed normalized feature interaction matrix (no softmax low-pass smoothing)
        att = (qw @ kw.transpose(-2, -1)) / math.sqrt(self.slot_dim * self.n_groups)
        y = self.slot_out(att @ v).reshape(B, N, D)
        return self.alpha * (F.silu(gate) * y)

class FastHybridBlock(nn.Module):
    def __init__(self, variant: str, d_model: int = 128, use_itfa: bool = True):
        super().__init__()
        self.variant = variant
        self.use_itfa = use_itfa
        self.ln1 = nn.LayerNorm(d_model)
        self.tok_attn = CausalTokenAttention(d_model, n_heads=4)

        if variant == "C" and use_itfa:
            self.feat = ParallelWarpedITFA(d_model, n_groups=8, slot_dim=16)

        self.ln2 = nn.LayerNorm(d_model)
        # Fused SwiGLU gate+up projection (w12) for fast single-matmul execution
        if variant == "E":
            h_dim = int(d_model * 2.85)
        elif variant == "C":
            h_dim = int(d_model * 2.60) if use_itfa else int(d_model * 2.85)
        else:
            h_dim = d_model * 4

        if variant in ("C", "E"):
            self.w12 = nn.Linear(d_model, 2 * h_dim, bias=False)
            self.w3 = nn.Linear(h_dim, d_model, bias=False)
        else:
            self.ffn = nn.Sequential(nn.Linear(d_model, h_dim), nn.GELU(), nn.Linear(h_dim, d_model))

    def forward(self, x):
        xn = self.ln1(x)
        tok_out = self.tok_attn(xn)
        if self.variant == "C" and self.use_itfa:
            # Parallel slot projection before context fusion
            q, k, v = self.feat.forward_slots(xn)
            c = x + tok_out + self.feat.fuse_with_context(q, k, v, tok_out)
        else:
            c = x + tok_out

        h2 = self.ln2(c)
        if self.variant in ("C", "E"):
            g, u = self.w12(h2).chunk(2, dim=-1)
            return c + self.w3(F.silu(g) * u)
        return c + self.ffn(h2)

class DeepModelV5(nn.Module):
    def __init__(self, variant: str, in_channels: int = 12, d_model: int = 128, n_layers: int = 3, n_classes: int = 12):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        # Hybrid interleaving: ITFA active on Layer 0 (grounding) & Layer 2 (routing)
        self.blocks = nn.ModuleList([
            FastHybridBlock(variant, d_model, use_itfa=(idx in (0, n_layers - 1)))
            for idx in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        B, N, _ = x.shape
        h = self.in_proj(x) + self.pos_emb[:, :N, :]
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h)[:, -1, :])

def run_v5():
    variants = ["A", "E", "C"]
    seeds = list(range(42, 49))  # 7 seeds with mini-batching (~3-4 min total)
    res = {v: {"loss": [], "acc": [], "ms": [], "params": 0} for v in variants}

    for seed in seeds:
        set_seed(seed)
        Xtr, Ytr, Xte, Yte = make_inhibitory_multihop_data()
        for v in variants:
            set_seed(seed)
            m = DeepModelV5(v, in_channels=12, d_model=128, n_layers=3, n_classes=12)
            res[v]["params"] = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

            t0 = time.perf_counter()
            for _ in range(35):
                m.train()
                perm = torch.randperm(Xtr.size(0))
                for start in range(0, Xtr.size(0), 192):
                    idx = perm[start:start + 192]
                    opt.zero_grad()
                    F.cross_entropy(m(Xtr[idx]), Ytr[idx]).backward()
                    opt.step()
                sched.step()
            ms_ep = (time.perf_counter() - t0) * 1000.0 / 35.0

            m.eval()
            with torch.no_grad():
                logits = m(Xte)
                res[v]["loss"].append(F.cross_entropy(logits, Yte).item())
                res[v]["acc"].append((logits.argmax(dim=-1) == Yte).float().mean().item())
                res[v]["ms"].append(ms_ep)

    rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    print(f"\n### v5 3-Layer Parallel-Warped Hybrid Benchmark (L=3, d=128, 7 Seeds, Peak RSS={rss:.1f} MB)")
    print("| Model | Architecture | Params | Test Loss (Mean ± Std) | Accuracy (Mean ± Std) | ms/ep | Holm p vs C |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    names = {
        "A": "Standard Causal Transformer (L=3)",
        "E": "Iso-Parameter SwiGLU Transformer (L=3)",
        "C": "ITFA-TCI v5 (Parallel + Signed Warp + Hybrid SwiGLU)"
    }
    c_loss = np.array(res["C"]["loss"])
    raw_p = {v: stats.ttest_rel(np.array(res[v]["loss"]), c_loss)[1] for v in ["A", "E"]}
    ordered = sorted(raw_p.items(), key=lambda x: x[1])
    holm_p = {v: min(1.0, p * (len(ordered) - i)) for i, (v, p) in enumerate(ordered)}

    for v in variants:
        la = np.array(res[v]["loss"])
        aa = np.array(res[v]["acc"])
        ma = np.array(res[v]["ms"])
        hp = "ref" if v == "C" else f"{holm_p[v]:.4f}"
        print(f"| Model {v} | {names[v]} | {res[v]['params']} | {la.mean():.4f} ± {la.std(ddof=1):.4f} | {aa.mean()*100:.2f}% ± {aa.std(ddof=1)*100:.2f}% | {ma.mean():.1f} | {hp} |")

if __name__ == "__main__":
    run_v5()
