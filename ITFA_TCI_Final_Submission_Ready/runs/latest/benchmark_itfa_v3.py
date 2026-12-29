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

def make_hard_relational_telemetry(seq_len=32, n_channels=12, n_classes=8, n_samples=960):
    """
    Challenging non-saturated benchmark (8 classes, 12 channels, heavy noise sigma=0.45):
    An early context cue (t in 0..7) selects which pair of physical channels (a, b)
    carries the true phase-coupled bilinear signature in the later window (t in 16..31),
    while distractor channels carry high-amplitude false harmonics.
    """
    t = torch.linspace(0, 6 * math.pi, seq_len)
    labels = torch.randint(0, n_classes, (n_samples,))
    X = 0.45 * torch.randn(n_samples, seq_len, n_channels)

    # Channel pairs controlled by context cue
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (0, 6), (3, 9)]

    for i in range(n_samples):
        cls = labels[i].item()
        pair_idx = cls % len(pairs)
        ch_a, ch_b = pairs[pair_idx]
        polarity = 1.0 if cls < 4 else -1.0

        # Background distractors across all channels
        for c in range(n_channels):
            ph_d = torch.rand(1).item() * 2 * math.pi
            X[i, :, c] += 0.65 * torch.sin((1.5 + 0.3 * (c % 4)) * t + ph_d)

        # Early context cue (t = 2..6) encoding which channel pair is active
        cue_vec = torch.zeros(n_channels)
        cue_vec[ch_a] = 1.2
        cue_vec[ch_b] = -1.2
        X[i, 2:7, :] += cue_vec.unsqueeze(0)

        # Late coupled signal (t = 18..31) on the selected pair only
        ph = torch.rand(1).item() * 2 * math.pi
        sig = torch.sin(2.5 * t[18:] + ph)
        X[i, 18:, ch_a] += 1.1 * sig
        X[i, 18:, ch_b] += polarity * 1.1 * torch.cos(2.5 * t[18:] + ph)

    n_tr = int(0.8 * n_samples)
    return X[:n_tr], labels[:n_tr], X[n_tr:], labels[n_tr:]

class CausalSelfAttention(nn.Module):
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

class MultiHeadCosineITFATCI(nn.Module):
    """
    Upgraded v3 Intra-Token Feature Attention:
    - Grouped semantic feature slots (G=12)
    - Multi-head cosine-normalized Q/K with learnable temperature (XCiT-inspired per-token)
    - Multiplicative causal context gating + Context-SwiGLU ReZero fusion
    """
    def __init__(self, d_model: int, n_groups: int = 12, slot_dim: int = 16, n_fheads: int = 2, use_context: bool = True):
        super().__init__()
        self.n_groups = n_groups
        self.slot_dim = slot_dim
        self.n_fheads = n_fheads
        self.fhead_dim = slot_dim // n_fheads
        self.g_size = d_model // n_groups
        self.use_context = use_context

        self.slot_in = nn.Linear(self.g_size, slot_dim)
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

    def forward(self, x, c):
        B, N, D = x.shape
        xg = x.view(B, N, self.n_groups, self.g_size)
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
        y = (att @ v).permute(0, 1, 3, 2, 4).contiguous().view(B, N, self.n_groups, self.slot_dim)
        y = self.slot_out(y).reshape(B, N, D)

        if self.use_context:
            y = F.silu(self.ctx_gate(c)) * y
        return self.rezero_alpha * y

class FiLMBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 2 * d_model)
        self.alpha = nn.Parameter(torch.zeros(d_model))

    def forward(self, x, c):
        gamma, beta = self.proj(c).chunk(2, dim=-1)
        return self.alpha * (torch.tanh(gamma) * x + beta)

class DeepBlock(nn.Module):
    def __init__(self, variant: str, d_model: int):
        super().__init__()
        self.variant = variant
        self.ln1 = nn.LayerNorm(d_model)
        self.tok_attn = CausalSelfAttention(d_model, n_heads=4)

        if variant in ("B", "C"):
            self.feat_branch = MultiHeadCosineITFATCI(
                d_model, n_groups=12, slot_dim=16, n_fheads=2, use_context=(variant == "C")
            )
        elif variant == "D":
            self.feat_branch = FiLMBlock(d_model)

        ffn_mult = 4.6 if variant == "E" else 4.0
        h_dim = int(d_model * ffn_mult)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, h_dim), nn.GELU(), nn.Linear(h_dim, d_model))

    def forward(self, x):
        h_norm = self.ln1(x)
        c = x + self.tok_attn(h_norm)
        if self.variant in ("B", "C", "D"):
            c = c + self.feat_branch(self.ln1(c), c)
        out = c + self.ffn(self.ln2(c))
        return out

class DeepRelationalModel(nn.Module):
    def __init__(self, variant: str, in_channels: int = 12, d_model: int = 120, n_layers: int = 2, n_classes: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.blocks = nn.ModuleList([DeepBlock(variant, d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        B, N, _ = x.shape
        h = self.in_proj(x) + self.pos_emb[:, :N, :]
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        return self.head(h[:, -1, :])

def run_v3():
    variants = ["A", "B", "D", "E", "C"]
    seeds = [42, 43, 44, 45, 46, 47, 48]
    res = {v: {"loss": [], "acc": [], "params": 0} for v in variants}

    for seed in seeds:
        set_seed(seed)
        Xtr, Ytr, Xte, Yte = make_hard_relational_telemetry()
        for v in variants:
            set_seed(seed)
            m = DeepRelationalModel(v, in_channels=12, d_model=120, n_layers=2, n_classes=8)
            res[v]["params"] = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)

            for _ in range(45):
                m.train(); opt.zero_grad()
                F.cross_entropy(m(Xtr), Ytr).backward()
                opt.step()
                sched.step()

            m.eval()
            with torch.no_grad():
                logits = m(Xte)
                res[v]["loss"].append(F.cross_entropy(logits, Yte).item())
                res[v]["acc"].append((logits.argmax(dim=-1) == Yte).float().mean().item())

    rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    print(f"\n### v3 Multi-Layer Relational Telemetry Benchmark (L=2, d=120, 7 Seeds, Peak RSS={rss:.1f} MB)")
    print("| Model | Architecture | Params | Test Loss (Mean ± Std) | Accuracy (Mean ± Std) | Raw p vs C | Holm p (m=4) |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    names = {
        "A": "Standard Causal Transformer",
        "B": "Context-Free Cosine-ITFA",
        "D": "FiLM Context Modulation",
        "E": "Iso-Parameter FFN Baseline",
        "C": "ITFA-TCI v3 (Cosine + Ctx-SwiGLU)"
    }
    c_loss = np.array(res["C"]["loss"])
    pvals = {}
    for v in ["A", "B", "D", "E"]:
        _, p = stats.ttest_rel(np.array(res[v]["loss"]), c_loss)
        pvals[v] = p
    ordered = sorted(pvals.items(), key=lambda x: x[1])
    holm = {v: min(1.0, p * (len(ordered) - idx)) for idx, (v, p) in enumerate(ordered)}

    for v in ["A", "B", "D", "E", "C"]:
        la = np.array(res[v]["loss"])
        aa = np.array(res[v]["acc"])
        pr = "ref" if v == "C" else f"{pvals[v]:.4f}"
        ph = "ref" if v == "C" else f"{holm[v]:.4f}"
        print(f"| Model {v} | {names[v]} | {res[v]['params']} | {la.mean():.4f} ± {la.std(ddof=1):.4f} | {aa.mean()*100:.2f}% ± {aa.std(ddof=1)*100:.2f}% | {pr} | {ph} |")

if __name__ == "__main__":
    run_v3()
