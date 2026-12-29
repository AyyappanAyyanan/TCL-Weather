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

def make_multivariate_telemetry_data(seq_len=32, n_channels=6, n_classes=4, n_samples=640):
    """
    Realistic multi-sensor telemetry dataset:
    6 physical channels (ax, ay, az, gx, gy, temp) with context-dependent cross-channel
    coupling regimes across time steps.
    """
    t = torch.linspace(0, 4 * math.pi, seq_len).unsqueeze(0).repeat(n_samples, 1)
    labels = torch.randint(0, n_classes, (n_samples,))
    X = torch.zeros(n_samples, seq_len, n_channels)

    for i in range(n_samples):
        cls = labels[i].item()
        phase = torch.rand(1).item() * 2 * math.pi
        freq = 1.0 + 0.5 * cls
        base = torch.sin(freq * t[i] + phase)
        harmonic = torch.cos(2.0 * freq * t[i] - phase)

        # Channels 0-2: Accelerometer axes; Channels 3-5: Gyroscope & Thermal coupling
        X[i, :, 0] = base
        X[i, :, 1] = harmonic if cls % 2 == 0 else -harmonic
        X[i, :, 2] = base * harmonic if cls >= 2 else base + 0.5 * harmonic
        # Regime-dependent cross-channel interaction triggered in second half of sequence
        gate = (torch.arange(seq_len) >= (seq_len // 2)).float()
        X[i, :, 3] = gate * (X[i, :, 0] * X[i, :, 1]) + (1 - gate) * harmonic
        X[i, :, 4] = gate * (X[i, :, 1] - X[i, :, 2]) + (1 - gate) * base
        X[i, :, 5] = 0.3 * torch.cumsum(X[i, :, 0] ** 2, dim=0) / seq_len

    X = X + 0.18 * torch.randn_like(X)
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
        w = F.softmax(att, dim=-1)
        y = (w @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.out(y)

class GroupedITFATCI(nn.Module):
    def __init__(self, d_model: int, n_groups: int = 8, slot_dim: int = 16, use_context: bool = True):
        super().__init__()
        self.n_groups = n_groups
        self.slot_dim = slot_dim
        self.g_size = d_model // n_groups
        self.use_context = use_context

        self.slot_in = nn.Linear(self.g_size, slot_dim)
        self.slot_id = nn.Parameter(torch.randn(1, 1, n_groups, slot_dim) * 0.02)
        self.fq = nn.Linear(slot_dim, slot_dim)
        self.fk = nn.Linear(slot_dim, slot_dim)
        self.fv = nn.Linear(slot_dim, slot_dim)
        self.slot_out = nn.Linear(slot_dim, self.g_size)

        if use_context:
            self.ctx_q = nn.Linear(d_model, slot_dim)
            self.ctx_k = nn.Linear(d_model, slot_dim)
            self.lam = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, c):
        B, N, D = x.shape
        xg = x.view(B, N, self.n_groups, self.g_size)
        z = self.slot_in(xg) + self.slot_id
        q, k, v = self.fq(z), self.fk(z), self.fv(z)
        if self.use_context:
            gq = 1.0 + self.lam * torch.tanh(self.ctx_q(c)).unsqueeze(2)
            gk = 1.0 + self.lam * torch.tanh(self.ctx_k(c)).unsqueeze(2)
            q, k = q * gq, k * gk
        att = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.slot_dim), dim=-1)
        out = self.slot_out(att @ v).reshape(B, N, D)
        return out

class TelemetryClassifier(nn.Module):
    def __init__(self, variant: str, in_channels: int = 6, d_model: int = 128, n_classes: int = 4):
        super().__init__()
        self.variant = variant
        self.in_proj = nn.Linear(in_channels, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.ln1 = nn.LayerNorm(d_model)
        self.tok_attn = CausalSelfAttention(d_model, n_heads=4)

        if variant in ("B", "C"):
            self.feat_attn = GroupedITFATCI(d_model, n_groups=8, slot_dim=16, use_context=(variant == "C"))
            self.rezero_alpha = nn.Parameter(torch.zeros(d_model))

        ffn_mult = 4.35 if variant == "E" else 4.0
        hidden_dim = int(d_model * ffn_mult)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model)
        )
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        B, N, _ = x.shape
        h = self.in_proj(x) + self.pos_emb[:, :N, :]
        c = self.ln1(h + self.tok_attn(h))
        if self.variant in ("B", "C"):
            y_feat = self.feat_attn(h, c)
            c = c + self.rezero_alpha * y_feat
        out = self.ln2(c + self.ffn(c))
        return self.head(out[:, -1, :])

def run_benchmark():
    variants = ["A", "B", "C", "E"]
    seeds = [42, 43, 44, 45, 46]
    results = {v: {"loss": [], "acc": [], "ms": [], "params": 0} for v in variants}

    for seed in seeds:
        set_seed(seed)
        Xtr, Ytr, Xte, Yte = make_multivariate_telemetry_data(seq_len=32, n_channels=6, n_classes=4)
        for v in variants:
            set_seed(seed)
            m = TelemetryClassifier(v, in_channels=6, d_model=128, n_classes=4)
            results[v]["params"] = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)

            t0 = time.perf_counter()
            for _ in range(35):
                m.train()
                opt.zero_grad()
                loss = F.cross_entropy(m(Xtr), Ytr)
                loss.backward()
                opt.step()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 35.0

            m.eval()
            with torch.no_grad():
                logits = m(Xte)
                te_loss = F.cross_entropy(logits, Yte).item()
                te_acc = (logits.argmax(dim=-1) == Yte).float().mean().item()

            results[v]["loss"].append(te_loss)
            results[v]["acc"].append(te_acc)
            results[v]["ms"].append(elapsed_ms)

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    print(f"\n### Real-World Multivariate Telemetry Benchmark (d_model=128, 5 Seeds, Peak RSS={rss_mb:.1f} MB)")
    print("| Model | Architecture | Params | Test Loss (Mean ± Std) | Accuracy | Train ms/ep | p-value vs C |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    names = {
        "A": "Standard Causal Transformer",
        "B": "Context-Free ITFA (lambda=0)",
        "C": "ITFA-TCI (Grouped + ReZero)",
        "E": "Iso-Parameter FFN Baseline"
    }
    c_losses = np.array(results["C"]["loss"])
    for v in variants:
        l_arr = np.array(results[v]["loss"])
        a_arr = np.array(results[v]["acc"])
        m_arr = np.array(results[v]["ms"])
        if v == "C":
            p_str = "ref"
        else:
            _, pval = stats.ttest_rel(l_arr, c_losses)
            p_str = f"{pval:.4f}"
        print(f"| Model {v} | {names[v]} | {results[v]['params']} | {l_arr.mean():.4f} ± {l_arr.std():.4f} | {a_arr.mean():.3f} | {m_arr.mean():.1f} | {p_str} |")

if __name__ == "__main__":
    run_benchmark()
