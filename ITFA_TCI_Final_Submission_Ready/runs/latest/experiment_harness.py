import os, sys, gc, json, time, math, random, psutil
import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# ==============================================================================
# 1. DATASETS (80/10/10 SPLIT, BOUNDED MEMORY)
# ==============================================================================
def make_context_routing_data(seq_len: int, d_model: int, n_samples: int = 240):
    """
    Controlled task where optimal feature routing inside token t depends on
    causal summary context from tokens <= t.
    """
    X = torch.randn(n_samples, seq_len, d_model)
    # Causal cumulative context signal (no future leakage)
    cumsum_ctx = torch.cumsum(X, dim=1) / torch.arange(1, seq_len + 1).view(1, seq_len, 1)
    gate = torch.tanh(cumsum_ctx.mean(dim=-1, keepdim=True))  # (B, N, 1)
    # Regime 1 (gate > 0): pairwise neighbor feature mixing; Regime 2 (gate <= 0): reversed feature interaction
    rolled_fwd = torch.roll(X, shifts=1, dims=-1)
    rolled_bwd = torch.roll(X, shifts=-1, dims=-1)
    Y = torch.where(gate > 0, torch.sin(X * rolled_fwd) + 0.5 * cumsum_ctx, torch.cos(X + rolled_bwd) - 0.5 * cumsum_ctx)
    n_tr, n_va = int(0.8 * n_samples), int(0.1 * n_samples)
    return (X[:n_tr], Y[:n_tr], X[n_tr:n_tr+n_va], Y[n_tr:n_tr+n_va], X[n_tr+n_va:], Y[n_tr+n_va:])

def make_char_lm_data(seq_len: int, vocab_size: int = 48, n_samples: int = 300):
    """
    Deterministic context-conditioned sequence grammar with 80/10/10 split.
    """
    seq = torch.zeros((n_samples, seq_len + 1), dtype=torch.long)
    seq[:, 0] = torch.randint(0, vocab_size, (n_samples,))
    for t in range(1, seq_len + 1):
        prev = seq[:, t - 1]
        ctx_mod = seq[:, :t].sum(dim=1) % 5
        seq[:, t] = (prev * 3 + ctx_mod + (t % 7)) % vocab_size
    X, Y = seq[:, :-1], seq[:, 1:]
    n_tr, n_va = int(0.8 * n_samples), int(0.1 * n_samples)
    return (X[:n_tr], Y[:n_tr], X[n_tr:n_tr+n_va], Y[n_tr:n_tr+n_va], X[n_tr+n_va:], Y[n_tr+n_va:])

# ==============================================================================
# 2. CAUSAL TOKEN ATTENTION & INTRA-TOKEN FEATURE ATTENTION (ITFA-TCI)
# ==============================================================================
class CausalTokenSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.full((N, N), float("-inf"), device=x.device), diagonal=1)
        attn = torch.softmax(scores + mask, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.proj(out)

class IntraTokenFeatureAttention(nn.Module):
    def __init__(self, d_model: int, slot_dim: int = 16, f_dim: int = 16, context_mode: str = "additive"):
        super().__init__()
        self.d_model = d_model
        self.slot_dim = slot_dim
        self.f_dim = f_dim
        self.context_mode = context_mode

        # Feature-slot construction: Z_(i,j) = x_(i,j) * w_x + e_j
        self.w_x = nn.Parameter(torch.randn(slot_dim) * 0.05)
        self.e_j = nn.Parameter(torch.randn(d_model, slot_dim) * 0.05)

        # Context transformation & tunable strength parameter lambda
        self.w_c = nn.Linear(d_model, slot_dim, bias=False)
        if context_mode == "none":
            self.register_buffer("lam", torch.tensor(0.0))
        else:
            self.lam = nn.Parameter(torch.tensor(0.5))

        if context_mode == "film":
            self.gamma = nn.Linear(slot_dim, slot_dim)
            self.beta = nn.Linear(slot_dim, slot_dim)

        # Shared feature Q, K, V projections across tokens
        self.w_qf = nn.Linear(slot_dim, f_dim, bias=False)
        self.w_kf = nn.Linear(slot_dim, f_dim, bias=False)
        self.w_vf = nn.Linear(slot_dim, f_dim, bias=False)
        self.w_o = nn.Linear(f_dim, 1, bias=False)
        self.last_feat_attn = None

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        # Z: (B, N, D, r)
        Z = x.unsqueeze(-1) * self.w_x.view(1, 1, 1, -1) + self.e_j.view(1, 1, D, -1)
        g = self.w_c(c).unsqueeze(2)  # (B, N, 1, r)

        if self.context_mode == "film":
            U = Z * (1.0 + self.lam * torch.tanh(self.gamma(g))) + self.lam * self.beta(g)
        else:
            U = Z + self.lam * g  # lambda=0 gives Model B (context-free); learnable lambda gives Model C/F

        Qf = self.w_qf(U)  # (B, N, D, r_f)
        Kf = self.w_kf(U)  # (B, N, D, r_f)
        Vf = self.w_vf(U)  # (B, N, D, r_f)

        # Per-token D x D feature attention matrices: (B, N, D, D)
        Af = torch.softmax((Qf @ Kf.transpose(-2, -1)) / math.sqrt(self.f_dim), dim=-1)
        self.last_feat_attn = Af.detach()
        F_out = Af @ Vf  # (B, N, D, r_f)
        Y = self.w_o(F_out).squeeze(-1)  # (B, N, D)
        return Y

class ExperimentModel(nn.Module):
    def __init__(self, variant: str, d_model: int, vocab_size: int = 48, n_heads: int = 2, task_mode: str = "lm", ffn_hidden: int = None):
        super().__init__()
        self.variant = variant
        self.task_mode = task_mode
        self.in_proj = nn.Embedding(vocab_size, d_model) if task_mode == "lm" else nn.Linear(d_model, d_model)
        self.tok_attn = CausalTokenSelfAttention(d_model, n_heads)
        self.ln_tok = nn.LayerNorm(d_model)

        self.use_feat = variant in {"B", "C", "D", "F"}
        self.use_ffn = variant in {"A", "B", "C", "D", "E"}

        if self.use_feat:
            cmode = {"B": "none", "C": "additive", "D": "film", "F": "additive"}[variant]
            self.feat_attn = IntraTokenFeatureAttention(d_model, slot_dim=16, f_dim=16, context_mode=cmode)
            # Learned concatenation-projection fusion: W_fuse [C || Y] -> D
            self.w_fuse = nn.Linear(2 * d_model, d_model)
            self.ln_fuse = nn.LayerNorm(d_model)

        if self.use_ffn:
            h_dim = ffn_hidden if ffn_hidden is not None else (4 * d_model)
            self.ffn = nn.Sequential(nn.Linear(d_model, h_dim), nn.GELU(), nn.Linear(h_dim, d_model))
            self.ln_ffn = nn.LayerNorm(d_model)

        self.head = nn.Linear(d_model, vocab_size) if task_mode == "lm" else nn.Linear(d_model, d_model)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(inp)
        c = self.ln_tok(x + self.tok_attn(x))
        if self.use_feat:
            y = self.feat_attn(x, c)
            h = self.ln_fuse(x + self.w_fuse(torch.cat([c, y], dim=-1)))
        else:
            h = c
        out = self.ln_ffn(h + self.ffn(h)) if self.use_ffn else h
        return self.head(out)

def build_model(variant: str, d_model: int, vocab_size: int = 48, n_heads: int = 2, task_mode: str = "lm") -> nn.Module:
    if variant == "E":
        # Parameter-match Model E's FFN hidden dimension to Model C's exact trainable parameter budget
        ref_params = sum(p.numel() for p in ExperimentModel("C", d_model, vocab_size, n_heads, task_mode).parameters())
        base_no_ffn = sum(p.numel() for p in ExperimentModel("A", d_model, vocab_size, n_heads, task_mode, ffn_hidden=0).parameters())
        # FFN params = 2 * d_model * h_dim + h_dim + d_model
        target_ffn = max(d_model, ref_params - base_no_ffn - d_model)
        h_dim = max(d_model, int(round(target_ffn / (2 * d_model + 1))))
        return ExperimentModel("E", d_model, vocab_size, n_heads, task_mode, ffn_hidden=h_dim)
    return ExperimentModel(variant, d_model, vocab_size, n_heads, task_mode)

# ==============================================================================
# 3. MATHEMATICAL ASSERTIONS & MULTI-SEED BENCHMARK SUITE
# ==============================================================================
def verify_mathematics():
    set_seed(42)
    x = torch.randn(2, 8, 16)
    x_pert = x.clone()
    x_pert[:, 4:, :] += 5.0  # Perturb future tokens t >= 4

    for v in ["A", "B", "C", "D", "E", "F"]:
        m = build_model(v, d_model=16, n_heads=2, task_mode="routing")
        m.eval()
        with torch.no_grad():
            o1 = m(x)
            o2 = m(x_pert)
        assert o1.shape == (2, 8, 16), f"Shape mismatch on {v}: {o1.shape}"
        leak = torch.max(torch.abs(o1[:, :4, :] - o2[:, :4, :])).item()
        assert leak < 1e-5, f"Causality violation on {v}: max leakage={leak}"
        if v == "C":
            Af = m.feat_attn.last_feat_attn  # (2, 8, 16, 16)
            div = torch.norm(Af[:, 0] - Af[:, 1], p="fro", dim=(-2, -1)).mean().item()
            assert div > 1e-4, f"Feature attention identical across tokens: {div}"

    p_c = sum(p.numel() for p in build_model("C", 32).parameters())
    p_e = sum(p.numel() for p in build_model("E", 32).parameters())
    print(f"[PASS] Mathematical Assertions Verified | Causality Leak < 1e-5 | Token Feature Attn Divergence > 1e-4 | Param Match C={p_c} vs E={p_e}", flush=True)

def train_eval_single(variant: str, task_mode: str, seq_len: int, d_model: int, seed: int):
    set_seed(seed)
    vocab_size = 48
    if task_mode == "routing":
        Xtr, Ytr, Xva, Yva, Xte, Yte = make_context_routing_data(seq_len, d_model)
    else:
        Xtr, Ytr, Xva, Yva, Xte, Yte = make_char_lm_data(seq_len, vocab_size)

    model = build_model(variant, d_model, vocab_size=vocab_size, n_heads=2, task_mode=task_mode)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    t_start = time.perf_counter()
    epochs = 14
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(Xtr.size(0))
        for i in range(0, Xtr.size(0), 24):
            idx = perm[i:i+24]
            opt.zero_grad()
            pred = model(Xtr[idx])
            if task_mode == "routing":
                loss = F.mse_loss(pred, Ytr[idx])
            else:
                loss = F.cross_entropy(pred.reshape(-1, vocab_size), Ytr[idx].reshape(-1))
            loss.backward()
            opt.step()
    train_ms_epoch = ((time.perf_counter() - t_start) * 1000.0) / epochs

    model.eval()
    with torch.no_grad():
        t_inf = time.perf_counter()
        p_te = model(Xte)
        infer_ms_tok = ((time.perf_counter() - t_inf) * 1000.0) / (Xte.size(0) * seq_len)
        p_tr = model(Xtr[:48])
        p_va = model(Xva)
        if task_mode == "routing":
            tr_loss = F.mse_loss(p_tr, Ytr[:48]).item()
            va_loss = F.mse_loss(p_va, Yva).item()
            te_loss = F.mse_loss(p_te, Yte).item()
            acc = float((torch.sign(p_te) == torch.sign(Yte)).float().mean().item())
            ppl = math.exp(min(te_loss, 10.0))
        else:
            tr_loss = F.cross_entropy(p_tr.reshape(-1, vocab_size), Ytr[:48].reshape(-1)).item()
            va_loss = F.cross_entropy(p_va.reshape(-1, vocab_size), Yva.reshape(-1)).item()
            te_loss = F.cross_entropy(p_te.reshape(-1, vocab_size), Yte.reshape(-1)).item()
            acc = float((p_te.argmax(dim=-1) == Yte).float().mean().item())
            ppl = math.exp(min(te_loss, 10.0))

    rss = get_rss_mb()
    del model, opt
    gc.collect()
    return {
        "train_loss": tr_loss, "val_loss": va_loss, "test_loss": te_loss,
        "ppl": ppl, "acc": acc, "gen_gap": va_loss - tr_loss,
        "params": params, "train_ms_epoch": train_ms_epoch,
        "infer_ms_tok": infer_ms_tok, "rss_mb": rss
    }

def run_benchmark():
    variants = ["A", "B", "C", "D", "E", "F"]
    scales = [("E1", 8, 16), ("E2", 16, 32), ("E3", 32, 64)]
    seeds = [42, 43, 44, 45, 46]
    summary = {"hardware_peak_rss_mb": 0.0, "experiments": {}}

    for task in ["routing", "lm"]:
        summary["experiments"][task] = {}
        print(f"\n### Empirical Benchmark: {task.upper()} (5 Seeds x 6 Models)", flush=True)
        print("| Scale | Model | Params | Test Loss (Mean±Std) | Acc / SignMatch | Train ms/ep | Infer ms/tok | p-value vs C |", flush=True)
        print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)

        for scale_name, seq_len, d_model in scales:
            scale_res = {}
            for v in variants:
                runs = [train_eval_single(v, task, seq_len, d_model, s) for s in seeds]
                losses = [r["test_loss"] for r in runs]
                accs = [r["acc"] for r in runs]
                peak_rss = max(r["rss_mb"] for r in runs)
                summary["hardware_peak_rss_mb"] = max(summary["hardware_peak_rss_mb"], peak_rss)
                scale_res[v] = {
                    "params": runs[0]["params"],
                    "test_losses": losses,
                    "test_loss_mean": float(np.mean(losses)),
                    "test_loss_std": float(np.std(losses, ddof=1)),
                    "acc_mean": float(np.mean(accs)),
                    "train_ms_epoch": float(np.mean([r["train_ms_epoch"] for r in runs])),
                    "infer_ms_tok": float(np.mean([r["infer_ms_tok"] for r in runs])),
                    "peak_rss_mb": peak_rss
                }

            c_losses = scale_res["C"]["test_losses"]
            for v in variants:
                if v == "C":
                    p_str = "ref"
                    scale_res[v]["p_value_vs_C"] = 1.0
                else:
                    _, p_val = stats.ttest_rel(c_losses, scale_res[v]["test_losses"])
                    p_val = float(p_val) if not math.isnan(p_val) else 1.0
                    scale_res[v]["p_value_vs_C"] = p_val
                    p_str = f"{p_val:.4f}"
                r = scale_res[v]
                print(f"| {scale_name} ({seq_len}x{d_model}) | Model {v} | {r['params']} | {r['test_loss_mean']:.4f} ± {r['test_loss_std']:.4f} | {r['acc_mean']:.3f} | {r['train_ms_epoch']:.1f} | {r['infer_ms_tok']:.4f} | {p_str} |", flush=True)

            summary["experiments"][task][scale_name] = scale_res

    with open("evidence_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[DONE] Saved evidence_summary.json | Peak Process RSS: {summary['hardware_peak_rss_mb']} MB", flush=True)

if __name__ == "__main__":
    verify_mathematics()
    run_benchmark()
