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

def make_context_routing_data(seq_len: int, d_model: int, n_samples: int = 240):
    X = torch.randn(n_samples, seq_len, d_model)
    cumsum_ctx = torch.cumsum(X, dim=1) / torch.arange(1, seq_len + 1).view(1, seq_len, 1)
    gate = torch.tanh(cumsum_ctx.mean(dim=-1, keepdim=True))
    rolled_fwd = torch.roll(X, shifts=1, dims=-1)
    rolled_bwd = torch.roll(X, shifts=-1, dims=-1)
    Y = torch.where(gate > 0, torch.sin(X * rolled_fwd) + 0.5 * cumsum_ctx, torch.cos(X + rolled_bwd) - 0.5 * cumsum_ctx)
    n_tr, n_va = int(0.8 * n_samples), int(0.1 * n_samples)
    return (X[:n_tr], Y[:n_tr], X[n_tr:n_tr+n_va], Y[n_tr:n_tr+n_va], X[n_tr+n_va:], Y[n_tr+n_va:])

def make_char_lm_data(seq_len: int, vocab_size: int = 48, n_samples: int = 300):
    seq = torch.zeros((n_samples, seq_len + 1), dtype=torch.long)
    seq[:, 0] = torch.randint(0, vocab_size, (n_samples,))
    for t in range(1, seq_len + 1):
        prev = seq[:, t - 1]
        ctx_mod = seq[:, :t].sum(dim=1) % 5
        seq[:, t] = (prev * 3 + ctx_mod + (t % 7)) % vocab_size
    X, Y = seq[:, :-1], seq[:, 1:]
    n_tr, n_va = int(0.8 * n_samples), int(0.1 * n_samples)
    return (X[:n_tr], Y[:n_tr], X[n_tr:n_tr+n_va], Y[n_tr:n_tr+n_va], X[n_tr+n_va:], Y[n_tr+n_va:])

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
        return self.proj((attn @ v).transpose(1, 2).contiguous().view(B, N, D))

class RefinedIntraTokenFeatureAttention(nn.Module):
    """
    Round 2 Refinement:
    - Grouped semantic feature slots (G=4 groups, slot_dim=d_model//G)
    - Slot-specific multiplicative Q/K context gating (breaks softmax shift-invariance)
    - Zero-init channel-wise residual gate alpha (preserves early LM optimization)
    """
    def __init__(self, d_model: int, n_groups: int = 4, f_dim: int = 8, context_mode: str = "slot_gate"):
        super().__init__()
        self.d_model = d_model
        self.n_groups = n_groups
        self.slot_dim = d_model // n_groups
        self.f_dim = f_dim
        self.context_mode = context_mode

        self.slot_proj = nn.Linear(self.slot_dim, f_dim, bias=False)
        self.e_j = nn.Parameter(torch.randn(n_groups, f_dim) * 0.02)

        if context_mode != "none":
            self.lam = nn.Parameter(torch.tensor(0.5))
            self.w_cq = nn.Linear(d_model, n_groups * f_dim, bias=False)
            self.w_ck = nn.Linear(d_model, n_groups * f_dim, bias=False)

        self.w_qf = nn.Linear(f_dim, f_dim, bias=False)
        self.w_kf = nn.Linear(f_dim, f_dim, bias=False)
        self.w_vf = nn.Linear(f_dim, self.slot_dim, bias=False)
        self.last_feat_attn = None

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        G, S = self.n_groups, self.slot_dim
        # Partition D features into G semantic slots: (B, N, G, S) -> (B, N, G, f_dim)
        Z = self.slot_proj(x.view(B, N, G, S)) + self.e_j.view(1, 1, G, -1)

        Qf = self.w_qf(Z)
        Kf = self.w_kf(Z)
        if self.context_mode != "none":
            gq = torch.tanh(self.w_cq(c)).view(B, N, G, self.f_dim)
            gk = torch.tanh(self.w_ck(c)).view(B, N, G, self.f_dim)
            Qf = Qf * (1.0 + self.lam * gq)
            Kf = Kf * (1.0 + self.lam * gk)

        Vf = self.w_vf(Z)  # (B, N, G, S)
        Af = torch.softmax((Qf @ Kf.transpose(-2, -1)) / math.sqrt(self.f_dim), dim=-1)  # (B, N, G, G)
        self.last_feat_attn = Af.detach()
        Y = (Af @ Vf).reshape(B, N, D)
        return Y

class RefinedExperimentModel(nn.Module):
    def __init__(self, variant: str, d_model: int, vocab_size: int = 48, n_heads: int = 2, task_mode: str = "lm", ffn_hidden: int = None):
        super().__init__()
        self.variant = variant
        self.in_proj = nn.Embedding(vocab_size, d_model) if task_mode == "lm" else nn.Linear(d_model, d_model)
        self.tok_attn = CausalTokenSelfAttention(d_model, n_heads)
        self.ln_tok = nn.LayerNorm(d_model)

        self.use_feat = variant in {"B", "C", "F"}
        self.use_ffn = variant in {"A", "B", "C", "E"}

        if self.use_feat:
            cmode = "none" if variant == "B" else "slot_gate"
            self.feat_attn = RefinedIntraTokenFeatureAttention(d_model, n_groups=4, f_dim=8, context_mode=cmode)
            # ReZero channel-wise gate initialized at 0.0 (zero parameter overhead vs 2D^2 W_fuse)
            self.alpha = nn.Parameter(torch.zeros(d_model))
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
            h = self.ln_fuse(c + self.alpha * y)
        else:
            h = c
        out = self.ln_ffn(h + self.ffn(h)) if self.use_ffn else h
        return self.head(out)

def build_model(variant: str, d_model: int, vocab_size: int = 48, n_heads: int = 2, task_mode: str = "lm") -> nn.Module:
    if variant == "E":
        ref_params = sum(p.numel() for p in RefinedExperimentModel("C", d_model, vocab_size, n_heads, task_mode).parameters())
        base_no_ffn = sum(p.numel() for p in RefinedExperimentModel("A", d_model, vocab_size, n_heads, task_mode, ffn_hidden=0).parameters())
        target_ffn = max(d_model, ref_params - base_no_ffn - d_model)
        h_dim = max(d_model, int(round(target_ffn / (2 * d_model + 1))))
        return RefinedExperimentModel("E", d_model, vocab_size, n_heads, task_mode, ffn_hidden=h_dim)
    return RefinedExperimentModel(variant, d_model, vocab_size, n_heads, task_mode)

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
            loss = F.mse_loss(pred, Ytr[idx]) if task_mode == "routing" else F.cross_entropy(pred.reshape(-1, vocab_size), Ytr[idx].reshape(-1))
            loss.backward()
            opt.step()
    train_ms_epoch = ((time.perf_counter() - t_start) * 1000.0) / epochs

    model.eval()
    with torch.no_grad():
        t_inf = time.perf_counter()
        p_te = model(Xte)
        infer_ms_tok = ((time.perf_counter() - t_inf) * 1000.0) / (Xte.size(0) * seq_len)
        if task_mode == "routing":
            te_loss = F.mse_loss(p_te, Yte).item()
            acc = float((torch.sign(p_te) == torch.sign(Yte)).float().mean().item())
        else:
            te_loss = F.cross_entropy(p_te.reshape(-1, vocab_size), Yte.reshape(-1)).item()
            acc = float((p_te.argmax(dim=-1) == Yte).float().mean().item())

    rss = get_rss_mb()
    del model, opt
    gc.collect()
    return {"test_loss": te_loss, "acc": acc, "params": params, "train_ms_epoch": train_ms_epoch, "infer_ms_tok": infer_ms_tok, "rss_mb": rss}

def run_round2():
    variants = ["A", "B", "C", "E", "F"]
    scales = [("E1", 8, 16), ("E2", 16, 32), ("E3", 32, 64)]
    seeds = [42, 43, 44, 45, 46]
    summary = {"round": 2, "hardware_peak_rss_mb": 0.0, "experiments": {}}

    for task in ["routing", "lm"]:
        summary["experiments"][task] = {}
        print(f"\n### Round 2 Refined Benchmark: {task.upper()} (Slot-Gated ITFA-TCI + ReZero Fusion)", flush=True)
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

    with open("evidence_summary_round2.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[DONE Round 2] Saved evidence_summary_round2.json | Peak RSS: {summary['hardware_peak_rss_mb']} MB", flush=True)

if __name__ == "__main__":
    run_round2()
