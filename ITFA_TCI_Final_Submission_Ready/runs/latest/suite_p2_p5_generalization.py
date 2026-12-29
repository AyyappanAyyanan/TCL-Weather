import os, time, math, random, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from suite_p1_p4_ablation import set_seed, ForecasterModel

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

def attach_cached_causal_mask(model: nn.Module, max_len: int = 128, device=None):
    """Replaces per-step dynamic mask allocation with a pre-cached causal mask buffer."""
    mask = torch.triu(torch.ones(max_len, max_len, device=device, dtype=torch.bool), diagonal=1)
    for blk in model.blocks:
        attn = blk.tok_attn
        attn.register_buffer("cached_mask", mask)
        def fast_forward(x, m=attn):
            B, N, D = x.shape
            q, k, v = m.qkv(x).chunk(3, dim=-1)
            q = q.view(B, N, m.n_heads, m.d_head).transpose(1, 2)
            k = k.view(B, N, m.n_heads, m.d_head).transpose(1, 2)
            v = v.view(B, N, m.n_heads, m.d_head).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return m.out(out.transpose(1, 2).contiguous().view(B, N, D))
        attn.forward = fast_forward

@torch.no_grad()
def make_longrange_and_ood_data_fast(seq_len=96, n_channels=12, horizon=4, n_samples=800, device=None):
    """Fully vectorized GPU tensor generator with exact [n, seq_len] indexing."""
    t = torch.linspace(0, 12 * math.pi, seq_len, device=device).view(1, seq_len, 1)
    ch = torch.arange(n_channels, device=device, dtype=torch.float32).view(1, 1, n_channels)

    def gen_split(n, noise_std, freq_offset, drop_rate):
        idx = torch.arange(n, device=device)
        reg = (idx % 6).float().view(n, 1, 1)
        sign = torch.where(reg < 3, 1.0, -1.0).squeeze(-1)  # (n, 1)
        f1 = 1.2 + 0.2 * reg + freq_offset
        f2 = 2.2 - 0.15 * reg + freq_offset
        p1 = torch.rand(n, 1, 1, device=device) * (2 * math.pi)
        p2 = torch.rand(n, 1, 1, device=device) * (2 * math.pi)

        Xc = 0.5 * torch.sin(f1 * t + p1 + 0.4 * ch) + 0.3 * torch.cos(f2 * t + p2)
        coup = (0.95 * torch.sin(f1 * t + p1) * torch.cos(f2 * t + p2)).squeeze(-1)  # (n, seq_len)

        reg_i = idx % 6
        a = (2 * reg_i) % n_channels
        b = (2 * reg_i + 1) % n_channels
        Xc[idx, :, a] += coup
        Xc[idx, :, b] += sign * coup

        noisy = Xc + noise_std * torch.randn_like(Xc)
        mask = (torch.rand(n, seq_len - horizon, n_channels, device=device) > drop_rate).float()
        return noisy[:, :-horizon, :] * mask, Xc[:, -horizon:, :]

    Xtr, Ytr = gen_split(int(0.8 * n_samples), noise_std=0.30, freq_offset=0.0, drop_rate=0.25)
    Xid, Yid = gen_split(int(0.2 * n_samples), noise_std=0.30, freq_offset=0.0, drop_rate=0.25)
    Xood, Yood = gen_split(int(0.2 * n_samples), noise_std=0.60, freq_offset=0.45, drop_rate=0.35)
    return Xtr, Ytr, Xid, Yid, Xood, Yood

def run_p2_p5_max():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = (dev.type == "cuda")
    print(f"[+] ULTRA-FAST Mode | Device: {dev} ({torch.cuda.get_device_name(0) if use_cuda else 'CPU'}) | Flash/SDPA + BF16 + Multi-Stream", flush=True)

    d_model = 128
    models = ["Base-StdTrans", "Base-SwiGLU", "v5-Full", "Abl-Seq"]
    seeds = list(range(42, 50))
    res = {m: {"id": [], "ood": [], "params": 0} for m in models}
    ckpt_path = Path("runs/latest/p2_p5_d128_progress.json")

    streams = [torch.cuda.Stream(device=dev) for _ in range(2)] if use_cuda else [None, None]

    for seed in seeds:
        t_seed = time.perf_counter()
        set_seed(seed)
        if use_cuda:
            torch.cuda.manual_seed_all(seed)
        Xtr, Ytr, Xid, Yid, Xood, Yood = make_longrange_and_ood_data_fast(seq_len=96, device=dev)

        # Build all 4 models deterministically per seed
        built = {}
        for m_name in models:
            set_seed(seed)
            if use_cuda:
                torch.cuda.manual_seed_all(seed)
            m = ForecasterModel(m_name, in_channels=12, d_model=d_model, n_layers=3, horizon=4)
            m.pos_emb = nn.Parameter(torch.randn(1, 128, d_model) * 0.02)
            m = m.to(dev)
            attach_cached_causal_mask(m, max_len=128, device=dev)
            res[m_name]["params"] = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-2, fused=use_cuda)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120)
            m.train()
            built[m_name] = (m, opt, sched)

        # Run 120 steps with 2 concurrent CUDA streams saturating Tensor Cores
        for _ in range(120):
            for idx_m, m_name in enumerate(models):
                m, opt, sched = built[m_name]
                st = streams[idx_m % 2]
                if use_cuda:
                    with torch.cuda.stream(st):
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            loss = F.mse_loss(m(Xtr), Ytr)
                        loss.backward()
                        opt.step()
                        sched.step()
                else:
                    opt.zero_grad()
                    loss = F.mse_loss(m(Xtr), Ytr)
                    loss.backward()
                    opt.step()
                    sched.step()

        if use_cuda:
            torch.cuda.synchronize()

        for m_name in models:
            m, _, _ = built[m_name]
            m.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                res[m_name]["id"].append(float(F.mse_loss(m(Xid), Yid).item()))
                res[m_name]["ood"].append(float(F.mse_loss(m(Xood), Yood).item()))

        ckpt_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[*] Width d=128 | Seed {seed}/49 finished in {time.perf_counter() - t_seed:.2f}s (saved)", flush=True)

    for split in ["id", "ood"]:
        c_arr = np.array(res["Abl-Seq"][split])
        raw_p = {m: stats.ttest_rel(np.array(res[m][split]), c_arr)[1] for m in ["Base-StdTrans", "Base-SwiGLU", "v5-Full"]}
        ordered = sorted(raw_p.items(), key=lambda x: x[1])
        res[f"holm_{split}"] = {m: min(1.0, p * (len(ordered) - i)) for i, (m, p) in enumerate(ordered)}

    lines = [
        "### Priority 2 & 5: Long-Range (N=96) & OOD Shift Generalization — Width d=128 (8 Seeds, NVIDIA RTX A400)",
        "| Width (d) | Model | Params | ID Forecast MSE (95% CI) | OOD Shift MSE (95% CI) | Holm p (ID vs Abl-Seq) | Holm p (OOD vs Abl-Seq) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |"
    ]
    for m_name in models:
        id_a = np.array(res[m_name]["id"])
        ood_a = np.array(res[m_name]["ood"])
        id_ci = stats.t.interval(0.95, df=len(seeds)-1, loc=id_a.mean(), scale=id_a.std(ddof=1)/np.sqrt(len(seeds)))
        ood_ci = stats.t.interval(0.95, df=len(seeds)-1, loc=ood_a.mean(), scale=ood_a.std(ddof=1)/np.sqrt(len(seeds)))
        hp_id = "ref" if m_name == "Abl-Seq" else f"{res['holm_id'][m_name]:.4f}"
        hp_ood = "ref" if m_name == "Abl-Seq" else f"{res['holm_ood'][m_name]:.4f}"
        lines.append(f"| {d_model} | {m_name} | {res[m_name]['params']:,} | {id_a.mean():.4f} [{id_ci[0]:.4f},{id_ci[1]:.4f}] | {ood_a.mean():.4f} [{ood_ci[0]:.4f},{ood_ci[1]:.4f}] | {hp_id} | {hp_ood} |")

    out_text = "\n".join(lines)
    Path("runs/latest/p2_p5_d128_verified.md").write_text(out_text + "\n", encoding="utf-8")
    print("\n" + out_text)

if __name__ == "__main__":
    run_p2_p5_max()
