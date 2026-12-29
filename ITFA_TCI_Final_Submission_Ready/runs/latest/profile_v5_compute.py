import os, time, math, psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from runs.latest.benchmark_itfa_v5_fast import DeepModelV5

def estimate_macs(model: nn.Module, x: torch.Tensor) -> int:
    """Exact hook-based MAC counter for all nn.Linear modules."""
    total_macs = 0
    hooks = []
    def hook_fn(mod, inp, out):
        nonlocal total_macs
        # inp[0]: (..., in_features), out: (..., out_features)
        elems = out.numel()
        total_macs += elems * mod.in_features

    for m in model.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(hook_fn))
    with torch.no_grad():
        _ = model(x)
    for h in hooks:
        h.remove()
    return total_macs

def run_profile():
    configs = [
        (32, 64), (64, 64), (128, 64),
        (32, 128), (64, 128), (128, 128),
        (64, 256), (128, 256)
    ]
    variants = ["A", "E", "C"]
    names = {"A": "Std Transformer", "E": "Iso-SwiGLU", "C": "ITFA-TCI v5"}

    print("### Priority 3: Compute, Analytical MACs, Latency & Throughput Scaling (L=3)")
    print("| Seq N | Width D | Model | Params | Forward MACs | Infer ms (B=32) | Train Throughput (seq/s) | Peak RSS (MB) |")
    print("| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

    for N, D in configs:
        x = torch.randn(32, N, 12)
        y = torch.randint(0, 12, (32,))
        for v in variants:
            m = DeepModelV5(v, in_channels=12, d_model=D, n_layers=3, n_classes=12)
            m.pos_emb = nn.Parameter(torch.randn(1, max(128, N), D) * 0.02)
            params = sum(p.numel() for p in m.parameters())
            macs = estimate_macs(m, x)

            # Warmup & Inference latency
            m.eval()
            with torch.no_grad():
                for _ in range(5):
                    _ = m(x)
                t0 = time.perf_counter()
                for _ in range(25):
                    _ = m(x)
                infer_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

            # Training throughput
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            for _ in range(3):
                opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step()
            t0 = time.perf_counter()
            for _ in range(15):
                opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step()
            elapsed = time.perf_counter() - t0
            throughput = (15 * 32) / elapsed
            rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

            print(f"| {N} | {D} | {names[v]} | {params:,} | {macs/1e6:.2f}M | {infer_ms:.2f} | {throughput:.1f} | {rss:.1f} |")

if __name__ == "__main__":
    run_profile()
