import os, time, math, gc, psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from benchmark_itfa_v5_fast import DeepModelV5, ParallelWarpedITFA

def count_macs_analytical(d_model: int, seq_len: int, n_layers: int, variant: str, n_groups: int = 8, slot_dim: int = 16):
    """Exact forward MACs per sample for L=3 models."""
    # Token self-attention: 4*N*D^2 (projections) + 2*N^2*D (QK^T and AV)
    tok_macs_per_layer = 4 * seq_len * (d_model ** 2) + 2 * (seq_len ** 2) * d_model
    g_size = d_model // n_groups

    if variant == "A":
        ffn_macs = 2 * seq_len * d_model * (4 * d_model)
        return n_layers * (tok_macs_per_layer + ffn_macs)
    elif variant == "E":
        h_dim = int(d_model * 2.85)
        ffn_macs = 3 * seq_len * d_model * h_dim
        return n_layers * (tok_macs_per_layer + ffn_macs)
    elif variant == "C":
        total = 0
        for idx in range(n_layers):
            use_itfa = idx in (0, n_layers - 1)
            h_dim = int(d_model * 2.60) if use_itfa else int(d_model * 2.85)
            ffn_macs = 3 * seq_len * d_model * h_dim
            itfa_macs = 0
            if use_itfa:
                # slot_in + slot_out + fqkv + ctx_fused + bilinear (G^2 * slot_dim * 2)
                proj_macs = seq_len * (
                    2 * n_groups * g_size * slot_dim
                    + n_groups * slot_dim * (3 * slot_dim)
                    + d_model * (2 * slot_dim + d_model)
                )
                attn_macs = seq_len * (2 * (n_groups ** 2) * slot_dim)
                itfa_macs = proj_macs + attn_macs
            total += tok_macs_per_layer + ffn_macs + itfa_macs
        return total

def benchmark_profile():
    proc = psutil.Process(os.getpid())
    print("### Priority 3A: Sequence Length Scaling (L=3, d_model=128, G=8, Batch=64)")
    print("| Seq Len (N) | Model | Params | Forward MACs | Train Throughput (samp/s) | Infer Latency (ms/batch) | Peak RSS (MB) |")
    print("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

    for N in [32, 64, 128, 256]:
        x = torch.randn(64, N, 12)
        y = torch.randint(0, 12, (64,))
        for v, label in [("A", "Std Transformer"), ("E", "Iso-SwiGLU"), ("C", "ITFA-TCI v5")]:
            gc.collect()
            torch.manual_seed(42)
            m = DeepModelV5(v, in_channels=12, d_model=128, n_layers=3, n_classes=12)
            if N > m.pos_emb.size(1):
                m.pos_emb = nn.Parameter(torch.randn(1, N, 128) * 0.02)
            params = sum(p.numel() for p in m.parameters())
            macs = count_macs_analytical(128, N, 3, v, n_groups=8, slot_dim=16)

            # Warmup
            for _ in range(2):
                loss = F.cross_entropy(m(x), y)
                loss.backward()
                m.zero_grad()

            # Measure train throughput (8 steps)
            t0 = time.perf_counter()
            for _ in range(8):
                loss = F.cross_entropy(m(x), y)
                loss.backward()
                m.zero_grad()
            train_sec = time.perf_counter() - t0
            throughput = (64 * 8) / train_sec

            # Measure inference latency (20 passes)
            m.eval()
            with torch.no_grad():
                t1 = time.perf_counter()
                for _ in range(20):
                    _ = m(x)
                infer_ms = (time.perf_counter() - t1) * 1000.0 / 20.0

            rss_mb = proc.memory_info().rss / (1024 * 1024)
            print(f"| {N} | Model {v} ({label}) | {params:,} | {macs/1e6:.2f}M | {throughput:.1f} | {infer_ms:.2f} | {rss_mb:.1f} |")

    print("\n### Priority 3B: Grouped vs. High-Granularity Slot Scaling (d_model=128, N=64, Batch=64)")
    print("| Granularity (G groups x S width) | Slot Attn Matrix (G x G) | Layer Params | Layer Forward MACs | Infer Latency (ms/batch) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    x_lat = torch.randn(64, 64, 128)
    for G in [4, 8, 16, 32]:
        S = 128 // G
        layer = ParallelWarpedITFA(d_model=128, n_groups=G, slot_dim=16)
        l_params = sum(p.numel() for p in layer.parameters())
        l_macs = 64 * (2 * G * S * 16 + G * 16 * 48 + 128 * 160 + 2 * (G ** 2) * 16)
        with torch.no_grad():
            for _ in range(5):
                _ = layer.fuse_with_context(*layer.forward_slots(x_lat), x_lat)
            t0 = time.perf_counter()
            for _ in range(40):
                _ = layer.fuse_with_context(*layer.forward_slots(x_lat), x_lat)
            ms = (time.perf_counter() - t0) * 1000.0 / 40.0
        print(f"| G={G} slots (S={S}) | {G}x{G} ({G*G} entries) | {l_params:,} | {l_macs/1e6:.2f}M | {ms:.3f} |")

if __name__ == "__main__":
    PYTHONPATH_FIX = True
    benchmark_profile()
