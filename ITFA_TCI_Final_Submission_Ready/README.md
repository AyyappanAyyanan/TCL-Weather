# `itfa-torch` v0.6.3: Sub-Quadratic Patched & Spectral-Stabilized ITFA-TCI

`itfa-torch` implements **Intra-Token Feature Attention with Temporal-Context Conditioning (`ITFA-TCI v6.3`)**, combining Reversible Instance Normalization (`RevIN`), first-order temporal velocity encoding (`dx`) for frequency-drift resilience, strided temporal patching ($O((N/S)^2)$) for long horizons ($N \ge 192$), exact $O(d)$ basis conjugation (`conjugate_basis`), and fused single-GEMM orthogonal slot routing.

## Installation & Tests

```bash
pip install -e . pytest && pytest -v
```
