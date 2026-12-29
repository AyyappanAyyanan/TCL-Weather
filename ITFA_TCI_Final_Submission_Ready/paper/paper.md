---
title: 'itfa-torch: Intra-Token Feature Attention with Temporal-Context Conditioning for Multivariate Time-Series Forecasting'
tags:
  - Python
  - PyTorch
  - time-series forecasting
  - deep learning
authors:
  - name: Ayyappan Ayyanan
    affiliation: 1
affiliations:
  - name: Department of Artificial Intelligence and Data Science, Sethu Institute of Technology, Tamil Nadu, India
    index: 1
date: 15 December 2026
bibliography: paper.bib
---

# Summary

`itfa-torch` is a lightweight, parameter-matched PyTorch library implementing **Intra-Token Feature Attention with Temporal-Context Conditioning (`ITFA-TCI v6.2`)** for multivariate time-series forecasting under sensor dropout and non-stationary distribution shifts [@vaswani2017attention; @liu2024itransformer; @kim2021reversible].

# Statement of Need

Industrial and environmental telemetry streams suffer from intermittent missing-sensor bursts and cross-channel regime shifts. `itfa-torch` provides drop-in PyTorch modules (`SpectralStabilizedITFAv6`, `ITFABlock`, and `ITFAForecaster`) validated across 575+ controlled runs—including multi-seed statistical audits, separated OOD stress tests, and real-world Electricity Transformer Temperature (`ETTh1`) benchmarks.

# AI Usage Disclosure

Generative AI assistance was used during code refactoring, unit-test scaffolding, and manuscript formatting. All architectural equations, experimental protocols, statistical audits, and benchmark executions were independently designed, verified, and validated by the author.

# References

---

### Table 13 (v0.6.4): Multi-Dataset Real-World Benchmark (Seq=96 -> Horizon=24, Iso-Params + EMA, 5 Seeds)
| Dataset | Model | Params | Clean Test MSE | 25% Missing-Sensor MSE | Frequency-Drift OOD MSE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Real ETTh1.csv (7ch) | Iso-SwiGLU+RevIN | 762,678 | 0.5616 +/- 0.0148 | 0.5553 +/- 0.0075 | 0.6372 +/- 0.0160 |
| Real ETTh1.csv (7ch) | ITFA-v6.4+RevIN | 762,426 | 0.5541 +/- 0.0060 | 0.5567 +/- 0.0044 | 0.6417 +/- 0.0174 |
| Real ETTh2.csv (7ch) | Iso-SwiGLU+RevIN | 762,678 | 0.1896 +/- 0.0028 | 0.2445 +/- 0.0067 | 0.2298 +/- 0.0171 |
| Real ETTh2.csv (7ch) | ITFA-v6.4+RevIN | 762,426 | 0.1880 +/- 0.0034 | 0.2415 +/- 0.0067 | 0.2373 +/- 0.0207 |
| Real ETTm1.csv (7ch) | Iso-SwiGLU+RevIN | 762,678 | 0.3677 +/- 0.0130 | 0.5678 +/- 0.0099 | 0.4071 +/- 0.0079 |
| Real ETTm1.csv (7ch) | ITFA-v6.4+RevIN | 762,426 | 0.3639 +/- 0.0052 | 0.5655 +/- 0.0134 | 0.4089 +/- 0.0139 |
| Real Weather.csv (21ch) | Iso-SwiGLU+RevIN | 838,306 | 0.7148 +/- 0.0148 | 0.7030 +/- 0.0180 | 0.7642 +/- 0.0138 |
| Real Weather.csv (21ch) | ITFA-v6.4+RevIN | 838,054 | 0.7079 +/- 0.0228 | 0.7008 +/- 0.0168 | 0.7384 +/- 0.0102 |

---

### Table 14 (v0.6.5): Multi-Horizon External SOTA Comparison (Clean MSE / 25% Missing-Sensor MSE, 3 Seeds)
| Dataset & Horizon | DLinear | PatchTST | iTransformer | Iso-SwiGLU+RevIN | **ITFA-v6.5+RevIN** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ETTh1 (H=24) | 0.4226 / 0.5096 | 0.3950 / 0.4478 | 0.4151 / 0.4682 | 0.6666 / 0.6919 | 0.6715 / 0.6911 |
| ETTh1 (H=96) | 0.5226 / 0.5862 | 0.4882 / 0.5124 | 0.5208 / 0.5589 | 0.7133 / 0.7476 | 0.7111 / 0.7411 |
| ETTh1 (H=192) | 0.5738 / 0.6286 | 0.5526 / 0.5618 | 0.5805 / 0.6150 | 0.7620 / 0.7902 | 0.7562 / 0.7850 |
| ETTh1 (H=336) | 0.6158 / 0.6640 | 0.6054 / 0.5978 | 0.6373 / 0.6631 | 0.8037 / 0.8221 | 0.8021 / 0.8246 |
| Weather (H=24) | 0.9275 / 1.1577 | 0.8381 / 1.0420 | 0.7611 / 0.9700 | 0.7211 / 0.7376 | 0.7243 / 0.7374 |
| Weather (H=96) | 1.4038 / 1.5327 | 1.3412 / 1.4603 | 1.3784 / 1.4598 | 1.2409 / 1.1524 | 1.2334 / 1.1469 |

---

### Table 14 (v0.6.6): Multi-Horizon External SOTA Comparison with Temporal Horizon Skip (Clean MSE / 25% Missing-Sensor MSE, 3 Seeds)
| Dataset & Horizon | DLinear | PatchTST | iTransformer | Iso-SwiGLU+RevIN | **ITFA-v6.6+RevIN** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ETTh1 (H=24) | 0.4226 / 0.5096 | 0.3950 / 0.4478 | 0.4151 / 0.4682 | 0.4394 / 0.4813 | 0.4379 / 0.4811 |
| ETTh1 (H=96) | 0.5226 / 0.5862 | 0.4882 / 0.5124 | 0.5208 / 0.5589 | 0.5202 / 0.5516 | 0.5143 / 0.5488 |
| Weather (H=24) | 0.9275 / 1.1577 | 0.8381 / 1.0420 | 0.7611 / 0.9700 | 0.6339 / 0.6574 | 0.6372 / 0.6692 |
