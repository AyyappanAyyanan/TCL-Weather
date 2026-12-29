### Intra-Token Feature Attention with Token-Level Context Integration (ITFA-TCI)  
**Principal AI Research Scientist Specification**  

---

#### 1. Exact Tensor Equations & Dimensions  
All tensors are defined with **strict dimensions** (B = batch size, N = sequence length, D = embedding dimension, r = 16, r_f = 16).  

| **Tensor** | **Dimension** | **Description** | **Constraints** |
|------------|----------------|-----------------|-----------------|
| `X` | `B × N × D` | Input tokens | `D ∈ {16, 32, 64}` |
| `C` | `B × N × D` | Causal token context | Strict upper-triangular `-inf` mask (causality) |
| `Z` | `B × N × r` | Feature slots | `r = 16` (feature slot dimension) |
| `g` | `B × N × r` | Context modulation | `g_i = W_c · C_i` (linear transform) |
| `Q_i^f`, `K_i^f`, `V_i^f` | `B × r_f × r` | Feature queries/keys/values | `r_f = 16` (feature attention dimension) |
| `A_i^f` | `B × r_f × r_f` | Per-token feature attention | `A_i^f = softmax(Q_i^f · K_i^f^T / √r_f)` |
| `F_i` | `B × N × D` | Feature output | `F_i = A_i^f · V_i^f` |
| `Y` | `B × N × D` | Feature branch output | `Y = [F_i]` (concatenated) |
| `H` | `B × N × D` | Fusion output | `H = LayerNorm(X + W_fuse · [C || Y])` |
| `Output` | `B × N × D` | Final output | `Output = H + FFN(LayerNorm(H))` |

**Key Equations**:  
1. **Causal Token Context**:  
   `C ∈ R^(B × N × D)` from causal multi-head self-attention with mask `M ∈ {0, -∞}` where `M_{k,l} = -∞` for `k < l` (strict upper-triangular).  
2. **Feature-Slot Construction**:  
   `Z_{i,j} = X_{i,j} · w_x + e_j` → `Z ∈ R^(B × N × r)`, where `w_x ∈ R^(D × r)`, `e_j ∈ R^r` (slot embeddings).  
3. **Context Modulation**:  
   `g_i = W_c · C_i` → `g_i ∈ R^(r)`, `W_c ∈ R^(r × D)`.