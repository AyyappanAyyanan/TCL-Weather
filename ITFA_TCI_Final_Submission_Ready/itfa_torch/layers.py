import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Reversible Instance Normalization to eliminate non-stationary mean/variance drift."""
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))
        self._mean = None
        self._stdev = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        self._mean = x.mean(dim=1, keepdim=True).detach()
        self._stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        x_norm = (x - self._mean) / self._stdev
        if self.affine:
            x_norm = x_norm * self.affine_weight + self.affine_bias
        return x_norm

    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        if self.affine:
            y = (y - self.affine_bias) / (self.affine_weight + 1e-8)
        return y * self._stdev + self._mean


class FlashCausalAttention(nn.Module):
    """Zero-dropout SDPA causal attention leveraging fused FlashAttention / MemEfficient kernels."""
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        return self.out(out.transpose(1, 2).contiguous().view(B, N, D))


class SpectralStabilizedITFAv6(nn.Module):
    """ITFA-v6.6 Fused Single-GEMM Orthogonal Slot Router."""
    def __init__(self, d_model: int, n_groups: int = 8, slot_dim: int = 16):
        super().__init__()
        self.d_model = d_model
        self.n_groups = n_groups
        self.slot_dim = slot_dim
        self.inner_dim = n_groups * slot_dim

        self.fused_qkv = nn.Linear(d_model, 3 * self.inner_dim, bias=False)
        nn.init.orthogonal_(self.fused_qkv.weight)
        self.slot_id = nn.Parameter(torch.randn(1, 1, n_groups, slot_dim) * 0.02)

        self.ctx_router = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.ctx_router.weight)
        nn.init.constant_(self.ctx_router.bias, -2.0)

        self.tau = nn.Parameter(torch.tensor(4.0))
        self.fused_out = nn.Linear(self.inner_dim, d_model, bias=False)
        nn.init.orthogonal_(self.fused_out.weight)
        self.alpha = nn.Parameter(torch.zeros(d_model))

    @torch.no_grad()
    def conjugate_basis(self, Q: torch.Tensor):
        self.fused_qkv.weight.copy_(self.fused_qkv.weight @ Q)
        self.ctx_router.weight.copy_(self.ctx_router.weight @ Q)
        self.fused_out.weight.copy_(Q.t() @ self.fused_out.weight)

    def forward(self, x_norm: torch.Tensor, tok_ctx: torch.Tensor) -> torch.Tensor:
        B, N, D = x_norm.shape
        q, k, v = self.fused_qkv(x_norm).view(B, N, self.n_groups, 3 * self.slot_dim).chunk(3, dim=-1)
        q = q + self.slot_id
        k = k + self.slot_id

        q_hat = F.normalize(q, dim=-1)
        k_hat = F.normalize(k, dim=-1)
        att_soft = F.softmax(self.tau.clamp(1.0, 12.0) * (q_hat @ k_hat.transpose(-2, -1)), dim=-1)

        beta = torch.sigmoid(self.ctx_router(tok_ctx)).unsqueeze(-1)
        mixed_v = (1.0 - beta) * v + beta * (att_soft @ v)
        return self.alpha * self.fused_out(mixed_v.reshape(B, N, self.inner_dim))


class ITFABlock(nn.Module):
    """Sequential Context-First Transformer Block with dynamic iso-parameter budgeting."""
    def __init__(self, d_model: int = 128, n_heads: int = 4, use_itfa: bool = True, n_groups: int = 8, slot_dim: int = 16):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.tok_attn = FlashCausalAttention(d_model, n_heads=n_heads)
        self.use_itfa = use_itfa
        if use_itfa:
            self.feat = SpectralStabilizedITFAv6(d_model, n_groups=n_groups, slot_dim=slot_dim)
        self.ln2 = nn.LayerNorm(d_model)
        base_h = int(d_model * 2.68)
        if use_itfa:
            itfa_params = sum(p.numel() for p in self.feat.parameters())
            h_dim = max(d_model, base_h - round(itfa_params / (3 * d_model)))
        else:
            h_dim = base_h
        self.w12 = nn.Linear(d_model, 2 * h_dim, bias=False)
        self.w3 = nn.Linear(h_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok_out = self.tok_attn(self.ln1(x))
        c = x + tok_out
        if self.use_itfa:
            c = c + self.feat(self.ln1(c), tok_out)
        g, u = self.w12(self.ln2(c)).chunk(2, dim=-1)
        return c + self.w3(F.silu(g) * u)


class ITFAForecaster(nn.Module):
    """
    Multivariate Time-Series Forecaster (v0.6.6):
      - RevIN window normalization + first-order temporal velocity (dx) injection.
      - Direct channel-wise temporal horizon skip (preserves diurnal periodicity on low-dim series like ETTh1).
      - Dual-pooled (last + mean) readout + boundary ITFA-v6.6 routing with strict iso-parameter parity.
    """
    def __init__(
        self,
        in_channels: int,
        horizon: int,
        seq_len: int = 96,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        max_len: int = 1024,
        use_revin: bool = True,
        use_itfa: bool = True,
        use_spectral_delta: bool = True,
        n_groups: int = None,
        patch_len: int = 8,
        patch_stride: int = 4,
        patch_threshold: int = 192,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.horizon = horizon
        self.seq_len = seq_len
        self.use_revin = use_revin
        self.use_spectral_delta = use_spectral_delta
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.patch_threshold = patch_threshold

        if n_groups is None:
            n_groups = 16 if (in_channels >= 20 and d_model % 16 == 0) else 8
        self.n_groups = n_groups
        slot_dim = max(4, d_model // n_groups)

        if use_revin:
            self.revin = RevIN(in_channels)

        # Direct channel-wise linear horizon skip (eliminates last-token periodicity bottleneck)
        self.temporal_skip = nn.Linear(seq_len, horizon)
        nn.init.constant_(self.temporal_skip.weight, 1.0 / seq_len)
        nn.init.zeros_(self.temporal_skip.bias)

        eff_in = (2 * in_channels) if use_spectral_delta else in_channels
        self.in_proj = nn.Linear(eff_in, d_model)
        self.patch_proj = nn.Conv1d(eff_in, d_model, kernel_size=patch_len, stride=patch_stride)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            ITFABlock(
                d_model=d_model,
                n_heads=n_heads,
                use_itfa=(use_itfa and i in (0, n_layers - 1)),
                n_groups=n_groups,
                slot_dim=slot_dim,
            )
            for i in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(2 * d_model, horizon * in_channels)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        if self.use_revin:
            x = self.revin.normalize(x)

        # Linear periodic/trend skip if input matches configured seq_len
        if N == self.seq_len:
            skip_out = self.temporal_skip(x.transpose(1, 2)).transpose(1, 2)
        else:
            skip_out = F.interpolate(x.transpose(1, 2), size=self.horizon, mode="linear", align_corners=False).transpose(1, 2)

        if self.use_spectral_delta:
            dx = torch.zeros_like(x)
            dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
            x_feat = torch.cat([x, dx], dim=-1)
        else:
            x_feat = x

        if N >= self.patch_threshold:
            h = self.patch_proj(x_feat.transpose(1, 2)).transpose(1, 2)
        else:
            h = self.in_proj(x_feat)

        T_tokens = h.size(1)
        h = h + self.pos_emb[:, :T_tokens, :]
        for blk in self.blocks:
            h = blk(h)

        h_norm = self.ln_f(h)
        pooled = torch.cat([h_norm[:, -1, :], h_norm.mean(dim=1)], dim=-1)
        out = skip_out + self.head(pooled).view(B, self.horizon, C)
        if self.use_revin:
            out = self.revin.denormalize(out)
        return out
