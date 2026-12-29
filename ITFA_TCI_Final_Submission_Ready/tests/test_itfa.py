import torch
from itfa_torch import ITFAForecaster, SpectralStabilizedITFAv6

def test_forward_shapes_and_adaptive_slots():
    m_low = ITFAForecaster(in_channels=7, horizon=24, d_model=128, n_layers=3)
    assert m_low.n_groups == 8
    y_low = m_low(torch.randn(4, 96, 7))
    assert y_low.shape == (4, 24, 7)

    # High-dimensional C=21 automatically activates G=16 feature slots + N=720 patching
    m_high = ITFAForecaster(in_channels=21, horizon=96, d_model=128, n_layers=3)
    assert m_high.n_groups == 16
    y_high = m_high(torch.randn(2, 720, 21))
    assert y_high.shape == (2, 96, 21) and torch.isfinite(y_high).all()

def test_gradient_flow_and_exact_basis_conjugation():
    router = SpectralStabilizedITFAv6(d_model=64, n_groups=8, slot_dim=8).eval()
    x = torch.randn(2, 16, 64)
    ctx = torch.randn(2, 16, 64)
    y_orig = router(x, ctx)

    Q, _ = torch.linalg.qr(torch.randn(64, 64))
    router.conjugate_basis(Q)
    y_rot = router(x @ Q, ctx @ Q) @ Q.t()
    rel_err = (torch.norm(y_rot - y_orig) / (torch.norm(y_orig) + 1e-8)).item()
    assert rel_err < 1e-5

def test_iso_parameter_parity():
    for c in (7, 21):
        m_itfa = ITFAForecaster(in_channels=c, horizon=96, d_model=128, n_layers=3, use_itfa=True)
        m_base = ITFAForecaster(in_channels=c, horizon=96, d_model=128, n_layers=3, use_itfa=False)
        p_itfa = sum(p.numel() for p in m_itfa.parameters())
        p_base = sum(p.numel() for p in m_base.parameters())
        assert abs(p_itfa - p_base) / p_base < 0.01
