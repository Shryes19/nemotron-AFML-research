"""Unit tests for D2's collapse guard (vendored SADL + SIGReg). CPU only, random tensors."""
import pytest

torch = pytest.importorskip("torch")

from jepa.d2.collapse_guard import (  # noqa: E402
    CollapseGuard, centered_energy_fraction, collapse_label,
)
from jepa.d2.third_party import CanonicalCapacityMatching, SIGReg  # noqa: E402

B, T, D = 64, 2, 16   # 128 rows >= d + 1, as D2 will use


def healthy(seed=0, d=D):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, d, generator=g)


def collapsed(seed=1, d=D):
    """Every row is one shared vector plus tiny noise (what encoder collapse looks like)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(d, generator=g) * 3 + torch.randn(B, T, d, generator=g) * 0.01


def guard(**kw):
    return CollapseGuard(num_proj=256, **kw)


# ---- vendored code behaves like upstream (ported from SADL tests/test_sadl_collapse_reference.py)

def test_sigreg_reference_scales_with_batch():
    reg = SIGReg(knots=17, num_proj=64)
    torch.manual_seed(0)
    small = reg(torch.zeros(4, 16, 16))
    torch.manual_seed(0)
    large = reg(torch.zeros(4, 64, 16))
    torch.testing.assert_close(large, 4 * small)


def test_collapse_reference_recomputed_when_batch_changes():
    def make():
        return CanonicalCapacityMatching(SIGReg(knots=17, num_proj=64), output_weight=0.015,
                                         bridge_weight=0.01, ridge=1e-3, snr=9.0,
                                         mode="reference_excitation_free_energy", demand_alpha=0.5)

    def batch(size):
        return torch.randn(size, 4, 16) * 0.05 + 3.0, torch.randn(4, size, 16)

    torch.manual_seed(3072)
    reused = make()
    reused(*batch(64))
    h, z = batch(16)
    torch.manual_seed(1)
    after = reused(h, z)
    torch.manual_seed(1)
    fresh = make()(h, z)
    for key in ("output_collapse_reference", "external_demand", "target_capacity", "loss"):
        torch.testing.assert_close(after[key], fresh[key], msg=key)


# ---- the behaviour D2 relies on (spec section 3, step 1)

def test_collapsed_encoder_turns_bridge_on():
    z = healthy()
    m = guard()(collapsed(), z, step=0)["metrics"]
    assert m["input_centered_energy_fraction"] < 0.05        # f_H says collapsed
    assert m["input_capacity"] < 0.01                         # supply k ~ 0
    assert m["target_capacity"] > 0.5                         # healthy z sets a real demand q
    assert m["bridge_active"] == 1.0
    assert m["rvp_loss"] > 0.1                                # S > 0


def test_healthy_encoder_leaves_bridge_off():
    h = healthy()
    m = guard()(h, h.clone(), step=0)["metrics"]              # z carries all of h
    assert m["input_centered_energy_fraction"] > 0.9
    assert m["bridge_active"] == 0.0
    assert m["rvp_loss"] == 0.0                               # S = 0


def test_no_demand_while_z_itself_is_collapsed():
    """SIGReg must fix z first; the bridge only asks h to match a healthy z."""
    c = collapsed()
    m = guard()(c, c.clone(), step=0)["metrics"]
    assert m["target_capacity"] == 0.0
    assert m["rvp_loss"] == 0.0


def test_bridge_gradient_reaches_only_the_encoder():
    """S uses sg(z): z's gradient must equal the SIGReg-only gradient."""
    h = collapsed().requires_grad_()
    z = healthy().requires_grad_()
    guard(use_sadl=True)(h, z, step=5)["loss"].backward()
    assert h.grad is not None and h.grad.abs().sum() > 0      # bridge pushes the encoder
    z_only = healthy().requires_grad_()
    guard(use_sadl=False)(collapsed(), z_only, step=5)["loss"].backward()
    torch.testing.assert_close(z.grad, z_only.grad)


def test_sigreg_not_counted_twice():
    h = healthy()
    with_sadl = guard(use_sadl=True)(h, h.clone(), step=3)
    alone = guard(use_sadl=False)(h, h.clone(), step=3)
    # bridge is off here, so both losses are lambda_D * SIGReg(z) with the same directions
    torch.testing.assert_close(with_sadl["loss"], alone["loss"])


def test_directions_fixed_per_step_and_rng_untouched():
    g, h = guard(), healthy()
    a = g(h, h.clone(), step=7)["metrics"]["sigreg_loss"]
    b = g(h, h.clone(), step=7)["metrics"]["sigreg_loss"]
    c = g(h, h.clone(), step=8)["metrics"]["sigreg_loss"]
    torch.testing.assert_close(a, b)
    assert not torch.equal(a, c)
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    g(h, h.clone(), step=9)
    torch.testing.assert_close(torch.rand(3), expected)       # data/dropout stream unchanged


def test_too_few_rows_is_refused():
    h = torch.randn(32, 2, 128)                               # 64 rows, d = 128
    with pytest.raises(ValueError, match="rows - 1 >= d"):
        guard()(h, h.clone(), step=0)


def test_energy_fraction_and_labels():
    assert centered_energy_fraction(collapsed()) < 0.05
    assert centered_energy_fraction(healthy()) > 0.9
    assert collapse_label(0.01) == "collapsed"
    assert collapse_label(0.2) == "degraded"
    assert collapse_label(0.7) == "normal"
