"""Collapse guard for D2: SIGReg alone, or SIGReg + SADL's supply regularizer.

D2 trains its own text encoder, so it can collapse (every observation maps to
nearly the same vector). This module wraps the vendored SADL code with the
exact settings from the SADL repository (commit 193a506) and the D2 spec
(/mnt/project-files/research/d2_sadl_prh_spec.md, sections 1.3 and 1.6).

Shapes used throughout:
    h: [B, T, d_h]  encoder's pooled vector (before the projector), batch first
    z: [B, T, d_z]  projector output, batch first (transposed inside, as in SADL)
For single transitions T = 2 (obs and next obs).

Usage:
    guard = CollapseGuard(use_sadl=True)
    out = guard(h, z, step)          # call every training step
    loss = task_loss + out["loss"]
    log(out["metrics"])
"""

from __future__ import annotations

import torch
from torch import nn

from .third_party import CanonicalCapacityMatching, SIGReg

# Values from SADL's code (spec section 1.3).
SADL_MODE = "reference_excitation_free_energy"
SADL_SNR = 9.0            # gamma
SADL_RIDGE = 1e-3         # rho
SADL_DEMAND_ALPHA = 0.5   # alpha
SADL_BRIDGE_WEIGHT = 0.01  # lambda_S when the output regularizer is SIGReg
SIGREG_WEIGHT = 0.03      # lambda_D, single task; sweep {0.015, 0.03, 0.06}
SIGREG_KNOTS = 17
SIGREG_NUM_PROJ = 1024

# Collapse labels on f_H = tr(Cov H) / E[H^2] (SADL RESULTS, spec 1.5).
COLLAPSED_BELOW = 0.05
DEGRADED_BELOW = 0.5

# Metrics to log every step (spec 1.6, point 5).
LOG_KEYS = (
    "input_centered_energy_fraction",   # f_H
    "output_centered_energy_fraction",  # f_Z
    "canonical_capacity",               # k_tr
    "input_capacity",                   # k_exc
    "target_capacity",                  # q (demand)
    "bridge_active",
    "sigreg_loss",
    "rvp_loss",                         # lambda_S * S
)


def centered_energy_fraction(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """f = tr(Cov) / E[x^2] over all rows. Near 0 means every row is almost the same."""
    flat = values.reshape(-1, values.size(-1)).float()
    centered = flat - flat.mean(dim=0, keepdim=True)
    variance = centered.square().mean(dim=0).mean()
    energy = flat.square().mean().clamp_min(eps)
    return (variance / energy).clamp(0.0, 1.0)


def collapse_label(f_h: float) -> str:
    """SADL's per-seed label from f_H on a fixed probe set.

    SADL also calls a run "over-regularized" when f_H >= 0.5 but task success is
    below 30%; that needs a task score, so it is decided outside this function.
    """
    if f_h < COLLAPSED_BELOW:
        return "collapsed"
    if f_h < DEGRADED_BELOW:
        return "degraded"
    return "normal"


class CollapseGuard(nn.Module):
    """SIGReg on z, plus (optionally) SADL's supply regularizer on (h, sg(z))."""

    def __init__(
        self,
        *,
        use_sadl: bool = True,
        sigreg_weight: float = SIGREG_WEIGHT,
        bridge_weight: float = SADL_BRIDGE_WEIGHT,
        num_proj: int = SIGREG_NUM_PROJ,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.use_sadl = use_sadl
        self.sigreg_weight = float(sigreg_weight)
        self.seed = int(seed)
        sigreg = SIGReg(knots=SIGREG_KNOTS, num_proj=num_proj)
        if use_sadl:
            # SIGReg is computed inside SADL (output_weight = lambda_D), so it is
            # never added twice.
            self.reg = CanonicalCapacityMatching(
                sigreg,
                output_weight=self.sigreg_weight,
                bridge_weight=bridge_weight,
                ridge=SADL_RIDGE,
                snr=SADL_SNR,
                mode=SADL_MODE,
                demand_alpha=SADL_DEMAND_ALPHA,
            )
        else:
            self.reg = sigreg

    def forward(self, h: torch.Tensor, z: torch.Tensor, step: int) -> dict:
        if h.ndim != 3 or z.ndim != 3 or h.shape[:2] != z.shape[:2]:
            raise ValueError(f"h and z must be [B, T, d] with the same B, T; got "
                             f"{tuple(h.shape)} and {tuple(z.shape)}")
        rows = h.shape[0] * h.shape[1]
        if self.use_sadl and rows - 1 < max(h.shape[-1], z.shape[-1]):
            raise ValueError(f"SADL needs rows - 1 >= d (rows = B*T = {rows}, "
                             f"d_h = {h.shape[-1]}, d_z = {z.shape[-1]}). "
                             "Lower d or raise the batch size.")
        # Same random directions for a given step, without disturbing the
        # data/dropout random stream; fp32 with autocast off (SADL engine.py).
        devices = [h.device.index] if h.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed + 1_000_000 + step)
            with torch.autocast(device_type=h.device.type, enabled=False):
                z_tbd = z.float().transpose(0, 1)
                if self.use_sadl:
                    out = self.reg(h.float(), z_tbd)
                    loss = out["loss"]
                    metrics = {k: out[k].detach() for k in LOG_KEYS}
                else:
                    sig = self.reg(z_tbd)
                    loss = self.sigreg_weight * sig
                    metrics = {
                        "input_centered_energy_fraction": centered_energy_fraction(h.detach()),
                        "output_centered_energy_fraction": centered_energy_fraction(z.detach()),
                        "sigreg_loss": sig.detach(),
                    }
        return {"loss": loss, "metrics": metrics}
