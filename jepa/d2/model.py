"""D2: JEPA world model with a trainable text encoder (design agreed 22 Dec 2026).

    text --encoder (ModernBERT, trained)--> token states [N, L, hidden]
         --slot pooler (K learned queries)--> [N, K, hidden]
         --neck Linear(hidden -> d)--> H [N, K, d]            (encoder output, SADL's "h")
         --projector (SADL MLP: d->2048, BN, GELU, 2048->d)--> Z [N, K, d]

    (Z_t, action tokens, admissible flag) --transformer predictor--> Z_hat_{t+1} [N, K, d]
    loss = MSE(Z_hat_{t+1}, Z_{t+1}) with the LIVE target (no stop-grad, no EMA; LeWM/SADL)
           + collapse guard (SIGReg on Z, SADL bridge on (H, sg Z)), see collapse_guard.py

The encoder is any Hugging Face encoder whose forward returns last_hidden_state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class D2Config:
    slots: int = 8              # K
    dim: int = 64               # d of H and Z (SADL needs rows - 1 >= d)
    proj_hidden: int = 2048     # SADL projector width
    pred_width: int = 256       # predictor transformer width
    pred_depth: int = 4         # sweep {2, 4, 6} at n = 256
    pred_heads: int = 8
    pred_dropout: float = 0.1
    pool_heads: int = 8
    proj_norm: str = "layer"    # "batch" (SADL's projector) | "layer" (no cross-sample coupling)
    teacher_dim: int = 0        # > 0: linear head flat Z -> frozen teacher space (NV-Embed, 4096)


class SlotPooler(nn.Module):
    """K learned queries attend over the token states (padding masked out)."""

    def __init__(self, hidden: int, slots: int, heads: int):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(slots, hidden) * hidden ** -0.5)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q = self.queries.unsqueeze(0).expand(tokens.size(0), -1, -1).to(tokens.dtype)
        out, _ = self.attn(q, tokens, tokens, key_padding_mask=~mask.bool(), need_weights=False)
        return self.norm(out)


class Projector(nn.Module):
    """SADL's projector: Linear(d, 2048) -> BatchNorm1d -> GELU -> Linear(2048, d), per row.

    norm="layer" swaps BatchNorm for LayerNorm: BatchNorm mixes statistics across the rows of
    a batch (which hold the obs AND the next obs of the same transitions) and behaves
    differently in eval mode (running statistics); LayerNorm does neither.
    """

    def __init__(self, dim: int, hidden: int, norm: str = "batch"):
        super().__init__()
        if norm not in ("batch", "layer"):
            raise ValueError(f"unknown projector norm {norm}")
        layer = nn.BatchNorm1d(hidden) if norm == "batch" else nn.LayerNorm(hidden)
        self.net = nn.Sequential(nn.Linear(dim, hidden), layer, nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        shape = h.shape
        return self.net(h.reshape(-1, shape[-1])).reshape(shape)


class Predictor(nn.Module):
    """Transformer over [K state slots ; flag token ; action tokens] -> K next-state slots."""

    def __init__(self, cfg: D2Config, hidden: int):
        super().__init__()
        w = cfg.pred_width
        self.slots = cfg.slots
        self.state_in = nn.Linear(cfg.dim, w)
        self.slot_pos = nn.Parameter(torch.zeros(cfg.slots, w))
        self.action_in = nn.Linear(hidden, w)
        self.action_type = nn.Parameter(torch.zeros(w))
        # admissible flag, as in old D and F: 0 = no usable list, 1 = not allowed, 2 = allowed
        self.flag = nn.Embedding(3, w)
        layer = nn.TransformerEncoderLayer(w, cfg.pred_heads, 4 * w, cfg.pred_dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, cfg.pred_depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(w)
        self.out = nn.Linear(w, cfg.dim)

    def forward(self, z: torch.Tensor, action_tokens: torch.Tensor, action_mask: torch.Tensor,
                flag: torch.Tensor) -> torch.Tensor:
        n = z.size(0)
        state = self.state_in(z) + self.slot_pos
        flag_tok = self.flag(flag).unsqueeze(1)
        act = self.action_in(action_tokens.to(state.dtype)) + self.action_type
        x = torch.cat([state, flag_tok, act], dim=1)
        keep = torch.cat([torch.ones(n, self.slots + 1, dtype=torch.bool, device=z.device),
                          action_mask.bool()], dim=1)
        x = self.blocks(x, src_key_padding_mask=~keep)
        return self.out(self.norm(x[:, : self.slots]))


class D2Model(nn.Module):
    def __init__(self, encoder: nn.Module, cfg: D2Config | None = None):
        super().__init__()
        self.cfg = cfg or D2Config()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.pooler = SlotPooler(hidden, self.cfg.slots, self.cfg.pool_heads)
        self.neck = nn.Linear(hidden, self.cfg.dim)
        self.projector = Projector(self.cfg.dim, self.cfg.proj_hidden, self.cfg.proj_norm)
        self.predictor = Predictor(self.cfg, hidden)
        # Teacher head (D2 v2): maps flat Z [N, K*d] into the frozen NV-Embed space, so the
        # trainable encoder inherits the 7B embedder's geometry (old D's space) on budget rows.
        self.teacher_head = (nn.Linear(self.cfg.slots * self.cfg.dim, self.cfg.teacher_dim)
                             if self.cfg.teacher_dim > 0 else None)

    def to_teacher(self, z: torch.Tensor) -> torch.Tensor:
        """[N, K, d] -> unit vectors [N, teacher_dim] in the teacher's space."""
        if self.teacher_head is None:
            raise RuntimeError("model has no teacher head (teacher_dim = 0)")
        out = self.teacher_head(z.reshape(z.size(0), -1).float())
        return torch.nn.functional.normalize(out, dim=-1)

    def tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Return (H, Z), each [N, K, d]."""
        h = self.neck(self.pooler(self.tokens(input_ids, attention_mask), attention_mask))
        return h, self.projector(h.float())

    def predict(self, z: torch.Tensor, action_ids: torch.Tensor, action_mask: torch.Tensor,
                flag: torch.Tensor) -> torch.Tensor:
        return self.predictor(z, self.tokens(action_ids, action_mask), action_mask, flag)


def flag_ids(features: list[list[float]]) -> torch.Tensor:
    """Map jepa.training.features.action_features output [is_adm, has_list] to 0/1/2."""
    return torch.tensor([0 if has == 0 else (2 if adm else 1) for adm, has in features])
