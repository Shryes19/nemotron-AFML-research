"""Lightweight decoder for D2: SmolLM2-135M reading ONLY the predicted slots.

Recipe from the PRH paper's LLM decoder (Balestriero and LeCun; spec section 2.6):
    c  = normalize(z - mu)                     mu = EMA of z (momentum 0.01), training only
    c' = normalize(c + sigma * eps / sqrt(D))  training only, eps ~ N(0, I)
    soft prompt = Linear(D -> width) -> GELU -> Linear(width -> P * width)   (P = 10 tokens)
Matched noise: sigma = sqrt(1 / c_res^2 - 1), where c_res is the validation cosine between
predicted and true (centred, normalised) next-state vectors.

The decoder never sees the observation or the action (design rule 1), so every detail it
writes must come from D2's latent.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


SIGMA_MAX = 4.0   # top of the PRH sweep (0.5 to 4); a near-zero c_res means the predictor failed


def matched_sigma(c_res: float, cap: float = SIGMA_MAX) -> float:
    """sigma such that cos(c, c') ~= c_res, i.e. (1 + sigma^2)^(-1/2) = c_res, capped at `cap`."""
    c_res = min(max(float(c_res), 1e-3), 1.0)
    return min(math.sqrt(max(c_res ** -2 - 1.0, 0.0)), cap)


class SlotDecoder(nn.Module):
    def __init__(self, lm: nn.Module, cond_dim: int, prefix_tokens: int = 10,
                 ema_momentum: float = 0.01):
        super().__init__()
        self.lm = lm
        width = lm.config.hidden_size
        self.prefix_tokens = prefix_tokens
        self.width = width
        self.ema_momentum = ema_momentum
        self.sigma = 0.0
        self.to_prefix = nn.Sequential(nn.Linear(cond_dim, width), nn.GELU(),
                                       nn.Linear(width, prefix_tokens * width))
        self.register_buffer("mu", torch.zeros(cond_dim))
        self.register_buffer("mu_ready", torch.tensor(False))

    def condition(self, z: torch.Tensor, noise: bool) -> torch.Tensor:
        """z: [N, K, d] (or [N, D]) -> unit vectors [N, D]."""
        flat = z.reshape(z.size(0), -1).float()
        if self.training:
            with torch.no_grad():
                batch_mean = flat.mean(0)
                if not bool(self.mu_ready):
                    self.mu.copy_(batch_mean)
                    self.mu_ready.fill_(True)
                else:
                    self.mu.mul_(1 - self.ema_momentum).add_(self.ema_momentum * batch_mean)
        c = F.normalize(flat - self.mu, dim=-1)
        if noise and self.sigma > 0:
            c = F.normalize(c + self.sigma * torch.randn_like(c) / math.sqrt(c.size(-1)), dim=-1)
        return c

    def prefix(self, z: torch.Tensor, noise: bool) -> torch.Tensor:
        c = self.condition(z, noise)
        dtype = self.lm.get_input_embeddings().weight.dtype
        return self.to_prefix(c).view(z.size(0), self.prefix_tokens, self.width).to(dtype)

    def forward(self, z: torch.Tensor, target_ids: torch.Tensor,
                target_mask: torch.Tensor) -> torch.Tensor:
        """Teacher-forced LM loss on the target text (z should be the detached TRUE next state)."""
        pre = self.prefix(z, noise=self.training)
        emb = self.lm.get_input_embeddings()(target_ids)
        inputs = torch.cat([pre, emb], dim=1)
        mask = torch.cat([torch.ones(pre.shape[:2], dtype=target_mask.dtype,
                                     device=target_mask.device), target_mask], dim=1)
        labels = target_ids.masked_fill(target_mask == 0, -100)
        labels = torch.cat([torch.full(pre.shape[:2], -100, dtype=labels.dtype,
                                       device=labels.device), labels], dim=1)
        return self.lm(inputs_embeds=inputs, attention_mask=mask, labels=labels).loss

    @torch.no_grad()
    def generate(self, z: torch.Tensor, eos_id: int, max_new_tokens: int = 128) -> list[list[int]]:
        """Greedy decoding from the prefix only. Returns token ids per row (EOS removed)."""
        pre = self.prefix(z, noise=False)
        n = pre.size(0)
        out = self.lm(inputs_embeds=pre, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1]
        done = torch.zeros(n, dtype=torch.bool, device=pre.device)
        ids: list[list[int]] = [[] for _ in range(n)]
        emb = self.lm.get_input_embeddings()
        for _ in range(max_new_tokens):
            nxt = logits.argmax(-1)
            for i in range(n):
                if not done[i]:
                    if int(nxt[i]) == eos_id:
                        done[i] = True
                    else:
                        ids[i].append(int(nxt[i]))
            if bool(done.all()):
                break
            out = self.lm(inputs_embeds=emb(nxt).unsqueeze(1), past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1]
        return ids


def cosine_after_centering(z_hat: torch.Tensor, z_true: torch.Tensor,
                           mu: torch.Tensor | None = None) -> float:
    """Mean cosine between predicted and true vectors after the decoder's centring (c_res)."""
    a = z_hat.reshape(z_hat.size(0), -1).float()
    b = z_true.reshape(z_true.size(0), -1).float()
    mu = b.mean(0) if mu is None else mu
    return float(F.cosine_similarity(a - mu, b - mu, dim=-1).mean())
