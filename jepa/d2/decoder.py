"""Lightweight decoder for D2: SmolLM2-135M reading the predicted slots.

Recipe from the PRH paper's LLM decoder (Balestriero and LeCun; spec section 2.6):
    c  = normalize(z - mu)                     mu = EMA of z (momentum 0.01), training only
    c' = normalize(c + sigma * eps / sqrt(D))  training only, eps ~ N(0, I)
    soft prompt = Linear(D -> width) -> GELU -> Linear(width -> P * width)   (P = 10 tokens)
Matched noise: sigma = sqrt(1 / c_res^2 - 1), where c_res is the validation cosine between
predicted and true (centred, normalised) next-state vectors.

By default the decoder never sees the observation or the action (design rule 1), so every detail
it writes must come from D2's latent. The optional context tokens carry a retrieved budget text, or
(test of 26 Dec, train.DEC_READS) the current observation, always next to a control without the latent.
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

    def _prompt(self, z: torch.Tensor, noise: bool, ctx_ids: torch.Tensor | None,
                ctx_mask: torch.Tensor | None):
        """Soft prefix from z, optionally followed by LEFT-padded context tokens (D2 v2:
        the text of a retrieved budget next-state). Returns (embeddings, attention mask)."""
        pre = self.prefix(z, noise=noise)
        mask = torch.ones(pre.shape[:2], dtype=torch.long, device=pre.device)
        if ctx_ids is None:
            return pre, mask
        ctx = self.lm.get_input_embeddings()(ctx_ids)
        return torch.cat([pre, ctx], dim=1), torch.cat([mask, ctx_mask.long()], dim=1)

    def _body(self, inputs_embeds, attention_mask, **kw):
        """The LM without its output head (last hidden states), so logits can be made only where
        they are needed: with a long observation as context, logits for every position would not
        fit in 12 GB (batch x tokens x 49k vocabulary)."""
        return self.lm.base_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kw)

    def forward(self, z: torch.Tensor, target_ids: torch.Tensor,
                target_mask: torch.Tensor, ctx_ids: torch.Tensor | None = None,
                ctx_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Teacher-forced LM loss on the target text (z should be the detached TRUE next state).
        Same value as the LM's own loss with -100 on the prompt, but logits only for the target."""
        pre, pmask = self._prompt(z, self.training, ctx_ids, ctx_mask)
        emb = self.lm.get_input_embeddings()(target_ids)
        inputs = torch.cat([pre, emb], dim=1)
        mask = torch.cat([pmask.to(target_mask.dtype), target_mask], dim=1)
        hidden = self._body(inputs, mask).last_hidden_state
        p, t = pre.size(1), target_ids.size(1)
        logits = self.lm.get_output_embeddings()(hidden[:, p - 1:p + t - 1]).float()
        labels = target_ids.masked_fill(target_mask == 0, -100)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def generate(self, z: torch.Tensor, eos_id: int, max_new_tokens: int = 128,
                 ctx_ids: torch.Tensor | None = None,
                 ctx_mask: torch.Tensor | None = None) -> list[list[int]]:
        """Greedy decoding from the prefix (and context). Returns token ids per row (EOS removed)."""
        pre, mask = self._prompt(z, False, ctx_ids, ctx_mask)
        n = pre.size(0)
        out = self._body(pre, mask, use_cache=True)
        head = self.lm.get_output_embeddings()
        past, logits = out.past_key_values, head(out.last_hidden_state[:, -1])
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
            mask = torch.cat([mask, torch.ones(n, 1, dtype=mask.dtype, device=mask.device)], dim=1)
            out = self._body(emb(nxt).unsqueeze(1), mask, past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, head(out.last_hidden_state[:, -1])
        return ids


def cosine_after_centering(z_hat: torch.Tensor, z_true: torch.Tensor,
                           mu: torch.Tensor | None = None) -> float:
    """Mean cosine between predicted and true vectors after the decoder's centring (c_res)."""
    a = z_hat.reshape(z_hat.size(0), -1).float()
    b = z_true.reshape(z_true.size(0), -1).float()
    mu = b.mean(0) if mu is None else mu
    return float(F.cosine_similarity(a - mu, b - mu, dim=-1).mean())
