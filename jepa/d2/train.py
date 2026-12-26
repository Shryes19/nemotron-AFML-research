"""D2 training: stage 1 = JEPA (encoder + predictor + collapse guard), stage 2 = decoder.

Stage 1, one step on a batch of B transitions (obs, action, next obs):
    texts      obs (B) + reshuffled view of obs (B)      -> one encoder pass (long texts)
               next obs (B) + action (B)                 -> one encoder pass (short texts)
    H, Z       slots for obs, view and next obs          [B, K, d] each
    Z_hat      predictor(Z_obs, action) and predictor(Z_view, action)
    loss       MSE(Z_hat, Z_next) averaged over both, with the LIVE target (no stop-grad)
               + guard(h = [H_obs | H_view | H_next], z = [Z_obs | Z_view | Z_next])
               (+ joint ablation only: w * decoder loss on the live Z_next)
    clip grad norm at 1.0 every step (never skipped: SIGReg alone is fragile on text)

Stage 2 (main D2): freeze the JEPA, measure c_res on tuning rows, set the matched noise,
train the decoder on detached TRUE next-state slots of the budget rows only.
"""

from __future__ import annotations

import contextlib
import math
import random
import time
from dataclasses import asdict, dataclass

import torch

from jepa.training.features import action_features

from .collapse_guard import CollapseGuard
from .data import BudgetView, batches, steps_for
from .decoder import SlotDecoder, cosine_after_centering, matched_sigma
from .model import D2Model, flag_ids
from .views import reshuffled_view


@dataclass
class TrainConfig:
    batch_size: int = 32          # 64 overflowed the 12 GB card at n = 1024 (pilot, 22 Dec)
    epochs: float = 64.0          # run 3 (23 Dec): 16 -> 32 -> 64 epochs kept improving held-out exact match
    min_steps: int = 300          # pilot 22 Dec: n=32 plateaus by ~200-300 steps
    lr_encoder: float = 2e-5      # pretrained ModernBERT
    lr_heads: float = 2e-4        # pooler, neck, projector, predictor (SADL's lr)
    guard_pool_slots: bool = True
    contrastive_weight: float = 0.0   # > 0: InfoNCE "pick the real next state from the batch"
    contrastive_temp: float = 0.1
    contrastive_kind: str = "infonce" # "infonce" (all batch negatives) | "triplet" (hardest negative)
    triplet_margin: float = 0.2  # guard rows per time = B*K (slots as samples) instead of B
    weight_decay: float = 1e-3    # SADL
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    max_obs_tokens: int = 1024
    max_short_tokens: int = 160
    use_sadl: bool = True
    sigreg_weight: float = 0.03   # sweep {0.015, 0.03, 0.06}
    use_views: bool = True
    joint_decoder_weight: float = 0.0   # > 0 only for the joint ablation
    # D2 v2 (24 Dec): distil the frozen NV-Embed space (old D's encoder) into the trainable one.
    # Cosine loss between teacher_head(Z) and the cached NV-Embed vector of the same text, for
    # the true next obs, the predicted next obs and (teacher_obs) the current obs. Budget rows only.
    teacher_weight: float = 0.0
    teacher_obs: bool = True
    # decoder stage
    dec_steps: int = 2000         # overnight 2: 2000 > 1000 > 300 at n = 1024, no change at 256
                                  # (train_d2.py uses 300 for n <= 256 unless --dec-steps is given)
    dec_lr: float = 3e-5          # PRH LLM decoder
    dec_lr_prefix: float = 1e-3
    dec_batch_size: int = 32
    dec_max_tokens: int = 128
    dec_noise: str = "none"       # "matched" | "none"; overnight 22 Dec: matched did not help
    # D2 v2: what the decoder is trained on. "true": encoder(next obs) (original); "pred": the
    # predictor's output for the budget rows (what it reads at test time); "mix": 50/50 per batch.
    dec_input: str = "true"
    # D2 v2: retrieval-augmented decoder. The decoder also reads the text of the nearest budget
    # next-state (chosen by the latent, never the observation) and learns to edit it, so it can
    # go past the lookup's reach ceiling. Training uses the nearest OTHER budget row.
    dec_retrieve: bool = False
    # 26 Dec: decoders that also read the current observation (DEC_READS below)
    dec_ctx_tokens: int = 1024
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def autocast(device: str):
    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def tokenize(tok, texts: list[str], max_len: int, device: str):
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def cosine_schedule(step: int, total: int, warmup_frac: float) -> float:
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def make_optimizer(model: D2Model, cfg: TrainConfig) -> torch.optim.Optimizer:
    enc = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc}
    heads = [p for p in model.parameters() if id(p) not in enc_ids]
    return torch.optim.AdamW([{"params": enc, "lr": cfg.lr_encoder},
                              {"params": heads, "lr": cfg.lr_heads}],
                             weight_decay=cfg.weight_decay)


def triplet_hard(pred: torch.Tensor, target: torch.Tensor, target_texts: list[str],
                 margin: float = 0.2) -> torch.Tensor:
    """Triplet loss with the hardest in-batch negative (cosine over flattened slots):
    max(0, margin - cos(pred, own target) + max cos(pred, other target)). Rows with the same
    next-state text are not negatives."""
    a = torch.nn.functional.normalize(pred.reshape(pred.size(0), -1), dim=-1)
    b = torch.nn.functional.normalize(target.reshape(target.size(0), -1), dim=-1)
    sim = a @ b.T
    pos = sim.diagonal()
    same = torch.tensor([[x == y for y in target_texts] for x in target_texts], device=pred.device)
    neg = sim.masked_fill(same, float("-inf")).max(dim=1).values
    ok = torch.isfinite(neg)                      # a row may have no valid negative
    if not ok.any():
        return sim.sum() * 0
    return torch.relu(margin - pos[ok] + neg[ok]).mean()


def info_nce(pred: torch.Tensor, target: torch.Tensor, target_texts: list[str],
             temp: float = 0.1) -> torch.Tensor:
    """InfoNCE over the batch: each predicted next state must be closest (cosine over the
    flattened slots) to its own true next state. Rows whose next-state TEXT is identical are
    not counted as negatives (they are the same answer)."""
    a = torch.nn.functional.normalize(pred.reshape(pred.size(0), -1), dim=-1)
    b = torch.nn.functional.normalize(target.reshape(target.size(0), -1), dim=-1)
    logits = a @ b.T / temp
    same = torch.tensor([[x == y for y in target_texts] for x in target_texts], device=pred.device)
    eye = torch.eye(len(target_texts), dtype=torch.bool, device=pred.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))
    return torch.nn.functional.cross_entropy(logits, torch.arange(len(target_texts), device=pred.device))


def jepa_loss(model: D2Model, guard: CollapseGuard, enc_tok, rows_items: list[dict], step: int,
              cfg: TrainConfig, rng: random.Random, device: str,
              decoder: SlotDecoder | None = None, dec_tok=None,
              rows: list[int] | None = None, teacher: dict | None = None
              ) -> tuple[torch.Tensor, dict]:
    obs = [t["obs"] for t in rows_items]
    acts = [t["action"] for t in rows_items]
    nxt = [t["obs_next"] for t in rows_items]
    b = len(obs)
    long_texts = obs + ([reshuffled_view(o, rng) for o in obs] if cfg.use_views else [])
    flags = flag_ids([action_features(o, a) for o, a in zip(obs, acts)]).to(device)
    with autocast(device):
        ids, mask = tokenize(enc_tok, long_texts, cfg.max_obs_tokens, device)
        h_long = model.neck(model.pooler(model.tokens(ids, mask), mask))
        sids, smask = tokenize(enc_tok, nxt + acts, cfg.max_short_tokens, device)
        tok_short = model.tokens(sids, smask)
        h_next = model.neck(model.pooler(tok_short[:b], smask[:b]))
        act_tok, act_mask = tok_short[b:], smask[b:]
        # one projector call over obs, view and next obs, so BatchNorm sees all rows (as SADL)
        h_rows = torch.cat([h_long, h_next], dim=0).float()
        z_rows = model.projector(h_rows)
        z_next = z_rows[-b:]
        sources = [z_rows[i * b:(i + 1) * b] for i in range(len(long_texts) // b)]
        preds = [model.predictor(z, act_tok, act_mask, flags).float() for z in sources]
        pred = sum((p - z_next.float()).square().mean() for p in preds) / len(preds)
    nce = None
    if cfg.contrastive_weight > 0:
        fn = ((lambda p: triplet_hard(p, z_next.float(), nxt, cfg.triplet_margin))
              if cfg.contrastive_kind == "triplet"
              else (lambda p: info_nce(p, z_next.float(), nxt, cfg.contrastive_temp)))
        nce = sum(fn(p) for p in preds) / len(preds)
    z_preds = preds
    # guard input: [B, T*K, d] with T = (obs, view, next obs)
    t = h_rows.size(0) // b
    if cfg.guard_pool_slots:
        # [B, T, K, d] -> [B*K, T, d]: each of the T texts gets B*K samples for SIGReg
        def pooled(x):
            x = torch.stack([x[i * b:(i + 1) * b] for i in range(t)], dim=1)
            return x.permute(0, 2, 1, 3).reshape(b * x.size(2), t, x.size(-1))
        h_all, z_all = pooled(h_rows), pooled(z_rows)
    else:
        h_all = torch.cat([h_rows[i * b:(i + 1) * b] for i in range(t)], dim=1)
        z_all = torch.cat([z_rows[i * b:(i + 1) * b] for i in range(t)], dim=1)
    g = guard(h_all.float(), z_all.float(), step)
    loss = pred + g["loss"]
    metrics = {"pred_loss": pred.detach(), **g["metrics"]}
    if nce is not None:
        loss = loss + cfg.contrastive_weight * nce
        metrics["nce_loss"] = nce.detach()
    if teacher is not None and cfg.teacher_weight > 0:
        if rows is None:
            raise ValueError("teacher loss needs the batch's buffer row ids")
        idx = torch.as_tensor(rows, device=device)
        t_next = teacher["next"][idx]
        def miss(z, t):   # 1 - cosine in the teacher space, batch mean
            return (1 - (model.to_teacher(z) * t).sum(-1)).mean()
        parts = [miss(z_next, t_next)] + [miss(zp, t_next) for zp in z_preds]
        if cfg.teacher_obs and teacher.get("obs") is not None:
            parts.append(miss(sources[0], teacher["obs"][idx]))
        t_loss = sum(parts) / len(parts)
        loss = loss + cfg.teacher_weight * t_loss
        metrics["teacher_loss"] = t_loss.detach()
    if decoder is not None and cfg.joint_decoder_weight > 0:
        tids, tmask = tokenize(dec_tok, [t + (dec_tok.eos_token or "") for t in nxt],
                               cfg.dec_max_tokens, device)
        with autocast(device):
            dec = decoder(z_next, tids, tmask)
        loss = loss + cfg.joint_decoder_weight * dec
        metrics["joint_decoder_loss"] = dec.detach()
    return loss, metrics


def train_jepa(model: D2Model, enc_tok, view: BudgetView, cfg: TrainConfig, device: str,
               log=print, decoder: SlotDecoder | None = None, dec_tok=None,
               eval_fn=None, eval_every: int = 0, teacher: dict | None = None) -> list[dict]:
    """eval_fn(model) -> dict is called every `eval_every` steps and at the end (pilot mode)."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    guard = CollapseGuard(use_sadl=cfg.use_sadl, sigreg_weight=cfg.sigreg_weight,
                          seed=cfg.seed).to(device)
    params = list(model.parameters()) + (list(decoder.parameters()) if decoder is not None
                                         and cfg.joint_decoder_weight > 0 else [])
    opt = make_optimizer(model, cfg)
    if decoder is not None and cfg.joint_decoder_weight > 0:
        opt.add_param_group({"params": list(decoder.parameters()), "lr": cfg.dec_lr})
    base = [g["lr"] for g in opt.param_groups]
    total = steps_for(len(view), cfg.batch_size, cfg.epochs, cfg.min_steps)
    stream = batches(view, cfg.batch_size, cfg.seed)
    history = []
    model.train()
    t_start = time.time()
    for step in range(total):
        scale = cosine_schedule(step, total, cfg.warmup_frac)
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * scale
        batch_rows = next(stream)
        items = [view.get(r) for r in batch_rows]
        loss, metrics = jepa_loss(model, guard, enc_tok, items, step, cfg, rng, device,
                                  decoder, dec_tok, rows=batch_rows, teacher=teacher)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        row = {"step": step, "loss": float(loss.detach()), "grad_norm": float(gnorm),
               "seconds": round(time.time() - t_start, 2),
               **{k: float(v) for k, v in metrics.items()}}
        if eval_fn is not None and eval_every and ((step + 1) % eval_every == 0 or step == total - 1):
            row["eval"] = eval_fn(model)
            model.train()
            log(f"eval at step {step + 1}: " + " ".join(f"{k} {v}" for k, v in row["eval"].items()))
        history.append(row)
        if step % max(1, total // 20) == 0 or step == total - 1:
            log(f"step {step}/{total} loss {row['loss']:.4f} pred {row['pred_loss']:.4f} "
                f"f_H {row['input_centered_energy_fraction']:.3f} "
                f"f_Z {row['output_centered_energy_fraction']:.3f} ({row['seconds']:.0f} s)")
    return history


@torch.no_grad()
def encode_next(model: D2Model, enc_tok, texts: list[str], cfg: TrainConfig, device: str,
                chunk: int = 64) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(texts), chunk):
        with autocast(device):
            ids, mask = tokenize(enc_tok, texts[i:i + chunk], cfg.max_short_tokens, device)
            out.append(model.states(ids, mask)[1].float())
    return torch.cat(out)


@torch.no_grad()
def predict_next(model: D2Model, enc_tok, obs: list[str], actions: list[str], cfg: TrainConfig,
                 device: str, chunk: int = 32) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(obs), chunk):
        o, a = obs[i:i + chunk], actions[i:i + chunk]
        flags = flag_ids([action_features(x, y) for x, y in zip(o, a)]).to(device)
        with autocast(device):
            ids, mask = tokenize(enc_tok, o, cfg.max_obs_tokens, device)
            z = model.states(ids, mask)[1]
            aids, amask = tokenize(enc_tok, a, cfg.max_short_tokens, device)
            out.append(model.predict(z, aids, amask, flags).float())
    return torch.cat(out)


def measure_c_res(model: D2Model, enc_tok, tune_items: list[dict], cfg: TrainConfig,
                  device: str) -> float:
    """Validation cosine between predicted and true next-state vectors (tuning rows only)."""
    z_hat = predict_next(model, enc_tok, [t["obs"] for t in tune_items],
                         [t["action"] for t in tune_items], cfg, device)
    z_true = encode_next(model, enc_tok, [t["obs_next"] for t in tune_items], cfg, device)
    return cosine_after_centering(z_hat, z_true)


def train_decoder(decoder: SlotDecoder, model: D2Model, enc_tok, dec_tok, view: BudgetView,
                  cfg: TrainConfig, device: str, sigma: float, log=print,
                  reads: str = "latent") -> list[dict]:
    """Stage 2: decoder learns text from frozen-JEPA next-state slots (+ noise).

    reads: what the decoder sees, a key of DEC_READS. "latent" (default) is the original D2.

    cfg.dec_input picks the slots: "true" = encoder(next obs) (original D2), "pred" = the
    predictor's output for the budget rows (what the decoder reads at test time), "mix" = either,
    50/50 per batch. With cfg.dec_retrieve the decoder also reads the text of the nearest OTHER
    budget next-state (by cosine to the same slots it reads), as at test time."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed + 2)
    decoder.sigma = sigma if cfg.dec_noise == "matched" else 0.0
    rows = view.rows
    items = [view.get(r) for r in rows]
    texts = [t["obs_next"] for t in items]
    use_latent, use_obs, use_act = DEC_READS[reads]
    if use_obs and cfg.dec_retrieve:
        raise ValueError("dec_retrieve and an observation-reading decoder cannot be combined")
    if cfg.dec_input not in ("true", "pred", "mix"):
        raise ValueError(f"unknown dec_input {cfg.dec_input}")
    z_true = encode_next(model, enc_tok, texts, cfg, device)          # frozen JEPA
    sources = {}
    if cfg.dec_input in ("true", "mix"):
        sources["true"] = z_true
    if cfg.dec_input in ("pred", "mix"):
        sources["pred"] = predict_next(model, enc_tok, [t["obs"] for t in items],
                                       [t["action"] for t in items], cfg, device)
    neighbours = ({k: nearest_index(z, z_true, exclude_self=True) for k, z in sources.items()}
                  if cfg.dec_retrieve else None)
    opt = torch.optim.AdamW([{"params": decoder.lm.parameters(), "lr": cfg.dec_lr},
                             {"params": decoder.to_prefix.parameters(), "lr": cfg.dec_lr_prefix}],
                            weight_decay=0.0)
    base = [g["lr"] for g in opt.param_groups]
    stream = batches(view, cfg.dec_batch_size, cfg.seed + 1)
    index = {r: i for i, r in enumerate(rows)}
    eos = dec_tok.eos_token or ""
    history = []
    decoder.train()
    keys = sorted(sources)
    for step in range(cfg.dec_steps):
        scale = cosine_schedule(step, cfg.dec_steps, cfg.warmup_frac)
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * scale
        batch = [index[r] for r in next(stream)]
        key = keys[0] if len(keys) == 1 else rng.choice(keys)
        z = sources[key][batch]
        if not use_latent:
            z = torch.zeros_like(z)
        tids, tmask = tokenize(dec_tok, [texts[i] + eos for i in batch], cfg.dec_max_tokens, device)
        ctx_ids = ctx_mask = None
        if neighbours is not None:
            ctx_ids, ctx_mask = context_tokens(
                dec_tok, [texts[int(neighbours[key][i])] for i in batch], cfg, device)
        elif use_obs:
            ctx_ids, ctx_mask = obs_tokens(dec_tok, [items[i]["obs"] for i in batch],
                                           [items[i]["action"] for i in batch] if use_act else None,
                                           cfg, device)
        with autocast(device):
            loss = decoder(z, tids, tmask, ctx_ids, ctx_mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), cfg.grad_clip)
        opt.step()
        history.append({"step": step, "loss": float(loss.detach()), "input": key})
        if step % max(1, cfg.dec_steps // 10) == 0 or step == cfg.dec_steps - 1:
            log(f"decoder step {step}/{cfg.dec_steps} loss {float(loss.detach()):.4f} sigma {decoder.sigma:.3f}")
    return history


CTX_SEP = "\n=> next:\n"

# Decoder inputs: (predicted latent, current observation text, action text).
# "obs" is the D2 arm of interest: the action reaches the decoder only through the latent.
# "obs_act_nolatent" is the control: the same small LM without JEPA. JEPA earns its place only if a
# version with the latent beats it.
DEC_READS = {"latent": (True, False, False), "obs": (True, True, False),
             "obs_act": (True, True, True), "obs_act_nolatent": (False, True, True)}


def obs_tokens(dec_tok, obs: list[str], actions: list[str] | None, cfg: TrainConfig, device: str):
    """LEFT-padded ids of: observation (cut at dec_ctx_tokens), optional action, separator.
    Only the observation is ever cut, so the action and the separator always survive."""
    rows = []
    for i, o in enumerate(obs):
        tail = (f"\n[ACTION] {actions[i]}" if actions is not None else "") + CTX_SEP
        parts = []
        for text, limit in ((o, cfg.dec_ctx_tokens), (tail, cfg.max_short_tokens)):
            ids, mask = tokenize(dec_tok, [text], limit, device)
            parts.append(ids[0][mask[0].bool()])
        rows.append(torch.cat(parts))
    width = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, r in enumerate(rows):
        ids[i, width - len(r):] = r
        mask[i, width - len(r):] = 1
    return ids, mask


def context_tokens(dec_tok, ctx_texts: list[str], cfg: TrainConfig, device: str):
    """Tokenise retrieved texts (+ separator), then LEFT-align the padding, so the context
    always ends right before the target / the first generated token."""
    ids, mask = tokenize(dec_tok, [t + CTX_SEP for t in ctx_texts], cfg.dec_max_tokens, device)
    pads = (mask == 0).sum(1)
    for i in range(ids.size(0)):
        if int(pads[i]):
            ids[i] = torch.roll(ids[i], int(pads[i]))
            mask[i] = torch.roll(mask[i], int(pads[i]))
    return ids, mask


@torch.no_grad()
def decode(decoder: SlotDecoder, dec_tok, z: torch.Tensor, cfg: TrainConfig,
           chunk: int = 32, ctx_texts: list[str] | None = None, reads: str = "latent",
           obs: list[str] | None = None, actions: list[str] | None = None) -> list[str]:
    """Greedy text for each predicted latent. `reads` must match how the decoder was trained;
    obs (and actions) are needed for the versions that read them."""
    use_latent, use_obs, use_act = DEC_READS[reads]
    if (use_obs and obs is None) or (use_act and actions is None):
        raise ValueError(f"decoder '{reads}' needs the observation" + (" and action" if use_act else ""))
    if not use_latent:
        z = torch.zeros_like(z)
    decoder.eval()
    texts = []
    device = z.device
    for i in range(0, z.size(0), chunk):
        ctx_ids = ctx_mask = None
        if ctx_texts is not None:
            ctx_ids, ctx_mask = context_tokens(dec_tok, ctx_texts[i:i + chunk], cfg, device)
        elif use_obs:
            ctx_ids, ctx_mask = obs_tokens(dec_tok, obs[i:i + chunk],
                                           actions[i:i + chunk] if use_act else None, cfg, device)
        for ids in decoder.generate(z[i:i + chunk], dec_tok.eos_token_id, cfg.dec_max_tokens,
                                    ctx_ids, ctx_mask):
            texts.append(dec_tok.decode(ids, skip_special_tokens=True).strip())
    return texts


def nearest_index(z_hat: torch.Tensor, z_bank: torch.Tensor, exclude_self: bool = False,
                  k: int = 1) -> torch.Tensor:
    """Index of the closest bank row(s) by cosine over flat vectors. exclude_self (z_hat and
    z_bank index the same rows) skips row i for query i."""
    a = torch.nn.functional.normalize(z_hat.reshape(z_hat.size(0), -1).float(), dim=-1)
    b = torch.nn.functional.normalize(z_bank.reshape(z_bank.size(0), -1).float(), dim=-1)
    sims = a @ b.T
    if exclude_self:
        sims.fill_diagonal_(-float("inf"))
    return sims.argmax(-1) if k == 1 else sims.topk(k, dim=-1).indices


def nearest_neighbour(z_hat: torch.Tensor, z_bank: torch.Tensor, bank_texts: list[str]) -> list[str]:
    """Zero-parameter decoder (old D's): closest budget next-state by cosine over flat slots."""
    return [bank_texts[int(i)] for i in nearest_index(z_hat, z_bank)]


__all__ = ["DEC_READS", "TrainConfig", "train_jepa", "train_decoder", "measure_c_res", "matched_sigma",
           "predict_next", "encode_next", "decode", "nearest_neighbour", "nearest_index",
           "context_tokens"]
