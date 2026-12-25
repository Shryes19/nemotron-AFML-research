"""
sft/model.py
────────────
The model side of the SFT arm (F): Qwen2.5-1.5B-Instruct + LoRA.

    tokenize_example()   prompt ids + answer ids (loss only on the answer)
    load_lora_model()    base model in bf16 + a fresh LoRA adapter
    train_lora()         short supervised run, next-token loss on the answer tokens
    embed_stats()        collapse check of the LLM-JEPA embeddings (pilot)
    generate()           batched greedy answers

LLM-JEPA option (arm D3, off by default so arm F is unchanged)
──────────────────────────────────────────────────────────────
Huang, LeCun & Balestriero, "LLM-JEPA" (arXiv 2509.14252, ICLR 2026). Two views of one
transition: view A = the prompt (observation + action), view B = the next observation text.
Enc(x) = last-layer hidden state of the last token. The predictor reuses the LLM itself:
k [PRED] tokens are appended to view A and the last one's hidden state is the prediction
(k = 0: the last prompt token itself). Loss = next-token loss + lambda * (1 - cos(Pred(Enc(A)),
Enc(B))), no stop-gradient. cfg keys: jepa_lambda (0 = plain F), jepa_k, jepa_pred_token,
jepa_loss ("cos" = paper, "infonce" = D3 v2 contrastive version, see _infonce).

Settings and where they come from
─────────────────────────────────
- Loss only on the answer (next observation) tokens: Ashok et al. 2026, Eq. 3
  (the sum runs over the target observation's tokens); ExpRAG-LoRA (2026) also
  scores assistant tokens only.
- Input = current observation + action, no history: Ashok et al. Eq. 3.
- bf16, constant learning rate after a short warmup: Word2World (Li et al. 2026,
  Table 7: constant with warmup, 10 warmup steps, BF16).
- LoRA rank 16 / alpha 32 / dropout 0.05 on all linear layers (configs/config.yaml;
  all linear layers is the QLoRA recommendation). lr 2e-4 is the usual LoRA rate;
  Word2World's 1e-5 is for full fine-tuning.
- Greedy decoding, so predictions are deterministic.
"""

from __future__ import annotations

import math
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from sft.data import messages

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ── Tokenizing ───────────────────────────────────────────────────────────────

def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def prompt_ids(tok, obs: str, action: str) -> List[int]:
    ids = tok.apply_chat_template(messages(obs, action), add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict):            # some tokenizer versions return a BatchEncoding
        ids = ids["input_ids"]
    return list(ids)


def answer_ids(tok, text: str) -> List[int]:
    """Answer tokens + end-of-turn token (Qwen's eos is <|im_end|>), so the model learns to stop."""
    return tok(text.strip(), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]


def fit_length(p: List[int], a: List[int], max_len: int, keep_head: int = 64,
               max_answer: int = 256) -> Tuple[List[int], List[int], bool]:
    """Make prompt + answer fit max_len. Long answers are cut first (to max_answer),
    then tokens are dropped from the MIDDLE of the prompt (keeps the system text +
    goal at the start and the action lines at the end). Returns (p, a, was_cut)."""
    cut = False
    if len(a) > max_answer:
        a, cut = a[: max_answer - 1] + a[-1:], True
    room = max_len - len(a)
    if len(p) > room:
        tail = room - keep_head
        p, cut = p[:keep_head] + p[-tail:], True
    return p, a, cut


def _one_turn(tok, message: Dict, max_len: int) -> List[int]:
    """One message through the chat template on its own, ending at its end-of-turn token."""
    ids = tok.apply_chat_template([message], add_generation_prompt=False, tokenize=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    ids = list(ids)
    end = len(ids) - 1 - ids[::-1].index(tok.eos_token_id)     # drops Qwen's trailing newline
    return fit_length(ids[: end + 1], [], max_len)[0]


def chat_views(tok, obs: str, action: str, target: str, max_len: int) -> Dict[str, List[int]]:
    """The two JEPA views as the LLM-JEPA authors build them (github.com/rbalestr-lab/llm-jepa,
    finetune.py): the user message alone and the assistant message alone, each through the chat
    template, both read at the end-of-turn token. [PRED] tokens go just before view A's."""
    return {"jview_a": _one_turn(tok, messages(obs, action)[-1], max_len),
            "jview_b": _one_turn(tok, {"role": "assistant", "content": target.strip()}, max_len)}


def tokenize_example(tok, obs: str, action: str, target: str, max_len: int, views: str = "bare"):
    p, a, cut = fit_length(prompt_ids(tok, obs, action), answer_ids(tok, target), max_len)
    # view_b: the next observation on its own, for the optional LLM-JEPA loss (arm D3)
    ex = {"input_ids": p + a, "labels": [-100] * len(p) + a, "cut": cut, "view_b": a}
    if views == "chat":
        ex.update(chat_views(tok, obs, action, target, max_len))
    return ex


def jepa_views(e: Dict, cfg: Dict) -> Tuple[List[int], List[int]]:
    """Token ids of (view A with its [PRED] tokens, view B). cfg["jepa_views"]: "chat" = the
    authors' format; "bare" = our first format (full prompt + [PRED], bare answer tokens)."""
    k = int(cfg.get("jepa_k", 1))
    preds = [int(cfg["_pred_token_id"])] * k if k else []
    if cfg.get("jepa_views", "bare") == "chat":
        return e["jview_a"][:-1] + preds + e["jview_a"][-1:], e["jview_b"]
    return e["input_ids"][:len(e["input_ids"]) - len(e["view_b"])] + preds, e["view_b"]


def pred_token_id(tok, name: str = "<|fim_middle|>") -> int:
    """An existing, otherwise unused token for LLM-JEPA's [PRED] slots (LoRA does not train
    new embeddings, so a reserved token stands in for a new one)."""
    i = tok.convert_tokens_to_ids(name)
    if i is None or i == tok.unk_token_id:
        raise ValueError(f"tokenizer has no token {name!r}; set sft.jepa_pred_token")
    return int(i)


def tokenize_prompt(tok, obs: str, action: str, max_len: int, reserve: int) -> List[int]:
    """Prompt for generation, cut the same way as in training if too long."""
    p, _, _ = fit_length(prompt_ids(tok, obs, action), [], max_len - reserve)
    return p


# ── Model ────────────────────────────────────────────────────────────────────

def load_lora_model(model_name: str, cfg: Dict, device: str, seed: int = 42):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    kw = {}
    if cfg.get("attn_implementation"):    # "eager" | "sdpa" (default: transformers' choice)
        kw["attn_implementation"] = cfg["attn_implementation"]
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **kw)
    except TypeError:                     # older transformers
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **kw)
    model.config.use_cache = False
    lcfg = LoraConfig(
        r=int(cfg.get("lora_rank", 16)), lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=list(cfg.get("lora_targets") or DEFAULT_TARGETS),
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    if cfg.get("gradient_checkpointing", True):     # saves activation memory (12 GB card)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model.to(device)


def n_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def steps_for(n: int, cfg: Dict) -> int:
    """Training steps for a budget of n rows: `epochs` passes over the data, but at least
    `min_steps` (set by the pilot), so tiny budgets are not left with ~2 updates."""
    bs = int(cfg.get("batch_size", 16))
    by_epochs = math.ceil(float(cfg.get("epochs", 5)) * n / bs)
    return max(by_epochs, int(cfg.get("min_steps") or 0))


def _pad(seqs: List[List[int]], value: int) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (width - len(s)) for s in seqs])


def _last_hidden(model, seqs: List[List[int]], device: str, layer: int = -1) -> torch.Tensor:
    """Hidden state of each sequence's last token (left padding) at `layer` (-1 = last layer,
    the paper's choice; D3 v3 tries a middle layer so the JEPA loss does not fight the
    last layer's job of predicting words)."""
    width = max(len(x) for x in seqs)
    ids = torch.tensor([[0] * (width - len(x)) + x for x in seqs], device=device)
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seqs], device=device)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, output_hidden_states=True,
                logits_to_keep=1)
    return out.hidden_states[layer][:, -1].float()


def jepa_term(model, chunk: List[Dict], cfg: Dict, device: str,
              prompt_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Mean (1 - cosine) between Pred(Enc(view A)) and Enc(view B) over the chunk."""
    layer = int(cfg.get("jepa_layer", -1))
    views = [jepa_views(e, cfg) for e in chunk]
    pred = prompt_hidden
    if pred is None:
        pred = _last_hidden(model, [a for a, _ in views], device, layer)
    target = _last_hidden(model, [b for _, b in views], device, layer)
    if cfg.get("jepa_loss", "cos") == "cos":
        return (1 - torch.nn.functional.cosine_similarity(pred, target, dim=-1)).mean()
    return _infonce(pred, target, chunk, cfg)


def _infonce(pred: torch.Tensor, target: torch.Tensor, chunk: List[Dict], cfg: Dict) -> torch.Tensor:
    """Contrastive JEPA loss (D3 v2, fixes the near-collapse seen with plain cosine: next-obs
    vectors had pairwise cosine ~0.999). Each prediction must pick its own next observation
    among the chunk's targets (with gradient) plus a bank of DETACHED targets from earlier
    micro-batches (micro-batches are only 4 rows, too few negatives on their own). Bank rows
    whose next-observation text equals the positive's are masked out, so identical states are
    never pushed apart. cfg: jepa_tau (temperature, default 0.1), jepa_bank (size, default 64);
    the bank itself lives in cfg["_jepa_bank"] (a list), created by train_lora."""
    tau = float(cfg.get("jepa_tau", 0.1))
    bank = cfg.setdefault("_jepa_bank", [])
    p = torch.nn.functional.normalize(pred, dim=-1)
    t = torch.nn.functional.normalize(target, dim=-1)
    keys = [tuple(e["view_b"]) for e in chunk]
    cand, ckeys = [t], list(keys)
    if bank:
        cand.append(torch.stack([v for v, _ in bank]).to(t.device))
        ckeys += [k for _, k in bank]
    c = torch.cat(cand)
    logits = p @ c.T / tau
    n = len(chunk)
    same = torch.tensor([[ck == k for ck in ckeys] for k in keys], device=t.device)
    same[torch.arange(n), torch.arange(n)] = False         # keep the positive itself
    logits = logits.masked_fill(same, float("-inf"))
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(n, device=t.device))
    for v, k in zip(t.detach(), keys):
        bank.append((v.cpu(), k))
    del bank[: max(0, len(bank) - int(cfg.get("jepa_bank", 64)))]
    return loss


@torch.no_grad()
def embed_stats(model, examples: List[Dict], cfg: Dict, device: str, mb: int = 8) -> Dict:
    """Collapse check for LLM-JEPA embeddings (D3 limitation list A1/B4), also run for arm F.
    Embeds view B (next observation) and Pred(view A) for each example, then reports
    effective rank (exp entropy of normalised singular values; 1 = collapsed), the mean
    pairwise cosine between different next observations (near 1 = collapsed) and the mean
    cosine between prediction and target (what the JEPA loss pulls up)."""
    layer = int(cfg.get("jepa_layer", -1))
    was = model.training
    model.eval()
    preds, tgts = [], []
    for i in range(0, len(examples), mb):
        chunk = examples[i:i + mb]
        views = [jepa_views(e, cfg) for e in chunk]
        preds.append(_last_hidden(model, [a for a, _ in views], device, layer).cpu())
        tgts.append(_last_hidden(model, [b for _, b in views], device, layer).cpu())
    if was:
        model.train()
    P, T = torch.cat(preds), torch.cat(tgts)

    def erank(X):
        s = torch.linalg.svdvals(X - X.mean(0, keepdim=True))
        p = s / s.sum().clamp(min=1e-12)
        return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))

    Tn = torch.nn.functional.normalize(T, dim=-1)
    n = len(Tn)
    off = (Tn @ Tn.T).sum() - n
    return {"erank_target": round(erank(T), 2), "erank_pred": round(erank(P), 2),
            "target_pair_cos": round(float(off / max(1, n * (n - 1))), 4),
            "pred_target_cos": round(float(torch.nn.functional.cosine_similarity(P, T).mean()), 4)}


def _microbatch_loss(model, chunk: List[Dict], n_tok: int, device: str,
                     cfg: Optional[Dict] = None, n_batch: int = 0):
    """Sum of answer-token cross-entropy / n_tok, with loss.backward() already called.

    Memory saver: sequences are LEFT-padded, so every answer ends at the last position,
    and the model computes logits only for the last (longest answer + 1) positions
    (logits_to_keep). Qwen's vocabulary is ~152k, so full-sequence logits for 4 x 700
    tokens would take several GB; answers are ~10-30 tokens.
    """
    width = max(len(e["input_ids"]) for e in chunk)
    ans = max(sum(l != -100 for l in e["labels"]) for e in chunk)
    ids = torch.tensor([[0] * (width - len(e["input_ids"])) + e["input_ids"] for e in chunk], device=device)
    labels = torch.tensor([[-100] * (width - len(e["labels"])) + e["labels"] for e in chunk], device=device)
    mask = torch.tensor([[0] * (width - len(e["input_ids"])) + [1] * len(e["input_ids"]) for e in chunk],
                        device=device)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    keep = min(ans + 1, width)
    lam = float((cfg or {}).get("jepa_lambda", 0.0))
    want_h = lam > 0 and int(cfg.get("jepa_k", 1)) == 0 and cfg.get("jepa_views", "bare") == "bare"
    kw = {"output_hidden_states": True} if want_h else {}
    try:
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=keep, **kw)
        logits = out.logits
    except TypeError:                     # older transformers: no logits_to_keep
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, **kw)
        logits = out.logits[:, -keep:]
    logits = logits[:, :-1].float()
    tgt = labels[:, width - keep + 1:]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                             ignore_index=-100, reduction="sum") / n_tok
    jl = None
    if lam > 0:
        ph = None
        if want_h:   # k = 0: the last prompt token (just before each answer) is the prediction
            h = out.hidden_states[int(cfg.get("jepa_layer", -1))]
            rows = torch.arange(len(chunk), device=device)
            at = torch.tensor([width - len(e["view_b"]) - 1 for e in chunk], device=device)
            ph = h[rows, at].float()
        jl = jepa_term(model, chunk, cfg, device, ph)
        # per-step mean over the batch, like the token loss
        loss = loss + lam * jl * len(chunk) / max(1, n_batch)
    loss.backward()
    return (loss.detach(), None if jl is None else jl.detach())


def train_lora(model, examples: List[Dict], steps: int, cfg: Dict, device: str, seed: int = 42,
               eval_fn: Optional[Callable[[int], Dict]] = None, eval_at: Sequence[int] = (),
               log_every: int = 10) -> Dict:
    """
    Plain training loop (no Trainer, fewer moving parts):
    each optimiser step uses `batch_size` examples, split into micro-batches of
    `micro_batch` (grouped by length so little padding is wasted). The loss is the
    mean cross-entropy over all answer tokens in the step. Data is reshuffled every epoch.
    eval_fn(step) is called after the steps listed in eval_at (pilot only).
    """
    bs = min(int(cfg.get("batch_size", 16)), len(examples))
    mb = int(cfg.get("micro_batch", 4))
    warmup = int(cfg.get("warmup_steps", 10))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 2e-4)),
                            weight_decay=float(cfg.get("weight_decay", 0.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warmup)))
    rng = random.Random(seed)
    order, pos = [], 0
    hist = {"step": [], "loss": [], "evals": []}
    eval_at = set(eval_at)
    jepa_on = float(cfg.get("jepa_lambda", 0.0)) > 0
    cfg["_jepa_bank"] = []          # InfoNCE negatives bank: fresh for every training run
    if jepa_on and int(cfg.get("jepa_k", 1)) > 0 and "_pred_token_id" not in cfg:
        raise ValueError("LLM-JEPA with jepa_k > 0 needs cfg['_pred_token_id'] (see pred_token_id)")
    model.train()
    t0 = time.time()

    for step in range(1, steps + 1):
        batch = []
        while len(batch) < bs:
            if pos >= len(order):
                order, pos = list(range(len(examples))), 0
                rng.shuffle(order)
            batch.append(examples[order[pos]])
            pos += 1
        batch.sort(key=lambda e: len(e["input_ids"]))
        n_tok = sum(sum(l != -100 for l in e["labels"]) for e in batch)
        opt.zero_grad(set_to_none=True)
        total, jsum = 0.0, 0.0
        for i in range(0, len(batch), mb):
            chunk = batch[i:i + mb]
            lv, jv = _microbatch_loss(model, chunk, n_tok, device, cfg, len(batch))
            total += lv.item()
            if jv is not None:
                jsum += jv.item() * len(chunk) / len(batch)
        torch.nn.utils.clip_grad_norm_(params, float(cfg.get("max_grad_norm", 1.0)))
        opt.step()
        sched.step()
        hist["step"].append(step)
        hist["loss"].append(round(total, 4))
        if jepa_on:
            hist.setdefault("jepa", []).append(round(jsum, 4))
        if step % log_every == 0 or step == steps:
            extra = f"  jepa(1-cos) {jsum:.4f}" if jepa_on else ""
            print(f"    step {step:>5}/{steps}  loss {total:.4f}{extra}  ({time.time() - t0:.0f}s)")
        if eval_fn is not None and step in eval_at:
            model.eval()
            r = eval_fn(step)
            model.train()
            r["step"] = step
            hist["evals"].append(r)
    model.eval()
    hist["seconds"] = round(time.time() - t0, 1)
    cfg.pop("_jepa_bank", None)     # holds tensors: never saved with the config
    return hist


@torch.no_grad()
def generate(model, tok, prompts: List[List[int]], max_new_tokens: int, batch_size: int,
             device: str) -> List[str]:
    """Greedy answers for many prompts. Longest prompts first, left padding."""
    model.eval()
    was_cache = model.config.use_cache
    model.config.use_cache = True
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: List[Optional[str]] = [None] * len(prompts)
    pad = tok.pad_token_id
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        seqs = [prompts[i] for i in idx]
        width = max(len(x) for x in seqs)
        ids = torch.tensor([[pad] * (width - len(x)) + x for x in seqs], device=device)
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seqs], device=device)
        gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                             max_new_tokens=max_new_tokens, pad_token_id=pad,
                             eos_token_id=tok.eos_token_id)
        for j, i in enumerate(idx):
            out[i] = tok.decode(gen[j, width:], skip_special_tokens=True).strip()
    model.config.use_cache = was_cache
    return out  # type: ignore[return-value]
