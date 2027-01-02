"""
scripts/train_d2.py
───────────────────
Train D2 (trainable-encoder JEPA + lightweight decoder) at one or more budgets, then
measure fidelity on held-out transitions.

Per budget:
  1. JEPA stage: ModernBERT encoder + slot pooler + projector + predictor, collapse guard
     (SIGReg, plus SADL unless --no-sadl), grad clip 1.0.
  2. c_res on tuning rows (spare training-pool rows no budget uses) -> matched noise sigma.
  3. Decoder stage: SmolLM2-135M reads only the predicted slots.
  4. Held-out fidelity: exact match + word F1 for the decoder, nearest-neighbour lookup
     (old D's decoder) and the "true vector -> decoder" ceiling.

Runs inside the SFT venv (transformers >= 4.51; the JEPA venv's 4.42 has no ModernBERT).

    # on the GPU box
    PYTHONUNBUFFERED=1 python scripts/train_d2.py --env bytesized32 \
        --buffer data/buffers/bytesized32_games.jsonl --rows sft/rows/bytesized32.json \
        --budgets 256 --seed 0 --out outputs/d2/bytesized32_smoke

    # on a laptop, no downloads (tiny random models, a few steps): checks the plumbing only
    python scripts/train_d2.py --tiny --env bytesized32 --buffer data/buffers/bytesized32_games.jsonl \
        --budgets 32 --out /tmp/d2_tiny
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jepa.d2 import data as d2data  # noqa: E402
from jepa.d2.decoder import SlotDecoder, cosine_after_centering, matched_sigma  # noqa: E402
from jepa.d2.model import D2Config, D2Model  # noqa: E402
from jepa.d2.train import (DEC_READS, TrainConfig, decode, encode_next, measure_c_res,  # noqa: E402
                           nearest_index, nearest_neighbour, predict_next, train_decoder,
                           train_jepa)
from wm.utility.score import normalize, word_f1  # noqa: E402

ENCODER = "answerdotai/ModernBERT-base"
DECODER = "HuggingFaceTB/SmolLM2-135M"


def load_models(args, cfg: D2Config, device: str):
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    if args.tiny:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
        from test_d2_model import CharTokenizer, tiny_encoder, tiny_lm
        tok = CharTokenizer()
        return tiny_encoder(), tok, tiny_lm(), tok
    enc_tok = AutoTokenizer.from_pretrained(args.encoder)
    encoder = AutoModel.from_pretrained(args.encoder)
    dec_tok = AutoTokenizer.from_pretrained(args.decoder)
    if dec_tok.pad_token is None:
        dec_tok.pad_token = dec_tok.eos_token
    dec_tok.padding_side = "right"
    lm = AutoModelForCausalLM.from_pretrained(args.decoder)
    if args.grad_checkpointing:
        encoder.gradient_checkpointing_enable()
    return encoder, enc_tok, lm, dec_tok


def run_extra_decoder(name, args, mcfg, model, enc_tok, view, tcfg, heldout, tune, budget, bdir):
    """Train and score one observation-reading decoder on the already trained, frozen JEPA."""
    torch.manual_seed(args.seed)
    t0 = time.time()
    if args.tiny:
        from test_d2_model import CharTokenizer, tiny_lm
        lm, dec_tok = tiny_lm(), CharTokenizer()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dec_tok = AutoTokenizer.from_pretrained(args.decoder)
        dec_tok.pad_token = dec_tok.pad_token or dec_tok.eos_token
        dec_tok.padding_side = "right"
        lm = AutoModelForCausalLM.from_pretrained(args.decoder)
        if args.grad_checkpointing:   # observations make the decoder input up to ~1000 tokens long
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decoder = SlotDecoder(lm, cond_dim=mcfg.slots * mcfg.dim).to(args.device)
    cfg = replace(tcfg, dec_steps=args.extra_dec_steps or tcfg.dec_steps)
    hist = train_decoder(decoder, model, enc_tok, dec_tok, view, cfg, args.device, 0.0, reads=name)

    def write(obs, acts):
        z = predict_next(model, enc_tok, obs, acts, cfg, args.device)
        return decode(decoder, dec_tok, z, cfg, reads=name, obs=obs, actions=acts)

    res = {"dec_steps": cfg.dec_steps, "final_loss": hist[-1]["loss"]}
    for split, rows in (("heldout", heldout), ("tune", tune)):
        preds = write([t["obs"] for t in rows], [t["action"] for t in rows])
        res[split] = fidelity(preds, [t["obs_next"] for t in rows])
    if args.queries:
        with open(args.queries, encoding="utf-8") as f, \
                open(bdir / f"candidates_{name}.jsonl", "w", encoding="utf-8") as out:
            for q in (json.loads(line) for line in f if line.strip()):
                acts = list(q["actions"])
                out.write(json.dumps({"id": q["id"], "budget": budget, "arm": f"D2-{name}", "actions": acts,
                                      "pred_next": write([q["obs"]] * len(acts), acts)}) + "\n")
    res["seconds"] = round(time.time() - t0, 1)
    print(f"[extra decoder {name}] {json.dumps(res)}")
    return res


def load_teacher(args, items: list[dict], device: str) -> dict | None:
    """Cached NV-Embed vectors (old D's encoder) for every buffer row: 'next' = NV-Embed(next obs),
    'obs' = NV-Embed("Observation: " + obs). Only budget rows are ever indexed in training."""
    if args.teacher_weight <= 0:
        return None
    if args.tiny:   # plumbing check: random unit vectors
        g = torch.Generator().manual_seed(0)
        nxt, obs = torch.randn(len(items), 32, generator=g), torch.randn(len(items), 32, generator=g)
    else:
        path = args.teacher_cache
        if path == "auto":
            from jepa.training.embed_cache import _fingerprint
            fp = _fingerprint("nvidia/NV-Embed-v2", items, "separate")
            path = f"outputs/cache/nvidia_NV-Embed-v2_{len(items)}_separate_{fp}.pt"
        rows = len(items)
        if not Path(path).exists() and args.teacher_cache == "auto" and args.heldout:
            # old D run with --test-buffer encodes buffer + held-out buffer in one cache, buffer
            # rows first (scripts/train_jepa.py): use that cache's first len(items) rows
            from jepa.training.embed_cache import _fingerprint
            both = items + d2data.load_buffer(args.heldout)
            alt = (f"outputs/cache/nvidia_NV-Embed-v2_{len(both)}_separate_"
                   f"{_fingerprint('nvidia/NV-Embed-v2', both, 'separate')}.pt")
            if Path(alt).exists():
                path = alt
        if not Path(path).exists():
            sys.exit(f"[Error] teacher cache {path} not found (build it with old D's embed_cache)")
        data = torch.load(path, map_location="cpu")
        nxt = data["z_next"][:rows].float()
        obs = data["z_ctx"][:rows, : nxt.size(1)].float()
        if nxt.size(0) != len(items):
            sys.exit(f"[Error] teacher cache has {nxt.size(0)} rows, buffer has {len(items)}")
        print(f"[teacher] {path}: {tuple(nxt.shape)}")
    norm = torch.nn.functional.normalize
    return {"next": norm(nxt, dim=-1).to(device), "obs": norm(obs, dim=-1).to(device)}


def readouts(model, z_hat, bank, bank_texts, teacher_bank) -> dict:
    """Text read-outs that need no decoder: z-space lookup (old D's rule), teacher-space lookup
    (teacher head vs NV-Embed of the budget next-states) and the sum of both similarities."""
    out = {"nearest": [bank_texts[int(i)] for i in nearest_index(z_hat, bank)]}
    if teacher_bank is not None:
        with torch.no_grad():
            t_hat = model.to_teacher(z_hat)
        norm = torch.nn.functional.normalize
        s_t = t_hat @ teacher_bank.T
        s_z = (norm(z_hat.reshape(z_hat.size(0), -1).float(), dim=-1)
               @ norm(bank.reshape(bank.size(0), -1).float(), dim=-1).T)
        out["nearest_teacher"] = [bank_texts[int(i)] for i in s_t.argmax(-1)]
        out["nearest_combo"] = [bank_texts[int(i)] for i in (s_t + s_z).argmax(-1)]
    return out


def fidelity(preds: list[str], gold: list[str]) -> dict:
    em = sum(normalize(p) == normalize(g) for p, g in zip(preds, gold)) / max(1, len(gold))
    f1 = sum(word_f1(p, g) for p, g in zip(preds, gold)) / max(1, len(gold))
    return {"exact": round(em, 4), "word_f1": round(f1, 4), "n": len(gold)}


# Answer fields in the branched-state files: never copied into the prediction files.
_DROP = ("obs", "actions", "gold_action", "gold_index", "gold_next", "action_prefix")


@torch.no_grad()
def write_candidates(args, model, decoder, enc_tok, dec_tok, tcfg, bank, bank_texts, budget, bdir,
                     teacher_bank=None):
    """Predict every candidate action's next state for the decision-utility scorer.

    Only this budget's own next-state texts can be returned by the nearest-neighbour read-out
    (the same rule as old D's scripts/jepa_predict_candidates.py)."""
    queries = [json.loads(line) for line in open(args.queries, encoding="utf-8") if line.strip()]
    bad = [q.get("id", i) for i, q in enumerate(queries) if not q.get("obs") or not q.get("actions")]
    if bad:
        sys.exit(f"[Error] queries missing 'obs' or 'actions': {bad[:5]}")
    b_flat = torch.nn.functional.normalize(bank.reshape(bank.size(0), -1).float(), dim=-1)
    k = min(args.k, len(bank_texts))
    n_act = 0
    f_t = open(bdir / "candidates_teacher.jsonl", "w", encoding="utf-8") if teacher_bank is not None else None
    with open(bdir / "candidates_nn.jsonl", "w", encoding="utf-8") as f_nn, \
            open(bdir / "candidates_dec.jsonl", "w", encoding="utf-8") as f_dec:
        for q in queries:
            acts = list(q["actions"])
            z = predict_next(model, enc_tok, [q["obs"]] * len(acts), acts, tcfg, args.device)
            a = torch.nn.functional.normalize(z.reshape(z.size(0), -1).float(), dim=-1)
            sims, idx = (a @ b_flat.T).topk(k, dim=-1)
            keep = {kk: v for kk, v in q.items() if kk not in _DROP and not kk.startswith("true_")}
            def topk_rows(s, ix):
                return [{"action": act, "topk": [{"text": bank_texts[int(i)], "sim": round(float(sv), 4)}
                                                 for sv, i in zip(srow, irow)]}
                        for act, srow, irow in zip(acts, s, ix)]
            rec = {**keep, "budget": budget, "arm": "D2-nn", "candidates": topk_rows(sims, idx)}
            if q.get("goal"):   # latent-native decision: rank actions by closeness to the goal
                g = encode_next(model, enc_tok, [q["goal"]], tcfg, args.device)
                g = torch.nn.functional.normalize(g.reshape(1, -1).float(), dim=-1)
                tsim = (a @ g.T).squeeze(-1).tolist()
                for c, t in zip(rec["candidates"], tsim):
                    c["target_sim"] = round(float(t), 4)
                rec["ranking"] = sorted(range(len(acts)), key=lambda i: -tsim[i])
            f_nn.write(json.dumps(rec) + "\n")
            if f_t is not None:
                with torch.no_grad():
                    ts, ti = (model.to_teacher(z) @ teacher_bank.T).topk(k, dim=-1)
                f_t.write(json.dumps({**keep, "budget": budget, "arm": "D2-teacher",
                                      "candidates": topk_rows(ts, ti)}) + "\n")
            ctx = [bank_texts[int(i)] for i in idx[:, 0]] if tcfg.dec_retrieve else None
            f_dec.write(json.dumps({**keep, "budget": budget, "arm": "D2-dec", "actions": acts,
                                    "pred_next": decode(decoder, dec_tok, z, tcfg, ctx_texts=ctx)}) + "\n")
            n_act += len(acts)
    if f_t is not None:
        f_t.close()
    print(f"[candidates] {len(queries)} states, {n_act} actions -> {bdir}/candidates_*.jsonl")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True)
    p.add_argument("--buffer", required=True)
    p.add_argument("--rows", default=None, help="sft/rows/<env>.json (old D's train_rows)")
    p.add_argument("--heldout", default=None, help="held-out buffer; default: rows file's val_rows")
    p.add_argument("--budgets", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--no-sadl", action="store_true", help="SIGReg only")
    p.add_argument("--no-views", action="store_true")
    p.add_argument("--sigreg-weight", type=float, default=0.03)
    p.add_argument("--pred-depth", type=int, default=4)
    p.add_argument("--dim", type=int, default=64, help="latent size per slot")
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=None, help="transitions per batch (default 32)")
    p.add_argument("--proj-norm", choices=["batch", "layer"], default="layer")
    p.add_argument("--contrastive-weight", type=float, default=0.0,
                   help="> 0 adds an InfoNCE term (pick the real next state from the batch)")
    p.add_argument("--contrastive-kind", choices=["infonce", "triplet"], default="infonce")
    p.add_argument("--lr-encoder", type=float, default=2e-5)
    p.add_argument("--lr-heads", type=float, default=2e-4)
    p.add_argument("--guard-pool-slots", action=argparse.BooleanOptionalAction, default=True,
                   help="collapse guard sees the 8 slots as extra samples (B*8 rows per time) "
                        "instead of extra time steps (B rows per time)")
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--min-steps", type=int, default=None)
    p.add_argument("--dec-steps", type=int, default=None)
    p.add_argument("--max-short-tokens", type=int, default=None,
                   help="encoder tokens for next obs + action (default 160; 512 for the long-answer envs)")
    p.add_argument("--dec-max-tokens", type=int, default=None,
                   help="decoder target / generation length (default 128; 512 for the long-answer envs)")
    p.add_argument("--dec-noise", choices=["matched", "none"], default="none")
    p.add_argument("--joint-weight", type=float, default=0.0, help="> 0: joint-decoder ablation")
    p.add_argument("--max-heldout", type=int, default=None)
    p.add_argument("--no-checkpoint", action="store_true", help="skip saving checkpoint.pt (~0.6 GB each)")
    p.add_argument("--encoder", default=ENCODER)
    p.add_argument("--decoder", default=DECODER)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--tiny", action="store_true", help="tiny random models, CPU plumbing check")
    p.add_argument("--pilot", action="store_true",
                   help="JEPA stage only; every --eval-every steps score the TUNING rows "
                        "(c_res, nearest-neighbour word F1, f_H) to choose step counts")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--queries", default=None,
                   help="branched states (data/eval/<env>_branched_states.jsonl): after each budget, "
                        "write candidate predictions for decision-utility scoring: "
                        "budget_<n>/candidates_nn.jsonl (JEPA top-k format) and "
                        "budget_<n>/candidates_dec.jsonl (generic format, decoder text)")
    p.add_argument("--k", type=int, default=5, help="nearest states per candidate action")
    p.add_argument("--all-spare", action="store_true",
                   help="DATA-CEILING diagnostic, outside the fair comparison: train on every row "
                        "that is not held out and not a tuning row (ignores --budgets)")
    # D2 v2 (24 Dec)
    p.add_argument("--teacher-weight", type=float, default=0.0,
                   help="> 0: distil cached NV-Embed vectors (old D's encoder) into Z via a linear head")
    p.add_argument("--teacher-cache", default="auto",
                   help="old D's embed cache (separate mode) for --buffer; 'auto' finds it by fingerprint")
    p.add_argument("--no-teacher-obs", action="store_true", help="teacher loss on next obs only")
    p.add_argument("--dec-input", choices=["true", "pred", "mix"], default="true",
                   help="slots the decoder is trained on (test time always reads predicted slots)")
    p.add_argument("--dec-retrieve", action="store_true",
                   help="decoder also reads the nearest budget next-state text and learns to edit it")
    p.add_argument("--extra-decoders", nargs="*", default=[], choices=[k for k in DEC_READS if k != "latent"],
                   help="after the normal decoder, train these on the same frozen JEPA; each writes "
                        "candidates_<name>.jsonl and its scores to extra_decoders in results.json")
    p.add_argument("--extra-dec-steps", type=int, default=None, help="default: same as the normal decoder")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    items = d2data.load_buffer(args.buffer)
    if args.rows:
        rows_info = d2data.load_rows(args.rows, len(items))
    elif args.tiny:   # plumbing check only: a made-up nested split
        order = list(range(len(items)))
        random.Random(42).shuffle(order)
        n_val = len(items) // 10
        rows_info = {"budgets": {b: order[n_val:n_val + b] for b in (32, 64, 128, 256, 512, 1024)},
                     "val_rows": order[:n_val]}
    else:
        p.error("--rows is required (except with --tiny)")
    heldout = (d2data.load_buffer(args.heldout) if args.heldout
               else [items[i] for i in rows_info["val_rows"]])
    if args.max_heldout:
        heldout = heldout[:args.max_heldout]
    tune_idx = d2data.tuning_rows(rows_info, len(items), limit=200)
    tune = [items[i] for i in tune_idx]
    if args.all_spare:
        blocked = set(rows_info["val_rows"]) | set(tune_idx)
        allrows = [i for i in range(len(items)) if i not in blocked]
        rows_info = {**rows_info, "budgets": {**rows_info["budgets"], len(allrows): allrows}}
        args.budgets = [len(allrows)]
        print(f"[data ceiling] training on all {len(allrows)} spare rows "
              f"(not held out, not tuning); NOT part of the fair comparison")
    if not heldout or not tune:
        sys.exit("[Error] need held-out rows and tuning rows")

    teacher = load_teacher(args, items, args.device)
    t_dim = teacher["next"].size(1) if teacher is not None else 0
    mcfg = D2Config(pred_depth=args.pred_depth, proj_norm=args.proj_norm, dim=args.dim,
                    slots=args.slots, teacher_dim=t_dim)
    tcfg = TrainConfig(seed=args.seed, use_sadl=not args.no_sadl, use_views=not args.no_views,
                       sigreg_weight=args.sigreg_weight, dec_noise=args.dec_noise,
                       lr_encoder=args.lr_encoder, lr_heads=args.lr_heads,
                       guard_pool_slots=args.guard_pool_slots,
                       contrastive_weight=args.contrastive_weight,
                       contrastive_kind=args.contrastive_kind,
                       joint_decoder_weight=args.joint_weight,
                       teacher_weight=args.teacher_weight, teacher_obs=not args.no_teacher_obs,
                       dec_input=args.dec_input, dec_retrieve=args.dec_retrieve)
    if args.batch_size is not None:
        tcfg.batch_size = args.batch_size
    if args.epochs is not None:
        tcfg.epochs = args.epochs
    if args.min_steps is not None:
        tcfg.min_steps = args.min_steps
    if args.dec_steps is not None:
        tcfg.dec_steps = args.dec_steps
    if args.max_short_tokens is not None:     # long answers (AppWorld, tau-bench): docs/LOWCOPY_PILOT.md
        tcfg.max_short_tokens = args.max_short_tokens
    if args.dec_max_tokens is not None:
        tcfg.dec_max_tokens = args.dec_max_tokens
    if args.tiny:
        mcfg = D2Config(slots=4, dim=16, proj_hidden=64, pred_width=32, pred_depth=2,
                        pred_heads=2, pool_heads=2, proj_norm=args.proj_norm, teacher_dim=t_dim)
        tcfg.batch_size, tcfg.max_obs_tokens, tcfg.max_short_tokens = 16, 256, 48
        tcfg.dec_batch_size, tcfg.dec_max_tokens = 8, 24
        heldout, tune = heldout[:16], tune[:16]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"env": args.env, "buffer": args.buffer, "rows": args.rows, "seed": args.seed,
               "model": vars(mcfg), "train": tcfg.to_dict(), "encoder": args.encoder,
               "decoder": args.decoder, "n_heldout": len(heldout), "n_tune": len(tune),
               "data_ceiling": bool(args.all_spare), "budgets": {}}
    for b in args.budgets:
        if b not in rows_info["budgets"]:
            print(f"[skip] budget {b} not in rows file")
            continue
        torch.manual_seed(args.seed)
        t0 = time.time()
        encoder, enc_tok, lm, dec_tok = load_models(args, mcfg, args.device)
        model = D2Model(encoder, mcfg).to(args.device)
        decoder = SlotDecoder(lm, cond_dim=mcfg.slots * mcfg.dim).to(args.device)
        if args.dec_steps is None:   # overnight 2: more decoder steps help at n = 1024, not at 256
            tcfg.dec_steps = 300 if b <= 256 else 2000
        view = d2data.BudgetView(items, rows_info["budgets"][b], b)
        print(f"\n[Budget n={b}] seed {args.seed}, SADL {tcfg.use_sadl}, views {tcfg.use_views}")
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        bank_texts = [view.get(r)["obs_next"] for r in view.rows]
        teacher_bank = (teacher["next"][torch.as_tensor(view.rows, device=args.device)]
                        if teacher is not None else None)
        eval_fn = None
        if args.pilot:
            def eval_fn(m, view=view, bank_texts=bank_texts):
                gold_t = [t["obs_next"] for t in tune]
                zh = predict_next(m, enc_tok, [t["obs"] for t in tune], [t["action"] for t in tune],
                                  tcfg, args.device)
                zt = encode_next(m, enc_tok, gold_t, tcfg, args.device)
                bank_z = encode_next(m, enc_tok, bank_texts, tcfg, args.device)
                ro = readouts(m, zh, bank_z, bank_texts, teacher_bank)
                fid = fidelity(ro["nearest"], gold_t)
                extra = {f"{k}_exact": fidelity(v, gold_t)["exact"] for k, v in ro.items()
                         if k != "nearest"}
                from jepa.d2.collapse_guard import centered_energy_fraction
                # same score on 200 TRAINING rows, in eval mode: a big gap to the tuning rows
                # means overfitting or a train/eval mismatch (e.g. BatchNorm statistics)
                # a fixed random sample: the first rows of the order can come from very few games
                tr = [view.get(r) for r in random.Random(0).sample(list(view.rows), min(200, len(view.rows)))]
                zh_tr = predict_next(m, enc_tok, [t["obs"] for t in tr], [t["action"] for t in tr],
                                     tcfg, args.device)
                zt_tr = encode_next(m, enc_tok, [t["obs_next"] for t in tr], tcfg, args.device)
                return {"c_res": round(cosine_after_centering(zh, zt), 4),
                        "c_res_train": round(cosine_after_centering(zh_tr, zt_tr), 4),
                        "nn_exact": fid["exact"], "nn_f1": fid["word_f1"], **extra,
                        "f_Z_tune": round(float(centered_energy_fraction(zt)), 4)}
        hist = train_jepa(model, enc_tok, view, tcfg, args.device,
                          decoder=decoder if tcfg.joint_decoder_weight > 0 else None,
                          dec_tok=dec_tok, eval_fn=eval_fn, eval_every=args.eval_every,
                          teacher=teacher)
        peak = (round(torch.cuda.max_memory_allocated() / 2**20) if args.device.startswith("cuda")
                else None)
        print(f"JEPA stage: {len(hist)} steps in {hist[-1]['seconds']} s, peak GPU memory {peak} MiB")
        if args.pilot:
            results["budgets"][b] = {"steps": len(hist), "peak_mib": peak,
                                     "seconds": hist[-1]["seconds"],
                                     "evals": [{"step": h["step"] + 1, **h["eval"]}
                                               for h in hist if "eval" in h]}
            (out / "results.json").write_text(json.dumps(results, indent=2))
            (out / f"pilot_history_{b}.json").write_text(json.dumps(hist))
            del model, decoder, encoder, lm
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
            continue
        c_res = measure_c_res(model, enc_tok, tune, tcfg, args.device)
        sigma = matched_sigma(c_res)
        print(f"c_res {c_res:.3f} -> sigma {sigma:.3f}")
        dec_hist = train_decoder(decoder, model, enc_tok, dec_tok, view, tcfg, args.device, sigma)

        gold = [t["obs_next"] for t in heldout]
        z_hat = predict_next(model, enc_tok, [t["obs"] for t in heldout],
                             [t["action"] for t in heldout], tcfg, args.device)
        z_true = encode_next(model, enc_tok, gold, tcfg, args.device)
        bank = encode_next(model, enc_tok, bank_texts, tcfg, args.device)
        ro = readouts(model, z_hat, bank, bank_texts, teacher_bank)
        preds_nn = ro["nearest"]
        preds_dec = decode(decoder, dec_tok, z_hat, tcfg,
                           ctx_texts=preds_nn if tcfg.dec_retrieve else None)
        preds_ceiling = decode(decoder, dec_tok, z_true, tcfg,
                               ctx_texts=(nearest_neighbour(z_true, bank, bank_texts)
                                          if tcfg.dec_retrieve else None))
        reach = sum(normalize(g) in {normalize(x) for x in bank_texts} for g in gold) / len(gold)
        # the same read-outs on the TUNING rows: choose a read-out there, never on held-out rows
        tune_gold = [t["obs_next"] for t in tune]
        zh_tune = predict_next(model, enc_tok, [t["obs"] for t in tune], [t["action"] for t in tune],
                               tcfg, args.device)
        ro_tune = readouts(model, zh_tune, bank, bank_texts, teacher_bank)
        tune_fid = {k: fidelity(v, tune_gold) for k, v in ro_tune.items()}
        tune_fid["decoder"] = fidelity(decode(decoder, dec_tok, zh_tune, tcfg,
                                              ctx_texts=ro_tune["nearest"] if tcfg.dec_retrieve else None),
                                       tune_gold)
        final = {k: v for k, v in hist[-1].items() if k != "step"}
        fid = {"decoder": fidelity(preds_dec, gold), "true_vector_decoder": fidelity(preds_ceiling, gold),
               "reach": round(reach, 4)}
        fid.update({k: fidelity(v, gold) for k, v in ro.items()})
        res = {"steps": len(hist), "peak_mib": peak, "jepa_seconds": hist[-1]["seconds"], "final": final, "c_res": round(c_res, 4), "sigma": round(sigma, 4),
               "decoder_final_loss": dec_hist[-1]["loss"],
               "fidelity": fid, "tune_fidelity": tune_fid,
               "seconds": round(time.time() - t0, 1)}
        res["dec_steps"] = tcfg.dec_steps
        results["budgets"][b] = res
        print(json.dumps(res["fidelity"]))
        bdir = out / f"budget_{b}"
        bdir.mkdir(exist_ok=True)
        (bdir / "history.json").write_text(json.dumps({"jepa": hist, "decoder": dec_hist}))
        with open(bdir / "heldout_predictions.jsonl", "w", encoding="utf-8") as f:
            for j, (t, pd, pc) in enumerate(zip(heldout, preds_dec, preds_ceiling)):
                f.write(json.dumps({"obs_next": t["obs_next"], "decoder": pd,
                                    **{k: v[j] for k, v in ro.items()},
                                    "true_vector_decoder": pc}) + "\n")
        if args.queries:
            write_candidates(args, model, decoder, enc_tok, dec_tok, tcfg, bank, bank_texts, b, bdir,
                             teacher_bank=teacher_bank)
        for name in args.extra_decoders:
            res.setdefault("extra_decoders", {})[name] = run_extra_decoder(
                name, args, mcfg, model, enc_tok, view, tcfg, heldout, tune, b, bdir)
        if not args.tiny and not args.no_checkpoint:
            torch.save({"model": model.state_dict(), "decoder": decoder.state_dict(),
                        "train_rows": view.rows, "budget": b, "config": results["model"],
                        "train": results["train"]}, bdir / "checkpoint.pt")
        (out / "results.json").write_text(json.dumps(results, indent=2))
        del model, decoder, encoder, lm
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    print(f"\nSaved {out / 'results.json'}")


if __name__ == "__main__":
    main()
