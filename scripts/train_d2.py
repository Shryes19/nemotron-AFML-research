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
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jepa.d2 import data as d2data  # noqa: E402
from jepa.d2.decoder import SlotDecoder, cosine_after_centering, matched_sigma  # noqa: E402
from jepa.d2.model import D2Config, D2Model  # noqa: E402
from jepa.d2.train import (TrainConfig, decode, encode_next, measure_c_res,  # noqa: E402
                           nearest_neighbour, predict_next, train_decoder, train_jepa)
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


def fidelity(preds: list[str], gold: list[str]) -> dict:
    em = sum(normalize(p) == normalize(g) for p, g in zip(preds, gold)) / max(1, len(gold))
    f1 = sum(word_f1(p, g) for p, g in zip(preds, gold)) / max(1, len(gold))
    return {"exact": round(em, 4), "word_f1": round(f1, 4), "n": len(gold)}


# Answer fields in the branched-state files: never copied into the prediction files.
_DROP = ("obs", "actions", "gold_action", "gold_index", "gold_next", "action_prefix")


@torch.no_grad()
def write_candidates(args, model, decoder, enc_tok, dec_tok, tcfg, bank, bank_texts, budget, bdir):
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
    with open(bdir / "candidates_nn.jsonl", "w", encoding="utf-8") as f_nn, \
            open(bdir / "candidates_dec.jsonl", "w", encoding="utf-8") as f_dec:
        for q in queries:
            acts = list(q["actions"])
            z = predict_next(model, enc_tok, [q["obs"]] * len(acts), acts, tcfg, args.device)
            a = torch.nn.functional.normalize(z.reshape(z.size(0), -1).float(), dim=-1)
            sims, idx = (a @ b_flat.T).topk(k, dim=-1)
            keep = {kk: v for kk, v in q.items() if kk not in _DROP and not kk.startswith("true_")}
            rec = {**keep, "budget": budget, "arm": "D2-nn", "candidates": [
                {"action": act, "topk": [{"text": bank_texts[int(i)], "sim": round(float(sv), 4)}
                                         for sv, i in zip(srow, irow)]}
                for act, srow, irow in zip(acts, sims, idx)]}
            if q.get("goal"):   # latent-native decision: rank actions by closeness to the goal
                g = encode_next(model, enc_tok, [q["goal"]], tcfg, args.device)
                g = torch.nn.functional.normalize(g.reshape(1, -1).float(), dim=-1)
                tsim = (a @ g.T).squeeze(-1).tolist()
                for c, t in zip(rec["candidates"], tsim):
                    c["target_sim"] = round(float(t), 4)
                rec["ranking"] = sorted(range(len(acts)), key=lambda i: -tsim[i])
            f_nn.write(json.dumps(rec) + "\n")
            f_dec.write(json.dumps({**keep, "budget": budget, "arm": "D2-dec", "actions": acts,
                                    "pred_next": decode(decoder, dec_tok, z, tcfg)}) + "\n")
            n_act += len(acts)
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

    mcfg = D2Config(pred_depth=args.pred_depth, proj_norm=args.proj_norm, dim=args.dim,
                    slots=args.slots)
    tcfg = TrainConfig(seed=args.seed, use_sadl=not args.no_sadl, use_views=not args.no_views,
                       sigreg_weight=args.sigreg_weight, dec_noise=args.dec_noise,
                       lr_encoder=args.lr_encoder, lr_heads=args.lr_heads,
                       guard_pool_slots=args.guard_pool_slots,
                       contrastive_weight=args.contrastive_weight,
                       contrastive_kind=args.contrastive_kind,
                       joint_decoder_weight=args.joint_weight)
    if args.batch_size is not None:
        tcfg.batch_size = args.batch_size
    if args.epochs is not None:
        tcfg.epochs = args.epochs
    if args.min_steps is not None:
        tcfg.min_steps = args.min_steps
    if args.dec_steps is not None:
        tcfg.dec_steps = args.dec_steps
    if args.tiny:
        mcfg = D2Config(slots=4, dim=16, proj_hidden=64, pred_width=32, pred_depth=2,
                        pred_heads=2, pool_heads=2, proj_norm=args.proj_norm)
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
        eval_fn = None
        if args.pilot:
            def eval_fn(m, view=view, bank_texts=bank_texts):
                gold_t = [t["obs_next"] for t in tune]
                zh = predict_next(m, enc_tok, [t["obs"] for t in tune], [t["action"] for t in tune],
                                  tcfg, args.device)
                zt = encode_next(m, enc_tok, gold_t, tcfg, args.device)
                bank_z = encode_next(m, enc_tok, bank_texts, tcfg, args.device)
                fid = fidelity(nearest_neighbour(zh, bank_z, bank_texts), gold_t)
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
                        "nn_exact": fid["exact"], "nn_f1": fid["word_f1"],
                        "f_Z_tune": round(float(centered_energy_fraction(zt)), 4)}
        hist = train_jepa(model, enc_tok, view, tcfg, args.device,
                          decoder=decoder if tcfg.joint_decoder_weight > 0 else None,
                          dec_tok=dec_tok, eval_fn=eval_fn, eval_every=args.eval_every)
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
        preds_dec = decode(decoder, dec_tok, z_hat, tcfg)
        preds_nn = nearest_neighbour(z_hat, bank, bank_texts)
        preds_ceiling = decode(decoder, dec_tok, z_true, tcfg)
        reach = sum(normalize(g) in {normalize(x) for x in bank_texts} for g in gold) / len(gold)
        final = {k: v for k, v in hist[-1].items() if k != "step"}
        res = {"steps": len(hist), "peak_mib": peak, "jepa_seconds": hist[-1]["seconds"], "final": final, "c_res": round(c_res, 4), "sigma": round(sigma, 4),
               "decoder_final_loss": dec_hist[-1]["loss"],
               "fidelity": {"decoder": fidelity(preds_dec, gold), "nearest": fidelity(preds_nn, gold),
                            "true_vector_decoder": fidelity(preds_ceiling, gold),
                            "reach": round(reach, 4)},
               "seconds": round(time.time() - t0, 1)}
        res["dec_steps"] = tcfg.dec_steps
        results["budgets"][b] = res
        print(json.dumps(res["fidelity"]))
        bdir = out / f"budget_{b}"
        bdir.mkdir(exist_ok=True)
        (bdir / "history.json").write_text(json.dumps({"jepa": hist, "decoder": dec_hist}))
        with open(bdir / "heldout_predictions.jsonl", "w", encoding="utf-8") as f:
            for t, pd, pn, pc in zip(heldout, preds_dec, preds_nn, preds_ceiling):
                f.write(json.dumps({"obs_next": t["obs_next"], "decoder": pd, "nearest": pn,
                                    "true_vector_decoder": pc}) + "\n")
        if args.queries:
            write_candidates(args, model, decoder, enc_tok, dec_tok, tcfg, bank, bank_texts, b, bdir)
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
