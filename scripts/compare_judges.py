"""
scripts/compare_judges.py
─────────────────────────
Do our conclusions survive a different judge? Compares decision-utility results scored by
several judges (Qwen2.5-7B = the paper's judge, plus Llama-3.1-8B and Gemma 4).

Each judge has its own folder made by scripts/run_utility.sh (OUT=...):
    <dir>/<set>_true_values.jsonl     <dir>/scored/<set>_<arm>_<mode>_b<n>.jsonl

    python scripts/compare_judges.py --budget 256 --reference qwen \
        --judge qwen=results/utility --judge llama=results/utility_llama \
        --judge gemma=results/utility_gemma --out-dir results/judges

Pre-registered rule (decided 22 Dec 2026, before any second-judge result):
  * a difference that is significant under the reference judge HOLDS if the other judge gives
    the same direction AND is significant too; same direction but not significant = "weakens";
    opposite direction = "flips";
  * a difference that is NOT significant under the reference (a tie) holds if it stays not
    significant ("tie stays"); otherwise "tie broken".
  Significant = the 95% paired-bootstrap CI of the per-state regret difference excludes 0
  (the paper's test).

Outputs in --out-dir: regret.csv, differences.csv, conclusions.csv, agreement.csv,
judge_vs_reward.csv, and a printed summary.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wm.utility.score import (choose, judge_check, load_states, load_true_values,  # noqa: E402
                              mean_ci, tie_rng, write_csv)

PAIRS = [("G/top1", "F/top1"), ("G/top1", "D/top1"), ("F/top1", "D/top1"),
         ("G/top1", "D/topk"), ("F/top1", "D/topk"),
         ("D2/top1", "F/top1"), ("D2/top1", "G/top1"), ("D2/top1", "D/top1"),
         ("D3/top1", "F/top1"), ("D3/top1", "G/top1"), ("D3/top1", "D/top1"), ("D2/top1", "D3/top1")]
SETS = ["alfworld", "sciworld", "sciworld_seen", "bytesized32"]


def regime_keys(row: dict) -> list[str]:
    keys = [f"{row['env']}/{row.get('split', '')}"]
    if row.get("gold_seen") is False:
        keys.append(keys[0] + ":gold_unseen")
    return keys


SEED_RE = re.compile(r"__s(\d+)__b\d+\.jsonl$")


def load_scored(folders: list[str], budget: int, rename: dict | None = None) -> dict:
    """{regime: {arm/mode: {state id: regret}}}. Several folders may make up one judge (e.g. the
    paper's arms, D3 and D2 were scored in different places). Files named SET__ARM__sSEED__bN
    (scripts/judge_d2.sh) are training seeds of one arm: a state's regret is its mean over seeds,
    as in scripts/compare_d2.py. rename maps arm/mode labels, e.g. new-nn/top1 -> D2/top1."""
    rename = rename or {}
    acc: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "scored", f"*_b{budget}.jsonl"))):
            seeded = SEED_RE.search(path) is not None
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    arm = f"{r['arm']}/{r['mode']}"
                    arm = rename.get(arm, arm)
                    for key in regime_keys(r):
                        cell = acc[key][arm][r["id"]]
                        if not seeded:
                            cell.clear()          # one file per arm: last one wins, as before
                        cell.append(r["regret"])
    return {k: {a: {i: sum(v) / len(v) for i, v in ids.items()} for a, ids in arms.items()}
            for k, arms in acc.items()}


def paired_diff(a: dict, b: dict, seed: int = 0, reps: int = 1000):
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    diffs = [a[i] - b[i] for i in ids]
    m, lo, hi = mean_ci(diffs, seed, reps)
    return {"n": len(ids), "diff": m, "ci_lo": lo, "ci_hi": hi,
            "significant": bool(lo is not None and (lo > 0 or hi < 0))}


def sign(x: float) -> int:
    return (x > 0) - (x < 0)


def verdict(ref: dict, other: dict) -> str:
    if ref["significant"]:
        if sign(other["diff"]) != sign(ref["diff"]):
            return "flips"
        return "holds" if other["significant"] else "weakens"
    return "tie stays" if not other["significant"] else "tie broken"


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return None if sx == 0 or sy == 0 else sxy / (sx * sy)


def true_value_agreement(states: dict, tv_ref: dict, tv_other: dict) -> dict:
    """Same best action (same tie-break), mean per-state Spearman, pooled Spearman."""
    same, n, per_state, xs, ys = 0, 0, [], [], []
    for sid, s in states.items():
        a, b = tv_ref.get(sid), tv_other.get(sid)
        if not a or not b or None in a or None in b:
            continue
        n += 1
        same += choose(a, tie_rng(sid)) == choose(b, tie_rng(sid))
        rho = spearman(a, b)
        if rho is not None:
            per_state.append(rho)
        xs += a
        ys += b
    return {"n_states": n, "same_best_action": round(same / n, 4) if n else None,
            "mean_state_spearman": round(sum(per_state) / len(per_state), 4) if per_state else None,
            "pooled_spearman": round(spearman(xs, ys), 4) if spearman(xs, ys) is not None else None}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judge", action="append", required=True,
                   help="name=folder[,folder...]; true values are read from the first folder")
    p.add_argument("--rename", action="append", default=[],
                   help="old=new arm/mode label, e.g. new-nn/top1=D2/top1 (repeatable)")
    p.add_argument("--reference", required=True)
    p.add_argument("--budget", type=int, default=256)
    p.add_argument("--states-dir", default="data/eval")
    p.add_argument("--out-dir", default="results/judges")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    folders = {name: f.split(",") for name, f in (j.split("=", 1) for j in args.judge)}
    judges = {name: fs[0] for name, fs in folders.items()}
    if args.reference not in judges:
        p.error("--reference must be one of the --judge names")
    rename = dict(r.split("=", 1) for r in args.rename)
    scored = {name: load_scored(fs, args.budget, rename) for name, fs in folders.items()}

    regret_rows, diff_rows = [], []
    diffs: dict = {}
    for name, by_regime in scored.items():
        for regime, arms in sorted(by_regime.items()):
            for arm, vals in sorted(arms.items()):
                m, lo, hi = mean_ci(list(vals.values()), args.seed)
                regret_rows.append({"judge": name, "regime": regime, "arm": arm, "n": len(vals),
                                    "regret": m, "ci_lo": lo, "ci_hi": hi})
            for a, b in PAIRS:
                if a in arms and b in arms:
                    d = paired_diff(arms[a], arms[b], args.seed)
                    if d:
                        diffs[(name, regime, a, b)] = d
                        diff_rows.append({"judge": name, "regime": regime, "pair": f"{a} - {b}", **d})

    concl_rows = []
    for (name, regime, a, b), d in sorted(diffs.items()):
        if name == args.reference:
            continue
        ref = diffs.get((args.reference, regime, a, b))
        if ref:
            concl_rows.append({"judge": name, "regime": regime, "pair": f"{a} - {b}",
                               "ref_diff": ref["diff"], "ref_significant": ref["significant"],
                               "diff": d["diff"], "significant": d["significant"],
                               "verdict": verdict(ref, d)})

    agree_rows, reward_rows = [], []
    for s in SETS:
        sp = os.path.join(args.states_dir, f"{s}_branched_states.jsonl")
        if not os.path.exists(sp):
            continue
        states = load_states([sp])
        tvs = {name: load_true_values([os.path.join(folder, f"{s}_true_values.jsonl")])
               for name, folder in judges.items()
               if os.path.exists(os.path.join(folder, f"{s}_true_values.jsonl"))}
        for name, tv in tvs.items():
            for c in judge_check(states, tv):
                reward_rows.append({"judge": name, "set": s, **c})
            if name != args.reference and args.reference in tvs:
                agree_rows.append({"judge": name, "vs": args.reference, "set": s,
                                   **true_value_agreement(states, tvs[args.reference], tv)})

    out = args.out_dir
    write_csv(os.path.join(out, "regret.csv"), regret_rows)
    write_csv(os.path.join(out, "differences.csv"), diff_rows)
    write_csv(os.path.join(out, "conclusions.csv"), concl_rows)
    write_csv(os.path.join(out, "agreement.csv"), agree_rows)
    write_csv(os.path.join(out, "judge_vs_reward.csv"), reward_rows)

    print(f"Budget n={args.budget}, reference judge: {args.reference}")
    for r in agree_rows:
        print(f"agreement {r['judge']} vs {r['vs']} on {r['set']}: same best action "
              f"{r['same_best_action']}, mean per-state Spearman {r['mean_state_spearman']}")
    for r in reward_rows:
        print(f"judge vs game reward, {r['judge']} on {r['set']}: {r['agreement']} ({r['n_pairs']} pairs)")
    tally = defaultdict(lambda: defaultdict(int))
    for r in concl_rows:
        tally[r["judge"]][r["verdict"]] += 1
        if r["verdict"] in ("flips", "tie broken", "weakens"):
            print(f"  ! {r['judge']} {r['regime']} {r['pair']}: {r['verdict']} "
                  f"(ref {r['ref_diff']}, now {r['diff']})")
    for name, t in tally.items():
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in sorted(t.items())))
    print(f"Saved CSVs in {out}")


if __name__ == "__main__":
    main()
