#!/usr/bin/env python
"""G/F extra seeds and size controls, on decision regret (lower is better), paired by state.

Rules written 27 Dec 2026, BEFORE any of these scores exist (same bootstrap as compare_d3_f.py:
states resampled within each set, a state keeps all its budgets together, 95% CI).

Seeds (arms F and G, seeds 42 = the paper's run, 43, 44):
  - Report each arm's regret per set x budget as the mean over 3 seeds, with the seed SD.
  - The paper's G-vs-F direction "holds" if the pooled F - G difference of the 3-seed means
    has the same sign as the seed-42-only difference and its CI excludes 0; "weakens" if the
    sign is the same but the CI includes 0; "flips" if the sign changes. If seed 42 alone was
    already not significant: "still no clear difference", or "now clear" if 3 seeds exclude 0.
  - Seed spread: SD over seeds of each arm's pooled regret. Any D2/D3 gap to F or G smaller than
    2 x this SD is called "within seed noise" in the paper.
  - Writes per-state 3-seed means (arms F3 and G3) so other compare scripts can use them.
Size (one seed each, as the plan says):
  - Small G = arm G's prompts with Qwen2.5-1.5B-Instruct (F's model). Big F = Qwen2.5-7B-Instruct
    + QLoRA, all 6 budgets (256 and 1024 first). Method at equal size: F - G1.5B (1.5B) and F7B - G (7B).
  - "Method, not size": both differences have the same sign and both CIs exclude 0.
    "Size confound": the two signs differ. Otherwise "unclear". Big-F rows use only its budgets.

    python scripts/compare_gf.py --new results/utility_gf/scored --out results/utility_gf/gf.json
"""
import argparse
import json
import statistics
from pathlib import Path

SETS = ["bytesized32", "alfworld", "sciworld", "sciworld_seen"]
BUDGETS = [32, 64, 128, 256, 512, 1024]
SEEDS = [42, 43, 44]


def regrets(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return {r["id"]: r["regret"] for r in rows if r["regret"] is not None}


def ci(groups, reps=2000, seed=0):
    import random
    rng = random.Random(seed)
    mean = lambda gs: sum(sum(g) / len(g) for g in gs) / len(gs)  # noqa: E731
    boots = sorted(mean([rng.choices(g, k=len(g)) for g in groups]) for _ in range(reps))
    return mean(groups), boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]


class Scores:
    def __init__(self, base, new):
        self.base, self.new = Path(base), Path(new)

    def get(self, s, arm, n):
        """arm: F/G/D (paper, seed 42), F_s43 ..., G1.5B, F7B, or F3/G3 (3-seed mean)."""
        if arm in ("F3", "G3"):
            per = [self.get(s, f"{arm[0]}_s{k}" if k != 42 else arm[0], n) for k in SEEDS]
            if any(p is None for p in per):
                return None
            ids = set.intersection(*(set(p) for p in per))
            return {i: sum(p[i] for p in per) / 3 for i in ids}
        f = (self.base if arm in ("F", "G", "D") else self.new) / f"{s}_{arm}_top1_b{n}.jsonl"
        return regrets(f) if f.exists() else None


def check_repeat(old, new, tol=0.05):
    """Same check as compare_d3_f.py: the judge must reproduce the committed arm F scores."""
    import sys
    a, b = regrets(old), regrets(new)
    ids = sorted(set(a) & set(b))
    same = sum(a[i] == b[i] for i in ids) / max(1, len(ids))
    print(f"judge repeat on arm F: {len(ids)} states, same regret {same:.1%}")
    if len(ids) < len(a) or same < 1 - tol:
        sys.exit("the judge does not reproduce the committed F scores: stop and check the setup")


def pooled_diff(sc, a, b, budgets):
    groups, cells = [], []
    for s in SETS:
        by_state = {}
        for n in budgets:
            x, y = sc.get(s, a, n), sc.get(s, b, n)
            if x is None or y is None:
                return None, cells
            d = {i: x[i] - y[i] for i in sorted(set(x) & set(y))}
            for i, v in d.items():
                by_state.setdefault(i, []).append(v)
            m, lo, hi = ci([list(d.values())])
            cells.append({"set": s, "n": n, "a": a, "b": b, "states": len(d),
                          "reg_a": sum(x[i] for i in d) / len(d), "reg_b": sum(y[i] for i in d) / len(d),
                          "diff": m, "lo": lo, "hi": hi})
        groups.append([sum(v) / len(v) for v in by_state.values()])
    m, lo, hi = ci(groups)
    return {"a": a, "b": b, "budgets": budgets, "diff": m, "lo": lo, "hi": hi}, cells


def pooled_mean(sc, arm):
    vals = []
    for s in SETS:
        per = [sc.get(s, arm, n) for n in BUDGETS]
        if any(p is None for p in per):
            return None
        vals.append(sum(sum(p.values()) / len(p) for p in per) / len(per))
    return sum(vals) / len(vals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="results/utility/scored")
    p.add_argument("--new", default="results/utility_gf/scored")
    p.add_argument("--out", default="results/utility_gf/gf.json")
    p.add_argument("--big-f-budgets", type=int, nargs="+", default=BUDGETS)
    p.add_argument("--check-repeat", nargs=2, metavar=("OLD", "NEW"))
    args = p.parse_args()
    if args.check_repeat:
        return check_repeat(*args.check_repeat)
    sc = Scores(args.base, args.new)
    out = {"comparisons": [], "cells": [], "seed_sd": {}, "verdicts": {}}

    def add(a, b, budgets=BUDGETS):
        r, cells = pooled_diff(sc, a, b, budgets)
        if r is None:
            print(f"skip {a} - {b}: scores missing")
            return None
        out["comparisons"].append(r)
        out["cells"] += cells
        print(f"POOLED {a:>6} - {b:<6} {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  budgets {budgets}")
        return r

    # seeds
    for arm in ("F", "G"):
        ms = [pooled_mean(sc, arm if k == 42 else f"{arm}_s{k}") for k in SEEDS]
        if all(m is not None for m in ms):
            out["seed_sd"][arm] = {"pooled_by_seed": dict(zip(map(str, SEEDS), ms)),
                                   "sd": statistics.stdev(ms)}
            print(f"{arm} pooled regret by seed {[round(m, 3) for m in ms]}  SD {statistics.stdev(ms):.3f}")
    one, three = add("F", "G"), add("F3", "G3")
    if one and three:
        same = (one["diff"] > 0) == (three["diff"] > 0)
        excl = three["lo"] > 0 or three["hi"] < 0
        was = one["lo"] > 0 or one["hi"] < 0
        if not was:
            v = "now clear" if excl else "still no clear difference"
        else:
            v = "flips" if not same else "holds" if excl else "weakens"
        out["verdicts"]["g_vs_f_seeds"] = v
    for arm in ("F3", "G3"):     # per-state 3-seed means for other compare scripts
        d = Path(args.new).parent / "seed_mean"
        for s in SETS:
            for n in BUDGETS:
                m = sc.get(s, arm, n)
                if m is not None:
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{s}_{arm}_top1_b{n}.jsonl").write_text(
                        "".join(json.dumps({"id": i, "regret": v}) + "\n" for i, v in sorted(m.items())))

    # size
    small = add("F", "G1.5B")
    big = add("F7B", "G", args.big_f_budgets)
    add("G1.5B", "G")
    add("F7B", "F", args.big_f_budgets)
    if small and big:
        sig = lambda r: r["lo"] > 0 or r["hi"] < 0  # noqa: E731
        if (small["diff"] > 0) != (big["diff"] > 0):
            v = "size confound"
        elif sig(small) and sig(big):
            v = "method, not size"
        else:
            v = "unclear"
        out["verdicts"]["size"] = v
    for k, v in out["verdicts"].items():
        print(f"VERDICT {k}: {v}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
