#!/usr/bin/env python
"""D3 against F, G and D on decision regret (lower is better), paired by state.

Rule for running D3 seeds 1 and 2, written 26 Dec 2026 before any D3 decision score exists:
D3 "looks good" only if its regret, averaged over the 4 branched sets and 6 budgets, is below
F's and the 95% paired bootstrap CI of that difference excludes 0. States are resampled within
each set; a state keeps all its budgets together. One training seed per arm, so the CI covers
the choice of states, not training luck. Per-set, per-budget rows are descriptive only.

    python scripts/compare_d3_f.py --d3 results/utility_d3/scored --out results/utility_d3/d3_vs_f.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

SETS = ["bytesized32", "alfworld", "sciworld", "sciworld_seen"]
BUDGETS = [32, 64, 128, 256, 512, 1024]


def regrets(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return {r["id"]: r["regret"] for r in rows if r["regret"] is not None}


def ci(groups, reps=2000, seed=0):
    """Mean of group means, with a 95% bootstrap CI that resamples states within each group."""
    rng = random.Random(seed)
    mean = lambda gs: sum(sum(g) / len(g) for g in gs) / len(gs)  # noqa: E731
    boots = sorted(mean([rng.choices(g, k=len(g)) for g in groups]) for _ in range(reps))
    return mean(groups), boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]


def check_repeat(old, new, tol=0.05):
    a, b = regrets(old), regrets(new)
    ids = sorted(set(a) & set(b))
    same = sum(a[i] == b[i] for i in ids) / max(1, len(ids))
    ma, mb = (sum(x[i] for i in ids) / max(1, len(ids)) for x in (a, b))
    print(f"judge repeat on arm F: {len(ids)} states, same regret {same:.1%}, mean {ma:.3f} -> {mb:.3f}")
    if len(ids) < len(a) or same < 1 - tol:
        sys.exit("the judge does not reproduce the committed F scores: stop and check the setup")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-repeat", nargs=2, metavar=("OLD", "NEW"))
    p.add_argument("--d3", default="results/utility_d3/scored")
    p.add_argument("--base", default="results/utility/scored")
    p.add_argument("--out", default="results/utility_d3/d3_vs_f.json")
    args = p.parse_args()
    if args.check_repeat:
        return check_repeat(*args.check_repeat)
    out = {"cells": [], "pooled": {}}
    for other in ("F", "G", "D"):
        pooled = []
        for s in SETS:
            by_state = {}
            for n in BUDGETS:
                a = regrets(f"{args.d3}/{s}_D3_top1_b{n}.jsonl")
                b = regrets(f"{args.base}/{s}_{other}_top1_b{n}.jsonl")
                if set(a) != set(b):
                    print(f"note: {s} n={n}: {len(set(a) ^ set(b))} states not scored by both arms")
                d = {i: a[i] - b[i] for i in sorted(set(a) & set(b))}
                for i, v in d.items():
                    by_state.setdefault(i, []).append(v)
                m, lo, hi = ci([list(d.values())])
                out["cells"].append({"set": s, "n": n, "vs": other, "states": len(d),
                                     "d3": sum(a[i] for i in d) / len(d),
                                     "other": sum(b[i] for i in d) / len(d),
                                     "diff": m, "lo": lo, "hi": hi})
            pooled.append([sum(v) / len(v) for v in by_state.values()])
        m, lo, hi = ci(pooled)
        out["pooled"][other] = {"diff": m, "lo": lo, "hi": hi}
    out["looks_good"] = out["pooled"]["F"]["hi"] < 0
    print(f"{'set':<14}{'n':>5}  vs {'D3':>6}{'other':>7}{'diff':>8}   95% CI")
    for c in out["cells"]:
        print(f"{c['set']:<14}{c['n']:>5}  {c['vs']}  {c['d3']:>6.3f}{c['other']:>7.3f}{c['diff']:>+8.3f}"
              f"   [{c['lo']:+.3f}, {c['hi']:+.3f}]")
    for k, v in out["pooled"].items():
        print(f"POOLED D3 - {k}: {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    print("rule: D3 looks good" if out["looks_good"] else "rule: D3 does not beat F, no more seeds")
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
