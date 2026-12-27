#!/usr/bin/env python
"""D2 against G, F and old D on decision regret (lower is better), paired by state.

Rule, written 26 Dec 2026 before any D2 decision score exists: the main read-out is nn (nearest
neighbour, top-1), the same read-out as old D; dec is reported next to it but never picked by its
score. "D2 beats X" needs the pooled difference below 0 with its 95% paired bootstrap CI excluding 0,
on the full runs (all sets and budgets, 3 seeds). Anything scored on fewer cells is a preview.

Seeds of one arm are averaged per state first. Pooled = mean over sets of the mean over states, where
a state keeps all its budgets together. The CI resamples states only, not training seeds (G, F and D
have one seed), so the spread over D2 seeds is printed separately.

    python scripts/compare_d2.py --scored results/utility_d2/<name>/scored --out <file.json>
"""
import argparse
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

SETS = ["bytesized32", "alfworld", "sciworld", "sciworld_seen"]


def regrets(path):
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["id"]: r["regret"] for r in rows if r["regret"] is not None}


def group_mean(groups):
    return sum(sum(g) / len(g) for g in groups) / len(groups)


def ci(groups, reps=2000, seed=0):
    rng = random.Random(seed)
    boots = sorted(group_mean([rng.choices(g, k=len(g)) for g in groups]) for _ in range(reps))
    return group_mean(groups), boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]


def check_repeat(old, new, tol=0.05):
    a, b = regrets(old), regrets(new)
    ids = sorted(set(a) & set(b))
    same = sum(a[i] == b[i] for i in ids) / max(1, len(ids))
    print(f"judge repeat on arm F: {len(ids)} states, same regret {same:.1%}")
    if len(ids) < len(a) or same < 1 - tol:
        sys.exit("the judge does not reproduce the committed F scores: stop and check the setup")


def compare(mine, other):
    """mine: {(set, n): {seed: {id: regret}}}; other: {(set, n): {id: regret}}. Shared cells only."""
    cells, by_set = [], defaultdict(lambda: defaultdict(list))
    for (s, n) in sorted(set(mine) & set(other), key=lambda c: (SETS.index(c[0]), c[1])):
        ids = set(other[s, n])
        for r in mine[s, n].values():
            ids &= set(r)
        ids = sorted(ids)
        avg = {i: st.mean(r[i] for r in mine[s, n].values()) for i in ids}
        diff = [avg[i] - other[s, n][i] for i in ids]
        for i, d in zip(ids, diff):
            by_set[s][i].append(d)
        m, lo, hi = ci([diff])
        cells.append({"set": s, "n": n, "states": len(ids), "seeds": len(mine[s, n]),
                      "d2": st.mean(avg.values()), "other": st.mean(other[s, n][i] for i in ids),
                      "diff": m, "lo": lo, "hi": hi})
    if not cells:
        return None
    m, lo, hi = ci([[sum(v) / len(v) for v in d.values()] for d in by_set.values()])
    return {"cells": cells, "pooled": {"diff": m, "lo": lo, "hi": hi, "n_cells": len(cells)}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-repeat", nargs=2, metavar=("OLD", "NEW"))
    p.add_argument("--scored")
    p.add_argument("--base", default="results/utility/scored")
    p.add_argument("--out")
    args = p.parse_args()
    if args.check_repeat:
        return check_repeat(*args.check_repeat)
    arms = defaultdict(lambda: defaultdict(dict))
    for f in sorted(Path(args.scored).glob("*.jsonl")):
        s, arm, seed, n = f.stem.split("__")
        arms[arm][s, int(n[1:])][seed] = regrets(f)
    if not arms:
        sys.exit(f"no scored files in {args.scored}")
    out = {}
    for arm, mine in sorted(arms.items()):
        out[arm] = {}
        print(f"\n== {arm}: regret (lower is better)")
        print(f"{'set':<14}{'n':>5}{'seeds':>6}  vs{'D2':>8}{'other':>8}{'diff':>8}   95% CI")
        others = {a: {(s, n): regrets(q) for (s, n) in mine
                      if (q := Path(args.base) / f"{s}_{a}_top1_b{n}.jsonl").exists()} for a in "GFD"}
        others.update({a: {c: {i: st.mean(r[i] for r in v.values()) for i in set.intersection(*map(set, v.values()))}
                           for c, v in arms[a].items()}
                       for a in arms if a != arm and (a.split("-")[-1] == arm.split("-")[-1]
                                                      or a.endswith("-obs_act_nolatent"))})
        for name, other in others.items():
            res = compare(mine, other)
            if res is None:
                continue
            out[arm][name] = res
            for c in res["cells"]:
                print(f"{c['set']:<14}{c['n']:>5}{c['seeds']:>6}  {name} {c['d2']:>7.3f}{c['other']:>8.3f}"
                      f"{c['diff']:>+8.3f}   [{c['lo']:+.3f}, {c['hi']:+.3f}]")
        for c, by_seed in sorted(mine.items(), key=lambda x: (SETS.index(x[0][0]), x[0][1])):
            if len(by_seed) > 1:
                print(f"seeds {c[0]} n={c[1]}: " + " ".join(f"{k} {st.mean(r.values()):.3f}" for k, r in by_seed.items()))
        for name, res in out[arm].items():
            q = res["pooled"]
            print(f"POOLED {arm} - {name}: {q['diff']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] over {q['n_cells']} cells")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
