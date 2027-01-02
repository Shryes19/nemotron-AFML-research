#!/usr/bin/env python
"""Low-copy full-run read-out: decision regret of every arm on tau-bench, AppWorld and WebShop at
every budget and seed (lower is better), and paired differences pooled over budgets and seeds.

Inputs: results/utility_lowcopy/scored (n = 256, seed 0: the pilot) and
results/utility_lowcopy_full/b<n>_s<seed>/scored. Old D and G have one seed; their files in the
seed-1/2 folders score the same candidates again, so only seed 0 of them is used.

Reading rule (the pilot's, written before any score): the latent "earns its place" only if
D2-obs_act beats control-obs_act_nolatent with a 95% CI excluding 0. Paired differences are per
state, averaged over the seeds both arms have, then over budgets; the CI resamples states (the
same resample for every budget and seed, since the states are the same).

    python scripts/lowcopy_full_compare.py --out results/utility_lowcopy_full/compare_full.json
"""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ONE_SEED = {"D", "G"}
PAIRS = [("D2-nn", "D"), ("D2-nn", "F"), ("D2-nn", "G"), ("D2-dec", "D"), ("D2-dec", "F"),
         ("D2-dec", "G"), ("D2-obs_act", "D"), ("D2-obs_act", "F"), ("D2-obs_act", "G"),
         ("D2-obs_act", "control-obs_act_nolatent"), ("control-obs_act_nolatent", "F"),
         ("F", "G"), ("D", "F")]


def load_dir(scored, b, s, data):
    for path in sorted(Path(scored).glob("*.jsonl")):
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not rows:
            continue
        env, arm = rows[0]["env"], rows[0]["arm"]
        if arm in ONE_SEED and s != 0:
            continue
        data[env][arm][b][s] = {r["id"]: r["regret"] for r in rows if r.get("regret") is not None}


def load(root_pilot, root_full):
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))   # env arm budget seed {id: regret}
    if Path(root_pilot, "scored").is_dir():
        load_dir(Path(root_pilot, "scored"), 256, 0, data)
    for d in sorted(Path(root_full).glob("b*_s*")):
        m = re.fullmatch(r"b(\d+)_s(\d+)", d.name)
        if m and Path(d, "scored").is_dir():
            load_dir(Path(d, "scored"), int(m.group(1)), int(m.group(2)), data)
    return data


def per_state(cell):
    """{seed: {id: r}} -> {id: mean over seeds}"""
    ids = set.intersection(*(set(v) for v in cell.values()))
    return {i: sum(v[i] for v in cell.values()) / len(cell) for i in ids}


def boot(ids, fn, reps=2000, seed=0):
    rng = random.Random(seed)
    m = fn(ids)
    bs = sorted(fn(rng.choices(ids, k=len(ids))) for _ in range(reps))
    return m, bs[int(0.025 * reps)], bs[int(0.975 * reps) - 1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pilot", default="results/utility_lowcopy")
    p.add_argument("--full", default="results/utility_lowcopy_full")
    p.add_argument("--out", default="results/utility_lowcopy_full/compare_full.json")
    args = p.parse_args()
    data = load(args.pilot, args.full)
    report = {"cells": [], "pairs": {}}
    table = []
    for env in sorted(data):
        arms = data[env]
        budgets = sorted({b for a in arms.values() for b in a})
        print(f"\n== {env}: mean regret per budget (seeds averaged; [seed count])")
        print("  " + "arm".ljust(26) + "".join(f"{b:>11d}" for b in budgets))
        for arm in sorted(arms):
            line = "  " + arm.ljust(26)
            for b in budgets:
                cell = arms[arm].get(b)
                if not cell:
                    line += " " * 11
                    continue
                seeds = {s: sum(v.values()) / len(v) for s, v in cell.items()}
                m = sum(seeds.values()) / len(seeds)
                line += f"{m:7.3f} [{len(seeds)}]"
                row = {"env": env, "arm": arm, "budget": b, "mean": m, "seeds": len(seeds),
                       "per_seed": seeds, "n_states": min(len(v) for v in cell.values())}
                report["cells"].append(row)
                table.append(row)
            print(line)
        print(f"-- {env}: paired A - B over all shared budgets (below 0 = A better)")
        for a, b in PAIRS:
            if a not in arms or b not in arms:
                continue
            shared = sorted(set(arms[a]) & set(arms[b]))
            if not shared:
                continue
            pa = {n: per_state(arms[a][n]) for n in shared}
            pb = {n: per_state(arms[b][n]) for n in shared}
            ids = sorted(set.intersection(*(set(pa[n]) & set(pb[n]) for n in shared)))

            def fn(sample, pa=pa, pb=pb, shared=shared):
                return sum(sum(pa[n][i] - pb[n][i] for i in sample) / len(sample) for n in shared) / len(shared)

            m, lo, hi = boot(ids, fn)
            verdict = "A better" if hi < 0 else ("B better" if lo > 0 else "tie")
            report["pairs"][f"{env}/{a}-{b}"] = {"mean": m, "lo": lo, "hi": hi, "states": len(ids),
                                                 "budgets": shared, "verdict": verdict}
            print(f"  {a:26s} - {b:26s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {verdict}  ({len(shared)} budgets)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    with open(Path(args.out).with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "arm", "budget", "mean_regret", "seeds", "n_states"])
        for r in table:
            w.writerow([r["env"], r["arm"], r["budget"], round(r["mean"], 4), r["seeds"], r["n_states"]])
    print(f"\nwrote {args.out} and {Path(args.out).with_suffix('.csv')}")


if __name__ == "__main__":
    main()
