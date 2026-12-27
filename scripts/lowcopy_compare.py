#!/usr/bin/env python
"""Low-copy pilot read-out: every arm's decision regret on tau-bench and AppWorld (lower is better),
and paired differences with 95% bootstrap CIs over states (docs/LOWCOPY_PILOT.md).

Reading rule, written before any score exists: JEPA's main read-outs are D2-nn (same read-out as old
D) and D2-dec (its light decoder); D2-obs_act is the decoder that also reads the observation and
action, and control-obs_act_nolatent the same decoder with no JEPA vector. The latent "earns its
place" only if D2-obs_act beats the control with a CI that excludes 0. This is a one-seed pilot at
n = 256: a direction, not a claim.

    python scripts/lowcopy_compare.py --scored results/utility_lowcopy/scored --out compare.json
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

PAIRS = [("D2-nn", "F"), ("D2-nn", "G"), ("D2-nn", "D"), ("D2-dec", "F"), ("D2-dec", "G"),
         ("D2-obs_act", "F"), ("D2-obs_act", "G"), ("D2-obs_act", "control-obs_act_nolatent"),
         ("F", "G"), ("D", "F")]


def load(scored_dir):
    """{env: {arm: {state id: regret}}} from <env>_<arm>_b<n>.jsonl files."""
    out = defaultdict(dict)
    for path in sorted(Path(scored_dir).glob("*.jsonl")):
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not rows:
            continue
        env, arm = rows[0]["env"], rows[0]["arm"]
        out[env][arm] = {r["id"]: r["regret"] for r in rows if r.get("regret") is not None}
    return out


def mean_ci(xs, reps=2000, seed=0):
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    boots = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(reps))
    return m, boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scored", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    data = load(args.scored)
    report = {"arms": {}, "pairs": {}}
    for env in sorted(data):
        print(f"\n== {env}: mean regret (95% CI), n states")
        for arm, r in sorted(data[env].items(), key=lambda kv: sum(kv[1].values()) / len(kv[1])):
            m, lo, hi = mean_ci(list(r.values()))
            report["arms"][f"{env}/{arm}"] = {"mean": m, "lo": lo, "hi": hi, "n": len(r)}
            print(f"  {arm:28s} {m:5.2f} [{lo:4.2f}, {hi:4.2f}]  n={len(r)}")
        print(f"-- {env}: paired difference A - B (below 0 = A better)")
        for a, b in PAIRS:
            if a not in data[env] or b not in data[env]:
                continue
            ids = sorted(set(data[env][a]) & set(data[env][b]))
            m, lo, hi = mean_ci([data[env][a][i] - data[env][b][i] for i in ids])
            verdict = "A better" if hi < 0 else ("B better" if lo > 0 else "tie")
            report["pairs"][f"{env}/{a}-{b}"] = {"mean": m, "lo": lo, "hi": hi, "n": len(ids), "verdict": verdict}
            print(f"  {a:12s} - {b:26s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {verdict}")
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
