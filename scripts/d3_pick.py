#!/usr/bin/env python
"""Pick D3's LLM-JEPA settings (lambda, k) from the pilot, automatically and by a fixed rule.

Rule (set before seeing any result): mean held-out exact match over the pilot budgets
(n=256 and 1024) at the last pilot step (320), on held-out TRAINING games only. A run whose
next-observation vectors collapsed (effective rank < 2 at the last step) is excluded. Ties
go to the smaller lambda, then the smaller k. Plain-cosine (v1) and InfoNCE (v2) runs
compete under the same rule. Arm F's score at the same step and at its last
step (compute-matched) is printed next to it for the record; it does not change the pick.

Usage: python scripts/d3_pick.py [outputs/d3] -> writes outputs/d3/chosen.json
"""
import json
import sys
from pathlib import Path


def score_at(res, step):
    vals = []
    for b in res["budgets"].values():
        e = [x for x in b["evals"] if x["step"] == step]
        if e:
            vals.append(e[0]["exact"])
    return sum(vals) / len(vals) if vals else None


def collapsed(res, step):
    for b in res["budgets"].values():
        e = [x for x in b["evals"] if x["step"] == step]
        if e and e[0].get("embed", {}).get("erank_target", 99) < 2:
            return True
    return False


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/d3")
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("pilot_*/pilot.json"))}
    if not runs:
        sys.exit(f"no pilot results under {root}")
    step = 320
    table, f = [], None
    for name, r in runs.items():
        s = score_at(r, step)
        if r.get("arm") == "F":
            last = max(e["step"] for b in r["budgets"].values() for e in b["evals"])
            f = {"name": name, "exact_at_320": s, "last_step": last, "exact_at_last": score_at(r, last)}
            continue
        if s is None:
            continue
        table.append({"name": name, "lambda": float(r["jepa_lambda"]), "k": int(r["jepa_k"]),
                      "loss": r.get("jepa_loss", "cos"), "layer": int(r.get("jepa_layer", -1)),
                      "exact_at_320": s, "collapsed": collapsed(r, step)})
    ok = [t for t in table if not t["collapsed"]]
    if not ok:
        sys.exit("every D3 pilot run collapsed or failed: no pick")
    best = sorted(ok, key=lambda t: (-round(t["exact_at_320"], 4), t["lambda"], t["k"]))[0]
    out = {"rule": "mean exact over n=256,1024 at step 320, held-out training games; no collapse",
           "chosen": {"jepa_lambda": best["lambda"], "jepa_k": best["k"], "jepa_loss": best["loss"],
                      "jepa_layer": best["layer"]},
           "d3_runs": table, "F": f,
           "widen_grid_hint": best["lambda"] == max(t["lambda"] for t in table)}
    (root / "chosen.json").write_text(json.dumps(out, indent=2))
    for t in sorted(table, key=lambda t: -t["exact_at_320"]):
        print(f"  {t['name']:<36} exact {t['exact_at_320']:.3f}{'  COLLAPSED' if t['collapsed'] else ''}")
    if f:
        print(f"  F at 320: {f['exact_at_320']:.3f}   F at {f['last_step']} (compute-matched): {f['exact_at_last']:.3f}")
    print(f"chosen loss={best['loss']} lambda={best['lambda']} k={best['k']} -> {root / 'chosen.json'}")


if __name__ == "__main__":
    main()
