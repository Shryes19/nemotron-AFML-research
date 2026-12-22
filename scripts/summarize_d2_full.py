"""Summarise full D2 runs (decoder trained): held-out fidelity, mean +- sd over seeds.

Usage: python scripts/summarize_d2_full.py outputs/d2/dec_*
Run folders are grouped by name with the trailing _s<seed> removed.
"""
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict


def fmt(xs):
    if not xs:
        return "-"
    return f"{st.mean(xs):.3f}" + (f" ± {st.stdev(xs):.3f}" if len(xs) > 1 else "")


def main(dirs):
    g = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for d in sorted(x for x in dirs if os.path.isdir(x)):
        f = os.path.join(d, "results.json")
        if not os.path.exists(f):
            continue
        arm = re.sub(r"_s\d+$", "", os.path.basename(d.rstrip("/")))
        for n, r in json.load(open(f)).get("budgets", {}).items():
            if "fidelity" not in r:
                continue
            cell = g[arm][int(n)]
            cell["c_res"].append(r["c_res"])
            cell["sigma"].append(r["sigma"])
            for src in ("decoder", "nearest", "true_vector_decoder"):
                cell[f"{src}_exact"].append(r["fidelity"][src]["exact"])
                cell[f"{src}_f1"].append(r["fidelity"][src]["word_f1"])
            cell["reach"].append(r["fidelity"]["reach"])
    cols = ["c_res", "sigma", "decoder_exact", "decoder_f1", "nearest_exact", "nearest_f1",
            "true_vector_decoder_exact", "true_vector_decoder_f1", "reach"]
    print("| arm | n | seeds | " + " | ".join(cols) + " |")
    print("|---|---|---|" + "---|" * len(cols))
    for arm in sorted(g):
        for n in sorted(g[arm]):
            c = g[arm][n]
            print(f"| {arm} | {n} | {len(c['c_res'])} | " + " | ".join(fmt(c[k]) for k in cols) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
