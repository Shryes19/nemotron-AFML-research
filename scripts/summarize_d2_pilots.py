"""Summarise D2 pilot runs: final tuning-row scores and collapse labels, mean +- sd over seeds.

Usage: python scripts/summarize_d2_pilots.py outputs/d2/step6_*
Run folders are grouped by name with the trailing _s<seed> removed.
"""
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from jepa.d2.collapse_guard import collapse_label  # noqa: E402

KEYS = ["c_res", "nn_exact", "nn_f1", "f_Z_tune"]


def fmt(xs):
    if not xs:
        return "-"
    return f"{st.mean(xs):.3f}" + (f" ± {st.stdev(xs):.3f}" if len(xs) > 1 else "")


def main(dirs):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for d in sorted(x for x in dirs if os.path.isdir(x)):
        arm = re.sub(r"_s\d+$", "", os.path.basename(d.rstrip("/")))
        for f in glob.glob(os.path.join(d, "pilot_history_*.json")):
            n = int(re.search(r"_(\d+)\.json$", f).group(1))
            hist = json.load(open(f))
            evals = [h["eval"] for h in hist if "eval" in h]
            if not evals:
                continue
            g = groups[arm][n]
            for k in KEYS:
                g[k].append(evals[-1][k])
            late = [h["input_centered_energy_fraction"] for h in hist[len(hist) // 2:]]
            g["f_H_late_min"].append(min(late))
            g["label"].append(collapse_label(min(late)))
    print("| arm | n | seeds | c_res | nn exact | nn F1 | f_Z tune | min f_H (2nd half) | labels |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in sorted(groups):
        for n in sorted(groups[arm]):
            g = groups[arm][n]
            print(f"| {arm} | {n} | {len(g['c_res'])} | " + " | ".join(fmt(g[k]) for k in KEYS)
                  + f" | {fmt(g['f_H_late_min'])} | {', '.join(g['label'])} |")


if __name__ == "__main__":
    main(sys.argv[1:])
