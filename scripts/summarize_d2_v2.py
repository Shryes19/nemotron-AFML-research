"""Summarise D2 runs including the v2 read-outs: held-out and tuning-row exact match per budget.

    .venv-sft/bin/python scripts/summarize_d2_v2.py outputs/d2/v2_* outputs/d2/full_bytesized32_*
"""
import json
import sys
from pathlib import Path

KEYS = ["decoder", "nearest", "nearest_teacher", "nearest_combo", "true_vector_decoder"]


def main(paths):
    print("| run | n | c_res | " + " | ".join(f"{k} (held-out / tune)" for k in KEYS) + " | reach |")
    print("|---|---|---|" + "---|" * len(KEYS) + "---|")
    for p in paths:
        f = Path(p) / "results.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        for n, b in sorted(r["budgets"].items(), key=lambda kv: int(kv[0])):
            if "fidelity" not in b:
                continue
            fid, tune = b["fidelity"], b.get("tune_fidelity", {})
            cells = []
            for k in KEYS:
                h = fid.get(k, {}).get("exact")
                t = tune.get(k, {}).get("exact")
                cells.append("-" if h is None else f"{h:.3f} / {'-' if t is None else f'{t:.3f}'}")
            print(f"| {Path(p).name} | {n} | {b.get('c_res', '-')} | " + " | ".join(cells)
                  + f" | {fid.get('reach', '-')} |")


if __name__ == "__main__":
    main(sys.argv[1:])
