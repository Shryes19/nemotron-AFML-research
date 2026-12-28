#!/usr/bin/env python
"""Extra seeds for arm G: the same prompts with the retrieved examples in a different order.

G has no training and decodes greedily from fixed rows, so a "seed" that only changed a random
number generator would give byte-identical predictions. What can change from run to run without
changing the method is the order of the 5 retrieved examples in the prompt, which LLMs are known
to be sensitive to (Lu et al. 2022, "Fantastically ordered prompts"). So seed s reads the cached
prompt files from prepare_g_prompts.py, keeps the same 5 examples and the same query, and only
permutes the examples. The paper's run (seed 42) is the retriever's own order and is not rewritten.

The permutation of each prompt is fixed by (seed, state id, action), so a rerun gives the same file.
Every prompt is parsed back and rebuilt; if a prompt cannot be split cleanly, the script stops
instead of guessing.

    python rag_dropin/shuffle_g_prompts.py --prompts ~/g_prompts --seed 43 --out ~/g_prompts_s43
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HEAD = "Retrieved transitions:\n"
SEP = "\n\nObservation: "


def split_prompt(text):
    """-> (prefix, [example blocks], query block); prefix + examples + query rebuild the text."""
    i = text.index(HEAD) + len(HEAD)
    j = text.rindex(SEP)                       # the query is the last "Observation:" block
    prefix, demos, query = text[:i], text[i:j], text[j:]
    blocks = demos.split(SEP)
    blocks = [blocks[0]] + ["Observation: " + b for b in blocks[1:]]
    for b in blocks:
        if not b.startswith("Observation: ") or "\nAction: " not in b or "\nNext observation: " not in b:
            raise ValueError("example block does not look like Observation/Action/Next observation")
    if prefix + "\n\n".join(blocks) + query != text:
        raise ValueError("prompt does not rebuild exactly")
    return prefix, blocks, query


def shuffled(text, seed, key):
    prefix, blocks, query = split_prompt(text)
    rng = random.Random(int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:16], 16))
    order = list(range(len(blocks)))
    rng.shuffle(order)
    return prefix + "\n\n".join(blocks[k] for k in order) + query


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", required=True, help="folder with <set>_b<n>.jsonl from prepare_g_prompts.py")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.seed == 42:
        sys.exit("seed 42 is the paper's run (retriever order): use the original prompts")
    src, out = Path(args.prompts).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*_b*.jsonl"))
    if not files:
        sys.exit(f"no prompt files in {src}")
    for f in files:
        rows, same, total = [], 0, 0
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            new = []
            for a, t in zip(r["actions"], r["prompts"]):
                try:
                    s = shuffled(t, args.seed, f"{r['id']}|{a}")
                except ValueError as e:
                    sys.exit(f"{f.name} {r['id']} {a!r}: {e}")
                same += s == t
                total += 1
                new.append(s)
            rows.append({**r, "prompts": new})
        tmp = out / (f.name + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(out / f.name)
        print(f"[G seed {args.seed}] {f.name}: {total} prompts, {same} kept the original order")


if __name__ == "__main__":
    main()
