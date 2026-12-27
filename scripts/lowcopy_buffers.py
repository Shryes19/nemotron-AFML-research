"""Training and held-out buffers for the low-copy envs (AppWorld, tau-bench), in the format every
arm reads (docs/SCHEMA.md).

The published runs give far more rows than the other environments (1,440-2,954), so we sample a
pool of the same size class: up to --per-game rows per training game, across all agents/models,
seed-fixed. The held-out buffer samples rows from the held-out games for fidelity scoring.
AppWorld: doc lookups (apis.api_docs...) are left out as targets (static documentation, not world
dynamics; they still appear as the previous output in o_t) and held-out rows are app calls only.

    python scripts/lowcopy_buffers.py --env appworld                      # docs/APPWORLD.md
    python scripts/lowcopy_buffers.py --env taubench --per-game 29        # docs/TAUBENCH.md
    python scripts/lowcopy_buffers.py --env webshop --per-game 4 --heldout-per-game 1   # docs/WEBSHOP.md
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wm.export_buffers import to_buffer_row, write_jsonl  # noqa: E402


def sample_per_game(rows, per_game, rng):
    by_game = defaultdict(list)
    for r in rows:
        by_game[r["task_type"]].append(r)
    out = []
    for game in sorted(by_game):
        group = by_game[game]
        rng.shuffle(group)
        out.extend(sorted(group[:per_game], key=lambda r: r["transition_id"]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, choices=["appworld", "taubench", "webshop"])
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-train", default=None, help="default data/buffers/<env>_games.jsonl")
    p.add_argument("--out-heldout", default=None, help="default data/eval/<env>_heldout_buffer.jsonl")
    p.add_argument("--per-game", type=int, default=16)
    p.add_argument("--heldout-per-game", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    def read(name):
        with open(os.path.join(args.raw_dir, name), encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    args.out_train = args.out_train or "data/buffers/%s_games.jsonl" % args.env
    args.out_heldout = args.out_heldout or "data/eval/%s_heldout_buffer.jsonl" % args.env
    train, held = read("%s_train.jsonl" % args.env), read("%s_heldout.jsonl" % args.env)
    if args.env == "appworld":
        train = [r for r in train if r["step_kind"] != "doc_lookup"]
        held = [r for r in held if r["step_kind"] == "app_call"]
    rng = random.Random(args.seed)
    tr = sample_per_game(train, args.per_game, rng)
    he = sample_per_game(held, args.heldout_per_game, rng)
    write_jsonl(args.out_train, [to_buffer_row(r, game="family") for r in tr])
    write_jsonl(args.out_heldout, [to_buffer_row(r, game="family") for r in he])
    for name, rows in (("train", tr), ("heldout", he)):
        games = len({r["task_type"] for r in rows})
        capped = sum(r["truncated_next"] for r in rows)
        print("%s: %d rows from %d scenarios, %d answers capped" % (name, len(rows), games, capped))


if __name__ == "__main__":
    main()
