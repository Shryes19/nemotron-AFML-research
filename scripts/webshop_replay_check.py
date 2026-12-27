"""Does replaying WebShop human demos in our server reproduce their recorded pages?

Replays the first --limit held-out demos step by step and compares each page (feedback_next, as
stored by wm.webshop_import) with what wm.envs.webshop_env returns. Prints the share identical and
the first few differences. Run before building branched states (scripts/webshop_setup.sh).
"""
import argparse
import json
from itertools import groupby

from wm.envs.webshop_env import WebShopEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", required=True)
    p.add_argument("--limit", type=int, default=20, help="demos to replay")
    args = p.parse_args()
    rows = [json.loads(x) for x in open(args.rows, encoding="utf-8")]
    env = WebShopEnv()
    same = total = 0
    shown = 0
    for i, (_, ep) in enumerate(groupby(rows, key=lambda r: r["episode_id"])):
        if i >= args.limit:
            break
        ep = list(ep)
        env.reset(ep[0]["task_id"])
        for r in ep:
            got = env.step(r["a_t"]).feedback
            total += 1
            same += got == r["feedback_next"]
            if got != r["feedback_next"] and shown < 3:
                shown += 1
                print("DIFF", r["transition_id"], r["a_t"], "\n  stored:", r["feedback_next"][:200],
                      "\n  replay:", got[:200])
    print("identical pages: %d of %d (%.0f%%)" % (same, total, 100 * same / max(1, total)))


if __name__ == "__main__":
    main()
