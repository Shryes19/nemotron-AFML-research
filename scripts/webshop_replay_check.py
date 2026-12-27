"""Does replaying WebShop human demos in our server reproduce their recorded pages?

Replays the first --limit held-out demos step by step and compares each page (feedback_next, as
stored by wm.webshop_import) with what wm.envs.webshop_env returns. Prints the share identical, a
table of differences by action type (and whether the episode had already diverged at an earlier
page), and the first --show differences of each type. Run before building branched states
(scripts/webshop_setup.sh).
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import groupby

from wm.envs.webshop_env import WebShopEnv

NAV = {"next >", "< prev", "back to search"}
INFO = {"description", "features", "reviews", "attributes"}
TYPES = ["search", "product", "option", "nav", "info", "buy", "other"]


def action_type(a: str) -> str:
    m = re.match(r"\s*(\w+)\[(.*)\]\s*$", a, re.S)
    if not m:
        return "other"
    verb, arg = m.group(1).lower(), m.group(2).strip().lower()
    if verb == "search":
        return "search"
    if verb != "click":
        return "other"
    if arg in NAV:
        return "nav"
    if arg in INFO:
        return "info"
    if arg == "buy now":
        return "buy"
    if re.fullmatch(r"[a-z0-9]{10}", arg) and any(c.isdigit() for c in arg):
        return "product"
    return "option"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", required=True)
    p.add_argument("--limit", type=int, default=20, help="demos to replay")
    p.add_argument("--show", type=int, default=2, help="differences printed per action type")
    p.add_argument("--chars", type=int, default=600, help="characters of each page printed")
    args = p.parse_args()
    rows = [json.loads(x) for x in open(args.rows, encoding="utf-8")]
    env = WebShopEnv()
    same = total = 0
    steps, diffs, diffs_after = Counter(), Counter(), Counter()
    examples = defaultdict(list)
    for i, (_, ep) in enumerate(groupby(rows, key=lambda r: r["episode_id"])):
        if i >= args.limit:
            break
        ep = list(ep)
        env.reset(ep[0]["task_id"])
        diverged = False
        for r in ep:
            got = env.step(r["a_t"]).feedback
            t = action_type(r["a_t"])
            total += 1
            steps[t] += 1
            if got == r["feedback_next"]:
                same += 1
                continue
            diffs[t] += 1
            diffs_after[t] += diverged
            if len(examples[t]) < args.show:
                examples[t].append((r["transition_id"], r["a_t"], diverged, r["feedback_next"], got))
            diverged = True
    print("identical pages: %d of %d (%.0f%%)" % (same, total, 100 * same / max(1, total)))
    print("%-8s %6s %6s %16s %14s" % ("action", "steps", "diffs", "already diverged", "first in ep"))
    for t in TYPES:
        if steps[t]:
            print("%-8s %6d %6d %16d %14d" % (t, steps[t], diffs[t], diffs_after[t], diffs[t] - diffs_after[t]))
    for t in TYPES:
        for tid, a, div, stored, got in examples[t]:
            print("\nDIFF [%s] %s %s (episode already diverged: %s)" % (t, tid, a, div))
            print("  stored:", stored[:args.chars])
            print("  replay:", got[:args.chars])


if __name__ == "__main__":
    main()
