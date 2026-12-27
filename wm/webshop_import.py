"""Turn WebShop's human demonstrations into transition rows (docs/WEBSHOP.md).

WebShop (Yao et al., NeurIPS 2022) is a simulated shop: search, click a product, pick options,
buy. It is the middle point of our copy-rate axis: 69% of the next page's words are already on
the current page + action (search steps 33%, clicks 68-85%). The repo ships 1,571 human
demonstrations (baseline_models/data/il_trajs_finalized_images.zip, no Google Drive needed).

    o_t     wm.obs composite: [GOAL] instruction, [FEEDBACK] current page (capped),
            [ADMISSIBLE] the page's clickable buttons as click[...] actions (+ search[...] on a search page)
    a_t     the human's action, e.g. search[32 gb usb drive] or click[b085x5548b]
    feedback_next   the next page (capped at 2,000 chars)

Split by WebShop's own goal split (human_goals.json index): 0-499 test -> heldout, the rest ->
train. Demonstrations whose goal is not in human_goals.json are left out. Game unit = goal.

    python -m wm.webshop_import --trajs il_trajs_finalized_images.jsonl \
        --goals baseline_models/data/human_goals.json --out-dir data/raw
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional

from wm.appworld_import import CAP, cap, one_line
from wm.obs import build_obs as wm_build_obs

ENV = "webshop"
ENV_VERSION = "webshop@il_trajs_finalized_images"
INSTR_RE = re.compile(r"Instruction:\s*\n(.*?)\n", re.S)
BUTTON_RE = re.compile(r"\[button\]\s*(.*?)\s*\[button_\]")
# demos start "Amazon Shopping Game", WebShop's own server "WebShop"
HEADER_RE = re.compile(r"(?s)^(?:(?:Amazon Shopping Game|WebShop)\s*\n)?Instruction:\s*\n.*?\n")


def instruction(state: str) -> str:
    m = INSTR_RE.search(state)
    return m.group(1).strip() if m else ""


def goal_key(instr: str) -> str:
    return instr.split(", and price lower than")[0].strip().lower()


def page(state: str) -> str:
    """The page without the instruction header (the goal goes in [GOAL])."""
    return HEADER_RE.sub("", state, count=1).strip()


def clickables(state: str) -> List[str]:
    acts = ["click[%s]" % b.strip().lower() for b in BUTTON_RE.findall(state)]
    if "[button] Search [button_]" in state or "[button] search [button_]" in state.lower():
        acts = [a for a in acts if a != "click[search]"]
    seen, out = set(), []
    for a in acts:
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


def build_obs(goal: str, page_text: str, admissible: List[str]) -> str:
    return wm_build_obs(goal, "", "", page_text, "", admissible)


def episode_rows(traj: Dict, split: str, goal_idx: int, index: int, n_cap: int = CAP) -> List[Dict]:
    states, actions = traj["states"], traj["actions"]
    goal = instruction(states[0])
    episode_id = "%s-%s-e%06d" % (ENV, split, index)
    rows, prefix = [], []
    task = "webshop_%d" % goal_idx
    for i in range(min(len(actions), len(states) - 1)):
        cur, nxt, a = states[i], states[i + 1], actions[i]
        fb = cap(page(nxt), n_cap)
        rows.append({
            "transition_id": "%s-s%03d" % (episode_id, i),
            "env": ENV,
            "split": split,
            "task_id": task,
            "task_type": task,                          # game unit = goal
            "episode_id": episode_id,
            "step": i,
            "goal": goal,
            "o_t": build_obs(goal, cap(page(cur), n_cap), clickables(cur)),
            "a_t": a,
            "o_next": build_obs(goal, fb, clickables(nxt)),
            "feedback_next": one_line(fb),
            "reward": 0.0,
            "done": i == len(actions) - 1,
            "won": False,
            "capability_tag": [],
            "policy": "expert",                         # human demonstration
            "action_prefix": list(prefix),
            "admissible_actions": clickables(cur),
            "collector_seed": 0,
            "env_version": ENV_VERSION,
            "llm_meta": None,
            "step_kind": a.split("[")[0],
            "truncated_next": len(page(nxt)) > n_cap,
        })
        prefix.append(a)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajs", required=True)
    p.add_argument("--goals", required=True)
    p.add_argument("--out-dir", default="data/raw")
    p.add_argument("--cap", type=int, default=CAP)
    args = p.parse_args(argv)
    with open(args.goals) as f:
        goals = json.load(f)
    idx: Dict[str, int] = {}
    for i, g in enumerate(goals):
        idx.setdefault(g.strip().lower(), i)
    train, held, missing = [], [], 0
    index: Dict[str, Dict] = {}                 # held-out goal -> its (first) demo, for wm.envs.webshop_env
    counters = {"train": 0, "heldout": 0}
    with open(args.trajs) as f:
        for line in f:
            traj = json.loads(line)
            gi: Optional[int] = idx.get(goal_key(instruction(traj["states"][0])))
            if gi is None:
                missing += 1
                continue
            split = "heldout" if gi < 500 else "train"
            rows = episode_rows(traj, split, gi, counters[split], args.cap)
            if split == "heldout":
                task = "webshop_%d" % gi
                if task in index:
                    continue                    # one demo per held-out goal (the gold run)
                index[task] = {"goal": instruction(traj["states"][0]), "actions": [r["a_t"] for r in rows]}
            counters[split] += 1
            (held if split == "heldout" else train).extend(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in (("webshop_train.jsonl", train), ("webshop_heldout.jsonl", held)):
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out_dir, "webshop_index.json"), "w") as f:
        json.dump(index, f)
    print("train %d rows (%d demos), heldout %d rows (%d demos), %d demos without a known goal left out"
          % (len(train), counters["train"], len(held), counters["heldout"], missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
