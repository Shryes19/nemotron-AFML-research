"""Turn tau2-bench's published runs (retail, airline) into transition rows (docs/TAUBENCH.md).

tau2-bench (Barres et al. 2025, MIT licence) is a customer-service agent talking to a simulated
customer and calling tools on a shop / airline database. Only 26-47% of a tool output's words are
already in the previous message + the call (ALFWorld 75%, TextWorld 85%), so it is a low-copy test.

We model tool outputs only. The customer's replies come from another LLM: they are random, not a
world to learn. One transition = one tool call:

    o_t     wm.obs composite: [GOAL] domain + the customer's first message,
            [FEEDBACK] the message just before the call (customer text or the previous tool output)
    a_t     name({"arg": ...})  (arguments as sorted JSON)
    feedback_next   the tool's output (JSON, capped at 2,000 chars)

Parallel calls in one assistant message become consecutive steps, in order. Splits follow
tau2's own task split: `train` tasks -> train, `test` tasks -> heldout. The game unit is the task.

    python -m wm.tau_import --results ~/ext/tau2-bench/data/tau2/results/final \
        --tau2-data ~/ext/tau2-bench/data/tau2 --out-dir data/raw
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Dict, List, Tuple

from wm.appworld_import import CAP, build_obs, cap, one_line

ENV = "taubench"
ENV_VERSION = "tau2-bench@9daa383/results-final"
DOMAINS = ("retail", "airline")
GOLD_MODEL = "gpt-4.1-2025-04-14"
FILE_RE = re.compile(r"^(?P<model>.+?)_(?P<domain>retail|airline)_(?P<setting>\w+?)_gpt-4\.1-2025-04-14_4trials\.json$")


def action_text(name: str, arguments: Dict) -> str:
    return "%s(%s)" % (name, json.dumps(arguments, sort_keys=True))


def parse_action(text: str) -> Tuple[str, Dict]:
    name, rest = text.split("(", 1)
    return name, json.loads(rest[:-1])


def goal_text(domain: str, first_user: str) -> str:
    return "%s customer service. Customer: %s" % (domain, one_line(first_user))


def tool_steps(messages: List[Dict]) -> List[Dict]:
    """Every assistant tool call with its output and the message just before it, in order."""
    outputs = {m.get("id"): m for m in messages if m.get("role") == "tool"}
    steps, prev, first_user = [], "", ""
    for m in messages:
        role = m.get("role")
        if role == "user" and not first_user and m.get("content"):
            first_user = m["content"]
        if role == "assistant" and m.get("tool_calls"):
            for call in m["tool_calls"]:
                if call.get("requestor", "assistant") != "assistant":
                    continue
                out = outputs.get(call.get("id"))
                if out is None:
                    continue
                content = out.get("content") or ""
                steps.append({"action": action_text(call["name"], call.get("arguments") or {}),
                              "prev": prev, "output": content, "error": bool(out.get("error")),
                              "first_user": first_user})
                prev = content
        elif role in ("user", "assistant") and m.get("content"):
            prev = m["content"]
    return steps


def load_runs(results_dir: str):
    """(model, domain, task_id, trial, messages) for every published retail/airline run."""
    for path in sorted(glob.glob(os.path.join(results_dir, "*_4trials.json"))):
        m = FILE_RE.match(os.path.basename(path))
        if not m or m["domain"] not in DOMAINS:
            continue
        with open(path) as f:
            data = json.load(f)
        for sim in data["simulations"]:
            yield m["model"], m["domain"], str(sim["task_id"]), int(sim.get("trial", 0)), sim["messages"]


def load_splits(tau2_data: str) -> Dict[str, str]:
    """'retail_12' -> 'train' | 'heldout' from tau2's split_tasks.json."""
    out = {}
    for domain in DOMAINS:
        with open(os.path.join(tau2_data, "domains", domain, "split_tasks.json")) as f:
            splits = json.load(f)
        for tid in splits["train"]:
            out["%s_%s" % (domain, tid)] = "train"
        for tid in splits["test"]:
            out["%s_%s" % (domain, tid)] = "heldout"
    return out


def episode_rows(model: str, domain: str, task: str, trial: int, steps: List[Dict], split: str,
                 index: int, n_cap: int = CAP) -> List[Dict]:
    episode_id = "%s-%s-e%06d" % (ENV, split, index)
    rows, prefix = [], []
    for i, s in enumerate(steps):
        goal = goal_text(domain, s["first_user"])
        fb = cap(s["output"].strip(), n_cap)
        rows.append({
            "transition_id": "%s-s%03d" % (episode_id, i),
            "env": ENV,
            "split": split,
            "task_id": task,
            "task_type": task,                     # game unit = task
            "episode_id": episode_id,
            "step": i,
            "goal": goal,
            "o_t": build_obs(goal, cap(s["prev"].strip(), n_cap)),
            "a_t": s["action"],
            "o_next": build_obs(goal, fb),
            "feedback_next": one_line(fb),
            "reward": 0.0,
            "done": i == len(steps) - 1,
            "won": False,
            "capability_tag": [],
            "policy": "llm",
            "action_prefix": list(prefix),
            "admissible_actions": [],
            "collector_seed": 0,
            "env_version": ENV_VERSION,
            "llm_meta": {"model": model, "cache_key": "%s/trial%d" % (task, trial)},
            "tool_error": s["error"],
            "truncated_next": len(s["output"].strip()) > n_cap,
        })
        prefix.append(s["action"])
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="tau2-bench data/tau2/results/final")
    p.add_argument("--tau2-data", required=True, help="tau2-bench data/tau2 (holds domains/)")
    p.add_argument("--out-dir", default="data/raw")
    p.add_argument("--gold-model", default=GOLD_MODEL)
    p.add_argument("--cap", type=int, default=CAP)
    args = p.parse_args(argv)

    split_of = load_splits(args.tau2_data)
    calls: Dict[str, List[str]] = {}
    gold: Dict[str, Dict] = {}
    train, held = [], []
    counters = {"train": 0, "heldout": 0}
    for model, domain, tid, trial, messages in load_runs(args.results):
        task = "%s_%s" % (domain, tid)
        split = split_of.get(task)
        steps = tool_steps(messages)
        if split is None or not steps:
            continue
        seen = calls.setdefault(task, [])
        seen.extend(s["action"] for s in steps if s["action"] not in seen)
        if split == "heldout":
            # held-out rows: one run per task, the gold model's first trial
            if model != args.gold_model or task in gold:
                continue
            gold[task] = {"actions": [s["action"] for s in steps], "goal": goal_text(domain, steps[0]["first_user"])}
        rows = episode_rows(model, domain, task, trial, steps, split, counters[split], args.cap)
        counters[split] += 1
        (held if split == "heldout" else train).extend(rows)

    for r in held:            # candidates: any tool call any model made on this task
        r["admissible_actions"] = [a for a in calls[r["task_id"]] if a != r["a_t"]]

    os.makedirs(args.out_dir, exist_ok=True)

    def write(name, rows):
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    write("taubench_train.jsonl", train)
    write("taubench_heldout.jsonl", held)
    with open(os.path.join(args.out_dir, "taubench_index.json"), "w") as f:
        json.dump(gold, f)
    trunc = sum(r["truncated_next"] for r in train + held) / max(1, len(train) + len(held))
    print("train %d rows (%d runs), heldout %d rows (%d runs, %d tasks), %.1f%% outputs capped"
          % (len(train), counters["train"], len(held), counters["heldout"], len(gold), 100 * trunc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
