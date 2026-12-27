"""Turn AppWorld's published agent runs into transition rows (docs/APPWORLD.md).

AppWorld (Trivedi et al., ACL 2024) is a low-copy environment: only ~41-59% of an output's words
are already in the previous output + the code that produced it (ALFWorld 75%, TextWorld 85%).
We don't run new agents. The official experiment outputs (v0.1.3) hold, per agent and task,
logs/environment_io.md: every code cell the agent ran and what it printed. One cell = one step.

    o_t     wm.obs composite: [GOAL] task instruction, [FEEDBACK] previous printed output (capped),
            the other sections empty
    a_t     the code cell
    feedback_next / o_next   what the cell printed (capped) / the composite after it

Splits are by AppWorld task split, which keeps scenarios disjoint: train/dev/test_challenge ->
`train`, test_normal -> `heldout`. Access tokens (random per run) become <ACCESS_TOKEN>, so
replaying a prefix reproduces o_t exactly.

LICENCE: AppWorld's task data may only be redistributed publicly in encrypted form. This repo is
public, so the rows this script writes must stay out of git (data/raw/appworld* is gitignored).

    python -m wm.appworld_import --outputs ~/appworld/experiments/outputs \
        --appworld-root ~/appworld --out-dir data/raw
"""
from __future__ import annotations

import argparse
import ast
import builtins
import glob
import json
import os
import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

from wm.obs import build_obs as wm_build_obs

ENV = "appworld"
ENV_VERSION = "appworld-0.1.3.post1/data-0.2.0/outputs-0.1.3"
GOLD_AGENT = "legacy_react_code_agent/openai/gpt-4o-2024-05-13"
# Step-wise agents (one cell per step). plan_execute / full_code write whole programs: left out.
AGENTS = [
    "legacy_react_code_agent/openai/gpt-4o-2024-05-13",
    "legacy_react_code_agent/openai/gpt-4-turbo-2024-04-09",
    "legacy_react_code_agent/meta/llama-3-70b-chat-hf_together",
    "legacy_react_code_agent/deepseek/deepseek-coder-33b-instruct_together",
    "legacy_function_calling_agent/openai/gpt-4o-2024-05-13",
    "legacy_function_calling_agent/openai/gpt-4-turbo-2024-04-09",
]
SPLIT_OF = {"train": "train", "dev": "train", "test_challenge": "train", "test_normal": "heldout"}
CAP = 2000                                   # chars kept of each printed output
TRUNC = " ...[truncated]"
TOKEN_RE = re.compile(r"eyJ[\w-]+\.[\w-]+\.[\w-]+")
STEP_RE = re.compile(r"### Environment Interaction \d+\n-+\n")
CELL_RE = re.compile(r"```python\n(.*?)\n?```\n\n```\n(.*?)\n?```", re.S)
EMPTY_OUTPUT = "No code available to execute."


def parse_environment_io(text: str) -> List[Tuple[str, str]]:
    """environment_io.md -> [(code, output)], in order."""
    out = []
    for block in STEP_RE.split(text)[1:]:
        m = CELL_RE.match(block)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def mask_tokens(text: str) -> str:
    return TOKEN_RE.sub("<ACCESS_TOKEN>", text)


def cap(text: str, n: int = CAP) -> str:
    return text if len(text) <= n else text[:n] + TRUNC


def one_line(text: str) -> str:
    return " ".join(text.split())


def build_obs(goal: str, feedback: str) -> str:
    """Shared composite format (wm.obs); AppWorld has no room, location, inventory or action list."""
    return wm_build_obs(goal, "", "", feedback, "", [])


def clean_output(raw: str, n: int = CAP) -> str:
    return cap(mask_tokens(raw.strip()), n)


def is_doc_lookup(code: str) -> bool:
    return "apis.api_docs" in code


def is_app_call(code: str) -> bool:
    return "apis." in code and not is_doc_lookup(code)


# ---------------------------------------------------------------- free names (candidate filter)

_BUILTINS = set(dir(builtins)) | {"apis", "requester", "__name__"}


def _names(code: str) -> Optional[Tuple[Set[str], Set[str]]]:
    """(names the cell defines, names it reads). None if the cell does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    defined, used = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (defined if isinstance(node.ctx, (ast.Store, ast.Del)) else used).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
    return defined, used


def defined_names(prefix: Iterable[str]) -> Set[str]:
    out: Set[str] = set()
    for code in prefix:
        r = _names(code)
        if r:
            out |= r[0]
    return out


def runs_here(code: str, defined: Set[str]) -> bool:
    """True if every name the cell reads is a builtin, defined in the cell, or defined earlier."""
    r = _names(code)
    if r is None:
        return False
    own, used = r
    return used <= (defined | own | _BUILTINS)


# ---------------------------------------------------------------- import

def load_goal(appworld_root: str, task_id: str) -> str:
    with open(os.path.join(appworld_root, "data", "tasks", task_id, "specs.json")) as f:
        return json.load(f)["instruction"]


def task_split(path: str) -> str:
    return path.split("/tasks/")[0].rstrip("/").split("/")[-1]


def episodes(outputs: str, agents: List[str]) -> Iterable[Tuple[str, str, str, List[Tuple[str, str]]]]:
    """(agent, appworld split, task_id, [(code, output)]) for every published run."""
    for agent in agents:
        for path in sorted(glob.glob(os.path.join(outputs, agent, "*", "tasks", "*", "logs",
                                                  "environment_io.md"))):
            task_id = path.split("/tasks/")[1].split("/")[0]
            with open(path, encoding="utf-8", errors="ignore") as f:
                cells = parse_environment_io(f.read())
            # cells with no code change nothing; drop them so prefixes replay cleanly
            cells = [(c, o) for c, o in cells if c.strip() and o.strip() != EMPTY_OUTPUT]
            yield agent, task_split(path.split("/logs/")[0]), task_id, cells


def episode_rows(agent: str, aw_split: str, task_id: str, cells: List[Tuple[str, str]],
                 goal: str, index: int, n_cap: int = CAP) -> List[Dict]:
    split = SPLIT_OF[aw_split]
    episode_id = "%s-%s-e%06d" % (ENV, split, index)
    rows, prev = [], ""
    prefix: List[str] = []
    for step, (code, out) in enumerate(cells):
        fb = clean_output(out, n_cap)
        o_t, o_next = build_obs(goal, prev), build_obs(goal, fb)
        rows.append({
            "transition_id": "%s-s%03d" % (episode_id, step),
            "env": ENV,
            "split": split,
            "task_id": task_id,
            "task_type": task_id.split("_")[0],          # scenario = the game unit
            "episode_id": episode_id,
            "step": step,
            "goal": goal,
            "o_t": o_t,
            "a_t": code,
            "o_next": o_next,
            "feedback_next": one_line(fb),
            "reward": 0.0,
            "done": step == len(cells) - 1,
            "won": False,
            "capability_tag": [],
            "policy": "llm",
            "action_prefix": list(prefix),
            "admissible_actions": [],
            "collector_seed": 0,
            "env_version": ENV_VERSION,
            "llm_meta": {"model": agent, "cache_key": "%s/%s" % (aw_split, task_id)},
            "step_kind": "doc_lookup" if is_doc_lookup(code) else
                         ("app_call" if is_app_call(code) else "python"),
            "truncated_next": len(mask_tokens(out.strip())) > n_cap,
        })
        prefix.append(code)
        prev = fb
    return rows


def candidate_pool(task_cells: Dict[str, List[List[str]]], task_id: str) -> List[str]:
    """Every app-call cell any published agent ran on this task, deduplicated, in a fixed order."""
    seen, pool = set(), []
    for codes in task_cells.get(task_id, []):
        for c in codes:
            if is_app_call(c) and c not in seen:
                seen.add(c)
                pool.append(c)
    return pool


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", required=True, help="AppWorld experiments/outputs directory")
    p.add_argument("--appworld-root", required=True, help="APPWORLD_ROOT (holds data/tasks)")
    p.add_argument("--out-dir", default="data/raw")
    p.add_argument("--gold-agent", default=GOLD_AGENT)
    p.add_argument("--cap", type=int, default=CAP)
    args = p.parse_args(argv)

    goals: Dict[str, str] = {}
    task_cells: Dict[str, List[List[str]]] = {}
    gold: Dict[str, List[str]] = {}
    train, held = [], []
    counters = {"train": 0, "heldout": 0}
    for agent, aw_split, task_id, cells in episodes(args.outputs, AGENTS):
        if aw_split not in SPLIT_OF or not cells:
            continue
        if task_id not in goals:
            goals[task_id] = load_goal(args.appworld_root, task_id)
        task_cells.setdefault(task_id, []).append([c for c, _ in cells])
        split = SPLIT_OF[aw_split]
        if split == "heldout" and agent != args.gold_agent:
            continue                    # held-out rows come from one agent (the gold runs)
        rows = episode_rows(agent, aw_split, task_id, cells, goals[task_id], counters[split], args.cap)
        counters[split] += 1
        (held if split == "heldout" else train).extend(rows)
        if agent == args.gold_agent:
            gold[task_id] = [c for c, _ in cells]

    # held-out rows get their candidate actions: other agents' app calls on the same task that
    # only read names already defined at that state (otherwise they'd just raise NameError)
    for r in held:
        defined = defined_names(r["action_prefix"])
        r["admissible_actions"] = [c for c in candidate_pool(task_cells, r["task_id"])
                                   if c != r["a_t"] and runs_here(c, defined)]

    os.makedirs(args.out_dir, exist_ok=True)

    def write(name, rows):
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    write("appworld_train.jsonl", train)
    write("appworld_heldout.jsonl", held)
    # states worth branching: the gold step is a real app call (not a doc lookup or plain python)
    write("appworld_branch_input.jsonl", [r for r in held if r["step_kind"] == "app_call"])
    with open(os.path.join(args.out_dir, "appworld_index.json"), "w") as f:
        json.dump({"gold": gold, "goals": goals}, f)
    trunc = sum(r["truncated_next"] for r in train + held) / max(1, len(train) + len(held))
    print("train %d rows (%d episodes), heldout %d rows (%d episodes), %.1f%% outputs capped at %d chars"
          % (len(train), counters["train"], len(held), counters["heldout"], 100 * trunc, args.cap))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
