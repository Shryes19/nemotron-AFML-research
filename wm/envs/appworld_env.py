"""AppWorld as a TextEnv, for replaying published runs and stepping candidate actions.

Needs the `appworld` package (Python 3.11 venv, `pip install appworld && appworld install &&
appworld download data`) and APPWORLD_ROOT pointing at the folder holding data/. The gold runs
and goals come from the index wm.appworld_import writes (APPWORLD_INDEX, default
data/raw/appworld_index.json).

An action is a Python code cell, run in AppWorld's sandbox; its printed output is the feedback.
Outputs are token-masked and capped exactly as in wm.appworld_import, so a replayed prefix
reproduces the stored o_t. The "expert" is the gold agent's next cell while the prefix follows
its run (None once off it). Admissible actions are not enumerable in AppWorld: the stored
candidate list of each held-out row (other agents' app calls) is used instead.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

from wm.appworld_import import CAP, ENV_VERSION, build_obs, clean_output, one_line
from wm.envs.base import StepResult, TextEnv


class AppWorldEnv(TextEnv):
    name = "appworld"
    version = ENV_VERSION
    exact_replay = True

    def __init__(self, index_path: Optional[str] = None, experiment_name: Optional[str] = None,
                 cap: int = CAP):
        path = index_path or os.environ.get("APPWORLD_INDEX", "data/raw/appworld_index.json")
        with open(path) as f:
            index = json.load(f)
        self._gold, self._goals = index["gold"], index["goals"]
        # one output folder per process, so parallel shards never share files
        self._experiment = experiment_name or "wm_replay_%d" % os.getpid()
        self._cap = cap
        self._world = None
        self._task_id: Optional[str] = None
        self._prefix: List[str] = []

    # -- lifecycle
    def close(self) -> None:
        if self._world is not None:
            self._world.close()
            self._world = None

    def reset(self, task_id: str) -> StepResult:
        from appworld import AppWorld          # imported lazily: only this env needs it
        self.close()
        self._world = AppWorld(task_id=task_id, experiment_name=self._experiment)
        self._task_id, self._prefix = task_id, []
        return StepResult(obs=build_obs(self.goal(), ""), feedback="")

    def step(self, action: str) -> StepResult:
        raw = self._world.execute(action)
        fb = clean_output(raw, self._cap)
        self._prefix.append(action)
        done = bool(self._world.task_completed())
        return StepResult(obs=build_obs(self.goal(), fb), feedback=one_line(fb), done=done)

    # -- task info
    def goal(self) -> str:
        return self._goals.get(self._task_id, "") if self._task_id else ""

    def task_type(self) -> str:
        return self._task_id.split("_")[0] if self._task_id else ""

    def task_type_of(self, task_id: str) -> str:
        return task_id.split("_")[0]

    def gold_length(self) -> Optional[int]:
        return len(self._gold.get(self._task_id, [])) or None

    def expert_action(self) -> Optional[str]:
        gold = self._gold.get(self._task_id or "", [])
        n = len(self._prefix)
        if n < len(gold) and gold[:n] == self._prefix:
            return gold[n]
        return None

    def admissible_actions(self) -> List[str]:
        # Not enumerable in AppWorld; wm.branch_states uses each row's stored candidate list.
        return []
