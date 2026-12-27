"""tau2-bench (retail, airline) as a TextEnv: replay tool calls on a fresh database.

Needs the `tau2` package (Python 3.12, `pip install -e <tau2-bench clone>`). The gold runs come
from the index wm.tau_import writes (TAU_INDEX, default data/raw/taubench_index.json).

Task ids look like "retail_12". reset() loads a fresh copy of that domain's database (no retail or
airline task has an initial state); step() runs one tool call (`name({...json args...})`) through
tau2's own Environment.get_response, so outputs and error strings are exactly tau2's. Customer
messages never change the database, so replaying the tool calls alone reproduces the state.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Dict, List, Optional

from wm.appworld_import import CAP, build_obs, cap, one_line
from wm.envs.base import StepResult, TextEnv
from wm.tau_import import ENV_VERSION, parse_action


class TauEnv(TextEnv):
    name = "taubench"
    version = ENV_VERSION
    exact_replay = True

    def __init__(self, index_path: Optional[str] = None, cap_chars: int = CAP):
        path = index_path or os.environ.get("TAU_INDEX", "data/raw/taubench_index.json")
        with open(path) as f:
            self._gold: Dict[str, Dict] = json.load(f)
        self._cap = cap_chars
        self._dbs: Dict[str, object] = {}         # domain -> pristine DB, loaded once
        self._env = None
        self._task_id: Optional[str] = None
        self._prefix: List[str] = []

    def _fresh_env(self, domain: str):
        if domain == "retail":
            from tau2.domains.retail.data_model import RetailDB as DB
            from tau2.domains.retail.environment import get_environment
            from tau2.domains.retail.utils import RETAIL_DB_PATH as DB_PATH
        elif domain == "airline":
            from tau2.domains.airline.data_model import FlightDB as DB
            from tau2.domains.airline.environment import get_environment
            from tau2.domains.airline.utils import AIRLINE_DB_PATH as DB_PATH
        else:
            raise ValueError("unknown tau2 domain: %s" % domain)
        if domain not in self._dbs:
            self._dbs[domain] = DB.load(DB_PATH)
        return get_environment(db=self._dbs[domain])     # get_environment deep-copies the db

    def reset(self, task_id: str) -> StepResult:
        self._task_id, self._prefix = task_id, []
        self._env = self._fresh_env(task_id.split("_")[0])
        return StepResult(obs=build_obs(self.goal(), ""), feedback="")

    def step(self, action: str) -> StepResult:
        from tau2.data_model.message import ToolCall
        name, args = parse_action(action)
        msg = self._env.get_response(ToolCall(id=uuid.uuid4().hex[:12], name=name, arguments=args,
                                              requestor="assistant"))
        fb = cap((msg.content or "").strip(), self._cap)
        self._prefix.append(action)
        return StepResult(obs=build_obs(self.goal(), fb), feedback=one_line(fb))

    def goal(self) -> str:
        return self._gold.get(self._task_id or "", {}).get("goal", "")

    def task_type(self) -> str:
        return self._task_id or ""

    def task_type_of(self, task_id: str) -> str:
        return task_id

    def gold_length(self) -> Optional[int]:
        return len(self._gold.get(self._task_id or "", {}).get("actions", [])) or None

    def expert_action(self) -> Optional[str]:
        gold = self._gold.get(self._task_id or "", {}).get("actions", [])
        n = len(self._prefix)
        if n < len(gold) and gold[:n] == self._prefix:
            return gold[n]
        return None

    def admissible_actions(self) -> List[str]:
        return []          # not enumerable; rows store their candidate tool calls
