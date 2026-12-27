"""WebShop as a TextEnv, for replaying human demonstrations and stepping candidate actions.

Needs a WebShop install (github.com/princeton-nlp/WebShop, full product data and search index)
with WEBSHOP_ROOT pointing at it, and the index wm.webshop_import writes (WEBSHOP_INDEX, default
data/raw/webshop_index.json). Pages are WebShop's `text_rich` observations, the format of the human
demonstrations; feedback is the page without its instruction header, capped as in the importer.
The product server is built once per process (it loads every product: several GB of RAM).
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from typing import Dict, List, Optional

from wm.appworld_import import CAP, cap, one_line
from wm.envs.base import StepResult, TextEnv
from wm.webshop_import import ENV_VERSION, build_obs, clickables, page


class WebShopEnv(TextEnv):
    name = "webshop"
    version = ENV_VERSION
    exact_replay = True

    def __init__(self, index_path: Optional[str] = None, cap_chars: int = CAP):
        path = index_path or os.environ.get("WEBSHOP_INDEX", "data/raw/webshop_index.json")
        with open(path) as f:
            self._index: Dict[str, Dict] = json.load(f)
        self._cap = cap_chars
        root = os.environ.get("WEBSHOP_ROOT", os.path.expanduser("~/WebShop"))
        if root not in sys.path:
            sys.path.insert(0, root)
        cwd = os.getcwd()
        os.chdir(root)                    # WebShop finds its data and index by relative paths
        try:
            from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv
            self._env = WebAgentTextEnv(observation_mode="text_rich", num_products=None,
                                        human_goals=True)
        finally:
            os.chdir(cwd)
        self._task_id: Optional[str] = None
        self._prefix: List[str] = []
        self._page = ""

    def _result(self, ob: str) -> StepResult:
        self._page = ob
        fb = cap(page(ob), self._cap)
        return StepResult(obs=build_obs(self.goal(), fb, clickables(ob)), feedback=one_line(fb),
                          admissible=clickables(ob))

    def reset(self, task_id: str) -> StepResult:
        self._task_id, self._prefix = task_id, []
        # WebShop's server gives each new session a random goal and prints that goal's instruction
        # on every page it renders (option and back-to-search pages showed another task's goal);
        # its own hook pins the instruction to ours for the whole session
        self._env.server.assigned_instruction_text = self.goal()
        ob, _ = self._env.reset(session=uuid.uuid4().hex[:10], instruction_text=self.goal())
        return self._result(ob)

    def step(self, action: str) -> StepResult:
        ob, reward, done, _ = self._env.step(action)
        self._prefix.append(action)
        r = self._result(ob)
        r.reward, r.done = float(reward or 0.0), bool(done)
        return r

    def goal(self) -> str:
        return self._index.get(self._task_id or "", {}).get("goal", "")

    def task_type(self) -> str:
        return self._task_id or ""

    def task_type_of(self, task_id: str) -> str:
        return task_id

    def expert_action(self) -> Optional[str]:
        gold = self._index.get(self._task_id or "", {}).get("actions", [])
        n = len(self._prefix)
        if n < len(gold) and gold[:n] == self._prefix:
            return gold[n]
        return None

    def admissible_actions(self) -> List[str]:
        return clickables(self._page)
