"""TextWorld cooking games behind the team's TextEnv interface."""
import os
import re

from wm.envs.base import StepResult, TextEnv
from wm.obs import build_obs

GAME_DIR = os.environ.get("TEXTWORLD_GAMES", "data/raw/textworld_games")
STATUS = re.compile(r"\n*>\s+-= .*$", re.S)      # "> ... -= Kitchen =-0/3": status bar, holds score/moves


END = re.compile(r"\s*(\*\*\* .*? \*\*\*).*$", re.S)   # keep "*** You lost! ***", drop the RESTART menu


# No arm or judge may see the score: "Your score has just gone up by one point.", "You scored 1 out of ..."
SCORE = re.compile(r" ?\b(?:Your score has (?:just )?gone (?:up|down) by|You scored) [^.]*\.")


def clean(text):
    text = " ".join(END.sub(r" \1", STATUS.sub("", text or "")).split())
    return SCORE.sub("", text).strip()


class TextWorldEnv(TextEnv):
    name = "textworld"
    version = "textworld==1.8.0"

    def __init__(self):
        self._env = None

    def reset(self, task_id):                    # task_id "cookcut_s101" -> <GAME_DIR>/cookcut_s101.z8
        import textworld
        self.close()
        want = textworld.EnvInfos(description=True, inventory=True, admissible_commands=True,
                                  policy_commands=True, objective=True, won=True, lost=True, score=True)
        self._env = textworld.start(os.path.join(GAME_DIR, task_id + ".z8"), request_infos=want)
        self._task, self._s = task_id, self._env.reset()
        return self._result(clean(self._s["description"]), 0.0)

    def step(self, action):
        before = self._s["score"]
        self._s, _, _ = self._env.step(action)
        return self._result(clean(self._s["feedback"]), float(self._s["score"] - before))

    def admissible_actions(self):
        return list(self._s["admissible_commands"])

    def expert_action(self):                     # TextWorld re-plans after every step
        plan = self._s["policy_commands"]
        return plan[0] if plan else None

    def gold_length(self):
        return len(self._s["policy_commands"] or [])

    def goal(self):
        return clean(self._s["objective"])

    def task_type(self):
        return self.task_type_of(self._task)

    def task_type_of(self, task_id):
        return task_id.split("_")[0]

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None

    def _result(self, feedback, reward):
        s, room = self._s, clean(self._s["description"])
        m = re.match(r"-= (.+?) =-", room)
        obs = build_obs(self.goal(), room, m.group(1) if m else "", feedback,
                        clean(s["inventory"]), s["admissible_commands"])
        return StepResult(obs=obs, feedback=feedback, reward=reward, done=bool(s["won"] or s["lost"]),
                          won=bool(s["won"]), admissible=list(s["admissible_commands"]))
