"""Arms F and G as whole-episode players, with fake models: python -m pytest tests/test_arm_players.py -q"""
import json
import sys
import types

import numpy as np
import pytest

from tests.test_episodes import PathEnv
from wm.utility import episodes as ep
from wm.utility.arm_players import g_predictor
from wm.utility.judge import OverlapJudge

ROWS = [{"obs": "obs %d" % i, "action": "go to desk %d" % i, "obs_next": "result %d" % i} for i in range(12)]


class LetterEncoder:
    """Letter and digit counts, normalised: the same text always gets the closest match."""
    def encode(self, texts, **_):
        v = np.array([[t.count(c) for c in "abcdefghijklmnopqrstuvwxyz0123456789"] for t in texts], float) + 1e-6
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class EchoLLM:
    def __init__(self):
        self.prompts = []

    def predict(self, text):
        self.prompts.append(text)
        if "Action: too long" in text:
            raise RuntimeError("HTTP 400")
        return "prediction for " + text.rsplit("Action: ", 1)[1].split("\n")[0]


@pytest.fixture
def rows_file(tmp_path):
    f = tmp_path / "rows.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in ROWS), encoding="utf-8")
    return str(f)


def test_g_uses_five_examples_and_keeps_action_order(rows_file):
    llm = EchoLLM()
    predict = g_predictor(rows_file, encoder=LetterEncoder(), llm=llm)
    actions = ["go to desk 3", "too long", "open drawer 1"]
    assert predict({"obs": "obs 3"}, actions) == ["prediction for go to desk 3", "", "prediction for open drawer 1"]
    assert all(t.count("Next observation: result") == 5 for t in llm.prompts)
    assert predict.failed == ["HTTP 400"]


def test_g_prompt_is_the_one_prepare_g_prompts_writes(rows_file):
    from rag_arm import HierarchicalRetriever, prompt
    llm = EchoLLM()
    g_predictor(rows_file, encoder=LetterEncoder(), llm=llm)({"obs": "obs 3"}, ["go to desk 3"])
    r = HierarchicalRetriever(ROWS, encoder=LetterEncoder())
    assert llm.prompts == [prompt("obs 3", "go to desk 3", r.retrieve("obs 3", "go to desk 3"))]


def test_g_plays_an_episode(rows_file):
    chooser = ep.PredictionChooser(g_predictor(rows_file, encoder=LetterEncoder(), llm=EchoLLM()), OverlapJudge(), "G", 2)
    rec = ep.play(PathEnv(), "alfworld", "alfworld_2400", chooser, k=5, max_steps=4)
    assert rec["chooser"] == "G" and 1 <= rec["steps"] <= 4


def test_f_uses_the_saved_adapter_and_the_paper_settings(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import transformers

    import sft.model as sm
    from wm.utility.arm_players import f_predictor
    seen = {}

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    def from_pretrained(base, adapter):
        seen["adapter"] = adapter
        return Model()

    def generate(model, tok, prompts, max_new, batch, device):
        seen.update(max_new=max_new, batch=batch)
        return ["answer to " + p for p in prompts]

    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(
        PeftModel=types.SimpleNamespace(from_pretrained=from_pretrained)))
    monkeypatch.setattr(transformers, "AutoModelForCausalLM",
                        types.SimpleNamespace(from_pretrained=lambda name, **kw: seen.update(base=name)))
    monkeypatch.setattr(sm, "load_tokenizer", lambda name: None)
    monkeypatch.setattr(sm, "tokenize_prompt",
                        lambda tok, obs, a, max_len, reserve: seen.update(lengths=(max_len, reserve)) or a)
    monkeypatch.setattr(sm, "generate", generate)
    predict = f_predictor("some/adapter", device="cpu")
    assert predict({"obs": "o"}, ["a", "b"]) == ["answer to a", "answer to b"]
    assert seen == {"base": "Qwen/Qwen2.5-1.5B-Instruct", "adapter": "some/adapter", "lengths": (1024, 192),
                    "max_new": 192, "batch": 2}


@pytest.mark.parametrize("chooser", ["F", "G"])
def test_arm_needs_its_files(chooser, tmp_path):
    with pytest.raises(SystemExit):
        ep.main(["--env", "alfworld", "--chooser", chooser, "--out", str(tmp_path / "x.jsonl")])
