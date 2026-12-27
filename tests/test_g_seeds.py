"""Arm G extra seeds: shuffling the retrieved examples keeps the same examples and query."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag_dropin"))
from rag_arm import Transition, prompt  # noqa: E402
from shuffle_g_prompts import main, shuffled, split_prompt  # noqa: E402


def _examples(k=5):
    return [Transition(f"obs {i}\nline two", f"take thing {i}", f"You take thing {i}.\n\nNice.", {})
            for i in range(k)]


def test_split_rebuilds_and_keeps_query():
    t = prompt("current obs", "open door", _examples())
    prefix, blocks, query = split_prompt(t)
    assert len(blocks) == 5 and query.endswith("Action: open door\nNext observation:")


def test_shuffle_is_a_permutation_and_repeatable():
    t = prompt("current obs", "open door", _examples())
    s = shuffled(t, 43, "id|open door")
    assert s == shuffled(t, 43, "id|open door")
    assert sorted(split_prompt(s)[1]) == sorted(split_prompt(t)[1])
    assert split_prompt(s)[2] == split_prompt(t)[2]
    orders = {shuffled(t, seed, "id|open door") for seed in range(43, 60)}
    assert len(orders) > 1


def test_fewer_than_five_examples():
    t = prompt("obs", "look", _examples(2))
    assert sorted(split_prompt(shuffled(t, 44, "k"))[1]) == sorted(split_prompt(t)[1])


def test_cli_writes_files(tmp_path, monkeypatch):
    src, out = tmp_path / "p", tmp_path / "o"
    src.mkdir()
    rows = [{"id": "s1", "actions": ["a", "b"],
             "prompts": [prompt("o", "a", _examples()), prompt("o", "b", _examples())]}]
    (src / "alfworld_b32.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(sys, "argv", ["x", "--prompts", str(src), "--seed", "43", "--out", str(out)])
    main()
    got = [json.loads(x) for x in (out / "alfworld_b32.jsonl").read_text().splitlines()]
    assert got[0]["id"] == "s1" and len(got[0]["prompts"]) == 2


def test_seed_42_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--prompts", str(tmp_path), "--seed", "42", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        main()
