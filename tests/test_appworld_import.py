"""AppWorld importer and wrapper logic (CPU, does not need the appworld package)."""
import json
import random

from wm import branch_states
from wm.appworld_import import (CAP, TRUNC, build_obs, clean_output, defined_names, episode_rows,
                                is_app_call, is_doc_lookup, mask_tokens, parse_environment_io,
                                runs_here)
from wm.schema import validate_row

LOG = """### Environment Interaction 1
----------------------------------------------------------------------------
```python
print(apis.api_docs.show_api_descriptions(app_name='venmo'))
```

```
[{"name": "login"}]
```

### Environment Interaction 2
----------------------------------------------------------------------------
```python
token = apis.venmo.login(username='a@b.com', password='x')
print(token)
```

```
{"access_token": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ2ZW5tbyJ9.abc-DEF_123", "token_type": "Bearer"}
```
"""


def test_parse_environment_io():
    cells = parse_environment_io(LOG)
    assert len(cells) == 2
    assert cells[0][0].startswith("print(apis.api_docs")
    assert cells[1][1].startswith('{"access_token"')


def test_tokens_masked_and_output_capped():
    assert mask_tokens('"eyJa.eyJb.c-d_e"') == '"<ACCESS_TOKEN>"'
    long = "x" * (CAP + 50)
    assert clean_output(long) == "x" * CAP + TRUNC


def test_step_kinds():
    assert is_doc_lookup("apis.api_docs.show_api_doc(app_name='x')")
    assert is_app_call("print(apis.venmo.show_account())")
    assert not is_app_call("print(apis.api_docs.show_app_descriptions())")
    assert not is_app_call("print(x)")


def test_candidate_filter_needs_defined_names():
    defined = defined_names(["token = apis.venmo.login()", "for p in [1]:\n    q = p"])
    assert {"token", "p", "q"} <= defined
    assert runs_here("print(apis.venmo.show_account(access_token=token))", defined)
    assert not runs_here("print(apis.venmo.show_account(access_token=other))", defined)
    assert runs_here("x = [a for a in range(3)]\nprint(len(x))", set())   # own + comprehension names
    assert not runs_here("print(", defined)                                # does not parse


def test_episode_rows_are_valid_and_replayable():
    cells = parse_environment_io(LOG)
    rows = episode_rows("agent/x", "test_normal", "abc1234_1", cells, "Pay Stacy $13.", 0)
    assert [r["split"] for r in rows] == ["heldout", "heldout"]
    for r in rows:
        assert not validate_row(r), validate_row(r)
    first, second = rows
    assert first["o_t"] == build_obs("Pay Stacy $13.", "")
    assert second["o_t"] == first["o_next"]                   # o_t is the previous composite
    assert second["action_prefix"] == [first["a_t"]]
    assert "<ACCESS_TOKEN>" in second["feedback_next"] and "eyJ" not in second["feedback_next"]
    assert second["task_type"] == "abc1234"                   # scenario = game unit
    assert [r["step_kind"] for r in rows] == ["doc_lookup", "app_call"]


class FakeEnv:
    """Outcome = first word of the action, so near-copies share an outcome."""

    def replay(self, task_id, prefix):
        pass

    def step(self, action):
        class R:
            pass
        r = R()
        r.feedback = r.obs = action.split("(")[0]
        r.reward, r.done, r.won = 0.0, False, False
        return r


def test_choose_distinct_keeps_only_new_outcomes(tmp_path):
    row = {"task_id": "t_1", "action_prefix": [],
           "admissible_actions": ["a(1)", "a(2)", "b(1)", "b(2)", "c(1)", "d(1)", "e(1)"]}
    cache = branch_states.TrueNextCache(str(tmp_path / "c.jsonl"))
    acts, truths = branch_states.choose_distinct(FakeEnv(), "appworld", row, "g(0)", 5,
                                                 random.Random(0), frozenset(), cache, 1, 20)
    outs = [t["feedback"] for t in truths]
    assert len(acts) == 5 and "g(0)" in acts
    assert len(set(outs)) == 5
    # cached outcomes are reused
    assert len([json.loads(l) for l in open(tmp_path / "c.jsonl")]) >= 5


# ---------------------------------------------------------------- tau-bench importer

from wm.tau_import import action_text, episode_rows as tau_rows, parse_action, tool_steps  # noqa: E402

MSGS = [
    {"role": "assistant", "content": "Hi! How can I help?"},
    {"role": "user", "content": "Cancel my order #W1."},
    {"role": "assistant", "tool_calls": [
        {"id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1"}, "requestor": "assistant"},
        {"id": "c2", "name": "get_user_details", "arguments": {"user_id": "u"}, "requestor": "assistant"}]},
    {"role": "tool", "id": "c1", "content": '{"status": "pending"}', "error": False},
    {"role": "tool", "id": "c2", "content": "Error: user not found", "error": True},
    {"role": "user", "content": "Thanks."},
]


def test_tau_action_round_trip():
    text = action_text("cancel", {"b": 1, "a": ["x"]})
    assert text == 'cancel({"a": ["x"], "b": 1})'
    assert parse_action(text) == ("cancel", {"a": ["x"], "b": 1})


def test_tau_tool_steps_are_sequential():
    steps = tool_steps(MSGS)
    assert [s["action"].split("(")[0] for s in steps] == ["get_order_details", "get_user_details"]
    assert steps[0]["prev"] == "Cancel my order #W1."             # the customer's message
    assert steps[1]["prev"] == '{"status": "pending"}'            # parallel call: previous output
    assert steps[1]["error"] and steps[0]["first_user"] == "Cancel my order #W1."


def test_tau_rows_valid():
    rows = tau_rows("m", "retail", "retail_7", 0, tool_steps(MSGS), "heldout", 0)
    for r in rows:
        assert not validate_row(r), validate_row(r)
    assert rows[1]["action_prefix"] == [rows[0]["a_t"]]
    assert rows[0]["task_type"] == "retail_7"


# ---------------------------------------------------------------- WebShop importer

from wm.webshop_import import clickables, episode_rows as ws_rows, goal_key, instruction, page  # noqa: E402

WS_STATES = [
    "Amazon Shopping Game\nInstruction: \ni need a usb drive, and price lower than 50.00 dollars\n[button] Search [button_]\n",
    "Instruction:\ni need a usb drive, and price lower than 50.00 dollars\n[button] Back to Search [button_]\n"
    "[button] B0845XPB49 [button_]\nSanDisk 32GB\n$20.58\n",
]


def test_webshop_parsing_and_rows():
    assert instruction(WS_STATES[0]) == "i need a usb drive, and price lower than 50.00 dollars"
    assert goal_key(instruction(WS_STATES[0])) == "i need a usb drive"
    assert page(WS_STATES[1]).startswith("[button] Back to Search")
    assert clickables(WS_STATES[1]) == ["click[back to search]", "click[b0845xpb49]"]
    rows = ws_rows({"states": WS_STATES, "actions": ["search[usb drive]"]}, "heldout", 7, 0)
    assert len(rows) == 1 and not validate_row(rows[0]), validate_row(rows[0])
    assert rows[0]["task_type"] == "webshop_7" and "SanDisk" in rows[0]["feedback_next"]
