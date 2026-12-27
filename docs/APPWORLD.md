# AppWorld (low-copy environment)

AppWorld (Trivedi et al., ACL 2024) is 9 simulated apps (Venmo, Spotify, Gmail, ...) that an agent drives by writing Python against their APIs. We use it because its next observations are mostly **new** text: in the published runs only 41-59% of an output's words are already in the previous output plus the code (ALFWorld 75%, ByteSized32 81%, TextWorld 85%). That is the setting where a JEPA world model should have an edge over text models that can copy.

**Licence:** AppWorld's task data may only be redistributed publicly in encrypted form. This repo is public, so every AppWorld row stays out of git (`.gitignore` covers `data/*/appworld*`, the true-outcome cache and `experiments/`). Only code is committed.

## Setup (Python 3.11, CPU only)

```bash
uv venv -p 3.11 ~/aw-venv && . ~/aw-venv/bin/activate && uv pip install "appworld==0.1.3.post1" pytest pyyaml
mkdir ~/appworld && cd ~/appworld && export APPWORLD_ROOT=$PWD
appworld install && appworld download data            # data 0.1.0
python ~/nemotron-lowcopy/scripts/appworld_fetch_outputs.py   # published runs v0.1.3, ~1.8 GB
```

**Versions matter.** The build uses PyPI appworld 0.1.3.post1 with its data 0.1.0, plus the published runs v0.1.3 (fetched from AppWorld's S3; the PyPI command would fetch v0.1.0, a layout the importer can't read). Replaying those runs against data 0.1.0 reproduces their outputs apart from access tokens. GitHub main (data 0.2.0) changes the databases, and its branched states differ. `scripts/lowcopy_setup.sh` does all of this and checks the result's md5 against the cloud build. The branched-states md5 is the box build's (Python 3.12): Python 3.11 and 3.12 draw traceback caret lines (`^^^^`, `~~~~`) differently, and 339 of the 1,665 outcomes are failed calls with a traceback, so the file's md5 depends on the Python version while ids, actions and prefixes match. The rows' `env_version` string says data-0.2.0; the data is 0.1.0 (left unchanged so the md5s stay comparable).

## Data

One transition = one code cell the agent ran: `o_t` is the `wm.obs` composite with `[GOAL]` = task instruction and `[FEEDBACK]` = the previous printed output; `a_t` is the cell; `feedback_next` is what it printed. Access tokens (random per run) become `<ACCESS_TOKEN>`, and outputs are capped at 2,000 characters (15% of outputs are longer, mostly long lists).

```bash
cd ~/nemotron-AFML-research
python -m wm.appworld_import --outputs ~/appworld/experiments/outputs --appworld-root ~/appworld --out-dir data/raw
python scripts/lowcopy_buffers.py --env appworld --raw-dir data/raw
```

| File | Rows | Source |
|---|---|---|
| `data/raw/appworld_train.jsonl` | 77,702 (2,649 runs) | 6 step-wise agents (ReAct code: GPT-4o, GPT-4-turbo, Llama-3-70B, DeepSeek-Coder-33B; function calling: GPT-4o, GPT-4-turbo) on AppWorld's train, dev and test_challenge tasks |
| `data/raw/appworld_heldout.jsonl` | 3,957 (168 runs) | GPT-4o ReAct runs on test_normal (the gold runs) |
| `data/buffers/appworld_games.jsonl` | 3,000 from 188 scenarios | up to 16 rows per scenario, doc lookups left out; copy rate 56% |
| `data/eval/appworld_heldout_buffer.jsonl` | 336 from 56 scenarios | up to 6 app-call rows per held-out scenario; copy rate 36% |

- **Game unit = scenario** (`task_type`, the task id before `_`; each scenario has 3 task variants). AppWorld's splits are scenario-disjoint, so no held-out scenario is seen in training.
- **Doc lookups** (`apis.api_docs...`, 40% of steps) print static documentation, not world dynamics. They are left out as targets and as branched states, but stay in `o_t` as the previous output. Each row has `step_kind` = `app_call`, `doc_lookup` or `python`.
- `plan_execute` and `full_code` agents are left out: they write whole programs, not one step at a time.

## Branched states

```bash
export APPWORLD_ROOT=~/appworld APPWORLD_INDEX=data/raw/appworld_index.json
for i in 0 1 2; do python -m wm.branch_states --env appworld --data data/raw/appworld_branch_input.jsonl \
  --out data/eval/appworld_branched_states.shard$i.jsonl --k 5 --seed 0 --max-per-type 4 --shard $i/3 & done
```

- **States:** held-out gold-run steps whose action is an app call. `wm.envs.appworld_env` replays the gold run's prefix in AppWorld's own sandbox; replay is deterministic apart from access tokens (masked).
- **Candidates (K = 5):** the gold agent's cell plus 4 app calls that other agents ran on the same task. AppWorld actions can't be enumerated, so each row stores its candidate list (`admissible_actions`), filtered to cells that only read Python names already defined at that state (otherwise they would just raise `NameError`).
- **Distinct outcomes:** many candidates are near-copies (the same call written by several agents). A distractor is kept only if its true output differs from every candidate kept so far, so the 5 outcomes are 5 different futures (`--max-tries`, default 20). States that can't reach 5 go to `.skipped` as `few_distinct_outcomes`.
- Each shard writes up to 2 states per scenario; we keep all of them: `cat` the shards into `data/eval/appworld_branched_states.jsonl`.

**Built 27 Dec 2026:** 333 states from 56 scenarios (91 tasks), all 5 outcomes distinct in every state, no skips, replay consistent in all 37 checked states. The gold agent's own action errors in 36 states; 23% of distractors error. Candidate outcomes copy 36% of their words from the observation + action. A private copy of all files is in the project's shared folder (`data/appworld/`), not in git.
