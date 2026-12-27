# tau-bench (retail + airline, low-copy environment)

tau2-bench (Sierra, MIT licence) puts a customer-service agent in front of a simulated customer, with tools that read and change a shop or airline database. Only 26-47% of a tool output's words are already in the previous message plus the call (ALFWorld 75%, TextWorld 85%), so a world model can't get far by copying. The telecom domain copies up to 85% and is left out.

## Setup (Python 3.12, CPU only)

```bash
git clone https://github.com/sierra-research/tau2-bench ~/ext/tau2-bench     # built at 9daa383
uv venv -p 3.12 ~/tau-venv && . ~/tau-venv/bin/activate && uv pip install -e ~/ext/tau2-bench pytest pyyaml
```

## Data

We model **tool outputs only**. The customer's replies come from another LLM (GPT-4.1 as the user simulator): they're random, not a world to learn. One transition = one tool call:

- `o_t`: the `wm.obs` composite, `[GOAL]` = domain + the customer's first message, `[FEEDBACK]` = the message just before the call (the customer's text or the previous tool output).
- `a_t`: `name({...})`, arguments as sorted JSON. Parallel calls in one assistant message become consecutive steps.
- `feedback_next`: the tool's output (JSON, or tau2's `Error: ...` string), capped at 2,000 characters (7% are longer).

```bash
python -m wm.tau_import --results ~/ext/tau2-bench/data/tau2/results/final --tau2-data ~/ext/tau2-bench/data/tau2 --out-dir data/raw
python scripts/lowcopy_buffers.py --env taubench --per-game 29 --heldout-per-game 8
```

| File | Rows | Source |
|---|---|---|
| `data/raw/taubench_train.jsonl` | 12,584 (1,662 runs) | published runs of 4 agents (Claude 3.7 Sonnet, GPT-4.1, GPT-4.1-mini, o4-mini; 4 trials each) on tau2's `train` tasks (74 retail + 30 airline) |
| `data/raw/taubench_heldout.jsonl` | 439 (60 runs) | GPT-4.1, trial 0, on tau2's `test` tasks (40 retail + 20 airline) |
| `data/buffers/taubench_games.jsonl` | 3,010 from 104 tasks | up to 29 rows per task; copy rate 44% |
| `data/eval/taubench_heldout_buffer.jsonl` | 364 from 60 tasks | up to 8 rows per task; copy rate 45% |

- **Game unit = task** (`retail_12`, `airline_3`). tau2's train/test task split keeps held-out tasks unseen.
- The raw files are large and stay out of git (a copy is in the project's shared folder, `data/taubench/`); the buffers and branched states are committed like the other environments'.

## Branched states

```bash
export TAU_INDEX=data/raw/taubench_index.json LOGURU_LEVEL=ERROR
python -m wm.branch_states --env taubench --data data/raw/taubench_heldout.jsonl \
  --out data/eval/taubench_branched_states.jsonl --k 5 --seed 0 --max-per-type 6
```

- `wm.envs.tau_env` loads a fresh copy of the domain's database and replays the gold run's tool calls through tau2's own `Environment.get_response`. Customer messages never touch the database, so this reproduces the state exactly: replaying the 439 held-out calls gave the published output for all 439.
- **Candidates (K = 5):** the gold call plus 4 tool calls that any of the 4 agents made on the same task (stored per row), kept only if their true output differs from every candidate kept so far (same rule as AppWorld, `--max-tries` 20).

**Built 27 Dec 2026:** 303 states from 58 tasks (215 retail, 88 airline), all 5 outcomes distinct, no skips, replay consistent in all 29 checked states. The gold call errors in 7 states; 9% of distractors error. Candidate outcomes copy 43% of their words from the observation + action. Takes about 6 minutes on one CPU core.
