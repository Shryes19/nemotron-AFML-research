# Transition data schema

One JSON object per line (`.jsonl`, gzipped for the full data on Drive). Validate a file with:

```bash
python -m wm.schema path/to/file.jsonl
```

## Fields

| Field | Type | Meaning |
|---|---|---|
| `transition_id` | str | `{episode_id}-s{step:03d}`, unique |
| `env` | str | `alfworld`, `sciworld` or `textworld` |
| `split` | str | `train` (from Word2World train ids), `heldout` (from Word2World test ids) or `heldout_seen` (ScienceWorld train-split variations reserved in `splits/sciworld_heldout_seen.txt`, never used for training). Split is by task instance, never by transition |
| `task_id` | str | Word2World/AgentGym item id, e.g. `alfworld_17`, `sciworld_3491` |
| `task_type` | str | ALFWorld task family or ScienceWorld task name |
| `episode_id` | str | `{env}-{split}-e{index:06d}` |
| `step` | int | 0-based step index inside the episode |
| `goal` | str | task description shown to the agent |
| `o_t` | str | composite observation before the action (format below) |
| `a_t` | str | action taken. One of `admissible_actions`, except ALFWorld random steps that deliberately use a well-formed non-admissible command (answered `Nothing happens.`) |
| `o_next` | str | composite observation after the action |
| `feedback_next` | str | raw environment response to `a_t` (target for exact-match fidelity) |
| `reward` | float | env reward after `a_t` (ScienceWorld: score delta; ALFWorld: 1.0 when won) |
| `done` | bool | episode ended after `a_t` |
| `won` | bool | task solved after `a_t` |
| `capability_tag` | list[str] | empty at collection; filled by the capability tagger |
| `policy` | str | who chose `a_t`: `expert`, `random`, `llm` (`llm_fallback` = LLM reply was not a valid choice, a random admissible action was used). In ALFWorld about 1/3 of `random` steps are failing commands, because every admissible ALFWorld command succeeds |
| `action_prefix` | list[str] | every action from reset up to, not including, `a_t`. `len == step`. Replaying it from `reset(task_id)` reproduces `o_t` exactly |
| `admissible_actions` | list[str] | full list of valid actions at `o_t` |
| `collector_seed` | int | seed of the collection run |
| `env_version` | str | pinned env version string |
| `llm_meta` | object or null | `{"model", "cache_key"}` when `policy` is `llm` |

## Composite observation (`o_t`, `o_next`)

Only information the agent can see. No hidden initial state (unlike Word2World, which gives ALFWorld/ScienceWorld world models the full initial state).

```
[GOAL] put a clean mug in coffeemachine.
[ROOM] You are in the middle of a room. Looking quickly around you, you see a cabinet 1, ...
[LOCATION] cabinet 1
[FEEDBACK] You open the cabinet 1. The cabinet 1 is open. In it, you see a cup 1.
[INVENTORY] You are carrying: nothing.
[ADMISSIBLE] go to cabinet 1 | open cabinet 1 | ...
```

- **ALFWorld:** `[ROOM]` is the room description from reset (lists receptacles, never their contents). `[LOCATION]` and `[INVENTORY]` are tracked from feedback. `[ADMISSIBLE]` is the full admissible command list.
- **ScienceWorld:** `[ROOM]` is the live `look` output, `[INVENTORY]` the live inventory. `[ADMISSIBLE]` lists action *templates* only (e.g. `open OBJ`, `connect OBJ to OBJ`), **not concrete actions**, because the full valid action–object list has hundreds to thousands of entries; the full concrete list is in the `admissible_actions` field. Anything that checks "is this action in the [ADMISSIBLE] list" must treat ScienceWorld as having no usable list (the JEPA admissible feature does this, `jepa/training/features.py`).
- **ALFWorld failed actions:** every `Nothing happens.` transition comes from the random policy's deliberately non-admissible commands (`wm/policies.py`, `ALFWORLD_FAIL_RATE`), and admissible ALFWorld commands always succeed. So "is the action in the [ADMISSIBLE] list" predicts failure perfectly in ALFWorld. This is information visible in the observation, not leakage, but results that use it should say so.

`wm.obs.parse_obs(text)` splits the text back into its sections.

## Budgets

`data/budgets/{env}_seed{s}_n{n}.txt` lists `transition_id`s, one per line. For every seed, budgets are nested (32 ⊂ 64 ⊂ … ⊂ 1024) and hold the 50/30/20 expert/random/LLM mix. All budget ids come from the `train` split.

## Buffer format for the JEPA / SFT arms

`jepa/training/buffer.py` (team repo) reads `obs`, `action`, `obs_next`, `env`, `game`, `cap_tag`. `wm/export_buffers.py` converts our rows:

| Buffer field | From | Note |
|---|---|---|
| `obs` | `o_t` | composite observation (goal, room, location, feedback, inventory, admissible) |
| `action` | `a_t` | |
| `obs_next` | `feedback_next` | exactly the text the env returned after the action (`--obs-next composite` uses `o_next`) |
| `env` | `env` | |
| `game` | `task_id` | the game / task instance; RQ3 uses games as data points (`--game family` groups by task type) |
| `cap_tag` / `cap_tags` | `capability_tag` | first tag / full list; empty until tagged |
| `obs_next_full`, `feedback_next`, `transition_id`, `task_id`, `task_type`, `split`, `policy` | same | kept for tracing back to the source row |

**Per-game ALFWorld buffer** (12 games, 2 per task type, about 120 transitions each; `splits/alfworld_games12.txt`):

```bash
python -m wm.collect --env alfworld --split train --tasks splits/alfworld_games12.txt --dedupe --tag games --expert-warmup 8 --target expert=900,random=540 --seed 0 --max-episodes 3000 --out data/raw/alfworld_games.jsonl
python -m wm.export_buffers --env alfworld --train data/raw/alfworld_games.jsonl --single data/buffers/alfworld_games.jsonl
```

Each game is played many times with the expert/random mix; `--dedupe` keeps only new `(task_id, o_t, a_t)` transitions. ALFWorld's expert is nearly deterministic per game, so `--expert-warmup 8` starts expert episodes with up to 8 random steps (recorded as `random`); the expert replans from there and reaches new states.

**Per-game ScienceWorld buffer** (game = task type, all 22 task types with train ids, about 100 transitions each):

```bash
python -m wm.collect --env sciworld --split train --balance-by task_type --late-prefix --max-steps 80 --dedupe --tag games --target expert=1440,random=860 --seed 0 --max-episodes 5000 --out data/raw/sciworld_games.jsonl
python -m wm.export_buffers --env sciworld --train data/raw/sciworld_games.jsonl --single data/buffers/sciworld_games.jsonl --game family
```

ScienceWorld's heating, melting and measuring steps come 30-60 steps into a task, so this mode uses episodes of up to 80 steps, records every new step (no per-episode cap), and lets random actions start anywhere along the expert's gold path (`--late-prefix`). `--balance-by task_type` always plays the task type with the fewest rows, cycling through its train variations. `game` is the task type (`--game family`), the agreed RQ3 unit for ScienceWorld.

**Per-budget buffers** (+ the task-disjoint held-out set) from the main pool:

```bash
python -m wm.export_buffers --env alfworld --train data/raw/alfworld_train.jsonl.gz --heldout data/raw/alfworld_heldout.jsonl.gz --provisional
```

## TextWorld (cooking games)

Fourth environment: 102 games made with TextWorld 1.8.0 (`wm/envs/textworld_env.py`). Six families, each with 2 training games (seeds ending in 001-002) and 15 held-out games (501-515):

| Family | What the player must do | Rooms |
|---|---|---|
| `cook` | cook 2 ingredients | 1 |
| `cut` | cut 2 ingredients | 1 |
| `cookcut` | cook and cut 3 ingredients | 1 |
| `open` | find 2 ingredients behind closed doors and containers | 6 |
| `nav` | the same with cooking | 9 |
| `full` | everything, 3 ingredients | 12 |

Exact commands (Linux, from the repo root, in TextWorld's own venv):

```bash
python3 -m venv ~/tw-venv && ~/tw-venv/bin/pip install textworld==1.8.0 pytest pyyaml requests
export PATH=~/tw-venv/bin:$PATH
bash scripts/make_textworld_games.sh        # 102 games, about 10 minutes
python scripts/make_textworld_splits.py     # 12 train, 90 test, 14 with only new recipe foods
python -m wm.collect --env textworld --split train --tasks splits/textworld_games12.txt --dedupe --tag games --expert-warmup 8 --target expert=900,random=540 --seed 0 --max-episodes 3000 --out data/raw/textworld_games.jsonl
python -m wm.collect --env textworld --split heldout --balance-by task_type --max-rows-per-episode 4 --record-prob 0.4 --dedupe --target expert=180,random=108 --seed 0 --out data/raw/textworld_heldout.jsonl
python -m wm.schema data/raw/textworld_games.jsonl data/raw/textworld_heldout.jsonl
python -m wm.branch_states --env textworld --data data/raw/textworld_heldout.jsonl --out data/eval/textworld_branched_states.jsonl --k 5 --seed 0
python -m wm.export_buffers --env textworld --train data/raw/textworld_games.jsonl --single data/buffers/textworld_games.jsonl
python -m wm.export_buffers --env textworld --train data/raw/textworld_heldout.jsonl --single data/eval/textworld_heldout_buffer.jsonl
```

| File | Rows |
|---|---|
| `data/buffers/textworld_games.jsonl` | 1,440 from 12 games (116-127 per game; 900 expert, 540 random) |
| `data/eval/textworld_heldout_buffer.jsonl` | 288 from 82 games (180 expert, 108 random) |
| `data/eval/textworld_branched_states.jsonl` | 261 states from 81 games: cook 48, cookcut 47, cut 48, full 38, nav 43, open 37 |

- **Held-out games:** no held-out game is a training game. They test unseen food and preparation combinations, not unseen foods: TextWorld's `--split test` mixes new foods with training foods prepared in a new way. 76 of the 90 held-out games use at least one training food in the recipe, but never with the same preparation.
- **New-foods subset:** `splits/textworld_test_new_foods.json` lists the 14 held-out games whose recipe uses no training recipe food (37 branched states, from 12 of the games). In 8 of the 14 (`never_in_training: true`, 18 branched states) those foods are in no training game at all; in the other 6, at least one was lying unused in a training game.
- **Reporting:** the main result uses all 261 branched states. The new-foods subset is a small extra result: write it as "14 games, 37 states" (2 of the 14 games have no states) and give confidence intervals. The 8 stricter games (18 states) go only in a footnote or the appendix, with no claim made from them.
- **Held-out target:** 288 rows instead of 240, because 240 gave only 24 `full` states (the minimum is 25 per family).
- **Failed actions:** the random policy uses only admissible actions here, so the action-failure capability is nearly empty.
- **No score text:** `clean()` removes the status bar and every score sentence. The data was collected before the score rule was added, and "Your score has just gone up by one point." was then removed from the saved files with the same rule. It was in 700 of the 1,440 training answers, and in 154 of the 261 branched states only the expert's action got it. After the removal, two pairs of training rows are identical apart from their ids; they are kept, so the buffer stays at 1,440 rows. Collecting again with `--dedupe` would replace the repeats.
- **Losing:** some actions end the game ("*** You lost! ***"), for example eating an ingredient. These rows are kept.
- **Answer length** (`obs_next`, Qwen2.5 tokenizer, training buffer): median 9 tokens, 3.0% over 128, longest 242.
- **Rebuilding games:** the same seed gives a game that plays the same, but the `.z8` file is not byte-identical.

### Bigger pool per game (only for the probe-size test)

`data/buffers/textworld_deep.jsonl`: 330 transitions for each of the 12 training games (206 expert, 124 random; 3,960 rows). **Never train the arms on it**: it is only for probes of 128 and 256 transitions, which need at least 288 per game.

```bash
bash scripts/collect_textworld_deep.sh      # after make_textworld_games.sh, in TextWorld's venv
```

- Each game is collected in its own run, because the collector always plays the game with the fewest rows, so one game with nothing new left would block the rest.
- Expert episodes start with up to 8 random steps. Four games (`full_s6001`, `nav_s5002`, `open_s4001`, `open_s4002`) were still short after 300 episodes and continued with up to 25 random steps, so their later expert rows start from more unusual states.
- 612 of the rows are also in `textworld_games.jsonl` (same game, observation and action).

## Branched states for decision utility

`wm/branch_states.py` builds the file every world-model arm scores (same states, same candidates for G, F and D):

```bash
python -m wm.branch_states --env alfworld --data data/raw/alfworld_heldout.jsonl --out data/eval/alfworld_branched_states.jsonl --k 5 --seed 0
```

- **States:** the task-disjoint held-out set (Word2World test tasks), so no state comes from a game any arm trained on. Pair it with `data/buffers/alfworld_heldout.jsonl` (`python -m wm.export_buffers --env alfworld --train data/raw/alfworld_heldout.jsonl --single data/buffers/alfworld_heldout.jsonl`) as the `--test-buffer`.
- **Candidates (K = 5):** the expert's action at that state plus 4 other admissible actions, sampled verb-first with a fixed seed, in shuffled order (the expert is not always in the same slot). Distractors never include no-op actions (ALFWorld `look`, `inventory`; ScienceWorld `look around`, `inventory`, `task`), and states whose expert action is a no-op are dropped. This deviates from "any admissible action": with it, 36% of ALFWorld distractors were look/inventory. ScienceWorld states without an expert action (off the gold path) are dropped too. Skipped states and reasons go to `<file>.skipped`. The metric and arm formats are in `docs/DECISION_UTILITY.md`.
- **True next states:** the state's `action_prefix` is replayed in the real env and each candidate is stepped. Results are cached in `cache/true_next_<env>.jsonl` (sha256 of env, task, prefix, action). ScienceWorld steps each candidate 3 times; `replay_consistent` is false if the replays disagreed.

One JSON line per state:

| Field | Meaning |
|---|---|
| `id` | `<env>/<game>/<transition_id>` |
| `obs` | composite observation `o_t` (same format as the buffers, with `[ADMISSIBLE]`) |
| `actions` | the K candidate actions |
| `game`, `goal` | RQ3 game unit; task text (for JEPA's own ranking) |
| `gold_action`, `gold_index`, `gold_next` | the expert's action, its position in `actions`, its true feedback |
| `true_next`, `true_next_full` | true feedback / composite next observation for each action (same order as `actions`) |
| `true_reward`, `true_done`, `true_won` | per action |
| `replay_consistent` | all replays agreed (always true in ALFWorld) |
| `replay_checked` | this state's candidates were stepped 3 times (`--check-frac`; default 10% of ScienceWorld states) |
| `transition_id`, `task_id`, `task_type`, `action_prefix`, `source_policy`, `env`, `split` | where the state came from |
