# WebShop (middle point of the copy-rate axis)

WebShop (Yao et al., NeurIPS 2022, MIT licence) is a simulated shop with 1.18M real products: search, open a product, pick options, buy. 69% of the next page's words are already on the current page + action, between the low-copy envs (tau-bench 43%, AppWorld 36%) and our games (75-85%). Search steps bring mostly new text (33%); clicks mostly repeat it (68-85%).

## Data (CPU, no Google Drive needed)

The WebShop repo ships its 1,571 human demonstrations (`baseline_models/data/il_trajs_finalized_images.zip`) and goal list (`baseline_models/data/human_goals.json`).

```bash
python -m wm.webshop_import --trajs il_trajs_finalized_images.jsonl --goals baseline_models/data/human_goals.json --out-dir data/raw
python scripts/lowcopy_buffers.py --env webshop --per-game 4 --heldout-per-game 1
```

- `o_t`: `[GOAL]` = instruction, `[FEEDBACK]` = the page (capped at 2,000 chars; 17% are longer, mostly result lists and product pages), `[ADMISSIBLE]` = the page's buttons as `click[...]` actions. `a_t` = the human's `search[...]` / `click[...]`.
- **Split** = WebShop's own goal split: goals 0-499 are test -> `heldout`, the rest -> `train`. 408 demonstrations whose goal is not in `human_goals.json` are left out. **Game unit = goal.**
- Rows: train 6,726 (789 demos), heldout 3,249 (351 demos: the first demo of each held-out goal, also written to `data/raw/webshop_index.json` as the gold run). Buffers: `data/buffers/webshop_games.jsonl` 2,758 rows from 760 goals (copy rate 66%), `data/eval/webshop_heldout_buffer.jsonl` 351 rows, one per held-out goal.

## Branched states (built on the GPU box)

They need WebShop's own server: the full product file and its search index (Google Drive, Java 11 for pyserini). `scripts/webshop_setup.sh` installs it CPU-only (Python 3.8 venv, user-space JDK), checks that replaying demos reproduces their pages (`scripts/webshop_replay_check.py`), then runs `wm.branch_states --env webshop --max-per-type 1` (one state per held-out goal). `wm.envs.webshop_env` replays the demo's prefix in the server; candidates are the page's other buttons, kept only with distinct outcomes, as for AppWorld and tau-bench.
