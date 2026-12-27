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
- Rows: train 6,726 (789 demos), heldout 3,364 (374 demos). Buffers: `data/buffers/webshop_games.jsonl` 2,758 rows from 760 goals (copy rate 66%), `data/eval/webshop_heldout_buffer.jsonl` 351 rows from 351 goals (65%).

## Branched states: not built yet

They need WebShop's own server (full product file and its search index from Google Drive, Java for pyserini), so they will be built on the GPU box. Each human-demo state replays its action prefix in the server; candidates are the page's other buttons (and other searches), kept only with distinct outcomes, as for AppWorld and tau-bench.
