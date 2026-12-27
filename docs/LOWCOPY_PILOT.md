# Low-copy pilot: every arm on tau-bench, AppWorld and WebShop (n = 256, seed 0)

**Why:** in our four games 75-85% of the next observation is already in the current observation + action, so text models (F, G) can copy it. tau-bench (43%) and AppWorld (36%) bring mostly new content each step: the setting where a JEPA world model should help. This pilot checks the pipeline end to end and gives a first number before the full runs (all budgets, 3 seeds). Environments: `docs/TAUBENCH.md`, `docs/APPWORLD.md`.

**Arms** (same rows for all, fixed by old D's `train_rows` at each budget):

| Arm | What | Read-out scored |
|---|---|---|
| G | frozen Qwen2.5-7B-AWQ + NV-Embed retrieval (5 examples) | generated text |
| F | Qwen2.5-1.5B + LoRA | generated text |
| D | old JEPA: frozen NV-Embed + MLP | nearest training next-state (top-1) |
| D2-nn / D2-dec | current best D2: ModernBERT JEPA, NV-Embed teacher 1.0 + InfoNCE 1.0 | nearest next-state / light decoder (SmolLM2-135M) |
| D2-obs_act | light decoder reading the JEPA vector + observation + action | text |
| control-obs_act_nolatent | the same decoder, no JEPA vector | text |

**Long answers.** Outputs here are up to 2,000 characters (our games: ~10-15 tokens), so every generating arm gets 512 new tokens (G `--max-tokens 512`, F `max_new_tokens` 512 with 2,048-token sequences and micro-batch 1, D2 `--max-short-tokens 512 --dec-max-tokens 512`). G's retrieved examples are still clipped at 1,500 characters each (`rag_arm.DEMO_CHARS`, unchanged so the old games' prompts stay identical). An empty `[ADMISSIBLE]` section now counts as "no usable list" (`jepa.training.features.admissible_set`), as for ByteSized32, so F's prompt says `Action allowed: unknown` instead of `no`.

**Reading rule** (fixed before any score, `scripts/lowcopy_compare.py`): main JEPA read-outs D2-nn and D2-dec against F, G and D; the JEPA vector earns its place only if D2-obs_act beats the no-vector control with a 95% paired bootstrap CI excluding 0. One seed at one budget is a direction, not a claim.

## Running it on the GPU box

```bash
# once: a worktree of this branch, and the AppWorld data (CPU only, ~35-45 min; fine while a GPU job runs)
git -C ~/nemotron-shryes fetch origin shryes/low-copy-envs
git -C ~/nemotron-shryes worktree add ~/nemotron-lowcopy origin/shryes/low-copy-envs
cd ~/nemotron-lowcopy && nohup bash scripts/lowcopy_setup.sh > outputs/lowcopy_setup.log 2>&1 &
# the two GPU jobs, behind whatever is queued
echo "bash $HOME/nemotron-lowcopy/scripts/lowcopy_pilot.sh" >> ~/nemotron-shryes/outputs/gpu_queue.txt
echo "bash $HOME/nemotron-lowcopy/scripts/lowcopy_judge.sh" >> ~/nemotron-shryes/outputs/gpu_queue.txt
```

Outputs: `outputs/lowcopy/*.log`, `results/utility_lowcopy/{summary.csv,compare.json}`. Both scripts are resumable.

WebShop (the copy-rate axis's middle point) joined the default `ENVS` on 27 Dec 2026, after its branched states were built on the box (docs/WEBSHOP.md). It uses the same long-answer settings as AppWorld and tau-bench. When an env wrapper changes, delete its `cache/true_next_<env>.jsonl` before rebuilding branched states: `wm.branch_states` reuses cached outcomes.

## Full runs

`scripts/lowcopy_full.sh` (one GPU-queue job, queued after the pilot's judge job on 27 Dec 2026) loops the pilot and judge scripts over budgets 32-1024 and seeds 0-2. D2 uses seeds 0-2. F uses seeds 42-44 (`outputs/sft/<env>_s<seed>`, `outputs/sft_candidates_s<seed>`; seed 42 keeps the paper's paths). Old D and G run one seed each, as in the paper. D2 writes to `outputs/d2/lowcopy_<env>_s<seed>_b<n>`. Scores go to `results/utility_lowcopy_full/b<n>_s<seed>/`, and the judge's true values are shared in `results/utility_lowcopy/`. It was queued before the pilot finished so the GPU doesn't sit idle. If the pilot shows a problem, fix it, delete the affected outputs, and the resumable steps redo them.
