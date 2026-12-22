# Second and third judge (limitation: "the judge is the same model as G")

Decided 22 Dec 2026: re-judge n = 256 with two judges from other model families,
**Llama-3.1-8B-Instruct** (Meta) and **Gemma 4 E4B** (Google), next to the paper's
Qwen2.5-7B-Instruct-AWQ. Same prompt, same states, same prediction files; only the judge
model changes. Answers are cached per model, so the Qwen cache is untouched.

## Pre-registered rule (written before any result)

`scripts/compare_judges.py` applies it per regime and arm pair, with the paper's test
(95% paired bootstrap CI of the per-state regret difference excludes 0):

| Under Qwen | Under the new judge | Verdict |
|---|---|---|
| significant | same direction and significant | holds |
| significant | same direction, not significant | weakens |
| significant | opposite direction | flips |
| not significant (tie) | not significant | tie stays |
| not significant (tie) | significant | tie broken |

Our conclusions survive if every G − D and F − D difference holds and G − F stays tied
(except where it was significant under Qwen).

## Run (GPU box, one judge at a time; only one big model fits on 12 GB)

```bash
# 1) serve the judge (pick one), in the background
nohup vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 \
    --max-model-len 8192 --gpu-memory-utilization 0.85 --enable-prefix-caching --seed 0 > vllm_llama.log 2>&1 &
export LLM_BASE_URL=http://localhost:8000/v1 LLM_MODEL=hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4

# 2) score n = 256 into its own folder (true values + every arm), then the agreement tables
PRED_ROOT=~/nemotron-AFML-research/outputs OUT=results/utility_llama BUDGET=256 bash scripts/run_utility.sh

# Gemma: same, with google/gemma-4-E4B-it (Apache 2.0, not gated; multimodal, check vLLM support), OUT=results/utility_gemma, and LLM_NO_SYSTEM=1 if its chat
# template refuses a system message (the system text is then put at the top of the user turn).

# 3) compare
python scripts/compare_judges.py --budget 256 --reference qwen --judge qwen=results/utility \
    --judge llama=results/utility_llama --judge gemma=results/utility_gemma --out-dir results/judges
```

Llama 3.1 is gated (licence requested 22 Dec 2026 on Shryes's account); Gemma 4 is not. The box needs
`huggingface-cli login` with that account's token.

Reported: regret per judge (`regret.csv`), paired differences (`differences.csv`),
verdicts (`conclusions.csv`), judge-vs-judge agreement on the true values (same best action,
per-state Spearman; `agreement.csv`) and agreement with the game's reward (`judge_vs_reward.csv`,
Qwen: ALFWorld 0.854, ScienceWorld 0.739, ScienceWorld seen 0.739, ByteSized32 0.794).

Check that the script reproduces the paper: with `--judge copy=results/utility` as the second
judge, every verdict is "holds" or "tie stays", and G − D at n = 256 is −0.37 / −0.15 / −0.24 /
−0.82 (ALFWorld / ScienceWorld test / seen / ByteSized32 gold unseen).
