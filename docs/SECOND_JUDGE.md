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

## Run (GPU box, one GPU-queue job per judge)

`scripts/second_judge.sh` starts its own vLLM server, judges the true values of all 4 sets afresh,
scores every arm's existing n = 256 predictions (G, F, old D top1/topk/native, D3 seed 42, and D2
for every seed given in `D2_RUNS`), then stops the server. Nothing is retrained.

```bash
# from a worktree of shryes/second-judge on the box
echo 'cd ~/nemotron-second-judge && D2_RUNS="new:bytesized32:0:<run dir> ..." bash scripts/second_judge.sh llama' >> ~/nemotron-shryes/outputs/gpu_queue.txt
echo 'cd ~/nemotron-second-judge && D2_RUNS="..." bash scripts/second_judge.sh gemma' >> ~/nemotron-shryes/outputs/gpu_queue.txt
```

Models: Llama = `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (~6 GB). Gemma =
`google/gemma-4-E4B-it` with `--quantization fp8` on load (~8 GB; bf16 does not fit next to the
KV cache on 12 GB). Override with `MODEL=` / `EXTRA=`; set `LLM_NO_SYSTEM=1` if Gemma's chat template
refuses a system message. Logs: `outputs/second_judge/<judge>/`. Results: `results/utility_<judge>/`.

## Compare (CPU, after both jobs)

```bash
python scripts/compare_judges.py --budget 256 --reference qwen \
    --judge qwen=results/utility,<D3 qwen dir>,<D2 qwen dir> \
    --judge llama=results/utility_llama --judge gemma=results/utility_gemma \
    --rename new-nn/top1=D2/top1 --out-dir results/judges
```

A judge can span several folders (comma-separated; true values come from the first). D2 files named
`SET__ARM__sSEED__bN` are averaged over seeds per state, as in `compare_d2.py`. `--rename` maps D2's
read-out label to `D2/top1` so the D2 pairs are compared (main read-out: nearest neighbour).
Qwen's D3 scores: `results/utility_d3` on shryes/d3-llm-jepa; Qwen's D2 scores: `results/utility_d2/<name>`
from `scripts/judge_d2.sh`.

Llama 3.1 is gated (licence requested 22 Dec 2026 on Shryes's account); Gemma 4 is not. The box needs
`huggingface-cli login` with that account's token.

Reported: regret per judge (`regret.csv`), paired differences (`differences.csv`),
verdicts (`conclusions.csv`), judge-vs-judge agreement on the true values (same best action,
per-state Spearman; `agreement.csv`) and agreement with the game's reward (`judge_vs_reward.csv`,
Qwen: ALFWorld 0.854, ScienceWorld 0.739, ScienceWorld seen 0.739, ByteSized32 0.794).

Check that the script reproduces the paper: with `--judge copy=results/utility` as the second
judge, every verdict is "holds" or "tie stays", and G − D at n = 256 is −0.37 / −0.15 / −0.24 /
−0.82 (ALFWorld / ScienceWorld test / seen / ByteSized32 gold unseen).

## Results (n = 256, run 27-31 Dec 2026; tables in `results/judges/`)

Judges: Llama = `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`; Gemma = `88plug/Gemma4-E4B-it-W4A16`
(the official fp8 load did not fit / failed on the 12 GB box). D2 = combo arm, nearest-neighbour read-out,
mean of 3 seeds per state.

| | holds | weakens | flips | tie stays | tie broken |
|---|---|---|---|---|---|
| Llama vs Qwen | 38 | 2 | 0 | 16 | 4 |
| Gemma vs Qwen | 38 | 2 | 0 | 17 | 3 |

* No conclusion flips under either judge. Every F − D, D3 − D, D2 − F, D2 − G and D2 − D3 difference holds.
  G − D holds except ScienceWorld held-out under Llama (same sign, no longer significant); G/F − D topk on
  ALFWorld weaken under Gemma.
* G − F: a tie under Qwen in every regime. Each other judge finds G significantly worse than F in one
  ScienceWorld split (Llama: held-out +0.18; Gemma: held-out seen +0.13), and Qwen never does. This fits a
  small Qwen-family preference for G, limited to ScienceWorld; on ByteSized32 both judges lean toward G.
* D3 − G: a tie under Qwen; D3 is significantly better under Llama (ScienceWorld held-out) and Gemma (seen).
* D2 − old D: a tie under Qwen; D2 is significantly worse on ScienceWorld under both other judges.
* Agreement with Qwen on the true values: same best action 60-65% (Llama), 54-58% (Gemma); per-state Spearman
  0.66-0.77 / 0.58-0.66. Agreement with the game's reward: Llama 0.98 / 0.79 / 0.75 / 0.87, Gemma 0.67 / 0.78 /
  0.71 / 0.83, Qwen 0.85 / 0.74 / 0.74 / 0.79 (ALFWorld, ScienceWorld, ScienceWorld seen, ByteSized32;
  ALFWorld has only 24 pairs).
