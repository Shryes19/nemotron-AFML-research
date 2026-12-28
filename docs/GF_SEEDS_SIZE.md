# G/F extra seeds and size controls

Two limitations from the paper: arms G and F had one seed each (D2 and D3 have 3), and G (7B) vs
F (1.5B) mixes method with model size. Jobs: `scripts/gf_jobs.sh`; read-out: `scripts/compare_gf.py`
(rules written before any score, in its docstring).

| Arm | What | Seeds | Budgets |
|---|---|---|---|
| F_s43, F_s44 | arm F unchanged, new seed (LoRA init + data order; rows fixed) | 43, 44 | all 6 |
| G_s43, G_s44 | arm G unchanged, the same 5 retrieved examples in a shuffled order | 43, 44 | all 6 |
| G1.5B (small G) | G's exact prompts, generator Qwen2.5-1.5B-Instruct (F's model) | 42 | all 6 |
| F7B (big F) | arm F recipe on Qwen2.5-7B-Instruct, QLoRA (4-bit NF4) | 42 | all 6 (256, 1024 first) |

Why G's seed is the example order: G has no training and decodes greedily from fixed rows, so a new
random seed alone would give identical text. Example order is the one thing that is arbitrary in G
and known to move LLM outputs (Lu et al. 2022). Report it as such in the paper.

Fair-comparison notes for the paper:
- Small G vs F: same 1.5B weights (bf16), only the method differs. Big F vs G: both 7B and both
  4-bit (G uses AWQ through vLLM, big F uses NF4 QLoRA; quantization methods differ).
- Big F skips peft's `prepare_model_for_kbit_training` (fp32 embeddings do not fit 12 GB); same
  LoRA settings, steps and rows as F. `smoke` measures memory and s/step before the full job.
- Scored by the paper's judge (Qwen2.5-7B-Instruct-AWQ) against the committed true values, after
  the judge reproduces the committed arm F scores (`judge_repeat_*`).

## Results (28 Dec 2026)

Scores: `results/utility_gf/` (`gf.txt` = read-out, `scored/`, `seed_mean/` = per-state 3-seed means
of F and G for other compare scripts). Fidelity of the new F runs: `results/gf_fidelity/`. The judge
reproduced the committed arm F scores exactly (328 of 328 states) before scoring.

Mean decision regret over the 6 budgets (lower is better; descriptive, not paired):

| Arm | ByteSized32 | ALFWorld | ScienceWorld | ScienceWorld seen | pooled |
|---|---|---|---|---|---|
| F (seeds 42/43/44) | 0.716 | 0.643 | 0.096 | 0.085 | 0.385 |
| G (seeds 42/43/44) | 0.775 | 0.626 | 0.136 | 0.103 | 0.410 |
| Small G (1.5B) | 0.901 | 0.748 | 0.154 | 0.105 | 0.477 |
| Big F (7B, QLoRA) | 0.648 | 0.573 | 0.079 | 0.070 | 0.342 |

Paired, pooled over 4 sets x 6 budgets, 95% bootstrap CI over states (rules in `compare_gf.py`):

| Comparison | Difference | 95% CI |
|---|---|---|
| F - G, seed 42 only (paper) | -0.037 | [-0.085, +0.012] |
| F - G, 3-seed means | -0.025 | [-0.065, +0.017] |
| F - small G (both 1.5B) | -0.088 | [-0.129, -0.047] |
| Big F - G (both 7B) | -0.084 | [-0.132, -0.036] |
| Small G - G (size, retrieval) | +0.051 | [+0.011, +0.092] |
| Big F - F (size, fine-tuning) | -0.047 | [-0.083, -0.012] |

Seed spread of pooled regret: F 0.389 / 0.374 / 0.392 (SD 0.009); G 0.426 / 0.398 / 0.406 (SD 0.015).

Verdicts (rules fixed before scores):
- **Seeds:** G vs F at the paper's sizes is "still no clear difference", as in the paper.
  Gaps smaller than 2 x SD (F 0.018, G 0.030) are within seed noise.
- **Size: "method, not size".** At equal size, fine-tuning beats retrieval at both 1.5B and 7B, by a
  similar margin (0.088 and 0.084). The paper's 7B G vs 1.5B F setup actually *hid* this gap:
  G's extra size bought back most of it. Size helps both methods on its own.
- Fidelity varies more with the seed than regret does: F held-out exact match moves by up to
  ~16 points between seeds at small budgets (ALFWorld n=128: 44.6 / 33.3 / 49.2), but pooled regret
  moves by at most 0.018. Single-seed fidelity rows in the paper should be read with that in mind.
- Big F held-out exact match, n=32 -> 1024: ByteSized32 30.8 -> 81.4, ALFWorld 43.8 -> 56.7,
  ScienceWorld 64.6 -> 86.9 (seen 63.9 -> 85.9). 1.5B F (seed 42): 22.4 -> 76.3, 40.0 -> 60.4, 59.2 -> 83.3.
