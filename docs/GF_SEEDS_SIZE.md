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
