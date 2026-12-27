# Fact-check, 27 Dec 2026

Five items the handoff listed as unverified, checked against the files in this repo (CPU only).

| Item | Verdict | Correct value and source |
|---|---|---|
| Tagger agrees on the main capability for 86% of 2,954 ByteSized32 transitions | Confirmed | 0.860. Re-ran `scripts/setup_bytesized32.py` on GPT-simulator `data/test.zip`; output is byte-for-byte equal to `results/capability/bs32_validation.json`. The "73% of numeric changes hidden" claim also holds (334 of 455 = 73.4%). |
| Expert : random = 5 : 3 | Confirmed | `data/buffers/alfworld_games.jsonl` 900 : 540 (exactly 5 : 3); `sciworld_games.jsonl` 1,440 : 860 (62.6% expert vs 62.5% for 5 : 3). "About one third of ALFWorld random steps are invalid": 196 of 540 random steps (36%) return "Nothing happens." |
| Worked example (Table VI, candle to cabinet) | Confirmed | State `alfworld/alfworld_2588/alfworld-heldout-e000015-s003`. Actions and true next states match `data/eval/alfworld_branched_states.jsonl`; true values [0, 8, 1, 0, 2] match `results/utility/alfworld_true_values.jsonl`; D chose index 4 (examine countertop), regret 6, F and G chose index 1, regret 0 (`results/utility/scored/alfworld_{D,F,G}_top1_b256.jsonl`). Exact-match scores (F 0.8, G 0.4, D 0.0) agree with the texts in the table, and D's three non-trivial texts are real training-buffer states. |
| "D reaches 87–97% of its reach ceiling" | Wrong | At n = 256 it is **84–92%** (ALFWorld 43.8/47.5 = 92%, ScienceWorld test 47.3/53.5 = 88%, seen 52.4/58.2 = 90%, ByteSized32 26.8/31.9 = 84%; `results/jepa_phase1/README.md`). Across all budgets the range is 31–97%, because ByteSized32 at n = 32–64 is only about a third. Fixed in this branch in the docx, `introduction.md`, `results_discussion.md` and `results/sft/README.md`. |
| D's cost in Table IV double-counts a prediction run | Confirmed (raw log read 27 Dec) | See below. Table IV, Table 8, crossover and Fig. 4 rebuilt. |

## The possible double count in D's cost

`results/compute/cost_table.csv` (built without `--dedupe`) logs these `jepa_predict` runs per budget:

- ALFWorld: 2 runs, but ALFWorld has one regime (193 branched states), so 1 is expected.
- ScienceWorld: 3 runs, but test + seen is 2 regimes.
- ByteSized32: 1 run (as expected).

Time per state backs this up: ByteSized32's single run costs 0.0285 h for 328 states (8.7e-5 h per state). ALFWorld's two runs together cost 0.0355 h for 193 states, which is two runs at that same rate. `jepa_train` for ScienceWorld is also counted twice per budget, although `results/jepa_phase1/README.md` says the test and seen sets share the same checkpoints.

If the extra runs are dropped, D's Table IV cost would fall by about 0.11 h on ALFWorld (0.47 to about 0.36) and by about 0.18 h (prediction) plus up to 0.14 h (training) on ScienceWorld (1.52 to about 1.2–1.34). ByteSized32 does not change. This only makes D cheaper, so no conclusion in the paper changes ("D is the cheapest arm or close to it, but worse everywhere").

To confirm, the raw log on the GPU box is needed (`~/nemotron-shryes/results/compute/compute_log.jsonl` plus `results/compute_saanvi_gpu.jsonl`, not in git). List the `jepa_predict` and `jepa_train` rows with their `time` field; two rows for the same env and budget minutes or days apart mean a re-run. Then rebuild the table with an `--exclude` rule for the older ones (`scripts/rebuild_siddanth.sh`).

Note: the markdown draft's D row (0.36 / 1.10 / 0.39) leaves out NV-Embed encoding, while the docx Table IV (0.47 / 1.52 / 0.39) includes it. Both are correct sums of the CSV; the 0.36 matching the de-duplicated value is a coincidence.

## Update: confirmed from the raw log (27 Dec)

The raw log on the GPU box (`~/nemotron-shryes/results/compute/compute_log.jsonl`) shows the 6 Nov prediction runs ran twice back to back: ALFWorld at 15:19-15:23 and again at 15:36-15:40, ScienceWorld test at 15:26-15:32 and again at 15:42-15:48, with near-identical timings. The 7 Nov ScienceWorld train and predict runs are the seen set (323 states, about 1.8x the test set's 182, matching its ~2x time) and stay counted. The 12 Nov train runs were already excluded.

The table was rebuilt on the box with the same command as `scripts/rebuild_siddanth.sh` plus three exclude rules (`stage=jepa_predict,env=alfworld,time=2026-11-06T15:3`, `...T15:4`, and `stage=jepa_predict,env=sciworld,time=2026-11-06T15:4`); `rebuild_siddanth.sh` now carries them. Only those 12 rows changed (plus three zero-cost rows). New D totals: 0.37 / 1.39 / 0.39 GPU-hours with NV-Embed encoding (was 0.47 / 1.52 / 0.39), 0.26 / 0.97 / 0.39 without (was 0.36 / 1.10 / 0.39). D is now 43-64% of F's cost (61-91% with encoding). F and G are unchanged and no conclusion changes.
