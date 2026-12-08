# Stage 3 — speaker-invariant training

Approved by the user on 2026-11-26 after Stage 2/2b, both at chance on test. Speaker memorisation is the dominant failure mode
(training accuracy → 1, validation loss rising from epoch 1, dev/test UAR ≈ 0.5).

**Question:** if speaker information is removed from what the depression models learn, do they generalise to unseen speakers?

## Design

| | |
|---|---|
| Data | rule-E segments, official AVEC 2017 splits; pYIN features of the baselines (`results/main_paper/cache/<rep>_centered.npz`, read only). Harvest made no difference in Stage 2, so it is not repeated. |
| Cells | 6 representations (speech, sine F1, F2, F3, F1F2, F1F2F3) × 3 models (DNN on d-vectors, dilated CNN on FVTC, combined), as in Stage 2 |
| Arms | **base**: no invariance (control under the same protocol) · **psn**: per-speaker normalisation · **adv**: adversarial speaker loss (gradient reversal) |
| psn | every participant's d-vectors and FVTC matrices z-scored per dimension with that participant's own mean/std, in every split. Uses no labels, but at test time it needs several segments of the test speaker (transductive per speaker). Dimensions that are constant for a speaker (ReLU-zero d-vector dimensions, ~50 of 256 per speaker) become 0. |
| adv | speaker classifier Linear(d,128)–ReLU–Linear(128,106) on the last hidden layer (DNN 128-d, CNN 32-d, combined 160-d), attached through a gradient-reversal layer (Ganin & Lempitsky, 2015). Loss = CE_depression + CE_speaker; the encoder receives −λ_t·∇. λ_t = λ·min(1, epoch/20). |
| Training (all arms) | class-weighted CE, Adam, batch 16, l2 0.01 on fc1/fc2 weights, ≤ 200 epochs, deterministic cuDNN |
| Checkpoint | epoch of best **dev segment UAR** among epochs ≥ 20 (ties → lower dev loss); patience 50 counted from epoch 20 |
| Search (dev only) | seeds 42/43; lr {1e-4, 1e-5}; adv also λ {0.3, 1.0} → 18 cells × (2 + 2 + 4) configs × 2 seeds = 288 runs |
| Selection | per (rep, model, arm): max mean dev UAR (4 decimals), ties → mean dev macro-F1 |
| Final | seeds 42–46 of the selected config (42/43 reloaded from search checkpoints, dev re-checked); test evaluated once per run → 270 final runs (162 newly trained) |
| Diagnostic | dev speaker probe on each final model: logistic regression on the frozen last hidden layer, trained on half of each dev speaker's segments and tested on the other half (2 folds, 35 speakers, chance 1/35). Also the same probe on the raw and psn inputs. |

## Deviations from Stage 2 (and why)

* **Checkpoint by dev UAR instead of dev F1-D**: F1-D rewarded all-depressed predictors (Stage 2/2b).
* **Minimum checkpoint epoch 20**: in Stage 2, 87 of 180 final models were epoch-1 checkpoints, and the adversary needs its
  warm-up (20 epochs) before it has acted at full strength. The rule is applied to every arm, including the control.
* **Class weights fixed on**: all 36 Stage 2 selections chose class weights.
* **lr grid {1e-4, 1e-5}** (3e-5 dropped to keep the run budget): Stage 2 selected 1e-5 in 32 of 36 cells.
* **pYIN only**: Stage 2 found Harvest − pYIN ≈ 0.
* **psn + adv combined arm not run** (budget); it is a possible follow-up.
* The base arm is therefore *not* identical to Stage 2/2b; it is the control for this protocol. Stage 2b numbers are shown
  only as a reference.

## Files

| file | purpose |
|---|---|
| `trainer_si.py` | trainer: Stage 2 loop + optional adversary + min_epoch |
| `check_equivalence.py` | pre-run checks: trainer_si ≡ train_logged when the adversary is off and min_epoch=1 (DNN and CNN, identical histories); GRL gradient = −λ; psn statistics → `checks/equivalence.json` |
| `run_si.py` | search / final phases |
| `run_all.sh` | chain: search → final (final only if the search exits cleanly) |
| `verify_si.py` | independent verification → `verification.json` |
| `summarize_si.py` | tables, figures, key facts → `STAGE3_RESULTS.md` |
