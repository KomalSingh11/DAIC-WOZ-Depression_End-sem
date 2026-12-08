# Assumptions, deviations and findings

Reproduction of Dumpala et al., *Sine-Wave Speech and Privacy-Preserving Depression Detection* (SMM 2021).
FVTC features and the dilated CNN follow Huang, Epps & Joachim (ICASSP 2020).
Every item below was checked against the code and the cached data of this project.

---

## 1. Data, labels, splits

- DAIC-WOZ, official AVEC splits: 107 / 35 / 47 participants (train / dev / test). Verified from the CSVs.
- PHQ-8 >= 10 -> depressed. Participant counts: train 31 dep / 76 ctrl, dev 12 / 23, test 14 / 33.
  **Correction (2026-11-27, final verification):** the code (`src/data/loader.py`) uses the official `PHQ8_Binary` / `PHQ_Binary`
  columns, which give **train 30 / 77**. Participant 409 has PHQ8_Score = 10 but PHQ8_Binary = 0 in the official train file; the
  count 31 above is the score-threshold count. All experiments use the official binary label (30 depressed in train).
- Test labels come from `full_test_split.csv` (the AVEC test CSV has no PHQ scores).

## 2. Segmentation (paper Sec. 4) - NOT exactly reproducible from the text

Paper: 13386 segments (train 7255, valid 2548, test 3583). This project: 11908 (5993 / 2599 / 3316).

Rule used: only `Participant` turns; a response >= 5 s is one segment; consecutive short responses are merged
until >= 5 s (merged segments are cut to exactly 5.0 s, hence a median duration of 5.00 s); segments do not overlap.

Six readings of the paper's sentence were counted (`scripts/diagnose_segments.py`):

| rule | train | dev | test | total |
|---|---|---|---|---|
| paper | 7255 | 2548 | 3583 | 13386 |
| A current code | 5993 | 2599 | 3316 | 11908 |
| B long whole + merge (span) | 5879 | 2483 | 3235 | 11597 |
| C same, merged length = speech time | 4993 | 2020 | 2743 | 9756 |
| D long responses cut into 5 s chunks | 6265 | 2576 | 3399 | 12240 |
| E accumulator with carry | 6845 | 2780 | 3739 | 13364 |
| F floor(total speech / 5 s) | 9222 | 3498 | 4790 | 17510 |

No rule matches all three splits or scales them uniformly (best total: E, 13364, but its splits are 0.94 / 1.09 / 1.04 of the paper).
The paper does not give enough detail to reconstruct its count; no rule was tuned to force the numbers.
Participant 385 gets zero segments (55 isolated 1-second answers, 62 s in total), so speaker experiments use 188 speakers.

## 3. Sine-wave speech (paper Sec. 3)

Praat/`parselmouth` Burg formants (50 ms window, 12.5 ms shift, 5500 Hz ceiling); voicing from `librosa.pyin`
plus a relative-dF0 threshold (paper: Harvest); formants zeroed on unvoiced frames; amplitudes from the STFT magnitude at the
formant frequencies; continuous-phase sinusoids; loudness = per-frame RMS normalised to [0, 1].

## 4. Speaker embeddings

Resemblyzer `VoiceEncoder` (GE2E family, 256-D) instead of the authors' own GE2E model trained on LibriSpeech + VoxCeleb1/2.
Resemblyzer's VAD trims non-speech; a fully silent clip becomes 0.25 s of zero padding and yields one constant embedding.
About 59 (speech) to 144 (sine-F1F2F3) segments have zero voiced frames and an all-zero FVTC (about 0.5-1.2 %).
They are consistent with the muted (`scrubbed`) parts of DAIC-WOZ. They are kept, since the paper does not mention removing them.
No NaN/Inf exists in any cached feature file (`scripts/validate_features.py`).

## 5. Speaker classification (paper Sec. 5.1, Table 1)

- 25 train / 15 test random non-overlapping segments per speaker (scaled down for 48 speakers with < 40 segments); 188 speakers.
- Logistic regression: sklearn defaults (paper gives none). DNN: 256-128-64-128-N, ReLU, **no dropout** (paper mentions none),
  Adam, lr 1e-3 (assumption), 200 epochs, no validation set.
- EER from multiclass posteriors: target = P(true class), non-target = P(each wrong class). FAR is normalised by the
  non-target trials and FRR by the target trials.
  **A bug in the first version normalised both by all trials; results produced before the fix were invalid.**

Results (EER %, LR / DNN):

| | matched (this work) | matched (paper) | unmatched (this work) | unmatched (paper) |
|---|---|---|---|---|
| speech | 4.06 / 2.82 | 1.29 / 0.97 | - | - |
| sine-F1 | 25.8 / 24.4 | 15.6 / 15.0 | 44.3 / 46.9 | 46.3 / 46.0 |
| sine-F2 | 35.7 / 36.6 | 21.0 / 20.7 | 47.9 / 50.0 | 47.1 / 46.9 |
| sine-F3 | 28.1 / 28.0 | 24.8 / 24.3 | 47.6 / 49.0 | 49.2 / 49.0 |
| sine-F1F2 | 20.6 / 19.6 | 12.4 / 12.0 | 38.3 / 41.2 | 43.3 / 43.1 |
| sine-F1F2F3 | 16.9 / 15.0 | 8.05 / 7.61 | 31.9 / 38.5 | 40.4 / 40.2 |

Reproduced qualitatively: speech is easily identified, sine-wave speech much less, more formants -> easier identification,
unmatched EER near chance for single formants. Differences: matched EERs are higher than the paper's (about 1.1x for sine-F3, 1.6-2.1x for the other sine-wave representations, about 3x for speech); F2 is the hardest
here whereas F3 is the hardest in the paper; unmatched F1F2F3 with logistic regression is lower (31.9 vs 40.4).
Causes are untested (embedding model, synthesis details, Resemblyzer's VAD on sine waves, LR regularisation).

## 6. FVTC-Formants (Huang Eq. 1-5)

- One matrix per segment: 3 formants -> 9 streams (i, j) x delays 0..100 -> shape (9, 101). Formants are re-estimated with Praat
  on the waveform being analysed (speech or the sine-wave signal); unvoiced frames are zero.
- **Literal Eq. 1 (uncentered, zero-filled)** gave an input the CNN could not use: at learning rates 1e-3 / 3e-4 / 1e-4 and l2 0 / 1e-3
  the train loss stayed at the class-prior entropy and predictions collapsed to one class. Participant-mean depression effect: 0 % of
  elements with |t| > 2 (chance about 5 %). The CNN code itself was verified to learn a synthetic rule.
- **Adopted interpretation: mean-removed ("centered") correlation** (mean of each formant over voiced frames removed, unvoiced frames 0).
  The paper calls Eq. 1 a "normalized correlation" without saying whether features are standardised. This variant is trainable, but its
  dev performance is at chance level (macro-F1 about 0.50-0.51). It was adopted because it is a usable reading of "correlation", **not because it scores higher**.
  The literal version remains available (`--fvtc-variant saved`).
- T (segment length) is 5 s (about 400 frames), far shorter than Huang's whole-file setting.

## 7. Dilated CNN (Huang Fig. 2) and fusion (paper Fig. 2)

Input (B, 9, 101) -> four parallel Conv1d(9->32), kernel 15, dilation 1/3/7/15, 'same' padding (a standard Conv1d sums over the
streams, as Eq. 6) -> concat 128 ch -> BN -> LeakyReLU -> MaxPool(2) -> Conv_5 (128->32, k3, s2, same) -> BN -> LeakyReLU -> Dropout(0.4)
-> Conv_6 (32->32, k3, s2, valid) -> BN -> LeakyReLU -> flatten 384 -> FC 32 -> FC 32 -> classifier.
Ambiguity: the figure also lists MaxPooling under the 25x1x32 block, but 384 = 12 x 32 is only reached without a second pooling; the printed sizes were followed.
l2 (lambda 0.01) on the two FC layers is implemented as Adam `weight_decay = 2 * lambda`. Its strength turned out not to matter here (lambda 0 vs 1e-3: same curves).
Fusion: speaker DNN (256-128-128-128) -> 128-D, CNN branch = FC_2 output 32-D, concatenated 160 -> 2 units (as in the text and Fig. 2).

## 8. Training protocol (unspecified by the main paper)

- Adam, batch 16, up to 200 epochs, early stopping patience 50, learning rate 3e-5 (Huang's DAIC-WOZ value) for all three depression models.
- **Epoch selection on dev by macro-F1 = (F1(D) + F1(C)) / 2**, a deviation from Huang (F1(D) only). With F1(D) the criterion picked
  near-untrained models, because predicting everything as depressed already gives a high F1(D).
- No class weights (the main paper does not mention them; the ablation with inverse-frequency weights did not change the conclusions).
- Metrics: segment level and participant level (majority vote over segments); F1(D), F1(C), accuracy.
- Multi-seed runs (`scripts/run_depression_seeds.py`): mean +- std over seeds; test data are used only for the final numbers.

## 9. Depression detection results (Tables 2 and 3 of the paper)

Setup: `scripts/run_depression_seeds.py --seeds 42 43 44 --fvtc-variant centered --tag main`; all six representations, three models,
epoch chosen on dev (macro-F1), numbers on the TEST set, mean over 3 seeds (segment-level seed std 0.002-0.06; participant-level 0.00-0.12).
Full tables with std: `outputs/metrics/depression_seeds_main.json`.

Reference points on the test set: predicting everyone "control" gives accuracy 0.724 (segments) / 0.702 (participants), F1(D) = 0.
A random guesser that labels 30-50 % of the segments "depressed" gets segment-level F1(D) of about 0.29-0.36.

**Segment level, F1(D) / F1(C) / Acc** (paper values in brackets, where the paper reports them):

| representation | speaker-embedding DNN | FVTC CNN | combined |
|---|---|---|---|
| speech | 0.160 / 0.697 / 0.556 [0.32 / 0.74 / 0.63] | 0.277 / 0.678 / 0.555 [0.41 / 0.78 / 0.68] | 0.176 / 0.688 / 0.552 [0.42 / 0.80 / 0.70] |
| sine-F1 | 0.233 / 0.779 / 0.660 [0.00 / 0.82 / 0.58] | 0.314 / 0.692 / 0.575 [0.00 / 0.82 / 0.58] | 0.309 / 0.723 / 0.606 |
| sine-F2 | 0.273 / 0.735 / 0.612 [0.00 / 0.82 / 0.58] | 0.301 / 0.706 / 0.586 [0.00 / 0.82 / 0.58] | 0.308 / 0.692 / 0.574 |
| sine-F3 | 0.218 / 0.752 / 0.623 [0.00 / 0.82 / 0.58] | 0.283 / 0.693 / 0.570 [0.00 / 0.82 / 0.58] | 0.266 / 0.667 / 0.542 |
| sine-F1F2 | 0.293 / 0.780 / 0.666 [0.12 / 0.73 / 0.57] | 0.319 / 0.710 / 0.593 [0.32 / 0.74 / 0.62] | 0.316 / 0.717 / 0.602 [0.33 / 0.75 / 0.63] |
| sine-F1F2F3 | 0.245 / 0.712 / 0.584 [0.26 / 0.73 / 0.60] | 0.295 / 0.714 / 0.593 [0.38 / 0.75 / 0.65] | 0.267 / 0.691 / 0.565 [0.39 / 0.77 / 0.67] |

**Participant level (majority vote over segments), F1(D) / F1(C) / Acc:**

| representation | speaker-embedding DNN | FVTC CNN | combined |
|---|---|---|---|
| speech | 0.118 / 0.683 / 0.539 | 0.095 / 0.782 / 0.652 | 0.142 / 0.700 / 0.560 |
| sine-F1 | 0.119 / 0.825 / 0.709 | 0.042 / 0.793 / 0.660 | 0.149 / 0.807 / 0.688 |
| sine-F2 | 0.089 / 0.832 / 0.716 | 0.039 / 0.793 / 0.660 | 0.128 / 0.792 / 0.667 |
| sine-F3 | 0.128 / 0.825 / 0.709 | 0.070 / 0.770 / 0.631 | 0.120 / 0.729 / 0.589 |
| sine-F1F2 | 0.285 / 0.822 / 0.716 | 0.083 / 0.822 / 0.702 | 0.291 / 0.793 / 0.681 |
| sine-F1F2F3 | 0.212 / 0.800 / 0.681 | 0.000 / 0.820 / 0.695 | 0.223 / 0.787 / 0.667 |

Conclusions (what the data support):

- **The depression results of the paper are not reproduced.** On speech all three models are far below the paper (e.g. combined F1(D) 0.18 vs 0.42);
  the gap is much larger than the seed-to-seed spread.
- **No model beats the trivial baseline.** Every segment-level accuracy (0.54-0.67) is below the "all control" accuracy of 0.724, and the participant-level
  accuracies (0.54-0.72) are at or below 0.702 within one participant. Segment F1(D) values of 0.16-0.32 are in the range of a random guesser.
- **The paper's pattern across representations is not reproduced either.** Here single-formant sine waves do not collapse to F1(D) = 0 (except FVTC on
  sine-F1F2F3 at participant level), and speech is not better than sine-wave speech; for the speaker DNN it is the worst.
- **Seed std understates the uncertainty.** The test set has 47 participants (14 depressed), so participant-level accuracy has a binomial
  uncertainty of about +-0.07; differences between representations of that size should not be interpreted.
- **Untested hypothesis:** training on segments with one label per participant lets the models memorise speakers (on speech, train accuracy reaches 96-99 %
  while dev accuracy stays at or below the majority rate). Sine-wave speech carries less speaker information (Table 1), so it may overfit less,
  which would explain why the speaker DNN scores higher on sine representations than on speech.
- **Not tested:** the authors' own GE2E model, the paper's exact segment counts, class weighting in the multi-seed runs, per-model
  hyperparameter search for the DNN, the literal (uncentered) FVTC in the multi-seed runs.

The paper's Table 2 collapsed rows (F1(D) 0.00, F1(C) 0.82, accuracy 0.58) are not consistent with one test set: F1(C) = 0.82 implies about 70 % control
while accuracy 0.58 implies 58 %. With "everything control" this project obtains participant-level F1(C) = 0.825 (accuracy 0.702), which matches the F1(C) but not the accuracy.

## 10. Not reproduced

- Table 4 (Kaldi ASpIRE ASR word error rate): not run (heavy dependency).
- The authors' GE2E model trained on LibriSpeech + VoxCeleb.
## 11. Stages 1–2 (2026-11-25/26) — deviations and assumptions

- Voicing: Harvest (pyworld 0.3.5, rapid-change threshold 0.5, not tuned) as a second pipeline next to the original pYIN. The pYIN path
  is 2 frames (25 ms) offset from the Praat formant-frame centres (kept unchanged for reproducibility); Harvest is aligned, so
  Harvest − pYIN = detector change + alignment fix.
- Speaker ID (Stage 1): tuned protocol adds StandardScaler and an inner validation split of the training segments; not in the paper.
- Depression (Stage 2): learning rate and class weights searched on dev (paper unspecified); selection metric segment dev F1(D) chosen
  to follow the paper's headline metric, fixed before the search. It favours over-predicting the minority class (dev F1(D) of
  always-depressed = 0.579 > every selected config). Checkpoint = best dev F1(D) epoch (can be epoch 1). Deterministic cuDNN
  (the original baseline was not deterministic). Participant level = majority vote at 0.5, ties → depressed (fixed in advance).
- Alternative selection metrics (UAR, macro-F1) and minimum-epoch rules were not run.
- Stage 2b: configuration re-selected by dev UAR (ties → macro-F1) from the same search runs; checkpoints remain the best-dev-F1(D)
  epoch of each run (a different checkpoint rule would need a new search).

## 12. Stage 3 (2026-11-26/27) — speaker-invariant training: deviations and assumptions

- Checkpoint = epoch of best dev segment UAR among epochs ≥ 20 (ties → lower dev loss), patience 50 from epoch 20, for every arm
  (Stage 2/2b used best dev F1(D), any epoch). Class weights always on; lr grid {1e-4, 1e-5}; pYIN features only.
- psn: each participant's d-vectors and FVTC z-scored with that participant's own mean/std in every split (no labels; transductive per
  test speaker; removes all within-speaker-constant information, including any speaker-level depression cue).
- adv: speaker classifier Linear(d,128)–ReLU–Linear(128,106) on the last hidden layer via gradient reversal, λ ∈ {0.3, 1.0} warmed up
  linearly over 20 epochs; one adversary size; no psn + adv combination; no no-reversal adversary reference.
- Speaker probe (diagnostic only, dev, no depression labels): logistic regression, 2 within-speaker folds over 35 dev speakers. On psn
  FVTC inputs it is below chance (0.001–0.003), most likely because per-speaker centring makes the held-out half anti-correlated with the
  training half; read as "no speaker information", not as a meaningful accuracy.
- The base arm is the control of this protocol, not a repeat of Stage 2/2b; Stage 2b numbers are a reference only.

## 13. Final deliverables (2026-11-27) — notes from the final verification

- The trivial-baseline numbers in §9 (all-control accuracy 0.724 on test segments) refer to rule A (3316 test segments). For the
  current rule-E segmentation (3739 test segments) the all-control segment accuracy is **0.740** (participant level 0.702 for both);
  all-depressed segment F1(D) is 0.412 (participant 0.459). Recomputed from the official labels by
  `final_deliverables/build/verify_final_claims.py`.
- The final deliverables (`final_deliverables/FINAL_RESEARCH_REPORT.pdf`, `FINAL_PRESENTATION.pptx`,
  `PROJECT_STUDY_DOCUMENT.{pdf,docx}`) use only verified numbers and introduce no new experiments. Literature-survey entries that
  were not re-computed here (e.g. the headline numbers of Ma et al. 2016 and Al Hanai et al. 2018) are quoted as published and
  labelled as such; they are not compared quantitatively with this project.
