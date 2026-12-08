<!-- pagebreak -->

## 10. Training and validation curves

Every deep-learning run in this project stores its full per-epoch history (train and validation loss, accuracy, F1(D),
macro-F1, UAR, learning rate, selected epoch, early-stopping epoch); every curve below is re-drawn from those JSON logs.
Curves are mean ± std over seeds. Dashed line = epoch selected on the validation (dev) set; dotted line = early stop.

![Main paper, speaker-embedding DNN on speech (5 seeds). Training loss falls to zero and training accuracy reaches 1.0 within ~30 epochs, while the validation loss rises from the first epoch and validation UAR stays below 0.5: the network memorises the 107 training speakers.](@R/main_paper/figures/curves/speech_dnn.png)

![Main paper, FVTC-Formants dilated CNN on speech (5 seeds).](@R/main_paper/figures/curves/speech_cnn.png)

![Main paper, combined network (Fig. 2) on sine-F1F2F3 (5 seeds).](@R/main_paper/figures/curves/sine_F1F2F3_combined.png)

![Main paper, speaker-embedding DNN on sine-F1F2F3: train accuracy saturates near 0.80 rather than 1.0 — less speaker information to memorise.](@R/main_paper/figures/curves/sine_F1F2F3_dnn.png)

![Supporting paper, FVTC-CNN (formants, whole files, batch 107; 30 runs). One optimisation step per epoch: training only starts to move after ~40 epochs, after which the dev loss rises and dev UAR drifts below 0.5.](@R/fvtc_cnn/figures/curves/table2_fmt.png)

![SSL: MLP on frozen WavLM layer-10 embeddings (5 seeds). Early stopping after a few epochs; the validation loss is lowest within the first epochs.](@R/ssl/figures/curves/mlp_wavlm.png)

![SSL fine-tuning of WavLM-base+ (seed 0): one epoch is enough to reach 93 % training accuracy; validation loss rises from 3.1 to 5.6 and validation UAR stays at 0.42–0.46.](@R/ssl/figures/curves/finetune_wavlm_s0.png)

**Overfitting / underfitting analysis.** Every network that sees speaker-rich input (speech d-vectors, SSL embeddings,
fine-tuned WavLM) overfits in the same way: the training loss collapses towards zero while the validation loss increases
monotonically from the first epochs. Because each training participant contributes ~64 segments with the same label,
the easiest way to minimise the training loss is to recognise the speaker, which does not transfer to new speakers.
On sine-wave d-vectors (less speaker information, Table 1) the DNN saturates at 0.76–0.80 training accuracy and
validation behaviour is slightly better. The FVTC networks with Huang's batch of 107 under-train for the first ~40 epochs
(200 parameter updates in total) and then start overfitting. All training-curve figures for all 90 main-paper runs, the
4 × 30 FVTC-CNN runs, the 35 MLP runs and the fine-tuning run are in `results/*/figures/curves/` (PNG + PDF).

<!-- pagebreak -->

## 11. Results: reproduction of the primary paper

### 11.1 Table 1 and Figure 1 — speaker identification [Reproduced]

{{include:results/main_paper/metrics/tables.md#Table 1}}

![Matched-condition EER: this work (pre-takeover rule-E run, unstandardised d-vectors) vs paper.](@R/main_paper/figures/table1_matched_eer.png)

![Unmatched-condition EER (attacker trained on speech).](@R/main_paper/figures/table1_unmatched_eer.png)

![Figure 1 reproduction: t-SNE of d-vectors of 8 speakers, speech (left) vs sine-F1F2F3 (right).](@R/main_paper/figures/figure1_tsne.png)

**Comparison.** The qualitative findings are reproduced: speech is almost perfectly identifiable; sine-wave speech much
less; identifiability grows with the number of formants (F1F2F3 < F1F2 < single formants); the unmatched condition is
close to chance. Our matched EERs are higher than the paper's (e.g. sine-F1F2F3 12.5–15.1 % vs 7.6–8.1 %) and F2/F3 are
swapped. Part of the gap is due to input scaling: with standardised d-vectors (§13) the same split gives
0.58 % (speech), 9.5 % (sine-F1F2F3) and 21.0 % (sine-F1), much closer to the paper's 1.29 / 8.05 / 15.57 %. The remaining
differences are plausibly due to the speaker encoder (Resemblyzer vs the authors' LibriSpeech+VoxCeleb GE2E), the voicing
detector (pYIN vs Harvest) and the unspecified EER trial definition.

### 11.2 Tables 2 and 3 — depression detection [Reproduced: not reproduced]

{{include:results/main_paper/metrics/tables.md#segment level}}

{{include:results/main_paper/metrics/tables.md#participant (vote) level}}

![Combined network, F1(D) on TEST: this work (segment and participant level) vs paper. The paper's Table 3 reports only speech, sine-F1F2 and sine-F1F2F3.](@R/main_paper/figures/bars_combined_F1_D.png)

![Speaker-embedding DNN, F1(D) on TEST vs paper (the paper's 0.00 for single formants appears as no bar).](@R/main_paper/figures/bars_dnn_F1_D.png)

![FVTC CNN, F1(D) on TEST vs paper (the paper's 0.00 for single formants appears as no bar).](@R/main_paper/figures/bars_cnn_F1_D.png)

![ROC and precision-recall curves of the combined network on TEST segments (probabilities averaged over 5 seeds).](@R/main_paper/figures/roc_pr_combined.png)

![Confusion matrix, combined network on sine-F1F2F3, TEST participants.](@R/main_paper/figures/confusion/sine_F1F2F3_combined_participant.png)

**Comparison with the paper.**

* **Speech.** All three models are far below the paper (combined F1(D) 0.20 vs 0.42; accuracy 0.51 vs 0.70) and *below chance*
  (UAR 0.42–0.48, AUC 0.38–0.46). The differences (−0.14 to −0.22 in F1(D)) are many times the seed std (≤ 0.03).
* **Sine-wave speech.** The paper reports F1(D) = 0 for single formants and recovery for F1F2 / F1F2F3. We obtain F1(D)
  0.21–0.29 for every representation, at UAR ≈ 0.47–0.50 — i.e. our single-formant models are not "silent" but
  equally uninformative. sine-F1F2 and sine-F1F2F3 with the d-vector DNN are the best configurations here
  (segment UAR 0.56 and 0.54, participant UAR 0.58 and 0.57), close in F1(D) to the paper's sine-F1F2F3 (0.30 vs 0.26),
  but still near chance in AUC (0.51–0.55).
* **Pattern.** The paper's ordering speech > sine-F1F2F3 > single formants is *not* reproduced: here speech is the *worst*
  input. The training curves give the explanation that we can verify: speaker-rich inputs are memorised; less speaker
  information leaves less to memorise.
* **Consistency.** The logged 5-seed re-run agrees with the independent 3-seed run made before the takeover to within
  ±0.05 on almost every cell (largest difference 0.05).
* **Internal inconsistency in the paper.** Table 2 reports F1(C) = 0.82 with Acc = 0.58 for the collapsed single-formant
  systems; with "everything control" F1(C) = 0.82 implies ≈ 70 % controls, but then accuracy would be ≈ 0.70, not 0.58.

### 11.3 Table 4 — ASR word error rate [Reproduced]

{{include:results/privacy/tables.md#Table 4}}

![WER of Kaldi ASpIRE (paper and this work) and Whisper-small on speech and sine-wave speech.](@R/privacy/figures/wer.png)

**Comparison.** Table 4 is reproduced closely: Kaldi ASpIRE gives 21.1 % WER on speech (paper 20.9 %) and 98.4–100 % on
sine-wave speech (paper 97.7–99.7 %), with almost only deletions and no insertions, and the same ordering
(F1F2F3 < F1F2 < single formants). The remaining differences are within what the different evaluation units
(1500 complete turns vs 7255 segments) and text normalisation can explain.

<!-- pagebreak -->

## 12. Results: FVTC-CNN validation (supporting paper)

{{include:results/fvtc_cnn/metrics/tables.md#Table 1 analogue}}

{{include:results/fvtc_cnn/metrics/tables.md#Table 2 analogue}}

{{include:results/fvtc_cnn/metrics/tables.md#Extension: same as Table 2}}

{{include:results/fvtc_cnn/metrics/tables.md#Figure 3 analogue}}

{{include:results/fvtc_cnn/metrics/tables.md#Extension: file length}}

![FVTC-CNN, F1(D) mean of 30 runs: paper (dev) vs this work (dev and test).](@R/fvtc_cnn/figures/table2_f1d.png)

![FVTC-CNN, UAR mean of 30 runs: paper (dev) vs this work.](@R/fvtc_cnn/figures/table2_uar.png)

![Effect of the number of delays D (6 runs per point).](@R/fvtc_cnn/figures/dsweep.png)

**Comparison.** Taken at face value, the paper's headline metric reproduces: the mean dev F1(D) of 30 runs is
0.44 / 0.43 / 0.34 / 0.37 (FMT / SCF / MFCC / dMFCC) vs the paper's 0.46 / 0.42 / 0.40 / 0.37, and the best-of-grid dev F1(D)
(0.52–0.63) is in the range of the paper's Table 1 (0.50–0.70). **But this agreement is not evidence that the method works.**
(1) The dev F1(D) of a model that calls everyone depressed is 0.511 (12/35 depressed); about half of the runs select such a
degenerate checkpoint, as F1(D)-based early stopping rewards it. (2) F1(H), accuracy and UAR — which the paper also
reports (UAR 0.60–0.66) — are at chance here (UAR 0.50–0.53 on dev). (3) On the held-out test partition every feature set
is at chance (UAR 0.47–0.50), also when early stopping uses UAR (0.48–0.50, AUC 0.44–0.49). (4) The best-of-grid SCF
configuration (dev F1(D) 0.63, accuracy 80 %, close to the paper's best) drops to F1(D) 0.21 on test: selecting the
maximum of 54 runs on a 35-speaker set fits noise. The D- and T-sweeps show no systematic trend beyond run-to-run
variation (std 0.14–0.23). We therefore cannot confirm that whole-file FVTC carries depression information on DAIC-WOZ
with this implementation. Unspecified details (frame rate, SCF definition, formant tracker, exact class weights,
normalisation in Eq. 1) may matter; the protocol (selection on the evaluation set, single 35-speaker set) makes the
published numbers optimistic.

<!-- pagebreak -->

## 13. Results: SSL embeddings [New]

### 13.1 Downstream classification (consolidated table)

{{include:results/ssl/metrics/tables.md#Representation selected on dev}}

{{include:results/ssl/metrics/tables.md#Consolidated comparison — TEST, segment level}}

{{include:results/ssl/metrics/tables.md#Consolidated comparison — TEST, participant level}}

![TEST UAR per embedding and classifier (segment level), mean ± std over seeds.](@R/ssl/figures/bars_UAR_segment.png)

![TEST UAR per embedding and classifier (participant level).](@R/ssl/figures/bars_UAR_participant.png)

![ROC and PR curves, classifier chosen on dev for each embedding (TEST segments).](@R/ssl/figures/roc_pr_best_per_model.png)

![Layer-wise logistic probe (dev UAR) for every model.](@R/ssl/figures/layer_probe.png)

![Classical classifiers: dev UAR over each hyperparameter grid (the validation-curve counterpart of training curves).](@R/ssl/figures/validation_curves_classical.png)

{{include:results/ssl/metrics/tables.md#Aggregation / normalisation comparison}}

{{include:results/ssl/metrics/tables.md#Fine-tuning}}

{{include:results/ssl/metrics/tables.md#Compute cost of frozen extraction}}

![Extraction time and peak GPU memory.](@R/ssl/figures/compute_cost.png)

**Findings.**

* No embedding gives a reliable depression detector on DAIC-WOZ test speakers. The best configuration, **WavLM layer 10 +
  MLP**, reaches segment UAR 0.550 ± 0.012 (AUC 0.554) and participant UAR 0.569 ± 0.017 / F1(D) 0.389 — the highest
  AUC at both levels and better than every main-paper model, but still a weak signal (47 test participants: ±0.13 binomial uncertainty on participant accuracy).
* Ranking by the classifier chosen on dev (test segment UAR): WavLM 0.543 > Whisper 0.536 > HuBERT 0.532 > XLSR 0.516 >
  Parakeet 0.509 > wav2vec 2.0 0.485 > GE2E d-vector 0.428–0.467 (all four classifiers). WavLM, which is trained with denoising/speaker-mixture data and
  is the strongest SUPERB model for paralinguistics, is consistently on top; the GE2E speaker embedding (designed to be
  *only* speaker information) is consistently below chance.
* Selected layers are mostly upper-middle layers (layer 10 of 12 for HuBERT, WavLM and Whisper; 22–23 of 24 for Parakeet and
  XLSR; the last layer for wav2vec 2.0); averaging all layers is
  always worse (dev UAR 0.40–0.46 vs 0.47–0.57). Mean pooling beats mean+std except for Whisper; L2 before
  z-scoring makes no difference.
* Dev selection is noisy: dev UARs of 0.55–0.58 often become 0.48–0.50 on test (e.g. HuBERT LR, Parakeet LR).
* **Fine-tuning** WavLM end-to-end is worse than the frozen model (test UAR 0.44 vs 0.55): it memorises the training speakers
  within one epoch (training accuracy 0.93 after epoch 1, 0.999 after epoch 4).

### 13.2 Embedding geometry and similarity

![Projections of WavLM embeddings: participant means coloured by label (top) and segments of 8 speakers (bottom).](@R/ssl/figures/embedding_analysis/projections_wavlm.png)

![Projections of Parakeet embeddings.](@R/ssl/figures/embedding_analysis/projections_parakeet.png)

![Projections of GE2E d-vectors.](@R/ssl/figures/embedding_analysis/projections_ge2e.png)

![Cosine similarity within/between speakers (segments) and within/between classes (participant means).](@R/ssl/figures/embedding_analysis/cosine_similarity_summary.png)

![Linear CKA between the embedding spaces.](@R/ssl/figures/embedding_analysis/cka_matrix.png)

{{include:results/ssl/metrics/embedding_table.md}}

In every space, speaker structure is far stronger than depression structure: the mean cosine similarity of two segments of
the same speaker is 0.09–0.59, against ≈ 0 for different speakers, and the speaker silhouette is clearly positive for GE2E
(0.50), wav2vec 2.0 (0.23), HuBERT, WavLM and Whisper (0.09–0.10) — XLSR and Parakeet (upper layers of the two largest models)
are the exception, with a speaker silhouette ≈ 0. Depressed and control participants, by contrast, are fully intermixed in
every space (silhouette by label 0.00; intra- and inter-class cosine both 0.00–0.03). The SSL spaces are strongly
anisotropic (mean raw cosine 0.74–0.99) and low-dimensional (51–293 PCA components for 90 % variance), so standardisation
before classification matters.

### 13.3 Gender confound

{{include:results/ssl/metrics/tables.md#Gender confound}}

![TEST UAR for women and men separately.](@R/ssl/figures/gender_uar.png)

All embeddings encode gender almost perfectly (probe accuracy 0.93–0.99; Parakeet 0.81). In the training partition women
are more often depressed than men (segment-weighted 38 % vs 24 %), in the test partition not (27 % vs 25 %). Every model
performs better on women than on men, and on men *below* chance for every model (UAR 0.41–0.46): part of what is learned is a
gender-correlated direction that does not transfer. Per-gender standardisation helps the three base SSL models slightly
(+0.01 to +0.02) but is not a remedy.

## 14. Results: embedding fusion [New]

{{include:results/ssl/metrics/tables.md#Single models (LR on PCA-64)}}

{{include:results/ssl/metrics/tables.md#All-model fusion and decision-level fusion}}

![Pairwise feature fusion (PCA-64 per model + LR); diagonal = single model.](@R/fusion/figures/pairwise_uar.png)

![Individual embeddings vs fused representations (TEST segment UAR).](@R/fusion/figures/individual_vs_fused.png)

Fusion does not help: all pairwise and all-model feature-level fusions are within 0.47–0.54 test UAR (best: raw concatenation of
WavLM + Whisper, 0.536; the PCA-64 pairs shown above reach at most 0.514), below the best single model (WavLM + MLP, 0.550); decision-level fusion (0.52–0.53 segment, up to 0.59 participant UAR with majority vote) is comparable to the better
single models but not better than WavLM + MLP. The configuration with the best dev UAR is not the best on test. With
weak and speaker-confounded single-model signals, concatenating more speaker information adds more to memorise rather than
complementary depression cues.

## 15. Results: follow-up stages — Harvest voicing, dev-tuned training and speaker-invariant training [New]

Stages 1–2b (2026-11-25/26) move the pipeline closer to the paper where the paper is specific, and replace the fixed training
protocol of §11 by a search on the development set; Stage 3 (2026-11-26/27) tests the diagnosis that emerged — speaker
memorisation — by training speaker-invariant models. The test set was evaluated once per final model; paper values were never used
for any choice. Details: `results/harvest/STAGE1_RESULTS.md`, `results/stage2_depression/STAGE2_RESULTS.md`,
`STAGE2_INTERPRETATION.md`, `results/stage2_uar_selection/STAGE2B_RESULTS.md` and
`results/stage3_speaker_invariant/STAGE3_RESULTS.md` / `STAGE3_INTERPRETATION.md`.

### 15.1 Stage 1 — Harvest voicing and validation-tuned speaker identification

The paper's sine-wave synthesis uses Harvest for voicing; §11 used pYIN (§8.2). Harvest was added as a second pipeline. While doing so we
found that the original pYIN voicing is offset by 2 frames (25 ms) from the Praat formant-frame centres (kept in the baseline for
reproducibility); the Harvest path is aligned, so "Harvest − pYIN" combines the detector change and this alignment fix. A tuned
speaker-ID protocol (standardisation, hyper-parameters chosen on an inner validation split of the training segments, 5 DNN seeds)
was run for both voicings.

{{include:results/harvest/STAGE1_RESULTS.md#Aggregates}}

Harvest lowers the matched EER of every sine-wave representation slightly (mean −0.89 pp with tuning, 10 of 10 cells), i.e.
sine-wave speech built with Harvest leaks marginally *more* speaker identity; unmatched EER is unchanged. Tuning lowers matched
EER by about 4.2–4.3 pp: e.g. sine-F1F2F3 LR EER 8.46 % (pYIN) and 7.65 % (Harvest) against 8.05 % in the paper.

### 15.2 Stage 2 — depression detection with a development-set search

For each voicing pipeline, representation and model (36 cells) the learning rate {1e-4, 3e-5, 1e-5} and class weighting {off, on}
were searched on dev with seeds 42/43 (432 runs); the configuration with the highest mean segment-level dev F1(D) — the paper's
headline metric, fixed before the search — was then trained with seeds 42–46 and evaluated once on test (180 test evaluations).
All 540 run files were verified independently (metrics re-computed from saved predictions, labels checked against the official
AVEC 2017 files): 0 errors.

{{include:results/stage2_depression/STAGE2_RESULTS.md#Against the existing pYIN baseline}}

{{include:results/stage2_depression/STAGE2_RESULTS.md#Direct comparison: Harvest − pYIN}}

![Test F1(D) and UAR per cell, pYIN vs Harvest (Stage 2, 5 seeds).](@R/stage2_depression/figures/pyin_vs_harvest_segment.png)

* **The selection metric rewards "predict depressed".** All 36 selected configurations use class weights and 32 of 36 the smallest
  learning rate. Labelling every dev segment depressed gives dev F1(D) 0.579, more than any selected configuration (0.507–0.550).
* **Many final models are degenerate.** 87 of 180 final runs are checkpointed at epoch 1 and 50 of 180 label every test segment
  depressed. Test F1(D) rose compared with §11 (e.g. speech DNN 0.178 → 0.365) only because more segments are labelled depressed:
  UAR stays at chance (cell means 0.449–0.512 segment, 0.444–0.529 participant) and every cell is below the always-depressed
  F1(D) (0.412 segment, 0.459 participant). The 123 non-degenerate runs average a segment UAR of 0.487.
* **Harvest vs pYIN makes no difference** to depression detection (mean Δ segment UAR −0.001, participant UAR +0.001).
* **Conclusion:** the depression results of Tables 2–3 remain unreproduced under a dev-tuned protocol; the dominant problems
  (speaker memorisation, no transferable depression signal, small dev/test sets) are not solved by tuning or by the voicing method.

### 15.3 Stage 2b — re-selection by development-set UAR

Because F1(D) selection favoured degenerate models, the same 432 search runs were re-ranked by mean dev UAR (ties: dev macro-F1);
22 of 36 cells changed configuration and their missing seeds were trained (66 runs); checkpoints are still the best-dev-F1(D) epoch
of each run. Details: `results/stage2_uar_selection/STAGE2B_RESULTS.md` and `STAGE2B_INTERPRETATION.md`.

![Test UAR per cell under F1(D) selection (Stage 2) and UAR selection (Stage 2b), pYIN pipeline.](@R/stage2_uar_selection/figures/uar_vs_f1d_selection_pyin_segment.png)

{{include:results/stage2_uar_selection/STAGE2B_RESULTS.md#C. Summary}}

UAR selection halves the number of epoch-1 checkpoints (87 → 47) and reduces all-depressed models (50 → 32 of 180), and F1(D)
drops accordingly (mean −0.032 segment), but test UAR does not change. Even the best configuration of any cell reaches only
dev UAR 0.483–0.530, so no selection rule can recover a signal that the search did not find.

### 15.4 Stage 3 — speaker-invariant training

Speaker memorisation is the main failure mode, so Stage 3 tests whether removing speaker information helps. One protocol for
three arms (pYIN features; checkpoint = best dev segment UAR among epochs ≥ 20; class weights; lr {1e-4, 1e-5}; seeds 42/43 for
the search, 42–46 final; test once per final run): **base** (no invariance — the control), **psn** (each participant's
d-vectors and FVTC z-scored with that participant's own statistics, all splits, no labels) and **adv** (a 106-way training-speaker
classifier on the last hidden layer through a gradient-reversal layer, λ ∈ {0.3, 1.0} warmed up over 20 epochs). 288 search +
162 new final runs, verified (450 runs, 0 errors). Details: `results/stage3_speaker_invariant/STAGE3_RESULTS.md`,
`STAGE3_INTERPRETATION.md` and `experiments/stage3/README.md`.

| Arm | Test UAR, segment (mean of 18 cells) | Δ vs base (cells better; Wilcoxon p) | Test UAR, participant | Dev speaker probe (chance 0.029) |
|---|---:|---|---:|---:|
| base — no invariance | 0.485 (0.420–0.542) | – | 0.483 | 0.226 |
| psn — per-speaker normalisation | 0.496 (0.482–0.515) | +0.011 (8/18; p = 0.55) | 0.506 | 0.052 |
| adv — adversarial speaker loss | 0.500 (0.449–0.537) | +0.014 (11/18; p = 0.15) | 0.497 | 0.224 |

![Test UAR per cell and arm (segment level, 5 seeds).](@R/stage3_speaker_invariant/figures/test_uar_by_arm_segment.png)

* **Still chance.** No arm is significantly better than the control, and every arm averages ≈ 0.5.
* **Below-chance cells move to chance.** All of the average gain comes from 5 base cells that are systematically below chance
  (speech DNN / CNN / combined, sine-F3 DNN / CNN: 0.420–0.451); with psn or adv they average 0.490 / 0.493, while the other
  13 cells change by −0.006 / −0.002. Removing the speaker shortcut removes its anti-signal; no depression signal replaces it.
* **psn removes speaker identity, adv does not.** A logistic-regression probe identifies the 35 unseen dev speakers from the
  learned representation with 0.226 accuracy (base), 0.052 (psn) and 0.224 (adv). The adversary keeps the training-speaker
  classifier near chance (0.040 vs 0.009) but the representation still separates new speakers.
* psn also removes any speaker-constant depression cue, so it only tests within-speaker variation. Accordingly, the psn models
  rarely call a participant depressed: participant F1(D) falls from 0.248 (base) to 0.123 (Wilcoxon p < 0.001) while UAR stays ≈ 0.5.
* **Less speaker information does not mean better depression detection.** Over all 270 final runs, dev speaker-probe accuracy
  and test segment UAR are essentially uncorrelated (r = −0.18); the psn runs cluster at probe ≈ chance and UAR ≈ 0.5.
* **The UAR checkpoint rule with a minimum epoch removes degenerate models.** 0 (base), 0 (psn) and 1 (adv) of 90 runs label every
  test segment depressed (Stage 2b: 32 of 180); all checkpoints are at epoch ≥ 20.
* **Dev is again a poor guide:** the adversarial arm has the highest selected dev UAR (0.500–0.554) and the same test UAR as the others.

![Speaker information left in each final model (dev probe accuracy, chance 1/35) against its test UAR.](@R/stage3_speaker_invariant/figures/probe_vs_test_uar.png)

{{include:results/stage3_speaker_invariant/STAGE3_RESULTS.md#B. Test — Segment}}

**Conclusion of Stage 3.** Removing speaker information — by normalisation (which succeeds) or adversarially (which succeeds only
on the training speakers) — does not reveal a depression signal in d-vectors or FVTC features of any representation. Speaker
memorisation explains the *below-chance* failures; it does not explain the absence of above-chance detection. The features
appear to carry little speaker-independent depression information at the segment level on this split. Limitations: one split
(dev 35 / test 47 participants), two search seeds, psn is transductive, the adversary has no no-reversal reference and only one
size and two λ values, and the psn + adv combination was not run.
