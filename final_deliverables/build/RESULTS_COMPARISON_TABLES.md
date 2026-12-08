<!-- title: Results Tables — Published vs Reproduced, and All Models -->
DAIC-WOZ depression detection project · tables only · generated from the result files by `final_deliverables/build/build_tables.py` · November 2026

> **Legend.** **[Paper]** = number published by Dumpala et al. (SMM 2021, base paper) or Huang et al. (ICASSP 2020, supporting paper). **Ours** = our re-implementation of the same experiment. **[New]** = experiments that are in neither paper. All our numbers are on the official AVEC 2017 **test** partition (47 speakers) unless marked *dev*; depression numbers are means over 5 seeds where models are trained with seeds. Chance: UAR = 0.50; "all control" test accuracy = 0.74 (segments) / 0.70 (participants); "all depressed" test F1(D) = 0.41 (segments) / 0.46 (participants). ✓ = reproduced, ≈ = close / partly, ✗ = not reproduced.

<!-- toc -->

<!-- pagebreak -->

## Part 1 — Base paper (Dumpala et al., SMM 2021): published vs reproduced

### Table 0. Data and segmentation

| Item | [Paper] | Ours | Verdict |
|---|---|---|---|
| Corpus / partitions | DAIC-WOZ, AVEC 107 / 35 / 47 | DAIC-WOZ, AVEC 107 / 35 / 47 | ✓ |
| Label | PHQ-8 ≥ 10 | official PHQ8_Binary (train 30 / dev 12 / test 14 depressed) | ✓ |
| Segments total (train / dev / test) | 13 386 (7255 / 2548 / 3583) | 13 364 (6845 / 2780 / 3739) | ≈ (rule not fully specified) |

### Table 1. Speaker identification EER (%) — lower = more identifiable

Ours (raw) = d-vectors as in the paper, untuned; Ours (tuned) = standardised inputs and hyper-parameters chosen on an inner validation split (Stage 1), with pYIN or Harvest voicing (the paper uses Harvest).

| Condition | Input | [Paper] LR / DNN | Ours raw, pYIN LR / DNN | Ours tuned, pYIN LR / DNN | Ours tuned, Harvest LR / DNN |
|---|---|---|---|---|---|
| matched | speech | 1.29 / 0.97 | 2.72 / 1.14 | 0.43 / 0.72 | 0.43 / 0.72 |
| matched | sine-F1 | 15.57 / 15.01 | 23.96 / 22.65 | 18.05 / 17.30 | 17.39 / 16.25 |
| matched | sine-F2 | 21.02 / 20.72 | 33.49 / 35.96 | 32.04 / 31.42 | 31.19 / 30.65 |
| matched | sine-F3 | 24.76 / 24.29 | 25.65 / 26.02 | 23.58 / 22.07 | 22.77 / 21.12 |
| matched | sine-F1F2 | 12.42 / 11.98 | 19.57 / 17.09 | 13.62 / 13.30 | 12.22 / 12.44 |
| matched | sine-F1F2F3 | 8.05 / 7.61 | 15.13 / 12.48 | 8.46 / 9.09 | 7.65 / 8.33 |
| unmatched | sine-F1 | 46.26 / 46.03 | 43.27 / 44.44 | 46.75 / 46.09 | 47.37 / 46.21 |
| unmatched | sine-F2 | 47.09 / 46.94 | 47.00 / 50.08 | 49.48 / 50.51 | 49.79 / 50.41 |
| unmatched | sine-F3 | 49.15 / 48.98 | 46.93 / 48.05 | 49.39 / 49.62 | 48.95 / 49.47 |
| unmatched | sine-F1F2 | 43.25 / 43.09 | 36.81 / 40.00 | 41.71 / 40.72 | 41.42 / 40.94 |
| unmatched | sine-F1F2F3 | 40.38 / 40.15 | 31.64 / 38.42 | 35.85 / 36.35 | 35.52 / 36.81 |

Verdict: ✓ qualitatively (speech ≪ sine-wave; more formants → more identifiable; unmatched ≈ chance). Tuned values are close to the paper for most cells; sine-F2 / sine-F3 ordering differs.

### Figure 1. t-SNE of speaker embeddings

| [Paper] | Ours | Verdict |
|---|---|---|
| speech: separated speaker clusters; sine-F1F2F3: overlapping | same pattern (results/main_paper/figures/figure1_tsne.png) | ✓ |

### Table 2. Depression detection — speaker-embedding DNN and FVTC CNN

Ours = 5 seeds (42–46), epoch chosen on dev, test once. The paper does not say whether its numbers are per segment or per participant, so both are shown.

| Model | Input | [Paper] F1(D) / F1(C) / Acc | Ours segment F1(D) / F1(C) / Acc | Ours seg. UAR | Ours participant F1(D) / F1(C) / Acc | Ours part. UAR |
|---|---|---|---|---|---|---|
| Spk-Emb DNN | speech | 0.32 / 0.74 / 0.63 | 0.18 / 0.67 / 0.54 | 0.43 | 0.17 / 0.70 / 0.56 | 0.45 |
| Spk-Emb DNN | sine-F1 | 0.00 / 0.82 / 0.58 | 0.26 / 0.73 / 0.61 | 0.50 | 0.21 / 0.81 / 0.69 | 0.54 |
| Spk-Emb DNN | sine-F2 | 0.00 / 0.82 / 0.58 | 0.27 / 0.72 / 0.60 | 0.50 | 0.12 / 0.82 / 0.70 | 0.52 |
| Spk-Emb DNN | sine-F3 | 0.00 / 0.82 / 0.58 | 0.21 / 0.73 / 0.60 | 0.47 | 0.17 / 0.80 / 0.68 | 0.51 |
| Spk-Emb DNN | sine-F1F2 | 0.12 / 0.73 / 0.57 | 0.33 / 0.80 / 0.69 | 0.56 | 0.32 / 0.83 / 0.73 | 0.58 |
| Spk-Emb DNN | sine-F1F2F3 | 0.26 / 0.73 / 0.60 | 0.30 / 0.78 / 0.66 | 0.54 | 0.31 / 0.81 / 0.70 | 0.57 |
| FVTC CNN | speech | 0.41 / 0.78 / 0.68 | 0.27 / 0.68 / 0.56 | 0.48 | 0.15 / 0.78 / 0.66 | 0.50 |
| FVTC CNN | sine-F1 | 0.00 / 0.82 / 0.58 | 0.27 / 0.71 / 0.58 | 0.49 | 0.00 / 0.82 / 0.69 | 0.49 |
| FVTC CNN | sine-F2 | 0.00 / 0.82 / 0.58 | 0.28 / 0.71 / 0.59 | 0.50 | 0.15 / 0.82 / 0.71 | 0.53 |
| FVTC CNN | sine-F3 | 0.00 / 0.82 / 0.58 | 0.26 / 0.70 / 0.58 | 0.48 | 0.17 / 0.79 / 0.67 | 0.51 |
| FVTC CNN | sine-F1F2 | 0.32 / 0.74 / 0.62 | 0.30 / 0.71 / 0.59 | 0.51 | 0.13 / 0.83 / 0.71 | 0.53 |
| FVTC CNN | sine-F1F2F3 | 0.38 / 0.75 / 0.65 | 0.29 / 0.68 / 0.56 | 0.49 | 0.10 / 0.82 / 0.69 | 0.51 |

### Table 3. Depression detection — combined network

| Model | Input | [Paper] F1(D) / F1(C) / Acc | Ours segment F1(D) / F1(C) / Acc | Ours seg. UAR | Ours participant F1(D) / F1(C) / Acc | Ours part. UAR |
|---|---|---|---|---|---|---|
| Combined | speech | 0.42 / 0.80 / 0.70 | 0.20 / 0.64 / 0.51 | 0.42 | 0.28 / 0.71 / 0.59 | 0.50 |
| Combined | sine-F1 | not reported | 0.28 / 0.72 / 0.60 | 0.50 | 0.09 / 0.80 / 0.67 | 0.50 |
| Combined | sine-F2 | not reported | 0.29 / 0.69 / 0.57 | 0.50 | 0.16 / 0.81 / 0.69 | 0.52 |
| Combined | sine-F3 | not reported | 0.25 / 0.69 / 0.57 | 0.47 | 0.23 / 0.77 / 0.65 | 0.52 |
| Combined | sine-F1F2 | 0.33 / 0.75 / 0.63 | 0.31 / 0.75 / 0.63 | 0.53 | 0.29 / 0.78 / 0.67 | 0.54 |
| Combined | sine-F1F2F3 | 0.39 / 0.77 / 0.67 | 0.28 / 0.76 / 0.64 | 0.52 | 0.22 / 0.78 / 0.66 | 0.52 |

Verdict: ✗ not reproduced — every configuration is at or below chance (UAR ≈ 0.42–0.58) and below the all-control accuracy; the paper's ordering speech > sine-F1F2F3 > single formants is not found.

### Table 4. ASR word error rate (%) — Kaldi ASpIRE

| Input | [Paper] WER / Sub / Ins / Del | Ours Kaldi ASpIRE WER / Sub / Ins / Del | [New] Whisper-small WER |
|---|---|---|---|
| speech | 20.87 / 8.38 / 2.02 / 10.47 | 21.09 / 9.14 / 3.09 / 8.86 | 11.93 |
| sine-F1 | 99.06 / 6.59 / 0.00 / 92.47 | 99.91 / 0.73 / 0.00 / 99.17 | 98.86 |
| sine-F2 | 99.63 / 6.62 / 0.00 / 93.01 | 99.94 / 0.69 / 0.00 / 99.25 | 99.48 |
| sine-F3 | 99.69 / 6.63 / 0.00 / 93.06 | 100.00 / 0.00 / 0.00 / 100.00 | 100.12 |
| sine-F1F2 | 98.44 / 6.51 / 0.00 / 91.93 | 98.79 / 4.10 / 0.01 / 94.68 | 103.04 |
| sine-F1F2F3 | 97.66 / 6.57 / 0.00 / 91.08 | 98.35 / 4.14 / 0.00 / 94.21 | 88.48 |

Verdict: ✓ reproduced (ours on 1500 complete training turns instead of the 7255 training segments). Whisper partly transcribes sine-F1F2F3.

<!-- pagebreak -->

## Part 2 — Supporting paper (Huang et al., ICASSP 2020): published vs reproduced

Whole-interview FVTC matrices; trained on train, epoch chosen on dev F1(D) as in the paper. The paper reports dev only; we add test.

### Huang Table 1. Best configuration of the lr × dropout grid

| Features | paper dev F1(D) / Acc | best dev F1(D) | its Acc | lr | dropout | same config: test F1(D) / Acc | grid mean dev F1(D) |
|---|---|---|---|---|---|---|---|
| Formants | 0.615 / 85.7% | 0.522 | 37.1% | 0.001 | 0.2 | 0.467 / 31.9% | 0.368 |
| SCF | 0.500 / 82.9% | 0.632 | 80.0% | 0.001 | 0.2 | 0.214 / 53.2% | 0.438 |
| MFCCs | 0.700 / 82.9% | 0.550 | 48.6% | 1e-05 | 0.2 | 0.417 / 40.4% | 0.400 |
| delta MFCCs | 0.588 / 80.0% | 0.522 | 37.1% | 0.001 | 0.2 | 0.475 / 34.0% | 0.363 |

Chance-level F1(D) on dev (predict all depressed): 0.511 for 12/35 depressed; Huang quote 0.286 (F1 of a random 50/50 guesser with prevalence 12/35 ≈ 0.41). Selecting the maximum over 54 runs on the 35-speaker dev set is strongly optimistic.

### Huang Table 2. Mean of 30 runs (lr 3e-5, dropout 0.4, D = 100)

| Features | [Paper] dev F1(D) / F1(H) / Acc % / UAR | Ours dev F1(D) / F1(C) / Acc % / UAR | Ours test F1(D) / F1(C) / Acc % / UAR | [New] test UAR, UAR early stopping |
|---|---|---|---|---|
| Formants | 0.46 / 0.82 / 73.5 / 0.656 | 0.44 / 0.25 / 41.0 / 0.496 | 0.40 / 0.23 / 37.5 / 0.493 | 0.495 |
| SCF | 0.42 / 0.78 / 69.6 / 0.646 | 0.43 / 0.36 / 47.5 / 0.527 | 0.32 / 0.32 / 40.7 / 0.472 | 0.481 |
| MFCC | 0.40 / 0.84 / 74.8 / 0.633 | 0.34 / 0.45 / 50.6 / 0.522 | 0.28 / 0.45 / 48.4 / 0.499 | 0.497 |
| ΔMFCC | 0.37 / 0.77 / 75.2 / 0.595 | 0.37 / 0.43 / 49.8 / 0.516 | 0.28 / 0.41 / 46.0 / 0.479 | 0.497 |

Verdict: dev F1(D) ≈ reproduced as a number, but an "all depressed" model already scores 0.511 on dev; F1(H), accuracy and UAR are not reproduced (≈ chance on dev and test). ✗ for the method.

## Part 3 — Reproduction summary

| Published result | Status | Main reason |
|---|---|---|
| Sine-wave synthesis (5 variants) | ✓ implemented | pYIN baseline; Harvest added |
| Table 1 speaker EER | ✓ qualitative, ≈ quantitative after tuning | different GE2E model; input scaling; voicing |
| Figure 1 t-SNE | ✓ | – |
| Tables 2–3 depression | ✗ | all models at chance (best segment UAR 0.56); speaker memorisation |
| Table 4 Kaldi WER | ✓ | – |
| Huang Table 1–2 (dev F1(D)) | ≈ number only | degenerate all-depressed checkpoints; UAR at chance |
| Huang UAR / F1(H) / accuracy | ✗ | no transferable signal on DAIC-WOZ in our implementation |

<!-- pagebreak -->

## Part 4 — All models: test results

Every model trained in the project, test partition. Seg. = 5-s segment level, Part. = participant level (majority vote unless noted). Values are means over seeds where several seeds were run.

### 4.1 Base-paper models, fixed protocol (5 seeds)

| Model | Input | Seg. UAR | Seg. F1(D) | Seg. Acc | Seg. AUC | Part. UAR | Part. F1(D) |
|---|---|---|---|---|---|---|---|
| Spk-Emb DNN | speech | 0.428 | 0.18 | 0.54 | 0.39 | 0.449 | 0.17 |
| Spk-Emb DNN | sine-F1 | 0.497 | 0.26 | 0.61 | 0.50 | 0.535 | 0.21 |
| Spk-Emb DNN | sine-F2 | 0.497 | 0.27 | 0.60 | 0.49 | 0.518 | 0.12 |
| Spk-Emb DNN | sine-F3 | 0.471 | 0.21 | 0.60 | 0.44 | 0.515 | 0.17 |
| Spk-Emb DNN | sine-F1F2 | 0.559 | 0.33 | 0.69 | 0.55 | 0.583 | 0.32 |
| Spk-Emb DNN | sine-F1F2F3 | 0.536 | 0.30 | 0.66 | 0.51 | 0.566 | 0.31 |
| FVTC CNN | speech | 0.480 | 0.27 | 0.56 | 0.46 | 0.503 | 0.15 |
| FVTC CNN | sine-F1 | 0.489 | 0.27 | 0.58 | 0.47 | 0.494 | 0.00 |
| FVTC CNN | sine-F2 | 0.499 | 0.28 | 0.59 | 0.49 | 0.528 | 0.15 |
| FVTC CNN | sine-F3 | 0.481 | 0.26 | 0.58 | 0.47 | 0.512 | 0.17 |
| FVTC CNN | sine-F1F2 | 0.511 | 0.30 | 0.59 | 0.51 | 0.531 | 0.13 |
| FVTC CNN | sine-F1F2F3 | 0.492 | 0.29 | 0.56 | 0.48 | 0.510 | 0.10 |
| Combined | speech | 0.422 | 0.20 | 0.51 | 0.38 | 0.500 | 0.28 |
| Combined | sine-F1 | 0.504 | 0.28 | 0.60 | 0.50 | 0.495 | 0.09 |
| Combined | sine-F2 | 0.497 | 0.29 | 0.57 | 0.49 | 0.523 | 0.16 |
| Combined | sine-F3 | 0.474 | 0.25 | 0.57 | 0.46 | 0.517 | 0.23 |
| Combined | sine-F1F2 | 0.531 | 0.31 | 0.63 | 0.52 | 0.545 | 0.29 |
| Combined | sine-F1F2F3 | 0.521 | 0.28 | 0.64 | 0.48 | 0.518 | 0.22 |

### 4.2 Stages 2 / 2b — dev-tuned training (lr × class weights), pYIN and Harvest voicing (5 seeds)

Stage 2 selects the configuration by dev F1(D) (the paper's metric); Stage 2b re-selects it by dev UAR. Segment UAR / F1(D).

| Model | Input | Stage 2 pYIN | Stage 2 Harvest | Stage 2b pYIN | Stage 2b Harvest |
|---|---|---|---|---|---|
| Spk-Emb DNN | speech | 0.484 / 0.37 | 0.484 / 0.37 | 0.484 / 0.37 | 0.484 / 0.37 |
| Spk-Emb DNN | sine-F1 | 0.502 / 0.38 | 0.506 / 0.39 | 0.511 / 0.19 | 0.519 / 0.22 |
| Spk-Emb DNN | sine-F2 | 0.501 / 0.40 | 0.498 / 0.39 | 0.502 / 0.39 | 0.493 / 0.37 |
| Spk-Emb DNN | sine-F3 | 0.475 / 0.37 | 0.467 / 0.36 | 0.470 / 0.12 | 0.467 / 0.36 |
| Spk-Emb DNN | sine-F1F2 | 0.510 / 0.39 | 0.509 / 0.39 | 0.510 / 0.39 | 0.509 / 0.39 |
| Spk-Emb DNN | sine-F1F2F3 | 0.493 / 0.38 | 0.495 / 0.38 | 0.493 / 0.38 | 0.486 / 0.33 |
| FVTC CNN | speech | 0.476 / 0.36 | 0.481 / 0.35 | 0.476 / 0.36 | 0.481 / 0.35 |
| FVTC CNN | sine-F1 | 0.495 / 0.37 | 0.501 / 0.37 | 0.495 / 0.37 | 0.489 / 0.35 |
| FVTC CNN | sine-F2 | 0.507 / 0.38 | 0.500 / 0.37 | 0.507 / 0.38 | 0.502 / 0.36 |
| FVTC CNN | sine-F3 | 0.474 / 0.34 | 0.482 / 0.35 | 0.474 / 0.34 | 0.484 / 0.34 |
| FVTC CNN | sine-F1F2 | 0.512 / 0.38 | 0.510 / 0.38 | 0.511 / 0.24 | 0.508 / 0.31 |
| FVTC CNN | sine-F1F2F3 | 0.487 / 0.36 | 0.492 / 0.36 | 0.490 / 0.37 | 0.467 / 0.33 |
| Combined | speech | 0.470 / 0.34 | 0.471 / 0.34 | 0.465 / 0.31 | 0.469 / 0.31 |
| Combined | sine-F1 | 0.507 / 0.36 | 0.509 / 0.37 | 0.509 / 0.35 | 0.519 / 0.29 |
| Combined | sine-F2 | 0.502 / 0.37 | 0.500 / 0.36 | 0.502 / 0.37 | 0.498 / 0.36 |
| Combined | sine-F3 | 0.460 / 0.34 | 0.449 / 0.32 | 0.460 / 0.34 | 0.449 / 0.32 |
| Combined | sine-F1F2 | 0.512 / 0.37 | 0.506 / 0.37 | 0.522 / 0.36 | 0.518 / 0.35 |
| Combined | sine-F1F2F3 | 0.484 / 0.36 | 0.480 / 0.35 | 0.477 / 0.34 | 0.480 / 0.33 |

### 4.3 Stage 3 — speaker-invariant training (5 seeds)

base = no invariance (control), psn = per-speaker normalisation, adv = adversarial speaker loss. Segment UAR / participant UAR; last column = dev speaker-probe accuracy of the learned representation (chance 0.029) for base / psn / adv.

| Model | Input | base | psn | adv | speaker probe |
|---|---|---|---|---|---|
| Spk-Emb DNN | speech | 0.420 / 0.524 | 0.500 / 0.520 | 0.481 / 0.494 | 0.48 / 0.06 / 0.84 |
| Spk-Emb DNN | sine-F1 | 0.505 / 0.470 | 0.498 / 0.492 | 0.517 / 0.479 | 0.25 / 0.05 / 0.22 |
| Spk-Emb DNN | sine-F2 | 0.507 / 0.444 | 0.497 / 0.510 | 0.502 / 0.478 | 0.15 / 0.03 / 0.13 |
| Spk-Emb DNN | sine-F3 | 0.433 / 0.422 | 0.482 / 0.490 | 0.518 / 0.517 | 0.23 / 0.04 / 0.14 |
| Spk-Emb DNN | sine-F1F2 | 0.542 / 0.476 | 0.515 / 0.512 | 0.520 / 0.513 | 0.35 / 0.06 / 0.31 |
| Spk-Emb DNN | sine-F1F2F3 | 0.490 / 0.424 | 0.487 / 0.495 | 0.449 / 0.422 | 0.43 / 0.05 / 0.38 |
| FVTC CNN | speech | 0.451 / 0.500 | 0.483 / 0.478 | 0.469 / 0.484 | 0.13 / 0.05 / 0.12 |
| FVTC CNN | sine-F1 | 0.490 / 0.492 | 0.490 / 0.499 | 0.492 / 0.497 | 0.07 / 0.08 / 0.07 |
| FVTC CNN | sine-F2 | 0.512 / 0.515 | 0.503 / 0.530 | 0.496 / 0.522 | 0.10 / 0.06 / 0.08 |
| FVTC CNN | sine-F3 | 0.448 / 0.424 | 0.484 / 0.489 | 0.496 / 0.534 | 0.10 / 0.06 / 0.09 |
| FVTC CNN | sine-F1F2 | 0.516 / 0.529 | 0.505 / 0.517 | 0.516 / 0.532 | 0.08 / 0.07 / 0.07 |
| FVTC CNN | sine-F1F2F3 | 0.491 / 0.527 | 0.497 / 0.515 | 0.488 / 0.481 | 0.07 / 0.05 / 0.10 |
| Combined | speech | 0.428 / 0.516 | 0.499 / 0.526 | 0.502 / 0.500 | 0.42 / 0.06 / 0.50 |
| Combined | sine-F1 | 0.507 / 0.459 | 0.499 / 0.515 | 0.514 / 0.471 | 0.24 / 0.04 / 0.22 |
| Combined | sine-F2 | 0.496 / 0.523 | 0.496 / 0.499 | 0.503 / 0.473 | 0.12 / 0.04 / 0.14 |
| Combined | sine-F3 | 0.480 / 0.510 | 0.486 / 0.490 | 0.471 / 0.492 | 0.19 / 0.04 / 0.14 |
| Combined | sine-F1F2 | 0.534 / 0.502 | 0.506 / 0.513 | 0.537 / 0.528 | 0.30 / 0.06 / 0.24 |
| Combined | sine-F1F2F3 | 0.486 / 0.430 | 0.498 / 0.521 | 0.529 / 0.526 | 0.37 / 0.04 / 0.23 |

### 4.4 FVTC-CNN on whole interviews (Huang setting, 30 runs)

| Features | Selection | Dev UAR | Test UAR | Test F1(D) | Test AUC |
|---|---|---|---|---|---|
| Formants | F1(D) early stopping (paper) | 0.496 | 0.493 | 0.40 | 0.50 |
| Formants | UAR early stopping [New] | 0.520 | 0.495 | 0.29 | 0.49 |
| SCF | F1(D) early stopping (paper) | 0.527 | 0.472 | 0.32 | 0.45 |
| SCF | UAR early stopping [New] | 0.547 | 0.481 | 0.25 | 0.45 |
| MFCC | F1(D) early stopping (paper) | 0.522 | 0.499 | 0.28 | 0.46 |
| MFCC | UAR early stopping [New] | 0.535 | 0.497 | 0.22 | 0.45 |
| ΔMFCC | F1(D) early stopping (paper) | 0.516 | 0.479 | 0.28 | 0.44 |
| ΔMFCC | UAR early stopping [New] | 0.539 | 0.497 | 0.23 | 0.44 |

<!-- pagebreak -->

### 4.5 Frozen SSL / speaker embeddings + classifiers [New]

Layer and aggregation chosen on dev; LR / SVM one run, RF / MLP 5 seeds. ★ = classifier chosen on dev for that embedding.

**Input: natural speech**

| Embedding | Layer | Classifier | Dev UAR | Test seg. UAR | Test seg. F1(D) | Test seg. AUC | Test part. UAR |
|---|---|---|---|---|---|---|---|
| GE2E d-vector | 0 | LR ★ | 0.494 | 0.437 | 0.28 | 0.41 | 0.436 |
| GE2E d-vector | 0 | SVM | 0.486 | 0.428 | 0.14 | 0.39 | 0.496 |
| GE2E d-vector | 0 | RF | 0.457 | 0.467 | 0.11 | 0.39 | 0.556 |
| GE2E d-vector | 0 | MLP | 0.475 | 0.436 | 0.24 | 0.40 | 0.497 |
| wav2vec 2.0 | 12 | LR | 0.512 | 0.499 | 0.32 | 0.49 | 0.461 |
| wav2vec 2.0 | 12 | SVM | 0.508 | 0.501 | 0.30 | 0.50 | 0.542 |
| wav2vec 2.0 | 12 | RF | 0.491 | 0.496 | 0.16 | 0.51 | 0.476 |
| wav2vec 2.0 | 12 | MLP ★ | 0.517 | 0.485 | 0.30 | 0.47 | 0.487 |
| HuBERT | 10 | LR | 0.546 | 0.481 | 0.33 | 0.48 | 0.436 |
| HuBERT | 10 | SVM | 0.554 | 0.497 | 0.33 | 0.49 | 0.466 |
| HuBERT | 10 | RF ★ | 0.562 | 0.532 | 0.32 | 0.50 | 0.558 |
| HuBERT | 10 | MLP | 0.494 | 0.514 | 0.35 | 0.50 | 0.519 |
| WavLM | 10 | LR | 0.561 | 0.525 | 0.36 | 0.52 | 0.512 |
| WavLM | 10 | SVM | 0.559 | 0.516 | 0.35 | 0.51 | 0.497 |
| WavLM | 10 | RF ★ | 0.578 | 0.543 | 0.33 | 0.52 | 0.552 |
| WavLM | 10 | MLP | 0.532 | 0.550 | 0.37 | 0.55 | 0.569 |
| XLS-R | 23 | LR | 0.518 | 0.528 | 0.34 | 0.53 | 0.527 |
| XLS-R | 23 | SVM | 0.523 | 0.512 | 0.31 | 0.51 | 0.522 |
| XLS-R | 23 | RF | 0.502 | 0.502 | 0.17 | 0.49 | 0.500 |
| XLS-R | 23 | MLP ★ | 0.531 | 0.516 | 0.35 | 0.52 | 0.518 |
| Whisper | 10 | LR | 0.557 | 0.502 | 0.33 | 0.49 | 0.482 |
| Whisper | 10 | SVM | 0.559 | 0.490 | 0.33 | 0.49 | 0.482 |
| Whisper | 10 | RF ★ | 0.578 | 0.536 | 0.29 | 0.48 | 0.577 |
| Whisper | 10 | MLP | 0.539 | 0.528 | 0.34 | 0.54 | 0.570 |
| Parakeet | 22 | LR | 0.568 | 0.499 | 0.32 | 0.49 | 0.527 |
| Parakeet | 22 | SVM | 0.566 | 0.504 | 0.34 | 0.50 | 0.532 |
| Parakeet | 22 | RF | 0.544 | 0.505 | 0.25 | 0.48 | 0.564 |
| Parakeet | 22 | MLP ★ | 0.573 | 0.509 | 0.33 | 0.50 | 0.508 |

**Input: sine-F1F2F3**

| Embedding | Layer | Classifier | Dev UAR | Test seg. UAR | Test seg. F1(D) | Test seg. AUC | Test part. UAR |
|---|---|---|---|---|---|---|---|
| GE2E d-vector | 0 | LR ★ | 0.483 | 0.482 | 0.33 | 0.49 | 0.391 |
| GE2E d-vector | 0 | SVM | 0.464 | 0.474 | 0.32 | 0.48 | 0.421 |
| GE2E d-vector | 0 | MLP | 0.477 | 0.473 | 0.26 | 0.46 | 0.501 |
| wav2vec 2.0 | 12 | LR ★ | 0.563 | 0.490 | 0.33 | 0.49 | 0.436 |
| wav2vec 2.0 | 12 | SVM | 0.530 | 0.486 | 0.32 | 0.49 | 0.451 |
| wav2vec 2.0 | 12 | MLP | 0.525 | 0.490 | 0.33 | 0.49 | 0.459 |
| HuBERT | 11 | LR ★ | 0.531 | 0.468 | 0.31 | 0.47 | 0.436 |
| HuBERT | 11 | SVM | 0.501 | 0.480 | 0.32 | 0.47 | 0.451 |
| HuBERT | 11 | MLP | 0.511 | 0.498 | 0.31 | 0.51 | 0.523 |
| WavLM | 12 | LR ★ | 0.585 | 0.495 | 0.34 | 0.50 | 0.451 |
| WavLM | 12 | SVM | 0.567 | 0.500 | 0.34 | 0.50 | 0.497 |
| WavLM | 12 | MLP | 0.551 | 0.513 | 0.34 | 0.53 | 0.488 |
| XLS-R | 23 | LR | 0.544 | 0.499 | 0.34 | 0.48 | 0.466 |
| XLS-R | 23 | SVM | 0.548 | 0.483 | 0.32 | 0.47 | 0.431 |
| XLS-R | 23 | MLP ★ | 0.563 | 0.502 | 0.34 | 0.51 | 0.465 |
| Whisper | 11 | LR ★ | 0.539 | 0.488 | 0.32 | 0.52 | 0.451 |
| Whisper | 11 | SVM | 0.501 | 0.494 | 0.34 | 0.49 | 0.436 |
| Whisper | 11 | MLP | 0.535 | 0.556 | 0.39 | 0.57 | 0.610 |
| Parakeet | 13 | LR | 0.538 | 0.487 | 0.31 | 0.50 | 0.461 |
| Parakeet | 13 | SVM ★ | 0.541 | 0.497 | 0.29 | 0.48 | 0.567 |
| Parakeet | 13 | MLP | 0.540 | 0.508 | 0.34 | 0.51 | 0.512 |

### 4.6 Fusion and fine-tuning [New]

| Type | Configuration | Dev UAR | Test seg. UAR | Test seg. F1(D) | Test part. UAR |
|---|---|---|---|---|---|
| all 6 SSL models, feature-level | LR, raw | 0.519 | 0.514 | 0.33 | 0.517 |
| all 6 SSL models, feature-level | SVM, raw | 0.549 | 0.520 | 0.35 | 0.512 |
| all 6 SSL models, feature-level | MLP, raw | 0.498 | 0.509 | 0.32 | 0.516 |
| all 6 SSL models, feature-level | LR, pca64 | 0.549 | 0.508 | 0.33 | 0.497 |
| all 6 SSL models, feature-level | SVM, pca64 | 0.550 | 0.512 | 0.33 | 0.497 |
| all 6 SSL models, feature-level | MLP, pca64 | 0.513 | 0.499 | 0.30 | 0.528 |
| all 6 SSL models, feature-level | LR, pca32 | 0.562 | 0.492 | 0.32 | 0.512 |
| all 6 SSL models, feature-level | SVM, pca32 | 0.538 | 0.495 | 0.31 | 0.497 |
| all 6 SSL models, feature-level | MLP, pca32 | 0.512 | 0.490 | 0.30 | 0.485 |
| pairwise (LR), best on dev | whisper+parakeet, pca64 | 0.581 | 0.501 | 0.33 | 0.512 |
| pairwise (LR), best on test (observation only) | wavlm+whisper, raw | 0.549 | 0.536 | 0.35 | 0.548 |
| pairwise (LR), all 30 pairs | range | – | 0.471–0.536 | – | – |
| decision-level | mean_all | 0.538 | 0.518 | 0.32 | 0.512 |
| decision-level | mean_top3_dev | 0.584 | 0.526 | 0.32 | 0.522 |
| decision-level | weighted_devUAR | 0.538 | 0.520 | 0.32 | 0.527 |
| decision-level | majority_vote | 0.583 | 0.533 | 0.34 | 0.588 |
| WavLM fine-tuned end-to-end (1 seed) | AdamW, ≤ 8 epochs | – | 0.441 | 0.16 | 0.430 |

### 4.7 Privacy: speaker-identification EER (%) of every embedding [New]

Matched = attacker trains on the same representation; unmatched = attacker trains on natural speech. Embedding layer = the layer selected for depression (dep-layer) or the average of all layers.

| Embedding | Layer | speech | sine-F1 | sine-F2 | sine-F3 | sine-F1F2 | sine-F1F2F3 | sine-F1F2F3 unmatched |
|---|---|---|---|---|---|---|---|---|
| GE2E d-vector | dep-layer | 0.6 | 21.0 | 36.4 | 27.8 | 15.0 | 9.5 | 35.9 |
| wav2vec 2.0 | dep-layer | 1.2 | 16.1 | 20.2 | 20.5 | 9.7 | 8.4 | 44.2 |
| wav2vec 2.0 | layer-avg | 0.6 | 13.7 | 16.7 | 15.4 | 8.3 | 5.6 | 38.3 |
| HuBERT | dep-layer | 2.1 | 16.3 | 16.7 | 14.9 | 10.9 | 8.4 | 39.3 |
| HuBERT | layer-avg | 0.8 | 13.2 | 13.7 | 11.9 | 7.2 | 4.5 | 37.4 |
| WavLM | dep-layer | 2.9 | 14.7 | 16.3 | 14.7 | 9.9 | 8.9 | 43.8 |
| WavLM | layer-avg | 1.0 | 13.3 | 14.1 | 11.7 | 8.0 | 5.9 | 42.3 |
| XLS-R | dep-layer | 1.3 | 14.8 | 16.9 | 14.7 | 12.1 | 11.0 | 46.0 |
| XLS-R | layer-avg | 0.6 | 10.3 | 13.5 | 11.2 | 7.4 | 5.4 | 44.8 |
| Whisper | dep-layer | 2.1 | 13.2 | 17.3 | 14.7 | 11.2 | 8.7 | 41.3 |
| Whisper | layer-avg | 0.7 | 11.4 | 15.0 | 12.2 | 7.9 | 5.6 | 39.9 |
| Parakeet | dep-layer | 12.1 | 25.9 | 28.0 | 27.9 | 21.8 | 21.0 | 38.7 |
| Parakeet | layer-avg | 1.0 | 14.1 | 18.0 | 13.8 | 10.6 | 7.3 | 47.7 |

### 4.8 Best result of each family (test, segment UAR)

| Family | Best configuration | Test seg. UAR |
|---|---|---|
| Base-paper models (fixed protocol) | Spk-Emb DNN, sine-F1F2 | 0.559 |
| Stage 2 (F1(D) selection) | FVTC CNN, sine-F1F2, pyin | 0.512 |
| Stage 2b (UAR selection) | Combined, sine-F1F2, pyin | 0.522 |
| Stage 3 base | Spk-Emb DNN, sine-F1F2 | 0.542 |
| Stage 3 psn | Spk-Emb DNN, sine-F1F2 | 0.515 |
| Stage 3 adv | Combined, sine-F1F2 | 0.537 |
| FVTC-CNN whole files | MFCC, table2 | 0.499 |
| SSL embeddings, speech (dev-chosen classifier) | WavLM + RF (dev-chosen) | 0.543 |
| Best single model of the project | WavLM layer 10 + MLP (speech) | 0.550 |

Note: "best" rows pick the maximum on test only for this summary; models were selected on dev in the experiments themselves. Every value is close to chance (0.50).
