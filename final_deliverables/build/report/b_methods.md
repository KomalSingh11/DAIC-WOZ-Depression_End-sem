<!-- pagebreak -->

## 6. Theoretical background

* **Source–filter model.** Speech = glottal source × vocal-tract filter. Formants are the filter's resonances. Linear
  predictive coding (LPC) models the filter as all-pole, H(z) = 1 / (1 − Σ_{k=1}^{p} a_k z^{−k}); pole pairs r e^{±jθ} give
  formant frequency F = θ f_s / 2π and bandwidth B = −ln r · f_s / π. F1 (≈ 300–900 Hz) mainly reflects jaw opening / tongue
  height, F2 (≈ 900–2500 Hz) tongue front–back position, F3 (≈ 2000–3500 Hz) lip rounding and speaker-specific detail.
* **Depression and articulation.** Psychomotor retardation reduces articulatory range, speed and coordination; vocal tract
  coordination (VTC) quantifies coordination as the structure of cross-correlations of articulatory feature contours over delays.
* **Speaker information** is carried mainly by the source (F0, voice quality) and the fine spectral envelope (higher formants,
  vocal-tract length). Sine-wave synthesis removes both, which is why it should hinder speaker recognition.
* **Speaker embeddings.** A GE2E d-vector (Wan et al., 2018) is the L2-normalised output of an LSTM trained so that utterances of
  one speaker cluster around that speaker's centroid; it is designed to contain *only* speaker information.
* **Self-supervised learning.** Masked prediction or contrastive objectives force a transformer to model everything predictable
  in speech — including the speaker — so every layer carries speaker identity to some degree.
* **Gradient reversal.** For an encoder h = E(x), depression head D and speaker head S, the loss L = CE(D(h), y) + CE(S(h), s) is
  minimised by D and S, while the encoder receives ∂CE_D/∂θ_E − λ ∂CE_S/∂θ_E: it is pushed to make h uninformative about the
  speaker (a min–max game; Ganin & Lempitsky, 2015).
* **Privacy measures.** Speaker-identification equal error rate (EER; 50 % = no information) and ASR word error rate
  (WER = (S + D + I) / N; 100 % = nothing recognised).
* **Evaluation metrics.** Accuracy; precision, recall and F1 of the depressed class F1(D) and of the control class F1(C);
  macro-F1; **UAR** (unweighted average recall) = (Recall(D) + Recall(C)) / 2, which is 0.50 for every trivial classifier
  regardless of class balance and is therefore the main metric here; AUC (probability that a random depressed sample scores
  above a random control). Metrics are computed per 5-s segment and per participant (majority vote of segment decisions, or
  mean probability).

## 7. Proposed pipeline

The pipeline combines the base paper's processing chain, the supporting paper's FVTC-CNN, and our extensions into one
experimental system with a single evaluation protocol. Orange boxes are our additions; everything shown is implemented.

![Proposed and implemented pipeline. Blue: base and supporting paper components; orange: our extensions; red: privacy evaluation.](@F/pipeline_overall.png)

### 7.1 Step-by-step

1. **Data access.** The DAIC-WOZ zip archives are read in place (read-only); participant audio and transcripts are cached
   (`src/data/loader.py`). Labels: PHQ-8 ≥ 10. Partitions: official AVEC 2017 train 107 / dev 35 / test 47.
2. **Segmentation (rule E).** Consecutive participant turns not interrupted by the interviewer form a group; their speech time
   is accumulated, and every time 5.0 s is reached a segment is cut and the remainder carried over. Result: 13 364 segments of
   exactly 5.0 s of participant speech (6845 / 2780 / 3739), the closest of six tested readings to the paper's 13 386
   (`src/data/segments.py`; §8.1).
3. **Sine-wave synthesis.** For every segment, five sine-wave versions (sine-F1, F2, F3, F1F2, F1F2F3) are synthesised
   (`src/audio/formants.py`, `src/audio/sinewave.py`). Waveforms are regenerated deterministically when needed
   (`experiments/common/make_segment_audio.py`); with Harvest voicing in Stage 1 (`experiments/harvest/`).
4. **Features.** (a) Resemblyzer GE2E d-vector (256-D); (b) segment FVTC-Formants: Praat F1–F3 re-estimated on the analysed
   waveform, mean-removed per formant over voiced frames, 9 × 101 matrix; (c) frozen SSL/ASR embeddings of every hidden
   layer, mean- (and std-) pooled over time (`experiments/ssl/extract_ssl.py`).
5. **Depression models.** Base paper: DNN (d-vector), dilated CNN (FVTC), combined network. Extension: LR, SVM, RF and MLP on
   SSL embeddings, feature- and decision-level fusion, WavLM fine-tuning. Stage 3: the base-paper models with per-speaker
   normalised inputs or with an adversarial speaker head.
6. **Privacy evaluation.** Speaker identification (LR / DNN on d-vectors and on SSL embeddings; matched and unmatched),
   Figure-1 t-SNE, ASR WER with Kaldi ASpIRE (the paper's model, via Vosk) and Whisper-small.
7. **Selection and testing.** All fitting on train, all choices on dev, test once per final configuration; segment- and
   participant-level metrics; per-epoch histories for every network.
8. **Verification and reporting.** Independent verifiers recompute every stored metric from saved predictions
   (`experiments/stage2/verify_outputs.py`, `verify_reselect.py`, `experiments/stage3/verify_si.py`); `reports/verify_claims.py`
   checks every hand-written number against the result files; tables in this report are generated from result files.

![Research workflow: each stage was motivated by the failure analysis of the previous one.](@F/research_workflow.png)

### 7.2 Implemented, proposed and unavailable components

| Component | Origin | Status in this project |
|---|---|---|
| Sine-wave synthesis, pYIN voicing | base paper (Harvest) / our deviation | implemented |
| Harvest voicing with rapid-F0-change threshold | base paper | implemented (Stage 1–2 pipeline) |
| GE2E d-vectors | base paper (authors' model) | implemented with public Resemblyzer GE2E; authors' model not available |
| Segment FVTC-Formants, dilated CNN, combined network | base + supporting paper | implemented (centred FVTC; literal variant kept) |
| Whole-file FVTC-CNN on FMT / SCF / MFCC / ΔMFCC | supporting paper | implemented; SH2-FS corpus not available |
| Speaker-ID LR / DNN, EER; Kaldi ASpIRE WER | base paper | implemented |
| Six SSL/ASR embeddings, 4 classifiers, fusion, fine-tuning | **new** | implemented |
| Matched/unmatched SSL speaker EER, Whisper WER | **new** | implemented |
| Development-set search, UAR re-selection | **new** | implemented (Stages 2, 2b) |
| Per-speaker normalisation, adversarial speaker loss | **new** | implemented (Stage 3) |
| psn + adversarial combined arm | **proposed** | not run (budget) |
| Cross-validation over all 189 speakers | **proposed** | not run |
| ASR / speaker models trained on sine-wave speech (adaptive ASR attacker) | **proposed** | not run (speaker attacker done) |
| WavLM-large, adapters / LoRA with speaker-adversarial loss | **proposed** | not run |

<!-- pagebreak -->

## 8. Methodology

### 8.1 Dataset, segmentation and evaluation protocol

* DAIC-WOZ: 189 participants; train 107 (30 depressed) / dev 35 (12) / test 47 (14), using the official PHQ8_Binary labels (as the code does; participant 409 has PHQ-8 = 10 but is labelled 0 in the official file, so a score threshold would give 31). Test labels from
  `full_test_split.csv` (the AVEC test file has no PHQ scores). The corpus is read-only; needed files are cached in `data_cache*/`.
* Segmentation rule E: 13 364 segments (6845 / 2780 / 3739; paper 13 386 = 7255 / 2548 / 3583). Six readings of the paper's
  rule were counted; none matches all three splits (`ASSUMPTIONS.md` §2). Participant 385 has no segment (only 1-s answers);
  speaker experiments therefore use 188 speakers.
* Whole-file features (FVTC-CNN): transcript-based VAD keeps all participant turns; 25 ms / 10 ms frames.
* Gender × depression is unbalanced in train (39 % of women vs 21 % of men depressed) but not in test (29 % vs 30 %).
* Trivial baselines on test: "all control" accuracy 0.740 (segments) / 0.702 (participants), F1(D) = 0, UAR = 0.50; "all
  depressed" segment F1(D) 0.412, participant F1(D) 0.459.

![Leakage-free protocol used by every study.](@F/evaluation_protocol.png)

### 8.2 Sine-wave speech synthesis

| Step | Paper | This implementation |
|---|---|---|
| Spectrogram | 1024-pt FFT, 50 ms, 12.5 ms | identical (librosa, Hann, no centring) |
| Formants | Praat LPC, 50 ms / 12.5 ms | Praat Burg (parselmouth), 5 poles, max 5500 Hz, 50 ms / 12.5 ms |
| Amplitude | spectrogram at formant frequency | max of the 3 FFT bins nearest to F_i |
| Voicing | Harvest + rapid-F0-change threshold | pYIN (C2–C7) in the baseline (documented deviation); Harvest (pyworld, threshold 0.5) in Stages 1–2 |
| Unvoiced | formants = 0 | identical |
| Synthesis | phase-corrected sinusoids | phase-continuous sinusoids, frequency held per 12.5-ms frame |
| Combination | sum | identical |
| Loudness | loudness contour × signal | frame RMS of the original, normalised to [0, 1] |

![Sine-wave synthesis chain as implemented.](@F/sinewave_synthesis.png)

The synthesis is deterministic: waveforms regenerated for the SSL experiments reproduce the cached d-vectors of the original
extraction with cosine similarity 1.000 (107 segments × 3 representations). Stage 1 found that the baseline pYIN voicing is
offset by 2 frames (25 ms) from the Praat formant-frame centres (librosa centres its frames); this is kept in the baseline for
reproducibility and fixed in the Harvest path.

### 8.3 FVTC: mathematical formulation

For contours x_1..x_K (T frames), after normalisation per file/segment:

  r^d_ij = Σ_{t=0}^{T−d−1} x_i[t] x_j[t+d] / sqrt(r^0_ii r^0_jj),  R_ij = [r^0_ij … r^D_ij],  ℜ = [R_11; …; R_KK] ∈ ℝ^{K²×(D+1)}.

Dilated convolution (Huang Eq. 6): o^n_d = Σ_{i,j} w^n_ij · [r^d_ij, r^{d+n}_ij, …, r^{d+(P−1)n}_ij], P = 15, n ∈ {1, 3, 7, 15};
a standard Conv1d over the K² input channels computes exactly this sum.

Segment-level FVTC-Formants (base paper): K = 3 formants re-estimated on the waveform analysed, unvoiced frames 0, D = 100,
matrix 9 × 101. The literal Eq. 1 on raw formant values (always positive) produced an input from which no model learned
(train loss stayed at the class-prior entropy; 0 % of matrix elements with a participant-level |t| > 2); the mean-removed
("centred") version is used, because "normalised correlation" does not say whether contours are standardised — it was adopted
because it is a usable reading, **not** because it scores higher (`ASSUMPTIONS.md` §6).

### 8.4 Network architectures

* **Dilated CNN** (Huang Fig. 2): input K² × (D+1) → [Conv1d(K²→32, k15, dilation 1 | 3 | 7 | 15, 'same')] × 4 in parallel →
  concat 128 → BN → LeakyReLU → MaxPool 2 → Conv_5 (128→32, k3, s2) → BN → LeakyReLU → Dropout → Conv_6 (32→32, k3, s2, valid)
  → BN → LeakyReLU → flatten (12 × 32 = 384) → FC 32 → FC 32 (ReLU, ℓ2 0.01) → 2.
* **Depression DNN**: 256 → 128 → 128 → 128 → 2 (ReLU).  **Speaker DNN** (Table 1): 256 → 128 → 64 → 128 → 188.
* **Combined network** (base paper Fig. 2): d-vector branch 256 → 128 → 128 → 128 and FVTC branch (FC_2 output, 32) →
  concat 160 → 2-way softmax.
* **SSL MLP**: d → 256 → 128 → 2 (ReLU, dropout 0.3). **Fine-tuned WavLM**: frozen CNN encoder + 12 trainable transformer
  layers + mean pooling + linear head.
* **Stage 3 adversary**: Linear(d, 128)–ReLU–Linear(128, 106) on the last hidden layer (DNN 128-d, CNN 32-d, combined 160-d),
  attached through a gradient-reversal layer with λ_t = λ · min(1, epoch / 20).

### 8.5 Self-supervised and ASR models

| Model | Checkpoint | Type | Params (M) | Hidden states × dim | Front end |
|---|---|---|---|---|---|
| wav2vec 2.0 | facebook/wav2vec2-base | SSL, contrastive | 95 | 13 × 768 | raw waveform (CNN), 20 ms |
| HuBERT | facebook/hubert-base-ls960 | SSL, masked cluster prediction | 95 | 13 × 768 | raw waveform, 20 ms |
| WavLM | microsoft/wavlm-base-plus | SSL, masked prediction + denoising | 95 | 13 × 768 | raw waveform, 20 ms |
| XLS-R | facebook/wav2vec2-xls-r-300m | SSL, contrastive, multilingual | 315 | 25 × 1024 | raw waveform (normalised), 20 ms |
| Whisper | openai/whisper-small (encoder) | supervised ASR | 88 | 13 × 768 | 80 log-mel, 30-s window, 20 ms |
| Parakeet | nvidia/parakeet-ctc-0.6b (encoder) | supervised CTC ASR | 608 | 25 × 1024 | 80 log-mel, 80 ms after subsampling |

Each 5.0-s, 16-kHz segment passes through the frozen model with the model's own feature extractor (fp16 autocast; Parakeet
fp32 because its activations overflow fp16); every hidden state is mean- and std-pooled over time (Whisper: only the 250 frames
that cover the real audio of its 30-s padded input). "ParaKIt" in the original task description could not be matched to an
existing toolkit; NVIDIA Parakeet was used as the most plausible intended model (to be confirmed).

![SSL extension pipeline.](@F/ssl_pipeline.png)

### 8.6 Follow-up stages (designs)

* **Stage 1 — Harvest voicing and tuned speaker identification.** Harvest (pyworld 0.3.5, rapid-change threshold 0.5, not tuned)
  as a second synthesis pipeline (10 GB of new waveforms; the pYIN store untouched). Speaker ID 2 × 2: {pYIN, Harvest} × {original
  protocol, tuned}; tuned = standardisation, an inner validation split (5 of the 25 training segments per speaker), LR C grid and
  DNN lr × weight-decay grid with early stopping on validation loss, selection by validation EER, refit, 5 DNN seeds, test once.
* **Stage 2 — depression detection with a development-set search.** 2 pipelines (pYIN, Harvest) × 6 representations × 3 models ×
  lr {1e-4, 3e-5, 1e-5} × class weights {off, on} × seeds {42, 43} = 432 search runs (dev only); 200 epochs, patience 50, batch 16,
  ℓ2 0.01, checkpoint = best dev F1(D) epoch, deterministic cuDNN. Per cell, the config with the highest mean dev F1(D) — the
  paper's headline metric, fixed in advance — trained with seeds 42–46 and tested once (108 new runs, 180 test evaluations).
* **Stage 2b — re-selection by dev UAR.** The same 432 search runs ranked by mean dev UAR (ties: macro-F1); 66 runs trained for
  changed cells, 44 reused checkpoints tested once, 70 unchanged runs copied. Checkpoints remain best-dev-F1(D) epochs.
* **Stage 3 — speaker-invariant training.** pYIN features of the baselines; 6 representations × 3 models × 3 arms: **base** (no
  invariance; control under the same protocol), **psn** (each participant's d-vectors and FVTC matrices z-scored per dimension
  with that participant's own mean / std, in every split; label-free but needs several segments of a test speaker), **adv**
  (adversarial speaker loss through gradient reversal). Class-weighted CE, Adam, batch 16, ℓ2 0.01, ≤ 200 epochs; checkpoint =
  best dev segment UAR among epochs ≥ 20 (patience 50 from epoch 20); search lr {1e-4, 1e-5} (adv also λ {0.3, 1.0}), seeds 42/43
  → 288 runs; selection = max mean dev UAR; final seeds 42–46 → 270 final runs (162 newly trained), test once per run.
  Diagnostic: a logistic-regression speaker probe on the frozen last hidden layer of every final model (dev, 35 speakers, half of
  each speaker's segments for training and half for testing, 2 folds, chance 1/35 = 0.029), and the same probe on raw and psn
  inputs. Pre-run checks: with the adversary off and min_epoch = 1 the new trainer reproduces the Stage 2 trainer's history
  exactly (DNN and CNN); the gradient through the reversal layer equals −λ times the speaker gradient.

![Stage 3 architecture: per-speaker normalisation arm and gradient-reversal adversary.](@F/stage3_speaker_invariant.png)

### 8.7 Experimental configurations

| Experiment | Optimiser / lr | Batch | Epochs / stopping | Selection (on dev) | Runs |
|---|---|---|---|---|---|
| Base-paper DNN, CNN, combined | Adam 3e-5 (Huang's DAIC value), ℓ2 0.01 on CNN FC | 16 | ≤ 200, patience 50 | macro-F1 epoch | 5 seeds (42–46) × 18 cells |
| Speaker DNN (Table 1) | Adam 1e-3 | 16 | 200 | none (no validation set) | 1 |
| FVTC-CNN (Huang) Table 2 | Adam 3e-5, dropout 0.4, class weights | 107 | ≤ 200, patience 50 | F1(D) (paper) / UAR (extension) | 30 per feature set |
| FVTC-CNN grid / D-sweep / T-sweep | lr {1e-3 … 1e-6} × dropout {.2, .3, .4}; D 20 … 100 | 107 | as above | F1(D) | 216 / 216 / 144 |
| SSL LR / SVM / RF | grids (C; C; depth × features) | – | – | UAR | 1 / 1 / 5 seeds |
| SSL MLP | Adam 1e-3, weight-decay grid | 128 | ≤ 100, patience 15 | macro-F1 epoch, UAR hp | 5 seeds |
| WavLM fine-tuning | AdamW 2e-5 / 1e-3 (head), warm-up + linear decay | 16 (2 × 8 accum.) | ≤ 8, patience 3 | macro-F1 | 1 seed |
| Stage 2 / 2b | Adam {1e-4, 3e-5, 1e-5} × class weights | 16 | ≤ 200, patience 50 | F1(D) / UAR config, F1(D) epoch | 432 + 108 / + 66 |
| Stage 3 | Adam {1e-4, 1e-5}, λ {0.3, 1}, class weights on | 16 | ≤ 200, min epoch 20, patience 50 | UAR config and epoch | 288 + 162 |

Hardware: one RTX 4060 (8 GB), 28 CPU threads, 62 GB RAM. Software: Python 3.10, PyTorch (CUDA 13), transformers 5.20,
scikit-learn 1.7, parselmouth (Praat), pyworld (Harvest), librosa (pYIN), Resemblyzer, Vosk (Kaldi ASpIRE).

## 9. Implementation

### 9.1 Code organisation

| Path | Role |
|---|---|
| `src/data/loader.py`, `src/data/segments.py` | read-only corpus access; rule-E segmentation |
| `src/audio/formants.py` | Praat Burg F1–F3, pYIN and Harvest voicing, formant amplitudes, loudness contour |
| `src/audio/sinewave.py` | phase-continuous sinusoid synthesis, representation builder |
| `src/features/embeddings.py`, `scripts/diagnose_fvtc.py` | Resemblyzer d-vectors; centred segment FVTC |
| `src/models/networks.py` | DepressionDNN, SpeakerDNN, DilatedCNN, CombinedDepressionNet |
| `experiments/common/` | data access, logged trainer (`train_logged`), metrics (`binary_report`, `multiclass_eer`), plotting |
| `experiments/main_paper/` | Tables 2–3 re-run with full logging; Table 1 / Figure 1 summary |
| `experiments/fvtc_cnn/` | Huang frame features, whole-file FVTC matrices, CNN studies |
| `experiments/ssl/`, `experiments/fusion/` | SSL extraction, classification, analysis, gender check, fine-tuning; fusion |
| `experiments/privacy/` | ASR WER (Vosk Kaldi ASpIRE, Whisper); SSL speaker EER |
| `experiments/harvest/`, `experiments/stage2/`, `experiments/stage3/` | follow-up stages, each with its own verifier and summariser |
| `reports/`, `final_deliverables/` | report / slide builders, `verify_claims.py`, final deliverables |

### 9.2 Engineering for trustworthy results

* **Logging.** Every network stores a per-epoch history (train / validation loss, accuracy, F1(D), macro-F1, UAR, learning rate,
  selected and early-stopping epoch) as JSON; every curve in this report is re-drawn from those files.
* **Determinism.** Seeds are recorded in every result file; Stages 2–3 use deterministic cuDNN. Regenerated sine-wave waveforms
  reproduce the cached embeddings exactly.
* **No overwriting.** New experiments write to `results/<study>/`; earlier result directories are read-only history; a
  checksummed backup (`backups/2026-11-25_pre_harvest/`) confirmed that 601 earlier result files stayed byte-identical.
* **Independent verification.** Verifiers recompute every stored metric from saved predictions, check labels against the official
  AVEC files, check selection rules and early-stopping logic, and confirm that test metrics exist only for final runs. Results of
  the final verification pass are in Appendix B.
* **Bugs found and fixed** (all documented in `PROJECT_HANDOVER.md`): an EER normalisation bug in the first speaker-ID version
  (results invalidated and re-run); Parakeet fp16 overflow (re-extracted in fp32); Whisper extraction out-of-memory (per-layer
  pooling); shell wait loops that matched themselves (replaced by file-based waits); WavLM fine-tuning out-of-memory (gradient
  checkpointing and accumulation).
