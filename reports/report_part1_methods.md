# Sine-Wave Speech, Vocal Tract Coordination and Self-Supervised Speech Embeddings for Privacy-Aware Depression Detection on DAIC-WOZ

**Reproduction of Dumpala et al. (SMM 2021), validation of the FVTC-CNN of Huang et al. (ICASSP 2020), and a comparative study of six pretrained speech models.**

Research report · November 2026

**How to read this report.** Three kinds of numbers appear and are always labelled:
**[Paper]** = published values; **[Reproduced]** = our re-implementation of a published experiment;
**[New]** = experiments that are not in either paper. Unless stated otherwise, numbers are on the official AVEC 2017
**test** partition, which was never used for any modelling decision.

---

## 1. Introduction and motivation

Major depressive disorder is a leading cause of disability worldwide. Speech is an attractive screening signal: it is
cheap to record and depression alters it (reduced prosodic variation, slower and less precise articulation, longer pauses).
Clinical speech, however, is highly sensitive. A recording identifies the speaker by voice and exposes everything that was
said. Dumpala et al. propose **sine-wave speech** — a signal made of two or three whistles that follow the first formants —
as a representation that keeps articulation dynamics but removes voice quality and intelligibility. If depression can be
detected from it while speaker identification and speech recognition fail, it could support privacy-preserving data sharing.

Since 2021, self-supervised (SSL) and large supervised speech models (wav2vec 2.0, HuBERT, WavLM, XLS-R, Whisper,
Parakeet) have become the default front ends for paralinguistic tasks. Whether their embeddings carry depression
information on DAIC-WOZ, how they compare, whether they can be fused, and how much speaker identity they leak — on both
natural and sine-wave speech — are open practical questions that this project also addresses.

## 2. Research objectives

1. Reproduce the primary paper as faithfully as possible: sine-wave synthesis (F1, F2, F3, F1F2, F1F2F3), speaker
   identification (Table 1, Figure 1), depression detection with speaker embeddings, FVTC-Formants and their combination
   (Tables 2–3), and ASR word error rates (Table 4); report every difference and its likely cause.
2. Implement and validate the FVTC-CNN of the supporting paper on DAIC-WOZ in its own (whole-file) setting.
3. Extract frozen embeddings from six pretrained speech models, compare them (geometry, similarity, separability),
   evaluate them with four classifiers under one protocol, fuse them, and test fine-tuning.
4. Analyse the privacy/utility trade-off: speaker EER, WER and depression performance on natural vs sine-wave speech.
5. Provide training/validation curves, performance figures and full documentation for every experiment.

## 3. Literature review

### 3.1 Primary paper — Dumpala, Uher, Matwin, Kiefte & Oore, *Sine-Wave Speech and Privacy-Preserving Depression Detection*, SMM 2021

* **Representation.** STFT (1024-pt, 50 ms / 12.5 ms), F1–F3 via Praat LPC, amplitudes from the spectrogram at the
  formant frequency, voicing from Harvest with thresholding of rapid F0 changes, zero formants in unvoiced frames,
  phase-continuous sinusoids, sums for multi-formant versions, multiplication by the loudness contour.
* **Data.** DAIC-WOZ, AVEC partitions 107/35/47, PHQ-8 ≥ 10, ≥5-s segments formed by merging short responses
  (13 386 segments: 7255/2548/3583).
* **Speaker experiment.** GE2E d-vectors (256-D, trained on LibriSpeech+VoxCeleb1/2), 189 speakers, 25 train /
  15 test segments per speaker, logistic regression and a DNN (128-64-128). Matched EER 1.29 % (speech) rising to
  8–25 % (sine-wave); unmatched EER 40–49 %.
* **Depression experiment.** DNN (3×128) on d-vectors; FVTC-Formants dilated CNN; a fusion network (Fig. 2).
  Speech: F1(D) 0.32 / 0.41 / 0.42; sine-F1F2F3: 0.26 / 0.38 / 0.39; single formants: F1(D) = 0.
* **ASR.** Kaldi ASpIRE chain model on the training segments: WER 20.9 % (speech) vs 97.7–99.7 % (sine-wave).
* **Claim.** Sine-wave speech (F1F2F3) keeps most depression information while strongly reducing speaker and linguistic
  information.
* **Unspecified:** optimiser, learning rate, epochs, batch size, early stopping, class balancing, model selection,
  segment- vs participant-level evaluation, EER trial definition, exact segmentation algorithm, number of runs.

### 3.2 Supporting paper — Huang, Epps & Joachim, *Exploiting Vocal Tract Coordination Using Dilated CNNs for Depression Detection in Naturalistic Environments*, ICASSP 2020

* **Motivation.** Classical VTC features (Williamson et al.) build a channel-delay correlation matrix from subsampled
  delays at four time scales, then eigenvalues and PCA; this samples some correlations repeatedly, misses others and
  introduces discontinuities.
* **FVTC.** All delayed correlations r^d_ij for d = 0..D of every feature pair are stacked into a K²×(D+1) matrix.
* **FVTC-CNN.** Four parallel dilated convolutions (15×1, dilations 1/3/7/15) reproduce the four VTC time scales; two
  further convolutions, two 32-unit FC layers (ℓ2 0.01), softmax.
* **Evaluation.** SH2-FS (smartphone, naturalistic) and DAIC-WOZ (train → dev, one matrix per file, batch 107).
  Best-of-grid dev F1(D) 0.50–0.70; mean of 30 runs 0.37–0.46 (FMT 0.46, UAR 0.656). Smaller D sufficient for MFCC.

### 3.3 Pretrained speech models
wav2vec 2.0 (Baevski et al., 2020) learns by contrastive prediction of quantised latents of masked frames; HuBERT
(Hsu et al., 2021) predicts k-means cluster targets of masked frames; WavLM (Chen et al., 2022) adds denoising of
overlapped/noisy speech and gated relative position bias and leads the SUPERB benchmark on speaker and paralinguistic tasks;
XLS-R (Babu et al., 2022) scales wav2vec 2.0 to 436 k hours in 128 languages; Whisper (Radford et al., 2023) is a
supervised encoder–decoder trained on 680 k hours of weakly-labelled audio; Parakeet (NVIDIA, 2024) is a FastConformer
CTC/TDT ASR family trained on ~64 k hours of English. SSL layer-wise analyses consistently show speaker and acoustic
information in lower–middle layers and phonetic/lexical information in upper layers.

## 4. Theoretical background

* **Source–filter model.** Speech = glottal source × vocal-tract filter. Formants are the filter's resonances; LPC models
  the filter as all-pole, H(z) = 1 / (1 − Σ_{k=1}^{p} a_k z^{−k}); pole pairs r e^{±jθ} give F = θ f_s / 2π, B = −ln r · f_s / π.
* **Depression and articulation.** Psychomotor retardation reduces articulatory range and coordination; VTC quantifies
  coordination as the structure of cross-correlations of articulatory feature contours across delays.
* **Speaker information** is carried mainly by the source (F0, voice quality) and fine spectral envelope (higher formants,
  vocal-tract length), both largely removed by sine-wave synthesis.
* **Privacy measures.** Speaker-identification EER (50 % = no information) and ASR WER (100 % = nothing recognised).

## 5. Sine-wave speech methodology (as implemented)

| Step | Paper | This implementation |
|---|---|---|
| Spectrogram | 1024-pt FFT, 50 ms, 12.5 ms | identical (librosa, Hann, no centring) |
| Formants | Praat LPC, 50 ms / 12.5 ms | Praat Burg (parselmouth), 5 poles, max 5500 Hz, 50 ms / 12.5 ms |
| Amplitude | spectrogram at formant frequency | max of the 3 FFT bins nearest to F_i |
| Voicing | Harvest + rapid-F0-change threshold | pYIN (C2–C7) voiced flag in §13 (documented deviation); Harvest (pyworld) as a second pipeline in §17 |
| Unvoiced | formants = 0 | identical |
| Synthesis | phase-corrected sinusoids | phase-continuous sinusoids, frequency held per 12.5-ms frame |
| Combination | sum | identical |
| Loudness | loudness contour × signal | frame RMS of the original, normalised to [0, 1] |

The synthesis is deterministic: waveforms regenerated for the SSL experiments reproduce the cached d-vectors of the
original extraction with cosine similarity 1.000 (verified on 107 segments × 3 representations).

## 6. Mathematical formulation of FVTC

For contours x_1..x_K (T frames), after z-normalisation per file/segment:

  r^d_ij = Σ_{t=0}^{T−d−1} x_i[t] x_j[t+d] / sqrt(r^0_ii r^0_jj),  R_ij = [r^0_ij … r^D_ij],  ℜ = [R_11; …; R_KK] ∈ ℝ^{K²×(D+1)}.

Dilated convolution (Eq. 6): o^n_d = Σ_{i,j} w^n_ij · [r^d_ij, r^{d+n}_ij, …, r^{d+(P−1)n}_ij], P = 15, n ∈ {1, 3, 7, 15}.

Segment-level FVTC-Formants (main paper): K = 3 formants re-estimated on the waveform analysed (speech or sine-wave),
unvoiced frames 0, D = 100, (9 × 101). The literal Eq. 1 on raw formant values (always positive) produced an input from
which no model learned (ASSUMPTIONS §6); the mean-removed ("centred") version is used.

## 7. FVTC-CNN architecture

Input K² × (D+1) → [Conv1d(K²→32, k15, dilation 1 | 3 | 7 | 15, 'same')] ×4 in parallel → concat 128 → BN → LeakyReLU →
MaxPool 2 → Conv_5 (128→32, k3, s2) → BN → LeakyReLU → Dropout → Conv_6 (32→32, k3, s2, valid) → BN → LeakyReLU →
flatten (12 × 32 = 384) → FC 32 → FC 32 (ReLU, ℓ2 0.01) → 2.
Combined network (main paper Fig. 2): d-vector branch 256 → 128 → 128 → 128 (ReLU) and FVTC branch (FC_2 output, 32) →
concat 160 → 2-way softmax.

## 8. SSL models and embedding extraction

| Model | Checkpoint | Type | Params (M) | Hidden states × dim | Front end |
|---|---|---|---|---|---|
| wav2vec 2.0 | facebook/wav2vec2-base | SSL, contrastive | 95 | 13 × 768 | raw waveform (CNN), 20 ms |
| HuBERT | facebook/hubert-base-ls960 | SSL, masked cluster prediction | 95 | 13 × 768 | raw waveform, 20 ms |
| WavLM | microsoft/wavlm-base-plus | SSL, masked prediction + denoising | 95 | 13 × 768 | raw waveform, 20 ms |
| XLSR | facebook/wav2vec2-xls-r-300m | SSL, contrastive, multilingual | 315 | 25 × 1024 | raw waveform (normalised), 20 ms |
| Whisper | openai/whisper-small (encoder) | supervised ASR | 88 | 13 × 768 | 80 log-mel, 30-s window, 20 ms |
| Parakeet | nvidia/parakeet-ctc-0.6b (encoder) | supervised CTC ASR | 608 | 25 × 1024 | 80 log-mel, 80 ms after subsampling |

Hidden state 0 is the output of the convolutional/subsampling front end. "ParaKIt" (task description) could not be
matched to an existing toolkit; NVIDIA Parakeet was used and this must be confirmed. Each 5.0-s, 16-kHz segment is passed
through the frozen model with the model's own feature extractor (fp16 autocast); every hidden state is mean- and
std-pooled over time (Whisper: only the 250 frames covering the real audio of the 30-s padded input). Embeddings are stored
in `results/ssl/embeddings/<model>/<representation>.npz`.

## 9. Dataset and preprocessing

* DAIC-WOZ: 189 participants; AVEC 2017 partitions train 107 / dev 35 / test 47; PHQ-8 ≥ 10 → depressed
  (train 30–31, dev 12, test 14 depressed). The dataset is read-only; needed files are cached in `data_cache*/`.
* Segmentation rule E: 13 364 segments of exactly 5.0 s of participant speech (6845 / 2780 / 3739; paper 13 386 =
  7255 / 2548 / 3583). Participant 385 has no segment (only 1-s answers); speaker experiments use 188 speakers.
* Whole-file features (FVTC-CNN): transcript-based VAD keeps all 'Participant' turns; 25 ms / 10 ms frames.
* Gender × depression is unbalanced in train (39 % of women vs 21 % of men depressed) but not in test (29 % vs 30 %).

## 10. Experimental configurations

| Experiment | Optimiser / lr | Batch | Epochs / stopping | Selection | Runs |
|---|---|---|---|---|---|
| Main paper DNN, CNN, combined | Adam 3e-5 (Huang's DAIC value), ℓ2 0.01 on CNN FC | 16 | ≤200, patience 50 | dev macro-F1 | 5 seeds (42–46) |
| Speaker DNN (Table 1) | Adam 1e-3 | 16 | 200 | none (no validation set) | 1 |
| FVTC-CNN (Huang) | Adam 3e-5, dropout 0.4, class weights | 107 | ≤200, patience 50 | dev F1(D) (paper) / dev UAR | 30 |
| FVTC-CNN grid | lr {1e-3…1e-6} × dropout {.2,.3,.4} | 107 | as above | dev F1(D) | 3 per cell |
| SSL LR / SVM / RF | grids (C; C; depth × features) | – | – | dev UAR | 1 / 1 / 5 seeds |
| SSL MLP (256-128, dropout 0.3) | Adam 1e-3, weight decay grid | 128 | ≤100, patience 15 | dev macro-F1 (epoch), dev UAR (hp) | 5 seeds |
| WavLM fine-tuning | AdamW 2e-5 / 1e-3 (head), warm-up + linear decay | 16 | ≤8, patience 3 | dev macro-F1 | see §13 |

Hardware: one RTX 4060 (8 GB), 28 CPU threads, 62 GB RAM. Software: PyTorch 2.13, transformers 5.20, scikit-learn 1.7.

## 11. Model architectures (summary)

* **Depression DNN**: 256 → 128 → 128 → 128 → 2 (ReLU).  **Speaker DNN**: 256 → 128 → 64 → 128 → 188.
* **Dilated CNN**: §7.  **Combined**: §7.  **SSL MLP**: d → 256 → 128 → 2 (ReLU, dropout 0.3).
* **Fine-tuned WavLM**: frozen CNN encoder + 12 trainable transformer layers + mean pooling + linear head.
