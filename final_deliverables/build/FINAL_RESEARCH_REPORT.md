<!-- title: Privacy-Aware Speech-Based Depression Detection on DAIC-WOZ: Sine-Wave Speech, Vocal Tract Coordination, Self-Supervised Embeddings and Speaker-Invariant Training -->

**Final research report**

Reproduction of Dumpala et al., *Sine-Wave Speech and Privacy-Preserving Depression Detection* (SMM 2021) — base paper;
validation of Huang, Epps & Joachim, *Exploiting Vocal Tract Coordination Using Dilated CNNs for Depression Detection in
Naturalistic Environments* (ICASSP 2020) — supporting paper; and new experiments with six pretrained speech models,
embedding fusion, privacy attacks and speaker-invariant training.

November 2026

> **How to read this report.** Every number is labelled by its origin. **[Paper]** = value published by the authors;
> **[Reproduced]** = our re-implementation of an experiment the authors describe; **[New]** = an experiment that is not in either
> paper (our contribution). Unless stated otherwise, numbers are on the official AVEC 2017 **test** partition, which was never used
> for any modelling decision. Every table in the results chapters is generated from the saved result files by the experiment
> scripts; every number written by hand in the text is checked against the result files by `reports/verify_claims.py` and
> `final_deliverables/build/verify_final_claims.py`.

<!-- pagebreak -->

## Abstract

 Speech is a promising, low-cost signal for depression screening, but a recording reveals who is speaking and what
is said. Dumpala et al. (2021) proposed *sine-wave speech* — two or three time-varying sinusoids that follow the first formants —
as a representation that should keep the articulatory cues of depression while suppressing speaker identity and linguistic
content. We re-implemented the complete pipeline on DAIC-WOZ (189 interviews, official 107/35/47 split): segmentation into 5-s
segments, sine-wave synthesis for five formant combinations, GE2E speaker embeddings, segment-level FVTC-Formants features with
the dilated CNN of Huang et al. (2020), the combined network, speaker identification and ASR. The privacy experiments are
reproduced: speaker identification error rises from 2.7 % (speech) to 12–36 % (sine-wave speech) and Kaldi ASpIRE word error
rate from 21.1 % to 98–100 %, close to the published values. The depression-detection results are **not** reproduced: under a
protocol in which test speakers are never seen and every choice is made on the development set, all models are at chance
(unweighted average recall, UAR, 0.42–0.58). Huang et al.'s FVTC-CNN reproduces the published development-set F1(D) as a
number, but the agreement is explained by degenerate "everyone depressed" models; UAR is at chance on development and test. We
extended the study with six frozen self-supervised/ASR models (best: WavLM + MLP, test UAR 0.55), feature- and decision-level
fusion (no gain), end-to-end fine-tuning (worse), adaptive privacy attacks (speaker identity survives sine-wave synthesis
against an attacker trained on sine-wave speech; Whisper partially transcribes sine-F1F2F3), Harvest voicing and a
development-set hyper-parameter search (no change), and speaker-invariant training with per-speaker normalisation and an
adversarial speaker loss (speaker information removed, depression performance still at chance, mean test UAR 0.496 and 0.500).
Across 1 962 logged depression-model training runs (90 base-paper, 816 FVTC-CNN, 540 + 66 Stage 2/2b, 450 Stage 3; all
1 170 Stage 2–3 run files independently verified), the dominant failure mode is speaker memorisation, and no
representation yields a depression detector that transfers to unseen DAIC-WOZ speakers.

<!-- pagebreak -->

<!-- toc -->

<!-- pagebreak -->

## Implementation status at a glance

| Component | Status | Section |
|---|---|---|
| Segmentation (rule E, 13 364 × 5 s), sine-wave synthesis (5 variants, pYIN and Harvest voicing) | implemented | 8.1–8.2 |
| GE2E d-vectors (Resemblyzer), segment FVTC-Formants, DNN / dilated CNN / combined network | implemented | 8.3–8.4 |
| Table 1 speaker EER, Figure 1 t-SNE, Table 4 ASR WER (Kaldi ASpIRE) | implemented, reproduced | 11 |
| Tables 2–3 depression detection | implemented, **not reproduced** | 11.2 |
| Huang FVTC-CNN (whole files, 4 feature sets, grid, D-sweep, 30-run table) | implemented, F1(D) number reproduced, UAR not | 12 |
| Six SSL/ASR embeddings, 4 classifiers, layer probe, geometry, gender check, fusion, WavLM fine-tuning | implemented (new) | 13–14 |
| Privacy extension: SSL speaker EER (matched / unmatched), Whisper WER | implemented (new) | 16 |
| Stage 1 Harvest + tuned speaker ID; Stage 2 dev search; Stage 2b UAR re-selection | implemented (new) | 15.1–15.3 |
| Stage 3 speaker-invariant training (per-speaker normalisation, gradient-reversal adversary) | implemented (new) | 15.4 |
| Authors' own GE2E model, the paper's exact segmentation, SH2-FS corpus | **not available** | 20 |
| psn + adversarial combined arm, cross-validation over 189 speakers, adaptive ASR trained on sine-wave speech, LoRA/adapters | **proposed, not implemented** | 21 |

<!-- pagebreak -->

## 1. Introduction and motivation

Major depressive disorder is one of the leading causes of disability worldwide (WHO, 2017). Diagnosis relies on clinical
interviews and self-report questionnaires such as the PHQ-8 (Kroenke et al., 2009); both need clinician time, and many people
are never assessed. Speech is an attractive complementary signal: it is cheap to record, can be collected remotely, and
depression changes it in measurable ways — reduced prosodic variation, slower speaking rate, longer pauses, and less precise and
less coordinated articulation, often attributed to psychomotor retardation (Cummins et al., 2015; Low et al., 2020).

Clinical speech is, however, among the most sensitive data that exist. A recording identifies the speaker through the voice and
exposes everything that was said, which in a mental-health interview includes symptoms, life events and other people. Removing
names from the transcript is not enough because the voice itself identifies; standard voice anonymisation (Tomashenko et al.,
2020) changes the very acoustic properties that carry the depression signal; and transcribing the audio discards the acoustics
altogether. Dumpala et al. (2021) therefore asked whether a *strongly reduced* acoustic representation — sine-wave speech, in
which only the trajectories and amplitudes of the first two or three formants survive — could keep the depression cues while
removing speaker identity and linguistic content. If it did, de-identified versions of clinical recordings could be shared for
research.

Since 2021 the field has also moved to large pretrained speech models (wav2vec 2.0, HuBERT, WavLM, XLS-R, Whisper, Parakeet)
as general-purpose front ends for paralinguistic tasks. Whether their embeddings carry depression information on DAIC-WOZ, how
much speaker identity they expose on natural and sine-wave speech, and whether speaker information is the reason why
depression models fail to generalise, are open practical questions.

### 1.1 Problem statement

Given an interview recording from DAIC-WOZ, decide whether the participant is depressed (PHQ-8 ≥ 10), using a representation
that (a) supports this decision on speakers never seen during training, and (b) prevents a third party from recovering the
speaker's identity or the spoken words. The specific problem studied here is whether the published solution — sine-wave speech
with speaker-embedding and vocal-tract-coordination models — achieves (a) and (b) when re-implemented and evaluated under a
strict, leakage-free protocol, and, where it does not, *why*.

### 1.2 Research questions

* **RQ1 (reproduction).** Can the sine-wave synthesis and Tables 1–4 / Figure 1 of Dumpala et al. be reproduced on DAIC-WOZ from
  the information in the paper?
* **RQ2 (validation).** Does the FVTC-CNN of Huang et al., on which the base paper's CNN branch is built, detect depression on
  DAIC-WOZ in its own whole-file setting?
* **RQ3 (extension).** Do modern self-supervised / ASR embeddings carry more transferable depression information than GE2E
  d-vectors, alone, fused, or fine-tuned?
* **RQ4 (privacy).** How much speaker and linguistic information does sine-wave speech leak to attackers that adapt to it?
* **RQ5 (diagnosis).** Is speaker memorisation the cause of the failure to generalise, and does removing speaker information
  (per-speaker normalisation, adversarial training) recover a depression signal?

## 2. Research objectives

1. Reproduce the base paper as faithfully as possible — sine-wave speech (F1, F2, F3, F1F2, F1F2F3), speaker identification
   (Table 1, Figure 1), depression detection with speaker embeddings, FVTC-Formants and their combination (Tables 2–3), and ASR
   word error rates (Table 4) — and document every deviation and its likely effect.
2. Implement and validate the FVTC-CNN of the supporting paper on DAIC-WOZ in its own setting (whole interview, four feature
   sets, 30-run protocol, grid and D-sweep).
3. Extract frozen embeddings from six pretrained speech models, compare them (geometry, similarity, separability), evaluate them
   with four classifiers under one protocol, fuse them, and test end-to-end fine-tuning.
4. Analyse the privacy–utility trade-off with stronger attackers than the paper: SSL speaker embeddings in matched and unmatched
   conditions and a modern ASR model.
5. Diagnose the failure of depression detection through follow-up stages: paper-faithful voicing, development-set
   hyper-parameter search, alternative selection rules and speaker-invariant training.
6. Keep everything reproducible: per-epoch training histories for every network, figures re-drawn from saved logs, independent
   verification of every run file and of every number quoted in the text.

<!-- pagebreak -->

## 3. Literature survey

### 3.1 Speech-based depression detection

Clinical observations of "depressed speech" — monotonous, slow, quiet, with long pauses — date back decades; Cummins et al.
(2015) review the acoustic correlates (prosody, source/voice quality, formants, spectral features) and the classification
methods used until 2015. Low et al. (2020) systematically review automated assessment of psychiatric disorders from speech and
note small datasets, heterogeneous protocols and rarely-tested generalisation as recurring problems.

* **Hand-crafted acoustic features.** Prosodic (F0, energy, rate), voice-quality (jitter, shimmer, glottal) and spectral
  (MFCC, formants) features with SVMs or GMMs; the AVEC challenges standardised feature sets (COVAREP, eGeMAPS).
* **Vocal tract coordination.** Williamson et al. (2013, 2016) model psychomotor retardation as reduced coordination between
  articulators: channel-delay correlation matrices of formant / MFCC contours at several time scales, summarised by their
  eigenvalue spectra. This won the AVEC 2013 and 2016 depression sub-challenges. Huang et al. (2020) replace the subsampled
  multi-scale matrix by the *full* delayed-correlation matrix (FVTC) and a dilated CNN (§5).
* **Deep learning.** DepAudioNet (Ma et al., 2016) combines a CNN and an LSTM on mel-spectrogram segments of DAIC-WOZ and
  introduced random sampling of segments to balance the classes; Al Hanai et al. (2018) model the interview as a sequence of
  question–answer pairs with audio and text LSTMs.
* **Pretrained speech models.** Wu et al. (2023) showed that self-supervised representations (wav2vec 2.0, HuBERT, WavLM)
  improve speech-based depression detection on DAIC-WOZ, with intermediate layers carrying most of the information.

### 3.2 The DAIC-WOZ corpus and the AVEC protocol

DAIC-WOZ (Gratch et al., 2014; DeVault et al., 2014) contains 189 semi-structured interviews between a participant and a
virtual interviewer ("Ellie"), with audio, transcripts with time stamps, and PHQ-8 scores. AVEC 2016 (Valstar et al., 2016)
and AVEC 2017 (Ringeval et al., 2017) defined the official speaker-disjoint train / development / test partitions
(107 / 35 / 47). About 28–30 % of participants are depressed (PHQ-8 ≥ 10). Because the test labels were released late and the
development set is small, many papers report results on the development set, often after selecting models on it; the
resulting numbers are optimistic. This project uses the test partition only once per final configuration.

### 3.3 Privacy in speech processing

Speech carries identity, gender, age, health and linguistic content (Nautsch et al., 2019). Protection approaches fall into
four groups, as summarised by Dumpala et al.: deletion of sensitive parts, encryption (secure computation on encrypted
features — computationally expensive), distributed / federated learning (data stay local), and anonymisation, i.e.
transforming the voice so that the speaker cannot be recognised while other information is kept (the VoicePrivacy
initiative, Tomashenko et al., 2020, evaluates anonymisation against attackers who know the method — "lazy-informed" and
"semi-informed" attackers). For health applications, anonymisation is double-edged: the speaker attributes it changes may be
the clinical signal. **Sine-wave speech** (Remez et al., 1981) keeps only the time-varying frequencies and amplitudes of the
first formants; naive listeners hear whistles, informed listeners can sometimes understand it, and listeners can still
identify familiar speakers from it (findings cited by Dumpala et al.). Dumpala et al. (2021) are, to our knowledge, the first
to use it as a machine-learning input for depression detection.

### 3.4 Self-supervised and large supervised speech models

wav2vec 2.0 (Baevski et al., 2020) learns by contrastive prediction of quantised latents of masked frames; HuBERT (Hsu et al.,
2021) predicts k-means cluster targets of masked frames; WavLM (Chen et al., 2022) adds denoising of overlapped and noisy speech
and leads the SUPERB benchmark (Yang et al., 2021) on speaker and paralinguistic tasks; XLS-R (Babu et al., 2022) scales
wav2vec 2.0 to 436 k hours in 128 languages; Whisper (Radford et al., 2023) is a supervised encoder–decoder trained on 680 k
hours of weakly-labelled audio; Parakeet (NVIDIA; FastConformer, Rekesh et al., 2023) is a CTC/TDT ASR family. Layer-wise
analyses consistently find speaker and acoustic information in lower–middle layers and phonetic/lexical information in upper
layers. These models encode speaker identity very strongly — which is useful for speaker verification but a confound for
clinical classification when every speaker contributes many samples with the same label.

### 3.5 Speaker-invariant and domain-adversarial learning

Ganin & Lempitsky (2015) introduced the gradient-reversal layer: a domain classifier is trained on the shared representation
while the encoder receives the negated gradient, so that the representation becomes uninformative about the domain. With the
speaker as the "domain", this yields speaker-adversarial training. Ravi et al. (2022) applied speaker disentanglement to
depression detection to preserve speaker privacy while detecting depression. A simpler alternative is per-speaker feature
normalisation, a long-standing technique in emotion recognition, which removes each speaker's mean and scale from the features
at the cost of needing several recordings of the test speaker.

### 3.6 Summary of the surveyed work

| Work | Data | Representation | Model | Reported result | Privacy considered | Evaluation caveat |
|---|---|---|---|---|---|---|
| Williamson et al. 2013/2016 | AVEC 2013 / DAIC-WOZ | VTC eigen-spectra (formants, MFCC) | GMM / regression | AVEC winners | no | challenge dev/test |
| Ma et al. 2016 (DepAudioNet) | DAIC-WOZ | mel-spectrogram | CNN + LSTM | dev F1(D) 0.52 | no | dev only |
| Al Hanai et al. 2018 | DAIC-WOZ | audio + text per Q–A | LSTM | F1 0.77 (audio+text) | no | – |
| Huang et al. 2020 [supporting] | SH2-FS, DAIC-WOZ | FVTC (FMT, SCF, MFCC, ΔMFCC) | dilated CNN | dev F1(D) 0.37–0.46 (mean of 30) | no | selection and report on dev |
| Dumpala et al. 2021 [base] | DAIC-WOZ | speech / sine-wave d-vectors + FVTC-Formants | DNN, CNN, fusion | test F1(D) 0.42 speech, 0.39 sine-F1F2F3 | speaker EER, WER | training protocol unreported |
| Ravi et al. 2022 | DAIC-WOZ | speaker-disentangled features | adversarial | – | speaker identity | – |
| Wu et al. 2023 | DAIC-WOZ | SSL layers (wav2vec 2.0, HuBERT, WavLM) | small classifiers | improved over hand-crafted | no | – |
| **This project** | DAIC-WOZ | speech + 5 sine-wave variants; d-vectors, FVTC, 6 SSL/ASR models | DNN, CNN, fusion, LR/SVM/RF/MLP, adversarial | test UAR 0.42–0.58 | matched + unmatched EER, Kaldi + Whisper WER | dev selection, test once, verified |

The "reported result" column repeats each paper's headline metric as published and is not directly comparable across rows
(different metrics, partitions and levels). Ma et al.'s and Al Hanai et al.'s numbers are quoted from their papers as commonly
cited and were not re-computed in this project.

### 3.7 Research gap

1. **Unverified privacy–utility claim.** The only machine-learning study of sine-wave speech for depression (Dumpala et al.)
   does not report its training protocol (optimiser, learning rate, epochs, model selection, evaluation level), so its utility
   claim cannot be checked without re-implementation.
2. **Weak threat model.** Privacy was measured only against attackers trained on natural speech (unmatched speaker ID) and a
   2015-era ASR; adaptive attackers (trained on sine-wave speech) and modern ASR were not tested.
3. **Optimistic evaluation in the building block.** The FVTC-CNN results on DAIC-WOZ are selected and reported on the same
   35-speaker development set, with F1(D) as the only selection metric — a metric that a trivial "everyone depressed"
   classifier maximises.
4. **No modern front ends.** Neither paper compares against self-supervised speech models, which now dominate paralinguistics.
5. **Speaker confound not addressed.** Segment-level training gives every speaker dozens of samples with the same label; whether
   models learn depression or speaker identity has not been tested for these pipelines, and speaker-invariant training has not
   been combined with sine-wave speech.

This project addresses each point: full re-implementation with a documented leakage-free protocol (1), matched attackers and
Whisper (2), test-set and UAR evaluation of the FVTC-CNN (3), six SSL/ASR models (4), and speaker probes plus speaker-invariant
training (5).

<!-- pagebreak -->

## 4. Base paper — Dumpala et al., SMM 2021

**Citation.** S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte, S. Oore. *Sine-wave speech and privacy-preserving depression
detection.* Proc. Workshop on Speech, Music and Mind (SMM) 2021, pp. 11–15, doi:10.21437/SMM.2021-3.

### 4.1 Objectives

The authors state two contributions: (a) applying state-of-the-art speaker classification to sine-wave speech and showing that
reducing the number of formants increasingly masks the speaker's identity, and (b) showing that sine-wave speech still allows
depression detection, "albeit with degradation in performance relative to using the original speech". A preliminary ASR
experiment analyses the linguistic content. The long-term aim is sharing de-identified versions of clinical recordings.

### 4.2 Methodology

* **Sine-wave speech (Sec. 3).** 16 kHz; STFT magnitude with a 1024-point FFT, 50 ms frames, 12.5 ms shift; F1–F3 by Praat LPC
  (50 ms / 12.5 ms); amplitude of each formant = spectrogram magnitude at the formant frequency; voiced/unvoiced decision from
  Harvest F0 with thresholding of rapid F0 changes; formants zero in unvoiced frames; one phase-corrected sinusoid per formant;
  sums for sine-F1F2 and sine-F1F2F3; multiplication by the loudness contour (Figure in §8.2).
* **Data (Sec. 4).** DAIC-WOZ, AVEC partitions 107 / 35 / 47; PHQ-8 ≥ 10 = depressed; each recording divided into
  non-overlapping segments of at least 5 s, contiguous short responses merged: 13 386 segments (7255 / 2548 / 3583).
* **Speaker classification (Sec. 5.1).** GE2E d-vectors (256-D) from a model trained on LibriSpeech + VoxCeleb1/2; 189
  speakers, 25 random training and 15 test segments each; logistic regression and a DNN (128-64-128, ReLU); EER; matched
  (train and test on the same representation) and unmatched (train on speech, test on sine-wave speech) conditions.
* **Depression detection (Sec. 5.2).** Three models on each segment: a DNN (3 × 128, ReLU) on d-vectors ("Spk-Emb"), the dilated
  CNN of Huang et al. on segment-level FVTC-Formants (3 formants → 9 × (D+1)), and a combined network that concatenates the DNN
  branch (128) and the CNN branch and classifies with a 2-unit softmax (paper Fig. 2).
* **ASR (Sec. 5.3).** Kaldi ASpIRE chain model on the 7255 training segments; WER with substitutions, insertions, deletions.

![Base-paper architecture as described in the text and Fig. 2 of Dumpala et al. (redrawn).](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/base_paper_architecture.png)

### 4.3 Findings [Paper]

| Experiment | Speech | sine-F1 | sine-F2 | sine-F3 | sine-F1F2 | sine-F1F2F3 |
|---|---|---|---|---|---|---|
| Table 1 matched EER %, LR / DNN | 1.29 / 0.97 | 15.57 / 15.01 | 21.02 / 20.72 | 24.76 / 24.29 | 12.42 / 11.98 | 8.05 / 7.61 |
| Table 1 unmatched EER %, LR / DNN | – | 46.26 / 46.03 | 47.09 / 46.94 | 49.15 / 48.98 | 43.25 / 43.09 | 40.38 / 40.15 |
| Table 2 Spk-Emb DNN F1(D) / F1(C) / Acc | .32 / .74 / .63 | .00 / .82 / .58 | .00 / .82 / .58 | .00 / .82 / .58 | .12 / .73 / .57 | .26 / .73 / .60 |
| Table 2 FVTC CNN F1(D) / F1(C) / Acc | .41 / .78 / .68 | .00 / .82 / .58 | .00 / .82 / .58 | .00 / .82 / .58 | .32 / .74 / .62 | .38 / .75 / .65 |
| Table 3 combined F1(D) / F1(C) / Acc | .42 / .80 / .70 | – | – | – | .33 / .75 / .63 | .39 / .77 / .67 |
| Table 4 Kaldi WER % | 20.87 | 99.06 | 99.63 | 99.69 | 98.44 | 97.66 |

The authors conclude that sine-F1F2F3 keeps most of the depression information (combined F1(D) 0.39 vs 0.42 on speech), that
single formants lose it, and that sine-wave speech suppresses speaker identification (more strongly with fewer formants) and
speech recognition (WER ≈ 98–100 %).

### 4.4 What the paper does not specify

Optimiser, learning rate, number of epochs, batch size, early stopping and model-selection criterion; class balancing; whether
the depression metrics are computed per segment or per participant; the number of runs; the LR regularisation and EER trial
definition; the exact segmentation algorithm; the FVTC delay range D and normalisation for 5-s segments. The collapsed rows of
Table 2 (F1(C) = 0.82 with accuracy 0.58) are internally inconsistent: an "all control" classifier with F1(C) = 0.82 implies
about 70 % controls and therefore an accuracy of about 0.70. All our choices for these gaps are listed in §8 and in
`ASSUMPTIONS.md`.

## 5. Supporting paper — Huang, Epps & Joachim, ICASSP 2020

**Citation.** Z. Huang, J. Epps, D. Joachim. *Exploiting vocal tract coordination using dilated CNNs for depression detection
in naturalistic environments.* Proc. IEEE ICASSP 2020, pp. 6549–6553.

### 5.1 Contribution

Classical VTC features (Williamson et al.) build a channel-delay correlation matrix from delays subsampled at four time scales,
then take eigenvalues; this samples some correlations repeatedly, misses others and introduces discontinuities. Huang et al.
instead keep **every** delayed correlation of every feature pair (full VTC, FVTC) and let a CNN with four parallel *dilated*
convolutions — one per time scale — learn which delays matter.

### 5.2 Method

* Normalised delayed correlation (Eq. 1): r^d_ij = Σ_t x_i[t] x_j[t+d] / √(r^0_ii r^0_jj); R_ij = [r^0_ij … r^D_ij] (Eq. 4);
  the K² rows stacked into a K² × (D+1) matrix (Eq. 5).
* Features: 3 formants (FMT), 13 spectral centroid frequencies (SCF), 16 MFCCs, 16 ΔMFCCs; transcript-based voice activity
  detection on DAIC-WOZ; one matrix per interview.
* CNN (Fig. 2): four parallel Conv 15 × 1 with dilation 1, 3, 7, 15 (32 filters each) → concatenation (128) → BN, LeakyReLU,
  max-pooling → Conv_5 3 × 1 stride 2 → BN, LeakyReLU, dropout → Conv_6 3 × 1 stride 2 → BN, LeakyReLU → flatten (384) →
  FC 32 → FC 32 (ReLU, ℓ2 0.01) → 2-way softmax.
* Training on DAIC-WOZ: Adam, seed 7, batch 107 (the whole training set), up to 200 epochs, early stopping on development F1(D)
  with patience 50, empirically set class weights; grid lr {1e-3 … 1e-6} × dropout {0.2, 0.3, 0.4}; D-sweep D = 20 … 100.
  Models are trained on train and **evaluated on the development set** (35 speakers).

![FVTC matrix and dilated CNN of Huang et al. (redrawn from their Fig. 2).](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/fvtc_cnn_architecture.png)

### 5.3 Findings [Paper] and role in this project

Best-of-grid development F1(D) 0.615 (FMT), 0.500 (SCF), 0.700 (MFCC), 0.588 (ΔMFCC); mean of 30 runs F1(D) / UAR: FMT
0.46 / 0.656, SCF 0.42 / 0.646, MFCC 0.40 / 0.633, ΔMFCC 0.37 / 0.595. Smaller D was sufficient for MFCCs.

The supporting paper matters to this project in two ways: (1) the base paper's CNN branch *is* Huang's dilated CNN applied to
segment-level formant FVTC, so its correctness is a prerequisite of Tables 2–3; (2) its DAIC-WOZ protocol (batch 107, lr 3e-5,
dropout 0.4, F1(D) early stopping) is the only published training recipe for this architecture, and we adopted its learning
rate for the base-paper models where Dumpala et al. are silent. We therefore validated it separately in its own setting (§12).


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

![Proposed and implemented pipeline. Blue: base and supporting paper components; orange: our extensions; red: privacy evaluation.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/pipeline_overall.png)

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

![Research workflow: each stage was motivated by the failure analysis of the previous one.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/research_workflow.png)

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

![Leakage-free protocol used by every study.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/evaluation_protocol.png)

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

![Sine-wave synthesis chain as implemented.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/sinewave_synthesis.png)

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

![SSL extension pipeline.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/ssl_pipeline.png)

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

![Stage 3 architecture: per-speaker normalisation arm and gradient-reversal adversary.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/stage3_speaker_invariant.png)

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


<!-- pagebreak -->

## 10. Training and validation curves

Every deep-learning run in this project stores its full per-epoch history (train and validation loss, accuracy, F1(D),
macro-F1, UAR, learning rate, selected epoch, early-stopping epoch); every curve below is re-drawn from those JSON logs.
Curves are mean ± std over seeds. Dashed line = epoch selected on the validation (dev) set; dotted line = early stop.

![Main paper, speaker-embedding DNN on speech (5 seeds). Training loss falls to zero and training accuracy reaches 1.0 within ~30 epochs, while the validation loss rises from the first epoch and validation UAR stays below 0.5: the network memorises the 107 training speakers.](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/curves/speech_dnn.png)

![Main paper, FVTC-Formants dilated CNN on speech (5 seeds).](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/curves/speech_cnn.png)

![Main paper, combined network (Fig. 2) on sine-F1F2F3 (5 seeds).](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/curves/sine_F1F2F3_combined.png)

![Main paper, speaker-embedding DNN on sine-F1F2F3: train accuracy saturates near 0.80 rather than 1.0 — less speaker information to memorise.](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/curves/sine_F1F2F3_dnn.png)

![Supporting paper, FVTC-CNN (formants, whole files, batch 107; 30 runs). One optimisation step per epoch: training only starts to move after ~40 epochs, after which the dev loss rises and dev UAR drifts below 0.5.](/home/lokesh/DAIC-WOZ-Depression/results/fvtc_cnn/figures/curves/table2_fmt.png)

![SSL: MLP on frozen WavLM layer-10 embeddings (5 seeds). Early stopping after a few epochs; the validation loss is lowest within the first epochs.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/curves/mlp_wavlm.png)

![SSL fine-tuning of WavLM-base+ (seed 0): one epoch is enough to reach 93 % training accuracy; validation loss rises from 3.1 to 5.6 and validation UAR stays at 0.42–0.46.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/curves/finetune_wavlm_s0.png)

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

**Table 1 — speaker classification EER (%) (rule E, computed before takeover; see ASSUMPTIONS §5)**

| Representation | matched LR | matched DNN | paper LR/DNN | unmatched LR | unmatched DNN | paper LR/DNN |
|---|---|---|---|---|---|---|
| Speech | 2.72 | 1.14 | 1.29/0.97 | – | – | –/– |
| sine-F1 | 23.96 | 22.65 | 15.57/15.01 | 43.27 | 44.44 | 46.26/46.03 |
| sine-F2 | 33.49 | 35.96 | 21.02/20.72 | 47.00 | 50.08 | 47.09/46.94 |
| sine-F3 | 25.65 | 26.02 | 24.76/24.29 | 46.93 | 48.05 | 49.15/48.98 |
| sine-F1F2 | 19.57 | 17.09 | 12.42/11.98 | 36.81 | 40.00 | 43.25/43.09 |
| sine-F1F2F3 | 15.13 | 12.48 | 8.05/7.61 | 31.64 | 38.42 | 40.38/40.15 |

![Matched-condition EER: this work (pre-takeover rule-E run, unstandardised d-vectors) vs paper.](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/table1_matched_eer.png)

![Unmatched-condition EER (attacker trained on speech).](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/table1_unmatched_eer.png)

![Figure 1 reproduction: t-SNE of d-vectors of 8 speakers, speech (left) vs sine-F1F2F3 (right).](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/figure1_tsne.png)

**Comparison.** The qualitative findings are reproduced: speech is almost perfectly identifiable; sine-wave speech much
less; identifiability grows with the number of formants (F1F2F3 < F1F2 < single formants); the unmatched condition is
close to chance. Our matched EERs are higher than the paper's (e.g. sine-F1F2F3 12.5–15.1 % vs 7.6–8.1 %) and F2/F3 are
swapped. Part of the gap is due to input scaling: with standardised d-vectors (§13) the same split gives
0.58 % (speech), 9.5 % (sine-F1F2F3) and 21.0 % (sine-F1), much closer to the paper's 1.29 / 8.05 / 15.57 %. The remaining
differences are plausibly due to the speaker encoder (Resemblyzer vs the authors' LibriSpeech+VoxCeleb GE2E), the voicing
detector (pYIN vs Harvest) and the unspecified EER trial definition.

### 11.2 Tables 2 and 3 — depression detection [Reproduced: not reproduced]

**segment level**

| Representation | Model | seeds | F1(D) | F1(C) | Acc | UAR | AUC | paper F1(D)/F1(C)/Acc | Δ F1(D) | earlier 3-seed run F1(D)/F1(C)/Acc |
|---|---|---|---|---|---|---|---|---|---|---|
| Speech | Spk-Emb DNN | 5 | 0.18±0.03 | 0.67±0.06 | 0.54±0.06 | 0.43±0.02 | 0.39±0.02 | 0.32/0.74/0.63 | -0.14 | 0.17/0.66/0.52 |
| Speech | FVTC-Formants dilated CNN | 5 | 0.27±0.02 | 0.68±0.02 | 0.56±0.02 | 0.48±0.00 | 0.46±0.01 | 0.41/0.78/0.68 | -0.14 | 0.27/0.68/0.56 |
| Speech | Combined (Fig. 2) | 5 | 0.20±0.02 | 0.64±0.05 | 0.51±0.05 | 0.42±0.02 | 0.38±0.02 | 0.42/0.80/0.70 | -0.22 | 0.21/0.68/0.55 |
| sine-F1 | Spk-Emb DNN | 5 | 0.26±0.02 | 0.73±0.03 | 0.61±0.03 | 0.50±0.01 | 0.50±0.01 | 0.00/0.82/0.58 | +0.26 | 0.27/0.71/0.59 |
| sine-F1 | FVTC-Formants dilated CNN | 5 | 0.27±0.01 | 0.71±0.01 | 0.58±0.01 | 0.49±0.00 | 0.47±0.01 | 0.00/0.82/0.58 | +0.27 | 0.28/0.69/0.56 |
| sine-F1 | Combined (Fig. 2) | 5 | 0.28±0.03 | 0.72±0.03 | 0.60±0.03 | 0.50±0.00 | 0.50±0.00 | – | – | 0.25/0.75/0.63 |
| sine-F2 | Spk-Emb DNN | 5 | 0.27±0.02 | 0.72±0.02 | 0.60±0.02 | 0.50±0.00 | 0.49±0.00 | 0.00/0.82/0.58 | +0.27 | 0.26/0.73/0.61 |
| sine-F2 | FVTC-Formants dilated CNN | 5 | 0.28±0.01 | 0.71±0.01 | 0.59±0.01 | 0.50±0.01 | 0.49±0.01 | 0.00/0.82/0.58 | +0.28 | 0.27/0.71/0.59 |
| sine-F2 | Combined (Fig. 2) | 5 | 0.29±0.01 | 0.69±0.02 | 0.57±0.01 | 0.50±0.00 | 0.49±0.01 | – | – | 0.29/0.69/0.57 |
| sine-F3 | Spk-Emb DNN | 5 | 0.21±0.05 | 0.73±0.02 | 0.60±0.02 | 0.47±0.01 | 0.44±0.02 | 0.00/0.82/0.58 | +0.21 | 0.16/0.75/0.62 |
| sine-F3 | FVTC-Formants dilated CNN | 5 | 0.26±0.01 | 0.70±0.01 | 0.58±0.01 | 0.48±0.00 | 0.47±0.01 | 0.00/0.82/0.58 | +0.26 | 0.27/0.70/0.58 |
| sine-F3 | Combined (Fig. 2) | 5 | 0.25±0.01 | 0.69±0.01 | 0.57±0.01 | 0.47±0.00 | 0.46±0.01 | – | – | 0.27/0.68/0.55 |
| sine-F1F2 | Spk-Emb DNN | 5 | 0.33±0.01 | 0.80±0.02 | 0.69±0.02 | 0.56±0.01 | 0.55±0.01 | 0.12/0.73/0.57 | +0.21 | 0.33/0.81/0.70 |
| sine-F1F2 | FVTC-Formants dilated CNN | 5 | 0.30±0.02 | 0.71±0.02 | 0.59±0.02 | 0.51±0.01 | 0.51±0.01 | 0.32/0.74/0.62 | -0.02 | 0.31/0.69/0.57 |
| sine-F1F2 | Combined (Fig. 2) | 5 | 0.31±0.01 | 0.75±0.04 | 0.63±0.04 | 0.53±0.01 | 0.52±0.01 | 0.33/0.75/0.63 | -0.02 | 0.31/0.74/0.62 |
| sine-F1F2F3 | Spk-Emb DNN | 5 | 0.30±0.01 | 0.78±0.03 | 0.66±0.03 | 0.54±0.02 | 0.51±0.01 | 0.26/0.73/0.60 | +0.04 | 0.28/0.80/0.68 |
| sine-F1F2F3 | FVTC-Formants dilated CNN | 5 | 0.29±0.01 | 0.68±0.01 | 0.56±0.01 | 0.49±0.01 | 0.48±0.01 | 0.38/0.75/0.65 | -0.09 | 0.28/0.70/0.57 |
| sine-F1F2F3 | Combined (Fig. 2) | 5 | 0.28±0.01 | 0.76±0.03 | 0.64±0.04 | 0.52±0.01 | 0.48±0.01 | 0.39/0.77/0.67 | -0.11 | 0.31/0.74/0.63 |

**participant (vote) level**

| Representation | Model | seeds | F1(D) | F1(C) | Acc | UAR | AUC | paper F1(D)/F1(C)/Acc | Δ F1(D) | earlier 3-seed run F1(D)/F1(C)/Acc |
|---|---|---|---|---|---|---|---|---|---|---|
| Speech | Spk-Emb DNN | 5 | 0.17±0.10 | 0.70±0.04 | 0.56±0.03 | 0.45±0.01 | 0.41±0.04 | 0.32/0.74/0.63 | -0.15 | 0.17/0.68/0.55 |
| Speech | FVTC-Formants dilated CNN | 5 | 0.15±0.10 | 0.78±0.03 | 0.66±0.04 | 0.50±0.03 | 0.40±0.03 | 0.41/0.78/0.68 | -0.26 | 0.04/0.79/0.66 |
| Speech | Combined (Fig. 2) | 5 | 0.28±0.07 | 0.71±0.02 | 0.59±0.01 | 0.50±0.03 | 0.44±0.03 | 0.42/0.80/0.70 | -0.14 | 0.21/0.71/0.58 |
| sine-F1 | Spk-Emb DNN | 5 | 0.21±0.04 | 0.81±0.03 | 0.69±0.03 | 0.54±0.01 | 0.44±0.01 | 0.00/0.82/0.58 | +0.21 | 0.20/0.78/0.65 |
| sine-F1 | FVTC-Formants dilated CNN | 5 | 0.00±0.00 | 0.82±0.01 | 0.69±0.01 | 0.49±0.01 | 0.43±0.04 | 0.00/0.82/0.58 | +0.00 | 0.04/0.82/0.70 |
| sine-F1 | Combined (Fig. 2) | 5 | 0.09±0.05 | 0.80±0.02 | 0.67±0.02 | 0.50±0.01 | 0.43±0.02 | – | – | 0.04/0.82/0.70 |
| sine-F2 | Spk-Emb DNN | 5 | 0.12±0.01 | 0.82±0.03 | 0.70±0.04 | 0.52±0.03 | 0.46±0.02 | 0.00/0.82/0.58 | +0.12 | 0.09/0.83/0.72 |
| sine-F2 | FVTC-Formants dilated CNN | 5 | 0.15±0.05 | 0.82±0.02 | 0.71±0.03 | 0.53±0.03 | 0.50±0.03 | 0.00/0.82/0.58 | +0.15 | 0.12/0.82/0.70 |
| sine-F2 | Combined (Fig. 2) | 5 | 0.16±0.05 | 0.81±0.03 | 0.69±0.04 | 0.52±0.03 | 0.49±0.04 | – | – | 0.19/0.78/0.66 |
| sine-F3 | Spk-Emb DNN | 5 | 0.17±0.05 | 0.80±0.02 | 0.68±0.02 | 0.51±0.02 | 0.40±0.01 | 0.00/0.82/0.58 | +0.17 | 0.19/0.81/0.69 |
| sine-F3 | FVTC-Formants dilated CNN | 5 | 0.17±0.04 | 0.79±0.03 | 0.67±0.03 | 0.51±0.02 | 0.46±0.05 | 0.00/0.82/0.58 | +0.17 | 0.19/0.78/0.66 |
| sine-F3 | Combined (Fig. 2) | 5 | 0.23±0.09 | 0.77±0.02 | 0.65±0.03 | 0.52±0.04 | 0.40±0.01 | – | – | 0.27/0.74/0.62 |
| sine-F1F2 | Spk-Emb DNN | 5 | 0.32±0.02 | 0.83±0.02 | 0.73±0.03 | 0.58±0.02 | 0.50±0.00 | 0.12/0.73/0.57 | +0.20 | 0.32/0.83/0.73 |
| sine-F1F2 | FVTC-Formants dilated CNN | 5 | 0.13±0.16 | 0.83±0.02 | 0.71±0.03 | 0.53±0.04 | 0.47±0.03 | 0.32/0.74/0.62 | -0.19 | 0.22/0.82/0.70 |
| sine-F1F2 | Combined (Fig. 2) | 5 | 0.29±0.03 | 0.78±0.06 | 0.67±0.07 | 0.54±0.04 | 0.47±0.02 | 0.33/0.75/0.63 | -0.04 | 0.28/0.79/0.67 |
| sine-F1F2F3 | Spk-Emb DNN | 5 | 0.31±0.02 | 0.81±0.02 | 0.70±0.03 | 0.57±0.01 | 0.45±0.01 | 0.26/0.73/0.60 | +0.05 | 0.25/0.82/0.71 |
| sine-F1F2F3 | FVTC-Formants dilated CNN | 5 | 0.10±0.09 | 0.82±0.02 | 0.69±0.03 | 0.51±0.03 | 0.41±0.05 | 0.38/0.75/0.65 | -0.28 | 0.07/0.82/0.70 |
| sine-F1F2F3 | Combined (Fig. 2) | 5 | 0.22±0.01 | 0.78±0.04 | 0.66±0.05 | 0.52±0.03 | 0.42±0.01 | 0.39/0.77/0.67 | -0.17 | 0.27/0.77/0.65 |

Reference: predicting 'control' for everything on TEST gives segment Acc 0.740, participant Acc 0.702, F1(D)=0, UAR=0.50.

![Combined network, F1(D) on TEST: this work (segment and participant level) vs paper. The paper's Table 3 reports only speech, sine-F1F2 and sine-F1F2F3.](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/bars_combined_F1_D.png)

![Speaker-embedding DNN, F1(D) on TEST vs paper (the paper's 0.00 for single formants appears as no bar).](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/bars_dnn_F1_D.png)

![FVTC CNN, F1(D) on TEST vs paper (the paper's 0.00 for single formants appears as no bar).](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/bars_cnn_F1_D.png)

![ROC and precision-recall curves of the combined network on TEST segments (probabilities averaged over 5 seeds).](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/roc_pr_combined.png)

![Confusion matrix, combined network on sine-F1F2F3, TEST participants.](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/confusion/sine_F1F2F3_combined_participant.png)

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

**Table 4 — ASR word error rate (%) [Reproduced: Kaldi ASpIRE; New: Whisper-small]**

1500 complete training-participant turns (1.91 h, 21 553 reference words); see experiments/README.md for the deviation from the paper's 7255 segments.

| Representation | paper WER / Sub / Ins / Del | Kaldi ASpIRE WER / Sub / Ins / Del | Δ WER | Whisper-small WER / Sub / Ins / Del |
|---|---|---|---|---|
| Speech | 20.87 / 8.38 / 2.02 / 10.47 | 21.09 / 9.14 / 3.09 / 8.86 | +0.22 | 11.93 / 3.96 / 1.04 / 6.93 |
| sine-F1 | 99.06 / 6.59 / 0.00 / 92.47 | 99.91 / 0.73 / 0.00 / 99.17 | +0.85 | 98.86 / 5.85 / 0.00 / 93.01 |
| sine-F2 | 99.63 / 6.62 / 0.00 / 93.01 | 99.94 / 0.69 / 0.00 / 99.25 | +0.31 | 99.48 / 6.44 / 0.59 / 92.45 |
| sine-F3 | 99.69 / 6.63 / 0.00 / 93.06 | 100.00 / 0.00 / 0.00 / 100.00 | +0.31 | 100.12 / 6.19 / 1.24 / 92.68 |
| sine-F1F2 | 98.44 / 6.51 / 0.00 / 91.93 | 98.79 / 4.10 / 0.01 / 94.68 | +0.35 | 103.04 / 41.11 / 16.83 / 45.11 |
| sine-F1F2F3 | 97.66 / 6.57 / 0.00 / 91.08 | 98.35 / 4.14 / 0.00 / 94.21 | +0.69 | 88.48 / 42.35 / 14.31 / 31.82 |

Whisper-small examples on sine-F1F2F3 (reference → hypothesis):

* "i have a four and a half year old son i have a seven year old daughter and i also have a twenty three year old" → "you"
* "you know i just that's the only thing i remember graduating you know and my family there and to support me" → "you know what i mean that's why i'm here remember i'm right here you know what i mean i'm here this is for me"
* "the life that she's living right now and the things that she's going through" → "the life is living right now and the things that she's always doing"
* "and we got into an argument because you know how your kids sometimes don't want to hear it you know" → "you know without a school i would be done you know i just want to hear it you know"
* "hear the stuff that you're saying even though it's true or" → "you"

![WER of Kaldi ASpIRE (paper and this work) and Whisper-small on speech and sine-wave speech.](/home/lokesh/DAIC-WOZ-Depression/results/privacy/figures/wer.png)

**Comparison.** Table 4 is reproduced closely: Kaldi ASpIRE gives 21.1 % WER on speech (paper 20.9 %) and 98.4–100 % on
sine-wave speech (paper 97.7–99.7 %), with almost only deletions and no insertions, and the same ordering
(F1F2F3 < F1F2 < single formants). The remaining differences are within what the different evaluation units
(1500 complete turns vs 7255 segments) and text normalisation can explain.

<!-- pagebreak -->

## 12. Results: FVTC-CNN validation (supporting paper)

**Table 1 analogue: best configuration of the lr × dropout grid (3 runs each)**

| Features | paper dev F1(D) / Acc | best dev F1(D) | its Acc | lr | dropout | same config: test F1(D) / Acc | grid mean dev F1(D) |
|---|---|---|---|---|---|---|---|
| Formants | 0.615 / 85.7% | 0.522 | 37.1% | 0.001 | 0.2 | 0.467 / 31.9% | 0.368 |
| SCF | 0.500 / 82.9% | 0.632 | 80.0% | 0.001 | 0.2 | 0.214 / 53.2% | 0.438 |
| MFCCs | 0.700 / 82.9% | 0.550 | 48.6% | 1e-05 | 0.2 | 0.417 / 40.4% | 0.400 |
| delta MFCCs | 0.588 / 80.0% | 0.522 | 37.1% | 0.001 | 0.2 | 0.475 / 34.0% | 0.363 |

Chance-level F1(D) on dev (predict all depressed): 0.511 for 12/35 depressed; Huang quote 0.286 (F1 of a random 50/50 guesser with prevalence 12/35 ≈ 0.41). Selecting the maximum over 54 runs on the 35-speaker dev set is strongly optimistic.

**Table 2 analogue: lr 3e-5, dropout 0.4, D = 100, 30 runs (mean ± std)**

| Features | paper F1(D)/F1(H)/Acc/UAR (dev) | dev F1(D) | dev F1(H) | dev Acc | dev UAR | test F1(D) | test F1(H) | test Acc | test UAR | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| Formants | 0.46/0.82/73.5%/0.656 | 0.44±0.14 | 0.25±0.27 | 41.05±9.74% | 0.50±0.06 | 0.40±0.11 | 0.23±0.27 | 37.52±11.76% | 0.49±0.03 | 59 |
| SCF | 0.42/0.78/69.6%/0.646 | 0.43±0.16 | 0.36±0.31 | 47.52±14.01% | 0.53±0.05 | 0.32±0.19 | 0.32±0.31 | 40.71±14.83% | 0.47±0.07 | 43 |
| MFCCs | 0.40/0.84/74.8%/0.633 | 0.34±0.23 | 0.45±0.30 | 50.57±11.90% | 0.52±0.04 | 0.28±0.21 | 0.45±0.31 | 48.37±15.05% | 0.50±0.05 | 43 |
| delta MFCCs | 0.37/0.77/75.2%/0.595 | 0.37±0.17 | 0.43±0.32 | 49.81±13.50% | 0.52±0.04 | 0.28±0.19 | 0.41±0.34 | 45.96±15.41% | 0.48±0.04 | 48 |

**Extension: same as Table 2 but early stopping on dev UAR instead of F1(D) (30 runs)**

| Features | dev F1(D) | dev UAR | test F1(D) | test F1(H) | test Acc | test UAR | test AUC |
|---|---|---|---|---|---|---|---|
| Formants | 0.36±0.23 | 0.52±0.04 | 0.29±0.21 | 0.34±0.38 | 45.04±18.65% | 0.49±0.02 | 0.49±0.06 |
| SCF | 0.38±0.21 | 0.55±0.06 | 0.25±0.22 | 0.41±0.36 | 46.74±16.54% | 0.48±0.05 | 0.45±0.10 |
| MFCCs | 0.29±0.24 | 0.54±0.04 | 0.22±0.20 | 0.58±0.27 | 54.33±14.60% | 0.50±0.04 | 0.45±0.06 |
| delta MFCCs | 0.33±0.19 | 0.54±0.03 | 0.23±0.20 | 0.50±0.36 | 52.62±17.28% | 0.50±0.02 | 0.44±0.04 |

**Figure 3 analogue: effect of D (mean dev / test F1(D) over 6 runs)**

| Features | D=20 | D=30 | D=40 | D=50 | D=60 | D=70 | D=80 | D=90 | D=100 |
|---|---|---|---|---|---|---|---|---|---|
| Formants | 0.21 / 0.17 | 0.40 / 0.33 | 0.26 / 0.24 | 0.42 / 0.36 | 0.49 / 0.42 | 0.48 / 0.41 | 0.41 / 0.35 | 0.46 / 0.42 | 0.42 / 0.42 |
| SCF | 0.31 / 0.26 | 0.52 / 0.46 | 0.32 / 0.17 | 0.40 / 0.35 | 0.37 / 0.29 | 0.40 / 0.23 | 0.47 / 0.41 | 0.41 / 0.27 | 0.47 / 0.29 |
| MFCCs | 0.37 / 0.28 | 0.29 / 0.21 | 0.35 / 0.31 | 0.53 / 0.45 | 0.40 / 0.35 | 0.51 / 0.40 | 0.36 / 0.25 | 0.34 / 0.24 | 0.44 / 0.36 |
| delta MFCCs | 0.28 / 0.26 | 0.27 / 0.12 | 0.39 / 0.30 | 0.52 / 0.44 | 0.45 / 0.36 | 0.49 / 0.39 | 0.35 / 0.28 | 0.35 / 0.31 | 0.43 / 0.34 |

**Extension: file length T (evaluation files truncated to the first T s of participant speech)**

| Features | T=10s | T=20s | T=30s | T=60s | T=120s | T=240s |
|---|---|---|---|---|---|---|
| Formants | 0.42 / 0.32 | 0.50 / 0.34 | 0.48 / 0.40 | 0.48 / 0.40 | 0.47 / 0.37 | 0.36 / 0.36 |
| SCF | 0.47 / 0.38 | 0.44 / 0.38 | 0.44 / 0.33 | 0.40 / 0.33 | 0.30 / 0.29 | 0.28 / 0.26 |
| MFCCs | 0.48 / 0.45 | 0.46 / 0.41 | 0.45 / 0.35 | 0.45 / 0.38 | 0.43 / 0.36 | 0.42 / 0.35 |
| delta MFCCs | 0.38 / 0.38 | 0.43 / 0.36 | 0.39 / 0.34 | 0.43 / 0.35 | 0.43 / 0.36 | 0.38 / 0.35 |

![FVTC-CNN, F1(D) mean of 30 runs: paper (dev) vs this work (dev and test).](/home/lokesh/DAIC-WOZ-Depression/results/fvtc_cnn/figures/table2_f1d.png)

![FVTC-CNN, UAR mean of 30 runs: paper (dev) vs this work.](/home/lokesh/DAIC-WOZ-Depression/results/fvtc_cnn/figures/table2_uar.png)

![Effect of the number of delays D (6 runs per point).](/home/lokesh/DAIC-WOZ-Depression/results/fvtc_cnn/figures/dsweep.png)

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

**Representation selected on dev**

| Model | checkpoint | hidden states × dim | selected layer | pooling | normalisation | feature dim | dev UAR (probe) |
|---|---|---|---|---|---|---|---|
| wav2vec 2.0 | facebook/wav2vec2-base | 13 × 768 | layer 12 | mean | z | 768 | 0.498 |
| HuBERT | facebook/hubert-base-ls960 | 13 × 768 | layer 10 | mean | z | 768 | 0.473 |
| WavLM | microsoft/wavlm-base-plus | 13 × 768 | layer 10 | mean | z | 768 | 0.527 |
| XLSR | facebook/wav2vec2-xls-r-300m | 25 × 1024 | layer 23 | mean | l2+z | 1024 | 0.496 |
| Whisper | openai/whisper-small | 13 × 768 | layer 10 | mean+std | z | 1536 | 0.546 |
| Parakeet | nvidia/parakeet-ctc-0.6b | 25 × 1024 | layer 22 | mean | z | 1024 | 0.566 |
| GE2E d-vector (ref.) | Resemblyzer VoiceEncoder | 1 × 256 | layer 0 | mean | z | 256 | 0.384 |

**Consolidated comparison — TEST, segment level**

| Model | Embedding dim | Classifier | Accuracy | Precision (D) | Recall (D) | F1 (Depression) | UAR | AUC | dev UAR |
|---|---|---|---|---|---|---|---|---|---|
| wav2vec 2.0 | 768 | LR (0.001) | 0.544 | 0.258 | 0.404 | 0.315 | 0.499 | 0.487 | 0.512 |
| wav2vec 2.0 | 768 | SVM (0.1) | 0.569 | 0.260 | 0.357 | 0.301 | 0.501 | 0.501 | 0.508 |
| wav2vec 2.0 | 768 | RF ((16, 'sqrt')) | 0.677±0.001 | 0.247±0.007 | 0.118±0.004 | 0.160±0.005 | 0.496±0.002 | 0.515±0.004 | 0.491 |
| wav2vec 2.0 | 768 | MLP (0.0) | 0.533±0.011 | 0.245±0.015 | 0.386±0.053 | 0.299±0.026 | 0.485±0.016 | 0.472±0.020 | 0.517 |
| HuBERT | 768 | LR (0.0001) | 0.469 | 0.246 | 0.506 | 0.331 | 0.481 | 0.480 | 0.546 |
| HuBERT | 768 | SVM (0.1) | 0.507 | 0.258 | 0.478 | 0.335 | 0.497 | 0.489 | 0.554 |
| HuBERT | 768 | RF ((8, 'sqrt')) | 0.628±0.003 | 0.303±0.005 | 0.331±0.007 | 0.316±0.006 | 0.532±0.004 | 0.495±0.001 | 0.562 |
| HuBERT | 768 | MLP (0.0) | 0.529±0.011 | 0.271±0.008 | 0.482±0.018 | 0.347±0.010 | 0.514±0.010 | 0.500±0.011 | 0.494 |
| WavLM | 768 | LR (0.0001) | 0.528 | 0.280 | 0.519 | 0.363 | 0.525 | 0.519 | 0.561 |
| WavLM | 768 | SVM (0.1) | 0.527 | 0.273 | 0.494 | 0.352 | 0.516 | 0.513 | 0.559 |
| WavLM | 768 | RF ((8, 'sqrt')) | 0.638±0.003 | 0.319±0.004 | 0.346±0.006 | 0.332±0.005 | 0.543±0.003 | 0.518±0.003 | 0.578 |
| WavLM | 768 | MLP (0.01) | 0.594±0.018 | 0.309±0.011 | 0.458±0.055 | 0.368±0.024 | 0.550±0.012 | 0.554±0.014 | 0.532 |
| XLSR | 1024 | LR (0.001) | 0.585 | 0.289 | 0.411 | 0.339 | 0.528 | 0.527 | 0.518 |
| XLSR | 1024 | SVM (1.0) | 0.578 | 0.272 | 0.373 | 0.315 | 0.512 | 0.507 | 0.523 |
| XLSR | 1024 | RF ((8, 'sqrt')) | 0.682±0.002 | 0.266±0.012 | 0.127±0.008 | 0.172±0.010 | 0.502±0.004 | 0.486±0.001 | 0.502 |
| XLSR | 1024 | MLP (0.0) | 0.529±0.017 | 0.273±0.004 | 0.487±0.035 | 0.349±0.010 | 0.516±0.005 | 0.518±0.005 | 0.531 |
| Whisper | 1536 | LR (0.0001) | 0.526 | 0.261 | 0.452 | 0.331 | 0.502 | 0.487 | 0.557 |
| Whisper | 1536 | SVM (0.1) | 0.503 | 0.251 | 0.462 | 0.326 | 0.490 | 0.488 | 0.559 |
| Whisper | 1536 | RF ((8, 'sqrt')) | 0.669±0.003 | 0.327±0.002 | 0.260±0.007 | 0.290±0.004 | 0.536±0.000 | 0.484±0.001 | 0.578 |
| Whisper | 1536 | MLP (0.001) | 0.586±0.017 | 0.290±0.012 | 0.407±0.008 | 0.338±0.008 | 0.528±0.010 | 0.537±0.018 | 0.539 |
| Parakeet | 1024 | LR (0.001) | 0.531 | 0.259 | 0.434 | 0.324 | 0.499 | 0.492 | 0.568 |
| Parakeet | 1024 | SVM (0.1) | 0.520 | 0.263 | 0.471 | 0.337 | 0.504 | 0.497 | 0.566 |
| Parakeet | 1024 | RF ((8, 'sqrt')) | 0.634±0.004 | 0.268±0.006 | 0.237±0.004 | 0.251±0.004 | 0.505±0.003 | 0.478±0.002 | 0.544 |
| Parakeet | 1024 | MLP (0.01) | 0.547±0.019 | 0.268±0.009 | 0.429±0.017 | 0.330±0.006 | 0.509±0.009 | 0.505±0.011 | 0.573 |
| GE2E d-vector (ref.) | 256 | LR (0.0001) | 0.447 | 0.213 | 0.418 | 0.282 | 0.437 | 0.411 | 0.494 |
| GE2E d-vector (ref.) | 256 | SVM (10.0) | 0.566 | 0.148 | 0.141 | 0.144 | 0.428 | 0.388 | 0.486 |
| GE2E d-vector (ref.) | 256 | RF ((None, 'sqrt')) | 0.652±0.002 | 0.163±0.006 | 0.082±0.004 | 0.109±0.005 | 0.467±0.002 | 0.390±0.005 | 0.457 |
| GE2E d-vector (ref.) | 256 | MLP (0.001) | 0.502±0.016 | 0.195±0.028 | 0.299±0.073 | 0.235±0.044 | 0.436±0.025 | 0.402±0.034 | 0.475 |
| Fused embeddings (all 6, feature-level, best on dev: LR / pca32) | 192 | LR | 0.512 | 0.253 | 0.452 | 0.325 | 0.492 | 0.467 | 0.562 |
| Fused embeddings (decision-level, best on dev: mean_top3_dev) | – | per-model best | 0.610 | 0.292 | 0.351 | 0.319 | 0.526 | 0.506 | 0.584 |

**Consolidated comparison — TEST, participant level**

| Model | Embedding dim | Classifier | Accuracy | Precision (D) | Recall (D) | F1 (Depression) | UAR | AUC | dev UAR |
|---|---|---|---|---|---|---|---|---|---|
| wav2vec 2.0 | 768 | LR (0.001) | 0.532 | 0.250 | 0.286 | 0.267 | 0.461 | 0.472 | 0.512 |
| wav2vec 2.0 | 768 | SVM (0.1) | 0.617 | 0.357 | 0.357 | 0.357 | 0.542 | 0.506 | 0.508 |
| wav2vec 2.0 | 768 | RF ((16, 'sqrt')) | 0.668±0.010 | 0.000 | 0.000 | 0.000 | 0.476±0.007 | 0.508±0.003 | 0.491 |
| wav2vec 2.0 | 768 | MLP (0.0) | 0.545±0.010 | 0.279±0.025 | 0.343±0.070 | 0.307±0.044 | 0.487±0.017 | 0.496±0.022 | 0.517 |
| HuBERT | 768 | LR (0.0001) | 0.468 | 0.238 | 0.357 | 0.286 | 0.436 | 0.457 | 0.546 |
| HuBERT | 768 | SVM (0.1) | 0.511 | 0.263 | 0.357 | 0.303 | 0.466 | 0.446 | 0.554 |
| HuBERT | 768 | RF ((8, 'sqrt')) | 0.668±0.010 | 0.418±0.022 | 0.286 | 0.339±0.007 | 0.558±0.007 | 0.447±0.002 | 0.562 |
| HuBERT | 768 | MLP (0.0) | 0.545±0.010 | 0.316±0.015 | 0.457±0.035 | 0.374±0.022 | 0.519±0.016 | 0.497±0.007 | 0.494 |
| WavLM | 768 | LR (0.0001) | 0.574 | 0.312 | 0.357 | 0.333 | 0.512 | 0.485 | 0.561 |
| WavLM | 768 | SVM (0.1) | 0.553 | 0.294 | 0.357 | 0.323 | 0.497 | 0.472 | 0.559 |
| WavLM | 768 | RF ((8, 'sqrt')) | 0.660 | 0.400 | 0.286 | 0.333 | 0.552 | 0.492±0.009 | 0.578 |
| WavLM | 768 | MLP (0.01) | 0.643±0.025 | 0.401±0.032 | 0.386±0.057 | 0.389±0.032 | 0.569±0.017 | 0.557±0.014 | 0.532 |
| XLSR | 1024 | LR (0.001) | 0.596 | 0.333 | 0.357 | 0.345 | 0.527 | 0.530 | 0.518 |
| XLSR | 1024 | SVM (1.0) | 0.617 | 0.333 | 0.286 | 0.308 | 0.522 | 0.522 | 0.523 |
| XLSR | 1024 | RF ((8, 'sqrt')) | 0.702 | 0.000 | 0.000 | 0.000 | 0.500 | 0.505±0.007 | 0.502 |
| XLSR | 1024 | MLP (0.0) | 0.549±0.021 | 0.315±0.023 | 0.443±0.083 | 0.366±0.043 | 0.518±0.026 | 0.520±0.014 | 0.531 |
| Whisper | 1536 | LR (0.0001) | 0.532 | 0.278 | 0.357 | 0.312 | 0.482 | 0.476 | 0.557 |
| Whisper | 1536 | SVM (0.1) | 0.532 | 0.278 | 0.357 | 0.312 | 0.482 | 0.461 | 0.559 |
| Whisper | 1536 | RF ((8, 'sqrt')) | 0.723±0.023 | 0.626±0.119 | 0.214 | 0.317±0.017 | 0.577±0.017 | 0.452±0.003 | 0.578 |
| Whisper | 1536 | MLP (0.001) | 0.638±0.043 | 0.400±0.064 | 0.400±0.035 | 0.399±0.047 | 0.570±0.039 | 0.550±0.029 | 0.539 |
| Parakeet | 1024 | LR (0.001) | 0.596 | 0.333 | 0.357 | 0.345 | 0.527 | 0.494 | 0.568 |
| Parakeet | 1024 | SVM (0.1) | 0.574 | 0.333 | 0.429 | 0.375 | 0.532 | 0.483 | 0.566 |
| Parakeet | 1024 | RF ((8, 'sqrt')) | 0.740±0.009 | 1.000 | 0.129±0.029 | 0.227±0.047 | 0.564±0.014 | 0.474±0.005 | 0.544 |
| Parakeet | 1024 | MLP (0.01) | 0.574±0.045 | 0.311±0.040 | 0.343±0.053 | 0.324±0.041 | 0.508±0.035 | 0.496±0.030 | 0.573 |
| GE2E d-vector (ref.) | 256 | LR (0.0001) | 0.468 | 0.238 | 0.357 | 0.286 | 0.436 | 0.390 | 0.494 |
| GE2E d-vector (ref.) | 256 | SVM (10.0) | 0.638 | 0.286 | 0.143 | 0.190 | 0.496 | 0.461 | 0.486 |
| GE2E d-vector (ref.) | 256 | RF ((None, 'sqrt')) | 0.723 | 0.667 | 0.143 | 0.235 | 0.556 | 0.413±0.006 | 0.457 |
| GE2E d-vector (ref.) | 256 | MLP (0.001) | 0.570±0.031 | 0.290±0.050 | 0.314±0.086 | 0.300±0.065 | 0.497±0.039 | 0.437±0.020 | 0.475 |
| Fused embeddings (all 6, feature-level, best on dev: LR / pca32) | 192 | LR | 0.574 | 0.312 | 0.357 | 0.333 | 0.512 | 0.450 | 0.562 |
| Fused embeddings (decision-level, best on dev: mean_top3_dev) | – | per-model best | 0.617 | 0.333 | 0.286 | 0.308 | 0.522 | 0.485 | 0.584 |

Reference (TEST): all-control accuracy = 0.740 (segments), UAR = 0.500; all-depressed F1(D) = 0.412.

![TEST UAR per embedding and classifier (segment level), mean ± std over seeds.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/bars_UAR_segment.png)

![TEST UAR per embedding and classifier (participant level).](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/bars_UAR_participant.png)

![ROC and PR curves, classifier chosen on dev for each embedding (TEST segments).](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/roc_pr_best_per_model.png)

![Layer-wise logistic probe (dev UAR) for every model.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/layer_probe.png)

![Classical classifiers: dev UAR over each hyperparameter grid (the validation-curve counterpart of training curves).](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/validation_curves_classical.png)

**Aggregation / normalisation comparison (dev UAR, logistic probe at the selected layer)**

| Model | layer mean z | layer mean l2+z | layer mean+std z | layer mean+std l2+z | avg mean z | avg mean l2+z | avg mean+std z | avg mean+std l2+z |
|---|---|---|---|---|---|---|---|---|
| wav2vec 2.0 | 0.498 | 0.498 | 0.474 | 0.476 | 0.451 | 0.449 | 0.446 | 0.450 |
| HuBERT | 0.473 | 0.472 | 0.457 | 0.459 | 0.413 | 0.411 | 0.409 | 0.412 |
| WavLM | 0.527 | 0.525 | 0.518 | 0.517 | 0.418 | 0.420 | 0.422 | 0.421 |
| XLSR | 0.487 | 0.496 | 0.481 | 0.482 | 0.445 | 0.443 | 0.446 | 0.447 |
| Whisper | 0.534 | 0.531 | 0.546 | 0.540 | 0.450 | 0.451 | 0.454 | 0.461 |
| Parakeet | 0.566 | 0.565 | 0.536 | 0.538 | 0.401 | 0.402 | 0.410 | 0.409 |
| GE2E d-vector (ref.) | 0.384 | 0.384 | – | – | – | – | – | – |

**Fine-tuning (separate experiment)**

| Model | seed | best epoch | dev macro-F1 | test seg UAR | test seg F1(D) | test seg AUC | test part UAR | test part F1(D) | minutes | peak GPU GB |
|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0 | 8 | 0.413 | 0.441 | 0.160 | 0.436 | 0.430 | 0.091 | 59 | 2.8 |

**Compute cost of frozen extraction**

| Model | params (M) | minutes (13 364 × 5 s) | peak GPU (GB) | note |
|---|---|---|---|---|
| wav2vec 2.0 | 94.4 | 3.6 | 1.7 | mean and std over time of every hidden state (fp16 autocast inference) |
| HuBERT | 94.4 | 3.0 | 1.72 | mean and std over time of every hidden state (fp16 autocast inference) |
| WavLM | 94.4 | 4.6 | 1.74 | mean and std over time of every hidden state (fp16 autocast inference) |
| XLSR | 315.4 | 7.1 | 3.13 | mean and std over time of every hidden state (fp16 autocast inference) |
| Whisper | 88.2 | 18.6 | 1.99 | mean and std over time of every hidden state (fp16 autocast inference) |
| Parakeet | 607.7 | 16.9 | 2.77 | mean and std over time of every hidden state (fp32 inference) |
Timings were measured while other jobs shared the CPU/GPU; they are indicative only.

![Extraction time and peak GPU memory.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/compute_cost.png)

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

![Projections of WavLM embeddings: participant means coloured by label (top) and segments of 8 speakers (bottom).](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/embedding_analysis/projections_wavlm.png)

![Projections of Parakeet embeddings.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/embedding_analysis/projections_parakeet.png)

![Projections of GE2E d-vectors.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/embedding_analysis/projections_ge2e.png)

![Cosine similarity within/between speakers (segments) and within/between classes (participant means).](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/embedding_analysis/cosine_similarity_summary.png)

![Linear CKA between the embedding spaces.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/embedding_analysis/cka_matrix.png)

| Embedding | layer | dim | raw mean ± std | mean raw cosine (anisotropy) | PCA dims 90 % / 99 % | same-speaker cos | diff-speaker cos | silhouette speaker | silhouette label | dep–dep / ctl–ctl / dep–ctl cos (participant means) |
|---|---|---|---|---|---|---|---|---|---|---|
| GE2E d-vector | 0 | 256 | 0.035 ± 0.052 | 0.625 | 110 / 203 | 0.594 | -0.035 | 0.495 | -0.002 | 0.004 / 0.002 / 0.004 |
| wav2vec 2.0 | 12 | 768 | -0.003 ± 0.225 | 0.881 | 79 / 299 | 0.350 | -0.023 | 0.231 | 0.003 | 0.025 / 0.005 / 0.008 |
| HuBERT | 10 | 768 | -0.011 ± 0.111 | 0.740 | 293 / 638 | 0.151 | -0.007 | 0.099 | 0.003 | 0.017 / 0.002 / 0.003 |
| WavLM | 10 | 768 | -0.004 ± 0.102 | 0.741 | 234 / 602 | 0.163 | -0.007 | 0.089 | 0.005 | 0.022 / 0.005 / 0.005 |
| XLSR | 23 | 1024 | 0.724 ± 23.203 | 0.989 | 51 / 346 | 0.085 | -0.005 | -0.010 | 0.005 | 0.008 / 0.005 / 0.001 |
| Whisper | 10 | 768 | 0.536 ± 0.401 | 0.941 | 243 / 610 | 0.156 | -0.009 | 0.090 | 0.003 | 0.019 / 0.004 / 0.005 |
| Parakeet | 22 | 1024 | -0.145 ± 6.680 | 0.920 | 143 / 593 | 0.113 | -0.003 | -0.003 | 0.002 | 0.014 / 0.008 / 0.008 |

Speakers used for the speaker statistics: 345, 355, 409, 372, 304, 457, 326, 430 (4 depressed, 4 control, training partition). Cosine values are computed after train-set standardisation.

In every space, speaker structure is far stronger than depression structure: the mean cosine similarity of two segments of
the same speaker is 0.09–0.59, against ≈ 0 for different speakers, and the speaker silhouette is clearly positive for GE2E
(0.50), wav2vec 2.0 (0.23), HuBERT, WavLM and Whisper (0.09–0.10) — XLSR and Parakeet (upper layers of the two largest models)
are the exception, with a speaker silhouette ≈ 0. Depressed and control participants, by contrast, are fully intermixed in
every space (silhouette by label 0.00; intra- and inter-class cosine both 0.00–0.03). The SSL spaces are strongly
anisotropic (mean raw cosine 0.74–0.99) and low-dimensional (51–293 PCA components for 90 % variance), so standardisation
before classification matters.

### 13.3 Gender confound

**Gender confound**

Depression rate by gender (0 = female, 1 = male): train {'0': 0.3773784355179704, '1': 0.23858248065884702}, dev {'0': 0.38428417653390745, '1': 0.4522776572668113}, test {'0': 0.2682817406908928, '1': 0.24701986754966887}.
Gender-only baseline (balanced LR on gender): test segment UAR 0.513.

| Model | gender probe acc (test) | pooled z: UAR | UAR women | UAR men | per-gender z: UAR | UAR women | UAR men |
|---|---|---|---|---|---|---|---|
| wav2vec 2.0 | 0.947 | 0.499 | 0.522 | 0.455 | 0.512 | 0.522 | 0.496 |
| HuBERT | 0.971 | 0.481 | 0.485 | 0.456 | 0.505 | 0.528 | 0.467 |
| WavLM | 0.952 | 0.525 | 0.567 | 0.446 | 0.546 | 0.590 | 0.473 |
| XLSR | 0.933 | 0.528 | 0.576 | 0.449 | 0.502 | 0.504 | 0.498 |
| Whisper | 0.979 | 0.502 | 0.555 | 0.406 | 0.492 | 0.561 | 0.383 |
| Parakeet | 0.807 | 0.499 | 0.530 | 0.443 | 0.491 | 0.514 | 0.453 |
| GE2E d-vector (ref.) | 0.992 | 0.437 | 0.435 | 0.420 | 0.418 | 0.426 | 0.399 |

![TEST UAR for women and men separately.](/home/lokesh/DAIC-WOZ-Depression/results/ssl/figures/gender_uar.png)

All embeddings encode gender almost perfectly (probe accuracy 0.93–0.99; Parakeet 0.81). In the training partition women
are more often depressed than men (segment-weighted 38 % vs 24 %), in the test partition not (27 % vs 25 %). Every model
performs better on women than on men, and on men *below* chance for every model (UAR 0.41–0.46): part of what is learned is a
gender-correlated direction that does not transfer. Per-gender standardisation helps the three base SSL models slightly
(+0.01 to +0.02) but is not a remedy.

## 14. Results: embedding fusion [New]

**Single models (LR on PCA-64) vs pairwise concatenation (LR) — TEST segment UAR**

| | wav2vec 2.0 | HuBERT | WavLM | XLSR | Whisper | Parakeet |
|---|---|---|---|---|---|---|
| wav2vec 2.0 | 0.503 | 0.495 | 0.509 | 0.503 | 0.508 | 0.508 |
| HuBERT | 0.495 | 0.471 | 0.504 | 0.481 | 0.491 | 0.482 |
| WavLM | 0.509 | 0.504 | 0.514 | 0.511 | 0.505 | 0.507 |
| XLSR | 0.503 | 0.481 | 0.511 | 0.491 | 0.514 | 0.502 |
| Whisper | 0.508 | 0.491 | 0.505 | 0.514 | 0.499 | 0.501 |
| Parakeet | 0.508 | 0.482 | 0.507 | 0.502 | 0.501 | 0.497 |

**All-model fusion and decision-level fusion**

| Method | dim | dev UAR | test seg UAR | test seg F1(D) | test seg AUC | test part UAR | test part F1(D) |
|---|---|---|---|---|---|---|---|
| feature-level LR / raw | 5888 | 0.519 | 0.514 | 0.335 | 0.499 | 0.517 | 0.364 |
| feature-level SVM / raw | 5888 | 0.549 | 0.520 | 0.347 | 0.505 | 0.512 | 0.333 |
| feature-level MLP / raw | 5888 | 0.498 | 0.509±0.014 | 0.324±0.012 | 0.520±0.018 | 0.516±0.025 | 0.340±0.035 |
| feature-level LR / pca64 | 384 | 0.549 | 0.508 | 0.334 | 0.498 | 0.497 | 0.323 |
| feature-level SVM / pca64 | 384 | 0.550 | 0.512 | 0.326 | 0.511 | 0.497 | 0.323 |
| feature-level MLP / pca64 | 384 | 0.513 | 0.499±0.008 | 0.296±0.013 | 0.506±0.009 | 0.528±0.013 | 0.333±0.026 |
| feature-level LR / pca32 | 192 | 0.562 | 0.492 | 0.325 | 0.467 | 0.512 | 0.333 |
| feature-level SVM / pca32 | 192 | 0.538 | 0.495 | 0.307 | 0.465 | 0.497 | 0.323 |
| feature-level MLP / pca32 | 192 | 0.512 | 0.490±0.007 | 0.297±0.010 | 0.466±0.004 | 0.485±0.024 | 0.301±0.038 |
| decision-level mean_all | – | 0.538 | 0.518 | 0.322 | 0.501 | 0.512 | 0.333 |
| decision-level mean_top3_dev ['wavlm', 'whisper', 'parakeet'] | – | 0.584 | 0.526 | 0.319 | 0.506 | 0.522 | 0.308 |
| decision-level weighted_devUAR | – | 0.538 | 0.520 | 0.324 | 0.501 | 0.527 | 0.345 |
| decision-level majority_vote | – | 0.583 | 0.533 | 0.341 | 0.527 | 0.588 | 0.400 |

![Pairwise feature fusion (PCA-64 per model + LR); diagonal = single model.](/home/lokesh/DAIC-WOZ-Depression/results/fusion/figures/pairwise_uar.png)

![Individual embeddings vs fused representations (TEST segment UAR).](/home/lokesh/DAIC-WOZ-Depression/results/fusion/figures/individual_vs_fused.png)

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

**Aggregates (sine representations, mean Δ in pp; negative = lower EER)**

| Comparison | Matched (10 cells) | Unmatched (10 cells) | Matched cells lower / higher |
|---|---:|---:|---:|
| Harvest − pYIN, baseline protocol | -1.00 | +0.73 | 9 / 1 |
| Harvest − pYIN, tuned protocol | -0.89 | +0.04 | 10 / 0 |
| Tuned − baseline, pYIN | -4.31 | +1.98 | 10 / 0 |
| Tuned − baseline, Harvest | -4.20 | +1.29 | 10 / 0 |

Harvest lowers the matched EER of every sine-wave representation slightly (mean −0.89 pp with tuning, 10 of 10 cells), i.e.
sine-wave speech built with Harvest leaks marginally *more* speaker identity; unmatched EER is unchanged. Tuning lowers matched
EER by about 4.2–4.3 pp: e.g. sine-F1F2F3 LR EER 8.46 % (pYIN) and 7.65 % (Harvest) against 8.05 % in the paper.

### 15.2 Stage 2 — depression detection with a development-set search

For each voicing pipeline, representation and model (36 cells) the learning rate {1e-4, 3e-5, 1e-5} and class weighting {off, on}
were searched on dev with seeds 42/43 (432 runs); the configuration with the highest mean segment-level dev F1(D) — the paper's
headline metric, fixed before the search — was then trained with seeds 42–46 and evaluated once on test (180 test evaluations).
All 540 run files were verified independently (metrics re-computed from saved predictions, labels checked against the official
AVEC 2017 files): 0 errors.

**Against the existing pYIN baseline (`results/main_paper`, original protocol: lr 3e-5, no class weights, checkpoint by dev macro-F1) and the paper (reference only)**

| Model | Rep | Paper F1-D / F1-C / Acc | Baseline seg F1-D | pYIN-tuned seg F1-D | Harvest-tuned seg F1-D | Baseline seg UAR | pYIN-tuned seg UAR | Harvest-tuned seg UAR | Baseline part F1-D | pYIN-tuned part F1-D | Harvest-tuned part F1-D |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dnn | speech | 0.32 / 0.74 / 0.63 | 0.178 ± 0.028 | 0.365 ± 0.057 | 0.365 ± 0.057 | 0.428 ± 0.021 | 0.484 ± 0.020 | 0.484 ± 0.020 | 0.172 ± 0.098 | 0.395 ± 0.079 | 0.395 ± 0.079 |
| dnn | sine_F1 | 0.00 / 0.82 / 0.58 | 0.257 ± 0.021 | 0.382 ± 0.037 | 0.386 ± 0.032 | 0.497 ± 0.007 | 0.502 ± 0.002 | 0.506 ± 0.008 | 0.212 ± 0.042 | 0.374 ± 0.104 | 0.377 ± 0.102 |
| dnn | sine_F2 | 0.00 / 0.82 / 0.58 | 0.270 ± 0.021 | 0.396 ± 0.020 | 0.393 ± 0.023 | 0.497 ± 0.003 | 0.501 ± 0.001 | 0.498 ± 0.002 | 0.125 ± 0.013 | 0.410 ± 0.060 | 0.417 ± 0.054 |
| dnn | sine_F3 | 0.00 / 0.82 / 0.58 | 0.206 ± 0.045 | 0.366 ± 0.057 | 0.359 ± 0.066 | 0.471 ± 0.011 | 0.475 ± 0.031 | 0.467 ± 0.040 | 0.173 ± 0.049 | 0.398 ± 0.074 | 0.381 ± 0.096 |
| dnn | sine_F1F2 | 0.12 / 0.73 / 0.57 | 0.327 ± 0.009 | 0.391 ± 0.026 | 0.389 ± 0.028 | 0.559 ± 0.006 | 0.510 ± 0.012 | 0.509 ± 0.011 | 0.324 ± 0.023 | 0.401 ± 0.072 | 0.424 ± 0.045 |
| dnn | sine_F1F2F3 | 0.26 / 0.73 / 0.60 | 0.297 ± 0.008 | 0.381 ± 0.038 | 0.382 ± 0.037 | 0.536 ± 0.015 | 0.493 ± 0.008 | 0.495 ± 0.006 | 0.313 ± 0.015 | 0.402 ± 0.070 | 0.409 ± 0.063 |
| cnn | speech | 0.41 / 0.78 / 0.68 | 0.271 ± 0.021 | 0.356 ± 0.046 | 0.352 ± 0.049 | 0.480 ± 0.003 | 0.476 ± 0.019 | 0.481 ± 0.016 | 0.150 ± 0.102 | 0.376 ± 0.069 | 0.368 ± 0.091 |
| cnn | sine_F1 | 0.00 / 0.82 / 0.58 | 0.267 ± 0.013 | 0.369 ± 0.036 | 0.367 ± 0.043 | 0.489 ± 0.004 | 0.495 ± 0.008 | 0.501 ± 0.012 | 0.000 ± 0.000 | 0.447 ± 0.017 | 0.372 ± 0.112 |
| cnn | sine_F2 | 0.00 / 0.82 / 0.58 | 0.281 ± 0.010 | 0.379 ± 0.028 | 0.370 ± 0.034 | 0.499 ± 0.005 | 0.507 ± 0.007 | 0.500 ± 0.004 | 0.149 ± 0.051 | 0.436 ± 0.020 | 0.377 ± 0.103 |
| cnn | sine_F3 | 0.00 / 0.82 / 0.58 | 0.256 ± 0.011 | 0.340 ± 0.060 | 0.353 ± 0.034 | 0.481 ± 0.004 | 0.474 ± 0.022 | 0.482 ± 0.008 | 0.168 ± 0.037 | 0.332 ± 0.110 | 0.438 ± 0.027 |
| cnn | sine_F1F2 | 0.32 / 0.74 / 0.62 | 0.299 ± 0.023 | 0.383 ± 0.026 | 0.379 ± 0.028 | 0.511 ± 0.006 | 0.512 ± 0.013 | 0.510 ± 0.010 | 0.128 ± 0.158 | 0.428 ± 0.036 | 0.427 ± 0.055 |
| cnn | sine_F1F2F3 | 0.38 / 0.75 / 0.65 | 0.294 ± 0.014 | 0.364 ± 0.033 | 0.360 ± 0.048 | 0.492 ± 0.011 | 0.487 ± 0.013 | 0.492 ± 0.010 | 0.097 ± 0.089 | 0.422 ± 0.038 | 0.372 ± 0.090 |
| combined | speech | 0.42 / 0.80 / 0.70 | 0.201 ± 0.021 | 0.339 ± 0.039 | 0.338 ± 0.039 | 0.422 ± 0.024 | 0.470 ± 0.015 | 0.471 ± 0.017 | 0.284 ± 0.072 | 0.343 ± 0.071 | 0.347 ± 0.073 |
| combined | sine_F1 | – | 0.277 ± 0.028 | 0.364 ± 0.028 | 0.368 ± 0.020 | 0.504 ± 0.005 | 0.507 ± 0.003 | 0.509 ± 0.014 | 0.090 ± 0.045 | 0.354 ± 0.088 | 0.350 ± 0.104 |
| combined | sine_F2 | – | 0.292 ± 0.006 | 0.367 ± 0.022 | 0.363 ± 0.025 | 0.497 ± 0.005 | 0.502 ± 0.003 | 0.500 ± 0.005 | 0.162 ± 0.052 | 0.395 ± 0.074 | 0.396 ± 0.070 |
| combined | sine_F3 | – | 0.254 ± 0.009 | 0.336 ± 0.046 | 0.324 ± 0.057 | 0.474 ± 0.004 | 0.460 ± 0.026 | 0.449 ± 0.036 | 0.235 ± 0.091 | 0.368 ± 0.074 | 0.352 ± 0.088 |
| combined | sine_F1F2 | 0.33 / 0.75 / 0.63 | 0.308 ± 0.015 | 0.374 ± 0.018 | 0.367 ± 0.018 | 0.531 ± 0.009 | 0.512 ± 0.013 | 0.506 ± 0.012 | 0.292 ± 0.028 | 0.400 ± 0.051 | 0.404 ± 0.048 |
| combined | sine_F1F2F3 | 0.39 / 0.77 / 0.67 | 0.283 ± 0.007 | 0.355 ± 0.028 | 0.349 ± 0.025 | 0.521 ± 0.014 | 0.484 ± 0.008 | 0.480 ± 0.008 | 0.217 ± 0.011 | 0.363 ± 0.069 | 0.362 ± 0.067 |

**Direct comparison: Harvest − pYIN (test, same protocol)**

Δ of the 5-seed means; `sig?` = |Δ| larger than the larger of the two seed std's (a rough noise guide, not a test).

| Model | Rep | seg ΔF1-D | seg ΔF1-C | seg ΔUAR | seg ΔAcc | part ΔF1-D | part ΔUAR | part ΔAcc | sig? (seg F1-D / UAR) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| dnn | speech | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | no / no |
| dnn | sine_F1 | +0.005 | +0.002 | +0.004 | +0.003 | +0.003 | -0.008 | -0.017 | no / no |
| dnn | sine_F2 | -0.002 | -0.007 | -0.004 | -0.005 | +0.007 | -0.001 | -0.013 | no / yes |
| dnn | sine_F3 | -0.007 | -0.004 | -0.007 | -0.005 | -0.018 | -0.014 | -0.009 | no / no |
| dnn | sine_F1F2 | -0.002 | +0.002 | -0.001 | +0.001 | +0.023 | +0.020 | +0.017 | no / no |
| dnn | sine_F1F2F3 | +0.001 | +0.003 | +0.001 | +0.002 | +0.007 | +0.004 | +0.000 | no / no |
| cnn | speech | -0.003 | +0.028 | +0.005 | +0.019 | -0.008 | +0.026 | +0.060 | no / no |
| cnn | sine_F1 | -0.002 | +0.023 | +0.006 | +0.018 | -0.075 | -0.023 | +0.026 | no / no |
| cnn | sine_F2 | -0.009 | +0.009 | -0.007 | +0.001 | -0.060 | -0.043 | -0.026 | no / no |
| cnn | sine_F3 | +0.013 | +0.066 | +0.008 | +0.016 | +0.106 | +0.074 | +0.034 | no / no |
| cnn | sine_F1F2 | -0.004 | +0.003 | -0.003 | +0.002 | -0.002 | +0.005 | +0.013 | no / no |
| cnn | sine_F1F2F3 | -0.004 | -0.030 | +0.005 | +0.008 | -0.049 | -0.012 | +0.030 | no / no |
| combined | speech | -0.001 | +0.009 | +0.001 | +0.005 | +0.003 | +0.006 | +0.009 | no / no |
| combined | sine_F1 | +0.004 | -0.005 | +0.002 | -0.000 | -0.004 | -0.012 | -0.017 | no / no |
| combined | sine_F2 | -0.004 | +0.012 | -0.002 | +0.004 | +0.001 | -0.003 | -0.004 | no / no |
| combined | sine_F3 | -0.011 | -0.004 | -0.011 | -0.007 | -0.017 | -0.011 | -0.004 | no / no |
| combined | sine_F1F2 | -0.007 | +0.016 | -0.006 | +0.002 | +0.004 | +0.006 | +0.009 | no / no |
| combined | sine_F1F2F3 | -0.006 | +0.020 | -0.005 | +0.005 | -0.001 | +0.002 | +0.009 | no / no |

| Aggregate over cells | mean Δ | cells Harvest higher / lower |
|---|---:|---:|
| segment F1-D | -0.002 | 4 / 13 |
| segment UAR | -0.001 | 8 / 9 |
| participant_vote F1-D | -0.004 | 8 / 9 |
| participant_vote UAR | +0.001 | 8 / 9 |

![Test F1(D) and UAR per cell, pYIN vs Harvest (Stage 2, 5 seeds).](/home/lokesh/DAIC-WOZ-Depression/results/stage2_depression/figures/pyin_vs_harvest_segment.png)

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

![Test UAR per cell under F1(D) selection (Stage 2) and UAR selection (Stage 2b), pYIN pipeline.](/home/lokesh/DAIC-WOZ-Depression/results/stage2_uar_selection/figures/uar_vs_f1d_selection_pyin_segment.png)

**C. Summary**

- Test UAR per cell: segment 0.449–0.522 (14 of 36 cells above 0.5; F1-D selection 0.449–0.512); participant 0.366–0.536 (13 of 36 above 0.5).
- Mean change vs F1-D selection, segment UAR: -0.000 over all cells, -0.000 over the 22 changed cells; participant UAR -0.003 / -0.005.
- Best cell (segment UAR): pyin/sine_F1F2/combined = 0.522.
- Non-degenerate runs (< 95 % predicted depressed): 146, mean segment UAR 0.489 (range 0.416–0.532).
- Harvest − pYIN, mean segment UAR: -0.002.
- Correlation of selected dev UAR with test segment UAR over the 36 cells: r = +0.55.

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

![Test UAR per cell and arm (segment level, 5 seeds).](/home/lokesh/DAIC-WOZ-Depression/results/stage3_speaker_invariant/figures/test_uar_by_arm_segment.png)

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

![Speaker information left in each final model (dev probe accuracy, chance 1/35) against its test UAR.](/home/lokesh/DAIC-WOZ-Depression/results/stage3_speaker_invariant/figures/probe_vs_test_uar.png)

**B. Test — Segment (5 seeds, mean ± std)**

| Model | Rep | base UAR | psn UAR | adv UAR | base F1-D | psn F1-D | adv F1-D | Stage 2b UAR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dnn | speech | 0.420 ± 0.009 | 0.500 ± 0.009 | 0.481 ± 0.016 | 0.171 ± 0.021 | 0.293 ± 0.040 | 0.305 ± 0.015 | 0.484 |
| dnn | sine_F1 | 0.505 ± 0.002 | 0.498 ± 0.002 | 0.517 ± 0.004 | 0.310 ± 0.002 | 0.261 ± 0.014 | 0.318 ± 0.006 | 0.511 |
| dnn | sine_F2 | 0.507 ± 0.003 | 0.497 ± 0.007 | 0.502 ± 0.011 | 0.337 ± 0.006 | 0.255 ± 0.044 | 0.341 ± 0.027 | 0.502 |
| dnn | sine_F3 | 0.433 ± 0.002 | 0.482 ± 0.010 | 0.518 ± 0.019 | 0.271 ± 0.004 | 0.246 ± 0.015 | 0.327 ± 0.052 | 0.470 |
| dnn | sine_F1F2 | 0.542 ± 0.004 | 0.515 ± 0.005 | 0.520 ± 0.030 | 0.364 ± 0.001 | 0.289 ± 0.010 | 0.321 ± 0.035 | 0.510 |
| dnn | sine_F1F2F3 | 0.490 ± 0.003 | 0.487 ± 0.007 | 0.449 ± 0.014 | 0.328 ± 0.002 | 0.292 ± 0.024 | 0.300 ± 0.047 | 0.493 |
| cnn | speech | 0.451 ± 0.010 | 0.483 ± 0.011 | 0.469 ± 0.017 | 0.287 ± 0.011 | 0.237 ± 0.055 | 0.212 ± 0.152 | 0.476 |
| cnn | sine_F1 | 0.490 ± 0.006 | 0.490 ± 0.006 | 0.492 ± 0.007 | 0.291 ± 0.019 | 0.257 ± 0.023 | 0.288 ± 0.014 | 0.495 |
| cnn | sine_F2 | 0.512 ± 0.007 | 0.503 ± 0.008 | 0.496 ± 0.006 | 0.339 ± 0.012 | 0.275 ± 0.062 | 0.328 ± 0.022 | 0.507 |
| cnn | sine_F3 | 0.448 ± 0.006 | 0.484 ± 0.018 | 0.496 ± 0.002 | 0.252 ± 0.017 | 0.300 ± 0.027 | 0.311 ± 0.018 | 0.474 |
| cnn | sine_F1F2 | 0.516 ± 0.009 | 0.505 ± 0.005 | 0.516 ± 0.007 | 0.320 ± 0.020 | 0.282 ± 0.041 | 0.303 ± 0.021 | 0.511 |
| cnn | sine_F1F2F3 | 0.491 ± 0.010 | 0.497 ± 0.007 | 0.488 ± 0.008 | 0.295 ± 0.018 | 0.206 ± 0.101 | 0.296 ± 0.067 | 0.490 |
| combined | speech | 0.428 ± 0.015 | 0.499 ± 0.004 | 0.502 ± 0.002 | 0.176 ± 0.040 | 0.305 ± 0.016 | 0.018 ± 0.015 | 0.465 |
| combined | sine_F1 | 0.507 ± 0.001 | 0.499 ± 0.007 | 0.514 ± 0.002 | 0.312 ± 0.006 | 0.254 ± 0.026 | 0.304 ± 0.017 | 0.509 |
| combined | sine_F2 | 0.496 ± 0.004 | 0.496 ± 0.004 | 0.503 ± 0.002 | 0.286 ± 0.036 | 0.257 ± 0.044 | 0.323 ± 0.020 | 0.502 |
| combined | sine_F3 | 0.480 ± 0.006 | 0.486 ± 0.007 | 0.471 ± 0.026 | 0.229 ± 0.018 | 0.224 ± 0.029 | 0.158 ± 0.138 | 0.460 |
| combined | sine_F1F2 | 0.534 ± 0.006 | 0.506 ± 0.004 | 0.537 ± 0.019 | 0.358 ± 0.002 | 0.266 ± 0.034 | 0.281 ± 0.066 | 0.522 |
| combined | sine_F1F2F3 | 0.486 ± 0.003 | 0.498 ± 0.009 | 0.529 ± 0.005 | 0.326 ± 0.005 | 0.270 ± 0.038 | 0.196 ± 0.048 | 0.477 |

**Conclusion of Stage 3.** Removing speaker information — by normalisation (which succeeds) or adversarially (which succeeds only
on the training speakers) — does not reveal a depression signal in d-vectors or FVTC features of any representation. Speaker
memorisation explains the *below-chance* failures; it does not explain the absence of above-chance detection. The features
appear to carry little speaker-independent depression information at the segment level on this split. Limitations: one split
(dev 35 / test 47 participants), two search seeds, psn is transductive, the adversary has no no-reversal reference and only one
size and two λ values, and the psn + adv combination was not run.


<!-- pagebreak -->

## 16. Privacy analysis: speech vs sine-wave speech [New, except Tables 1 and 4]

This section brings together speaker identifiability (EER), intelligibility (WER) and depression utility for natural
and sine-wave speech. Apart from the reproduced Tables 1 and 4, every experiment here is new.

### 16.1 Linguistic content (WER)

Table 4 is reproduced with the paper's own ASR (§11.3): Kaldi ASpIRE recognises almost nothing from any sine-wave
version. A modern ASR model changes the picture for the multi-formant versions: **Whisper-small** transcribes speech at
11.9 % WER and still recovers part of the content of sine-F1F2F3 (88.5 % WER, with many substitutions rather than
deletions); several utterances are recognised almost word for word. Single-formant versions remain unintelligible
(WER ≈ 99–100 %). The paper's statement that sine-wave speech suppresses speech recognition therefore holds for a 2021
Kaldi system but only partly for a 2023 large-scale model, and the margin will shrink further if an ASR model is trained
on sine-wave speech (the paper's own suggested future work).

### 16.2 Speaker identity (EER)

**Speaker identification EER (%) of embeddings — matched / unmatched [New]**

Protocol: identical split to Table 1 (188 speakers, 4116 train / 2472 test segments), standardised logistic regression. Unmatched = trained on speech, tested on sine-wave speech. Top-1 = closed-set identification accuracy (chance 0.5 %).

| Embedding | config | Speech | sine-F1 | sine-F2 | sine-F3 | sine-F1F2 | sine-F1F2F3 |
|---|---|---|---|---|---|---|---|
| GE2E d-vector | dep-layer (0) | 0.6 (top-1 98 %) | 21.0 / 47.0 (top-1 14 %) | 36.4 / 49.6 (top-1 3 %) | 27.8 / 49.0 (top-1 7 %) | 15.0 / 41.6 (top-1 23 %) | 9.5 / 35.9 (top-1 40 %) |
| wav2vec 2.0 | dep-layer (12) | 1.2 (top-1 93 %) | 16.1 / 48.2 (top-1 25 %) | 20.2 / 49.4 (top-1 17 %) | 20.5 / 50.6 (top-1 16 %) | 9.7 / 46.3 (top-1 42 %) | 8.4 / 44.2 (top-1 50 %) |
| wav2vec 2.0 | layer-avg (avg) | 0.6 (top-1 98 %) | 13.7 / 48.1 (top-1 29 %) | 16.7 / 48.9 (top-1 23 %) | 15.4 / 49.0 (top-1 25 %) | 8.3 / 42.2 (top-1 51 %) | 5.6 / 38.3 (top-1 64 %) |
| HuBERT | dep-layer (10) | 2.1 (top-1 87 %) | 16.3 / 49.0 (top-1 23 %) | 16.7 / 48.0 (top-1 20 %) | 14.9 / 50.2 (top-1 25 %) | 10.9 / 43.1 (top-1 38 %) | 8.4 / 39.3 (top-1 51 %) |
| HuBERT | layer-avg (avg) | 0.8 (top-1 97 %) | 13.2 / 48.0 (top-1 32 %) | 13.7 / 47.9 (top-1 29 %) | 11.9 / 49.6 (top-1 33 %) | 7.2 / 42.9 (top-1 53 %) | 4.5 / 37.4 (top-1 71 %) |
| WavLM | dep-layer (10) | 2.9 (top-1 80 %) | 14.7 / 48.2 (top-1 26 %) | 16.3 / 49.3 (top-1 23 %) | 14.7 / 48.9 (top-1 25 %) | 9.9 / 46.2 (top-1 40 %) | 8.9 / 43.8 (top-1 49 %) |
| WavLM | layer-avg (avg) | 1.0 (top-1 97 %) | 13.3 / 48.3 (top-1 29 %) | 14.1 / 47.9 (top-1 27 %) | 11.7 / 48.5 (top-1 33 %) | 8.0 / 45.9 (top-1 51 %) | 5.9 / 42.3 (top-1 65 %) |
| XLSR | dep-layer (23) | 1.3 (top-1 92 %) | 14.8 / 48.7 (top-1 27 %) | 16.9 / 48.7 (top-1 22 %) | 14.7 / 50.6 (top-1 26 %) | 12.1 / 46.9 (top-1 36 %) | 11.0 / 46.0 (top-1 40 %) |
| XLSR | layer-avg (avg) | 0.6 (top-1 98 %) | 10.3 / 48.2 (top-1 38 %) | 13.5 / 49.3 (top-1 31 %) | 11.2 / 49.4 (top-1 36 %) | 7.4 / 46.7 (top-1 54 %) | 5.4 / 44.8 (top-1 65 %) |
| Whisper | dep-layer (10) | 2.1 (top-1 83 %) | 13.2 / 48.9 (top-1 27 %) | 17.3 / 49.1 (top-1 19 %) | 14.7 / 48.8 (top-1 25 %) | 11.2 / 45.2 (top-1 37 %) | 8.7 / 41.3 (top-1 47 %) |
| Whisper | layer-avg (avg) | 0.7 (top-1 97 %) | 11.4 / 47.9 (top-1 33 %) | 15.0 / 48.6 (top-1 25 %) | 12.2 / 48.7 (top-1 31 %) | 7.9 / 44.0 (top-1 50 %) | 5.6 / 39.9 (top-1 63 %) |
| Parakeet | dep-layer (22) | 12.1 (top-1 35 %) | 25.9 / 50.2 (top-1 9 %) | 28.0 / 48.1 (top-1 8 %) | 27.9 / 50.4 (top-1 8 %) | 21.8 / 41.4 (top-1 15 %) | 21.0 / 38.7 (top-1 17 %) |
| Parakeet | layer-avg (avg) | 1.0 (top-1 95 %) | 14.1 / 49.4 (top-1 25 %) | 18.0 / 49.5 (top-1 18 %) | 13.8 / 49.4 (top-1 24 %) | 10.6 / 48.3 (top-1 39 %) | 7.3 / 47.7 (top-1 53 %) |

![Matched condition: an attacker who trains on the same representation.](/home/lokesh/DAIC-WOZ-Depression/results/privacy/figures/speaker_matched_EER.png)

![Unmatched condition: an attacker who only has clean speech of the target speakers.](/home/lokesh/DAIC-WOZ-Depression/results/privacy/figures/speaker_unmatched_EER.png)

* **Unmatched attacker** (enrolment on natural speech, probe on sine-wave speech): EER 36–51 % for every embedding and every
  sine-wave version (36–48 % on sine-F1F2F3) — close to chance, as in the paper. Against this threat model, sine-wave speech hides identity.
* **Matched attacker** (enrolment on sine-wave speech): identity is largely *preserved*. With SSL embeddings of
  sine-F1F2F3 the EER is 4.5–11 % and closed-set top-1 identification among 188 speakers is 40–71 % (chance 0.5 %);
  with GE2E 9.5 %. The exception is Parakeet at its depression-selected layer (EER 21.0 %, top-1 17 %), but its
  layer average is again identifying (EER 7.3 %, top-1 53 %). Single-formant speech leaks less but is far from anonymous: on sine-F1 the matched EER is 10–16 % (Parakeet selected layer 26 %, top-1 9 %) and
  top-1 identification 23–38 % (chance 0.5 %), while the unmatched EER is 47–50 %. Across single formants, sine-F2 is the
  hardest to identify for GE2E and most SSL models (e.g. GE2E 36.4 % vs 21.0 % for sine-F1), in line with the F2/F3 swap
  observed in Table 1; two formants (sine-F1F2) give EER 7–15 % (Parakeet 22 %).
* Parakeet (a CTC ASR model) is the least speaker-revealing embedding on speech (EER 12.1 % at its selected layer vs
  0.6–2.9 % for the others), consistent with ASR training discarding speaker information; its layer average is as
  identifying as the SSL models.

### 16.3 Depression information

**Depression detection: speech vs sine-F1F2F3 (classifier chosen on dev, LR/SVM/MLP) [New]**

| Embedding | representation | classifier | test seg UAR | test seg F1(D) | test seg AUC | test part UAR | test part F1(D) |
|---|---|---|---|---|---|---|---|
| GE2E d-vector | Speech | LR | 0.437 | 0.282 | 0.411 | 0.436 | 0.286 |
| GE2E d-vector | sine-F1F2F3 | LR | 0.482 | 0.330 | 0.495 | 0.391 | 0.263 |
| wav2vec 2.0 | Speech | MLP | 0.485 | 0.299 | 0.472 | 0.487 | 0.307 |
| wav2vec 2.0 | sine-F1F2F3 | LR | 0.490 | 0.331 | 0.490 | 0.436 | 0.286 |
| HuBERT | Speech | RF | 0.532 | 0.316 | 0.495 | 0.558 | 0.339 |
| HuBERT | sine-F1F2F3 | LR | 0.468 | 0.312 | 0.472 | 0.436 | 0.286 |
| WavLM | Speech | RF | 0.543 | 0.332 | 0.518 | 0.552 | 0.333 |
| WavLM | sine-F1F2F3 | LR | 0.495 | 0.343 | 0.501 | 0.451 | 0.294 |
| XLSR | Speech | MLP | 0.516 | 0.349 | 0.518 | 0.518 | 0.366 |
| XLSR | sine-F1F2F3 | MLP | 0.502 | 0.337 | 0.508 | 0.465 | 0.301 |
| Whisper | Speech | RF | 0.536 | 0.290 | 0.484 | 0.577 | 0.317 |
| Whisper | sine-F1F2F3 | LR | 0.488 | 0.324 | 0.520 | 0.451 | 0.294 |
| Parakeet | Speech | MLP | 0.509 | 0.330 | 0.505 | 0.508 | 0.324 |
| Parakeet | sine-F1F2F3 | SVM | 0.497 | 0.289 | 0.482 | 0.567 | 0.348 |

![Depression detection with SSL embeddings, speech vs sine-F1F2F3 (TEST segment UAR).](/home/lokesh/DAIC-WOZ-Depression/results/privacy/figures/depression_speech_vs_sine.png)

![Privacy–utility plane: speaker EER (matched) vs depression UAR.](/home/lokesh/DAIC-WOZ-Depression/results/privacy/figures/privacy_utility.png)

With SSL embeddings, the weak depression signal found on natural speech (WavLM 0.54–0.55) is not retained on sine-F1F2F3:
with the classifier chosen on dev, test UAR is 0.47–0.50 for every embedding. One configuration *not* chosen on dev —
Whisper + MLP on sine-F1F2F3 — reaches test UAR 0.556 (participant 0.610); because dev preferred logistic regression
(test 0.488), this number would be a test-set selection and is reported only as an observation. With the main-paper models the opposite tendency appears (sine-F1F2/F1F2F3
d-vector DNN 0.54–0.56 vs speech 0.43), but both effects are of the same size as the run-to-run and dev-to-test variation
and none is far from chance.

### 16.4 Conclusion on privacy

On DAIC-WOZ we can confirm the *privacy* half of the paper's claim only for a restricted threat model — an attacker
with speech-trained recognisers (unmatched EER ≈ 40–48 %, Kaldi WER ≈ 98–100 %). An attacker who adapts to sine-wave
speech recovers speaker identity well (matched EER 4.5–11 % for most embeddings), and a modern ASR recovers part of the words of sine-F1F2F3.
We cannot confirm the *utility* half: no representation, natural or sine-wave, yields a depression detector that is
clearly above chance on the held-out test speakers.

<!-- pagebreak -->

## 17. Comparison with the published results (summary)

| Experiment | Published | This work | Difference | Most likely explanation |
|---|---|---|---|---|
| Segments (Sec. 4) | 13 386 (7255/2548/3583) | 13 364 (6845/2780/3739) | −22 total; per split −6 % / +9 % / +4 % | segmentation rule not fully specified; six readings tested, none matches all splits |
| Table 1 matched EER, speech LR/DNN | 1.29 / 0.97 % | 2.72 / 1.14 % (raw); 0.58 % (standardised LR) | +1.4 / +0.2 pp | different GE2E model; input scaling; EER trial definition |
| Table 1 matched EER, sine-F1F2F3 | 8.05 / 7.61 % | 15.13 / 12.48 % (raw); 9.48 % (std. LR) | +7 / +5 pp (+1.4 pp std.) | as above, plus pYIN instead of Harvest |
| Table 1 unmatched EER | 40.4–49.2 % | 31.6–50.1 % | similar range | – |
| Table 1 ordering | F1F2F3 < F1F2 < F1 < F2 < F3 | F1F2F3 < F1F2 < F1 < F3 < F2 | F2/F3 swapped | synthesis/encoder details |
| Figure 1 | separated speech clusters, cluttered sine | same | qualitative match | – |
| Table 2 speech, DNN / CNN F1(D) | 0.32 / 0.41 | 0.18 / 0.27 | −0.14 / −0.14 | speaker memorisation; unspecified training protocol; GE2E model |
| Table 2 single formants F1(D) | 0.00 | 0.21–0.28 | +0.21–0.28 | our models do not collapse to one class but are equally uninformative (UAR ≈ 0.5) |
| Table 2 sine-F1F2F3 DNN / CNN F1(D) | 0.26 / 0.38 | 0.30 / 0.29 | +0.04 / −0.09 | – |
| Table 3 combined speech / F1F2 / F1F2F3 F1(D) | 0.42 / 0.33 / 0.39 | 0.20 / 0.31 / 0.28 | −0.22 / −0.02 / −0.11 | as Table 2 |
| Table 3 accuracies | 0.70 / 0.63 / 0.67 | 0.51 / 0.63 / 0.64 | −0.19 / 0 / −0.03 | all below the all-control accuracy 0.74 |
| Table 4 WER speech | 20.87 % | 21.09 % | +0.22 pp | turn-level evaluation set; normalisation |
| Table 4 WER sine | 97.66–99.69 % | 98.35–100 % | +0.3–0.9 pp | – |
| Huang Table 2 FMT, dev F1(D) / UAR | 0.46 / 0.656 | 0.44 / 0.50 (test 0.40 / 0.49) | −0.02 / −0.16 | F1(D) inflated by degenerate all-depressed checkpoints; no signal in UAR |
| Huang Table 2 MFCC, dev F1(D) / UAR | 0.40 / 0.633 | 0.34 / 0.52 (test 0.28 / 0.50) | −0.06 / −0.11 | as above |
| Huang Table 1 best-of-grid, dev F1(D) | 0.50–0.70 | 0.52–0.63 (test of same config 0.21–0.48) | similar on dev | best-of-54 on a 35-speaker set; does not transfer to test |
| Table 1 sine-F1F2F3 matched LR EER, Harvest + tuned (§15.1) | 8.05 % | 7.65 % (pYIN tuned 8.46 %) | −0.4 pp | standardisation + validation-tuned C; Harvest voicing |
| Tables 2–3 with dev-tuned lr / class weights (§15.2) | F1(D) 0.00–0.42 | seg F1(D) 0.32–0.40, UAR 0.45–0.51 | F1(D) up, UAR at chance | F1(D) selection favours predicting depressed; 50/180 runs all-depressed |
| Tables 2–3 with speaker-invariant training (§15.4, new) | – | seg UAR: base 0.485, psn 0.496, adv 0.500 | no significant gain | invariance removes below-chance speaker shortcuts, no depression signal appears |

**What is reproduced:** sine-wave synthesis; Table 1 and Figure 1 qualitatively (quantitatively close with standardised
d-vectors); Table 4 quantitatively; the headline dev F1(D) of Huang's Table 2 *as a number*.
**What is not reproduced:** the depression-detection performance of both papers (Tables 2–3 of Dumpala et al.; F1(H),
accuracy and UAR of Huang et al.) and the ordering speech > sine-F1F2F3 > single formants.

## 18. Discussion and error analysis

1. **Speaker memorisation is the dominant failure mode.** With ~64 segments per training participant carrying the same
   label, a network can drive its training loss to zero by recognising 107 voices. All curves show exactly that:
   training accuracy → 1, validation loss rising from the first epoch, validation UAR ≤ 0.5. Inputs with less speaker
   information (sine-wave d-vectors, Parakeet) overfit less. The embedding analysis confirms that speaker structure is
   much stronger than depression structure in every representation. Stage 3 (§15.4) shows the other side: removing speaker
   identity stops the below-chance behaviour but does not reveal a depression signal, so memorisation explains the failures
   below chance, not the absence of above-chance detection.
2. **Below-chance validation and test performance** (UAR 0.38–0.48 for speech d-vectors and fine-tuned WavLM) is not
   noise: it is a systematic shortcut that reverses on new speakers. The gender imbalance (more depressed women in train,
   not in test) is one identified contributor: all models are worse on men, usually below chance.
3. **Small evaluation sets make selection unreliable.** Dev has 35 and test 47 speakers; per-model dev UARs of 0.55–0.58
   repeatedly became 0.48–0.50 on test, and Huang's best-of-grid configurations do not transfer. Results reported on the
   set used for model selection (Huang) are optimistic; F1(D) alone can be maximised by a degenerate classifier.
4. **Segment vs participant level.** Participant aggregation does not rescue weak segment scores; it increases variance
   (one participant = 2.1 pp accuracy).
5. **What remains unexplained.** We cannot determine whether the gap to Dumpala et al. is due to their GE2E model, their
   exact segmentation, an unreported training protocol, or evaluation on a different partition/level; the paper does
   not provide enough detail, and we did not tune towards the published numbers.


6. **Unsuccessful experiments and what they taught.** Several experiments did not produce the result they were designed for;
   each is reported in full and each changed the next step:
   * *Literal FVTC (uncentred Eq. 1)* — no model learned from it (§8.3) → centred correlation adopted and documented.
   * *Tables 2–3 with a fixed protocol* — at or below chance (§11.2) → hypothesis: unspecified training protocol.
   * *Development-set search (Stage 2)* — F1(D) rose but only through degenerate all-depressed models (§15.2) → metric problem
     identified; *UAR re-selection (Stage 2b)* removed part of the degenerate models but not the chance-level UAR (§15.3).
   * *Harvest voicing* — changed speaker EER slightly, depression detection not at all (§15.1–15.2).
   * *Fusion and fine-tuning* — no gain over the best single frozen model; fine-tuning memorised the speakers within one epoch (§13–14).
   * *Adversarial speaker loss* — suppressed the 106 training speakers but not new speakers (§15.4); *per-speaker normalisation*
     removed identity but revealed no depression signal (§15.4).
   Taken together these negative results are informative: they rule out the most plausible "easy" explanations (training
   protocol, selection metric, voicing algorithm, front-end model, speaker shortcut) for the gap to the published numbers.

## 19. Contributions

What is ours, as distinct from the two papers:

1. **A complete, documented re-implementation** of the base paper on DAIC-WOZ — segmentation (six readings evaluated),
   sine-wave synthesis with pYIN and Harvest voicing, d-vectors, segment FVTC, three depression networks, speaker ID, Kaldi ASR —
   with every unspecified detail written down (`ASSUMPTIONS.md`).
2. **An independent reproduction verdict.** Tables 1, 4 and Figure 1 reproduced; Tables 2–3 not reproduced under a leakage-free
   protocol, with the internal inconsistency in the paper's Table 2 identified.
3. **A test-set validation of the FVTC-CNN** showing that its published development-set F1(D) is matched by degenerate
   all-depressed models, and that UAR is at chance on development and test.
4. **The first comparison of six SSL/ASR front ends** on speech and sine-wave speech for this task, with layer probes, geometry,
   gender-confound analysis, fusion and fine-tuning.
5. **A stronger privacy evaluation:** matched (adaptive) speaker attackers with seven embeddings and a modern ASR (Whisper), showing
   that sine-wave speech protects identity and content only against non-adaptive attackers.
6. **A diagnosis of the failure** through four follow-up stages, ending with speaker-invariant training and speaker probes:
   speaker memorisation explains below-chance behaviour, but removing it does not uncover a transferable depression signal.
7. **Reproducibility infrastructure:** per-epoch histories for every network, independent output verifiers, an automated check of
   every hand-written number (`reports/verify_claims.py`), and immutable result directories.

## 20. Limitations

* Speaker encoder: Resemblyzer instead of the authors' GE2E model (not available); voicing: pYIN in §11 (Harvest tested in §15:
  small effect on speaker EER, none on depression detection; the Harvest path also fixes a 25 ms pYIN / formant frame offset).
* Segment count differs slightly (13 364 vs 13 386) and the exact segmentation rule is unknown.
* Stage 2 selection by dev F1(D) (the paper's metric, fixed in advance) favours over-predicting depressed and often selects epoch-1
  checkpoints; re-selection by dev UAR (§15.3) reduces this but checkpoints are still the best-F1(D) epoch. UAR checkpoints with a
  minimum epoch were used only in Stage 3 (pYIN only, lr {1e-4, 1e-5}, class weights on).
* WER evaluated on 1500 complete training turns rather than the 7255 training segments (segment reference texts are not exact).
* FVTC-CNN: frame rate, SCF definition, formant tracker, class weights and Eq. 1 normalisation are assumptions; SH2-FS (Huang's main
  corpus) is not available.
* SSL: one checkpoint size per family; RF omitted for sine-wave representations; fine-tuning for one model and one seed.
* "ParaKIt" in the task description was interpreted as NVIDIA Parakeet — to be confirmed.
* One official split: dev 35 / test 47 participants (12 / 14 depressed). Participant-level metrics have about ±0.13 binomial
  uncertainty; dev-to-test transfer of selections is poor. Cross-validation over all speakers was not run.
* Stage 3: per-speaker normalisation is transductive (needs several segments of each test speaker) and removes everything that is
  constant within a speaker; the adversary acts on the last hidden layer only, with one size and λ ∈ {0.3, 1.0}, and has no
  no-reversal reference; psn + adv combined was not run; the speaker probe is linear and uses dev speakers only.
* The privacy analysis does not include an ASR model trained on sine-wave speech (an adaptive ASR attacker).

## 21. Conclusion and future work

The sine-wave representation and its effect on speaker identification (Table 1, Figure 1) and on speech recognition (Table 4)
were reproduced; the depression-detection results of the base paper and of the FVTC-CNN paper were not, under a protocol that
keeps the test speakers strictly unseen. Across 90 logged base-paper runs, 816 FVTC-CNN runs (2 × 120 Table-2 runs, 216 grid,
216 D-sweep, 144 T-sweep) and seven embedding families with four classifiers, the best held-out result is a weak WavLM-based
detector (test UAR 0.55 segment / 0.57 participant). Speaker identity, not depression, dominates every representation.
Sine-wave speech protects identity and content only against attackers who do not adapt to it.

A dev-set search over learning rate and class weights and the paper's Harvest voicing (§15) do not change this: test UAR stays at
chance for every representation, and gains in F1(D) come only from labelling more segments depressed; selecting by dev UAR
(§15.3) removes part of the degenerate models but leaves test UAR unchanged. Speaker-invariant training (§15.4) — per-speaker
normalisation, which removes speaker identity from the representation (dev speaker probe 0.05 vs 0.23), or an adversarial speaker
loss — lifts the below-chance speech models to chance, but no arm detects depression above chance (mean test UAR 0.485 / 0.496 /
0.500). The answer to the problem statement is therefore negative on DAIC-WOZ: with these features and models, sine-wave speech
does not provide a privacy-preserving depression detector that transfers to unseen speakers, and neither does natural speech.

**Future work (proposed, not implemented).** (1) Participant-level training with one sample per speaker, and stronger invariance
(adversary on several layers, combined with per-speaker normalisation, or a probe-based objective on held-out speakers);
(2) cross-validation over all 189 speakers to reduce selection noise; (3) gender-balanced or gender-stratified evaluation;
(4) ASR and speaker models trained on sine-wave speech to measure privacy against adaptive attackers; (5) the authors' GE2E model
and exact segmentation, if available; (6) larger SSL checkpoints (WavLM-large) and parameter-efficient fine-tuning
(adapters / LoRA) with speaker-adversarial regularisation; (7) other corpora with more speakers per class.

## 22. References

1. S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte, S. Oore. Sine-wave speech and privacy-preserving depression detection. Proc. SMM 2021, 11–15. doi:10.21437/SMM.2021-3. **[base paper]**
2. Z. Huang, J. Epps, D. Joachim. Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments. Proc. IEEE ICASSP 2020, 6549–6553. **[supporting paper]**
3. J. Gratch et al. The Distress Analysis Interview Corpus of human and computer interviews. Proc. LREC 2014.
4. D. DeVault et al. SimSensei Kiosk: a virtual human interviewer for healthcare decision support. Proc. AAMAS 2014.
5. M. Valstar et al. AVEC 2016: depression, mood, and emotion recognition workshop and challenge. Proc. AVEC 2016 (ACM MM).
6. F. Ringeval et al. AVEC 2017: real-life depression, and affect recognition workshop and challenge. Proc. AVEC 2017 (ACM MM).
7. K. Kroenke et al. The PHQ-8 as a measure of current depression in the general population. J. Affective Disorders 114, 2009.
8. World Health Organization. Depression and other common mental disorders: global health estimates. 2017.
9. N. Cummins, S. Scherer, J. Krajewski, S. Schnieder, J. Epps, T. F. Quatieri. A review of depression and suicide risk assessment using speech analysis. Speech Communication 71, 2015.
10. D. M. Low, K. H. Bentley, S. S. Ghosh. Automated assessment of psychiatric disorders using speech: a systematic review. Laryngoscope Investigative Otolaryngology 5(1), 2020.
11. J. R. Williamson et al. Vocal biomarkers of depression based on motor incoordination. Proc. AVEC 2013; J. R. Williamson et al. Detecting depression using vocal, facial and semantic communication cues. Proc. AVEC 2016.
12. X. Ma, H. Yang, Q. Chen, D. Huang, Y. Wang. DepAudioNet: an efficient deep model for audio based depression classification. Proc. AVEC 2016.
13. T. Al Hanai, M. Ghassemi, J. Glass. Detecting depression with audio/text sequence modeling of interviews. Proc. Interspeech 2018.
14. W. Wu, C. Zhang, P. C. Woodland. Self-supervised representations in speech-based depression detection. Proc. IEEE ICASSP 2023.
15. V. Ravi, J. Wang, J. Flint, A. Alwan. A step towards preserving speakers' identity while detecting depression via speaker disentanglement. Proc. Interspeech 2022.
16. A. Nautsch et al. Preserving privacy in speaker and speech characterisation. Computer Speech & Language 58, 2019.
17. N. Tomashenko et al. Introducing the VoicePrivacy initiative. Proc. Interspeech 2020.
18. R. E. Remez, P. E. Rubin, D. B. Pisoni, T. D. Carrell. Speech perception without traditional speech cues. Science 212, 1981.
19. L. Wan, Q. Wang, A. Papir, I. L. Moreno. Generalized end-to-end loss for speaker verification. Proc. IEEE ICASSP 2018.
20. Y. Ganin, V. Lempitsky. Unsupervised domain adaptation by backpropagation. Proc. ICML 2015.
21. A. Baevski, H. Zhou, A. Mohamed, M. Auli. wav2vec 2.0: a framework for self-supervised learning of speech representations. Proc. NeurIPS 2020.
22. W.-N. Hsu et al. HuBERT: self-supervised speech representation learning by masked prediction of hidden units. IEEE/ACM TASLP 29, 2021.
23. S. Chen et al. WavLM: large-scale self-supervised pre-training for full stack speech processing. IEEE JSTSP 16, 2022.
24. A. Babu et al. XLS-R: self-supervised cross-lingual speech representation learning at scale. Proc. Interspeech 2022.
25. A. Radford et al. Robust speech recognition via large-scale weak supervision (Whisper). Proc. ICML 2023.
26. D. Rekesh et al. Fast Conformer with linearly scalable attention for efficient speech recognition. Proc. IEEE ASRU 2023 (Parakeet family).
27. S.-w. Yang et al. SUPERB: Speech processing Universal PERformance Benchmark. Proc. Interspeech 2021.
28. D. Povey et al. The Kaldi speech recognition toolkit. Proc. IEEE ASRU 2011; ASpIRE chain model, kaldi-asr.org/models/m1.
29. P. Boersma, D. Weenink. Praat: doing phonetics by computer; Y. Jadoul, B. Thompson, B. de Boer. Introducing Parselmouth: a Python interface to Praat. J. Phonetics 71, 2018.
30. M. Mauch, S. Dixon. pYIN: a fundamental frequency estimator using probabilistic threshold distributions. Proc. IEEE ICASSP 2014.
31. M. Morise. Harvest: a high-performance fundamental frequency estimator from speech signals. Proc. Interspeech 2017.
32. S. Kornblith, M. Norouzi, H. Lee, G. Hinton. Similarity of neural network representations revisited. Proc. ICML 2019.

<!-- pagebreak -->

## Appendix A. Reproducibility

All code, logs, metrics (JSON) and figures (PNG + PDF) are in the project: `experiments/` (scripts; `experiments/README.md` lists
every assumption), `results/<study>/` (metrics, figures, logs, checkpoints), `ASSUMPTIONS.md` (base-paper deviations),
`PROJECT_HANDOVER.md` (status and history). Seeds: base paper 42–46; FVTC-CNN 0–29 (grid 7–9); SSL classifiers 0–4; fine-tuning 0;
Stage 1 speaker DNN 5 seeds; Stage 2 / 2b / 3 search 42–43, final 42–46. Run counts: 90 base-paper runs, 816 FVTC-CNN runs,
Stage 2 432 + 108, Stage 2b 66 newly trained (+ 44 reused checkpoints tested once, 70 copied), Stage 3 288 + 162.
This report is generated by `python final_deliverables/build/build_report.py` from the sources in
`final_deliverables/build/report/`; all tables marked as included are inserted from the result files at build time.

## Appendix B. Verification record (final pass, 2026-11-27)

| Check | Scope | Result |
|---|---|---|
| `experiments/stage2/verify_outputs.py --phase final` | 540 Stage 2 run files (432 search + 108 final), metrics recomputed from predictions, labels vs official files | 0 errors, 0 warnings |
| `experiments/stage2/verify_reselect.py` | 180 Stage 2b final runs (66 trained, 44 test-evaluated, 70 copied) | 0 errors, 0 warnings |
| `experiments/stage3/verify_si.py` | 450 Stage 3 run files (288 search, 270 final, 162 new) | 0 errors, 0 warnings |
| `experiments/stage3/check_equivalence.py` (pre-run) | new trainer ≡ Stage 2 trainer when adversary off; GRL gradient; psn statistics | all passed |
| `reports/verify_claims.py` | every hand-written number in the earlier report and slides (incl. 23 Stage 3 checks) | 100 OK, 0 FAIL |
| `final_deliverables/build/verify_final_claims.py` | every hand-written number in these final deliverables not covered above, label counts, and that all three deliverables open | 43 OK, 0 FAIL |

The verifiers rewrite their own verification JSON files; after the final pass these were byte-identical to the previous versions.
