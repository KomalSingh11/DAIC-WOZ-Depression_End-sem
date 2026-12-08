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

![Base-paper architecture as described in the text and Fig. 2 of Dumpala et al. (redrawn).](@F/base_paper_architecture.png)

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

![FVTC matrix and dilated CNN of Huang et al. (redrawn from their Fig. 2).](@F/fvtc_cnn_architecture.png)

### 5.3 Findings [Paper] and role in this project

Best-of-grid development F1(D) 0.615 (FMT), 0.500 (SCF), 0.700 (MFCC), 0.588 (ΔMFCC); mean of 30 runs F1(D) / UAR: FMT
0.46 / 0.656, SCF 0.42 / 0.646, MFCC 0.40 / 0.633, ΔMFCC 0.37 / 0.595. Smaller D was sufficient for MFCCs.

The supporting paper matters to this project in two ways: (1) the base paper's CNN branch *is* Huang's dilated CNN applied to
segment-level formant FVTC, so its correctness is a prerequisite of Tables 2–3; (2) its DAIC-WOZ protocol (batch 107, lr 3e-5,
dropout 0.4, F1(D) early stopping) is the only published training recipe for this architecture, and we adopted its learning
rate for the base-paper models where Dumpala et al. are silent. We therefore validated it separately in its own setting (§12).
