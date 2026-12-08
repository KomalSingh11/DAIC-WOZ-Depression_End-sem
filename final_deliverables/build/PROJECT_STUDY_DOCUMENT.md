<!-- title: Project Study Document — Privacy-Aware Speech-Based Depression Detection on DAIC-WOZ -->

**A plain-language guide to the whole project, written for viva preparation.**

Base paper: Dumpala et al., *Sine-Wave Speech and Privacy-Preserving Depression Detection*, SMM 2021.
Supporting paper: Huang, Epps & Joachim, *Exploiting Vocal Tract Coordination Using Dilated CNNs for Depression Detection in
Naturalistic Environments*, ICASSP 2020.

November 2026

> **How to use this document.** Part A gives you the whole story in two pages — learn it first. Parts B–F explain the papers,
> every concept, the pipeline and the code. Part G gives all results in plain words, Part H the contributions and limitations,
> and Part I more than 50 likely viva questions with model answers. Labels: **[Paper]** = published number, **[Reproduced]** = our
> re-implementation of a published experiment, **[New]** = our own experiment. All numbers are on the held-out **test** speakers
> unless stated otherwise, and all are taken from the verified result files (the same numbers as in the final report).

<!-- pagebreak -->

<!-- toc -->

<!-- pagebreak -->

## Part A — The project in two pages

### A.1 The one-minute answer ("What did you do?")

"Depression changes how people speak, so speech could be used for screening — but a recording also reveals who is speaking and
what they said. Dumpala et al. (2021) proposed *sine-wave speech*: replace the voice by two or three whistles that follow the
first formants. They reported that depression can still be detected from it while speaker recognition and speech recognition fail.
I re-implemented their complete pipeline on the DAIC-WOZ corpus. The privacy part reproduced: sine-wave speech makes speaker
identification much harder and Kaldi speech recognition almost impossible. The depression part did not reproduce: under a strict
protocol where the test speakers are never seen during development, every model is at chance. I then investigated *why*. I
validated the supporting paper's FVTC-CNN, tried six modern self-supervised speech models, fusion and fine-tuning, tested stronger
privacy attackers, and ran four follow-up stages. The main finding is that the models memorise the training speakers instead of
learning depression. Removing speaker information with speaker-invariant training fixes the below-chance behaviour but does not
reveal a depression signal. Sine-wave speech protects privacy only against attackers who do not adapt to it."

### A.2 The five research questions and their answers

| Question | Short answer | Key evidence |
|---|---|---|
| RQ1 Can the base paper be reproduced? | Partly: privacy tables yes, depression tables no | Table 1 EER pattern ✓, Table 4 WER 21.1 % vs 20.9 % ✓; Tables 2–3: UAR 0.42–0.58 ✗ |
| RQ2 Does the FVTC-CNN (supporting paper) work on DAIC-WOZ? | Its F1(D) number matches, but the model is at chance | dev F1(D) 0.44 vs 0.46, but UAR ≈ 0.50 on dev and test; "all depressed" gives F1(D) 0.51 |
| RQ3 Are self-supervised embeddings better? | Slightly, but still weak | WavLM + MLP test UAR 0.55 (best of project); fusion and fine-tuning do not help |
| RQ4 Does sine-wave speech protect privacy? | Only against non-adaptive attackers | unmatched EER 36–48 % (near chance) but matched EER 4.5–11 % for most models (Parakeet 21 %); Whisper partly transcribes sine-F1F2F3 |
| RQ5 Is speaker memorisation the cause? | It explains below-chance results, not the missing signal | training curves; Stage 3: speaker identity removed (probe 0.05) but UAR still ≈ 0.50 |

### A.3 What is theirs and what is ours

| Item | Base paper | Supporting paper | This project |
|---|---|---|---|
| Sine-wave speech idea and synthesis | ✓ proposed | – | re-implemented (pYIN + Harvest) |
| Speaker-ID and ASR privacy tests | ✓ | – | reproduced + stronger attackers (new) |
| FVTC matrix and dilated CNN | used | ✓ proposed | re-implemented; validated on test (new) |
| DNN / CNN / combined depression models | ✓ | – | re-implemented; not reproduced |
| Six SSL / ASR embeddings, fusion, fine-tuning | – | – | new |
| Dev search, UAR selection, Harvest pipeline | – | – | new (Stages 1–2b) |
| Speaker-invariant training + speaker probes | – | – | new (Stage 3) |
| Independent verifiers, logged histories, claim checker | – | – | new |

<!-- pagebreak -->

## Part B — Background you must know

### B.1 The task

Decide from a recorded clinical interview whether the speaker is depressed. The label comes from the **PHQ-8**, a questionnaire
with 8 questions, score 0–24. A score **≥ 10** is called *depressed* (class 1, "D"), below 10 *control* (class 0, "C").

**Why speech?** Depression changes *how* people speak: flatter, slower prosody; less articulation effort; longer pauses. Doctors
call the slowing of movement and thought *psychomotor retardation*. These are *paralinguistic* cues — about how something is said,
not what is said.

**Why privacy?** A recording reveals *who* the speaker is (the voice) and *what* they said (the words). In a mental-health interview
both are highly sensitive. The base paper asks: can we keep the "how" and remove the "who" and the "what"?

### B.2 The dataset — DAIC-WOZ

* 189 interviews between a participant and a virtual interviewer called **Ellie** (controlled by a human "wizard", hence
  "Wizard-of-Oz"). Audio, transcripts with start/stop time of each utterance, and PHQ-8 scores.
* Official **AVEC 2017** partitions: train 107, development (dev) 35, test 47 participants. Depressed (official PHQ8_Binary label): 30 / 12 / 14 (participant 409 scores exactly 10 but is labelled 0).
* About 28–30 % of participants are depressed, so the classes are imbalanced.
* The corpus is read-only in this project; audio and transcripts are cached in `data_cache*/`.

### B.3 Splits and leakage — the most important methodological point

* **Subject-level (speaker-disjoint) split.** All audio of one person is in exactly one partition. If segments of the same person
  were in train and test, a model could recognise the *person* — whose label it has already seen — instead of detecting depression.
* **Train** fits model weights and any statistics (scalers, PCA). **Dev** chooses everything else: epoch (early stopping), learning
  rate, layer, classifier, fusion weights. **Test** is used *once* per final configuration, at the end.
* With only 47 test participants (14 depressed), one participant changes participant-level accuracy by 2.1 percentage points; a
  95 % binomial interval on an accuracy of 0.70 with n = 47 is about ±0.13. Small differences are noise.

### B.4 Segmentation (base paper, Sec. 4)

**What the paper says.** "Each recording is divided into non-overlapping segments of at least 5 seconds duration. Multiple
contiguous responses are combined to form a segment if the duration of a response is less than 5 seconds." Result: 13 386 segments
(7255 / 2548 / 3583). The paper does **not** say what happens to answers longer than 5 s, or to the leftover speech.

**Short answer to "what happens if an answer is longer than 5 s?"** It is cut into several consecutive 5-s segments. In this project
every segment is exactly 5.0 s of participant speech — never longer.

**The rule used here — "rule E"** (`src/data/segments.py`, function `build_participant_segments`):

1. **Only the participant's speech is used.** Ellie's (the interviewer's) speech is never part of a segment.
2. **Groups.** Consecutive participant turns that are *not interrupted by Ellie* form one group. As soon as Ellie speaks, the group ends.
3. **Count speech time inside a group.** The durations of the participant's turns are added up; the silent gaps *between* turns are not
   counted (and are removed from the audio).
4. **Cut every 5.0 s.** Whenever the running total reaches 5.0 s, a segment of exactly 5.0 s is cut. Whatever is left of the current
   turn is carried over and counts towards the next segment.
5. **Long answers give several segments:** a 12-s answer → 5 s + 5 s, with 2 s carried over.
6. **Short answers are merged:** a 3-s answer followed by a 4-s answer → one 5-s segment (3 s + the first 2 s of the 4-s answer); the
   remaining 2 s are carried over.
7. **Leftovers are dropped:** when Ellie speaks (or the interview ends), any leftover below 5 s is discarded.
8. **Label:** every segment inherits the participant's label (PHQ-8 ≥ 10 → depressed) — all segments of one person share one label.

**Worked example.**

```
Ellie: "How are you doing today?"
P: answer 1  (3 s)        group 1  (two answers, no Ellie in between)
P: answer 2  (4 s)        group 1
Ellie: "Tell me about your last vacation."
P: answer 3  (12 s)       group 2
Ellie: "Okay."
P: answer 4  (2 s)        group 3
Ellie: ...
```

| Group | Speech | Segments produced | Dropped |
|---|---|---|---|
| 1 | 3 s + 4 s = 7 s | **Seg 1** = answer 1 (3 s) + first 2 s of answer 2 | last 2 s of answer 2 (Ellie speaks next) |
| 2 | 12 s | **Seg 2** = 0–5 s of answer 3; **Seg 3** = 5–10 s of answer 3 | last 2 s |
| 3 | 2 s | none (shorter than 5 s) | all 2 s |

Result: 3 segments, each exactly 5.0 s; 6 s of speech discarded.

**How the audio of a segment is built.** A segment may consist of several pieces ("spans"), e.g. Seg 1 = answer 1 + part of answer 2.
The pieces are joined directly and the pause between them is removed, so the audio is exactly 5.0 s of speech
(`experiments/common/data.py`, `scripts/extract_features.py`). Silences *inside* a single answer are kept, because the transcript
gives only the start and end time of each turn.

**Why rule E? — six readings of the paper's sentence were counted** (`scripts/diagnose_segments.py`, details in `ASSUMPTIONS.md` §2):

| Rule | What happens to long / short answers | Train | Dev | Test | Total |
|---|---|---|---|---|---|
| Paper | (not fully specified) | 7255 | 2548 | 3583 | 13 386 |
| A (earlier code) | an answer ≥ 5 s is one segment; short answers merged and cut to 5.0 s | 5993 | 2599 | 3316 | 11 908 |
| B | long answer kept whole; short answers merged (time span) | 5879 | 2483 | 3235 | 11 597 |
| C | as B, merged length counted as speech time | 4993 | 2020 | 2743 | 9 756 |
| D | long answers cut into 5-s chunks, no carry-over | 6265 | 2576 | 3399 | 12 240 |
| **E (used)** | **cut into 5-s chunks, remainder carried over within the group** | **6845** | **2780** | **3739** | **13 364** |
| F | total speech time ÷ 5 s | 9222 | 3498 | 4790 | 17 510 |

Rule E is closest to the paper's total (13 364 vs 13 386). No rule matches all three splits (rule E is 0.94 / 1.09 / 1.04 × the
paper's split sizes), so the authors' exact rule remains unknown; no rule was tuned to force the numbers.

**Consequences worth knowing for the viva.**

* All segments have the same length (5.0 s), so d-vectors and FVTC matrices are comparable across segments.
* Talkative participants contribute more segments. With about 64 segments per training speaker, all carrying the same label, a model
  can learn *who* is speaking instead of depression — the speaker-memorisation problem found throughout the project.
* Participant 385 gets **zero** segments: all of their answers were very short (about 1 s each, 62 s in total), so no group ever reached
  5 s. That is why the speaker experiments use 188 speakers instead of 189.

<!-- pagebreak -->

## Part C — The two papers explained

### C.1 Base paper (Dumpala et al., SMM 2021) in plain words

**Aim.** Show that sine-wave speech (a) hides who is speaking — the fewer formants, the better — and (b) still lets a model detect
depression, "albeit with degradation" compared with normal speech. A small ASR experiment checks whether the words are hidden.

**Method in six steps.**

1. Cut DAIC-WOZ into ≥ 5-s segments (13 386).
2. Make five sine-wave versions of every segment: sine-F1, sine-F2, sine-F3, sine-F1F2, sine-F1F2F3.
3. Speaker test: GE2E speaker embeddings (d-vectors) → logistic regression and a small DNN → equal error rate (EER).
4. Depression models: (i) DNN on d-vectors, (ii) the dilated CNN of Huang et al. on formant correlation matrices (FVTC), (iii) a
   combined network that concatenates both branches.
5. ASR test: Kaldi ASpIRE recogniser → word error rate (WER).
6. Report F1 of the depressed class, F1 of the control class, accuracy.

**Published results [Paper].** Speaker EER rises from 1.29 % (speech) to 8–25 % (sine-wave, matched) and 40–49 % (unmatched).
Depression F1(D): speech 0.32 / 0.41 / 0.42 (DNN / CNN / combined); sine-F1F2F3 0.26 / 0.38 / 0.39; single formants 0.00.
Kaldi WER: 20.9 % (speech), 97.7–99.7 % (sine-wave).

**What is missing from the paper.** Optimiser, learning rate, epochs, batch size, early stopping, model selection, segment- or
participant-level evaluation, number of runs, exact segmentation. Also an internal inconsistency: Table 2 reports F1(C) = 0.82
with accuracy 0.58 for the single-formant models — an "all control" classifier with F1(C) 0.82 would have accuracy ≈ 0.70.

![Base-paper architecture (redrawn).](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/base_paper_architecture.png)

### C.2 Supporting paper (Huang, Epps & Joachim, ICASSP 2020) in plain words

**Idea.** Depressed speech shows less coordinated articulation. *Vocal tract coordination* (VTC, Williamson et al.) measures how
feature contours (formants, MFCCs) move together at different time lags. The classical version samples only some lags at four time
scales. Huang et al. keep **all** lags (**full VTC, FVTC**) and let a **CNN with four dilated convolutions** — one per time scale —
learn which lags matter.

**Protocol on DAIC-WOZ.** One matrix per interview; features FMT (formants), SCF (spectral centroids), MFCC, ΔMFCC; Adam, batch 107
(the whole training set), up to 200 epochs, early stopping on dev F1(D). Results are reported on the dev set.

**Published.** Mean of 30 runs: F1(D) 0.46 / 0.42 / 0.40 / 0.37, UAR 0.656 / 0.646 / 0.633 / 0.595.

**Why it matters here.** The base paper's CNN branch *is* this network applied to 5-s segments. If the building block does not
work, the base paper's CNN results cannot work either. It also gives the only published training recipe (lr 3e-5), which we used
where the base paper is silent.

![FVTC matrix and dilated CNN (redrawn).](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/fvtc_cnn_architecture.png)

### C.3 How the papers connect to each other and to this project

Huang et al. (2020) → provides the FVTC-CNN → used by Dumpala et al. (2021) as one of three depression models → re-implemented
here, validated separately, and extended with SSL models, stronger privacy tests and speaker-invariant training.

<!-- pagebreak -->

## Part D — Concepts, one by one

### D.1 Formants and LPC

The vocal tract (throat, mouth, lips) is a tube whose resonances are called **formants**: F1 (≈ 300–900 Hz, jaw opening / tongue
height), F2 (≈ 900–2500 Hz, tongue front/back), F3 (≈ 2000–3500 Hz, lip rounding and speaker-specific detail). Vowels are mostly
identified by F1 and F2.

**Linear predictive coding (LPC).** Each sample is predicted from the previous p samples: s[n] = Σ_{k=1}^{p} a_k s[n−k] + e[n], i.e.
an all-pole filter H(z) = 1 / (1 − Σ a_k z^{−k}). The roots of the denominator come in pairs r e^{±jθ}; each pair is a resonance with
frequency F = θ f_s / 2π and bandwidth B = −ln(r) f_s / π. Praat fits the a_k with the **Burg** algorithm. Settings: 16 kHz, 50 ms
window, 12.5 ms shift, maximum formant 5500 Hz.

### D.2 Sine-wave speech — the seven steps

1. STFT magnitude |X(t, f)|: 1024-point FFT, 50 ms frames, 12.5 ms shift.
2. F1, F2, F3 per frame with Praat.
3. Amplitude of formant i in frame t: A_i(t) = |X(t, F_i(t))| (spectrogram value at that frequency).
4. Voicing: a frame is voiced if a pitch (F0) is found (paper: Harvest; our baseline: pYIN; Harvest added in Stage 1). Unvoiced
   frames get formant 0, because LPC formants are unreliable for noise-like sounds.
5. One sinusoid per formant with **continuous phase**: y_i[n] = A_i(t) sin(φ_i(t) + 2π F_i(t) n / f_s), with
   φ_i(t+1) = φ_i(t) + 2π F_i(t) H / f_s (H = hop). Without the phase update every frame boundary would click.
6. Combinations are sums: sine-F1F2 = y_1 + y_2; sine-F1F2F3 = y_1 + y_2 + y_3.
7. Multiply by the loudness contour (frame RMS of the original, normalised to [0, 1]).

**Result:** whistles that keep timing, rhythm, loudness and formant movement but no pitch harmonics, voice quality or fine
spectral detail. **Why it might protect privacy:** identity lives in voice quality, pitch and spectral detail (removed); words need
the full formant pattern plus consonant noise (largely removed); depression cues such as slowed articulation are partly kept.

![Sine-wave synthesis chain as implemented.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/sinewave_synthesis.png)

### D.3 Voicing detectors: pYIN vs Harvest

Both estimate F0 and decide voiced/unvoiced per frame. **pYIN** (probabilistic YIN) uses a distribution over thresholds of the YIN
difference function and a hidden Markov model; **Harvest** (from the WORLD vocoder) is designed for robust F0 in speech
synthesis. The paper used Harvest plus a threshold on rapid F0 changes. Our baseline used pYIN (documented deviation); Stage 1
added Harvest. While doing so we found the baseline pYIN voicing is shifted by 25 ms against the formant frames (librosa centres its
frames); it was kept in the baseline for reproducibility and fixed in the Harvest path.

### D.4 Speaker embeddings (GE2E d-vectors) and speaker identification

A **GE2E** model (generalised end-to-end loss) is an LSTM trained so that utterances of the same speaker cluster around that
speaker's centroid and away from other centroids. Its output, a 256-D L2-normalised **d-vector**, contains speaker identity.
The authors' own model is not public; we used **Resemblyzer**, a public GE2E model.

**Speaker identification test:** 25 random training and 15 test segments per speaker (188 speakers); logistic regression and a DNN
predict the speaker. **Matched** = train and test on the same representation (an attacker who has sine-wave samples of the
speaker). **Unmatched** = train on speech, test on sine-wave speech (an attacker who only has normal recordings).

### D.5 Equal error rate (EER)

Treat every (test segment, candidate speaker) pair as a verification trial with score P(speaker | segment). Target trials: the true
speaker; non-target trials: every other speaker. For a threshold: FAR = accepted non-targets / all non-targets; FRR = rejected
targets / all targets. The **EER** is where FAR = FRR. 0 % = perfect identification, 50 % = chance. **For privacy, higher is better.**

### D.6 VTC and FVTC

For K contours x_1..x_K over T frames (z-normalised), the normalised delayed correlation is

  r^d_ij = Σ_{t=0}^{T−d−1} x_i[t] x_j[t+d] / √(r^0_ii r^0_jj).

It is the correlation between contour i and contour j shifted by d frames. FVTC stacks, for every pair (i, j), all delays d = 0..D:
R_ij = [r^0_ij … r^D_ij]; the matrix has K² rows and D + 1 columns (9 × 101 for three formants with D = 100).

*Our documented assumption:* contours are mean-removed ("centred") before Eq. 1. With raw formant frequencies (always positive)
all correlations sit near 1 and no model learned anything (we tested this). The paper says "normalised correlation" without saying
whether features are standardised.

### D.7 The dilated CNN

* Input K² × (D+1): the K² streams are channels, the delays are the "time" axis.
* A **dilated convolution** with kernel size 15 and dilation n looks at delays d, d+n, …, d+14n. Four branches (n = 1, 3, 7, 15) see
  short to long lag ranges (receptive fields 15, 43, 99, 211 delays) — the CNN version of VTC's four time scales.
* Concatenate (128 channels) → BatchNorm → LeakyReLU → MaxPool → Conv_5 (stride 2) → BN → LeakyReLU → Dropout → Conv_6 (stride 2)
  → BN → LeakyReLU → flatten (384) → FC 32 → FC 32 (ℓ2 0.01) → softmax (2).
* **BatchNorm** re-centres and re-scales activations; **LeakyReLU** f(x) = max(0.01x, x) avoids dead units; **Dropout** randomly
  zeros activations during training; **ℓ2** penalises large weights.

### D.8 The combined network

d-vector branch 256 → 128 → 128 → 128 and CNN branch (32) → concatenate (160) → 2-way softmax. The idea: speaker-embedding
information and articulatory-coordination information may be complementary.

### D.9 Self-supervised and ASR speech models

All take 16 kHz audio and output one vector per 20 ms (Parakeet: 80 ms). Each layer gives a different representation: lower layers
≈ acoustics and speaker, middle ≈ phonetics and prosody, upper ≈ the training target.

| Model | How it learns | Checkpoint used | Layers × dim |
|---|---|---|---|
| wav2vec 2.0 | contrastive: pick the true quantised latent of a masked frame among distractors | wav2vec2-base | 12 × 768 |
| HuBERT | masked prediction of k-means cluster labels | hubert-base-ls960 | 12 × 768 |
| WavLM | HuBERT-style + denoising of overlapped/noisy speech | wavlm-base-plus | 12 × 768 |
| XLS-R | wav2vec 2.0 objective on 128 languages | wav2vec2-xls-r-300m | 24 × 1024 |
| Whisper | supervised ASR / translation (encoder used) | whisper-small | 12 × 768 |
| Parakeet | supervised CTC ASR, FastConformer (encoder used) | parakeet-ctc-0.6b | 24 × 1024 |

**Masked prediction in one sentence:** hide parts of the input and make the network predict them from context; to succeed it must
learn the structure of speech, so its hidden layers become general-purpose features. **Frozen** = weights unchanged; we average
each layer over time (mean pooling) and train a small classifier on top. **Fine-tuning** = update all weights for the task.
"ParaKIt" in the original brief could not be found; NVIDIA Parakeet was used (to be confirmed).

### D.10 Classifiers, fusion and analysis tools

* **Standardisation (z-score):** x' = (x − μ_train) / σ_train, with training statistics only.
* **Logistic regression:** p(D | x) = σ(wᵀx + b); C = inverse regularisation. **SVM (RBF):** maximum-margin separator with kernel
  exp(−γ‖x − x'‖²). **Random forest:** many trees on bootstrap samples, votes averaged. **MLP:** two hidden layers (256, 128).
* **Class weighting:** errors on the minority class cost more, w_c = N / (2 N_c).
* **Layer probe:** a logistic regression per layer; the layer with the best dev UAR is kept.
* **Feature-level fusion:** concatenate embeddings (optionally after PCA) → one classifier. **Decision-level fusion:** one classifier
  per model, combine probabilities (mean, weighted, majority vote).
* **PCA:** directions of maximum variance. **t-SNE / UMAP:** 2-D maps that keep neighbours close. **CKA:** similarity of two
  representation spaces (0–1). **Silhouette:** how well points sit in their own cluster (−1 … 1).

### D.11 Speaker-invariant training (Stage 3)

* **Per-speaker normalisation (psn):** z-score every participant's features with that participant's own mean and standard deviation.
  Whatever is constant for a speaker — most of the identity — disappears. It needs no labels but needs several segments of every
  test speaker (it is *transductive*), and it also removes any depression cue that is constant within a speaker.
* **Adversarial speaker loss (adv) with gradient reversal:** a speaker classifier is attached to the network's last hidden layer
  through a *gradient-reversal layer* (identity on the forward pass, multiplies the gradient by −λ on the backward pass). The speaker
  head learns to recognise the 106 training speakers; the encoder is pushed to make that impossible. λ is warmed up over 20 epochs.
* **Speaker probe:** to *measure* how much identity is left, a fresh logistic regression is trained on the frozen last hidden layer
  to identify the 35 *dev* speakers (half of each speaker's segments for training, half for testing). Chance = 1/35 = 0.029.

![Stage 3 architecture.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/stage3_speaker_invariant.png)

<!-- pagebreak -->

## Part E — Evaluation metrics (with worked examples)

With depressed = positive: TP, FP, TN, FN.

* **Accuracy** = (TP + TN) / N — misleading with imbalance ("always control" gives 0.74 on test segments, 0.70 on participants).
* **Precision(D)** = TP / (TP + FP); **Recall(D)** (sensitivity) = TP / (TP + FN).
* **F1(D)** = 2PR / (P + R); **F1(C)** the same with control as the positive class; **macro-F1** = their mean.
* **UAR** (unweighted average recall) = (Recall(D) + Recall(C)) / 2 = balanced accuracy. **Chance is 0.50 regardless of
  imbalance.** It is the most honest single number here and our main metric.
* **ROC / AUC:** true-positive rate vs false-positive rate over all thresholds; AUC = probability that a random depressed sample
  scores above a random control (0.5 = chance).
* **Segment vs participant level:** every 5-s segment is a sample, or one decision per person (majority vote or mean probability).
* **WER** = (substitutions + deletions + insertions) / reference words.

**Worked example 1 — why accuracy misleads and UAR does not.** 100 participants, 30 depressed.
A says "control" for everyone: accuracy 0.70, Recall(D) 0, Recall(C) 1, **UAR 0.50**, F1(D) 0.
B finds 18 of 30 depressed and wrongly flags 28 of 70 controls: TP 18, FN 12, FP 28, TN 42 → accuracy 0.60 (lower than A!),
Recall(D) 0.60, Recall(C) 0.60, **UAR 0.60**, Precision(D) 0.39, F1(D) 0.47. B is the useful one.
C says "depressed" for everyone: Precision(D) 0.30, Recall(D) 1, **F1(D) 0.46** — a high F1(D) for a useless model. This is exactly
what happened in the FVTC-CNN study and in Stage 2 (dev F1(D) of "all depressed" = 0.511 on the FVTC dev set, 0.579 on Stage-2 dev
segments).

**Worked example 2 — EER.** Targets scores 0.9, 0.8, 0.7, 0.4, 0.2; non-targets 0.6, 0.5, 0.3, 0.2, 0.1. At threshold 0.45: FRR = 2/5
(0.4 and 0.2 rejected), FAR = 2/5 (0.6 and 0.5 accepted) → **EER = 40 %**.

**Worked example 3 — one delayed correlation.** x = [1, −1, 1, −1]. d = 0: Σ x·x = 4, normalised by 4 → r⁰ = 1. d = 1: three products
of −1 → −3/4 = −0.75. d = 2: 1 + 1 = 2 → 0.5. The row [1, −0.75, 0.5, …] describes the rhythm of the contour.

**Worked example 4 — why speaker memorisation is easy.** 107 training speakers, 6845 segments (≈ 64 per speaker), one label per
speaker. A network that learns "this voice → this label" fits all 6845 segments with 107 rules — and a d-vector identifies speakers
almost perfectly (EER ≈ 1–3 %). That rule is useless for new speakers.

**Reading training curves.** Train (blue) vs validation (orange): both losses falling = healthy; train loss → 0 while validation
loss rises = **overfitting** (memorisation); both flat and high = underfitting; validation UAR < 0.5 = a systematic shortcut that
reverses on new speakers.

![Training curves of the speech d-vector DNN: train accuracy → 1, validation loss rising from epoch 1 — speaker memorisation.](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/curves/speech_dnn.png)

<!-- pagebreak -->

## Part F — The pipeline and the code

![The implemented pipeline.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/pipeline_overall.png)

### F.1 Step by step, with the script that does it

| Step | What happens | Where in the code |
|---|---|---|
| 1 Data | read DAIC-WOZ zips in place, cache audio and transcripts, labels PHQ-8 ≥ 10 | `src/data/loader.py` |
| 2 Segment | rule E, 13 364 segments of 5.0 s | `src/data/segments.py` |
| 3 Synthesise | formants, voicing, amplitudes, loudness, sinusoids | `src/audio/formants.py`, `src/audio/sinewave.py`, `experiments/common/make_segment_audio.py` |
| 4a d-vectors | Resemblyzer GE2E | `src/features/embeddings.py`, `scripts/extract_features.py` |
| 4b FVTC | centred segment FVTC 9 × 101 | `scripts/diagnose_fvtc.py:centered_fvtc` (literal: `src/features/fvtc.py`) |
| 4c SSL | layer-wise pooled embeddings | `experiments/ssl/extract_ssl.py` |
| 5 Models | DNN, dilated CNN, combined; SSL classifiers; fusion | `src/models/networks.py`, `experiments/common/trainer.py`, `experiments/ssl/classify.py`, `experiments/fusion/run_fusion.py` |
| 6 Privacy | speaker EER, t-SNE, WER | `scripts/run_speaker_clf.py`, `experiments/privacy/ssl_speaker_eer.py`, `experiments/privacy/asr_wer.py` |
| 7 Base-paper re-run | Tables 2–3 with logs, 5 seeds | `experiments/main_paper/run_depression_logged.py`, `summarize.py` |
| 8 Huang validation | whole-file features, FVTC-CNN studies | `experiments/fvtc_cnn/extract_frame_features.py`, `run_fvtc_cnn.py` |
| 9 Stage 1 | Harvest synthesis, embeddings, tuned speaker ID | `experiments/harvest/*.py` |
| 10 Stage 2 / 2b | dev search, final runs, UAR re-selection | `experiments/stage2/run_search.py`, `run_reselect_uar.py` |
| 11 Stage 3 | speaker-invariant trainer, search + final | `experiments/stage3/trainer_si.py`, `run_si.py` |
| 12 Verify | recompute all metrics; check every quoted number | `experiments/stage2/verify_outputs.py`, `verify_reselect.py`, `experiments/stage3/verify_si.py`, `reports/verify_claims.py` |

### F.2 Key functions to name in a viva

| File | Function | Role |
|---|---|---|
| `src/audio/formants.py` | `estimate_formants_praat`, `estimate_f0_and_voicing`, `estimate_f0_and_voicing_harvest`, `prepare_formant_tracks` | formants, pYIN / Harvest voicing, amplitudes |
| `src/audio/sinewave.py` | `_synthesize_sine_from_track`, `synthesize_sine_waves` | phase-continuous sinusoid synthesis |
| `src/models/networks.py` | `DepressionDNN`, `SpeakerDNN`, `DilatedCNN`, `CombinedDepressionNet` | the base-paper networks |
| `experiments/common/trainer.py` | `train_logged` | training with per-epoch logs, early stopping, checkpoint selection |
| `experiments/common/metrics.py` | `binary_report`, `aggregate_participants`, `multiclass_eer` | all metrics |
| `experiments/fvtc_cnn/run_fvtc_cnn.py` | `fvtc_matrix`, `run_one` | Huang Eq. 1/4/5 on whole files |
| `experiments/stage3/trainer_si.py` | gradient-reversal layer, adversary, `min_epoch` | speaker-invariant training |
| `experiments/stage3/check_equivalence.py` | – | proves the new trainer equals the old one when the adversary is off |

### F.3 Engineering rules the project followed

* Every network saves a per-epoch history JSON; every curve is re-drawn from it.
* New experiments write to new folders under `results/`; old results are never overwritten (checked against a checksummed backup).
* Seeds recorded; deterministic cuDNN in Stages 2–3; regenerated audio reproduces cached embeddings exactly (cosine 1.000).
* Independent verifiers recompute every metric from saved predictions and check labels against the official files.

<!-- pagebreak -->

## Part G — Results in plain words

### G.1 Reproduction of the base paper

| Experiment | [Paper] | [Reproduced] | Verdict |
|---|---|---|---|
| Segments | 13 386 | 13 364 | close; exact rule unknown |
| Table 1 matched EER, speech / sine-F1F2F3 (LR) | 1.29 / 8.05 % | 2.72 / 15.13 % raw; 0.58 / 9.48 % standardised; 7.65 % Harvest + tuned | pattern ✓, values closer after tuning |
| Table 1 unmatched EER | 40–49 % | 32–50 % | ✓ near chance |
| Figure 1 t-SNE | clusters (speech) vs clutter (sine) | same | ✓ |
| Table 4 Kaldi WER, speech / sine | 20.9 / 97.7–99.7 % | 21.1 / 98.4–100 % | ✓ |
| Tables 2–3 combined F1(D), speech | 0.42 | 0.20 (UAR 0.42, below chance) | ✗ |
| Tables 2–3, all 18 cells | – | segment UAR 0.42–0.56 | ✗ at chance |

**Plain words:** the privacy half reproduces; the depression half does not. On speech the models are even *below* chance, and speech
is the worst input rather than the best. The training curves explain why: the networks memorise training speakers.

### G.2 Supporting paper (FVTC-CNN)

Mean of 30 runs, dev F1(D) 0.44 / 0.43 / 0.34 / 0.37 (FMT / SCF / MFCC / ΔMFCC) vs [Paper] 0.46 / 0.42 / 0.40 / 0.37 — the number
matches. But: (1) "everyone depressed" already gives dev F1(D) 0.511, and about half the runs choose such a checkpoint because early
stopping uses F1(D); (2) UAR is 0.50–0.53 on dev (paper 0.60–0.66); (3) on the test set every feature set is at chance (UAR
0.47–0.50), also with UAR-based early stopping; (4) the best-of-grid SCF model (dev F1(D) 0.63) gets test F1(D) 0.21. **Plain words:**
the published number is reproducible, but it does not show that the model detects depression.

### G.3 SSL embeddings, fusion, fine-tuning [New]

* Best: **WavLM layer 10 + MLP**, test UAR 0.550 (segment), 0.569 (participant) — the best held-out result of the project, but weak.
* Ranking (dev-chosen classifier): WavLM 0.543 > Whisper 0.536 > HuBERT 0.532 > XLS-R 0.516 > Parakeet 0.509 > wav2vec 2.0 0.485 >
  GE2E 0.43–0.47 (below chance).
* Upper-middle layers are best; averaging all layers is worse.
* Fusion: 0.47–0.54 (no gain). Fine-tuning WavLM: 0.44 (worse; 93 % training accuracy after one epoch = memorisation).
* Geometry: segments of the same speaker cluster strongly; depressed and control participants are fully mixed (silhouette 0.00).
* Gender confound: women are more often depressed than men in train (38 % vs 24 % of segments) but not in test; every model is below
  chance on men.

### G.4 Privacy [New, except Tables 1 and 4]

* **Unmatched attacker** (trained on normal speech): EER 36–48 % on sine-F1F2F3 — near chance, as the paper says.
* **Matched attacker** (trained on sine-wave speech): EER 4.5–11 % for most models (Parakeet 21 %), and 40–71 % top-1 identification among 188 speakers (chance 0.5 %).
* **Words:** Kaldi recognises nothing (98–100 % WER), but **Whisper** transcribes speech at 11.9 % and sine-F1F2F3 at 88.5 % WER with
  some sentences almost word for word.
* **Plain words:** sine-wave speech protects against attackers who do not adapt to it; it is not anonymisation.

### G.5 Follow-up stages [New]

* **Stage 1 — Harvest voicing + tuned speaker ID.** Harvest makes sine-wave speech slightly *more* identifiable (matched EER −0.89 pp
  on average); tuning lowers EER by about 4 pp; sine-F1F2F3 LR EER 7.65 % (Harvest) vs 8.05 % [Paper].
* **Stage 2 — dev search** (lr × class weights; 432 search + 108 final runs; selection by dev F1(D), the paper's metric). F1(D) rose,
  but only because more segments were labelled depressed: 50 of 180 final runs call every test segment depressed; test UAR 0.45–0.51.
  Harvest vs pYIN: no difference.
* **Stage 2b — select by dev UAR instead.** All-depressed runs 50 → 32; test UAR unchanged (0.45–0.52).
* **Stage 3 — speaker-invariant training** (288 search + 162 new final runs; checkpoint by dev UAR, epoch ≥ 20):

| Arm | Mean test UAR (segment) | vs control | Dev speaker probe (chance 0.029) |
|---|---|---|---|
| base (control) | 0.485 | – | 0.226 |
| per-speaker normalisation | 0.496 | +0.011, p = 0.55 | 0.052 |
| adversarial speaker loss | 0.500 | +0.014, p = 0.15 | 0.224 |

**Plain words:** per-speaker normalisation removes the identity — and nothing is left; the adversary fools its own speaker head
(0.040 vs chance 0.009) but not a fresh probe on new speakers. The small gains come only from 5 below-chance control cells moving
up to chance (speech and sine-F3 models). Probe accuracy and test UAR are uncorrelated (r = −0.18). The minimum-epoch UAR checkpoint
removes the degenerate "all depressed" models (0 / 0 / 1 of 90 runs).

### G.6 Unsuccessful experiments — and why they still count

Each one ruled out an explanation: the literal FVTC (no learning → centred variant), the fixed protocol (→ dev search), F1(D)
selection (→ UAR selection), pYIN (→ Harvest), d-vectors (→ SSL models), single models (→ fusion), frozen models (→ fine-tuning),
speaker shortcut (→ speaker-invariant training). After all of them the conclusion is robust: with these features and this corpus,
no model detects depression on unseen speakers above chance.

<!-- pagebreak -->

## Part H — Contributions and limitations

### H.1 Contributions (what you can claim)

1. Complete, documented re-implementation of the base paper on DAIC-WOZ, every unspecified choice recorded.
2. Clear reproduction verdict: Tables 1, 4 and Figure 1 reproduced; Tables 2–3 not; an inconsistency in the paper's Table 2 found.
3. Test-set validation of the FVTC-CNN, showing that its published dev F1(D) is matched by degenerate all-depressed models.
4. First comparison of six SSL/ASR front ends for this task on speech and sine-wave speech (layers, geometry, gender, fusion,
   fine-tuning).
5. Stronger privacy evaluation (matched attackers, seven embeddings, Whisper).
6. A diagnosis through four follow-up stages, ending with speaker-invariant training and speaker probes.
7. Reproducibility infrastructure: logged histories, independent verifiers, automatic check of every quoted number.

### H.2 Limitations (say them before the examiner does)

* Authors' GE2E model and exact segmentation not available (Resemblyzer; 13 364 vs 13 386 segments).
* One official split with 35 dev and 47 test speakers: ±0.13 on participant accuracy; dev selections transfer poorly to test.
* Assumptions where the paper is silent (training protocol, centred FVTC, pYIN in the baseline); WER on 1500 turns instead of
  7255 segments.
* Few fine-tuning runs (one model, one seed); one checkpoint size per SSL family.
* Stage 3: psn is transductive and removes speaker-constant cues; the adversary acts on one layer with two λ values; psn + adv not run.
* No ASR trained on sine-wave speech; "ParaKIt" assumed to be Parakeet.

### H.3 Implemented vs proposed (be precise in the viva)

Implemented: everything in Parts F–G. **Proposed but not implemented:** psn + adversarial combined arm; cross-validation over all
189 speakers; participant-level training (one sample per speaker); ASR / speaker models trained on sine-wave speech; WavLM-large and
LoRA / adapters with a speaker-adversarial loss; other corpora.

<!-- pagebreak -->

## Part I — Likely viva questions with model answers

### I.1 Motivation and problem

1. **Why is speech useful for depression detection?** — Depression changes prosody and articulation (psychomotor retardation):
   flatter pitch, slower rate, longer pauses, less coordinated articulators. Speech is cheap, remote and non-invasive.
2. **What is the privacy problem?** — A recording carries identity (voice) and content (words) in addition to the clinical cues.
   Removing names is not enough because the voice identifies; standard anonymisation may remove the clinical cues.
3. **What is sine-wave speech?** — Two or three sinusoids that follow the frequency and amplitude of the first formants, multiplied
   by the loudness contour. It keeps articulation dynamics and timing but removes pitch harmonics, voice quality and spectral detail.
4. **What is your problem statement in one sentence?** — Test whether sine-wave speech gives a depression detector that works on
   unseen speakers while preventing identification and transcription, under a strict leakage-free protocol, and explain why not.

### I.2 Literature

5. **What is VTC?** — Vocal tract coordination: correlations between articulatory feature contours at many time lags, introduced
   by Williamson et al.; reduced coordination is associated with depression.
6. **What does Huang et al. add?** — The full matrix of all lags (FVTC) instead of subsampled lags + eigenvalues, and a CNN with four
   dilated convolutions that mimic the four VTC time scales.
7. **What other approaches exist?** — Hand-crafted prosodic/spectral features with SVMs; CNN+LSTM on spectrograms (DepAudioNet);
   multimodal interview models (Al Hanai et al.); self-supervised speech representations (Wu et al. 2023).
8. **What privacy techniques exist for speech?** — Deletion, encryption, federated learning, anonymisation (VoicePrivacy).
9. **What is the research gap?** — An unverified utility claim with an unreported protocol, a weak threat model, optimistic
   dev-set evaluation in the building block, no modern front ends, and the untested speaker confound.

### I.3 Base and supporting paper

10. **What exactly did the base paper claim?** — Sine-F1F2F3 keeps most depression information (combined F1(D) 0.39 vs 0.42 on
    speech) while speaker EER rises and Kaldi WER ≈ 98 %.
11. **What did the base paper not report?** — Optimiser, learning rate, epochs, batch, early stopping, selection metric,
    evaluation level, number of runs, exact segmentation.
12. **Did you find any problem in the paper?** — Table 2 single-formant rows: F1(C) 0.82 with accuracy 0.58 is inconsistent for an
    all-control classifier on one test set (it would give ≈ 0.70).
13. **How does the supporting paper evaluate?** — Train on train, select and report on the 35-speaker dev set; the selection metric
    is F1(D); mean of 30 runs and best of a grid.

### I.4 Methodology

14. **Why 5-s segments?** — The base paper's design: enough speech for a d-vector and a correlation matrix, and many training samples.
15. **How did you segment?** — Rule E: accumulate participant speech within uninterrupted groups and cut every 5.0 s; 13 364 segments
    vs the paper's 13 386; six rules tested, none matches all three splits.
16. **Why did you use pYIN instead of Harvest?** — The baseline was built with pYIN (available, robust); Harvest was added in Stage 1
    to follow the paper; it changed speaker EER slightly and depression results not at all.
17. **Why Resemblyzer?** — The authors' GE2E model trained on LibriSpeech + VoxCeleb is not public; Resemblyzer is a public GE2E model.
18. **Why did you centre the FVTC?** — With raw positive formant frequencies the correlations are ≈ 1 everywhere and no model learned;
    the paper's "normalised correlation" does not specify standardisation. Adopted because it is usable, not because it scores higher.
19. **Which training protocol did you use for the base-paper models?** — Adam, lr 3e-5 (Huang's DAIC value), batch 16, ≤ 200 epochs,
    patience 50, epoch chosen on dev macro-F1, 5 seeds; later a dev search (Stage 2) and a UAR rule with minimum epoch 20 (Stage 3).
20. **Why did you select by macro-F1 / UAR instead of F1(D)?** — F1(D) is maximised by calling everyone depressed; it selected
    near-untrained models. UAR is 0.5 for every trivial classifier.
21. **How did you prevent leakage?** — Official speaker-disjoint partitions; scalers / PCA / per-speaker statistics fitted only where
    allowed; every choice on dev; test once per final configuration; verifiers confirm no test metrics on non-final runs.
22. **Why segment- and participant-level results?** — The paper is unclear which it used; participant level is clinically meaningful,
    segment level has more samples. We report both.

### I.5 Metrics

23. **Why UAR as the main metric?** — Chance is 0.50 regardless of class balance; accuracy rewards "always control" (0.74), F1(D)
    rewards "always depressed".
24. **What is EER and why is higher better for privacy?** — The error rate where false acceptances equal false rejections; 50 % means
    the attacker cannot tell speakers apart.
25. **What do matched and unmatched mean?** — Matched: the attacker trains on the same representation (has sine-wave samples).
    Unmatched: trains on normal speech, tests on sine-wave speech.
26. **What is WER?** — (S + D + I) / N; 100 % means nothing correct. Almost all sine-wave errors in Kaldi are deletions.
27. **How uncertain are your test results?** — 47 test speakers: about ±0.13 on participant accuracy; seed std is smaller but
    understates the uncertainty; we used 5 seeds and Wilcoxon tests across cells in Stage 3.

### I.6 Results

28. **What did you reproduce?** — Sine-wave synthesis, Table 1 qualitatively (quantitatively close after standardisation/tuning),
    Figure 1, Table 4 quantitatively (21.1 % vs 20.9 %).
29. **What did you not reproduce?** — Tables 2–3 (all at chance), Huang's UAR / F1(H) / accuracy, the ordering speech > sine-F1F2F3 >
    single formants.
30. **Why are your depression numbers lower than the paper's?** — Our protocol keeps test speakers unseen and selects on dev; the paper
    does not report its protocol. Seeds, segmentation, FVTC variants, class weights, selection metrics, voicing and speaker-invariant
    training were all varied and the result is stable. We never tuned towards the paper's numbers.
31. **Why is speech worse than sine-wave speech in your results?** — Speech d-vectors carry the most speaker identity, so the models
    memorise speakers fastest; sine-wave d-vectors carry less (train accuracy saturates at 0.76–0.80), so they overfit less.
32. **Isn't Huang's F1(D) reproduced?** — The number yes, the method no: an all-depressed classifier reaches 0.511 on dev; about half
    the runs pick such a checkpoint; UAR is at chance on dev and test.
33. **Which SSL model is best and why?** — WavLM (layer 10 + MLP, test UAR 0.55): trained with denoising/speaker-mixture data, strongest
    on SUPERB paralinguistic tasks. Still weak.
34. **Why does fusion not help?** — Every embedding is dominated by speaker identity; concatenating more of it gives more to memorise,
    not complementary depression cues.
35. **Why is fine-tuning worse than frozen?** — 95 M parameters adapt to 107 training speakers within one epoch (93 % training accuracy)
    and memorise them.
36. **What is the gender confound?** — More depressed women than men in train, not in test; models partly learn a gender direction
    that does not transfer; every model is below chance on men.
37. **Does sine-wave speech protect privacy?** — Against non-adaptive attackers yes (unmatched EER 36–48 %, Kaldi WER 98–100 %);
    against an attacker trained on sine-wave speech no (matched EER 4.5–11 % for most models), and Whisper partly transcribes sine-F1F2F3 (88.5 % WER).
38. **What did Stage 2 show?** — A dev search raised F1(D) only by labelling more segments depressed (50/180 all-depressed runs);
    UAR stayed at chance; Harvest = pYIN for depression.
39. **What did Stage 2b show?** — Selecting by dev UAR reduced degenerate models (50 → 32) but left test UAR unchanged, because no
    configuration had a real signal on dev either (best dev UAR 0.48–0.53).
40. **What did Stage 3 show?** — Removing speaker information does not reveal depression: mean test UAR 0.485 / 0.496 / 0.500
    (base / psn / adv), no significant gain; psn removes identity (probe 0.052), the adversary does not for new speakers (0.224).
41. **Why did the adversary not remove speaker identity?** — It was trained to fool a classifier of the 106 *training* speakers; it
    achieved that (0.040 vs 0.009), but the representation still separates *new* speakers. Invariance to a fixed set of classes is
    not invariance to speaker identity in general.
42. **So is speaker memorisation the cause or not?** — It is the cause of the *below-chance* results (removing it moves those cells to
    chance), but not of the missing above-chance detection: with identity removed, there is no depression signal left in these features.

### I.7 Contributions, limitations, future work

43. **What is your main contribution?** — An independent, verified answer that the depression results do not transfer to unseen
    speakers, with a diagnosis (speaker memorisation; no speaker-independent signal in these features) and a stronger privacy test.
44. **What is new compared with the papers?** — SSL comparison, fusion, fine-tuning, matched attackers, Whisper, dev search, UAR
    selection, Harvest pipeline, speaker-invariant training, speaker probes, verification infrastructure.
45. **Biggest limitation?** — One small official split (35 / 47 speakers) and unavailable author resources (GE2E model, exact segmentation).
46. **What would you do next?** — Cross-validation over all 189 speakers; participant-level training; psn + adversary; adaptive ASR
    trained on sine-wave speech; WavLM-large with LoRA and a speaker-adversarial loss; other corpora.
47. **Could your negative result be a bug?** — Unlikely: the privacy tables reproduce with the same pipeline; regenerated audio
    reproduces embeddings exactly; the CNN learns a synthetic rule; the trainer was checked for equivalence; verifiers recompute every
    metric from predictions; the result is stable across 5 stages and ~2 000 runs.
48. **Did you ever use the test set for decisions?** — No. Every choice used dev; test was evaluated once per final configuration;
    one observation that would be a test-set selection (Whisper + MLP on sine-F1F2F3, 0.556) is reported as such and not claimed.
49. **What is "ParaKIt"?** — No toolkit of that name was found; NVIDIA Parakeet (FastConformer CTC ASR) was used as the most plausible
    intended model — to be confirmed with the mentor.

### I.8 Quick technical checks the examiner may do

50. **Receptive field of a dilated kernel?** — Kernel 15, dilation n → spans 14n + 1 delays: 15, 43, 99, 211.
51. **Formant frequency from an LPC root?** — F = θ f_s / 2π for root r e^{jθ}; bandwidth B = −ln r · f_s / π.
52. **Why the continuous phase in synthesis?** — Resetting the phase each frame creates discontinuities (clicks); carrying it over
    keeps the waveform smooth.
53. **What does gradient reversal do mathematically?** — Forward: identity. Backward: multiplies the gradient by −λ, so the encoder
    *maximises* the speaker loss that the speaker head *minimises*.
54. **Why is per-speaker normalisation transductive?** — It needs the mean/std of each test speaker, computed from that speaker's
    (unlabelled) test segments.

<!-- pagebreak -->

## Part J — Glossary and reproduction commands

**Glossary.** AVEC — Audio/Visual Emotion Challenge (official partitions) · AUC — area under ROC · CKA — centred kernel alignment ·
CTC — connectionist temporal classification · d-vector — utterance-level speaker embedding · EER — equal error rate · F1(D)/F1(C) —
F1 of depressed / control class · FVTC — full vocal tract coordination · GE2E — generalised end-to-end speaker loss · GRL —
gradient-reversal layer · LPC — linear predictive coding · PHQ-8 — Patient Health Questionnaire (8 items) · psn — per-speaker
normalisation · SSL — self-supervised learning · UAR — unweighted average recall · VAD — voice activity detection · WER — word error rate.

**Reproduce (from the project root, with the virtual environment active).**

```
python experiments/common/make_segment_audio.py --workers 24          # segment waveforms (speech + 5 sine)
python experiments/main_paper/run_depression_logged.py --rep speech   # ... and the 5 sine reps; then summarize.py
python experiments/fvtc_cnn/run_fvtc_cnn.py --study table2            # also grid, dsweep, tsweep
python experiments/ssl/extract_ssl.py --models wavlm ... --reps speech; python experiments/ssl/classify.py --model wavlm --rep speech
python experiments/fusion/run_fusion.py; python experiments/privacy/ssl_speaker_eer.py; python experiments/privacy/asr_wer.py ...
bash experiments/stage2/run_all.sh; python experiments/stage2/run_reselect_uar.py
bash experiments/stage3/run_all.sh; python experiments/stage3/verify_si.py; python experiments/stage3/summarize_si.py
python reports/verify_claims.py                                       # check every quoted number
bash final_deliverables/build/build_all.sh                            # rebuild these deliverables (see README)
```
