# Study guide — sine-wave speech, FVTC-CNN and SSL embeddings for depression detection on DAIC-WOZ

This guide explains every part of the project in plain language, with the equations, so that you can explain it to
your mentor. Results are summarised in the last part (§12) and in the final report (`reports/`).

---

## 1. The problem in one page

**Task.** Decide from a recorded clinical interview whether the speaker is depressed. The label comes from a questionnaire,
the PHQ-8 (8 questions, score 0–24). A score ≥ 10 is called *depressed* (class 1), below 10 *control* (class 0).

**Why speech?** Depression changes how people speak: slower and flatter prosody, less articulation effort, longer pauses,
"psychomotor retardation". These are *paralinguistic* cues — about *how* something is said, not *what* is said.

**Why privacy?** An interview recording reveals who the speaker is (voice) and what they said (words). The primary paper
asks: can we keep the depression cues but remove identity and words? Its answer is **sine-wave speech**.

**The dataset — DAIC-WOZ.** 189 interviews with a virtual interviewer ("Ellie"). Official AVEC 2017 partitions:
train 107, development (dev) 35, test 47 participants. About 28 % are depressed. Every interview has a transcript with
the start and stop time of each utterance and who spoke (Ellie or the Participant).

---

## 2. Splits, leakage and why they matter

* **Subject-level split.** All audio of one person is in exactly one partition. If segments of the same person appeared in
  train and test, a model could recognise the *person* (whose label it already saw) instead of detecting depression.
* **Train** fits model weights and normalisation statistics (mean/std, PCA).
* **Dev (validation)** chooses everything else: epoch (early stopping), learning rate, layer, classifier hyperparameters.
* **Test** is used once, at the end. Anything tuned on test is no longer an honest estimate.
* With only 47 test participants (14 depressed), one participant changes participant-level accuracy by 2.1 percentage
  points. A binomial 95 % interval on an accuracy of 0.70 with n = 47 is roughly ±0.13. Small differences are noise.

---

## 3. Segmentation (primary paper, Sec. 4)

The paper cuts each interview into non-overlapping segments of **at least 5 s** of participant speech, merging short
answers, and obtains 13 386 segments (7255 / 2548 / 3583). The exact rule is not given. Six readings were implemented
(`scripts/diagnose_segments.py`); **rule E** gives 13 364 segments (6845 / 2780 / 3739), the closest total:

* consecutive participant turns (not interrupted by Ellie) form a group;
* their speech time is accumulated (pauses removed); every time 5.0 s is reached a segment is cut and the remainder is
  carried over; long turns therefore give several segments; the leftover (< 5 s) at the end of a group is dropped.

Every segment is therefore exactly 5.0 s of participant speech. Each segment inherits the participant's label.

---

## 4. Sine-wave speech (primary paper, Sec. 3)

### 4.1 Formants
The vocal tract (throat, mouth, lips) is a tube whose resonances are called **formants**: F1 (≈ 300–900 Hz, tongue
height / jaw opening), F2 (≈ 900–2500 Hz, tongue front/back), F3 (≈ 2000–3500 Hz, lip rounding and speaker-specific detail).
Vowels are largely identified by F1 and F2.

**Linear predictive coding (LPC).** Speech is modelled as the output of an all-pole filter excited by pulses or noise:

  s[n] = Σ_{k=1}^{p} a_k s[n−k] + e[n],    H(z) = 1 / (1 − Σ_{k=1}^{p} a_k z^{−k}).

The coefficients a_k are fitted per frame (Praat uses the **Burg** algorithm). The roots of the denominator polynomial
come in complex pairs z = r e^{±jθ}; each pair is a resonance with frequency F = θ·f_s / (2π) and bandwidth
B = −ln(r)·f_s / π. The lowest resonances with reasonable bandwidth are F1, F2, F3.
Settings used (paper): 16 kHz, 50 ms window, 12.5 ms shift, max formant 5500 Hz (Praat default for this number of poles).

### 4.2 Building the sine waves (paper steps 1–7)
1. STFT magnitude |X(t, f)| with a 1024-point FFT, 50 ms frames, 12.5 ms shift.
2. F1, F2, F3 per frame with Praat.
3. **Amplitude** of formant i in frame t: A_i(t) = |X(t, F_i(t))| (the spectrogram value at that frequency).
4. **Voicing**: a frame is voiced if a pitch (F0) is found (paper: Harvest; here pYIN). Formants of unvoiced frames are set to 0,
   because LPC formants are unreliable for noise-like sounds.
5. One sinusoid per formant with **continuous phase**: within frame t the sample n has
   y_i[n] = A_i(t) · sin(φ_i(t) + 2π F_i(t) n / f_s), and the phase is carried over, φ_i(t+1) = φ_i(t) + 2π F_i(t) H / f_s
   (H = hop in samples). Without the phase update every frame boundary would produce a click.
6. Combinations are sums: sine-F1F2 = y_1 + y_2, sine-F1F2F3 = y_1 + y_2 + y_3.
7. Multiply by the **loudness contour** of the original (frame RMS energy normalised to [0, 1]).

The result whistles: it keeps the timing, the rhythm, the loudness and the movement of the resonances, but has no
pitch harmonics, no voice quality, no fine spectral detail. People hear "electronic whistles", not speech (unless told).

### 4.3 Why it might preserve privacy
* **Speaker identity** lives largely in voice quality, pitch, higher formants and spectral detail → largely removed.
* **Words** need the full formant pattern and consonant noise → a single formant is unintelligible to ASR.
* **Depression cues** like slowed articulation and reduced formant movement (vocal tract coordination) → partly kept.

---

## 5. Speaker embeddings and speaker identification (primary paper, Sec. 5.1)

**GE2E d-vectors.** A 3-layer LSTM trained with the *generalised end-to-end* loss: embeddings of utterances of the same
speaker are pulled towards that speaker's centroid and pushed away from other centroids (a softmax over cosine
similarities). The output is a 256-D, L2-normalised **d-vector** per utterance. The project uses **Resemblyzer**, a public
GE2E model, because the authors' own model (trained on LibriSpeech + VoxCeleb1/2) is not available.

**Speaker classification.** 25 random train and 15 test segments per speaker, 188 speakers; a logistic regression and a
DNN (128-64-128 ReLU) predict the speaker. "Matched" = train and test on the same representation; "Unmatched" = train
on speech, test on sine-wave speech (an attacker who only has clean recordings of the target).

**Equal error rate (EER).** Treat every (test segment, candidate speaker) as a verification trial with score
P(speaker | segment). Target trials: the true speaker; non-target trials: every other speaker. Sweep a threshold:
False Acceptance Rate FAR = accepted non-targets / all non-targets; False Rejection Rate FRR = rejected targets / all targets.
The EER is the error where FAR = FRR. 0 % = perfect identification; 50 % = chance. **For privacy, higher is better.**

---

## 6. Vocal tract coordination and FVTC (supporting paper)

### 6.1 Idea
Depression (psychomotor slowing) makes articulators move less and in a less coordinated way. **Vocal tract coordination
(VTC)** measures how feature contours (formants, MFCCs …) co-vary over time and at different lags.

### 6.2 Equations
For K feature contours x_1..x_K over T frames, the **normalised delayed correlation** (Huang Eq. 1):

  r^d_{ij} = Σ_{t=0}^{T−d−1} x_i[t] · x_j[t+d]  /  sqrt( r^0_{ii} · r^0_{jj} )

It is the correlation between contour i and contour j shifted by d frames. Huang's **FVTC** matrix stacks, for every pair
(i, j), all delays d = 0..D (Eq. 4–5):

  R_{ij} = [ r^0_{ij}, r^1_{ij}, …, r^D_{ij} ],   ℜ_FVTC = [R_{11}; …; R_{ij}; …; R_{KK}] ∈ ℝ^{K² × (D+1)}.

Compared with the classical VTC matrix (subsampled delays at 4 time scales, eigenvalues, PCA), FVTC uses every correlation
once and lets a CNN learn what matters. With formants, K = 3 → 9 streams; with 16 MFCCs, 256 streams.
Implementation detail (documented assumption): contours are z-normalised before Eq. 1, so r^0_{ii} = T and the matrix is
a true correlation; with raw (positive, never-zero-mean) formant frequencies all correlations sit near 1 and carry no information.

### 6.3 The dilated CNN (Huang Fig. 2)
* Input K² × (D+1): the K² streams are the *channels*, the delays are the *time axis*.
* **Dilated convolution**: a filter of size P = 15 with dilation n looks at delays d, d+n, d+2n, …, d+14n.
  Four parallel branches with n = 1, 3, 7, 15 see short and long delay ranges — the CNN version of VTC's four time scales.
  (Eq. 6: o_d = Σ_{ij} w^n_{ij} · r̃^{n,d}_{ij}; a standard Conv1d does exactly this: one kernel per input stream, summed.)
* Concatenate (4 × 32 = 128 channels) → BatchNorm → LeakyReLU → MaxPool → Conv_5 (k3, stride 2) → BN → LeakyReLU → Dropout →
  Conv_6 (k3, stride 2, valid) → BN → LeakyReLU → flatten (384) → FC 32 → FC 32 (ReLU, ℓ2 = 0.01) → 2-way softmax.
* **BatchNorm** re-centres and re-scales activations per channel; **LeakyReLU** f(x) = max(0.01x, x) avoids dead units;
  **Dropout** randomly zeros activations during training (regularisation); **ℓ2** penalises large weights.

### 6.4 How the two papers use it
* Huang: one matrix per **whole interview** (DAIC-WOZ files ~7.5 min), formants/SCF/MFCC/dMFCC, train → dev.
* Dumpala: one matrix per **5-s segment** from F1–F3 only (9 × 101), fused with the d-vector branch (Fig. 2: DNN branch
  128-D + CNN branch 32-D → concatenate → 2-way softmax).

---

## 7. Self-supervised (SSL) and pretrained speech models

All take 16 kHz audio and output a sequence of vectors (one per 20 ms for the wav2vec family, 40 ms for Parakeet). Each
layer gives a different representation: lower layers ≈ acoustics/speaker, middle ≈ phonetics, upper ≈ words/task.

| Model | Training objective | Data | Checkpoint used | Layers × dim |
|---|---|---|---|---|
| **wav2vec 2.0** | contrastive: identify the true quantised latent of masked frames among distractors | LibriSpeech 960 h | facebook/wav2vec2-base | 12 × 768 |
| **HuBERT** | masked prediction of offline cluster labels (k-means of MFCC, then of HuBERT features) | LibriSpeech 960 h | facebook/hubert-base-ls960 | 12 × 768 |
| **WavLM** | HuBERT-style masked prediction + denoising of overlapped/noisy speech, gated relative position bias | 94 k h (Libri-Light, GigaSpeech, VoxPopuli) | microsoft/wavlm-base-plus | 12 × 768 |
| **XLSR (XLS-R)** | wav2vec 2.0 objective, multilingual | 436 k h, 128 languages | facebook/wav2vec2-xls-r-300m | 24 × 1024 |
| **Whisper** | *supervised* sequence-to-sequence ASR/translation (encoder–decoder transformer on log-mel) | 680 k h weakly labelled | openai/whisper-small (encoder) | 12 × 768 |
| **Parakeet** | *supervised* CTC ASR, FastConformer encoder (8× subsampling) | ~64 k h English | nvidia/parakeet-ctc-0.6b (encoder) | 24 × 1024 |

"ParaKIt" in the task description could not be matched to any published toolkit; NVIDIA **Parakeet** (NeMo FastConformer
ASR family) is the closest match and is what was implemented. This assumption should be confirmed with your mentor.

**Masked prediction in one sentence:** hide parts of the input, make the network predict what was hidden from the context;
to succeed it must learn the structure of speech, and the hidden layers become useful general-purpose features.

**Embedding extraction here.** The model is *frozen* (no weights change). For each 5-s segment, every hidden layer's frame
vectors are averaged over time (mean pooling) and their standard deviation is also stored (mean+std pooling).
Whisper pads input to 30 s, so only the first 250 frames (= 5 s) are pooled.

---

## 8. Classifiers and fusion

* **Standardisation (z-score)**: x' = (x − μ_train) / σ_train — statistics from training data only.
* **Logistic regression**: p(depressed | x) = σ(wᵀx + b); C = inverse regularisation strength.
* **SVM (RBF)**: maximum-margin separator in the space of k(x, x') = exp(−γ‖x − x'‖²); C trades margin vs errors.
* **Random forest**: many decision trees on bootstrap samples and random feature subsets; votes are averaged.
* **MLP**: 2 hidden layers (256, 128, ReLU, dropout 0.3), Adam, class-weighted cross-entropy, early stopping on dev.
* **Class weighting**: errors on the minority (depressed) class cost more: w_c = N / (2 N_c).
* **Layer selection**: a logistic probe per layer, the layer with best dev UAR is kept.
* **Feature-level fusion**: concatenate the embeddings of several models (optionally after PCA to 64-D each) and train one classifier.
* **Decision-level fusion**: train one classifier per model and combine their output probabilities (mean, weighted mean, majority vote).
* **PCA**: rotate to directions of maximum variance and keep the first k (fitted on train).
* **t-SNE / UMAP**: non-linear 2-D maps that keep neighbours close; distances between far clusters are not meaningful.
* **Linear CKA**: similarity of two representation spaces of the same samples, 0 (unrelated) – 1 (identical up to rotation/scale).
* **Silhouette score**: (b − a)/max(a, b) per point, a = mean distance to own cluster, b = to nearest other cluster; −1 … 1.

---

## 9. Metrics

With depressed = positive: TP, FP, TN, FN.

* Accuracy = (TP + TN)/N — misleading with imbalance (predicting everyone "control" gives 0.70–0.74 here).
* Precision(D) = TP/(TP + FP); Recall(D) = sensitivity = TP/(TP + FN).
* F1(D) = 2·P·R/(P + R); F1(C) is the same with control as the positive class; macro-F1 = mean of both.
* **UAR** (unweighted average recall) = (Recall(D) + Recall(C)) / 2 = balanced accuracy. **Chance = 0.50 regardless of imbalance.**
  This is the most honest single number here.
* ROC curve: TPR vs FPR over all thresholds; **AUC** = probability that a random depressed sample scores higher than a random
  control (0.5 = chance). PR curve: precision vs recall; its chance line is the prevalence.
* Segment level: every 5-s segment is a sample. Participant level: one decision per person (mean probability over the
  segments, or majority vote of segment decisions).
* EER (§5), WER: (substitutions + deletions + insertions) / reference words.

---

## 10. Reading the training curves

Each figure has 6 panels (loss, accuracy, F1(D), macro-F1, UAR, learning rate) with train (blue) and validation/dev
(orange) curves, mean ± std over seeds; dashed line = selected (best-dev) epoch; dotted line = early-stopping epoch.

* **Healthy fit**: both losses decrease, val loss flattens; small gap.
* **Overfitting**: train loss → 0 and train accuracy → 1 while val loss *rises*: the model memorises the training set.
  In this project, the speech-embedding DNN memorises the 107 training *speakers* within ~20 epochs.
* **Underfitting**: both losses stay high and flat, accuracy stays at the majority rate (the model predicts one class).
* **Below-chance validation UAR** (< 0.5) means systematic wrong generalisation, e.g. a shortcut that works on train
  but is reversed on dev — see the gender confound analysis in §12.

---

## 11. How to reproduce everything

```bash
source .venv/bin/activate
# 0. (already done) segment features of the main paper: scripts/extract_features.py --config config_ruleE.yaml
# 1. waveforms of every segment (speech + 5 sine-wave versions), ~13 GB
python experiments/common/make_segment_audio.py --workers 24
# 2. main paper, Tables 2/3 with logs (per representation)
python experiments/main_paper/run_depression_logged.py --rep speech     # ... and the 5 sine reps
python experiments/main_paper/summarize.py
# 3. FVTC-CNN (Huang)
python experiments/fvtc_cnn/extract_frame_features.py --workers 8
python experiments/fvtc_cnn/run_fvtc_cnn.py --study table2   # also: grid, dsweep, tsweep
python experiments/fvtc_cnn/summarize.py
# 4. SSL
python experiments/ssl/extract_ssl.py --models wav2vec2 hubert wavlm xlsr whisper parakeet --reps speech
python experiments/ssl/classify.py --model wavlm --rep speech            # per model (and --model ge2e)
python experiments/ssl/analyze_embeddings.py
python experiments/ssl/gender_check.py
python experiments/ssl/finetune.py --model wavlm --seed 0
python experiments/fusion/run_fusion.py
# 5. privacy
python experiments/ssl/extract_ssl.py --reps sine_F1 sine_F2 sine_F3 sine_F1F2 sine_F1F2F3
python experiments/privacy/ssl_speaker_eer.py
python experiments/privacy/asr_wer.py --stage audio && ... --stage vosk && ... --stage whisper && ... --stage score
# 6. report, slides
python reports/build_report.py ; python reports/build_slides.py
```

Important files: `src/audio/formants.py` (Praat formants, voicing, amplitudes, loudness), `src/audio/sinewave.py` (synthesis),
`src/features/fvtc.py` + `scripts/diagnose_fvtc.py:centered_fvtc` (segment FVTC), `src/models/networks.py` (DNN, dilated CNN,
combined net), `experiments/common/trainer.py` (logged training), `experiments/common/metrics.py` (all metrics).

---

## 12. What came out — results in plain words

(Exact numbers, tables and figures: `reports/REPORT.pdf`. All numbers below are on the held-out **test** speakers.)

| Question | Answer | Key evidence |
|---|---|---|
| Does sine-wave speech hide the speaker? | Yes against an attacker trained on normal speech; **no** against one trained on sine-wave speech | unmatched EER 36–48 %; matched EER 4.5–11 % with SSL embeddings |
| Does sine-wave speech hide the words? | Yes for the paper's Kaldi ASR; partly not for Whisper on sine-F1F2F3 | Kaldi WER 98–100 % (paper 98–100 %); Whisper 88.5 % with some sentences recovered |
| Did we reproduce the speaker table (Table 1)? | Qualitatively yes; quantitatively close once d-vectors are standardised | speech 0.6 % vs 1.3 %, sine-F1F2F3 9.5 % vs 8.1 % |
| Did we reproduce the WER table (Table 4)? | Yes | speech 21.1 % vs 20.9 % |
| Did we reproduce the depression results (Tables 2–3)? | **No** | all models UAR 0.42–0.58; speech is below chance |
| Did FVTC-CNN (Huang) work on DAIC-WOZ? | The F1(D) number matches but the model is at chance | dev F1(D) 0.44 vs 0.46; UAR 0.50 vs 0.66; test UAR 0.49 |
| Which SSL model is best? | WavLM (frozen, layer 10, MLP) — weak | test UAR 0.55 (segment), 0.57 (participant) |
| Does fusion help? | No | feature-level 0.47–0.54, decision-level 0.52–0.53 (best single model 0.55) |
| Does fine-tuning help? | No — it memorises speakers | test UAR 0.44 |
| Why does everything fail? | Models learn **who** is speaking, not depression; plus a gender imbalance between partitions | training curves; t-SNE by speaker; UAR on men below chance |

### Questions your mentor may ask (and short answers)

* **"Why are your numbers lower than the paper?"** — Our protocol keeps test speakers unseen and chooses everything on dev;
  the paper does not report its training protocol. We tested many variants (seeds, segmentation, FVTC variants, class
  weights, selection metrics) and the result is stable. The training curves show the models memorise training speakers.
* **"How do you know there is no leakage?"** — Official AVEC partitions are speaker-disjoint; scalers/PCA are fitted on
  train only; every choice uses dev; test is evaluated once per configuration (see `experiments/README.md`).
* **"Why UAR and not accuracy?"** — 70–74 % of test samples are controls, so "always control" already gets 0.70–0.74
  accuracy. UAR is 0.5 for any trivial classifier regardless of class balance.
* **"Isn't F1(D) = 0.44 for FVTC-CNN a reproduction?"** — No: a classifier that labels everyone as depressed already gets
  F1(D) = 0.51 on dev; its UAR is 0.5. Always report UAR or both F1 scores.
* **"What is ParaKIt?"** — No toolkit of that name could be found; we used NVIDIA Parakeet (FastConformer ASR). Please confirm.
* **"What would you do next?"** — remove speaker information from the representation (adversarial training,
  per-speaker normalisation), cross-validate over all 189 speakers, and test adaptive privacy attackers.

## 13. Glossary

AVEC — Audio/Visual Emotion Challenge (source of the official partitions) · AUC — area under the ROC curve ·
CKA — centred kernel alignment · CTC — connectionist temporal classification (ASR loss used by Parakeet) ·
d-vector — utterance-level speaker embedding · EER — equal error rate · F1(D)/F1(C) — F1 of the depressed / control class ·
FVTC — full vocal tract coordination · GE2E — generalised end-to-end speaker loss · LPC — linear predictive coding ·
PHQ-8 — Patient Health Questionnaire (8 items) · SSL — self-supervised learning · UAR — unweighted average recall ·
VAD — voice activity detection · WER — word error rate.

<!-- pagebreak -->

## 14. Worked examples (do these by hand once)

### 14.1 Why accuracy misleads and UAR does not
Test set with 100 participants: 30 depressed, 70 control.
* Classifier A says "control" for everyone: accuracy = 70/100 = 0.70; Recall(D) = 0/30 = 0; Recall(C) = 70/70 = 1; **UAR = 0.50**; F1(D) = 0.
* Classifier B finds 18 of 30 depressed and wrongly flags 28 of 70 controls: TP = 18, FN = 12, FP = 28, TN = 42.
  Accuracy = 60/100 = 0.60 (lower than A!); Recall(D) = 0.60; Recall(C) = 0.60; **UAR = 0.60**;
  Precision(D) = 18/46 = 0.39; F1(D) = 2·0.39·0.60/(0.99) = 0.47.
  B is the useful one, although its accuracy is lower.
* Classifier C says "depressed" for everyone: Precision(D) = 0.30, Recall(D) = 1, **F1(D) = 0.46** — a high F1(D) for a
  useless model. This is exactly what happens in the FVTC-CNN study (dev F1(D) 0.51 for "all depressed").

### 14.2 EER from scores
Five target trials with scores 0.9, 0.8, 0.7, 0.4, 0.2 and five non-target trials with scores 0.6, 0.5, 0.3, 0.2, 0.1.
At threshold 0.55: FRR = targets below = 2/5 = 0.4; FAR = non-targets above = 1/5 = 0.2.
At threshold 0.45: FRR = targets below = 2/5 = 0.4 (0.4 and 0.2); FAR = non-targets above = 2/5 = 0.4 (0.6 and 0.5).
At 0.45 FAR = FRR = 0.4, so the EER is 40 %. A perfect system has a threshold with FAR = FRR = 0.

### 14.3 One delayed correlation
x = [1, −1, 1, −1] (z-normalised), y = x. d = 0: Σ x[t]·x[t] = 4, normalised by √(4·4) = 4 → r⁰ = 1.
d = 1: Σ_{t=0}^{2} x[t]·x[t+1] = (−1) + (−1) + (−1) = −3 → r¹ = −3/4 = −0.75 (the contour alternates, so a
1-frame shift anti-correlates it). d = 2: 1 + 1 = 2 → r² = 0.5. The FVTC row R_xx = [1, −0.75, 0.5, …] describes the rhythm
of the contour; cross-correlations R_xy describe how two articulatory parameters move together.

### 14.4 Receptive field of a dilated convolution
Kernel size P = 15, dilation n: the filter touches delays d, d+n, …, d+14n, i.e. it spans 14n + 1 delays.
n = 1 → 15 delays (150 ms at 10 ms frames); n = 3 → 43; n = 7 → 99; n = 15 → 211 (beyond D = 100: the far taps fall into
the zero padding). The four branches therefore look at short, medium and long coordination patterns in parallel.

### 14.5 Why speaker memorisation is so easy here
Train has 107 speakers and 6845 segments (≈ 64 per speaker). If the network learns "this voice → label", it fits all
6845 segments perfectly with only 107 "rules". With a 256-D d-vector that separates speakers almost perfectly (speaker
EER ≈ 1 %), this takes a few epochs — exactly what the training curves show (train accuracy 1.0 after ~30 epochs).

## 15. How the SSL models work (a little deeper)

* **Front end.** wav2vec 2.0 / HuBERT / WavLM / XLS-R: 7 convolution layers turn 16 000 samples per second into
  50 vectors per second (20 ms). Whisper / Parakeet: an 80-band log-mel spectrogram (10 ms hops) then convolutional
  subsampling (Whisper 2× → 20 ms; Parakeet 8× → 80 ms).
* **Transformer layers.** Each layer lets every frame attend to every other frame (self-attention: weights =
  softmax(QKᵀ/√d)), followed by a feed-forward network; residual connections keep earlier information. Parakeet's
  Conformer layers add convolution modules for local patterns.
* **Pre-training objective decides what the layers keep.** Contrastive / masked prediction (wav2vec 2.0, HuBERT, WavLM, XLS-R)
  must model everything predictable in speech, including the speaker. ASR training (Whisper, Parakeet) rewards keeping
  the words and discarding the speaker — which is why Parakeet's selected layer is the least speaker-revealing here.
* **Why layer choice matters.** Lower layers ≈ acoustics, middle ≈ phonetics/prosody, top ≈ the training target (words for
  ASR, masked targets for SSL). Paralinguistic tasks (emotion, depression) usually peak in the upper-middle layers, as
  in our layer probe.
* **Frozen vs fine-tuned.** Frozen: only a small classifier is trained, so it cannot memorise much. Fine-tuned: 95 M
  parameters adapt to 107 speakers and memorise them within one epoch.

## 16. Important scripts and functions

| File | Function / role |
|---|---|
| `src/audio/formants.py` | `estimate_formants_praat` (Praat Burg F1–F3), `estimate_f0_and_voicing` (pYIN), `formant_amplitudes_from_spectrogram`, `loudness_contour`, `prepare_formant_tracks` |
| `src/audio/sinewave.py` | `_synthesize_sine_from_track` (phase-continuous sinusoid), `synthesize_sine_waves`, `make_representation` |
| `src/data/segments.py` | rule-E segmentation (`build_participant_segments`) |
| `src/features/embeddings.py` | Resemblyzer d-vector extraction |
| `scripts/diagnose_fvtc.py` | `centered_fvtc` — the segment FVTC used in the main-paper runs |
| `src/models/networks.py` | `DepressionDNN`, `SpeakerDNN`, `DilatedCNN`, `CombinedDepressionNet` |
| `experiments/common/data.py` | segment table, splits, segment audio, cached features |
| `experiments/common/trainer.py` | `train_logged` — training with complete per-epoch logs, early stopping, checkpoint selection |
| `experiments/common/metrics.py` | `binary_report` (Acc, P, R, F1(D), F1(C), macro-F1, UAR, AUC, AP), `aggregate_participants`, `multiclass_eer` |
| `experiments/common/viz.py` | `training_curves`, `loss_comparison`, `confusion`, `roc_pr`, `grouped_bars` |
| `experiments/fvtc_cnn/run_fvtc_cnn.py` | `fvtc_matrix` (Eq. 1/4/5 for whole files), `run_one` |
| `experiments/ssl/extract_ssl.py` | `load_model`, `embed_batch` (layer-wise mean/std pooling) |
| `experiments/ssl/classify.py` | layer probe → aggregation choice → LR/SVM/RF/MLP grids → test |
| `experiments/fusion/run_fusion.py` | feature-level and decision-level fusion |
| `experiments/privacy/asr_wer.py` | turn set, sine synthesis, Kaldi (Vosk) and Whisper decoding, WER |
| `experiments/privacy/ssl_speaker_eer.py` | speaker EER of embeddings, matched / unmatched |

## 17. Example figures and how to read them

![A training-curve figure (speech d-vector DNN). Read: blue = train, orange = validation; dashed = selected epoch. The orange loss rising while blue falls = overfitting.](../results/main_paper/figures/curves/speech_dnn.png)

![ROC/PR figure. Read: a curve on the diagonal (ROC) or on the prevalence line (PR) = no information; AUC 0.5 = chance.](../results/ssl/figures/roc_pr_best_per_model.png)

![Projection figure. Read: colour = depression label (top) or speaker (bottom). Mixed colours = no class structure; tight single-colour clusters = speaker structure.](../results/ssl/figures/embedding_analysis/projections_wavlm.png)

![Privacy bar chart. Read: higher EER = harder to identify the speaker (50 % = chance).](../results/privacy/figures/speaker_matched_EER.png)
