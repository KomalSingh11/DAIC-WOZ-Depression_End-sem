<!-- title: Viva Guide — Study A, slide by slide (End-Semester BTP) -->

# Viva Guide: everything that can be asked from the PPT

**For:** Komal Singh (2023UMA0217) · **Deck:** `end_sem_slides/sample_2` (18 slides) · **Supervisor:** Dr. Mrinmoy Bhattacharjee

**How to use it.** One section per slide (Study A slides; Study B slides are Isha's). Each section has: the slide, **what to explain**,
**details you must know**, and grey **"Why? / Why not?"** boxes with short answers. Formulas are given as **one-liners in words**.
All numbers come from the project's verified results. Section 14 lists one-line definitions; Section 15 the tricky questions.

**The project in four sentences (say this if asked "what did you do?").**
We rebuilt the base paper (Dumpala et al., 2021), which turns speech into *sine-wave speech* to detect depression while hiding the speaker.
The **privacy part reproduced**: sine-wave speech makes speaker and words much harder to recognise, for the attackers the paper used.
The **depression part did not**: on new people every model is close to guessing, because the models **memorise the training voices**.
Smarter attackers break the privacy, and modern pretrained speech models help only a little (best UAR 0.55).

**Numbers to remember**

| What | Number |
|---|---|
| People (train / dev / test) | 189 (107 / 35 / 47); depressed 30 / 12 / 14 |
| Segments (ours rule E / paper) | 13 364 / 13 386 |
| Speaker EER, 3 tones (paper / ours tuned) | 8.05 % / 7.65 % |
| Depression UAR, all 18 models | 0.42–0.56 (guessing = 0.50) |
| "Everyone depressed" F1(D) on test | ≈ 0.41 |
| Kaldi WER speech / sine-wave | 21 % / 98–100 % (Whisper on 3 tones: 88.5 %) |
| Smart attacker on 3 tones | EER 4.5–11 %, picks the right person 40–71 % of the time (guessing 0.5 %) |
| Pretrained models (test UAR) | wav2vec2 0.485 · Whisper 0.536 · WavLM 0.543; best WavLM + MLP 0.55 / 0.57 |
| Paper's GE2E input in our SSL setup | 0.43–0.47 (below chance) |

<!-- pagebreak -->

## 1. Slide 1: Title

![](script_slides/s01.png)

**Explain:** the project title, both studies, supervisor. One line on the topic: *can a computer detect depression from the voice
without finding out who the person is?*

> **Why two studies?** The same question from opposite sides: Study A *hides* the speaker (sine-wave speech, DAIC-WOZ), Study B
> *uses* the speaker (speaker embeddings, E-DAIC). Together they show how much speaker and depression information overlap.

<!-- keep -->
## 2. Slide 2: Motivation

![](script_slides/s02.png)

**Explain:** depression changes how we speak; speech is cheap and can be recorded remotely; but a recording also reveals **who** and
**what**; a model may learn the **speaker** instead of depression. Goal: detection that works on **new speakers** and protects identity.

**Details you must know**

* **PHQ-8:** a questionnaire with 8 questions, each scored 0–3 → total 0–24; **≥ 10 = depressed**.
* **How depression shows in speech:** slower speaking, flatter pitch, less energy, longer pauses, less precise mouth movements
  (called *psychomotor slowing*).
* **Paralinguistic** = *how* something is said (not *what* is said).

> **Why speech and not text?** Words need a transcript and carry content (private). Voice cues are automatic and harder to fake.
>
> **Why is privacy a problem?** A voice identifies a person like a fingerprint; mental-health recordings are very sensitive.
>
> **Why "new speakers" in the goal?** A real screening tool is always used on people it has never heard. Testing on known people
> would be cheating.

<!-- keep -->
## 3. Slide 3: Literature Survey (Study A)

![](script_slides/s03.png)

**Explain:** each row = one research area, the key paper, its idea, and what it lacked / how we used it. Point at the **red row**
(our base paper).

| Area | One-line meaning | Why it is in our table |
|---|---|---|
| Sine-wave speech (Remez 1981) | 3 tones following the formants are still understood as speech | the idea behind the base paper |
| Vocal biomarkers (Williamson 2013) | depression makes mouth movements less coordinated | the idea behind FVTC features |
| DAIC-WOZ deep learning (DepAudioNet 2016) | CNN + LSTM on spectrograms | standard deep baseline on our dataset |
| Formant coordination (Huang 2020) | FVTC features + dilated CNN | the CNN branch of the base paper |
| Speaker embeddings (GE2E 2018) | a 256-number voice fingerprint | the DNN branch and the speaker test |
| Voice privacy (VoicePrivacy 2020) | test privacy against an attacker who *knows* the method | why we tested smarter attackers |
| **Base paper (Dumpala 2021)** | sine-wave speech for private depression detection | what we reproduce |
| Speaker removal (Ravi 2022) | remove identity while detecting depression | idea behind our Stage 3 |
| Pretrained models (2020–23) | wav2vec 2.0, WavLM, Whisper learn from huge audio | our extension |

> **Why these papers only?** Each one is a building block of the base paper or of one of our extensions. The table is about *our*
> pipeline, not every paper on depression.
>
> **Why not text-based or video-based depression papers?** Our question is about **speech** and **speaker identity**; text and video
> are other modalities.

<!-- keep -->
## 4. Slide 4: From Literature to Our Question

![](script_slides/s04.png)

**Explain:** timeline 1981 → 2022–23; the three gaps; our question.

* **Gap 1, no training details:** the paper gives no learning rate, epochs, batch size, model selection → nobody can repeat it exactly.
* **Gap 2, speaker shortcut never checked:** many 5-s pieces per person share one label → a model can learn the voice, not depression.
* **Gap 3, weak privacy test:** the attacker only knew normal speech; a real attacker adapts.

> **What is our research question?** Can we detect depression from speech *without* relying on who is speaking?
>
> **What is new in our work?** A documented full rebuild, a fair test (UAR, new speakers, test once), a speaker-memorisation analysis,
> smarter attackers and three modern speech models.

<!-- pagebreak -->

## 5. Slide 6: Base Paper (the most detailed slide)

![](script_slides/s06.png)

**Explain:** one input (a 5-s piece → sine-wave speech) and two paths: **green = detect depression** (3 models), **red = privacy
test** (speaker EER, word WER). The paper's claim: depression cues kept (F1(D) 0.39 vs 0.42 on speech), speaker and words hidden.

### 5.1 Sound basics (one-liners)

* **Sine wave:** the simplest sound, one pure frequency (like a whistle).
* **Fourier transform:** any sound = a sum of sine waves; the Fourier transform tells *how much of each frequency* is present.
* **STFT / spectrogram:** Fourier transform on short overlapping windows → a picture of frequency (y) over time (x).
  Ours: 1024-point FFT, 50 ms windows, 12.5 ms hop.
* **Sampling rate:** 16 000 samples per second (16 kHz) — enough for speech (up to 8 kHz).
* **Source–filter model:** speech = vocal-cord buzz (source) shaped by the throat and mouth (filter).
* **Formants (F1, F2, F3):** the resonances (peaks) of that filter. F1 ≈ jaw opening (300–900 Hz), F2 ≈ tongue front/back
  (900–2500 Hz), F3 ≈ lip rounding and speaker detail (2000–3500 Hz).
* **Pitch / F0:** how fast the vocal cords vibrate (voice height). Not the same as formants.

### 5.2 How the formants are found: LPC and Praat

* **LPC (linear prediction) in one line:** *each sample ≈ a weighted sum of the previous few samples*; the weights describe the
  mouth's filter, and the **peaks of that filter are the formants** (formant frequency = angle of the filter's root × sampling rate / 2π).
* **Praat:** the standard free phonetics program; we call it from Python via *parselmouth* ("To Formant (burg)").
* **Our Praat settings:** time step 12.5 ms, 5 formants tracked (keep 3), maximum formant 5500 Hz, window 50 ms, pre-emphasis from 50 Hz.
  Inside, Praat resamples to 11 kHz (2 × 5500) and uses LPC order 10 (2 per formant).
* **Burg method:** the algorithm that finds the LPC weights; it is accurate on short windows and always gives a stable filter.
* **Pre-emphasis:** boosts high frequencies so the weaker upper formants are not missed.

> **Why Praat?** The most trusted formant tool in speech science; free and reproducible.
> **Why not a neural formant tracker?** Not needed for a reproduction, less standard, and harder to explain/verify.
> **Why track 5 formants if we keep 3?** The extra 2 absorb other peaks so F1–F3 are more stable.
> **Why 5500 Hz?** Praat's usual ceiling for adult voices (5000 for men, 5500 for women); one value for all keeps it simple.
> **Why 50 ms / 12.5 ms?** 50 ms holds several pitch periods (stable estimate); 12.5 ms steps (80 per second) follow fast mouth movements.

### 5.3 Voicing: pYIN and Harvest

* **Voiced frame:** vocal cords vibrating (vowels); formants are only reliable there. Unvoiced frames get no tone.
* **YIN in one line:** compare the signal with a shifted copy of itself; the shift where they match best = one pitch period (F0 = 1 / period).
* **pYIN:** probabilistic YIN with smoothing (in the librosa library). **Harvest:** pitch tracker from the WORLD vocoder.
* A frame is also set unvoiced if F0 jumps by more than 50 % from the previous frame.

> **Why pYIN first, then Harvest?** pYIN was readily available and robust; Harvest is what the **paper** used, so we added it later
> (Stage 1). It did not change the depression results. **Why not CREPE (a neural pitch tracker)?** The paper used Harvest; matching the
> paper matters more than a newer tool.

### 5.4 Sine-wave speech (how it is made)

1. Spectrogram of the 5-s piece. 2. F1, F2, F3 per frame (Praat). 3. Loudness at each formant (spectrogram value there).
4. Voicing decision. 5. One sine tone per formant following its frequency, with **continuous phase** (no clicks).
6. Add tones: sine-F1F2 = tone 1 + tone 2; sine-F1F2F3 = all three. 7. Multiply by the original loudness (RMS = root of the average squared sample).

**Five versions:** sine-F1, sine-F2, sine-F3, sine-F1F2, sine-F1F2F3 (+ normal speech = 6 inputs).

> **Why sine-wave speech?** It removes pitch and voice quality (identity) but keeps timing and mouth movements (depression cues).
> **Why not standard voice anonymisation (e.g. VoicePrivacy baselines)?** Our task was to reproduce *this* paper's idea; comparing other
> anonymisers is future work.
> **Why five versions?** To see how much each formant matters, exactly as in the paper.

### 5.5 Speaker embedding: GE2E (the "voice fingerprint")

* **Input:** log-mel spectrogram (40 bands, 25 ms window, 10 ms step). **Mel scale** = frequency scale spaced like human hearing.
* **Network:** 3 LSTM layers (256 units) → linear 256 → ReLU → normalised to length 1. **LSTM** = a network that remembers over time.
* A 5-s piece is split into 1.6-s windows; their vectors are averaged → **one 256-number d-vector**.
* **GE2E training in one line:** pull each recording **towards its own speaker's average vector** and **away from other speakers'**,
  using cosine similarity (cosine = angle between two vectors; 1 = same direction).

> **Why GE2E?** The paper uses it. **Why Resemblyzer?** The authors' GE2E model is not public; Resemblyzer is a public GE2E with the
> same 256-number output. **Why not x-vectors or ECAPA-TDNN?** Different models; we stayed as close to the paper as possible
> (ECAPA is used in Study B).

### 5.6 FVTC features (formant coordination)

* **Correlation in one line:** how much two signals go up and down together (−1 … 1).
* **FVTC:** correlation between every pair of formant tracks (3 × 3 = **9 pairs**) at every delay **0 … 100 frames** (= 0 … 1.25 s)
  → a **9 × 101 table** per piece.
* We **subtract the mean** of each track first ("centred").

> **Why coordination?** Depression makes mouth movements less coordinated (Williamson 2013). **Why all delays?** Huang 2020 showed letting a
> CNN choose works better than hand-picked delays. **Why centred?** Formant values are always positive, so without centring all
> correlations were ≈ 1 and no model learned (we tested it); this is a documented assumption.

### 5.7 The three depression models

| Model | Layers | Notes |
|---|---|---|
| **DNN** (on d-vector) | 256 → 128 → 128 → 128 → 2 | ReLU, softmax output |
| **Dilated CNN** (on FVTC) | 4 parallel convs (32 filters, kernel 15, dilations 1/3/7/15) → concat 128 → BatchNorm, LeakyReLU, MaxPool → conv5 (32, kernel 3, stride 2) → dropout 0.4 → conv6 (32, kernel 3, stride 2) → flatten 384 → FC 32 → FC 32 → 2 | shapes 9×101 → 128×101 → 128×50 → 32×25 → 32×12 |
| **Combined** | DNN part (128) + CNN part (32) → join 160 → 2 | the paper's best model |

**One-liners:** *convolution* = a small window sliding over the data looking for a pattern · *dilation* = the window skips steps so it
sees longer delays (receptive fields 15, 43, 99, 211) · *ReLU* = keep positives, zero negatives · *LeakyReLU* = like ReLU but lets a
tiny negative through · *BatchNorm* = keeps values in a stable range · *MaxPool* = keep the largest of each pair · *dropout 0.4* =
randomly switch off 40 % of values while training · *softmax* = turn scores into probabilities · *cross-entropy* = the loss that punishes
confident wrong answers.

> **Why these models?** They are the paper's; a reproduction must use them. **Why not transformers / LSTMs?** That would test a
> different system, not the paper's claim. **Why dilations 1/3/7/15?** Four time scales (short to long movement patterns), from Huang 2020.

### 5.8 Training settings (the paper gives none)

| Setting | Value | Why |
|---|---|---|
| Optimiser | Adam | adapts the step size per weight; standard; used by Huang |
| Learning rate | 3 × 10⁻⁵ | the only published value for this CNN on DAIC-WOZ (Huang) |
| Batch / epochs | 16 / up to 200 | small data → many small updates; 200 as in Huang |
| Early stopping | patience 50 | stop if the dev score does not improve for 50 epochs |
| Model choice | best dev macro-F1 | balances both classes; never the test set |
| ℓ2 | 0.01 on CNN FC layers | as in Huang (discourages large weights) |
| Seeds | 5 (42–46) | shows the result is not luck |

**One-liners:** *epoch* = one pass over all training data · *batch* = examples per update · *learning rate* = step size · *seed* = random
starting point · *Adam* = gradient descent that keeps a running average of past gradients.

### 5.9 Privacy tests

* **Speaker identification:** 188 speakers, 25 segments each to train, 15 to test; logistic regression and a small DNN
  (256 → 128 → 64 → 128 → speakers) predict *who* is speaking.
* **EER in one line:** the error at the threshold where "accepting the wrong person" = "rejecting the right person"; **0 % = always
  identified, 50 % = guessing; higher = more private.**
* **Matched attacker** trains on the same kind of audio (sine-wave); **unmatched** trains only on normal speech.
* **WER in one line:** (wrong + missing + extra words) ÷ number of true words; 100 % = nothing understood. Recogniser: Kaldi with the
  ASpIRE model (as in the paper).

> **Why EER?** Standard in speaker verification, one number, no threshold to choose, and the paper's metric.
> **Why Kaldi ASpIRE?** The paper's recogniser, so our WER compares directly.

<!-- pagebreak -->

## 6. Slide 8: Dataset (DAIC-WOZ) and the six rules

![](script_slides/s08.png)

**Explain:** the dataset, the split, and why we needed six cutting rules.

* **DAIC-WOZ:** 189 interviews with a virtual interviewer, **Ellie**, controlled by a hidden person ("Wizard of Oz"). Audio, transcripts
  with start/end time of every answer, PHQ-8 scores.
* **Split (official AVEC 2017):** 107 / 35 / 47 people; depressed 30 / 12 / 14. About 28–30 % depressed → **imbalanced**.
* **Speaker-disjoint:** each person is in only one split.

**The six rules** (the paper says only "at least 5 s, short answers joined" → 13 386 segments):

| Rule | What it does | Segments |
|---|---|---|
| A | an answer ≥ 5 s is kept as **one** segment (any length); short answers joined and cut to 5 s | 11 908 |
| B | long answers kept whole; short answers joined by **clock time** (pauses counted) | 11 597 |
| C | like B, but only **speaking time** counted | 9 756 |
| D | long answers cut into 5-s pieces, **leftover thrown away** | 12 240 |
| **E (used)** | cut into 5-s pieces, **leftover carried over** to the next answer until Ellie speaks | **13 364** |
| F | total speaking time ÷ 5 s (upper limit) | 17 510 |

**Rule E step by step:** participant speech only → answers without Ellie in between form a group → add speaking time (pauses removed) →
cut every 5.0 s → carry the remainder → when Ellie speaks, drop any leftover under 5 s → each piece gets the person's label.
**Example:** 3 s + 4 s → 1 piece (2 s dropped); a 12-s answer → 2 pieces (2 s dropped); a 2-s answer alone → nothing.

> **Why rule E?** Closest to the paper (13 364 vs 13 386, only 22 fewer, 0.16 %); we did not tune it to copy the numbers.
> **Why exactly 5 s?** The paper's unit; equal length makes features comparable.
> **Why only the participant's speech?** Ellie's voice is the same in every interview and says nothing about the participant.
> **Why the official split?** Comparable with the paper and the AVEC challenge.
> **Why 188 speakers in the speaker test, not 189?** Participant 385 has only very short answers (~1 s each), so no 5-s piece.
> **Why is ~64 pieces per person a problem?** All carry the same label → the model can learn the voice instead of depression.

<!-- keep -->
## 7. Slide 10: From Paper to Proof (our journey)

![](script_slides/s10.png)

**Top row, rebuild the paper:**

1. **Fill in missing details:** optimiser, learning rate, epochs, batch size, model selection, scoring level, number of runs, cutting
   rule — each chosen with a reason and written down (sections 5.8 and 6).
2. **Make sine-wave speech + features:** 5 versions of all 13 364 pieces, d-vectors, FVTC; two pipelines (pYIN, Harvest).
3. **Train DNN, CNN, combined:** 3 models × 6 inputs = **18 combinations**.

**Bottom row, make it trustworthy:**

1. **Test once, only new speakers:** train → learn weights; dev → choose settings; test → used once.
2. **Fair score (UAR) + 5 seeds:** UAR is 0.50 for any guessing model; 5 seeds show stability.
3. **≈ 2 000 runs re-checked by scripts:** independent scripts recompute every number from saved predictions.

**Bugs we found and fixed:** a wrong EER calculation, a 25-ms timing offset in the pYIN voicing, the FVTC centring problem.
**Outcome:** privacy reproduced; depression at chance; reason found (speaker memorisation).

> **Why test only once?** Looking at the test set many times and keeping the best secretly tunes on test → too optimistic.
> **Why so many runs?** 18 combinations × 5 seeds, plus searches in Stages 1–3; every one logged.

<!-- pagebreak -->

## 8. Slide 11: Sine-wave speech hides the speaker

![](script_slides/s11.png)

**Reading the chart:** y = speaker EER (higher = more private); x = speech → fewer tones; blue = paper, red = ours (first), green = ours
(tuned + Harvest). These are **matched** attackers with logistic regression on d-vectors.

| Input | Paper | Ours (first) | Ours (tuned + Harvest) |
|---|---|---|---|
| Speech | 1.29 | 2.72 | 0.43 |
| sine-F1F2F3 | 8.05 | 15.13 | **7.65** |
| sine-F1F2 | 12.42 | 19.57 | 12.22 |
| sine-F1 | 15.57 | 23.96 | 17.39 |
| sine-F3 | 24.76 | 25.65 | 22.77 |
| sine-F2 | 21.02 | 33.49 | 31.19 |

* **Same pattern as the paper → reproduced.**
* **Tuning (Stage 1):** standardise features (z-score: subtract the mean, divide by the spread, using training data only) and choose
  classifier settings on a small validation split (5 of the 25 training pieces per speaker) → about 4 points lower EER.
* **Unmatched attacker:** EER 32–50 % (paper 40–49 %) → close to guessing.

> **Why were our first numbers higher?** A different speaker model (Resemblyzer) and untuned classifiers; with standardisation alone we
> already get 0.58 / 9.48 %. **Did Harvest help?** It made sine-wave speech slightly *more* identifiable (−0.89 points); tuning closed the gap.
> **Why is speech EER so low?** A full voice is identified almost perfectly by a d-vector.

<!-- keep -->
## 9. Slide 12: Depression detection

![](script_slides/s12.png)

**Scores (one-liners):**

* **Precision(D)** = of those called depressed, how many really are. **Recall(D)** = of the really depressed, how many were found.
* **F1(D)** = balance of precision and recall for the depressed class.
* **UAR (= balanced accuracy, BA)** = (recall of depressed + recall of non-depressed) ÷ 2; **0.50 = guessing** whatever the class balance.
* **"Everyone depressed"** gets recall 1 and precision ≈ 0.26 (share of depressed test pieces) → **F1(D) ≈ 0.41** but UAR 0.50.

| Model | Input | Paper F1(D) | Our F1(D) | Our UAR |
|---|---|---|---|---|
| Speaker-emb. DNN | Speech | 0.32 | 0.18 | 0.43 |
| FVTC CNN | Speech | 0.41 | 0.27 | 0.48 |
| Combined | Speech | 0.42 | 0.20 | 0.42 |
| Speaker-emb. DNN | Sine (3 tones) | 0.26 | 0.30 | 0.54 |
| FVTC CNN | Sine (3 tones) | 0.38 | 0.29 | 0.49 |
| Combined | Sine (3 tones) | 0.39 | 0.28 | 0.52 |

**All 18 models: UAR 0.42–0.56 → not reproduced.** Normal speech is even the worst input.

**Why: speaker memorisation.** ~64 same-label pieces per training person; a d-vector identifies people almost perfectly → the easiest
rule is "this voice → this label". Training accuracy → 100 %, validation loss rises from the first epochs (overfitting). On new
people this is useless → guessing.

**What we tried (all stayed at chance):** Stage 1 Harvest; Stage 2 learning rate × class weights (chosen by F1(D)) → UAR 0.45–0.51, 50 of
180 runs called everyone depressed; Stage 2b chosen by UAR → 0.45–0.52; Stage 3 speaker removal (per-speaker normalisation, adversarial
loss) → 0.485 / 0.496 / 0.500, although speaker information dropped (probe 0.23 → 0.05).

> **Why UAR and not accuracy?** "Everyone not depressed" gives 74 % accuracy on test pieces but UAR 0.50.
> **Why not just trust F1(D) like the paper?** It rewards a useless "everyone depressed" model.
> **Could it be a bug?** The privacy results use the same pipeline and match the paper; every number is re-checked by scripts.
> **Per-speaker normalisation** = subtract each person's own average (removes what is constant in a voice). **Adversarial loss
> (gradient reversal)** = a speaker classifier is attached and the network is trained to make it fail.

<!-- keep -->
## 10. Slide 13: Are the words and the speaker really hidden?

![](script_slides/s13.png)

**Box 1, words (WER):**

| Input | Kaldi (paper) | Kaldi (ours) | Whisper (ours) |
|---|---|---|---|
| Normal speech | 20.9 % | 21.1 % | 11.9 % |
| Sine (3 tones) | 97.7 % | 98.3 % | **88.5 %** |

Kaldi: words look hidden (matches the paper). Whisper (modern recogniser, *small* model) recovers about **1 word in 10**. Tested on
1 500 participant answers (2–20 s) from training speakers.

**Box 2, speaker:** attacker trained on normal speech → EER **36–48 %** (hidden). Attacker trained on sine-wave speech → **4.5–11 %**
(found); asked "who is this, out of 188?", it is right **40–71 %** of the time (guessing = 1/188 ≈ 0.5 %).

> **Why test a smarter attacker?** VoicePrivacy principle: assume the attacker knows the method and can make sine-wave training data.
> **Why Whisper?** Privacy must hold against today's tools, not only the paper's old recogniser; *small* fits our 8 GB GPU.
> **Why 4.5–11 % here but 7.65–15 % on slide 11?** Slide 11 = the paper's d-vectors + logistic regression; this range also includes
> stronger speaker features from pretrained models (GE2E alone gives 9.5 % here).
> **WER above 100 %?** Possible when many extra words are invented (insertions).

<!-- keep -->
## 11. Slide 14: Three pretrained speech models (our extension)

![](script_slides/s14.png)

**What a pretrained (self-supervised) model is:** a large network trained on huge amounts of audio; we use one of its inner layers as
features. **Self-supervised** = learns from audio alone (hides parts and predicts them); **supervised** = learns from audio + text.

| Model | How it learned (one line) | Version / size | Layers × size |
|---|---|---|---|
| **wav2vec 2.0** | hides parts of the audio and picks the true hidden part among wrong ones (contrastive); trained on 960 h of read English | wav2vec2-base, 95 M | 13 × 768 |
| **WavLM** | predicts hidden parts **and** learns on noisy, overlapping speech (denoising); 94 000 h | wavlm-base-plus, 95 M | 13 × 768 |
| **Whisper** | supervised speech recognition on 680 000 h of labelled audio (we use the encoder) | whisper-small, 88 M | 13 × 768 |

Inside: wav2vec 2.0 and WavLM = a CNN that turns raw audio into 20-ms frames + 12 **transformer** layers (transformer = a layer where
every frame looks at every other frame, *attention*); Whisper = a log-mel spectrogram (80 bands) + transformer encoder.

**How we used them:** frozen (weights not changed) → each 5-s piece in → one vector every 20 ms → **average over time** → z-score →
choose the **layer on dev** (wav2vec2 layer 12, Whisper layer 10 with mean + spread = 1536 numbers, WavLM layer 10) → classifiers:
**LR** (straight-line separator), **SVM** (best-margin separator with a curved kernel), **Random forest** (500 decision trees voting),
**MLP** (256 → 128 → 2, dropout 0.3, Adam 10⁻³) → best on dev, tested once.

| Model | Classifier | Acc | UAR | F1(D) |
|---|---|---|---|---|
| wav2vec 2.0 | MLP | 0.533 | 0.485 | 0.299 |
| Whisper | RF | 0.669 | 0.536 | 0.290 |
| WavLM | RF | 0.638 | 0.543 | 0.332 |
| WavLM (best setting) | MLP | 0.594 | **0.550** (person 0.569) | 0.368 |

> **Why these three?** They cover the three main ways of learning (contrastive, masked prediction with denoising, supervised ASR), are
> widely used, and the base/small sizes fit our 8 GB GPU and are similar in size (fair comparison). *If asked directly whether you tried
> others:* yes, a few more (e.g. HuBERT, XLS-R); they gave similar or lower results, so we present three representative ones.
> **Why frozen and not fine-tuned?** Only 107 training speakers; fine-tuning WavLM memorised them in one epoch (93 % training accuracy)
> and got worse (0.44).
> **Why average over time?** One fixed-size vector per piece. **Why choose the layer?** Lower layers ≈ sound/speaker, middle ≈ speech
> sounds and prosody, top ≈ the training task; we pick on dev, never test.
> **Why is WavLM best (likely)?** Its extra training on noisy, overlapping speech fits real interview audio.
> **Is 0.55 good?** No — better than the paper's input (0.44) but only a little above guessing. On sine-wave speech all fall to ≈ 0.50.

<!-- keep -->
## 12. Slide 15: Differences from the paper (and every term)

![](script_slides/s15.png)

| Row | Meaning / what to say |
|---|---|
| Speaker encoder | the authors' GE2E is not public → Resemblyzer (public GE2E, same 256-number output) |
| Training settings | optimiser, learning rate, epochs and model choice are not reported → we chose them with reasons (5.8) |
| Segment count | cutting rule not described → rule E, 13 364 vs 13 386 |
| Depression results | our models learn the speakers, not depression |
| F1(D) only | can be high for a useless model → we added UAR |
| Paper's Table 2 | rows with F1(D) = 0 mean "everyone control"; with ~70 % controls that gives F1(C) ≈ 0.82 **and accuracy ≈ 0.70**, not 0.58 → the numbers cannot all be right |

> **Are you saying the paper is wrong?** We say its depression results are not reproducible with the published information, and one
> table is internally inconsistent; the privacy results do reproduce.

<!-- keep -->
## 13. Slide 17: Future work (and slide 18: closing)

![](script_slides/s17.png)

| Idea | Why |
|---|---|
| One pooled sample per person | removes the speaker shortcut (one label = one sample) |
| Cross-validation over all 189 speakers | 47 test people give large noise (±0.13 on accuracy) |
| Larger E-DAIC corpus (link to Study B) | more speakers → less memorisation; links the two studies |
| Attackers trained on sine-wave speech | the real privacy test the paper did not run |

**Closing line (slide 18):** "We rebuilt the paper completely: privacy holds only against weak attackers, depression detection does not
reproduce because models memorise speakers, and modern models help a little. Thank you, sir — questions are welcome."

<!-- pagebreak -->

## 14. One-line definitions (quick revision)

| Term | One line |
|---|---|
| Fourier transform | splits a sound into the sine-wave frequencies it contains |
| STFT / spectrogram | Fourier transform on short windows → frequency over time |
| Mel scale / log-mel | frequency bands spaced like human hearing; log of their energy |
| LPC | each sample ≈ weighted sum of previous samples; filter peaks = formants |
| Formant | resonance of the throat/mouth (F1, F2, F3) |
| F0 / pitch | vocal-cord vibration rate |
| RMS | loudness = root of the average squared sample |
| Correlation | how much two signals move together (−1 … 1) |
| Convolution / dilation | sliding pattern-finder / one that skips steps to see further |
| LSTM | network with memory over time |
| Transformer / attention | every frame looks at every other frame |
| Embedding | a fixed list of numbers that describes an input |
| Cosine similarity | angle-based similarity of two vectors (1 = same direction) |
| Softmax / cross-entropy | scores → probabilities / loss that punishes confident mistakes |
| Adam | gradient descent with running averages of past gradients |
| Dropout / BatchNorm | switch off random values / keep values in a stable range |
| Early stopping | stop when the dev score stops improving |
| z-score | (value − mean) ÷ spread, using training data |
| Logistic regression / SVM / RF / MLP | straight-line separator / best-margin separator / many voting trees / small neural network |
| Precision / Recall / F1 | correct among predicted / found among real / balance of both |
| UAR = BA | average recall of both classes; 0.50 = guessing |
| AUC | chance a random depressed piece scores above a random control (0.5 = guessing) |
| EER | error where false accepts = false rejects (50 % = guessing) |
| WER | (substitutions + deletions + insertions) ÷ true words |
| Overfitting / memorisation | perfect on training, poor on new data |
| Gradient reversal | trains the network to make a speaker classifier fail |

## 15. Tricky questions and safe answers

| Question | Answer |
|---|---|
| What is your contribution if results failed? | A complete, documented rebuild; a fair test that shows *why* it fails (speaker memorisation); stronger privacy tests; a modern-model comparison. A negative result with a clear reason is a real result. |
| Why not use the whole interview instead of 5-s pieces? | The paper uses 5-s pieces; whole-interview (one sample per person) is our first future step. |
| Why DAIC-WOZ and not E-DAIC? | A reproduction must use the paper's data; E-DAIC is used in Study B. |
| Why not change the split for better numbers? | The official split keeps results comparable and honest. |
| How uncertain are your numbers? | 47 test people → about ±0.13 on accuracy; small differences are noise. |
| Why did normal speech do worst? | It has the most voice information, so memorisation is easiest. |
| Did removing speaker info help? | Identity dropped strongly, but depression stayed at guessing → no hidden signal. |
| Is sine-wave speech private? | Only against attackers who do not adapt; a trained attacker finds the person 40–71 % of the time. |
| What would you do with more time? | One sample per person, cross-validation on all 189, E-DAIC, sine-wave-trained attackers. |
| If you don't know an answer | "We did not test that, but it would be a good next step." |
