<!-- title: A Beginner's Guide to the Project — Detecting Depression from Speech While Protecting Privacy -->

**Written for someone new to the field.** It follows the order of the presentation and explains every new word the first time
it appears. No prior knowledge of speech processing or machine learning is assumed.

November 2026

> **A note on the field.** This project is about *speech processing* (working with audio) and *machine learning*. It is a close
> neighbour of NLP (natural language processing, which works with text) and uses some of the same kinds of models, but here we mostly
> work with **sound**, not words.

<!-- pagebreak -->

<!-- toc -->

<!-- pagebreak -->

## 1. The whole project in one page

* **Problem.** Depression changes the way people speak (slower, flatter, less energetic). A computer could listen to a recorded
  interview and flag possible depression. But a recording also reveals **who** is speaking (their voice) and **what** they said (their
  words) — very private information.
* **Idea of the main ("base") paper** (Dumpala et al., 2021). Turn the speech into **sine-wave speech**: replace the voice by 2–3
  simple whistling tones that follow the shape of the mouth. The hope: the computer can still detect depression, but can no longer
  recognise the person or the words.
* **What we did.**
  1. Rebuilt the base paper's whole system and tried to reproduce its results.
  2. Tested a second ("supporting") paper whose model the base paper uses.
  3. Tried six modern speech AI models (called **SSL models**) to see if they do better.
  4. Tested privacy more strictly than the paper.
  5. Investigated *why* depression detection failed, in four follow-up stages.
* **Main result.** The privacy results of the paper **were reproduced**. The depression results **were not**: on people the model
  had never heard before, every model was about as good as guessing. The reason: the models learned to recognise the *people* in the
  training data instead of learning depression.

## 2. Basic terms you need first

| Term | Simple meaning |
|---|---|
| **Audio signal / waveform** | the recording: a long list of numbers saying how the air pressure changes over time |
| **Sampling rate (16 kHz)** | 16 000 numbers per second of audio |
| **Frame** | a short slice of audio (e.g. 50 ms) analysed at a time; frames are taken every few milliseconds |
| **Spectrogram** | a picture showing which frequencies (low/high sounds) are present at each moment |
| **Pitch (F0)** | how high or low the voice sounds; produced by the vocal cords |
| **Voiced / unvoiced** | voiced sounds have pitch (vowels, "m", "z"); unvoiced sounds are noise-like ("s", "f", "t") |
| **Formants (F1, F2, F3)** | the resonances of the mouth and throat — the "shape" of a vowel. F1 ≈ how open the mouth is, F2 ≈ tongue front/back, F3 ≈ lips and personal detail |
| **Feature** | a number or set of numbers describing the audio (e.g. formant values) |
| **Embedding** | a list of numbers (a vector, e.g. 256 or 768 numbers) produced by a model to summarise a piece of audio |
| **Model / classifier** | a program that learns from examples to output a decision, here "depressed" or "not depressed" |
| **Neural network** | a model made of layers of simple calculations; it learns by adjusting many small weights |
| **Training / validation (dev) / test** | data to learn from / data to make choices with / data used once at the end to measure honestly |
| **Overfitting / memorisation** | the model learns the training examples by heart instead of the general pattern, so it fails on new data |
| **Label** | the correct answer for an example; here from the PHQ-8 questionnaire |
| **PHQ-8** | an 8-question depression questionnaire, score 0–24; **≥ 10 = depressed** |

<!-- pagebreak -->

## 3. The data: DAIC-WOZ

* **189 interviews** in English with a virtual interviewer called **Ellie** (a computer character, secretly controlled by a person —
  "Wizard of Oz"). Each has audio, a transcript with times, and the participant's PHQ-8 score.
* Official split (from the AVEC 2017 challenge): **train 107 people, dev 35, test 47**. About 28–30 % are depressed.
* **Speaker-independent split:** every person is in only one part. The test people are never heard during training — this is the
  honest way to test, because a real system must work on new patients.

### 3.1 Cutting interviews into 5-second pieces ("segmentation")

Models work on short pieces of audio called **segments**. We used only the participant's voice (never Ellie's) and made every
segment **exactly 5.0 seconds** of speech:

* answers in a row (without Ellie speaking in between) are joined;
* every time 5 seconds of speech is collected, a segment is cut, so a long answer gives several segments;
* leftovers shorter than 5 s are thrown away when Ellie speaks again;
* every segment gets the label of its speaker.

Example: answers of 3 s + 4 s → one 5-s segment (2 s dropped); a 12-s answer → two 5-s segments (2 s dropped).
Result: **13 364 segments** (the paper: 13 386 — the paper does not explain its exact rule, so ours is the closest of six versions we tried).

<!-- pagebreak -->

## 4. The base paper: sine-wave speech (Dumpala et al., SMM 2021)

### 4.1 What is sine-wave speech?

A **sine wave** is the simplest possible sound — a pure tone, like a whistle. Sine-wave speech replaces the voice by one whistle per
formant, each following that formant's frequency and loudness over time.

![How sine-wave speech is made.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/sinewave_synthesis.png)

Steps in plain words:

1. Make a spectrogram of the speech.
2. Find F1, F2, F3 in every frame, with the phonetics program **Praat**, using **LPC** (*linear predictive coding*), which models the
   mouth as a filter and finds its resonances.
3. Check whether each frame is voiced (has pitch). The paper uses a pitch tool called **Harvest**; we first used **pYIN** (another
   pitch tool) and added Harvest later.
4. For voiced frames, generate a whistle at each formant frequency with the right loudness; silence for unvoiced frames.
5. Add the whistles together (sine-F1F2F3 = three whistles) and apply the original loudness pattern.

**Five versions** are made: sine-F1, sine-F2, sine-F3 (one whistle each), sine-F1F2 (two), sine-F1F2F3 (three).
**What survives:** rhythm, timing, loudness, mouth movements. **What disappears:** pitch, voice quality, most of the words.

### 4.2 The models used in the paper

![The base paper's models.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/base_paper_architecture.png)

**(a) Speaker embedding + DNN ("Spk-Emb").**

* A **speaker embedding** (here called a **d-vector**) is a list of 256 numbers that describes a voice. It comes from a network called
  **GE2E** (*Generalised End-to-End*), trained on thousands of speakers so that recordings of the same person give similar vectors.
* A **DNN** (*deep neural network*) — here 3 layers of 128 neurons — takes the 256 numbers and outputs "depressed" or "not depressed".

**(b) FVTC + dilated CNN.**

* **FVTC** (*full vocal tract coordination*) measures how the formants move *together*. For every pair of formants and every time
  delay (0 to 100 frames) it computes a **correlation** (a number between −1 and 1 saying how strongly two signals move together).
  The result is a table of 9 × 101 numbers per segment. The idea: depression makes articulation less coordinated.
* A **CNN** (*convolutional neural network*) slides small filters over its input to find patterns. **Dilated** filters skip steps, so
  they see patterns over both short and long delays. This CNN comes from the supporting paper (Section 5).

**(c) Combined model.** Both branches above are joined, and one final layer makes the decision.

### 4.3 The paper's privacy tests

* **Speaker identification.** Can a model tell *who* is speaking? Measured by **EER** (*equal error rate*): 0 % = always recognises the
  person, 50 % = pure guessing. **Higher EER = more privacy.**
  * *Matched*: the attacker trains and tests on sine-wave speech.
  * *Unmatched*: the attacker trains on normal speech and tests on sine-wave speech.
* **Speech recognition.** Can a speech-to-text system (**ASR**, *automatic speech recognition*; here **Kaldi ASpIRE**) understand the
  words? Measured by **WER** (*word error rate*): 0 % = perfect transcript, 100 % = nothing correct. **Higher WER = more privacy.**

### 4.4 What the paper reported

| Test | Normal speech | sine-F1F2F3 | Single formant |
|---|---|---|---|
| Speaker EER (matched, logistic regression) | 1.3 % (easy to identify) | 8 % | 16–25 % |
| ASR WER | 21 % | 98 % | 99–100 % |
| Depression F1(D) of the combined model | 0.42 | 0.39 | 0.00 (other two models) |

**Their claim:** sine-F1F2F3 hides identity and words but keeps almost all of the depression information.

## 5. The supporting paper: FVTC-CNN (Huang et al., ICASSP 2020)

* Introduced the FVTC table and the dilated CNN described in 4.2(b).
* Applied it to a **whole interview** at once (not 5-s pieces), with four kinds of features: formants, spectral centroids (SCF), MFCCs
  (a standard summary of the spectrum used in speech recognition) and their changes over time (ΔMFCC).
* Reported results on the **dev** set (35 people), choosing the best model on that same set.

![FVTC table and dilated CNN.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/fvtc_cnn_architecture.png)

<!-- pagebreak -->

## 6. How results are measured (metrics)

Depressed = "positive". There are four counts: true positives (depressed, found), false positives (healthy, wrongly flagged), true
negatives and false negatives.

| Metric | Meaning | Watch out |
|---|---|---|
| **Accuracy** | % of correct decisions | "Everyone healthy" already gets 74 % on our test segments, because most people are healthy |
| **Precision (D)** | of those flagged depressed, how many really are | |
| **Recall (D)** | of the depressed, how many were found | |
| **F1(D)** | balance of precision and recall for the depressed class | "Everyone depressed" already gets about 0.41–0.46 |
| **UAR** | average of the recall of both classes ("balanced accuracy") | **guessing = 0.50, whatever the class balance** → our main metric |
| **AUC** | how well the scores rank depressed above healthy | 0.50 = guessing |

**Tiny example.** 100 people, 30 depressed. A model that says "healthy" for everyone: accuracy 70 %, but UAR 0.50 and F1(D) 0 —
useless. That is why we always report UAR.

<!-- pagebreak -->

## 7. What we did — the pipeline

![The pipeline we built (orange = our additions).](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/pipeline_overall.png)

1. Read the interviews and cut them into 13 364 five-second segments.
2. Made the five sine-wave versions of every segment.
3. Extracted features: d-vectors, FVTC tables, and SSL embeddings (Section 9).
4. Trained the models — always learning on train, choosing settings on dev, and testing **once** on test.
5. Ran the privacy tests (speaker EER and WER).
6. Checked every result automatically (independent scripts recomputed every number).

## 8. Results of the reproduction, and why depression detection failed

| Paper experiment | Reproduced? | Our numbers |
|---|---|---|
| Speaker identification (Table 1) | **Yes** (same pattern) | speech EER 2.7 %; sine-wave 12–36 %; unmatched 32–50 % (near guessing) |
| Kaldi ASR (Table 4) | **Yes** | speech WER 21.1 % (paper 20.9 %); sine-wave 98–100 % |
| Depression detection (Tables 2–3) | **No** | all models UAR 0.42–0.58, i.e. about guessing; normal speech was even the *worst* |
| Supporting paper's FVTC-CNN | **Only the F1 number** | dev F1(D) matches, but UAR ≈ 0.50 on dev and test |

**Why depression detection failed — memorisation.** Each training person gives about 64 segments, all with the same label. The easiest
way for a model to get the training answers right is to **recognise the voice** of each of the 107 training people and remember their
label. That works perfectly on training data (training accuracy reaches 100 %) but is useless on new people. The training curves show
exactly this: the error on training data falls to zero while the error on new people rises from the start.

**Why the supporting paper's number matched anyway.** Its F1(D) value can be reached by a model that calls *everyone* depressed (0.51 on
that dev set), and about half of our runs did exactly that. So the number matched, but the model was not really detecting depression.

<!-- pagebreak -->

## 9. Additional work 1: self-supervised (SSL) speech models

### 9.1 What is self-supervised learning?

Normally a model needs labelled examples ("this recording = depressed"), and labels are expensive. **Self-supervised learning (SSL)**
lets a model learn from huge amounts of *unlabelled* audio by giving itself a puzzle: part of the audio is **hidden (masked)** and the
model must predict it from the rest. To solve this puzzle well, it must learn how speech works — sounds, words, speakers, tone. After this
**pre-training**, its internal numbers (embeddings) are useful for many other tasks. It is the same idea as BERT in NLP, applied to audio.

Most of these models are **transformers**: networks that look at all parts of the input at once and learn which parts matter to each
other (this is called *attention*). They have many **layers** (12 or 24): lower layers capture sound details and the speaker, middle
layers speech sounds and tone, top layers whatever the model was trained for.

### 9.2 The six models we used

| Model | Made by | How it learned | In one sentence |
|---|---|---|---|
| **wav2vec 2.0** | Meta | pick the hidden part among wrong candidates (contrastive learning) | the first widely used SSL speech model |
| **HuBERT** | Meta | predict a "cluster label" of the hidden part | better learning targets, more stable |
| **WavLM** | Microsoft | like HuBERT, plus learning to clean noisy / overlapping speech | best known model for speaker and emotion tasks |
| **XLS-R** | Meta | wav2vec 2.0 trained on 128 languages | large multilingual model |
| **Whisper** | OpenAI | *supervised*: trained to transcribe 680 000 hours of speech | a speech-recognition model (we used its encoder) |
| **Parakeet** | NVIDIA | *supervised*: speech recognition (CTC) | speech-recognition model; keeps words, drops speaker identity |

(The original task said "ParaKIt". No tool of that name exists, so NVIDIA Parakeet was used — to be confirmed with the mentor.)

### 9.3 How we used them

![How the SSL models were used.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/ssl_pipeline.png)

1. **Frozen:** the models were used as they are, without changing their weights.
2. Each 5-s segment was fed in; from **every layer** we took the average of its outputs over time (**mean pooling**), giving one embedding
   per layer (768 or 1024 numbers).
3. A **layer probe** picked the best layer on the dev set (usually an upper-middle layer, e.g. layer 10 of 12).
4. Four simple classifiers were trained on these embeddings (explained in the table below).
5. **Fusion:** we also combined models — by joining their embeddings (*feature-level*) or by averaging their decisions (*decision-level*).
6. **Fine-tuning:** we also tried re-training the whole WavLM model on our task.

| Classifier | Simple meaning |
|---|---|
| **LR** (*logistic regression*) | draws a straight line (a plane) between the two classes |
| **SVM** (*support vector machine*) | finds the widest possible gap between the classes |
| **RF** (*random forest*) | many small decision trees that vote |
| **MLP** (*multi-layer perceptron*) | a small neural network with 2 layers |

### 9.4 What we found

* **Best model: WavLM** (layer 10 + MLP): test UAR **0.55** (segments) and **0.57** (people) — the best result of the whole project and
  better than all the paper's models, but only a little above guessing (0.50).
* Others: Whisper and HuBERT ≈ 0.53; XLS-R, Parakeet and wav2vec 2.0 ≈ 0.49–0.52; the paper's d-vectors below 0.50.
* **Fusion did not help**, and **fine-tuning made it worse** (0.44): the big model memorised the training speakers within one round.
* Every model encodes **who** is speaking far more strongly than depression. There was also a **gender** problem: in the training data,
  women were more often depressed than men, but not in the test data — so models partly learned "female voice → depressed", which fails
  on new people.

## 10. Additional work 2: stronger privacy tests

* **An attacker who adapts.** If the attacker trains on sine-wave speech (matched), the SSL models identify the speaker well again
  (EER 4.5–11 % for most models, Parakeet 21 %; the right person is the top guess among 188 people 40–71 % of the time).
* **Modern speech recognition.** Whisper still understands part of sine-F1F2F3 (WER 88.5 % instead of Kaldi's 98 %; some sentences almost
  word for word).
* **Conclusion:** sine-wave speech only protects against attackers who **don't adapt** to it.

## 11. Additional work 3: four follow-up stages

* **Stage 1 — Harvest.** Used the paper's pitch tool. Speaker identification came closer to the paper (sine-F1F2F3 EER 7.65 % vs the
  paper's 8.05 %). Depression: no change. (We also found a 25 ms timing offset in our first pitch method.)
* **Stage 2 — tuning.** Tried different learning rates and class weights, choosing by the paper's metric F1(D). F1(D) went up — but only
  because many models now called **everyone** depressed. UAR stayed at guessing.
* **Stage 2b — choosing by UAR instead.** Fewer "everyone depressed" models; same result.
* **Stage 3 — stopping the memorisation.** Two ways to make the models ignore the speaker's identity:
  * **Per-speaker normalisation:** subtract each person's own average from their features, so what is "typical for this person" disappears.
  * **Adversarial training:** a second network tries to guess the speaker from the model's internal numbers, and the main model is trained
    to make that guess fail (using a trick called a **gradient reversal layer**).

  Result: normalisation removed the identity almost completely — but depression detection stayed **at guessing** (mean UAR 0.485 / 0.496 /
  0.500 for no change / normalisation / adversarial). So memorisation explains why some models were *worse* than guessing, but there is
  no hidden depression signal underneath it in these features.

![Stage 3 design.](/home/lokesh/DAIC-WOZ-Depression/.claude/worktrees/final-deliverables/final_deliverables/build/figures/stage3_speaker_invariant.png)

## 12. Challenges we faced — and how we handled them

Reproducing a paper is rarely straightforward. These are the main problems we ran into, in the order they appeared.

### 12.1 The paper left out important details

| Challenge | What happened | What we did |
|---|---|---|
| **Segmentation rule unclear** | The paper only says "segments of at least 5 s, short answers combined" and reports 13 386 segments. It does not say what happens to long answers or leftovers. | We wrote and counted **six different rules** (A–F, from 9 756 to 17 510 segments). None matched all three splits exactly; rule E came closest (13 364) and was used. Nothing was tuned to force the paper's numbers. |
| **Training settings missing** | No optimiser, learning rate, number of epochs, model-selection rule or evaluation level (segment or person). | We borrowed the supporting paper's settings, documented every assumption, and later searched settings on the dev set (Stage 2) — the result did not change. |
| **Authors' speaker model not public** | The GE2E model trained by the authors on LibriSpeech + VoxCeleb is not available. | We used **Resemblyzer**, a public GE2E model; standardising its outputs and tuning brought speaker results close to the paper's. |
| **FVTC formula ambiguous** | Using the formula literally on raw formant values (always positive) gave tables in which every correlation was ≈ 1; no model learned anything. | We first checked that the CNN code itself works (it learns a planted rule), then used a "centred" version (subtract the average first) — chosen because it is a sensible reading, not because it scored better. |
| **Paper's own table inconsistent** | Table 2 gives F1(C) 0.82 with accuracy 0.58 for single formants — impossible for one test set. | Reported it; it is one reason exact numbers cannot be matched. |
| **"ParaKIt" model unknown** | The task named a model "ParaKIt", which does not exist. | Used NVIDIA **Parakeet**, the closest match — to be confirmed with the mentor. |

### 12.2 Technical problems

| Challenge | What happened | What we did |
|---|---|---|
| **Pitch tool difference** | We first used pYIN, the paper used Harvest. | Built a second, complete Harvest pipeline (10 GB of new audio) and compared. While doing so we **found a 25 ms timing offset** in the pYIN path (kept in the baseline for honesty, fixed in the Harvest path). |
| **Bug in the speaker test** | The first speaker-identification code computed the error rate (EER) with the wrong normalisation. | Fixed it, marked the old results as invalid, and re-ran everything. |
| **Sine-wave audio never saved** | The original feature extraction (≈ 17 hours) did not keep the sine-wave audio, which the SSL models need. | Regenerated all audio (≈ 12 GB) and proved it was identical by re-computing the old embeddings (similarity 1.000). |
| **8 GB GPU memory** | Whisper ran out of memory; WavLM fine-tuning ran out of memory. | Processed one layer at a time (Whisper); used gradient checkpointing and smaller batches (WavLM); loaded one large model at a time. |
| **Number overflow** | Parakeet's values were too large for half-precision numbers (fp16), giving invalid embeddings. | Detected it, discarded the invalid file, and re-extracted in full precision (fp32). |
| **Inexact transcripts for 5-s pieces** | The transcripts have no word timings, so the exact words of a 5-s piece are unknown — needed for the WER test. | Measured WER on 1 500 complete answers (2–20 s) instead. |
| **Automation glitches** | Two scripts meant to start jobs automatically never started (they waited for themselves). | Replaced them with file-based checks and logged every run. |

### 12.3 Problems with the results themselves

| Challenge | What happened | What we did |
|---|---|---|
| **Models memorised speakers** | Training accuracy reached 100 % while results on new people stayed at guessing. | Diagnosed it with training curves and embedding plots, then tried to remove speaker identity (Stage 3). |
| **Misleading metric** | Choosing models by F1(D), the paper's metric, picked models that call **everyone** depressed. | Switched to UAR (Stage 2b) and to a "best UAR after at least 20 rounds" rule (Stage 3). |
| **Gender imbalance** | More depressed women than men in training, but not in test. | Found it with a gender analysis; every model was worse on men. Reported it as a limitation. |
| **Very small test set** | Only 47 test people (14 depressed), so one person changes accuracy by 2 %. | Repeated every model with 5 seeds (30 runs for the supporting paper), reported uncertainty, and never used the test set for choices. |
| **One participant had no segments** | Participant 385 only gave ~1-second answers, so no 5-s segment could be made. | Used 188 speakers for speaker tests and documented it. |

### 12.4 Keeping the work trustworthy

With about 2 000 training runs, mistakes are easy to make. So every run saved its full training history; old results were never
overwritten (and were checked against a backup); independent scripts **re-calculated every number** from the saved predictions; and every
number written in the report and slides is checked automatically. Failed experiments were reported, not hidden.

## 13. Final takeaways

* **Reproduced:** sine-wave speech hides speakers from attackers who don't adapt, and defeats the old Kaldi speech recogniser.
* **Not reproduced:** detecting depression from (sine-wave) speech on new people. All models are near guessing under an honest test.
* **Main reason:** the models learn *who* is speaking, not depression; removing identity does not reveal a depression signal.
* **Best new result:** WavLM, UAR 0.55 — weak.
* **Our contributions:** a complete, checked re-implementation; honest test-set evaluation; six SSL models; stronger privacy attacks; a
  diagnosis of the failure; every number checked automatically.
* **Limitations:** small test set (47 people); the authors' own speaker model and exact segmentation are not available; some settings the
  paper doesn't report had to be assumed.

<!-- pagebreak -->

## 14. Questions you may be asked — with simple answers

**About the problem**

1. **What is the goal of the project?** — To detect depression from speech while hiding the speaker's identity and words, using
   sine-wave speech, and to check whether the published results hold up.
2. **Why speech for depression?** — Depression slows and flattens speech and makes articulation less precise; speech is cheap and easy to record.
3. **Why is privacy a problem?** — The voice identifies the person and the words reveal private content.

**About the base paper**

4. **What is sine-wave speech?** — Speech replaced by 2–3 whistling tones that follow the formants (the mouth's resonances); it keeps
   rhythm and mouth movement but removes the voice and most of the words.
5. **What are formants?** — Resonant frequencies of the mouth and throat that give each vowel its sound; F1, F2, F3 are the first three.
6. **What is a d-vector / GE2E?** — A 256-number "voice fingerprint" produced by a network (GE2E) trained to tell speakers apart.
7. **What is FVTC?** — A table of correlations showing how the formants move together at different time delays; it measures how well
   speech movements are coordinated.
8. **What is a dilated CNN?** — A network that slides filters over its input; "dilated" filters skip steps so they see short and long patterns.
9. **What did the paper claim?** — That sine-F1F2F3 keeps almost all depression information (F1 0.39 vs 0.42) while hiding identity and words.

**About metrics**

10. **Why UAR and not accuracy?** — Most people are healthy, so "everyone healthy" already scores 74 % accuracy. UAR is 0.50 for any such
    trivial guess, so it shows real skill.
11. **What is EER?** — The error rate of speaker recognition at the point where false accepts equal false rejects; 50 % means it cannot
    recognise speakers.
12. **What is WER?** — The word error rate of speech-to-text; 100 % means nothing was understood.

**About our results**

13. **What did you reproduce?** — Speaker identification (Table 1) and speech recognition (Table 4).
14. **What did not reproduce?** — Depression detection (Tables 2–3): all our models were at guessing level.
15. **Why?** — The models memorised the 107 training speakers (about 64 same-label segments each) instead of learning depression.
    Removing the speaker information (Stage 3) did not reveal a depression signal either.
16. **Could it be a bug?** — Unlikely: the privacy results reproduce with the same code, the results are stable over many runs and
    stages, and independent scripts recompute every number.
17. **Why did the supporting paper's number match?** — Its F1(D) can be reached by calling everyone depressed; UAR shows no real detection.

**About SSL models**

18. **What is self-supervised learning?** — Learning from unlabelled audio by predicting hidden parts of it; the model gains general
    knowledge about speech that can be reused for other tasks.
19. **Which SSL models did you use?** — wav2vec 2.0, HuBERT, WavLM and XLS-R (self-supervised), plus Whisper and Parakeet
    (speech-recognition models).
20. **How did you use them?** — Frozen: we fed each segment in, averaged each layer's output, chose the best layer on dev, and trained simple
    classifiers (LR, SVM, RF, MLP).
21. **Which was best, and why?** — WavLM (UAR 0.55). It was trained to handle noisy and overlapping speakers and is known to be the best
    on speaker and emotion tasks. Still weak.
22. **Why not fine-tune?** — We tried: it was worse (0.44), because the big model memorised the training speakers almost immediately.
23. **What is a transformer layer?** — A block that lets every part of the audio look at every other part (attention); the models stack
    12–24 of them.

**About privacy and the follow-up stages**

24. **Does sine-wave speech protect privacy?** — Only against attackers who don't adapt. An attacker trained on sine-wave speech recognises
    speakers well again, and Whisper understands part of it.
25. **What is adversarial training?** — A second network tries to recognise the speaker from the model's internal numbers, and the model is
    trained to make this impossible.
26. **What is per-speaker normalisation?** — Subtracting each person's own average from their features, which removes whatever is constant
    for that person.
27. **What did Stage 3 show?** — Identity can be removed, but depression detection still stays at guessing.

**About the bigger picture**

28. **What is your main contribution?** — An honest, verified re-test of a published privacy-preserving depression detector, showing where
    it works (privacy) and where it doesn't (depression), and why.
29. **What are the limitations?** — A small test set, author resources that are not available (their speaker model, exact segmentation),
    and some assumed settings.
30. **What would you do next?** — Test on all 189 people with cross-validation, use one combined sample per person instead of many
    segments, add more data (e.g. E-DAIC), and test attackers trained on sine-wave speech.

**About the challenges**

31. **What was the hardest part of reproducing the paper?** — The paper leaves out key details (segmentation rule, training settings,
    evaluation level) and the authors' speaker model is not public, so we had to test several reasonable versions of each.
32. **Why did you try six segmentation rules?** — The paper's description fits several rules. We counted all six and chose the one whose
    total (13 364) is closest to the paper's 13 386, without tuning it to force a match.
33. **Did you find any bugs?** — Yes: a wrong normalisation in our first speaker error-rate code (fixed and re-run), a 25 ms timing offset
    in the pYIN pitch path, and an fp16 overflow in Parakeet embeddings (re-extracted in fp32). All are documented.
34. **How do you know your numbers are right?** — Every run is logged, independent scripts recompute all metrics from saved predictions,
    old results are never overwritten, and every number in the documents is checked automatically.
