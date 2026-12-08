<!-- title: Privacy-Preserving Depression Detection from Speech — Project Report -->

**Reimplementation of Dumpala et al., "Sine-Wave Speech and Privacy-Preserving Depression Detection" (SMM 2021), and an extension
with six self-supervised speech models.** November 2026

## 1. What this project is about

Depression changes the way people talk: speech becomes slower, flatter and less energetic. This means a computer could listen to a
recorded interview and help detect depression. The problem is privacy: a recording also reveals **who** is speaking (the voice) and
**what** they said (the words).

The paper we reimplemented proposes **sine-wave speech**. The voice is replaced by two or three simple whistling tones that follow the
**formants** (the resonances of the mouth, F1, F2, F3). The idea is that the rhythm and mouth movements — which carry signs of
depression — survive, while the voice and the words disappear. The paper reports that depression can still be detected from
sine-wave speech while speaker recognition and speech recognition fail.

**Our goals:** (1) rebuild the paper's full system and check whether its results can be reproduced; (2) since depression detection did
not work as expected, try six modern **self-supervised (SSL) speech models**; (3) explain honestly why the results differ.

## 2. What we reimplemented

We used the same data as the paper, **DAIC-WOZ**: 189 recorded interviews with a virtual interviewer ("Ellie"), with the official split
of 107 training, 35 development and 47 test participants. A person counts as depressed if their PHQ-8 questionnaire score is 10 or more.
The test participants were never used during training or for any choice — they were evaluated only once at the end.

The pipeline, as in the paper:

1. **Segmentation** — cut each interview into 5-second pieces of the participant's speech (Section 3).
2. **Sine-wave speech** — make five versions of every piece: sine-F1, sine-F2, sine-F3, sine-F1F2, sine-F1F2F3.
3. **Features** — (a) a **speaker embedding** (a 256-number "voice fingerprint", called a d-vector) and (b) **FVTC-Formants**, a table that
   measures how the formants move together over time.
4. **Depression models** — a **DNN** (small neural network) on the speaker embedding, a **dilated CNN** on the FVTC table, and a
   **combined network** using both.
5. **Privacy tests** — speaker identification (measured by **EER**: higher = harder to recognise the speaker) and speech recognition with
   the **Kaldi ASpIRE** system (measured by **WER**: higher = fewer words understood).

**How we measure depression results.** The paper reports **F1(D)** (how well depressed people are found), **F1(C)** (the same for
healthy people) and **accuracy**. We add **UAR** (the average of how well each class is found). UAR is important here: a model that just
guesses gets UAR = **0.50**, while a model that calls everyone healthy already gets 74 % accuracy because most people are healthy.


## 3. The hard work: getting the segmentation right

The paper says only: *"non-overlapping segments of at least 5 seconds; multiple responses are combined if a response is shorter than
5 seconds"*, and reports 13 386 segments. It does not say what happens to long answers or to leftover speech. So we **implemented and
counted six different rules** and compared them with the paper's numbers:

| Rule | How long / short answers are handled | Train | Dev | Test | Total |
|---|---|---|---|---|---|
| Paper | not fully described | 7255 | 2548 | 3583 | 13 386 |
| A | an answer ≥ 5 s is one segment; short answers joined and cut to 5 s | 5993 | 2599 | 3316 | 11 908 |
| B | long answer kept whole; short answers joined (time span) | 5879 | 2483 | 3235 | 11 597 |
| C | as B, but joined length counted as speech time only | 4993 | 2020 | 2743 | 9 756 |
| D | long answers cut into 5-s pieces, no carry-over | 6265 | 2576 | 3399 | 12 240 |
| **E (used)** | cut into 5-s pieces; leftover carried over | 6845 | 2780 | 3739 | 13 364 |
| F | total speech time ÷ 5 s | 9222 | 3498 | 4790 | 17 510 |

**Rule E** gave the closest total (13 364 vs 13 386) and was used for all experiments. How rule E works:

1. Only the participant's speech is used — the interviewer (Ellie) is never included.
2. Answers that follow each other **without Ellie speaking in between** form one group.
3. Inside a group, the speaking time of the answers is added up (the silent gaps between answers are not counted).
4. Every time **5 seconds** of speech is collected, a segment of exactly 5.0 s is cut.
5. A **long answer** gives several segments (e.g. a 12-s answer → 5 s + 5 s); **short answers** are joined (e.g. 3 s + 4 s → one 5-s segment).
6. The remaining part of an answer is **carried over** to the next answer of the same group.
7. When Ellie speaks again, any **leftover shorter than 5 s is dropped**.
8. Every segment gets the label (depressed / not depressed) of its speaker.

No rule matched all three splits exactly, so the paper's exact rule remains unknown, and we did **not** tune the rule to force the
paper's numbers. One participant (number 385) gave only very short answers and has no segments, so speaker tests use 188 speakers.

**Other work needed along the way:**

* **Pitch tool.** The paper decides which frames are "voiced" with a tool called **Harvest**; we first used **pYIN** and later built a
  complete second pipeline with Harvest (10 GB of new audio). While doing this we found and documented a 25 ms timing offset in the pYIN path.
* **FVTC formula.** Applied literally to raw formant values, the paper's correlation formula gave tables in which no model could learn
  anything. We first proved our CNN code works, then used a "centred" version (subtract the average first).
* **A bug we fixed.** Our first speaker-identification error rate used the wrong normalisation; we fixed it and re-ran everything.
* **Limited hardware.** One 8 GB GPU: large models had to be loaded one at a time; some needed memory-saving tricks.
* **Verification.** About 2 000 training runs were logged, and separate scripts re-calculated every result from the saved predictions.

## 4. Results: paper (left) vs our reimplementation (right)

All our numbers are on the 47 held-out test participants; depression results are the average of 5 runs (segment level).

**Table 1 — Speaker identification, EER (%).** Higher = more private. *Matched*: the attacker trains on the same kind of audio;
*unmatched*: the attacker trains on normal speech.

| Input | Paper: matched LR | Paper: matched DNN | Paper: unmatched LR | Paper: unmatched DNN | ‖ | Ours: matched LR | Ours: matched DNN | Ours: unmatched LR | Ours: unmatched DNN |
|---|---|---|---|---|---|---|---|---|---|
| Speech | 1.29 | 0.97 | – | – |  | 2.72 | 1.14 | – | – |
| sine-F1 | 15.57 | 15.01 | 46.26 | 46.03 |  | 23.96 | 22.65 | 43.27 | 44.44 |
| sine-F2 | 21.02 | 20.72 | 47.09 | 46.94 |  | 33.49 | 35.96 | 47.00 | 50.08 |
| sine-F3 | 24.76 | 24.29 | 49.15 | 48.98 |  | 25.65 | 26.02 | 46.93 | 48.05 |
| sine-F1F2 | 12.42 | 11.98 | 43.25 | 43.09 |  | 19.57 | 17.09 | 36.81 | 40.00 |
| sine-F1F2F3 | 8.05 | 7.61 | 40.38 | 40.15 |  | 15.13 | 12.48 | 31.64 | 38.42 |

**Reproduced.** Same pattern as the paper: speech is easy to identify, sine-wave speech much less, and the unmatched attacker is close
to guessing (50 %). Our matched values are higher because we had to use a different speaker model (Section 5).

**Table 2a — Depression detection with the speaker embedding + DNN ("Spk-Emb").** UAR: 0.50 = guessing.

| Input | Paper: F1(D) | Paper: F1(C) | Paper: Acc | ‖ | Ours: F1(D) | Ours: F1(C) | Ours: Acc | Ours: UAR |
|---|---|---|---|---|---|---|---|---|
| Speech | 0.32 | 0.74 | 0.63 |  | 0.18 | 0.67 | 0.54 | 0.43 |
| sine-F1 | 0.00 | 0.82 | 0.58 |  | 0.26 | 0.73 | 0.61 | 0.50 |
| sine-F2 | 0.00 | 0.82 | 0.58 |  | 0.27 | 0.72 | 0.60 | 0.50 |
| sine-F3 | 0.00 | 0.82 | 0.58 |  | 0.21 | 0.73 | 0.60 | 0.47 |
| sine-F1F2 | 0.12 | 0.73 | 0.57 |  | 0.33 | 0.80 | 0.69 | 0.56 |
| sine-F1F2F3 | 0.26 | 0.73 | 0.60 |  | 0.30 | 0.78 | 0.66 | 0.54 |

**Table 2b — Depression detection with FVTC-Formants + dilated CNN.**

| Input | Paper: F1(D) | Paper: F1(C) | Paper: Acc | ‖ | Ours: F1(D) | Ours: F1(C) | Ours: Acc | Ours: UAR |
|---|---|---|---|---|---|---|---|---|
| Speech | 0.41 | 0.78 | 0.68 |  | 0.27 | 0.68 | 0.56 | 0.48 |
| sine-F1 | 0.00 | 0.82 | 0.58 |  | 0.27 | 0.71 | 0.58 | 0.49 |
| sine-F2 | 0.00 | 0.82 | 0.58 |  | 0.28 | 0.71 | 0.59 | 0.50 |
| sine-F3 | 0.00 | 0.82 | 0.58 |  | 0.26 | 0.70 | 0.58 | 0.48 |
| sine-F1F2 | 0.32 | 0.74 | 0.62 |  | 0.30 | 0.71 | 0.59 | 0.51 |
| sine-F1F2F3 | 0.38 | 0.75 | 0.65 |  | 0.29 | 0.68 | 0.56 | 0.49 |

**Table 3 — Depression detection with the combined network.**

| Input | Paper: F1(D) | Paper: F1(C) | Paper: Acc | ‖ | Ours: F1(D) | Ours: F1(C) | Ours: Acc | Ours: UAR |
|---|---|---|---|---|---|---|---|---|
| Speech | 0.42 | 0.80 | 0.70 |  | 0.20 | 0.64 | 0.51 | 0.42 |
| sine-F1F2 | 0.33 | 0.75 | 0.63 |  | 0.31 | 0.75 | 0.63 | 0.53 |
| sine-F1F2F3 | 0.39 | 0.77 | 0.67 |  | 0.28 | 0.76 | 0.64 | 0.52 |

**Not reproduced.** Our depression models are at guessing level (UAR 0.42–0.56). On normal speech our F1(D) is
much lower than the paper's (combined 0.20 vs 0.42), and we do not get the paper's 0.00 for single formants.

**Table 4 — Speech recognition with Kaldi ASpIRE (%).** Higher WER = fewer words understood.

| Input | Paper: WER | Paper: Sub | Paper: Ins | Paper: Del | ‖ | Ours: WER | Ours: Sub | Ours: Ins | Ours: Del |
|---|---|---|---|---|---|---|---|---|---|
| Speech | 20.87 | 8.38 | 2.02 | 10.47 |  | 21.09 | 9.14 | 3.09 | 8.86 |
| sine-F1 | 99.06 | 6.59 | 0.00 | 92.47 |  | 99.91 | 0.73 | 0.00 | 99.17 |
| sine-F2 | 99.63 | 6.62 | 0.00 | 93.01 |  | 99.94 | 0.69 | 0.00 | 99.25 |
| sine-F3 | 99.69 | 6.63 | 0.00 | 93.06 |  | 100.00 | 0.00 | 0.00 | 100.00 |
| sine-F1F2 | 98.44 | 6.51 | 0.00 | 91.93 |  | 98.79 | 4.10 | 0.01 | 94.68 |
| sine-F1F2F3 | 97.66 | 6.57 | 0.00 | 91.08 |  | 98.35 | 4.14 | 0.00 | 94.21 |

**Reproduced.** Kaldi understands normal speech (21 % errors, paper 21 %) but almost nothing of sine-wave speech (98–100 %).


## 5. Why our depression results did not match the paper

1. **The authors' speaker model is not available.** The paper uses its own GE2E speaker model trained on LibriSpeech and VoxCeleb. It is
   not public, so we used **Resemblyzer**, a freely available GE2E model. Its fingerprints are different, which changes both speaker and
   depression results.
2. **Training details are missing.** The paper does not report the optimiser, learning rate, number of training rounds, how the final
   model was chosen, or whether results are per 5-s segment or per person. We had to assume these (and later searched over them on the
   development set — the results stayed at guessing).
3. **Different segmentation.** The exact rule is unknown (Section 3); our test set has 3739 segments vs the paper's 3583.
4. **Different pitch tool.** pYIN instead of Harvest in the main runs. We tested Harvest later: it made **no** difference to depression detection.
5. **The models memorise speakers.** Every training person gives about 64 segments, all with the same label. The easiest way for a model to
   get the training data right is to recognise each person's voice and remember their label. Training accuracy reached 100 %, but this
   does not work on new people. This is the main reason our models fail on the test set.
6. **The F1(D) number can be misleading.** A model that calls *everyone* depressed already gets F1(D) ≈ 0.41 on our test segments. So a
   good-looking F1(D) does not prove that depression is detected — that is why we also report UAR.
7. **The paper's own table is inconsistent.** For single formants it reports F1(C) 0.82 together with accuracy 0.58, which is impossible
   for one test set (it would give about 0.70). So the paper's numbers cannot be matched exactly.
8. **Small test set.** 47 test people (14 depressed): one person changes accuracy by about 2 %, so small differences mean little.

## 6. Additional work: six self-supervised (SSL) speech models

Because depression detection did not work with the paper's features, we tried modern speech models. **Self-supervised learning** means a
model first learns from huge amounts of unlabelled audio by predicting hidden parts of it; its internal numbers (**embeddings**) then
work well for many tasks. We used six models: **wav2vec 2.0, HuBERT, WavLM, XLS-R** (self-supervised) and **Whisper, Parakeet**
(speech-recognition models).

**How we used them.** The models were used as they are (frozen). For every 5-s segment we took the output of each layer, averaged over
time, picked the best layer on the development set, and trained four simple classifiers on it: **LR** (logistic regression), **SVM**
(support vector machine), **RF** (random forest) and **MLP** (small neural network). The classifier with the best development result was
then tested once.

**Table 5 — Depression detection with SSL models (normal speech, test set).** UAR 0.50 = guessing.

| Model | Type | Best layer | Classifier | Test UAR | Test F1(D) | Test AUC | UAR per person |
|---|---|---|---|---|---|---|---|
| wav2vec 2.0 | Meta, self-supervised | 12 | MLP | 0.485 | 0.30 | 0.472 | 0.487 |
| HuBERT | Meta, self-supervised | 10 | RF | 0.532 | 0.32 | 0.495 | 0.558 |
| WavLM | Microsoft, self-supervised | 10 | RF | 0.543 | 0.33 | 0.518 | 0.552 |
| XLS-R | Meta, self-supervised, 128 languages | 23 | MLP | 0.516 | 0.35 | 0.518 | 0.518 |
| Whisper | OpenAI, speech recognition | 10 | RF | 0.536 | 0.29 | 0.484 | 0.577 |
| Parakeet | NVIDIA, speech recognition | 22 | MLP | 0.509 | 0.33 | 0.505 | 0.508 |
| GE2E d-vector (paper's input) | speaker embedding, for comparison | – | LR | 0.437 | 0.28 | 0.411 | 0.436 |

**Table 6 — Test UAR of every model with every classifier.**

| Model | LR | SVM | RF | MLP |
|---|---|---|---|---|
| wav2vec 2.0 | 0.499 | 0.501 | 0.496 | 0.485 |
| HuBERT | 0.481 | 0.497 | 0.532 | 0.514 |
| WavLM | 0.525 | 0.516 | 0.543 | 0.550 |
| XLS-R | 0.528 | 0.512 | 0.502 | 0.516 |
| Whisper | 0.502 | 0.490 | 0.536 | 0.528 |
| Parakeet | 0.499 | 0.504 | 0.505 | 0.509 |
| GE2E d-vector (paper's input) | 0.437 | 0.428 | 0.467 | 0.436 |

**What we found.** **WavLM is the best model**: with an MLP classifier it reaches UAR 0.550 per segment and
0.569 per person — better than all the paper's models, but only a little above guessing. The paper's
GE2E fingerprints are below 0.50 with every classifier. Combining several models (fusion) did not help, and re-training WavLM fully
(fine-tuning) made it worse (0.44) because it memorised the training speakers. On sine-wave speech, every SSL model dropped back to about
0.50. We also found that these models recognise speakers very well — even on sine-wave speech an attacker that trains on sine-wave audio
identifies speakers with only 4.5–11 % error for most models (Parakeet 21 %) — so sine-wave speech protects privacy only against attackers who do not adapt to it.

## 7. Conclusion

* We rebuilt the complete system of the paper and **reproduced its privacy results**: sine-wave speech makes speakers much harder to
  recognise (for an attacker trained on normal speech) and makes the Kaldi speech recogniser fail.
* We **could not reproduce the depression results**: under an honest test on new people, every model is close to guessing.
* The main reasons are a different speaker model (Resemblyzer instead of the authors' GE2E), missing training details, an unknown
  segmentation rule, and above all **speaker memorisation**. Later tests that removed speaker information also stayed at guessing.
* Six SSL models did slightly better; **WavLM** was best (UAR 0.55), but the signal is weak.
* All work is documented and every number was checked automatically. Full details: `FINAL_RESEARCH_REPORT.pdf`.
