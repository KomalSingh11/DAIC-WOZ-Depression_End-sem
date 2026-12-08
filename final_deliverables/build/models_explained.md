<!-- title: How Our Models Work — Study A (simple explanations) -->

# How our models work, and why we chose them

**For:** Komal Singh (Study A) · simple explanations for the viva · all settings are the ones used in our code.

**One-line map of where each model is used**

| Model | Job in our project | Comes from |
|---|---|---|
| DNN | detect depression from the voice fingerprint | base paper |
| Dilated CNN | detect depression from mouth-movement coordination (FVTC) | base paper (Huang et al.) |
| Combined network | both of the above together | base paper |
| Logistic regression | privacy test: who is speaking? | base paper |
| Speaker DNN | privacy test: who is speaking? | base paper |
| Kaldi (ASpIRE) | privacy test: which words are said? | base paper |
| Whisper | (a) stronger word test, (b) pretrained features | our extension |
| wav2vec 2.0, WavLM | pretrained features for depression | our extension |

**Common words (used below)**

* **Neuron / dense layer:** each output number = a weighted sum of all inputs + a bias, then an *activation*.
* **ReLU:** keep positive numbers, turn negatives into 0 — this lets the network learn curved (non-linear) patterns.
* **Softmax:** turns a list of scores into probabilities that add up to 1.
* **Training:** show many examples, measure the mistake with *cross-entropy* (big penalty for confident wrong answers), and nudge
  every weight a little in the direction that reduces the mistake (*gradient descent*, here with the **Adam** optimiser).
* **Embedding:** a fixed list of numbers that describes something (a voice, a 5-s piece).

<!-- pagebreak -->

## 1. DNN (depression from the voice fingerprint)

**Job:** decide *depressed / not depressed* for one 5-s piece, using its speaker embedding.

**In → out:** 256 numbers (GE2E d-vector from Resemblyzer) → 2 probabilities (depressed, not depressed).

**What happens inside**

| Step | Size | What it does |
|---|---|---|
| Input | 256 | the voice fingerprint of the 5-s piece |
| Dense + ReLU | 128 | mixes the 256 numbers into 128 new "features" |
| Dense + ReLU | 128 | combines those features again |
| Dense + ReLU | 128 | one more combination step |
| Dense + softmax | 2 | probability of depressed vs not depressed |

Each layer re-combines the previous numbers, so deeper layers can capture more complex patterns (for example "low energy *and* flat pitch").

**Analogy:** a panel of three committees, each summarising the previous committee's report, with a final yes/no vote.

**Settings:** Adam, learning rate 3 × 10⁻⁵, batch 16, up to 200 epochs, early stopping (patience 50), 5 seeds.

**What really happened:** the fingerprint identifies people almost perfectly, so the DNN learned *"this voice → this label"* for the 107
training people (training accuracy 100 %) — useless on new people (UAR ≈ 0.43 on speech).

> **Why this model?** It is the base paper's model; a reproduction must use it. **Why so small?** The input is only 256 numbers and the
> data are small; a bigger network would memorise even faster.

## 2. Dilated CNN (depression from mouth-movement coordination)

![Dilated CNN on the FVTC matrix (from Huang et al., redrawn).](figures/fvtc_cnn_architecture.png)

**Job:** decide depressed / not from the **FVTC table** of a 5-s piece.

**In → out:** a 9 × 101 table → 2 probabilities. The table has 9 rows (every pair of formants F1, F2, F3) and 101 columns (time delays
0–100 frames = 0–1.25 s); each cell says how strongly two formant tracks move together at that delay.

**What happens inside**

1. **Four convolutions in parallel.** A convolution is a small window (15 cells wide) that slides along the delays and looks for a
   pattern. Each of the four windows has a different **dilation** (1, 3, 7, 15) — it skips that many steps — so they see short to long
   delay patterns (15, 43, 99 and 211 delays). Each gives 32 pattern maps → 4 × 32 = **128**.
2. **BatchNorm + LeakyReLU + MaxPool:** keep values stable, keep useful signals, halve the length (101 → 50).
3. **Two more convolutions** (32 filters, stride 2) shrink it further (50 → 25 → 12); **dropout 0.4** switches off 40 % of values while
   training so the network cannot rely on a few cells.
4. **Flatten (384) → Dense 32 → Dense 32 → 2** with softmax.

**Analogy:** four people reading the same chart with different "zoom levels", then a small team summarising what they saw.

**Settings:** as the DNN (Adam 3 × 10⁻⁵, batch 16, ≤ 200 epochs, early stopping, 5 seeds); ℓ2 penalty 0.01 on the last dense layers.

> **Why this model?** It is the base paper's CNN branch, taken from Huang et al. (2020). **Why dilations?** They copy the four time scales of
> classic coordination features without a huge network. **Why a CNN and not a DNN here?** The table has an order along the delays; a
> convolution uses that order, a plain dense layer would ignore it.

**Combined network:** the DNN part (its last 128 numbers) and the CNN part (its last 32 numbers) are joined (160) → one final layer → 2.
Idea: voice fingerprint + coordination may help each other. It is the paper's best model (F1(D) 0.42 on speech).

<!-- keep -->
## 3. Logistic regression (privacy test: who is speaking?)

**Job:** given a 5-s piece, guess **which of the 188 people** it belongs to.

**In → out:** 256 numbers (d-vector) → 188 probabilities (one per speaker).

**What happens inside:** it keeps **one weight list per speaker**. For a new piece it computes one score per speaker
(score = weights · input + bias), and softmax turns the 188 scores into probabilities. Training adjusts the weights so the right speaker
gets the highest score (with a small penalty on large weights so it does not over-fit).

**Analogy:** 188 "templates"; the piece is compared with each template and the closest one wins — but the comparison is learned.

**Test setup:** 25 random pieces per speaker to train, 15 to test; the result is turned into an **EER** (0 % = always identified,
50 % = guessing; higher = more private).

> **Why this model?** It is one of the paper's two speaker classifiers, so our EER compares directly with the paper's Table 1. It is
> simple, fast and has no hidden layers — a clean baseline. **Why standardise (Stage 1)?** Logistic regression is sensitive to the scale
> of each input; scaling every input to mean 0 and spread 1 made it fair and lowered EER by about 4 points.

## 4. Speaker DNN (privacy test: who is speaking?)

**Job:** the same as logistic regression, but with hidden layers.

**In → out:** 256 → **128 → 64 → 128** → 188 speakers (ReLU in between, softmax at the end).

**What happens inside:** the 64-unit middle layer is a **bottleneck**: it forces the network to squeeze the voice into 64 numbers that keep
only what separates speakers, then expands again before the final decision.

**Settings:** Adam, learning rate 0.001, batch 16, 200 epochs.

> **Why this model?** It is the paper's second speaker classifier. Using both (one linear, one non-linear) shows the result does not depend
> on one classifier. On normal speech the DNN was a little better than logistic regression (EER 1.14 % vs 2.72 %).

<!-- pagebreak -->

## 5. Kaldi with the ASpIRE model (privacy test: which words?)

**Job:** turn a recording into text, so we can count how many words are wrong (**WER**).

**What happens inside (classic speech recogniser, three parts):**

1. **Acoustic model:** a neural network (a *TDNN*, i.e. a network that looks at a sliding window of nearby 10-ms frames) turns each
   frame of sound features into probabilities of speech sounds (phones).
2. **Pronunciation dictionary:** says how each word is made of phones (e.g. "cat" = k-a-t).
3. **Language model:** says which word sequences are likely in English (e.g. "how are you" is more likely than "how are shoe").
4. **Decoder:** searches for the word sequence that best fits the sounds, the dictionary and the language model together.

**ASpIRE** = a Kaldi model trained on conversational telephone English (Fisher) with added noise and echo (multi-condition), so it is
robust to real recordings. We ran it through the **Vosk** toolkit, which packages this exact Kaldi model.

**Result:** 21.1 % WER on normal speech (paper 20.9 %), 98–100 % on sine-wave speech (paper 97.7–99.7 %).

> **Why this model?** It is the paper's recogniser, so our WER compares directly. **Why Vosk?** It runs the same Kaldi ASpIRE model
> without installing the full Kaldi toolkit.

## 6. Whisper (stronger word test + pretrained features)

**What it is:** a large **encoder–decoder transformer** from OpenAI, trained to transcribe speech on **680 000 hours** of audio with
matching text (*supervised*). We use **whisper-small** (88 M parameters in the encoder).

**What happens inside**

1. Audio → **log-mel spectrogram** (80 frequency bands, spaced like human hearing), padded to a 30-s window.
2. **Encoder:** 2 convolution layers, then 12 **transformer** layers. In a transformer, every time frame "looks at" every other frame
   (*attention*) and decides which ones matter — so each frame's numbers include context from the whole piece.
3. **Decoder:** writes the text one token at a time, each time looking at the encoder's output and the words written so far.

**How we used it**

* **(a) As a recogniser** (privacy test): full model → text → WER. Sine-wave speech: **88.5 %** wrong (Kaldi 98 %) — about 1 word in 10 comes back.
* **(b) As a feature extractor** (depression): encoder only, frozen; layer **10**, mean + spread over the 5 s (only the frames that cover the
  real audio) → **1 536 numbers** → simple classifiers. Test UAR **0.536** (random forest).

> **Why Whisper?** A privacy method must hold against **today's** recognisers, not only the paper's old one; and its encoder is a strong,
> different (supervised) kind of feature. The *small* size fits our 8 GB GPU.

## 7. wav2vec 2.0

**What it is:** a **self-supervised** model from Meta (learns from audio alone, no text). We use **wav2vec2-base** (95 M parameters),
pre-trained on 960 hours of read English (LibriSpeech).

**What happens inside**

1. **CNN feature encoder:** 7 convolution layers turn the raw waveform into one vector every **20 ms**.
2. **Transformer:** 12 layers add context from the whole piece (attention).
3. **How it learned (contrastive):** during training, parts of the input are hidden; for each hidden step the model must pick the
   **true** (quantised) sound unit among several wrong ones. To do this well it must learn the structure of speech.

**How we used it:** frozen; each 5-s piece → layer **12**, averaged over time → **768 numbers** → classifiers. Test UAR **0.485**
(MLP) — at guessing.

> **Why wav2vec 2.0?** It is the best-known self-supervised speech model and the standard baseline for this kind of study.

## 8. WavLM

**What it is:** a **self-supervised** model from Microsoft, built on the same design as wav2vec 2.0. We use **wavlm-base-plus**
(95 M parameters), trained on **94 000 hours** of speech.

**What happens inside**

1. Same structure: CNN encoder (20-ms frames) + 12 transformer layers (with an improved way of handling the position of each frame).
2. **How it learned (masked prediction + denoising):** parts of the input are hidden and the model predicts *labels* of the hidden frames
   (the labels come from clustering speech sounds). In addition, the training audio is **mixed with noise or another speaker**, and the
   model must still predict the original — so it learns to separate the main speaker from background.

**How we used it:** frozen; layer **10**, averaged over time → **768 numbers** → classifiers. Test UAR **0.543** (random forest);
with a small neural network (MLP) **0.550** per piece and **0.569** per person — our best result. Fine-tuning all of WavLM made it worse
(**0.44**): it memorised the training speakers in one epoch (93 % training accuracy).

> **Why WavLM?** It is one of the strongest self-supervised models for tasks about *how* people speak (speaker, emotion), and its denoising
> training fits real interview audio — the likely reason it did best.

<!-- pagebreak -->

## 9. The simple classifiers on top of the pretrained features

The pretrained models only give **features**; a small classifier makes the depressed / not decision. We tried four and kept the one that
was best on the **validation** people:

| Classifier | One line |
|---|---|
| Logistic regression | weighted sum of the features + softmax (straight-line separator) |
| SVM (RBF kernel) | finds the widest possible gap between the two classes, with a curved boundary |
| Random forest | 500 decision trees, each votes; the average vote wins |
| MLP | small neural network 256 → 128 → 2 with dropout 0.3 |

> **Why four?** They are different families (linear, kernel, trees, neural), so the result does not depend on one lucky choice.
> **Why frozen features?** With only 107 training people, updating 95 M weights memorises the voices (we tested it: 0.44).

## 10. Why these models — summary

| Model | Main reason |
|---|---|
| DNN, dilated CNN, combined | the base paper's models — needed for a faithful reproduction |
| Logistic regression, speaker DNN | the paper's speaker classifiers — our EER compares with its Table 1 |
| Kaldi ASpIRE | the paper's recogniser — our WER compares with its Table 4 |
| Whisper | a modern recogniser (stronger privacy test) and supervised features |
| wav2vec 2.0 | the standard self-supervised baseline (contrastive learning) |
| WavLM | strong on *how* people speak; trained with denoising for real audio |
| All three pretrained models | three different ways of learning; base/small sizes fit our 8 GB GPU and are similar in size (fair comparison) |

**Likely viva questions**

* *Which model was best for depression?* WavLM + MLP (UAR 0.55 / 0.57), but still only a little above guessing.
* *Why did the paper's models fail?* They learn the 107 training voices (memorisation), not depression.
* *Is Resemblyzer the same as GE2E?* GE2E is the training method; Resemblyzer is a public model trained with it (the authors' own model is not public).
* *Did you try other pretrained models?* A few more (e.g. HuBERT, XLS-R); they were similar or lower, so we present three representative ones.
