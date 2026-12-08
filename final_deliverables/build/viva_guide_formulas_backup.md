<!-- title: Viva Study Guide — Study A (End-Semester BTP) -->

# Viva Study Guide: Study A, explained slide by slide

**For:** Komal Singh (2023UMA0217) · **Deck:** `end_sem_slides/sample_2` · **Supervisor:** Dr. Mrinmoy Bhattacharjee

**How to use this guide.** Each section matches one slide: a picture of the slide, the ideas in simple words, the **formulas**
behind them, and a grey **"Why?"** box giving the reason for every choice. Every number comes from the project's verified results and code.

**The whole project in four sentences (learn this by heart).**
We rebuilt the base paper (Dumpala et al., 2021), which uses *sine-wave speech* to detect depression while hiding the speaker.
The **privacy part reproduced**: sine-wave speech makes the speaker and the words much harder to recognise, for the attackers the paper used.
The **depression part did not**: all our models are close to guessing on new people, because they **memorise the training voices**.
Stronger attackers break the privacy, and modern pretrained speech models help only a little (best UAR 0.55).

**Symbols used often:** f_s = sampling rate (16 000 Hz) · n = sample index · t = frame index · H = hop (frame shift) · F_i = i-th formant.

<!-- pagebreak -->

## 1. Slide 6: Base Paper (system, models, training)

![](script_slides/s06.png)

### 1.1 The big picture

* **Input:** a 5-second piece of an interview, turned into **sine-wave speech**.
* **Green path (task):** detect depression with three models: **DNN**, **dilated CNN**, **combined** network.
* **Red path (privacy test):** can the **speaker** still be identified (EER)? Can the **words** still be recognised (WER)?

### 1.2 How speech is produced: the source–filter model

Speech = a **source** (vocal cords buzzing, or air noise) passed through a **filter** (throat + mouth + lips). In the z-domain:

$$S(z) = E(z)\,H(z)$$

E(z) is the source (excitation) and H(z) is the vocal-tract filter. The **peaks (resonances) of H** are the **formants**:

| Formant | Typical range | What it mostly reflects |
|---|---|---|
| **F1** | about 300–900 Hz | how open the jaw is / tongue height |
| **F2** | about 900–2500 Hz | tongue forward or back |
| **F3** | about 2000–3500 Hz | lip rounding and speaker-specific detail |

> **Why formants?** They describe the **shape of the mouth over time**, i.e. articulation. Depression slows and weakens articulation,
> and the base paper builds both its sine-wave speech and its FVTC features from F1–F3.

### 1.3 LPC: linear predictive coding (how formants are found)

**Idea:** each speech sample can be **predicted** from the previous p samples:

$$\hat{s}[n] = \sum_{k=1}^{p} a_k\, s[n-k], \qquad e[n] = s[n] - \hat{s}[n]$$

The coefficients a_k are chosen to make the prediction error as small as possible:

$$\min_{a_1,\ldots,a_p}\ E = \sum_{n} e[n]^2$$

These coefficients define an **all-pole filter**, which is a model of the vocal tract:

$$H(z) = \frac{1}{1 - \sum_{k=1}^{p} a_k\, z^{-k}}$$

The denominator is a polynomial with p roots. Roots come in **complex pairs**; each pair is one resonance:

$$z_i = r_i\, e^{\pm j\theta_i}$$

From each root pair we read a **formant frequency** and its **bandwidth**:

$$F_i = \frac{\theta_i\, f_s}{2\pi}, \qquad B_i = -\frac{f_s}{\pi}\,\ln r_i$$

Roots close to the unit circle (r near 1) give **sharp peaks** (narrow bandwidth), i.e. real formants. Sorting the frequencies gives F1 < F2 < F3.

**Worked example.** f_s = 11 000 Hz, a root at angle θ = 0.3 rad: F = 0.3 × 11 000 / (2π) ≈ **525 Hz**, a typical F1.

> **Why LPC?** The vocal tract really behaves like a set of resonances (an all-pole filter), so LPC models it with very few numbers, is
> fast, and is the standard way to measure formants in phonetics.

### 1.4 Praat and the Burg method (the tool we used)

**Praat** is the standard free software for speech analysis in phonetics. We call it from Python through **parselmouth**, with the
command *To Formant (burg)* and these settings:

| Praat setting | Value | Meaning |
|---|---|---|
| Time step | 12.5 ms | one formant estimate every 12.5 ms (80 per second) |
| Max. number of formants | 5 | track 5 resonances, keep the lowest 3 (F1–F3) |
| Maximum formant | 5500 Hz | highest frequency searched |
| Window length | 50 ms | analysis window |
| Pre-emphasis from | 50 Hz | boost high frequencies before analysis |

What Praat does internally:

1. **Resamples** the audio to twice the maximum formant: 2 × 5500 = **11 000 Hz**.
2. **Pre-emphasis** (lifts the weaker high frequencies so upper formants are not missed):

$$s'[n] = s[n] - \alpha\, s[n-1], \qquad \alpha = e^{-2\pi \cdot 50 / f_s}$$

3. LPC of **order p = 2 × 5 = 10** (2 coefficients per formant) in each window, estimated with the **Burg algorithm**.
4. Converts the roots to frequencies (formula above) and keeps F1, F2, F3.

**Burg algorithm** (how the coefficients are estimated): it builds the predictor stage by stage. At each stage m it picks a
**reflection coefficient** k_m that minimises the forward error f and the backward error b together:

$$k_m = \frac{-2\sum_{n} f_{m-1}[n]\, b_{m-1}[n-1]}{\sum_{n} \left( f_{m-1}[n]^2 + b_{m-1}[n-1]^2 \right)}$$

Burg always gives |k_m| < 1, which guarantees a **stable** filter.

**Number of frames** in a 5-s segment (N = 80 000 samples, window L = 800 samples, hop H = 200 samples at 16 kHz):

$$T = 1 + \left\lfloor \frac{N - L}{H} \right\rfloor = 1 + \left\lfloor \frac{80000 - 800}{200} \right\rfloor = 397\ \mathrm{frames}$$

> **Why Praat?** Most trusted formant tracker in speech science; free, scriptable, reproducible.
> **Why Burg?** Accurate on short windows and always stable.
> **Why 5 formants when we need 3?** The two extra pole pairs absorb other spectral peaks, so F1–F3 are tracked more stably.
> **Why 5500 Hz?** Praat's recommended ceiling for adult voices (5000 Hz is suggested for men, 5500 Hz for women); one value for everyone keeps things simple.
> **Why 50 ms / 12.5 ms?** 50 ms contains several pitch periods (stable estimate); a 12.5-ms step gives 80 frames per second,
> fine enough to follow fast mouth movements.

### 1.5 Pitch and voicing: pYIN and Harvest

Formants are only reliable when the vocal cords vibrate (**voiced** frames). A **pitch tracker** finds the fundamental frequency F0 and
says which frames are voiced. **YIN** idea (the basis of pYIN): compare the signal with a shifted copy of itself:

$$d(\tau) = \sum_{n} \left( x[n] - x[n+\tau] \right)^2, \qquad F_0 = \frac{f_s}{\tau^{*}}$$

where τ* is the first lag at which d(τ) is very small, i.e. the signal repeats itself. **pYIN** (probabilistic YIN) adds probabilities and a
smoothing model (HMM). **Harvest** (from the WORLD vocoder) is another robust F0 tracker. Search range: 65 Hz to 2093 Hz. A frame is also set
unvoiced if F0 jumps too fast:

$$\left| F_0(t) - F_0(t-1) \right| > 0.5\, F_0(t-1)$$

> **Why pYIN first?** Robust, well tested, and built into the librosa library.
> **Why Harvest later?** It is the tool the **paper** used. We added it so the paper's exact choice was tested (it changed nothing in depression detection).

### 1.6 Sine-wave speech: the formulas

**Step 1, spectrogram (STFT)**, with a window w and hop H (1024-point FFT, 50 ms frames, 12.5 ms hop):

$$X(t, f) = \sum_{n} s[n]\, w[n - tH]\, e^{-j 2\pi f n / N}$$

**Step 2, amplitude of each formant** = the spectrogram value at that formant's frequency:

$$A_i(t) = \left| X\left(t, F_i(t)\right) \right|$$

**Step 3, one sine tone per formant**, with a phase φ that continues smoothly from frame to frame:

$$y_i[n] = A_i(t)\, \sin\left( \phi_i(t) + \frac{2\pi F_i(t)\, n}{f_s} \right), \qquad \phi_i(t+1) = \phi_i(t) + \frac{2\pi F_i(t)\, H}{f_s}$$

**Step 4, add the tones** (unvoiced frames get no tone):

$$y_{F1F2F3}[n] = y_1[n] + y_2[n] + y_3[n], \qquad y_{F1F2}[n] = y_1[n] + y_2[n]$$

**Step 5, apply the loudness** of the original speech, the frame RMS normalised to [0, 1]:

$$\mathrm{RMS}(t) = \sqrt{\frac{1}{L} \sum_{n=0}^{L-1} s_t[n]^2}$$

> **Why sine tones?** Remez (1981) showed three tones following the formants still carry speech, yet sound nothing like a human voice.
> Pitch and voice quality (what identifies a person) disappear; timing and mouth movement remain.
> **Why continuous phase?** Without the phase update, every frame boundary would produce an audible click.
> **Why five versions?** To see how much each formant matters (F1, F2, F3 alone, F1F2, F1F2F3), exactly as in the paper.

### 1.7 GE2E speaker embeddings (the "voice fingerprint")

**What goes in:** a **log-mel spectrogram** (40 mel channels, 25 ms window, 10 ms step), i.e. the audio's energy in 40 frequency bands
spaced like human hearing.

**Network (Resemblyzer):** 3 stacked **LSTM** layers (256 units) → a linear layer (256) → ReLU → length normalisation:

$$\mathbf{e} = \frac{\mathrm{ReLU}(W\mathbf{h}_T + \mathbf{b})}{\left\| \mathrm{ReLU}(W\mathbf{h}_T + \mathbf{b}) \right\|_2}$$

A 5-s segment is split into overlapping **1.6-s windows** (about 1.3 per second); their embeddings are averaged and normalised again:

$$\mathbf{d} = \frac{\sum_{k} \mathbf{e}_k}{\left\| \sum_{k} \mathbf{e}_k \right\|_2} \qquad (256\ \mathrm{numbers})$$

**How GE2E was trained** (Wan et al., 2018). In a batch of N speakers × M utterances, each speaker k has a **centroid**:

$$\mathbf{c}_k = \frac{1}{M} \sum_{m=1}^{M} \mathbf{e}_{km}$$

The similarity of utterance i of speaker j to centroid k is a scaled **cosine similarity** (w > 0 and b are learned):

$$S_{ji,k} = w \cdot \cos\left(\mathbf{e}_{ji}, \mathbf{c}_k\right) + b, \qquad \cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\, \|\mathbf{b}\|}$$

The **softmax loss** pulls each utterance towards **its own** speaker's centroid and away from all others:

$$L(\mathbf{e}_{ji}) = -S_{ji,j} + \log \sum_{k=1}^{N} \exp\left(S_{ji,k}\right)$$

So recordings of the same person end up close together: a **voice fingerprint**.

> **Why GE2E?** The base paper uses GE2E d-vectors, both for depression detection and for the speaker test.
> **Why Resemblyzer?** The authors' own GE2E model is not public. Resemblyzer is a public, pretrained GE2E model with the same
> 256-number output, so it is the closest possible substitute.
> **Why LSTM?** Speech is a sequence; an LSTM remembers information over time.

### 1.8 FVTC: formant coordination features

**Step 1, centre each formant track** (remove its mean over the segment):

$$\tilde{x}_i[t] = x_i[t] - \mu_i, \qquad i \in \{F1, F2, F3\}$$

**Step 2, normalised delayed correlation** between track i and track j shifted by d frames:

$$r^{d}_{ij} = \frac{\sum_{t=0}^{T-d-1} \tilde{x}_i[t]\, \tilde{x}_j[t+d]}{\sqrt{r^{0}_{ii}\; r^{0}_{jj}}}$$

**Step 3, stack** all 3 × 3 = **9 pairs** (rows) for all delays **d = 0 … 100** (columns):

$$\mathbf{R} \in \mathbb{R}^{9 \times 101}, \qquad 100 \times 12.5\ \mathrm{ms} = 1.25\ \mathrm{s\ of\ delays}$$

**Small example:** x = [1, −1, 1, −1]. d = 0: (1+1+1+1)/4 = 1. d = 1: three products of −1 → −0.75. d = 2: (1+1)/4 = 0.5. The row
[1, −0.75, 0.5, …] describes the **rhythm** of the movement.

> **Why coordination?** Williamson et al. (2013) found that in depression the articulators move in a **less coordinated** way
> (psychomotor slowing); delayed correlations measure exactly this.
> **Why all delays (FVTC)?** Huang et al. (2020) showed keeping all delays and letting a CNN choose works better than hand-picked delays.
> **Why centre?** Formant frequencies are always positive, so without centring every correlation is close to 1 and no model learned
> anything (we tested this). This is our documented assumption.

### 1.9 Model 1: DNN on the speaker embedding

| Layer | Size | Activation |
|---|---|---|
| Input | 256 (d-vector) | – |
| Hidden 1, 2, 3 | 128 each | ReLU |
| Output | 2 | softmax |

Each hidden layer computes:

$$\mathbf{h}_{l} = \mathrm{ReLU}\left( W_l\, \mathbf{h}_{l-1} + \mathbf{b}_l \right), \qquad \mathrm{ReLU}(z) = \max(0, z)$$

The output layer turns 2 scores into probabilities (**softmax**), and training minimises **cross-entropy**:

$$p_c = \frac{e^{z_c}}{\sum_{k} e^{z_k}}, \qquad L_{CE} = -\sum_{c} y_c \log p_c$$

> **Why this size (3 × 128)?** It is the base paper's architecture. **Why ReLU?** Simple, fast, avoids vanishing gradients.
> **Why softmax + cross-entropy?** The standard pair for classification: outputs are probabilities and the loss punishes confident mistakes.

### 1.10 Model 2: dilated CNN on the FVTC matrix

![](figures/fvtc_cnn_architecture.png)

| Step | What happens | Shape after it |
|---|---|---|
| Input | FVTC matrix: 9 channels × 101 delays | 9 × 101 |
| Conv 1–4 (parallel) | 32 filters each, kernel 15, **dilations 1, 3, 7, 15** | 4 × (32 × 101) |
| Concatenate | join the 4 branches | 128 × 101 |
| BatchNorm → LeakyReLU → MaxPool(2) | normalise, activate, halve | 128 × 50 |
| Conv 5 | 32 filters, kernel 3, stride 2 → BN → LeakyReLU → **Dropout 0.4** | 32 × 25 |
| Conv 6 | 32 filters, kernel 3, stride 2 → BN → LeakyReLU | 32 × 12 |
| Flatten → FC 1 → FC 2 | 384 → 32 → 32 (ReLU, ℓ2 0.01) | 32 |
| Output | 2 classes | 2 |

**Dilated convolution** (kernel K = 15, dilation n, centre c = 7):

$$y[t] = b + \sum_{k=0}^{K-1} w[k]\; x\left[t + (k - c)\, n\right]$$

**Receptive field** (how many delays one output sees):

$$R = (K - 1)\, n + 1 \quad\Rightarrow\quad 15,\ 43,\ 99,\ 211 \ \ \mathrm{for}\ \ n = 1, 3, 7, 15$$

**Output length** of a convolution or pooling (input L, padding p, kernel K, stride s):

$$L_{out} = \left\lfloor \frac{L_{in} + 2p - K}{s} \right\rfloor + 1$$

Check: MaxPool 101 → ⌊(101 − 2)/2⌋ + 1 = 50. Conv 5 (p = 1): ⌊(50 + 2 − 3)/2⌋ + 1 = 25. Conv 6 (p = 0): ⌊(25 − 3)/2⌋ + 1 = 12. Flatten: 32 × 12 = 384.

**BatchNorm** (μ_B, σ_B = mean and spread in the batch; γ, β learned):

$$\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma\, \hat{x} + \beta$$

**LeakyReLU** and **Dropout** (each value is kept with probability 1 − p, with p = 0.4):

$$f(x) = \max(0.01\,x,\ x), \qquad \tilde{h} = \frac{m \odot h}{1 - p},\quad m \sim \mathrm{Bernoulli}(1 - p)$$

**ℓ2 penalty** on the FC weights (λ = 0.01):

$$L_{total} = L_{CE} + \lambda\, \|W_{FC}\|^2$$

> **Why dilations 1/3/7/15?** They copy the **four time scales** of classic VTC features: short to long movement patterns, without a huge network.
> **Why kernel 15, dropout 0.4, ℓ2 0.01?** Huang et al.'s published design. We kept it so their network could be tested fairly.
> **Why BatchNorm / LeakyReLU / Dropout?** Stable training, no "dead" neurons, less overfitting.

### 1.11 Model 3: the combined network

$$\mathbf{h} = \left[\, \mathbf{h}_{DNN}\ (128)\ ;\ \mathbf{h}_{CNN}\ (32)\, \right] \in \mathbb{R}^{160}, \qquad \mathbf{p} = \mathrm{softmax}(W\mathbf{h} + \mathbf{b})$$

> **Why combine?** The voice fingerprint and the coordination pattern carry different information, so together they might be stronger.
> It is the paper's best model (F1(D) 0.42 on speech).

### 1.12 Training (the paper gives none of this)

| Setting | Value | Why |
|---|---|---|
| Optimiser | **Adam** | adapts the step size per weight; standard; used by Huang et al. |
| Learning rate η | **3 × 10⁻⁵** | the only published value for this CNN on DAIC-WOZ (Huang et al.) |
| Batch size | **16** | many small updates per epoch with a small dataset (our choice) |
| Epochs | **≤ 200** | as in Huang et al. |
| Early stopping | **patience 50** | stop when the dev score has not improved for 50 epochs (Huang et al.) |
| Checkpoint | best **dev macro-F1** | balances both classes; chosen on dev, never on test |
| Seeds | **5** (42–46) | shows whether a result is stable or luck |

**Adam update** for a weight θ with gradient g_t (β₁ = 0.9, β₂ = 0.999):

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\, g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta\, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

**Class weights** (used in later stages; errors on the rarer class cost more):

$$w_c = \frac{N}{2\, N_c}$$

**Epoch** = one pass over all training data · **Batch** = examples per update · **Learning rate** = step size · **Seed** = random start.

### 1.13 The privacy path: speaker test and speech recognition

**Speaker identification.** 188 speakers, 25 random segments each to train and 15 to test. Two classifiers on the d-vector: **logistic
regression** (multi-class softmax) and a **speaker DNN** (256 → 128 → 64 → 128 → speakers; Adam, η = 10⁻³, batch 16, 200 epochs):

$$P(k \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_k^{\top}\mathbf{x} + b_k)}{\sum_{j} \exp(\mathbf{w}_j^{\top}\mathbf{x} + b_j)}$$

**EER (equal error rate).** Each (test segment, candidate speaker) pair is a trial with score s. For a threshold τ:

$$\mathrm{FAR}(\tau) = \frac{\#\ \mathrm{impostor\ trials\ with}\ s \geq \tau}{\#\ \mathrm{impostor\ trials}}, \qquad \mathrm{FRR}(\tau) = \frac{\#\ \mathrm{genuine\ trials\ with}\ s < \tau}{\#\ \mathrm{genuine\ trials}}$$

$$\mathrm{EER} = \mathrm{FAR}(\tau^{*}) = \mathrm{FRR}(\tau^{*})$$

**0 % = perfect identification, 50 % = guessing. For privacy, higher is better.**

**Speech recognition.** Kaldi with the **ASpIRE** model (via the Vosk toolkit). **WER** counts substitutions S, deletions D and insertions I
(found with the edit-distance / Levenshtein alignment) against N reference words:

$$\mathrm{WER} = \frac{S + D + I}{N}$$

> **Why EER?** One threshold-free number, the standard in speaker verification, and the paper's metric.
> **Why logistic regression + DNN?** The paper's two speaker classifiers.
> **Why Kaldi ASpIRE?** The paper's recogniser, so the WER numbers can be compared directly.

**The paper's claim:** sine-wave speech keeps depression information (F1(D) 0.39 vs 0.42) while hiding the speaker (EER up) and the words (WER ≈ 98 %).

<!-- pagebreak -->

## 2. Slide 8: Dataset and the six cutting rules

![](script_slides/s08.png)

### 2.1 DAIC-WOZ in short

* 189 interviews with a virtual interviewer, **Ellie** ("Wizard-of-Oz": a person controls her).
* Label from the **PHQ-8** questionnaire, 8 questions each scored 0–3:

$$\mathrm{PHQ8} = \sum_{q=1}^{8} s_q,\qquad s_q \in \{0,1,2,3\},\qquad 0 \leq \mathrm{PHQ8} \leq 24$$

$$y = 1\ (\mathrm{depressed})\ \ \mathrm{if}\ \ \mathrm{PHQ8} \geq 10, \qquad y = 0\ (\mathrm{control})\ \ \mathrm{otherwise}$$

* Official split: **train 107, dev 35, test 47**; depressed 30 / 12 / 14. About 28–30 % depressed, so the classes are imbalanced.
* **Speaker-disjoint:** each person is in only one split.

> **Why the official split?** Results are comparable with the paper and the AVEC 2017 challenge.
> **Why speaker-disjoint?** If a person's voice is in both train and test, the model can recognise the person (whose label it has seen)
> instead of detecting depression.
> **Why PHQ-8 ≥ 10?** The standard clinical cut-off for moderate depression, used by DAIC-WOZ and the paper.

### 2.2 The six rules

The paper says only *"segments of at least 5 s; short responses are combined"* and reports **13 386** segments. Six readings:

| Rule | What it does (simple words) | Segments |
|---|---|---|
| **A** | an answer ≥ 5 s is **one segment**, whatever its length; short answers joined and cut to 5 s | 11 908 |
| **B** | long answers kept whole; short answers joined by **clock time** (pauses counted) | 11 597 |
| **C** | like B, but the joined length counted as **speech time** only | 9 756 |
| **D** | long answers **cut into 5-s pieces**; leftover piece **thrown away** | 12 240 |
| **E (used)** | cut into 5-s pieces; leftover **carried over** to the next answer (until Ellie speaks) | **13 364** |
| **F** | total speech time ÷ 5 s (an upper limit) | 17 510 |
| Paper | (not described) | 13 386 |

**Rule E as a formula.** For a group g of answers (no Ellie in between) with speech durations d_u, the number of segments is:

$$n_g = \left\lfloor \frac{\sum_{u \in g} d_u}{5\ \mathrm{s}} \right\rfloor, \qquad \mathrm{dropped} = \sum_{u \in g} d_u - 5\, n_g$$

**Rule F** simply divides all speech time by 5 s, ignoring answer boundaries, which is why it gives the most segments (17 510).

**Example:** answers of 3 s + 4 s → ⌊7/5⌋ = 1 segment, 2 s dropped. A 12-s answer → ⌊12/5⌋ = 2 segments, 2 s dropped. A 2-s answer alone → 0.

> **Why rule E?** It is the closest to the paper's count (13 364 vs 13 386, only 22 fewer, 0.16 %). No rule was tuned to force the numbers.
> **Why exactly 5.0 s?** Every segment has the same length, so d-vectors and FVTC matrices are directly comparable.
> **Why only the participant's speech?** Ellie's voice is the same in every interview and says nothing about the participant's mood.

**Facts:** participant **385** gets 0 segments (all answers about 1 s), so speaker tests use **188** people. Training speakers have on average

$$\frac{6845\ \mathrm{segments}}{107\ \mathrm{speakers}} \approx 64\ \mathrm{segments\ each,\ all\ with\ the\ same\ label}$$

which later makes **voice memorisation** easy.

<!-- pagebreak -->

## 3. Slide 10: From Paper to Proof

![](script_slides/s10.png)

### Top row: rebuild the paper

1. **Fill in the missing details:** optimiser, learning rate, epochs, batch size, early stopping, model selection, scoring level, number
   of runs, cutting rule. Each was chosen with a reason (sections 1.12 and 2) and **written down**.
2. **Make sine-wave speech + features:** 5 versions of all 13 364 segments; d-vectors; FVTC. Two pipelines: **pYIN** and **Harvest**.
3. **Train DNN, CNN, combined:** 3 models × 6 inputs = **18 combinations**.

### Bottom row: make it trustworthy

1. **Test once, only on new speakers.** Train → learn weights; dev → choose settings; test → used **once**.
2. **Fair score (UAR) + 5 seeds.** Report the mean over the 5 seeds (with its spread):

$$\bar{x} = \frac{1}{5}\sum_{s=1}^{5} x_s$$

3. **About 2 000 runs re-checked by scripts** that recompute every metric from saved predictions.

**How uncertain is a test result?** With only n = 47 test people, a 95 % interval on an accuracy of p = 0.70 is

$$\pm 1.96 \sqrt{\frac{p(1-p)}{n}} = \pm 1.96 \sqrt{\frac{0.70 \times 0.30}{47}} \approx \pm 0.13$$

so small differences between models are just noise.

> **Why test only once?** If you look at the test set many times and keep the best, the result is secretly tuned on test and too optimistic.
> **Why 5 seeds?** Neural networks start from random weights; one run can be lucky. **Why scripts?** So no number is copied wrongly.

**Outcome:** privacy reproduced; depression at chance (UAR 0.42–0.56 in all 18 cells); reason found: speaker memorisation.
**Bugs found and fixed:** a wrong EER computation, a 25-ms offset in the pYIN voicing, and the FVTC centring issue.

<!-- pagebreak -->

## 4. Slide 11: Sine-wave speech hides the speaker

![](script_slides/s11.png)

**Reading the chart.** Y = speaker **EER** (higher = better hidden). X = inputs from most to least speaker information. Blue = paper, red =
our first pipeline, green = tuned pipeline. These are **matched** attackers (train and test on the same kind of audio), logistic
regression on d-vectors.

| Input | Paper | Ours (first) | Ours (tuned + Harvest) |
|---|---|---|---|
| Speech | 1.29 | 2.72 | 0.43 |
| sine-F1F2F3 | 8.05 | 15.13 | **7.65** |
| sine-F1F2 | 12.42 | 19.57 | 12.22 |
| sine-F1 | 15.57 | 23.96 | 17.39 |
| sine-F3 | 24.76 | 25.65 | 22.77 |
| sine-F2 | 21.02 | 33.49 | 31.19 |

**The tuning (Stage 1).** Standardise every feature with training statistics, then pick the classifier settings on a small validation
split (5 of the 25 training segments per speaker):

$$x' = \frac{x - \mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}$$

With standardisation alone the first pipeline already gives 0.58 % / 9.48 % (speech / F1F2F3). Full tuning lowered EER by about 4 points: 3 tones **7.65 %** vs paper **8.05 %**.

* **Same pattern as the paper:** fewer tones → higher EER → **reproduced**.
* **Unmatched attacker** (trained on normal speech): EER **32–50 %**, close to guessing, like the paper (40–49 %).
* Harvest made sine-wave speech slightly **more** identifiable (−0.89 points on average); the tuning is what closed the gap.

> **Why standardise?** Logistic regression is sensitive to the scale of features; z-scoring puts every dimension on the same scale and
> makes regularisation fair. **Why a validation split?** To choose settings without touching the test segments.

<!-- pagebreak -->

## 5. Slide 12: Depression detection

![](script_slides/s12.png)

### 5.1 The scores, with formulas

With depressed = positive: TP, FP, TN, FN (true/false positives/negatives).

$$\mathrm{Precision}(D) = \frac{TP}{TP + FP}, \qquad \mathrm{Recall}(D) = \frac{TP}{TP + FN}, \qquad F1(D) = \frac{2\,P\,R}{P + R}$$

$$\mathrm{UAR} = \frac{\mathrm{Recall}(D) + \mathrm{Recall}(C)}{2} = \frac{1}{2}\left( \frac{TP}{TP + FN} + \frac{TN}{TN + FP} \right)$$

**Why "everyone depressed" gets F1(D) ≈ 0.41.** If the model says "depressed" for every segment, recall = 1 and precision = the share of
depressed segments π (about 0.26 on our test set):

$$F1(D) = \frac{2\pi \cdot 1}{\pi + 1} = \frac{2 \times 0.26}{1.26} \approx 0.41, \qquad \mathrm{UAR} = \frac{1 + 0}{2} = 0.50$$

> **Why UAR as the main score?** It is **0.50 for any guessing model**, whatever the class balance, so it cannot be fooled the way F1(D) and accuracy can.

### 5.2 The table

| Model | Input | Paper F1(D) | Our F1(D) | Our UAR |
|---|---|---|---|---|
| Speaker emb. DNN | Speech | 0.32 | 0.18 | 0.43 |
| FVTC CNN | Speech | 0.41 | 0.27 | 0.48 |
| Combined | Speech | 0.42 | 0.20 | 0.42 |
| Speaker emb. DNN | Sine (3 tones) | 0.26 | 0.30 | 0.54 |
| FVTC CNN | Sine (3 tones) | 0.38 | 0.29 | 0.49 |
| Combined | Sine (3 tones) | 0.39 | 0.28 | 0.52 |

Across **all 18 cells**, UAR is **0.42–0.56**: **not reproduced**. Normal speech is even the **worst** input.

### 5.3 Why: speaker memorisation

* About **64 same-label segments per training person**, and a d-vector identifies a person almost perfectly (EER ≈ 1–3 %).
* The easiest rule is "this voice → this label": 107 rules fit all 6 845 training segments. Training accuracy → **100 %**; validation loss
  rises from the first epochs (overfitting).
* On new people the rule is useless → guessing.

![Training curves of the speech d-vector DNN: training accuracy goes to 1 while validation loss rises — memorisation.](/home/lokesh/DAIC-WOZ-Depression/results/main_paper/figures/curves/speech_dnn.png)

### 5.4 What we tried (all stayed at chance)

| Stage | Change | Test UAR |
|---|---|---|
| 1 | Harvest pitch tool (paper's choice) | no change |
| 2 | search learning rate {10⁻⁴, 3×10⁻⁵, 10⁻⁵} × class weights, chosen by dev F1(D) | 0.45–0.51 (50 of 180 runs say "everyone depressed") |
| 2b | same search, chosen by dev UAR | 0.45–0.52 |
| 3 | speaker-invariant training | 0.485 / 0.496 / 0.500 (base / psn / adv) |

**Stage 3 formulas.** *Per-speaker normalisation (psn):* z-score each person's features with **their own** mean and spread, which removes
what is constant for that voice:

$$x' = \frac{x - \mu_{s}}{\sigma_{s}}$$

*Adversarial speaker loss (adv):* a speaker classifier is attached through a **gradient-reversal layer** R: forward R(h) = h, backward
the gradient is multiplied by −λ. The encoder therefore learns to **help** depression and **hurt** speaker recognition:

$$\min_{\theta_f, \theta_y}\ \max_{\theta_s}\ \ L_{dep}(\theta_f, \theta_y) - \lambda\, L_{spk}(\theta_f, \theta_s), \qquad \lambda \in \{0.3, 1.0\}$$

Result: psn cut the speaker information strongly (probe 0.23 → 0.05), yet UAR stayed ≈ 0.50, so **no hidden depression signal** was being blocked.

> **Why these stages?** Each one tested one possible explanation (wrong pitch tool, wrong training settings, wrong selection metric,
> speaker shortcut). Ruling them out makes the final conclusion robust.

<!-- pagebreak -->

## 6. Slide 13: Are the words and the speaker really hidden?

![](script_slides/s13.png)

### 6.1 Box 1: can a machine read the words?

$$\mathrm{WER} = \frac{S + D + I}{N} \qquad (\mathrm{can\ exceed\ 100\%\ if\ many\ words\ are\ inserted})$$

| Input | Kaldi (paper) | Kaldi (ours) | Whisper (ours) |
|---|---|---|---|
| Normal speech | 20.9 % | 21.1 % | 11.9 % |
| Sine (3 tones) | 97.7 % | 98.3 % | **88.5 %** |

Tested on 1 500 participant answers (2–20 s) from training speakers. Whisper recovers about **1 word in 10**, some sentences almost word for word.

> **Why add Whisper?** A privacy method must hold against **today's** tools, not only the one the paper chose. Whisper is a modern,
> robust recogniser; the *small* version fits our 8 GB GPU.

### 6.2 Box 2: can an attacker recognise the speaker?

| Attacker trained on | EER on sine-wave (3 tones) | Result |
|---|---|---|
| Normal speech (**unmatched**, like the paper) | **36–48 %** | hidden |
| Sine-wave speech (**matched**, smarter) | **4.5–11 %** for most speaker models | **found** |

**Identification ("who is this, out of 188?")**, top-1 accuracy over N test segments:

$$\mathrm{Top1} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\left[\hat{k}_i = k_i\right], \qquad \mathrm{chance} = \frac{1}{188} \approx 0.5\%$$

The matched attacker gets **40–71 %**, i.e. roughly 75–135 times better than guessing.

> **Why test a matched attacker?** The VoicePrivacy principle: assume the attacker **knows** the protection method and can create
> sine-wave training data. The paper did not test this.

**Conclusion:** sine-wave speech protects privacy **only against attackers who do not adapt**.

*Likely question: why 4.5–11 % here but 7.65–15 % on slide 11?* Slide 11 uses the paper's GE2E d-vectors with logistic regression;
this range also covers stronger speaker features from pretrained models (GE2E alone gives 9.5 % in this test).

<!-- pagebreak -->

## 7. Slide 14: Three pretrained speech models (our extension)

![](script_slides/s14.png)

### 7.1 The three models and how each learned

| Model | Checkpoint | Size | Layers × dim | Learned by |
|---|---|---|---|---|
| **wav2vec 2.0** | wav2vec2-base | 95 M | 13 × 768 | self-supervised, contrastive |
| **WavLM** | wavlm-base-plus | 95 M | 13 × 768 | self-supervised, masked prediction + denoising |
| **Whisper** | whisper-small (encoder) | 88 M | 13 × 768 | supervised speech recognition |

**wav2vec 2.0, contrastive loss.** Parts of the audio are masked; for a masked step t the context vector c_t must pick the **true** hidden
unit q_t among distractors (sim = cosine similarity, κ = temperature):

$$L_t = -\log \frac{\exp\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)}{\sum_{\tilde{\mathbf{q}} \in Q_t} \exp\left(\mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}})/\kappa\right)}$$

**WavLM, masked prediction.** Predict the hidden-unit label z_t of every masked frame from the (noisy, overlapped) input X̃:

$$L = -\sum_{t \in M} \log p\left(z_t \mid \tilde{X}\right)$$

**Whisper, supervised.** Predict each word token w_i from the audio X and the previous words:

$$L = -\sum_{i} \log p\left(w_i \mid w_{<i}, X\right)$$

> **Why these three?** Three different ways of learning (contrastive, masked + denoising, supervised ASR), and all widely used.
> **Why the base / small sizes?** They fit our 8 GB GPU and are similar in size (88–95 M parameters), so the comparison is fair.

### 7.2 How we used them

1. **Frozen** (weights unchanged). One vector every 20 ms → **average over time** for one vector per segment (Whisper: mean + std, 1536 numbers):

$$\bar{\mathbf{h}}^{(l)} = \frac{1}{T} \sum_{t=1}^{T} \mathbf{h}^{(l)}_t$$

2. z-score with training statistics; **pick the layer** with the best dev UAR (logistic-regression probe): wav2vec2 **layer 12**, WavLM
   **layer 10**, Whisper **layer 10**.
3. Train four classifiers, each tuned on dev UAR:

$$\mathrm{LR:}\ \ p(D \mid \mathbf{x}) = \sigma(\mathbf{w}^{\top}\mathbf{x} + b),\quad \sigma(z) = \frac{1}{1 + e^{-z}}$$

$$\mathrm{SVM\ (RBF):}\ \ K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)$$

$$\mathrm{RF:}\ \ p(D \mid \mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} p_b(D \mid \mathbf{x}),\quad B = 500\ \mathrm{trees}$$

   **MLP:** 256 → 128 → 2, ReLU, dropout 0.3, Adam η = 10⁻³, batch 128, ≤ 100 epochs, patience 15. Class-balanced; RF and MLP over 5 seeds.

4. The classifier with the **best dev UAR** is reported; the test set is used once.

> **Why frozen and not fine-tuned?** Only 107 training speakers: updating 95 M weights memorises them (we tried: 93 % training accuracy
> after one epoch, test UAR 0.44).
> **Why average over time?** It gives one fixed-size vector per segment, whatever happens inside it.
> **Why choose the layer?** Different layers hold different information (sound/speaker → phonetics → task); the best layer is chosen on dev, not on test.
> **Why four classifiers?** They are different families (linear, kernel, trees, neural), so the result does not depend on one lucky classifier.

### 7.3 Results

| Model | Classifier chosen on dev | Test UAR |
|---|---|---|
| wav2vec2 | MLP | **0.485** |
| Whisper | Random forest | **0.536** |
| WavLM | Random forest | **0.543** |

* **Best single setting:** WavLM + MLP, **0.550** per segment, **0.569** per person. The paper's GE2E d-vectors: 0.43–0.47 (below chance).
* On sine-wave speech all models fall back to about 0.50.
* **Likely reason WavLM is best:** its extra denoising training on noisy and overlapping speech makes its features more robust for real interview audio.
* **Still weak:** 0.55 is only slightly above 0.50. Whisper (0.536) and WavLM (0.543) are close but **not equal**; that is why the lines differ in length.

<!-- pagebreak -->

## 8. Slide 15: Differences from the paper, and every term

![](script_slides/s15.png)

| Row | What it means |
|---|---|
| **Speaker encoder** | Network that turns audio into a voice fingerprint. The authors' GE2E model is not public; we used **Resemblyzer** (public GE2E, same 256-number output). |
| **Training settings** | Optimiser (update rule), learning rate (step size), epochs (passes over the data), model choice (which checkpoint is kept): **not reported**. We used Adam, 3×10⁻⁵, batch 16, ≤ 200 epochs, patience 50, best dev macro-F1. |
| **Segment count** | Number of 5-s pieces: 13 364 (rule E) vs 13 386. |
| **Depression results** | Models learn **who** is speaking, not depression. |
| **F1(D) only** | "Everyone depressed" already gets ≈ 0.41, so we added **UAR**. |
| **Paper's Table 2** | F1(C) 0.82 with accuracy 0.58 is impossible (proof below). |

**Proof that Table 2 does not add up.** Those rows have F1(D) = 0, i.e. nobody is predicted depressed, so the model says "control" for
everyone. With a control share of q ≈ 0.70: precision(C) = q, recall(C) = 1, so

$$F1(C) = \frac{2q}{q + 1} = \frac{1.40}{1.70} \approx 0.82, \qquad \mathrm{Accuracy} = q \approx 0.70 \neq 0.58$$

The F1(C) of 0.82 fits an "all control" model, but then the accuracy must be about 0.70, not 0.58. So one of the numbers is wrong.

**Other terms.**

$$\mathrm{Accuracy} = \frac{TP + TN}{N}, \qquad \mathrm{macro\ F1} = \frac{F1(D) + F1(C)}{2}$$

* **Segment vs person level:** score every 5-s piece, or combine a person's pieces into one decision.
* **Overfitting:** perfect on training data, poor on new data. **Early stopping:** stop when the dev score stops improving.

<!-- pagebreak -->

## 9. Rapid-fire viva answers

| Question | Short answer |
|---|---|
| Main contribution? | A complete, documented rebuild with a fair test: privacy reproduces, depression detection does not, and why. |
| How are formants found? | LPC (all-pole model) with the Burg method in Praat; formant = angle of a pole pair: F = θ f_s / 2π. |
| What is GE2E? | An LSTM speaker encoder trained so each utterance is close to its own speaker's centroid (softmax over cosine similarities). |
| Why Resemblyzer? | Public GE2E model; the authors' one is not available. |
| Main reason for failure? | Speaker memorisation: about 64 same-label segments per person → models learn voices. |
| Is it a bug? | No: privacy experiments use the same pipeline and match the paper; all numbers are checked by scripts. |
| Why UAR? | Guessing is always 0.50; F1(D) = 2π/(1+π) ≈ 0.41 for "everyone depressed". |
| Why 188 not 189? | Participant 385 has no 5-s segment. |
| EER? | Where false accept = false reject; 50 % = guessing; higher = more private. |
| WER? | (S + D + I) / N; 100 % = nothing understood. |
| Matched vs unmatched? | Matched trains on sine-wave speech (smart attacker); unmatched only on normal speech. |
| Best result? | WavLM + MLP: 0.55 (segment) / 0.57 (person), still weak. |
| Why not fine-tune? | It memorised the speakers within one epoch (93 % training accuracy) and got worse (0.44). |
| How uncertain is the test? | 47 people → about ±0.13 on accuracy. |
| What next? | One sample per person, cross-validation on all 189, the larger E-DAIC corpus, attackers trained on sine-wave speech. |
