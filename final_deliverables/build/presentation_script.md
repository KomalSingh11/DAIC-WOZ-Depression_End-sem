<!-- title: Presentation Script — End-Semester BTP Slides (sample_2) -->

# Presentation Script: what to say on each slide

**Deck:** `end_sem_slides/sample_2` (18 slides) · **Study A:** Komal Singh · **Study B:** Isha Singh · **Supervisor:** Dr. Mrinmoy Bhattacharjee

**How to use this script**

* Each slide has: a small picture of the slide, **what is on it**, **what to say** (in the grey box, word for word if you like) and a rough **time**.
* Study A takes about **12–14 minutes**. Slides marked *Study B* are presented by Isha.
* Do not read the slide aloud. Point at it and say the grey-box text in your own words.
* Speak slowly. When you show a number, say what it **means** ("this is close to guessing"), not just the number.

---

<!-- keep -->
## Slide 1: Title  (about 20 seconds)

![](script_slides/s01.png)

**What is on it:** project title, supervisor, both presenters.

> Good morning, sir. I am Komal Singh, and together with Isha Singh we did our BTP under your guidance.
> Our topic is *"Speech, Identity, and Depression"*. In simple words, the question is:
> **can a computer detect depression from a person's voice, without finding out who that person is?**
> I will present Study A, and Isha will present Study B.

---

<!-- keep -->
## Slide 2: Motivation  (about 1 minute)

![](script_slides/s02.png)

**What is on it:** why the problem matters, the two studies, and the goal.

> When a person is depressed, the way they speak changes: they speak more slowly, with a flatter voice and less energy.
> So a short recorded interview could help **screen** people for depression early, cheaply and remotely.
>
> But there is a problem. The same recording also tells **who** is speaking and **what** they said. That is private information.
> There is a second, hidden problem: a computer model may simply learn to **recognise the person** instead of learning depression.
>
> So we did two studies that look at this from opposite sides. In **Study A** (mine) we try to **hide** the speaker using sine-wave speech.
> In **Study B** (Isha's) the speaker information is **used** on purpose.
> Our common goal is depression detection that works on **new people** and **protects their identity**.

---

<!-- keep -->
## Slide 3: Literature Survey (Study A)  (about 1.5 minutes)

![](script_slides/s03.png)

**What is on it:** one table of the important earlier work. Each row is a research area, the paper, its main idea, and what was
missing or how we used it. The **red row** is our base paper.

> This table summarises the work our project builds on. I will go through the main rows quickly.
>
> Back in 1981, Remez and colleagues showed that speech can be replaced by **three whistles** and people can still understand it. This is called **sine-wave speech**.
>
> Williamson (2013) found that in depression, the **movements of the mouth and throat become less coordinated**.
> Huang (2020) turned that idea into features called **FVTC** and used a **dilated CNN**, which is a type of neural network.
>
> **Speaker embeddings** like GE2E are about 256 numbers that act like a **fingerprint of a voice**.
> And the **VoicePrivacy** work says a privacy method must be tested against an attacker who **knows** the method.
>
> Our **base paper**, in red, by Dumpala and others (2021), combined these: it used sine-wave speech for depression detection to protect privacy.
> The last column shows what each paper was missing, and how our work responds to it.

---

<!-- keep -->
## Slide 4: From Literature to Our Question  (about 1 minute)

![](script_slides/s04.png)

**What is on it:** a timeline (1981 → 2022), three things that were missing, and our research question.

> This timeline shows how the field developed: from sine-wave speech, to the finding that depression changes speech,
> to deep learning, to our base paper in 2021, and finally to today's big pretrained speech models.
>
> When we studied the base paper closely, three things were missing:
> first, it **gives no training details**, so nobody can repeat it exactly;
> second, it **never checked if the models were just learning the speaker**;
> and third, it **tested privacy only with a weak attacker**.
>
> So our question became: **can we detect depression from speech without relying on who is speaking?**

---

<!-- keep -->
## Slide 5: Literature Survey (Study B)  *(Isha presents)*

![](script_slides/s05.png)

> *Handover line:* "Now Isha will explain the literature for Study B."

---

<!-- keep -->
## Slide 6: Base Paper (Study A): Sine-Wave Speech  (about 1.5 minutes)

![](script_slides/s06.png)

**What is on it:** the base paper's whole system as a diagram, with two paths: the **green** path detects depression, and the **red** path
tests privacy.

> This is the base paper's system.
> We start with a **5-second piece** of an interview. It is converted into **sine-wave speech**: the voice is replaced by one to three
> whistles that follow the main resonances of the mouth, called **formants** F1, F2 and F3. It sounds like whistling, not like a person.
>
> **Green path, the task.** From the sine-wave speech we take two kinds of information: a speaker embedding (the voice fingerprint) and
> formant movement features (FVTC). Each goes into a neural network, and the two are combined to decide **depressed or not**.
>
> **Red path, the privacy test.** Here we check whether the person is still exposed. One test tries to **identify the speaker**,
> measured by **EER**. The other tries to **recognise the words** with the Kaldi speech recogniser, measured by **WER**.
> If both errors are high, the speaker and the words are hidden.
>
> The paper's **claim** is that sine-wave speech keeps the depression information (its score F1 is 0.39, almost the same as 0.42 on normal speech)
> while hiding both the speaker and the words.

---

<!-- keep -->
## Slide 7: Base Paper (Study B)  *(Isha presents)*

![](script_slides/s07.png)

---

<!-- keep -->
## Slide 8: Dataset (Study A): DAIC-WOZ  (about 1 minute)

![](script_slides/s08.png)

**What is on it:** the dataset facts (left), and a bar chart comparing six ways of cutting the audio into pieces (right).

> We used the **DAIC-WOZ** dataset: 189 interviews with a virtual interviewer. A person is labelled **depressed** if their PHQ-8
> questionnaire score is 10 or more.
> We split the people into **107 for training, 35 for checking, and 47 for the final test**, and nobody appears in two groups.
>
> The audio is cut into 5-second pieces. The paper **does not say how** it cut them, so we built **six different cutting rules**
> and counted the pieces. The red dashed line is the paper's number, **13 386**. Our **rule E** gives **13 364**, almost exactly the same,
> so we used rule E.

---

<!-- keep -->
## Slide 9: Dataset (Study B)  *(Isha presents)*

![](script_slides/s09.png)

> *Handover back:* after Isha finishes, say "Now I will show how we got the results of Study A."

---

<!-- keep -->
## Slide 10: From Paper to Proof: Our Journey  (about 1 minute)

![](script_slides/s10.png)

**What is on it:** how we worked, in two rows of steps, and the overall outcome.

> This slide shows **how** we got our results.
> **Top row, rebuilding the paper:** we filled in the details the paper left out, created the sine-wave speech and the features,
> and trained the same three models as the paper.
>
> **Bottom row, making the results trustworthy:** we tested **only once**, and only on **new people** the model had never heard.
> We used a **fair score called UAR**, which I will explain in a moment, and repeated every experiment with **5 random seeds**.
> About **2 000 runs** were re-checked automatically by scripts, so the numbers are reliable.
>
> The outcome in one line: **the privacy results were reproduced, but the depression results were at chance, and we found out why.**

---

<!-- keep -->
## Slide 11: Sine-Wave Speech Hides the Speaker  (about 1.5 minutes)

![](script_slides/s11.png)

**What is on it:** a line chart of **EER** (how often the speaker check is wrong) for normal speech and for sine-wave speech with fewer and
fewer whistles. Blue = paper, red = our first pipeline, green = our tuned pipeline.

> This chart answers: **how easily can a computer tell who is speaking?**
> The number is **EER**, the error of the speaker check. **Low EER means the speaker is easy to recognise. High EER means the speaker is hidden.**
>
> On the left, normal speech: EER is only 1 to 3 percent, so the speaker is very easy to recognise.
> As we move right and use fewer whistles, EER goes **up**, so the speaker becomes **harder** to recognise.
>
> Our lines follow the **same pattern as the paper**, so this result is **reproduced**.
> Our first pipeline had somewhat higher numbers, but after tuning, and using the same pitch tool as the paper (called Harvest),
> three whistles give **7.65 percent**, very close to the paper's **8.05 percent**.

---

<!-- keep -->
## Slide 12: Depression Detection  (about 2 minutes, the most important slide)

![](script_slides/s12.png)

**What is on it:** the paper's results next to ours for the three models, on normal speech and on sine-wave speech. Right side: the
verdict and the reason.

> This is the main depression result. The table compares the paper with our reimplementation.
>
> The paper reports only one score, **F1 for the depressed class**. This score has a weakness: a useless model that simply says
> **"everyone is depressed"** already gets about **0.41**. So a model can look good while learning nothing.
>
> That is why we added **UAR**, the average of how well the model finds depressed **and** non-depressed people.
> With UAR, **0.50 means pure guessing**, like tossing a coin.
>
> Our UAR values, in bold, are between **0.42 and 0.56** for **all 18 models**. That is **close to guessing**.
> So the depression result of the paper is **not reproduced**.
>
> **Why?** Each training person gives about 64 pieces of audio, all with the same label. The model finds it easier to **memorise
> the 107 training voices** (it reaches 100 percent accuracy on training data) than to learn depression. When it hears new people in the test,
> that memory is useless, so it guesses.

---

<!-- keep -->
## Slide 13: Are the Words and the Speaker Really Hidden?  (about 2 minutes)

![](script_slides/s13.png)

**What is on it:** two privacy checks that go beyond the paper. Left: can a machine read the words? Right: can a smarter attacker
recognise the speaker?

> Here we tested the paper's privacy claim more strictly.
>
> **Left box, the words.** WER is the percentage of words recognised **wrongly**. 100 percent means nothing was understood.
> On normal speech, Kaldi, the old recogniser the paper used, gets about 21 percent wrong, the same as in the paper.
> On sine-wave speech, Kaldi gets about **98 percent** wrong, so the words look hidden. That matches the paper.
> But when we used a **modern recogniser, Whisper**, it got only **88.5 percent** wrong. It recovers about **one word in ten**.
> So the words are **not completely hidden**.
>
> **Right box, the speaker.** The paper's attacker was trained only on **normal** speech. On sine-wave speech its error is **36 to 48 percent**,
> close to guessing, so the speaker looks hidden.
> But a smarter attacker can simply **train on sine-wave speech itself**. Its error drops to **4.5 to 11 percent**.
> Asked "who is this person, out of 188?", it picks the right person **40 to 71 percent** of the time, while random guessing would be 0.5 percent.
>
> **Conclusion:** sine-wave speech protects privacy **only against attackers who do not adapt**.

---

<!-- keep -->
## Slide 14: Three Pretrained Speech Models  (about 1.5 minutes)

![](script_slides/s14.png)

**What is on it:** our extension (not in the paper). Large pretrained speech models used as feature extractors; the chart shows the test
UAR of each, and the red line is guessing.

> This is our **extension** beyond the paper.
> Today there are large speech models, like **wav2vec 2.0, Whisper and WavLM**, that have already learned from huge amounts of audio.
> We kept each model frozen, passed every 5-second piece through it, chose the best layer on the checking set,
> and trained a simple classifier on top.
>
> The chart shows the result on the test set: wav2vec2 **0.485**, Whisper **0.536**, WavLM **0.543**. The red line at 0.50 is guessing.
> The best setting was **WavLM with a small neural network (MLP)**: **0.55** per piece of audio and **0.57** per person.
> That is **better than the paper's input**, which gets 0.44 in our setup, but it is **still weak**, not yet useful for real screening.

---

<!-- keep -->
## Slide 15: Differences from the Paper and Why  (about 1 minute)

![](script_slides/s15.png)

**What is on it:** every place where our setup differs from the paper, and the reason.

> To be fair to the paper, this slide lists **why our numbers can differ**.
> The authors' speaker model is not public, so we used a similar public one called **Resemblyzer**.
> The paper does not report training settings like learning rate and number of epochs, so we had to choose them.
> The cutting rule is not described, but our count is almost identical.
> Our models learn the speakers rather than depression, which explains the depression results.
> The paper reports only F1, which can look good for a useless model, so we added UAR.
> And in the paper's Table 2 some numbers are **not consistent with each other** (an F1 of 0.82 together with an accuracy of 0.58),
> which suggests a mistake in that table.

---

<!-- keep -->
## Slide 16: Results (Study B)  *(Isha presents)*

![](script_slides/s16.png)

---

<!-- keep -->
## Slide 17: Future Work  (about 1 minute, then close)

![](script_slides/s17.png)

**What is on it:** next steps for Study A (left) and Study B (right).

> For Study A, our results point clearly to what should come next.
> First, use **one combined sample per person** instead of many 5-second pieces, so the model **cannot memorise voices**.
> Second, use **cross-validation over all 189 speakers**, so the result does not depend on one small test group.
> Third, use the **larger E-DAIC dataset**, which also links our work to Study B.
> And fourth, always test privacy with **attackers trained on sine-wave speech**.
>
> *Closing:* "To summarise: we rebuilt the paper completely. The privacy result holds, but only against weak attackers.
> The depression result could not be reproduced, because the models memorise speakers. Modern pretrained models help a little."


---

<!-- keep -->
## Slide 18: Thank You  (about 10 seconds)

![](script_slides/s18.png)

**What is on it:** "Thank You!" and "Questions are welcome".

> Thank you, sir, for your time and guidance. We are happy to take your questions.

*Then stop and wait for questions. Answers to the most likely questions are below.*

---

## Easy glossary (say these meanings if asked)

| Term | Simple meaning |
|---|---|
| **Sine-wave speech** | Speech replaced by 1–3 whistles that follow the main resonances of the mouth; sounds like whistling, not a voice |
| **Formants (F1, F2, F3)** | The main resonances of the mouth and throat; they change as we form different sounds |
| **Speaker embedding (GE2E, d-vector)** | About 256 numbers that describe a voice, like a fingerprint |
| **FVTC** | Features that measure how the formant movements work together over time |
| **DNN / dilated CNN** | Types of neural networks; a dilated CNN looks at longer stretches of time |
| **EER** | Error of a speaker check. Low = speaker easy to recognise, high = speaker hidden, 50 % = guessing |
| **WER** | Percentage of words recognised wrongly. 100 % = nothing understood |
| **F1(D)** | How well the depressed class is found; can look good even for a model that calls everyone depressed |
| **UAR** | Average of how well depressed and non-depressed people are found; 0.50 = guessing |
| **PHQ-8** | A short questionnaire; a score of 10 or more is counted as depressed |
| **Seed** | The random starting point of training; we repeat with 5 seeds to make sure a result is not luck |
| **Pretrained model** | A large model already trained on huge amounts of audio, reused for our task |
| **Memorisation** | The model learns the training voices by heart instead of the real pattern (depression) |

---

## Questions your mentor may ask, with short answers

**1. Why could you not reproduce the depression results?**
Mainly because the models memorise the 107 training speakers (100 % training accuracy, about 64 pieces per person with the same label).
On new people this does not help. Also, the authors' speaker model and training settings are not public.

**2. Maybe your implementation has a bug?**
We checked this carefully: about 2 000 runs were verified by scripts, bugs we found were fixed, and the **privacy** results, which use the
same pipeline, **do match** the paper. That shows the pipeline itself works.

**3. Why do you use UAR instead of F1?**
Because a model that says "everyone is depressed" already gets F1 ≈ 0.41. UAR treats both groups equally, so guessing is always 0.50.

**4. Did you try to remove the speaker information?**
Yes, in a later stage we trained the models to ignore the speaker. The speaker information dropped strongly (a speaker test fell from 0.23
to 0.05), but depression detection still stayed at about 0.50. So there is no hidden depression signal being blocked by the speaker.

**5. What is the difference between the weak and the strong attacker?**
The weak attacker only knows normal voices. The strong attacker also trains on sine-wave speech, so it learns what voices sound like after
the conversion. The paper only tested the weak one.

**6. Why WER above 100 % or Whisper at 88.5 %?**
WER counts wrong, missing **and extra** words, so it can exceed 100 %. 88.5 % means Whisper recovers about one word in ten from sine-wave speech.

**7. Why these three pretrained models?**
They are the most widely used modern speech models and cover different training styles: wav2vec 2.0 and WavLM learn from unlabelled audio,
and Whisper learns from speech recognition. WavLM is also trained to handle noisy, overlapping speech, which may explain why it did best.

**8. Is 0.55 good enough?**
No. It is the best result of the project, but only a little above guessing (0.50). It shows a weak signal, not a usable screening tool.

**9. What would you do with more time?**
Use one sample per person, cross-validation on all 189 speakers, the larger E-DAIC dataset, and always test privacy with stronger attackers.

---

## Last-minute tips

* Practise slides **12 and 13** the most; they carry the main message.
* If you forget a number, say the **meaning**: "close to guessing", "very close to the paper", "the speaker comes back".
* If you do not know an answer, it is fine to say: *"We did not test that, but it would be a good next step."*
