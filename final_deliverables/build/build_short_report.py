"""Short project report (about 5 pages, simple language): reimplementation, hard work (segmentation rules), paper-vs-ours tables
(paper left, ours right), why results differ, SSL results. Our numbers are computed from the result files (read only); paper numbers
are typed from Dumpala et al. (SMM 2021).

    python final_deliverables/build/build_short_report.py [--project /home/lokesh/DAIC-WOZ-Depression]
    -> final_deliverables/PROJECT_REPORT.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from md2pdf_final import convert  # noqa: E402
from build_study import md_to_html  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
ROOT = Path(ap.parse_args().project)
R = ROOT / "results"
J = lambda p: json.load(open(p))
REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
RL = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3", "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}
f2 = lambda x: f"{x:.2f}"


def tab(header, rows, gap=None):
    """Markdown table; `gap` = column index where an empty spacer column ("‖") separates the paper's and our results."""
    if gap is not None:
        header = header[:gap] + ["‖"] + header[gap:]
        rows = [list(r[:gap]) + [""] + list(r[gap:]) for r in rows]
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


mp = J(R / "main_paper/metrics/summary.json"); t1 = mp["table1"]
wer = J(R / "privacy/metrics_wer.json")
seg = J(ROOT / "data_cache_ruleE/segments.json")
s = lambda r, m, k: f2(mp[r][m]["segment"][k]["mean"])

# ---------------- tables
P1 = {"speech": (1.29, 0.97, None, None), "sine_F1": (15.57, 15.01, 46.26, 46.03), "sine_F2": (21.02, 20.72, 47.09, 46.94),
      "sine_F3": (24.76, 24.29, 49.15, 48.98), "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
d = lambda v: "–" if v is None else f2(v)
T1 = tab(["Input", "Paper: matched LR", "Paper: matched DNN", "Paper: unmatched LR", "Paper: unmatched DNN",
          "Ours: matched LR", "Ours: matched DNN", "Ours: unmatched LR", "Ours: unmatched DNN"],
         [[RL[r], *[d(v) for v in P1[r]], f2(t1[r]["m_lr"]), f2(t1[r]["m_dnn"]),
           "–" if r == "speech" else f2(t1[r]["u_lr"]), "–" if r == "speech" else f2(t1[r]["u_dnn"])] for r in REPS], gap=5)
P2 = {"speech": (.32, .74, .63, .41, .78, .68), "sine_F1": (0, .82, .58, 0, .82, .58), "sine_F2": (0, .82, .58, 0, .82, .58),
      "sine_F3": (0, .82, .58, 0, .82, .58), "sine_F1F2": (.12, .73, .57, .32, .74, .62), "sine_F1F2F3": (.26, .73, .60, .38, .75, .65)}
H2 = ["Input", "Paper: F1(D)", "Paper: F1(C)", "Paper: Acc", "Ours: F1(D)", "Ours: F1(C)", "Ours: Acc", "Ours: UAR"]
T2a = tab(H2, [[RL[r], *[f2(v) for v in P2[r][:3]], s(r, "dnn", "F1_D"), s(r, "dnn", "F1_C"), s(r, "dnn", "Acc"), s(r, "dnn", "UAR")] for r in REPS], gap=4)
T2b = tab(H2, [[RL[r], *[f2(v) for v in P2[r][3:]], s(r, "cnn", "F1_D"), s(r, "cnn", "F1_C"), s(r, "cnn", "Acc"), s(r, "cnn", "UAR")] for r in REPS], gap=4)
P3 = {"speech": (.42, .80, .70), "sine_F1F2": (.33, .75, .63), "sine_F1F2F3": (.39, .77, .67)}
T3 = tab(H2, [[RL[r], *[f2(v) for v in P3[r]], s(r, "combined", "F1_D"), s(r, "combined", "F1_C"), s(r, "combined", "Acc"),
               s(r, "combined", "UAR")] for r in ["speech", "sine_F1F2", "sine_F1F2F3"]], gap=4)
P4 = {"speech": (20.87, 8.38, 2.02, 10.47), "sine_F1": (99.06, 6.59, 0.0, 92.47), "sine_F2": (99.63, 6.62, 0.0, 93.01),
      "sine_F3": (99.69, 6.63, 0.0, 93.06), "sine_F1F2": (98.44, 6.51, 0.0, 91.93), "sine_F1F2F3": (97.66, 6.57, 0.0, 91.08)}
T4 = tab(["Input", "Paper: WER", "Paper: Sub", "Paper: Ins", "Paper: Del", "Ours: WER", "Ours: Sub", "Ours: Ins", "Ours: Del"],
         [[RL[r], *[f2(v) for v in P4[r]], *[f2(wer["kaldi_aspire"][r][k]) for k in ("WER", "Sub", "Ins", "Del")]] for r in REPS], gap=5)

MODELS = [("wav2vec2", "wav2vec 2.0", "Meta, self-supervised"), ("hubert", "HuBERT", "Meta, self-supervised"),
          ("wavlm", "WavLM", "Microsoft, self-supervised"), ("xlsr", "XLS-R", "Meta, self-supervised, 128 languages"),
          ("whisper", "Whisper", "OpenAI, speech recognition"), ("parakeet", "Parakeet", "NVIDIA, speech recognition"),
          ("ge2e", "GE2E d-vector (paper's input)", "speaker embedding, for comparison")]
ssl_rows, cls_rows = [], []
for k, n, typ in MODELS:
    c = J(R / f"ssl/metrics/clf_{k}_speech.json"); cl = c["classifiers"]
    b = max(cl, key=lambda x: cl[x]["summary"]["dev_segment"]["UAR"]["mean"]); sm = cl[b]["summary"]
    ssl_rows.append([n, typ, "–" if k == "ge2e" else str(c.get("best_layer")), b, f"{sm['test_segment']['UAR']['mean']:.3f}",
                     f"{sm['test_segment']['F1_D']['mean']:.2f}", f"{sm['test_segment']['AUC']['mean']:.3f}", f"{sm['test_participant']['UAR']['mean']:.3f}"])
    cls_rows.append([n] + [f"{cl[x]['summary']['test_segment']['UAR']['mean']:.3f}" if x in cl else "–" for x in ("LR", "SVM", "RF", "MLP")])
TS = tab(["Model", "Type", "Best layer", "Classifier", "Test UAR", "Test F1(D)", "Test AUC", "UAR per person"], ssl_rows)
TC = tab(["Model", "LR", "SVM", "RF", "MLP"], cls_rows)
w = J(R / "ssl/metrics/clf_wavlm_speech.json")["classifiers"]["MLP"]["summary"]
segU = [mp[r][m]["segment"]["UAR"]["mean"] for r in REPS for m in ("dnn", "cnn", "combined")]

SEG = tab(["Rule", "How long / short answers are handled", "Train", "Dev", "Test", "Total"], [
    ["Paper", "not fully described", "7255", "2548", "3583", "13 386"],
    ["A", "an answer ≥ 5 s is one segment; short answers joined and cut to 5 s", "5993", "2599", "3316", "11 908"],
    ["B", "long answer kept whole; short answers joined (time span)", "5879", "2483", "3235", "11 597"],
    ["C", "as B, but joined length counted as speech time only", "4993", "2020", "2743", "9 756"],
    ["D", "long answers cut into 5-s pieces, no carry-over", "6265", "2576", "3399", "12 240"],
    ["**E (used)**", "cut into 5-s pieces; leftover carried over", "6845", "2780", "3739",
     f"{seg['n_segments']:,}".replace(",", " ")],
    ["F", "total speech time ÷ 5 s", "9222", "3498", "4790", "17 510"]])

md = f"""<!-- title: Privacy-Preserving Depression Detection from Speech — Project Report -->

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

{SEG}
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

{T1}
**Reproduced.** Same pattern as the paper: speech is easy to identify, sine-wave speech much less, and the unmatched attacker is close
to guessing (50 %). Our matched values are higher because we had to use a different speaker model (Section 5).

**Table 2a — Depression detection with the speaker embedding + DNN ("Spk-Emb").** UAR: 0.50 = guessing.

{T2a}
**Table 2b — Depression detection with FVTC-Formants + dilated CNN.**

{T2b}
**Table 3 — Depression detection with the combined network.**

{T3}
**Not reproduced.** Our depression models are at guessing level (UAR {min(segU):.2f}–{max(segU):.2f}). On normal speech our F1(D) is
much lower than the paper's (combined 0.20 vs 0.42), and we do not get the paper's 0.00 for single formants.

**Table 4 — Speech recognition with Kaldi ASpIRE (%).** Higher WER = fewer words understood.

{T4}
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

{TS}
**Table 6 — Test UAR of every model with every classifier.**

{TC}
**What we found.** **WavLM is the best model**: with an MLP classifier it reaches UAR {w['test_segment']['UAR']['mean']:.3f} per segment and
{w['test_participant']['UAR']['mean']:.3f} per person — better than all the paper's models, but only a little above guessing. The paper's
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
"""

out = HERE / "PROJECT_REPORT.md"
out.write_text(md)
convert(out, HERE.parent / "PROJECT_REPORT.pdf", "Privacy-preserving depression detection from speech — project report")

# editable Word version (LibreOffice converts an HTML rendering of the same text)
import shutil, subprocess, tempfile  # noqa: E401,E402
with tempfile.TemporaryDirectory(dir=HERE) as td:
    h = Path(td) / "PROJECT_REPORT.html"
    h.write_text(md_to_html(md, "Privacy-preserving depression detection from speech — project report"))
    subprocess.run(["soffice", "--headless", "--convert-to", "docx:MS Word 2007 XML", "--outdir", td, str(h)], check=True,
                   capture_output=True, timeout=600)
    shutil.copy(Path(td) / "PROJECT_REPORT.docx", HERE.parent / "PROJECT_REPORT.docx")
print("wrote", HERE.parent / "PROJECT_REPORT.docx")
