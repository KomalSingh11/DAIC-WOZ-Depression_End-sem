<!-- pagebreak -->

## 16. Privacy analysis: speech vs sine-wave speech [New, except Tables 1 and 4]

This section brings together speaker identifiability (EER), intelligibility (WER) and depression utility for natural
and sine-wave speech. Apart from the reproduced Tables 1 and 4, every experiment here is new.

### 16.1 Linguistic content (WER)

Table 4 is reproduced with the paper's own ASR (§11.3): Kaldi ASpIRE recognises almost nothing from any sine-wave
version. A modern ASR model changes the picture for the multi-formant versions: **Whisper-small** transcribes speech at
11.9 % WER and still recovers part of the content of sine-F1F2F3 (88.5 % WER, with many substitutions rather than
deletions); several utterances are recognised almost word for word. Single-formant versions remain unintelligible
(WER ≈ 99–100 %). The paper's statement that sine-wave speech suppresses speech recognition therefore holds for a 2021
Kaldi system but only partly for a 2023 large-scale model, and the margin will shrink further if an ASR model is trained
on sine-wave speech (the paper's own suggested future work).

### 16.2 Speaker identity (EER)

{{include:results/privacy/tables.md#Speaker identification EER}}

![Matched condition: an attacker who trains on the same representation.](@R/privacy/figures/speaker_matched_EER.png)

![Unmatched condition: an attacker who only has clean speech of the target speakers.](@R/privacy/figures/speaker_unmatched_EER.png)

* **Unmatched attacker** (enrolment on natural speech, probe on sine-wave speech): EER 36–51 % for every embedding and every
  sine-wave version (36–48 % on sine-F1F2F3) — close to chance, as in the paper. Against this threat model, sine-wave speech hides identity.
* **Matched attacker** (enrolment on sine-wave speech): identity is largely *preserved*. With SSL embeddings of
  sine-F1F2F3 the EER is 4.5–11 % and closed-set top-1 identification among 188 speakers is 40–71 % (chance 0.5 %);
  with GE2E 9.5 %. The exception is Parakeet at its depression-selected layer (EER 21.0 %, top-1 17 %), but its
  layer average is again identifying (EER 7.3 %, top-1 53 %). Single-formant speech leaks less but is far from anonymous: on sine-F1 the matched EER is 10–16 % (Parakeet selected layer 26 %, top-1 9 %) and
  top-1 identification 23–38 % (chance 0.5 %), while the unmatched EER is 47–50 %. Across single formants, sine-F2 is the
  hardest to identify for GE2E and most SSL models (e.g. GE2E 36.4 % vs 21.0 % for sine-F1), in line with the F2/F3 swap
  observed in Table 1; two formants (sine-F1F2) give EER 7–15 % (Parakeet 22 %).
* Parakeet (a CTC ASR model) is the least speaker-revealing embedding on speech (EER 12.1 % at its selected layer vs
  0.6–2.9 % for the others), consistent with ASR training discarding speaker information; its layer average is as
  identifying as the SSL models.

### 16.3 Depression information

{{include:results/privacy/tables.md#Depression detection: speech vs sine-F1F2F3}}

![Depression detection with SSL embeddings, speech vs sine-F1F2F3 (TEST segment UAR).](@R/privacy/figures/depression_speech_vs_sine.png)

![Privacy–utility plane: speaker EER (matched) vs depression UAR.](@R/privacy/figures/privacy_utility.png)

With SSL embeddings, the weak depression signal found on natural speech (WavLM 0.54–0.55) is not retained on sine-F1F2F3:
with the classifier chosen on dev, test UAR is 0.47–0.50 for every embedding. One configuration *not* chosen on dev —
Whisper + MLP on sine-F1F2F3 — reaches test UAR 0.556 (participant 0.610); because dev preferred logistic regression
(test 0.488), this number would be a test-set selection and is reported only as an observation. With the main-paper models the opposite tendency appears (sine-F1F2/F1F2F3
d-vector DNN 0.54–0.56 vs speech 0.43), but both effects are of the same size as the run-to-run and dev-to-test variation
and none is far from chance.

### 16.4 Conclusion on privacy

On DAIC-WOZ we can confirm the *privacy* half of the paper's claim only for a restricted threat model — an attacker
with speech-trained recognisers (unmatched EER ≈ 40–48 %, Kaldi WER ≈ 98–100 %). An attacker who adapts to sine-wave
speech recovers speaker identity well (matched EER 4.5–11 % for most embeddings), and a modern ASR recovers part of the words of sine-F1F2F3.
We cannot confirm the *utility* half: no representation, natural or sine-wave, yields a depression detector that is
clearly above chance on the held-out test speakers.

<!-- pagebreak -->

## 17. Comparison with the published results (summary)

| Experiment | Published | This work | Difference | Most likely explanation |
|---|---|---|---|---|
| Segments (Sec. 4) | 13 386 (7255/2548/3583) | 13 364 (6845/2780/3739) | −22 total; per split −6 % / +9 % / +4 % | segmentation rule not fully specified; six readings tested, none matches all splits |
| Table 1 matched EER, speech LR/DNN | 1.29 / 0.97 % | 2.72 / 1.14 % (raw); 0.58 % (standardised LR) | +1.4 / +0.2 pp | different GE2E model; input scaling; EER trial definition |
| Table 1 matched EER, sine-F1F2F3 | 8.05 / 7.61 % | 15.13 / 12.48 % (raw); 9.48 % (std. LR) | +7 / +5 pp (+1.4 pp std.) | as above, plus pYIN instead of Harvest |
| Table 1 unmatched EER | 40.4–49.2 % | 31.6–50.1 % | similar range | – |
| Table 1 ordering | F1F2F3 < F1F2 < F1 < F2 < F3 | F1F2F3 < F1F2 < F1 < F3 < F2 | F2/F3 swapped | synthesis/encoder details |
| Figure 1 | separated speech clusters, cluttered sine | same | qualitative match | – |
| Table 2 speech, DNN / CNN F1(D) | 0.32 / 0.41 | 0.18 / 0.27 | −0.14 / −0.14 | speaker memorisation; unspecified training protocol; GE2E model |
| Table 2 single formants F1(D) | 0.00 | 0.21–0.28 | +0.21–0.28 | our models do not collapse to one class but are equally uninformative (UAR ≈ 0.5) |
| Table 2 sine-F1F2F3 DNN / CNN F1(D) | 0.26 / 0.38 | 0.30 / 0.29 | +0.04 / −0.09 | – |
| Table 3 combined speech / F1F2 / F1F2F3 F1(D) | 0.42 / 0.33 / 0.39 | 0.20 / 0.31 / 0.28 | −0.22 / −0.02 / −0.11 | as Table 2 |
| Table 3 accuracies | 0.70 / 0.63 / 0.67 | 0.51 / 0.63 / 0.64 | −0.19 / 0 / −0.03 | all below the all-control accuracy 0.74 |
| Table 4 WER speech | 20.87 % | 21.09 % | +0.22 pp | turn-level evaluation set; normalisation |
| Table 4 WER sine | 97.66–99.69 % | 98.35–100 % | +0.3–0.9 pp | – |
| Huang Table 2 FMT, dev F1(D) / UAR | 0.46 / 0.656 | 0.44 / 0.50 (test 0.40 / 0.49) | −0.02 / −0.16 | F1(D) inflated by degenerate all-depressed checkpoints; no signal in UAR |
| Huang Table 2 MFCC, dev F1(D) / UAR | 0.40 / 0.633 | 0.34 / 0.52 (test 0.28 / 0.50) | −0.06 / −0.11 | as above |
| Huang Table 1 best-of-grid, dev F1(D) | 0.50–0.70 | 0.52–0.63 (test of same config 0.21–0.48) | similar on dev | best-of-54 on a 35-speaker set; does not transfer to test |
| Table 1 sine-F1F2F3 matched LR EER, Harvest + tuned (§15.1) | 8.05 % | 7.65 % (pYIN tuned 8.46 %) | −0.4 pp | standardisation + validation-tuned C; Harvest voicing |
| Tables 2–3 with dev-tuned lr / class weights (§15.2) | F1(D) 0.00–0.42 | seg F1(D) 0.32–0.40, UAR 0.45–0.51 | F1(D) up, UAR at chance | F1(D) selection favours predicting depressed; 50/180 runs all-depressed |
| Tables 2–3 with speaker-invariant training (§15.4, new) | – | seg UAR: base 0.485, psn 0.496, adv 0.500 | no significant gain | invariance removes below-chance speaker shortcuts, no depression signal appears |

**What is reproduced:** sine-wave synthesis; Table 1 and Figure 1 qualitatively (quantitatively close with standardised
d-vectors); Table 4 quantitatively; the headline dev F1(D) of Huang's Table 2 *as a number*.
**What is not reproduced:** the depression-detection performance of both papers (Tables 2–3 of Dumpala et al.; F1(H),
accuracy and UAR of Huang et al.) and the ordering speech > sine-F1F2F3 > single formants.

## 18. Discussion and error analysis

1. **Speaker memorisation is the dominant failure mode.** With ~64 segments per training participant carrying the same
   label, a network can drive its training loss to zero by recognising 107 voices. All curves show exactly that:
   training accuracy → 1, validation loss rising from the first epoch, validation UAR ≤ 0.5. Inputs with less speaker
   information (sine-wave d-vectors, Parakeet) overfit less. The embedding analysis confirms that speaker structure is
   much stronger than depression structure in every representation. Stage 3 (§15.4) shows the other side: removing speaker
   identity stops the below-chance behaviour but does not reveal a depression signal, so memorisation explains the failures
   below chance, not the absence of above-chance detection.
2. **Below-chance validation and test performance** (UAR 0.38–0.48 for speech d-vectors and fine-tuned WavLM) is not
   noise: it is a systematic shortcut that reverses on new speakers. The gender imbalance (more depressed women in train,
   not in test) is one identified contributor: all models are worse on men, usually below chance.
3. **Small evaluation sets make selection unreliable.** Dev has 35 and test 47 speakers; per-model dev UARs of 0.55–0.58
   repeatedly became 0.48–0.50 on test, and Huang's best-of-grid configurations do not transfer. Results reported on the
   set used for model selection (Huang) are optimistic; F1(D) alone can be maximised by a degenerate classifier.
4. **Segment vs participant level.** Participant aggregation does not rescue weak segment scores; it increases variance
   (one participant = 2.1 pp accuracy).
5. **What remains unexplained.** We cannot determine whether the gap to Dumpala et al. is due to their GE2E model, their
   exact segmentation, an unreported training protocol, or evaluation on a different partition/level; the paper does
   not provide enough detail, and we did not tune towards the published numbers.
