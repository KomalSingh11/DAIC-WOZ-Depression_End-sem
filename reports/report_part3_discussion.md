<!-- pagebreak -->

## 18. Privacy analysis: speech vs sine-wave speech [New, except Tables 1 and 4]

This section brings together speaker identifiability (EER), intelligibility (WER) and depression utility for natural
and sine-wave speech. Apart from the reproduced Tables 1 and 4, every experiment here is new.

### 18.1 Linguistic content (WER)

Table 4 is reproduced with the paper's own ASR (§13.3): Kaldi ASpIRE recognises almost nothing from any sine-wave
version. A modern ASR model changes the picture for the multi-formant versions: **Whisper-small** transcribes speech at
11.9 % WER and still recovers part of the content of sine-F1F2F3 (88.5 % WER, with many substitutions rather than
deletions); several utterances are recognised almost word for word. Single-formant versions remain unintelligible
(WER ≈ 99–100 %). The paper's statement that sine-wave speech suppresses speech recognition therefore holds for a 2021
Kaldi system but only partly for a 2023 large-scale model, and the margin will shrink further if an ASR model is trained
on sine-wave speech (the paper's own suggested future work).

### 18.2 Speaker identity (EER)

{{include:results/privacy/tables.md#Speaker identification EER}}

![Matched condition: an attacker who trains on the same representation.](../results/privacy/figures/speaker_matched_EER.png)

![Unmatched condition: an attacker who only has clean speech of the target speakers.](../results/privacy/figures/speaker_unmatched_EER.png)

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

### 18.3 Depression information

{{include:results/privacy/tables.md#Depression detection: speech vs sine-F1F2F3}}

![Depression detection with SSL embeddings, speech vs sine-F1F2F3 (TEST segment UAR).](../results/privacy/figures/depression_speech_vs_sine.png)

![Privacy–utility plane: speaker EER (matched) vs depression UAR.](../results/privacy/figures/privacy_utility.png)

With SSL embeddings, the weak depression signal found on natural speech (WavLM 0.54–0.55) is not retained on sine-F1F2F3:
with the classifier chosen on dev, test UAR is 0.47–0.50 for every embedding. One configuration *not* chosen on dev —
Whisper + MLP on sine-F1F2F3 — reaches test UAR 0.556 (participant 0.610); because dev preferred logistic regression
(test 0.488), this number would be a test-set selection and is reported only as an observation. With the main-paper models the opposite tendency appears (sine-F1F2/F1F2F3
d-vector DNN 0.54–0.56 vs speech 0.43), but both effects are of the same size as the run-to-run and dev-to-test variation
and none is far from chance.

### 18.4 Conclusion on privacy

On DAIC-WOZ we can confirm the *privacy* half of the paper's claim only for a restricted threat model — an attacker
with speech-trained recognisers (unmatched EER ≈ 40–48 %, Kaldi WER ≈ 98–100 %). An attacker who adapts to sine-wave
speech recovers speaker identity well (matched EER 4.5–11 % for most embeddings), and a modern ASR recovers part of the words of sine-F1F2F3.
We cannot confirm the *utility* half: no representation, natural or sine-wave, yields a depression detector that is
clearly above chance on the held-out test speakers.

<!-- pagebreak -->

## 19. Comparison with the published results (summary)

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
| Table 1 sine-F1F2F3 matched LR EER, Harvest + tuned (§17.1) | 8.05 % | 7.65 % (pYIN tuned 8.46 %) | −0.4 pp | standardisation + validation-tuned C; Harvest voicing |
| Tables 2–3 with dev-tuned lr / class weights (§17.2) | F1(D) 0.00–0.42 | seg F1(D) 0.32–0.40, UAR 0.45–0.51 | F1(D) up, UAR at chance | F1(D) selection favours predicting depressed; 50/180 runs all-depressed |
| Tables 2–3 with speaker-invariant training (§17.4, new) | – | seg UAR: base 0.485, psn 0.496, adv 0.500 | no significant gain | invariance removes below-chance speaker shortcuts, no depression signal appears |

**What is reproduced:** sine-wave synthesis; Table 1 and Figure 1 qualitatively (quantitatively close with standardised
d-vectors); Table 4 quantitatively; the headline dev F1(D) of Huang's Table 2 *as a number*.
**What is not reproduced:** the depression-detection performance of both papers (Tables 2–3 of Dumpala et al.; F1(H),
accuracy and UAR of Huang et al.) and the ordering speech > sine-F1F2F3 > single formants.

## 20. Discussion and error analysis

1. **Speaker memorisation is the dominant failure mode.** With ~64 segments per training participant carrying the same
   label, a network can drive its training loss to zero by recognising 107 voices. All curves show exactly that:
   training accuracy → 1, validation loss rising from the first epoch, validation UAR ≤ 0.5. Inputs with less speaker
   information (sine-wave d-vectors, Parakeet) overfit less. The embedding analysis confirms that speaker structure is
   much stronger than depression structure in every representation. Stage 3 (§17.4) shows the other side: removing speaker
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

## 21. Limitations

* Speaker encoder: Resemblyzer instead of the authors' GE2E model; voicing: pYIN in §13 (Harvest tested in §17: small effect on
  speaker EER, none on depression detection; the Harvest path also fixes a 25 ms pYIN/formant frame offset).
* Stage 2 selection by dev F1(D) (the paper's metric, fixed in advance) favours over-predicting depressed and often selects epoch-1
  checkpoints; re-selection by dev UAR (§17.3) reduces this but checkpoints are still the best-F1(D) epoch. UAR checkpoints with a
  minimum epoch were used only in the Stage 3 search (§17.4, pYIN only, lr {1e-4, 1e-5}, class weights on).
* Segment count differs slightly (13 364 vs 13 386) and the exact rule is unknown.
* WER evaluated on 1500 complete turns rather than the 7255 training segments (reference texts of segments are not exact).
* FVTC-CNN: frame rate, SCF definition, formant tracker, class weights and Eq. 1 normalisation are assumptions; SH2-FS
  (Huang's main corpus) is not available.
* SSL: one checkpoint size per family (base models where available, larger XLS-R/Parakeet); RF omitted for sine-wave
  representations; fine-tuning run for one model and one seed (≈ 1 h per run on the shared GPU).
* "ParaKIt" interpreted as NVIDIA Parakeet — to be confirmed.
* Test set of 47 speakers: participant-level metrics have ±0.13 binomial uncertainty; few seeds for deterministic
  classifiers (LR/SVM: one run).
* Speaker-invariant training (§17.4) was tested with per-speaker normalisation and a gradient-reversal adversary on the last hidden
  layer only (λ ∈ {0.3, 1.0}, no combination of the two); the adversary did not remove speaker information for unseen speakers.

## 22. Conclusion and future work

The sine-wave representation and its effect on speaker identification (Table 1, Figure 1) and on speech recognition
(Table 4) were reproduced; the depression-detection results of the primary paper and of the FVTC-CNN paper were not,
under a protocol that keeps the test speakers strictly unseen. Across 90 logged main-paper runs, 816 FVTC-CNN runs (2 × 120 Table-2 runs, 216 grid, 216 D-sweep, 144 T-sweep) and seven embedding families with four classifiers, the best held-out result is a weak WavLM-based detector
(test UAR 0.55 segment / 0.57 participant). Speaker identity, not depression, dominates every representation, and the
models' main failure is memorising training speakers. Sine-wave speech protects identity and content only against
attackers who do not adapt to it.

A dev-set search over learning rate and class weights and the paper's Harvest voicing (§17) do not change this: test UAR stays at
chance for every representation, and gains in F1(D) come only from labelling more segments depressed; selecting by dev UAR
instead (§17.3) removes part of the degenerate models but leaves test UAR unchanged. Speaker-invariant training (§17.4) —
per-speaker normalisation, which removes speaker identity from the representation (dev speaker probe 0.05 vs 0.23), or an
adversarial speaker loss — lifts the below-chance speech models to chance but no arm detects depression above chance (mean test
UAR 0.485 / 0.496 / 0.500).

Future work: (1) participant-level training with one sample per speaker, and stronger invariance (adversary on several layers,
combined with per-speaker normalisation, or a probe-based objective on held-out speakers); (2) cross-validation over all 189 speakers to reduce selection noise; (3) gender-
balanced or gender-stratified evaluation; (4) ASR and speaker models trained on sine-wave speech to measure privacy
against adaptive attackers; (5) the authors' GE2E model, if available; (6) larger SSL checkpoints
(WavLM-large) and parameter-efficient fine-tuning (adapters/LoRA) with speaker-adversarial regularisation.

## 23. References

1. S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte, S. Oore. Sine-wave speech and privacy-preserving depression detection. Proc. SMM 2021, 11–15. doi:10.21437/SMM.2021-3.
2. Z. Huang, J. Epps, D. Joachim. Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments. Proc. ICASSP 2020, 6549–6553.
3. J. Gratch et al. The Distress Analysis Interview Corpus of human and computer interviews. Proc. LREC 2014.
4. M. Valstar et al. AVEC 2016/2017 depression sub-challenge (DAIC-WOZ partitions).
5. L. Wan, Q. Wang, A. Papir, I. L. Moreno. Generalized end-to-end loss for speaker verification. Proc. ICASSP 2018.
6. J. R. Williamson et al. Vocal biomarkers of depression based on motor incoordination. Proc. AVEC 2013 / 2016.
7. R. E. Remez, P. E. Rubin, D. B. Pisoni, T. D. Carrell. Speech perception without traditional speech cues. Science 212, 1981.
8. A. Baevski, H. Zhou, A. Mohamed, M. Auli. wav2vec 2.0. Proc. NeurIPS 2020.
9. W.-N. Hsu et al. HuBERT: self-supervised speech representation learning by masked prediction of hidden units. IEEE/ACM TASLP 29, 2021.
10. S. Chen et al. WavLM: large-scale self-supervised pre-training for full stack speech processing. IEEE JSTSP 16, 2022.
11. A. Babu et al. XLS-R: self-supervised cross-lingual speech representation learning at scale. Proc. Interspeech 2022.
12. A. Radford et al. Robust speech recognition via large-scale weak supervision (Whisper). Proc. ICML 2023.
13. D. Rekesh et al. Fast Conformer with linearly scalable attention for efficient speech recognition. Proc. ASRU 2023 (Parakeet family).
14. D. Povey et al. The Kaldi speech recognition toolkit. Proc. ASRU 2011; ASpIRE chain model, kaldi-asr.org/models/m1.
15. P. Boersma, D. Weenink. Praat: doing phonetics by computer; Y. Jadoul et al., Parselmouth, J. Phonetics 2018.
16. M. Mauch, S. Dixon. pYIN: a fundamental frequency estimator using probabilistic threshold distributions. Proc. ICASSP 2014.
17. M. Morise. Harvest: a high-performance fundamental frequency estimator from speech signals. Proc. Interspeech 2017.
18. S. Kornblith et al. Similarity of neural network representations revisited (CKA). Proc. ICML 2019.

## Appendix: reproducibility

All code, logs, metrics (JSON) and figures (PNG + PDF) are in the project: `experiments/` (scripts, README with every
assumption), `results/<study>/` (metrics, figures, logs, checkpoints), `ASSUMPTIONS.md` (main-paper deviations),
`PROJECT_HANDOVER.md` (status), `study_guide/` (explanations). Seeds: main paper 42–46; FVTC-CNN 0–29 (grid 7–9);
SSL classifiers 0–4; fine-tuning 0; Stage 1 speaker DNN 5 seeds; Stage 2 search 42–43, final 42–46
(`results/harvest/`, `results/stage2_depression/`, `results/stage2_uar_selection/`; output verification `experiments/stage2/verify_outputs.py`); Stage 3 search 42–43, final 42–46
(`results/stage3_speaker_invariant/`, verification `experiments/stage3/verify_si.py`). This report is generated by `python reports/build_report.py`.
