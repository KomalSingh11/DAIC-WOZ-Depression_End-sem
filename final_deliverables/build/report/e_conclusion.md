6. **Unsuccessful experiments and what they taught.** Several experiments did not produce the result they were designed for;
   each is reported in full and each changed the next step:
   * *Literal FVTC (uncentred Eq. 1)* — no model learned from it (§8.3) → centred correlation adopted and documented.
   * *Tables 2–3 with a fixed protocol* — at or below chance (§11.2) → hypothesis: unspecified training protocol.
   * *Development-set search (Stage 2)* — F1(D) rose but only through degenerate all-depressed models (§15.2) → metric problem
     identified; *UAR re-selection (Stage 2b)* removed part of the degenerate models but not the chance-level UAR (§15.3).
   * *Harvest voicing* — changed speaker EER slightly, depression detection not at all (§15.1–15.2).
   * *Fusion and fine-tuning* — no gain over the best single frozen model; fine-tuning memorised the speakers within one epoch (§13–14).
   * *Adversarial speaker loss* — suppressed the 106 training speakers but not new speakers (§15.4); *per-speaker normalisation*
     removed identity but revealed no depression signal (§15.4).
   Taken together these negative results are informative: they rule out the most plausible "easy" explanations (training
   protocol, selection metric, voicing algorithm, front-end model, speaker shortcut) for the gap to the published numbers.

## 19. Contributions

What is ours, as distinct from the two papers:

1. **A complete, documented re-implementation** of the base paper on DAIC-WOZ — segmentation (six readings evaluated),
   sine-wave synthesis with pYIN and Harvest voicing, d-vectors, segment FVTC, three depression networks, speaker ID, Kaldi ASR —
   with every unspecified detail written down (`ASSUMPTIONS.md`).
2. **An independent reproduction verdict.** Tables 1, 4 and Figure 1 reproduced; Tables 2–3 not reproduced under a leakage-free
   protocol, with the internal inconsistency in the paper's Table 2 identified.
3. **A test-set validation of the FVTC-CNN** showing that its published development-set F1(D) is matched by degenerate
   all-depressed models, and that UAR is at chance on development and test.
4. **The first comparison of six SSL/ASR front ends** on speech and sine-wave speech for this task, with layer probes, geometry,
   gender-confound analysis, fusion and fine-tuning.
5. **A stronger privacy evaluation:** matched (adaptive) speaker attackers with seven embeddings and a modern ASR (Whisper), showing
   that sine-wave speech protects identity and content only against non-adaptive attackers.
6. **A diagnosis of the failure** through four follow-up stages, ending with speaker-invariant training and speaker probes:
   speaker memorisation explains below-chance behaviour, but removing it does not uncover a transferable depression signal.
7. **Reproducibility infrastructure:** per-epoch histories for every network, independent output verifiers, an automated check of
   every hand-written number (`reports/verify_claims.py`), and immutable result directories.

## 20. Limitations

* Speaker encoder: Resemblyzer instead of the authors' GE2E model (not available); voicing: pYIN in §11 (Harvest tested in §15:
  small effect on speaker EER, none on depression detection; the Harvest path also fixes a 25 ms pYIN / formant frame offset).
* Segment count differs slightly (13 364 vs 13 386) and the exact segmentation rule is unknown.
* Stage 2 selection by dev F1(D) (the paper's metric, fixed in advance) favours over-predicting depressed and often selects epoch-1
  checkpoints; re-selection by dev UAR (§15.3) reduces this but checkpoints are still the best-F1(D) epoch. UAR checkpoints with a
  minimum epoch were used only in Stage 3 (pYIN only, lr {1e-4, 1e-5}, class weights on).
* WER evaluated on 1500 complete training turns rather than the 7255 training segments (segment reference texts are not exact).
* FVTC-CNN: frame rate, SCF definition, formant tracker, class weights and Eq. 1 normalisation are assumptions; SH2-FS (Huang's main
  corpus) is not available.
* SSL: one checkpoint size per family; RF omitted for sine-wave representations; fine-tuning for one model and one seed.
* "ParaKIt" in the task description was interpreted as NVIDIA Parakeet — to be confirmed.
* One official split: dev 35 / test 47 participants (12 / 14 depressed). Participant-level metrics have about ±0.13 binomial
  uncertainty; dev-to-test transfer of selections is poor. Cross-validation over all speakers was not run.
* Stage 3: per-speaker normalisation is transductive (needs several segments of each test speaker) and removes everything that is
  constant within a speaker; the adversary acts on the last hidden layer only, with one size and λ ∈ {0.3, 1.0}, and has no
  no-reversal reference; psn + adv combined was not run; the speaker probe is linear and uses dev speakers only.
* The privacy analysis does not include an ASR model trained on sine-wave speech (an adaptive ASR attacker).

## 21. Conclusion and future work

The sine-wave representation and its effect on speaker identification (Table 1, Figure 1) and on speech recognition (Table 4)
were reproduced; the depression-detection results of the base paper and of the FVTC-CNN paper were not, under a protocol that
keeps the test speakers strictly unseen. Across 90 logged base-paper runs, 816 FVTC-CNN runs (2 × 120 Table-2 runs, 216 grid,
216 D-sweep, 144 T-sweep) and seven embedding families with four classifiers, the best held-out result is a weak WavLM-based
detector (test UAR 0.55 segment / 0.57 participant). Speaker identity, not depression, dominates every representation.
Sine-wave speech protects identity and content only against attackers who do not adapt to it.

A dev-set search over learning rate and class weights and the paper's Harvest voicing (§15) do not change this: test UAR stays at
chance for every representation, and gains in F1(D) come only from labelling more segments depressed; selecting by dev UAR
(§15.3) removes part of the degenerate models but leaves test UAR unchanged. Speaker-invariant training (§15.4) — per-speaker
normalisation, which removes speaker identity from the representation (dev speaker probe 0.05 vs 0.23), or an adversarial speaker
loss — lifts the below-chance speech models to chance, but no arm detects depression above chance (mean test UAR 0.485 / 0.496 /
0.500). The answer to the problem statement is therefore negative on DAIC-WOZ: with these features and models, sine-wave speech
does not provide a privacy-preserving depression detector that transfers to unseen speakers, and neither does natural speech.

**Future work (proposed, not implemented).** (1) Participant-level training with one sample per speaker, and stronger invariance
(adversary on several layers, combined with per-speaker normalisation, or a probe-based objective on held-out speakers);
(2) cross-validation over all 189 speakers to reduce selection noise; (3) gender-balanced or gender-stratified evaluation;
(4) ASR and speaker models trained on sine-wave speech to measure privacy against adaptive attackers; (5) the authors' GE2E model
and exact segmentation, if available; (6) larger SSL checkpoints (WavLM-large) and parameter-efficient fine-tuning
(adapters / LoRA) with speaker-adversarial regularisation; (7) other corpora with more speakers per class.

## 22. References

1. S. H. Dumpala, R. Uher, S. Matwin, M. Kiefte, S. Oore. Sine-wave speech and privacy-preserving depression detection. Proc. SMM 2021, 11–15. doi:10.21437/SMM.2021-3. **[base paper]**
2. Z. Huang, J. Epps, D. Joachim. Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments. Proc. IEEE ICASSP 2020, 6549–6553. **[supporting paper]**
3. J. Gratch et al. The Distress Analysis Interview Corpus of human and computer interviews. Proc. LREC 2014.
4. D. DeVault et al. SimSensei Kiosk: a virtual human interviewer for healthcare decision support. Proc. AAMAS 2014.
5. M. Valstar et al. AVEC 2016: depression, mood, and emotion recognition workshop and challenge. Proc. AVEC 2016 (ACM MM).
6. F. Ringeval et al. AVEC 2017: real-life depression, and affect recognition workshop and challenge. Proc. AVEC 2017 (ACM MM).
7. K. Kroenke et al. The PHQ-8 as a measure of current depression in the general population. J. Affective Disorders 114, 2009.
8. World Health Organization. Depression and other common mental disorders: global health estimates. 2017.
9. N. Cummins, S. Scherer, J. Krajewski, S. Schnieder, J. Epps, T. F. Quatieri. A review of depression and suicide risk assessment using speech analysis. Speech Communication 71, 2015.
10. D. M. Low, K. H. Bentley, S. S. Ghosh. Automated assessment of psychiatric disorders using speech: a systematic review. Laryngoscope Investigative Otolaryngology 5(1), 2020.
11. J. R. Williamson et al. Vocal biomarkers of depression based on motor incoordination. Proc. AVEC 2013; J. R. Williamson et al. Detecting depression using vocal, facial and semantic communication cues. Proc. AVEC 2016.
12. X. Ma, H. Yang, Q. Chen, D. Huang, Y. Wang. DepAudioNet: an efficient deep model for audio based depression classification. Proc. AVEC 2016.
13. T. Al Hanai, M. Ghassemi, J. Glass. Detecting depression with audio/text sequence modeling of interviews. Proc. Interspeech 2018.
14. W. Wu, C. Zhang, P. C. Woodland. Self-supervised representations in speech-based depression detection. Proc. IEEE ICASSP 2023.
15. V. Ravi, J. Wang, J. Flint, A. Alwan. A step towards preserving speakers' identity while detecting depression via speaker disentanglement. Proc. Interspeech 2022.
16. A. Nautsch et al. Preserving privacy in speaker and speech characterisation. Computer Speech & Language 58, 2019.
17. N. Tomashenko et al. Introducing the VoicePrivacy initiative. Proc. Interspeech 2020.
18. R. E. Remez, P. E. Rubin, D. B. Pisoni, T. D. Carrell. Speech perception without traditional speech cues. Science 212, 1981.
19. L. Wan, Q. Wang, A. Papir, I. L. Moreno. Generalized end-to-end loss for speaker verification. Proc. IEEE ICASSP 2018.
20. Y. Ganin, V. Lempitsky. Unsupervised domain adaptation by backpropagation. Proc. ICML 2015.
21. A. Baevski, H. Zhou, A. Mohamed, M. Auli. wav2vec 2.0: a framework for self-supervised learning of speech representations. Proc. NeurIPS 2020.
22. W.-N. Hsu et al. HuBERT: self-supervised speech representation learning by masked prediction of hidden units. IEEE/ACM TASLP 29, 2021.
23. S. Chen et al. WavLM: large-scale self-supervised pre-training for full stack speech processing. IEEE JSTSP 16, 2022.
24. A. Babu et al. XLS-R: self-supervised cross-lingual speech representation learning at scale. Proc. Interspeech 2022.
25. A. Radford et al. Robust speech recognition via large-scale weak supervision (Whisper). Proc. ICML 2023.
26. D. Rekesh et al. Fast Conformer with linearly scalable attention for efficient speech recognition. Proc. IEEE ASRU 2023 (Parakeet family).
27. S.-w. Yang et al. SUPERB: Speech processing Universal PERformance Benchmark. Proc. Interspeech 2021.
28. D. Povey et al. The Kaldi speech recognition toolkit. Proc. IEEE ASRU 2011; ASpIRE chain model, kaldi-asr.org/models/m1.
29. P. Boersma, D. Weenink. Praat: doing phonetics by computer; Y. Jadoul, B. Thompson, B. de Boer. Introducing Parselmouth: a Python interface to Praat. J. Phonetics 71, 2018.
30. M. Mauch, S. Dixon. pYIN: a fundamental frequency estimator using probabilistic threshold distributions. Proc. IEEE ICASSP 2014.
31. M. Morise. Harvest: a high-performance fundamental frequency estimator from speech signals. Proc. Interspeech 2017.
32. S. Kornblith, M. Norouzi, H. Lee, G. Hinton. Similarity of neural network representations revisited. Proc. ICML 2019.

<!-- pagebreak -->

## Appendix A. Reproducibility

All code, logs, metrics (JSON) and figures (PNG + PDF) are in the project: `experiments/` (scripts; `experiments/README.md` lists
every assumption), `results/<study>/` (metrics, figures, logs, checkpoints), `ASSUMPTIONS.md` (base-paper deviations),
`PROJECT_HANDOVER.md` (status and history). Seeds: base paper 42–46; FVTC-CNN 0–29 (grid 7–9); SSL classifiers 0–4; fine-tuning 0;
Stage 1 speaker DNN 5 seeds; Stage 2 / 2b / 3 search 42–43, final 42–46. Run counts: 90 base-paper runs, 816 FVTC-CNN runs,
Stage 2 432 + 108, Stage 2b 66 newly trained (+ 44 reused checkpoints tested once, 70 copied), Stage 3 288 + 162.
This report is generated by `python final_deliverables/build/build_report.py` from the sources in
`final_deliverables/build/report/`; all tables marked as included are inserted from the result files at build time.

## Appendix B. Verification record (final pass, 2026-11-27)

| Check | Scope | Result |
|---|---|---|
| `experiments/stage2/verify_outputs.py --phase final` | 540 Stage 2 run files (432 search + 108 final), metrics recomputed from predictions, labels vs official files | 0 errors, 0 warnings |
| `experiments/stage2/verify_reselect.py` | 180 Stage 2b final runs (66 trained, 44 test-evaluated, 70 copied) | 0 errors, 0 warnings |
| `experiments/stage3/verify_si.py` | 450 Stage 3 run files (288 search, 270 final, 162 new) | 0 errors, 0 warnings |
| `experiments/stage3/check_equivalence.py` (pre-run) | new trainer ≡ Stage 2 trainer when adversary off; GRL gradient; psn statistics | all passed |
| `reports/verify_claims.py` | every hand-written number in the earlier report and slides (incl. 23 Stage 3 checks) | 100 OK, 0 FAIL |
| `final_deliverables/build/verify_final_claims.py` | every hand-written number in these final deliverables not covered above, label counts, and that all three deliverables open | 43 OK, 0 FAIL |

The verifiers rewrite their own verification JSON files; after the final pass these were byte-identical to the previous versions.
