# Project handover — DAIC-WOZ sine-wave speech, FVTC-CNN and SSL embeddings

Audit date: 2026-11-25 (Claude Code takeover from the earlier Cursor sessions).
This file records what existed at takeover, what was added afterwards, and what is still pending.
Detailed reproduction assumptions for the primary paper remain in [ASSUMPTIONS.md](ASSUMPTIONS.md).

## 1. Papers

| | Primary | Supporting |
|---|---|---|
| Paper | Dumpala et al., *Sine-Wave Speech and Privacy-Preserving Depression Detection*, SMM 2021 | Huang, Epps & Joachim, *Exploiting Vocal Tract Coordination Using Dilated CNNs for Depression Detection in Naturalistic Environments*, ICASSP 2020 |
| File | `2021_ISCA_SMM_Sine-Wave_Speech_and_Privacy-Preserving_Depression_Detection.pdf.pdf` | `Exploiting_Vocal_Tract_Coordination_..._Environments.pdf` |
| Data | DAIC-WOZ, AVEC splits 107/35/47, PHQ-8 >= 10 | SH2-FS (not available) + DAIC-WOZ train/dev only |
| Unit | 5-s segments (13386 = 7255/2548/3583) | whole interview file (one matrix per participant) |

### 1.1 Primary paper: method summary (everything the paper specifies)

Sine-wave speech (Sec. 3): 16 kHz; STFT 1024-pt, 50 ms frame, 12.5 ms shift; F1–F3 via Praat LPC (50 ms / 12.5 ms);
formant amplitude = magnitude spectrogram at formant frequency; voiced/unvoiced from Harvest F0 with thresholding of rapid
F0 changes; formants zero in unvoiced frames; continuous-phase sinusoids; sine-F1F2F3 = sum; multiply by loudness contour.

Experiments and published numbers:

* **Table 1** speaker classification EER (%), GE2E d-vectors (256-D, trained on LibriSpeech+VoxCeleb1/2),
  189 speakers, 25 train / 15 test random non-overlapping segments per speaker, logistic regression and DNN 128-64-128 ReLU.
  Matched LR/DNN: speech 1.29/0.97, F1 15.57/15.01, F2 21.02/20.72, F3 24.76/24.29, F1F2 12.42/11.98, F1F2F3 8.05/7.61.
  Unmatched (train speech, test sine): F1 46.26/46.03, F2 47.09/46.94, F3 49.15/48.98, F1F2 43.25/43.09, F1F2F3 40.38/40.15.
* **Figure 1** t-SNE of speaker embeddings, speech vs sine-F1F2F3.
* **Table 2** depression, F1(D)/F1(C)/Acc. Spk-Emb DNN (3x128 ReLU): speech .32/.74/.63, F1–F3 .00/.82/.58, F1F2 .12/.73/.57, F1F2F3 .26/.73/.60.
  FVTC-Formants dilated CNN: speech .41/.78/.68, F1–F3 .00/.82/.58, F1F2 .32/.74/.62, F1F2F3 .38/.75/.65.
* **Table 3** combined network (DNN branch 128 + CNN branch → concat → 2-unit softmax): speech .42/.80/.70, F1F2 .33/.75/.63, F1F2F3 .39/.77/.67.
* **Table 4** Kaldi ASpIRE chain ASR on the 7255 training segments, WER/Sub/Ins/Del (%): speech 20.87/8.38/2.02/10.47,
  F1 99.06/6.59/0/92.47, F2 99.63/6.62/0/93.01, F3 99.69/6.63/0/93.06, F1F2 98.44/6.51/0/91.93, F1F2F3 97.66/6.57/0/91.08.

**Not specified by the paper:** optimiser, learning rate, epochs, batch size, early stopping, class weights, model selection,
whether metrics are segment- or participant-level, LR regularisation, EER computation, exact segmentation algorithm.

### 1.2 Supporting paper: method summary

* Eq. 1 normalised delayed correlation r^d_ij = Σ x_i[t] x_j[t+d] / sqrt(r^0_ii r^0_jj); Eq. 4 R_ij = [r^0..r^D];
  Eq. 5 stack all K² streams → (K², D+1); Eq. 6–7 per-stream dilated filters summed across streams.
* Features: 3 formants (FMT), 13 spectral centroid frequencies (SCF), 16 MFCC, 16 delta-MFCC; transcription-based VAD on DAIC-WOZ.
* CNN (Fig. 2): 4 parallel convs, 15x1, dilation 1/3/7/15, 32 filters → concat 128 → BN, LeakyReLU, MaxPool →
  Conv_5 3x1 s2 → BN, LeakyReLU, Dropout → Conv_6 3x1 s2 valid → BN, LeakyReLU → flatten 384 → FC 32 → FC 32 (ReLU, l2 0.01) → 2.
* Adam; seed 7; batch 107 on DAIC-WOZ (= whole train set); up to 200 epochs, early stopping on F1(D), patience 50; class weights "empirically set".
  Grid lr {1e-3,3e-4,1e-4,3e-5,1e-5,1e-6} × dropout {0.2,0.3,0.4}, 3 runs, best F1(D). D-sweep: lr 3e-5 (DAIC), dropout 0.4, D=20..100, 6 runs.
  Trained on train, **tested on dev** (35 speakers; chance F1(D) 0.286).
* Published DAIC-WOZ: Table 1 (best of grid) F1(D)/Acc FMT .615/85.7, SCF .500/82.9, MFCC .700/82.9, dMFCC .588/80.0.
  Table 2 (mean of 30 runs) F1(D)/F1(H)/Acc/UAR FMT .46/.82/73.5/.656, SCF .42/.78/69.6/.646, MFCC .40/.84/74.8/.633, dMFCC .37/.77/75.2/.595.

## 2. State at takeover (what was already done)

| Item | Status | Where |
|---|---|---|
| DAIC-WOZ loader (read-only zips → cache) | done | `src/data/loader.py` |
| Segmentation rule A (11908 segs) | done, superseded | `src/data/segments_rule1.py`, `data_cache/`, `outputs/` |
| Segmentation rule E (13364 segs, closest to paper's 13386) | done, **current** (uncommitted in `src/data/segments.py`) | `data_cache_ruleE/`, `outputs_ruleE/` |
| Sine-wave synthesis (Praat Burg + pyin) | done | `src/audio/` |
| Resemblyzer GE2E embeddings, FVTC (9x101), formants per segment, 6 reps | done (≈17 h extraction) | `data_cache_ruleE/features/{pid}_{seg}_{rep}.npz` |
| Table 1 speaker EER (LR, DNN) | done, qualitative match | `outputs_ruleE/metrics/speaker_results.json` |
| Extra classifiers for speaker/depression (SVM, kNN, RF, HGB…) | done | `scripts/compare_classifiers.py`, `outputs_ruleE/extension/` |
| Tables 2–3 depression (DNN, CNN, combined; 3 seeds) | done, **not reproduced** (≈ chance) | `outputs_ruleE/metrics/depression_seeds_ruleE.json` |
| Training histories | train loss/acc and val F1 printed to logs only; **no val loss, no train F1, no LR, not saved** | `src/train/engine.py` |
| Table 4 ASR / WER | **missing** | – |
| Figure 1 t-SNE | **missing** | – |
| FVTC-CNN as in Huang (per file, 4 feature sets, D sweep) | **missing** (only per-segment formant FVTC) | – |
| SSL embeddings, comparison, fusion, privacy | **missing** | – |
| Report, slides, study guide | **missing** | – |

Known issues found in the audit:
* `src/features/fvtc.py` (literal variant) normalises the delayed product sum over *valid* frames by the energy of the *full*
  tracks; `scripts/diagnose_fvtc.py:centered_fvtc` is the variant actually used in the latest runs. Both are kept.
* `src/train/engine.py` early-stops on dev macro-F1 (deviation from Huang's F1(D), documented in ASSUMPTIONS §8).
* Sine-wave waveforms were never saved; experiments that need audio (SSL, ASR) regenerate them deterministically.
* Stray files: `outputs/metrics/pilot_vad_ratio_stdout.tx` (byte-identical typo duplicate of the `.txt`) — deleted in the approved cleanup (§6).

## 3. Roadmap and progress after takeover

New work lives in new directories; nothing pre-existing is modified or overwritten.

```
experiments/            scripts for new experiments (one sub-folder per study)
  common/               shared code: splits, audio access, logged trainer, metrics, plotting
  main_paper/           Tables 1–4 + Fig. 1 re-runs with full logging (GPU)
  fvtc_cnn/             Huang FVTC-CNN validation (per-file, 4 feature sets, D sweep)
  ssl/                  SSL embedding extraction + analysis + classifiers
  fusion/               SSL embedding fusion
  privacy/              SSL on sine-wave speech, speaker EER, WER
results/<study>/        metrics/ figures/ logs/ checkpoints/ for each study
reports/                final report (PDF) and presentation (PPTX)
study_guide/            study guide (Markdown + PDF)
```

Progress is tracked in §4–5 below.

## 4. Progress log

* 2026-11-25 — Phase 1–2 audit complete; this file and CLAUDE.md written; dependencies added: transformers 5.20, umap-learn, jiwer,
  python-pptx, reportlab, seaborn.
* 2026-11-25 — Phases 3–8 executed (details: `experiments/README.md`, results: `results/`, deliverables: `reports/`, `study_guide/`).

## 5. Status after this session

| Item | Status | Where |
|---|---|---|
| Segment waveforms (speech + 5 sine) regenerated, verified (cosine 1.000 vs cached d-vectors) | done (12 GB) | `data_cache_ruleE_audio/` |
| Tables 2–3 re-run, 5 seeds, full curves | done — not reproduced (UAR 0.42–0.58) | `results/main_paper/` |
| Table 1 / Figure 1 | Table 1 from pre-takeover run + standardised-LR variant; Fig. 1 reproduced | `results/main_paper/figures/` |
| Table 4 (Kaldi ASpIRE via Vosk) + Whisper | done — reproduced (21.1 % vs 20.9 %) | `results/privacy/` |
| FVTC-CNN (Huang): Table 1 grid, Table 2 (30 runs), D-sweep, T-sweep, UAR-selection variant | done — dev F1(D) matches, UAR at chance | `results/fvtc_cnn/` |
| SSL extraction (6 models × speech) | done | `results/ssl/embeddings/` (gitignored) |
| SSL classification LR/SVM/RF/MLP, layer probe, aggregation | done — best WavLM+MLP test UAR 0.55 | `results/ssl/` |
| Embedding analysis (PCA/t-SNE/UMAP, cosine, CKA, silhouette) | done | `results/ssl/figures/embedding_analysis/` |
| Gender confound analysis | done | `results/ssl/metrics/gender_check.json` |
| Fusion (pairwise, all-model, decision-level) | done — no gain | `results/fusion/` |
| WavLM fine-tuning | done, 1 seed — worse than frozen (0.44) | `results/ssl/finetune/` |
| Privacy: SSL speaker EER (7 embeddings × 6 representations, matched + unmatched); SSL depression on sine-F1F2F3 | done | `results/privacy/` |
| Report (PDF), slides (PPTX, 28), study guide (MD + PDF) | done | `reports/`, `study_guide/` |
| Paper-vs-reproduction comparison (237 metric rows, A/B/C comparability, 7 figures) | done | `reports/PAPER_VS_REPRODUCTION_COMPARISON.{md,pdf,csv}`, `experiments/comparison/paper_vs_repro.py`, `results/paper_comparison/figures/` |

### Bugs found and fixed during this session
* Parakeet embeddings overflow fp16 (activations ≈ 5·10⁴) → re-extracted in fp32 (the invalid file was kept as `*.bak`, then deleted in the approved cleanup, §6).
* Whisper extraction OOM (stacking 13 layers × 1500 frames) → per-layer pooling.
* Two queued shell wrappers used `pgrep -f` that matched themselves → never fired; replaced by file/log-based waits.
* WavLM fine-tuning OOM next to 6 trainers → gradient checkpointing + 2 × 8 gradient accumulation.

### Open points / next steps
* Confirm with the mentor that "ParaKIt" = NVIDIA Parakeet.
* More fine-tuning seeds / other models; speaker-adversarial training; cross-validation over all 189 speakers.
* Optional: SSL depression classification on sine-F1, F2, F3, F1F2 (embeddings extracted and verified; classification not run —
  sine-F1F2F3 already shows the signal is lost, and the user asked not to launch unnecessary experiments).
* Verification: `python reports/verify_claims.py` (44/44 hand-written numbers match the result files);
  failed-command audit in `reports/FAILED_COMMANDS_AUDIT.md`.

## 6. Cleanup (2026-11-25, approved by the user: Tier A items A1–A7 only)

Deleted (details and reasons: `reports/CLEANUP_PROPOSAL.md`): the Vosk download archive (unzipped model kept), the invalid
fp16 Parakeet embeddings (`speech_fp16_overflow_INVALID.npz.bak`), six `nohup_*.out` stdout copies of the main-paper logs, the empty
`classify_batch2.out`, `models_external/download.log`, the `pilot_vad_ratio_stdout.tx` duplicate and 13 `__pycache__` folders.
Recovered 2 850 414 592 B (≈ 2.85 GB). Tier B caches (ASR audio, centered FVTC cache) and everything else were kept.

## 7. Stage 1 — Harvest voicing + validation-tuned speaker ID (2026-11-26)

Requested by the user (steps 2–3 of the "closer to the paper" plan; no tuning on test, no targeting of paper values). Results:
`results/harvest/STAGE1_RESULTS.md`; code and protocol: `experiments/README.md` §6. All original baselines are unchanged.
Found: the original pYIN voicing is misaligned with the formant frames by 25 ms (librosa center=True vs Praat frame centres);
the Harvest path is aligned, so Harvest-vs-pYIN differences include this fix. Stage 2 was then approved and run (§8).

## 8. Stage 2 — depression detection with a dev-set search, pYIN vs Harvest (2026-11-26)

Approved by the user; finishing steps run automatically with the constraints: no experiments beyond the scheduled runs, verify before
reporting, no fabricated or omitted results, baselines preserved. Code: `experiments/stage2/` (`make_formants_harvest.py`,
`run_search.py`, `run_all.sh`, `summarize.py`, `verify_outputs.py`); protocol: `experiments/README.md` §7.
Outputs: `results/stage2_depression/` — `STAGE2_RESULTS.md` (generated tables), `STAGE2_INTERPRETATION.md` (findings, limitations,
deviations), `verification_*.json`, `figures/`, `runs/`, `final/`, `logs/`.

* 432 search runs + 108 final runs (180 test evaluations); all 540 run files pass independent verification (0 errors);
  all 601 earlier result files are byte-identical to `backups/2026-11-25_pre_harvest/`. `reports/verify_claims.py`: 65/65.
* Result: still at chance (cell-mean test segment UAR 0.449–0.512). Selection by dev F1(D) (fixed in advance, the paper's metric)
  picked class-weighted, mostly lr 1e-5 configs that over-predict "depressed"; 50/180 final runs label every test segment depressed.
  Harvest vs pYIN: no difference (mean Δ seg UAR −0.001).
* Verifier notes: saved probabilities are rounded to 5 decimals, so a few segments at p = 0.5 ± 5e-6 are undetermined — the verifier
  brute-forces those (stored metrics are reproduced exactly); trainer tie rule = equal dev F1(D) → lower val loss.
* Next steps (not run): re-select existing search runs by dev UAR/macro-F1 + minimum-epoch checkpoint rule; speaker-invariant
  training; cross-validation over all speakers. Pending from earlier: confirm "ParaKIt" = Parakeet with the mentor.
* Deliverables updated 2026-11-26 (verified numbers only): `reports/REPORT.pdf` (new §17; discussion renumbered §18–23),
  `reports/PRESENTATION.pptx` (30 slides; new slides 25–26, scorecard rows), `reports/PAPER_VS_REPRODUCTION_COMPARISON.{md,pdf}`
  (new generated §9; §1–8 and the CSV unchanged). Previous versions: `reports/archive/pre_stage2_2026-11-26/`.
  Note: `experiments/comparison/paper_vs_repro.py` re-writes `results/paper_comparison/figures/*.pdf` (only the PDF timestamp
  changes); the originals were restored from the backup so earlier results stay byte-identical.

## 9. Stage 2b — re-selection of the Stage 2 search by dev UAR (2026-11-26)

Approved by the user ("go ahead with re-selection by dev UAR"). Code: `experiments/stage2/run_reselect_uar.py`,
`verify_reselect.py`, `summarize_uar.py`. Outputs: `results/stage2_uar_selection/` (`STAGE2B_RESULTS.md`,
`STAGE2B_INTERPRETATION.md`, `key_facts.json`, `verification.json`, `figures/`, `runs/`, `final/`, `logs/`).
* Search runs reused (checkpoint still = best dev F1(D) epoch); 22/36 cells changed; 66 runs trained, 44 reused checkpoints
  tested once, 70 copied. Verification 0 errors; `results/stage2_depression/` byte-identical (2 346 files checked).
* Result: fewer degenerate models (all-depressed runs 50 → 32 of 180) but the same test UAR (mean Δ −0.000; cells 0.449–0.522).
* `reports/verify_claims.py`: 77/77. Deliverables: report §17.3, slide "Follow-up 3". Archives: `reports/archive/pre_stage2_2026-11-26/`
  (rebuilt from the backup sources after an accidental overwrite of the archived copies — content identical, timestamps differ)
  and `reports/archive/stage2_2026-11-26/` (Stage 2 versions of report/slides/comparison).
* Not run: UAR-based or minimum-epoch checkpoint rule (needs a new 432-run search).

## 10. Stage 3 — speaker-invariant training (2026-11-26/27)

Approved by the user 2026-11-26. Code: `experiments/stage3/` (README lists protocol and deviations). Outputs:
`results/stage3_speaker_invariant/` (`STAGE3_RESULTS.md`, `STAGE3_INTERPRETATION.md`, `key_facts.json`, `verification.json`,
`input_probe.json`, `checks/`, `figures/`, `runs/`, `final/`, `checkpoints/`, `logs/`).
* 288 search + 162 new final runs (270 final, 90 per arm); verification PASS, 450 runs, 0 errors; pre-run equivalence checks all true.
  Stage 2/2b verification files re-checked after Stage 3: byte-identical to the backups.
* Result: still chance. Mean test segment UAR base 0.485, psn 0.496, adv 0.500 (vs base: p = 0.55 / 0.15); participant 0.483 / 0.506
  / 0.497. All of the gain comes from the 5 below-chance control cells (other 13 cells: −0.006 / −0.002).
* psn removes speaker identity (dev probe 0.226 → 0.052, chance 0.029) but no depression signal appears; participant F1(D) drops
  0.248 → 0.123. adv keeps its own train-speaker accuracy at 0.040 (chance 0.009) but unseen speakers stay identifiable (0.224).
* Min-epoch UAR checkpoints remove degenerate models (1 of 270 all-depressed, 1 all-control).
* `reports/verify_claims.py`: 100/100. Deliverables: report §17.4 (+ discussion/limitations/conclusion), slide "Follow-up 4",
  scorecard row; REPORT.pdf and PRESENTATION.pptx (32 slides) rebuilt 2026-11-27. Archives of the previous versions:
  `reports/archive/stage2b_2026-11-26/` and `reports/archive/stage2b_2026-11-27/` (two sessions archived in parallel; both are
  pre-final snapshots).
* Not run (would need approval): psn + adv combined, participant-level training, cross-validation over all 189 speakers.
* Note: three Claude sessions finished Stage 3 in parallel on 2026-11-27; a separate session builds `final_deliverables/` in the
  worktree `.claude/worktrees/final-deliverables` (branch `worktree-final-deliverables`), not merged.

## 11. Final deliverables (2026-11-27)

Requested by the user: final report (PDF), final presentation (PPTX) and project study document (PDF/DOCX), using verified results
only, no new experiments. Built in the worktree `.claude/worktrees/final-deliverables` (branch `worktree-final-deliverables`), because
three other sessions were finishing Stage 3 in the main checkout at the same time.
* `final_deliverables/FINAL_RESEARCH_REPORT.pdf` (63 pages; motivation, literature survey and gap, base and supporting paper,
  proposed pipeline with diagrams, implemented-vs-proposed table, methodology, implementation, all results incl. Stage 3,
  discussion with unsuccessful experiments, contributions, limitations, references, verification appendix).
* `final_deliverables/FINAL_PRESENTATION.pptx` (48 slides, speaker notes on key slides; [Paper] / [Reproduced] / [New] labels).
* `final_deliverables/PROJECT_STUDY_DOCUMENT.pdf` and `.docx` (plain-language guide, worked examples, code map, 54 viva Q&A).
* Sources and builders: `final_deliverables/build/` (see `experiments/README.md` §9); rebuild with `bash final_deliverables/build/build_all.sh`.
* Final verification pass: Stage 2 `verify_outputs.py` (540 runs, 0 errors), `verify_reselect.py` (180, 0), Stage 3 `verify_si.py`
  (450, 0), `reports/verify_claims.py` (100 OK, 0 FAIL), `final_deliverables/build/verify_final_claims.py` (43 OK, 0 FAIL). The
  verifiers' own JSON outputs were byte-identical to the previous versions.
* Inconsistencies found and fixed in the final pass (deliverables and ASSUMPTIONS §1/§13): train depressed = 30 by the official
  PHQ8_Binary label the code uses (31 was the PHQ-8 ≥ 10 count; participant 409 scores 10 but is labelled 0); all-control test
  segment accuracy = 0.740 for rule E (0.724 was the rule-A value). Earlier `reports/` documents that say "train 30–31" or quote
  0.724 for rule A are not wrong in context and were not changed.
* Open: confirm "ParaKIt" = NVIDIA Parakeet with the mentor; merge the worktree branch (or copy `final_deliverables/` and the three
  updated docs) into the main checkout.
