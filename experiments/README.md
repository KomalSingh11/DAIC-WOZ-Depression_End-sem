# New experiments (added after the Claude Code takeover)

All scripts write to `results/<study>/{metrics,figures,logs,checkpoints}`; nothing earlier is overwritten.
Shared code: `experiments/common/` (data access, logged trainer, metrics, plotting).

## Common conventions
* Segments: rule E (13 364 × 5.0 s; train 6845 / dev 2780 / test 3739); official AVEC 2017 partitions (107/35/47 speakers).
* Labels PHQ-8 ≥ 10. Test labels from `full_test_split.csv`.
* Everything fitted on train (weights, scalers, PCA); every choice (epoch, layer, hyperparameter, fusion weights) on dev;
  test evaluated once per final configuration. Seeds are recorded in every result file.
* Metrics: Acc, Precision(D), Recall(D), F1(D), F1(C), macro-F1, UAR, AUC, AP; segment level and participant level.
* Every deep-learning run stores its per-epoch history (train/val loss, acc, F1(D), macro-F1, UAR, lr, best/early-stop epoch).
* Figures: PNG (300 dpi) + PDF, drawn only from saved JSON.

## 1. `main_paper/` — Dumpala et al. (SMM 2021) re-run with logging
* `run_depression_logged.py`: Tables 2–3, same protocol as the pre-takeover runs (ASSUMPTIONS.md §7–8), 5 seeds (42–46)
  instead of 3, GPU. Participant level reported both as majority vote (as before) and mean probability.
* `summarize.py`: tables vs paper and vs the earlier 3-seed runs; curves, confusion matrices, ROC/PR, bar charts;
  Table 1 bars (from the pre-takeover rule-E speaker run); Figure 1 t-SNE.
* `../privacy/asr_wer.py`: Table 4. **Kaldi ASpIRE chain model** via Vosk (`vosk-model-en-us-aspire-0.2`) = the paper's ASR;
  Whisper-small added. **Deviation:** evaluated on 1500 random complete training-participant turns (2–20 s) instead of the
  7255 training segments, because a 5-s chunk of a long turn carries the whole turn's text (no word timings in DAIC-WOZ).

## 2. `fvtc_cnn/` — Huang, Epps & Joachim (ICASSP 2020)
* `extract_frame_features.py`: FMT (3), SCF (13), MFCC (16), dMFCC (16) per participant, transcript-based VAD.
  Assumptions (not in the paper): 25 ms Hamming / 10 ms hop; Praat Burg formants with interpolation of undefined frames;
  SCF = 13 sub-band spectral centroids on mel-spaced bands 0–8 kHz; MFCC c0–c15 from 40 mel bands; dMFCC width 9.
* `run_fvtc_cnn.py`: whole-file FVTC matrices K²×(D+1) (z-normalised contours, Eq. 1/4/5), dilated CNN (Fig. 2),
  Adam, batch 107, ≤200 epochs, patience 50, class weights = inverse frequency (paper: "empirically set"), l2 0.01 on FC.
  * `table2`: lr 3e-5, dropout 0.4, D = 100, 30 runs (paper Table 2: mean of 30).
  * `grid`: lr × dropout grid, 3 runs, best dev F1(D) (paper Table 1).
  * `dsweep`: D = 20..100, 6 runs (paper Fig. 3). `tsweep`: evaluation files truncated to T s (extension; the paper did this on SH2-FS only).
  * `--select UAR`: same but early stopping on dev UAR instead of F1(D) (extension; see results).
  * Huang selects the epoch on the same dev set it reports → dev numbers are optimistic; **test** numbers are reported in addition.

## 3. `ssl/` — frozen SSL embeddings
* `extract_ssl.py`: wav2vec2-base, HuBERT-base, WavLM-base+, XLS-R-300M, Whisper-small encoder, Parakeet-CTC-0.6B encoder.
  Model's own feature extractor; all hidden layers; mean and std pooling over time; fp16 autocast; one model on GPU at a time.
* `classify.py`: layer probe → aggregation/normalisation choice → LR/SVM/RF/MLP grids on dev → test (RF/MLP 5 seeds).
  Also run for `--model ge2e` (the Resemblyzer d-vectors of the main paper) as a common reference.
* `analyze_embeddings.py`: dimensionality, distributions, cosine similarity (class, speaker), PCA/t-SNE/UMAP, silhouette, CKA.
* `gender_check.py`: gender confound analysis. `finetune.py`: WavLM fine-tuning (separate experiment).
* **"ParaKIt"**: no toolkit of that name could be found; NVIDIA Parakeet was used as the most plausible intended model.

## 4. `fusion/` — `run_fusion.py`
Pairwise and all-model concatenation (raw / PCA-64 / PCA-32 per model, PCA on train), LR/SVM/MLP; decision-level
mean / top-3 / dev-UAR-weighted / majority vote. All selection on dev.

## 5. `privacy/` — new privacy experiments (not in the paper)
* `ssl_speaker_eer.py`: speaker-ID EER of SSL embeddings on speech and sine-wave speech, identical 25/15 split as Table 1.
* SSL depression detection on sine-wave speech: `ssl/classify.py --rep sine_*`.
* `asr_wer.py`: Table 4 (see §1).

## 6. `harvest/` — paper-faithful voicing + tuned speaker ID (Stage 1, 2026-11-25/26)
Backup before starting: `backups/2026-11-25_pre_harvest/` (results/configs/code tarball + SHA256SUMS + pip freeze).
* `src/audio/formants.py`: `estimate_f0_and_voicing_harvest` (pyworld 0.3.5 Harvest, rapid-change threshold 0.5 — not tuned),
  `prepare_formant_tracks(voicing="pyin"|"harvest")`; default `"pyin"` is bit-identical to before. Harvest F0 is aligned to the
  Praat formant-frame centres; the original pYIN path is offset by 2 frames (25 ms) — a bug kept in the baseline for reproducibility.
* `make_segment_audio_harvest.py` → `data_cache_ruleE_audio_harvest/` (10 GB; pYIN store untouched).
* `extract_embeddings.py` → `results/harvest/embeddings/harvest_<rep>.npz` (Resemblyzer, as before).
* `voicing_diagnostics.py` → `results/harvest/metrics/voicing_diagnostics.json`.
* `speaker_id.py` → `results/harvest/metrics/speaker_id.json`: 2×2 {pYIN, Harvest} × {original protocol, tuned}. Tuned = StandardScaler,
  inner validation (5 of 25 train segments/speaker), LR C grid and DNN lr×wd grid with early stopping on val loss, selection by val EER,
  refit, 5 DNN seeds, test once.
* `stage1_summary.py` → `results/harvest/STAGE1_RESULTS.md`, `stage1_speaker_table.csv`. Logs: `results/harvest/logs/`.

## 7. `stage2/` — depression detection with a dev-set search, pYIN vs Harvest (Stage 2, 2026-11-26)
* `make_formants_harvest.py` → `results/stage2_depression/formants_harvest/<rep>/<pid>.npz` (formant tracks with Harvest voicing).
* `run_search.py --phase search`: 2 pipelines × 6 reps × {DNN, CNN, combined} × lr {1e-4, 3e-5, 1e-5} × class weights {off, on} ×
  seeds {42, 43} = 432 runs, dev only. Fixed: 200 epochs, patience 50, batch 16, fc L2 0.01, checkpoint at best segment dev F1(D),
  deterministic cuDNN. Same inputs as `main_paper/` (raw d-vectors, centered FVTC).
* `run_search.py --phase final`: per cell the config with max mean dev F1(D) (ties: dev UAR), seeds 42–46, test evaluated once per run.
  `final/<pipe>_<rep>_<model>.json` holds the search table, selection and test metrics. Chain: `run_all.sh`.
* `verify_outputs.py` (read only) → `verification_{search_pyin,search_harvest,final_pyin_harvest}.json`.
* `summarize.py` → `STAGE2_RESULTS.md`, `stage2_{test,full}_metrics.csv`, `stage2_search.csv`, `figures/`, `verification.json`.
  Interpretation: `results/stage2_depression/STAGE2_INTERPRETATION.md`. Logs: `results/stage2_depression/logs/`.
* Stage 2b (`run_reselect_uar.py`): re-ranks the existing search by mean dev UAR (ties: macro-F1), seeds 42–46 of the new
  picks → `results/stage2_uar_selection/`; copies Stage 2 final runs whose config is unchanged (no second test evaluation),
  evaluates reused search checkpoints on test once, trains the missing seeds. `verify_reselect.py`, `summarize_uar.py`.

## 8. `stage3/` — speaker-invariant training (Stage 3, 2026-11-26/27)
* Protocol, arms and deviations: `experiments/stage3/README.md`. Arms base / psn (per-speaker z-scoring) / adv (gradient-reversal
  speaker adversary); pYIN inputs; checkpoint = best dev segment UAR at epoch ≥ 20; class weights on.
* `check_equivalence.py` → `checks/equivalence.json`; `run_si.py --phase search|final` (288 search + 270 final runs, 162 new; chain
  `run_all.sh`); `verify_si.py` → `verification.json`; `summarize_si.py` → `STAGE3_RESULTS.md`, `stage3_test_metrics.csv`,
  `key_facts.json`, `input_probe.json`, `figures/`. Interpretation: `results/stage3_speaker_invariant/STAGE3_INTERPRETATION.md`.

## 9. `final_deliverables/` — final report, presentation and study document (2026-11-27)
No new experiments: the builders only read `results/` (and the official label CSVs) and write into `final_deliverables/`.
* `build/diagrams.py` → `build/figures/*.png` (pipeline, sine-wave synthesis, base-paper and FVTC-CNN architectures, SSL extension,
  Stage 3 architecture, evaluation protocol, research workflow; no data involved).
* `build/build_report.py` → `FINAL_RESEARCH_REPORT.pdf` from `build/report/*.md` (sections 10–18 imported from `reports/report_part2/3`
  by `build/import_parts.py` and renumbered; result tables inserted from the result files at build time).
* `build/build_presentation.py` → `FINAL_PRESENTATION.pptx` (48 slides; every result number read from result files).
* `build/build_study.py` → `PROJECT_STUDY_DOCUMENT.pdf` and `.docx` (DOCX via LibreOffice from an HTML rendering).
* `build/verify_final_claims.py` checks every hand-written number of the deliverables not covered by `reports/verify_claims.py`, the
  label counts, and that all three deliverables open (43 OK, 0 FAIL on 2026-11-27).
* One command: `bash final_deliverables/build/build_all.sh [/path/to/project]`.
