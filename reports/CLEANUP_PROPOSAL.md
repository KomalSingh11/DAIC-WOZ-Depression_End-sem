# Cleanup proposal — 2026-11-25

**Status: Tier A (A1–A7) approved by the user and deleted; Tier B and everything else kept.** Disk space recovered: 2 850 414 592 B (≈ 2.85 GB, measured with `df`). A7 covered 13 `__pycache__` folders (196 942 B), not 11 as first counted.

Every candidate below was checked for (a) byte-identity with another file where relevant, (b) references from any script in
`experiments/`, `src/`, `scripts/`, `reports/` and from the Markdown documentation, and (c) whether it can be regenerated.
Sizes are exact byte counts (`du -b`).

## Tier A — recommended for deletion (≈ 2.85 GB)

| # | Path | Size | Reason | Regenerable? | Referenced by |
|---|---|---|---|---|---|
| A1 | `models_external/vosk-model-en-us-aspire-0.2.zip` | 1 481 450 837 B (1.48 GB) | download archive; the unzipped model `models_external/vosk-model-en-us-aspire-0.2/` is what the code uses and it has been verified | yes — re-download from alphacephei.com (≈ 25 min) | no script; mentioned only in audit item #20 (the download itself) |
| A2 | `results/ssl/embeddings/parakeet/speech_fp16_overflow_INVALID.npz.bak` | 1 368 474 100 B (1.37 GB) | invalid output of the failed fp16 extraction (13 338 / 13 364 segments non-finite); replaced by the valid fp32 `speech.npz` | not needed (invalid by construction) | no script; `PROJECT_HANDOVER.md` §5 and `FAILED_COMMANDS_AUDIT.md` #8 say "kept as .bak" → those two lines would be updated to "deleted after review" |
| A3 | `results/main_paper/logs/nohup_{speech,sine_F1,sine_F2,sine_F3,sine_F1F2,sine_F1F2F3}.out` (6 files) | 149 402 B | stdout copies of `depression_main_*.log`; the only extra lines are a repeated PyTorch `UserWarning` | — (the `.log` files are kept) | no script or document |
| A4 | `results/ssl/logs/classify_batch2.out` | 0 B | empty output of the self-matching `pgrep` wrapper that never ran (audit #11) | — | no |
| A5 | `models_external/download.log` | 9 B | contains only the word "UNZIPPED" | — | no |
| A6 | `outputs/metrics/pilot_vad_ratio_stdout.tx` | 2 532 B | byte-identical to `pilot_vad_ratio_stdout.txt` (filename typo, pre-takeover) | — | `PROJECT_HANDOVER.md` §2 ("left untouched") → line would be updated |
| A7 | `__pycache__/` in `experiments/`, `experiments/{common,ssl,privacy}/`, `reports/`, `scripts/`, `src/` and `src/*/` | 196 942 B | Python bytecode cache | yes, automatically | no |

## Tier B — optional, regenerable intermediate caches (≈ 1.70 GB) — recommendation: keep unless space is needed

| # | Path | Size | What it is | How to regenerate | Referenced by |
|---|---|---|---|---|---|
| B1 | `results/privacy/asr/audio_{speech,sine_*}.npz` (6 files) | 1 325 084 520 B (1.33 GB) | waveforms of the 1 500 ASR evaluation turns (speech + 5 sine versions) | `python experiments/privacy/asr_wer.py --stage audio --n 1500` (deterministic, seed 0; ≈ 30 min) | read by the `vosk` / `whisper` stages only; the WER results (`hyp_*.json`, `metrics_wer.json`) do not need them |
| B2 | `results/main_paper/cache/*_centered.npz` (6 files) | 373 742 040 B (0.37 GB) | centered FVTC matrices built from `data_cache_ruleE/features` | rebuilt automatically by `run_depression_logged.py` when missing (≈ 5 min per representation) | `run_depression_logged.py` only |

## Identified but NOT proposed

| Path | Size | Why it stays |
|---|---|---|
| `results_rule1_11908.tar.gz`, `results_ruleE_13364.tar.gz` | 387 KB | byte-identical archives of the `results_rule*` folders (verified by extracting and `diff -r`), but they are your own pre-takeover snapshots and negligible in size |
| `outputs/metrics/depression_results.json` = `…_speech_v3_noweights.json`; `outputs_ruleE/extension/classifiers_speaker_run1.json` = `…_multi_seed.json` | < 1 MB | identical pairs inside the pre-takeover history folders, which are kept read-only |
| `results/ssl/logs/extract_speech.log` | 3.8 KB | contains the Whisper OOM traceback — evidence for audit item #7 |
| `results/fusion/logs/` (empty folder) | 0 | harmless |
| `results/ssl/embeddings/**` | 38.8 GB | cached SSL embeddings needed to reproduce every SSL / privacy result (≈ 4 h GPU to re-extract) |
| `data_cache_ruleE_audio/` | 12.8 GB | regenerated segment audio used by SSL extraction, ASR and fine-tuning |
| `data_cache/audio`, `data_cache/transcripts` | 5.4 GB | `data_cache_ruleE/audio` and `/transcripts` are **symlinks** to these — deleting them would break rule E |
| `results/fvtc_cnn/frames`, `results/fvtc_cnn/matrices` | 1.76 GB + 0.37 GB | frame features / FVTC matrices that `run_fvtc_cnn.py` and `fvtc_cnn/summarize.py` read |
| `results/ssl/selected`, `results/ssl/finetune/wavlm_s0.pt`, all `checkpoints/` | 0.63 GB + 0.38 GB + 33 MB | used by fusion / gender analysis; trained models |
| `outputs*/`, `results_rule*/`, `data_cache*/`, `.venv/`, papers, configs, all scripts, all deliverables | — | protected (history, reproducibility, deliverables) |

No superseded versions of the report, slides or study guide exist (each was rebuilt in place); no duplicate figures exist under
`results/`, `reports/` or `study_guide/` (checked by MD5).

## Totals

* Tier A: **2 850 273 822 B ≈ 2.85 GB**
* Tier B: 1 698 826 560 B ≈ 1.70 GB
* A + B: ≈ 4.55 GB (of 389 GB used on the partition)

## Organisation

The current layout already separates the requested categories; no file will be moved or renamed (several scripts use
hard-coded relative paths).

| Category | Location |
|---|---|
| Source code and scripts | `src/`, `scripts/` (original pipeline); `experiments/<study>/` (new) |
| Configurations | `config.yaml`, `config_ruleE.yaml`, `config_ruleE_pilot.yaml`, `requirements.txt` |
| Datasets and caches | `/home/lokesh/DAIC-WOZ` (read-only), `data_cache*/`, `data_cache_ruleE_audio/`, `results/ssl/embeddings/` |
| Experimental results | `results/<study>/metrics`, `tables.md`; history in `outputs*/`, `results_rule*/` |
| Figures | `results/<study>/figures/` |
| Models and checkpoints | `models_external/`, `results/<study>/checkpoints/`, `results/ssl/finetune/` |
| Reports and presentations | `reports/` (REPORT.pdf, PRESENTATION.pptx), `study_guide/` |
| Documentation and handover | `PROJECT_HANDOVER.md`, `CLAUDE.md`, `ASSUMPTIONS.md`, `README.md`, `experiments/README.md`, `reports/FAILED_COMMANDS_AUDIT.md` |

## Procedure after approval

Delete only the approved paths with explicit `rm <file>` / `rmdir`-style commands (no recursive deletes of project
directories; `__pycache__` folders via `find … -name __pycache__ -type d -exec rm -r {} +` limited to those folders),
then update the affected documentation lines, re-run `reports/verify_claims.py`, re-check that every figure referenced
by the report / slides exists, and that the PDF, PPTX and study guide still open.
