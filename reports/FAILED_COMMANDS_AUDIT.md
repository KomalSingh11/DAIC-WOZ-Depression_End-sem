# Failed-command audit — Claude Code session of 2026-11-25

Every command in this session that failed or misbehaved, with its cause, severity, whether it partly executed, and its
resolution. Severity: **critical** = would have produced missing or wrong results; **non-critical** = inspection/tooling
failure with no effect on results; **optional** = affects only a convenience output.

| # | Command (abridged) | Exact error | Cause | Severity | Partial execution? | Resolution | Status |
|---|---|---|---|---|---|---|---|
| 1 | `ls data_cache_ruleE/features/* \| head` | `/usr/bin/ls: Argument list too long` | 80 190 files expanded by the shell glob | non-critical | no | used `ls dir \| wc -l` | resolved |
| 2 | inline Python printing frame-feature means of `300.npz` | `IndexError: invalid index to scalar variable` | my print code indexed `seg_id` (1-D) like a matrix | non-critical | the extraction itself had succeeded | re-ran a corrected print | resolved |
| 3 | `tail -2 results/main_paper/logs/nohup_*.out` | `tail: option used in invalid context -- 2` | `-2` shorthand not allowed with several files | non-critical | no (jobs had started correctly) | `for f in …; do tail -n 2 $f; done` | resolved |
| 4 | Parakeet API probe (`ParakeetForCTC.from_pretrained`) | `RuntimeError: Input type (float) and bias type (c10::BFloat16) should be the same` | checkpoint loads in bf16 by default | non-critical | no | `dtype=torch.float32` | resolved |
| 5 | `nohup sh -c "run_fvtc_cnn.py --study table2 && …" > results/fvtc_cnn/logs/nohup_all.out` | `No such file or directory` | log directory did not exist yet | non-critical | no (shell failed on the redirect before starting Python) | `mkdir -p`, relaunched | resolved |
| 6 | `sleep 240; …` | blocked by the harness (long foreground sleep) | harness policy | non-critical | no | used Monitor / background wait loops | resolved |
| 7 | `extract_ssl.py --models wav2vec2 hubert wavlm whisper xlsr parakeet` | `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.79 GiB` (in Whisper) | all 13 Whisper layers × 1500 frames stacked in fp32 next to 6 trainers | **critical** | yes — wav2vec2, HuBERT, WavLM finished and were saved (complete, validated shapes); Whisper wrote nothing | per-layer pooling; relaunched only whisper/xlsr/parakeet | resolved |
| 8 | `classify.py --model parakeet --rep speech` | `ValueError: Input X contains infinity or a value too large for dtype('float32')` | Parakeet activations (~5.5·10⁴) overflowed fp16 autocast/storage; 13 338 of 13 364 segments non-finite | **critical** | the classifier crashed at the first layer probe, nothing saved; the invalid embedding file existed | Parakeet re-extracted in fp32 and stored as float32; finite-value assertion added to the extractor; invalid file kept as `speech_fp16_overflow_INVALID.npz.bak` (deleted later in the approved cleanup) | resolved |
| 9 | `finetune.py --model wavlm --seed 0` (1st) | `torch.OutOfMemoryError … Tried to allocate 46.00 MiB` | 6 main-paper trainers already held ~2.9 GB | **critical** (for the fine-tuning experiment) | log line only; no JSON/checkpoint | gradient checkpointing + 2 × 8 gradient accumulation (effective batch 16 unchanged); old log removed; relaunched | resolved |
| 10 | `extract_ssl.py --models parakeet --reps speech --batch 8` (fp32, 1st) | `torch.OutOfMemoryError … Tried to allocate 16.00 MiB` | fine-tuning held 3.4 GB | **critical** | nothing saved | relaunched automatically after fine-tuning finished | resolved |
| 11 | queued wrapper `while pgrep -f "classify.py --model wavlm"; …; for m in whisper xlsr parakeet …` | none (silent) | `pgrep -f` matched the wrapper's own command line → infinite wait; whisper/xlsr/parakeet never classified | **critical** | no | wrapper killed (PID 1004114); the three classifications launched directly | resolved |
| 12 | queued wrapper `while pgrep -f 'run_fvtc_cnn.py --study'; …; --select UAR` | none (silent) | same self-match bug | **critical** | no | wrapper killed (PID 1001788); study launched directly | resolved |
| 13 | `nohup python -u experiments/fusion/run_fusion.py > results/fusion/logs_run.out` (1st) | `No such file or directory` | `results/fusion/` created by the next command in the same line | non-critical | no | relaunched | resolved |
| 14 | `node -v; node -e "require('pptxgenjs')"` | `node: command not found` | Node.js not installed | optional | no | deck built with python-pptx (installed); no admin rights needed | resolved (workaround) |
| 15 | `build_slides.py` (1st) | `IndexError: tuple index out of range` | empty table cell has no text run | non-critical | no file written | `cell()` helper writes a space for empty cells | resolved |
| 16 | `soffice.py --convert-to pdf PRESENTATION.pptx` (1st, in scratch dir) + `validate.py` | PDF not produced; `ModuleNotFoundError: No module named 'defusedxml'` | output directory not given; validator dependency missing | non-critical (QA only) | no | `pip install defusedxml lxml`; `--outdir`; validation passed | resolved |
| 17 | `analyze_embeddings.py` | no error; `raw_kurtosis_mean = NaN` for GE2E | constant d-vector dimensions | optional | full run completed | `nanmean` + `n_constant_dims` added for future runs; the value is not used in any table or claim | documented, not re-run (not needed) |
| 18 | `sed` edit of the EER worked example | no error; produced a duplicated sentence | my replacement text repeated an existing sentence | non-critical | — | second `sed` removed the duplicate; arithmetic re-checked | resolved |
| 19 | `until … grep -c Traceback …` background waits | `exit code 1` | `grep -c` returns 1 when the count is 0 (= no traceback) | none (expected) | — | — | n/a |
| 21 | background waiter `while pgrep -f 'ssl_speaker_eer.py'; do sleep 20; done` | none (would never exit) | same self-match bug as #11–12 (caught before it mattered) | non-critical | the EER job itself ran normally | waiter stopped; replaced by `while kill -0 <PID>` | resolved |
| 20 | `wget vosk-model-en-us-aspire-0.2.zip` | none; slow (≈ 25 min) | slow server | non-critical | — | waited; unzipped and verified on 2 segments (the .zip was deleted in the approved cleanup) | resolved |

## Checks performed after the fixes

* **No duplicated experiments**: 90 main-paper runs = 6 representations × 3 models × 5 seeds (exactly 5 per cell; skip-if-exists
  logic); FVTC-CNN result files contain exactly the planned numbers of runs (Table 2 30, UAR variant 30, grid 54, D-sweep 54,
  T-sweep 36 per feature set); one fine-tuning result; one classification file per model × representation.
  A 3-epoch smoke run of the main-paper script was deleted before the real runs.
* **Partial outputs**: the only partial output (fp16 Parakeet embeddings) was quarantined (`.bak`) and replaced (the `.bak` was deleted in the approved cleanup);
  every saved embedding file is now checked for finite values at write time.
* **Unresolved failures**: none. No administrator rights were needed at any point.
