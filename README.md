# Speech, Identity and Depression — Study A (B.Tech Project, IIT Jammu)

Reproduction of Dumpala et al., *Sine-Wave Speech and Privacy-Preserving Depression Detection* (SMM 2021) on DAIC-WOZ,
with the FVTC features and dilated CNN of Huang, Epps & Joachim (ICASSP 2020), and an extension with pretrained speech
models (wav2vec 2.0, Whisper, WavLM), stronger privacy tests and speaker-invariant training.

Komal Singh (Study A) · Isha Singh (Study B, separate code) · Supervisor: Dr. Mrinmoy Bhattacharjee.

## Results in brief (test set, verified)

| Question | Result |
|---|---|
| Does sine-wave speech hide the speaker? | **Reproduced.** Speaker EER rises from 2.72 % (speech) to 15.13 % (sine-F1F2F3); tuned + Harvest 7.65 % (paper 8.05 %). Attacker trained on normal speech: 32–50 % (≈ guessing). |
| Does it hide the words? | **Reproduced** with Kaldi ASpIRE: WER 21.1 % on speech, 98.3–100 % on sine-wave speech. Whisper still recovers ~1 word in 10 (88.5 %). |
| Is depression still detectable? | **Not reproduced.** All 18 models (DNN, dilated CNN, combined × 6 inputs) are at chance: UAR 0.42–0.56. Main reason: the models memorise the 107 training speakers. |
| Do pretrained models help? | A little: best WavLM + MLP, UAR 0.55 per segment / 0.57 per person. |
| Is the privacy robust? | No: an attacker trained on sine-wave speech identifies the speaker 40–71 % of the time (guessing 0.5 %). |

Full tables and explanations: `final_deliverables/` (report, slides, study and viva guides).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | original pipeline: data loading, segmentation, sine-wave synthesis, features (Resemblyzer GE2E, FVTC), networks |
| `scripts/` | original entry points (features, speaker test, depression runs, diagnostics) |
| `experiments/` | all later experiments: `main_paper/`, `fvtc_cnn/`, `ssl/`, `fusion/`, `privacy/`, `harvest/` (Stage 1), `stage2/`, `stage3/` — see `experiments/README.md` |
| `config.yaml`, `config_ruleE.yaml` | configurations (rule A = historical; **rule E = canonical**, 13 364 segments) |
| `reports/`, `study_guide/` | research report, comparison with the paper, audits |
| `final_deliverables/` | final report, presentations, end-semester slides, viva guide, and the scripts that build them |
| `ASSUMPTIONS.md`, `PROJECT_HANDOVER.md` | every assumption, deviation and stage of the project |

## Setup and running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

* Set `dataset_root` in the config to your own copy of DAIC-WOZ.
* Features for rule E: `python scripts/extract_features.py --config config_ruleE.yaml`
* Experiment entry points and their exact commands: `experiments/README.md` and `PROJECT_HANDOVER.md`.
* A GPU with 8 GB is enough (load one large model at a time).

## What is NOT in this repository (on purpose)

* **DAIC-WOZ data** (audio, transcripts, labels, derived features): the dataset licence does not allow redistribution.
  Request access from USC ICT and point `dataset_root` to it.
* **Raw experiment outputs** (`results/`, `data_cache*/`, tens of GB): they contain per-participant predictions and
  speech-recognition transcripts. All aggregate results are in `final_deliverables/` and `reports/`; everything can be
  regenerated with the scripts.
* **Downloaded models** (`models_external/`, Hugging Face caches) and the copyrighted papers (please cite them).

## References

1. S. H. Dumpala et al., "Sine-wave speech and privacy-preserving depression detection," Proc. SMM, 2021.
2. Z. Huang, J. Epps and D. Joachim, "Exploiting vocal tract coordination using dilated CNNs for depression detection in naturalistic environments," Proc. ICASSP, 2020.
3. J. Gratch et al., "The distress analysis interview corpus of human and computer interviews," Proc. LREC, 2014.
