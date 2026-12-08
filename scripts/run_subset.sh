#!/usr/bin/env bash
# End-to-end subset pipeline (does NOT touch /home/lokesh/DAIC-WOZ contents).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

python scripts/extract_features.py --config config.yaml --representations speech sine_F1F2F3 --save-audio-preview
python scripts/run_depression.py --config config.yaml --reps speech sine_F1F2F3
python scripts/run_speaker_clf.py --config config.yaml --reps speech sine_F1F2F3

echo "Done. Metrics in outputs/metrics/"
