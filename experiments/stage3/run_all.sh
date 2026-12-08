#!/bin/bash
# Stage 3 chain: search then final (final only if search exits cleanly).
set -e
cd "$(dirname "$0")/../.."
source .venv/bin/activate
python experiments/stage3/run_si.py --phase search --workers 8
python experiments/stage3/run_si.py --phase final --workers 8
echo CHAIN-DONE
