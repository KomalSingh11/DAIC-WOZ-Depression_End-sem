#!/usr/bin/env bash
# Stage 2 chain (after make_formants_harvest.py and the pYIN search were launched):
# wait for both -> Harvest search -> final phase (selected configs, 5 seeds, test once) for both pipelines.
set -e
cd "$(dirname "$0")/../.."
source .venv/bin/activate
L=results/stage2_depression/logs
until grep -q "Exit status" $L/make_formants_harvest.log; do sleep 60; done
grep -q "Exit status: 0" $L/make_formants_harvest.log
until grep -q "Exit status" $L/search_pyin.out; do sleep 60; done
grep -q "Exit status: 0" $L/search_pyin.out
/usr/bin/time -v python -B -W ignore experiments/stage2/run_search.py --phase search --pipes harvest --workers 8 > $L/search_harvest.out 2>&1
/usr/bin/time -v python -B -W ignore experiments/stage2/run_search.py --phase final --workers 8 > $L/final.out 2>&1
echo CHAIN_DONE >> $L/final.out
