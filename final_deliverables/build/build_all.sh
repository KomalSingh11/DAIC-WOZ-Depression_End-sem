#!/usr/bin/env bash
# Rebuild the three final deliverables and check them. Reads the project's results/ (read only).
#   bash final_deliverables/build/build_all.sh [/home/lokesh/DAIC-WOZ-Depression]
set -euo pipefail
PROJECT="${1:-/home/lokesh/DAIC-WOZ-Depression}"
PY="${PY:-$PROJECT/.venv/bin/python}"
HERE="$(cd "$(dirname "$0")" && pwd)"
"$PY" "$HERE/diagrams.py"
"$PY" "$HERE/build_report.py" --project "$PROJECT"
"$PY" "$HERE/build_presentation.py" --project "$PROJECT"
"$PY" "$HERE/build_study.py" --project "$PROJECT"
"$PY" "$HERE/build_tables.py" --project "$PROJECT"
"$PY" "$HERE/build_paper_tables.py" --project "$PROJECT"
"$PY" "$HERE/build_beginner.py" --project "$PROJECT"
"$PY" "$HERE/build_short_report.py" --project "$PROJECT"
"$PY" "$HERE/build_paper_style_report.py" --project "$PROJECT"
"$PY" "$HERE/build_endsem_report.py" --project "$PROJECT"
"$PY" "$HERE/build_endsem_short.py" --project "$PROJECT"
"$PY" "$HERE/verify_final_claims.py" --project "$PROJECT"
