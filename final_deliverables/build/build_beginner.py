"""Build the beginner's guide: beginner/beginner_guide.md -> final_deliverables/BEGINNER_GUIDE.pdf

    python final_deliverables/build/build_beginner.py [--project /home/lokesh/DAIC-WOZ-Depression]
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_report import expand  # noqa: E402
from md2pdf_final import convert  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
root = Path(ap.parse_args().project)
md = expand((HERE / "beginner" / "beginner_guide.md").read_text(), root)
missing = [p for p in re.findall(r"\]\(([^)]+\.png)\)", md) if not Path(p).exists()]
if missing:
    sys.exit(f"missing figures: {missing}")
out = HERE / "BEGINNER_GUIDE.md"
out.write_text(md)
convert(out, HERE.parent / "BEGINNER_GUIDE.pdf", "A beginner's guide to the project — depression detection from speech with privacy")
