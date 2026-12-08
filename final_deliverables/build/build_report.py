"""Assemble the final research report: report/*.md + generated result tables -> FINAL_RESEARCH_REPORT.md / .pdf.

`{{include:<path>#<heading prefix>}}` inserts a section of a generated result file (path relative to the project root), exactly as
reports/build_report.py does. `@R/` = <project>/results/, `@F/` = this folder's figures/. Results are read only.

    python final_deliverables/build/build_report.py [--project /home/lokesh/DAIC-WOZ-Depression]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from md2pdf_final import convert  # noqa: E402

PARTS = ["a_front_literature.md", "b_methods.md", "c_results.md", "d_discussion.md", "e_conclusion.md"]


def section(text: str, prefix: str) -> str:
    lines = text.splitlines()
    for i, l in enumerate(lines):
        m = re.match(r"^(#+)\s+(.*)", l)
        if m and m.group(2).startswith(prefix):
            lvl = len(m.group(1)); out = []
            for l2 in lines[i + 1:]:
                m2 = re.match(r"^(#+)\s+", l2)
                if m2 and len(m2.group(1)) <= lvl:
                    break
                out.append(l2)
            return f"**{m.group(2)}**\n\n" + "\n".join(out).strip()
    raise KeyError(f"section '{prefix}' not found")


def expand(md: str, root: Path) -> str:
    def rep(m):
        path, _, pref = m.group(1).partition("#")
        txt = (root / path).read_text()
        out = section(txt, pref) if pref else txt
        return re.sub(r"^#+\s+(.*)$", r"**\1**", out, flags=re.M)
    md = re.sub(r"\{\{include:([^}]+)\}\}", rep, md)
    return md.replace("](@R/", f"]({root}/results/").replace("](@F/", f"]({HERE}/figures/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
    a = ap.parse_args()
    root = Path(a.project)
    md = "\n\n".join(expand((HERE / "report" / p).read_text(), root) for p in PARTS)
    missing = re.findall(r"\]\(([^)]+\.png)\)", md)
    missing = [p for p in missing if not Path(p).exists()]
    if missing:
        sys.exit(f"missing figures: {missing}")
    out_md = HERE / "FINAL_RESEARCH_REPORT.md"
    out_md.write_text(md)
    convert(out_md, HERE.parent / "FINAL_RESEARCH_REPORT.pdf",
            "Privacy-aware speech-based depression detection on DAIC-WOZ — final research report", author="")


if __name__ == "__main__":
    main()
