"""Assemble the final report: narrative parts + generated tables -> REPORT.md -> REPORT.pdf.

`{{include:<path>}}` inserts a whole generated markdown file; `{{include:<path>#<heading prefix>}}` inserts the section
of that file whose heading starts with the prefix (up to the next heading of the same or higher level). Included headings
are demoted to bold lines so that the report's own numbering stays intact. Numbers therefore always come from the
generated tables of the experiment scripts.

    python reports/build_report.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reports"))
from md2pdf import convert  # noqa: E402

PARTS = ["report_part1_methods.md", "report_part2_results.md", "report_part3_discussion.md"]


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


def demote(text: str) -> str:
    return re.sub(r"^#+\s+(.*)$", r"**\1**", text, flags=re.M)


def expand(md: str) -> str:
    def rep(m):
        spec = m.group(1)
        path, _, pref = spec.partition("#")
        txt = (ROOT / path).read_text()
        return demote(section(txt, pref) if pref else txt)
    return re.sub(r"\{\{include:([^}]+)\}\}", rep, md)


def main():
    md = "\n\n".join(expand((ROOT / "reports" / p).read_text()) for p in PARTS if (ROOT / "reports" / p).exists())
    out = ROOT / "reports" / "REPORT.md"
    out.write_text(md)
    convert(out, ROOT / "reports" / "REPORT.pdf", "Sine-wave speech, FVTC-CNN and SSL embeddings for depression detection — research report")


if __name__ == "__main__":
    main()
