"""One-off: import the verified results/discussion parts of reports/ (main checkout) into the final report sources,
renumbering sections (12-20 -> 10-18) and pointing figure paths to @R (= <project>/results).

    python final_deliverables/build/import_parts.py
"""
import re
from pathlib import Path

M = Path("/home/lokesh/DAIC-WOZ-Depression/reports")
OUT = Path(__file__).resolve().parent / "report"
REN = {str(a): str(a - 2) for a in range(12, 21)}


def conv(t):
    t = t.replace("](../results/", "](@R/")
    t = re.sub(r"^(#{2,3} )(\d+)([.\s])", lambda m: m.group(1) + REN.get(m.group(2), m.group(2)) + m.group(3), t, flags=re.M)
    t = re.sub(r"§(1[2-9]|20)(?=\D)", lambda m: "§" + REN[m.group(1)], t)
    return t


(OUT / "c_results.md").write_text(conv((M / "report_part2_results.md").read_text()))
(OUT / "d_discussion_src.md").write_text(conv((M / "report_part3_discussion.md").read_text()))
print("ok")
