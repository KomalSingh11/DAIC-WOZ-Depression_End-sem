"""Print the result tables of the report in the paper's layout, straight from the JSON result files.

Reads (read-only):
  outputs/metrics/speaker_results.json         -> Table 1  (speaker EER)
  outputs/metrics/depression_seeds_main.json   -> Tables 2 and 3 (depression detection)

Usage (from the project root):
    python scripts/show_tables.py                      # Tables 1, 2, 3 (segment level) + paper values
    python scripts/show_tables.py --level participant  # Tables 2 and 3 at participant level
    python scripts/show_tables.py --std                # depression tables as mean +- std over seeds
    python scripts/show_tables.py --decimals 3         # 3 decimals instead of 2
    python scripts/show_tables.py --dir results_final  # read the archived copies
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPS = ["speech", "sine_F1", "sine_F2", "sine_F3", "sine_F1F2", "sine_F1F2F3"]
NAMES = {"speech": "Speech", "sine_F1": "sine-F1", "sine_F2": "sine-F2", "sine_F3": "sine-F3",
         "sine_F1F2": "sine-F1F2", "sine_F1F2F3": "sine-F1F2F3"}

# values reported in the paper (Dumpala et al., SMM 2021)
PAPER_T1 = {"speech": (1.29, 0.97, None, None), "sine_F1": (15.57, 15.01, 46.26, 46.03),
            "sine_F2": (21.02, 20.72, 47.09, 46.94), "sine_F3": (24.76, 24.29, 49.15, 48.98),
            "sine_F1F2": (12.42, 11.98, 43.25, 43.09), "sine_F1F2F3": (8.05, 7.61, 40.38, 40.15)}
PAPER_T2 = {"speech": (0.32, 0.74, 0.63, 0.41, 0.78, 0.68), "sine_F1": (0.00, 0.82, 0.58, 0.00, 0.82, 0.58),
            "sine_F2": (0.00, 0.82, 0.58, 0.00, 0.82, 0.58), "sine_F3": (0.00, 0.82, 0.58, 0.00, 0.82, 0.58),
            "sine_F1F2": (0.12, 0.73, 0.57, 0.32, 0.74, 0.62), "sine_F1F2F3": (0.26, 0.73, 0.60, 0.38, 0.75, 0.65)}
PAPER_T3 = {"speech": (0.42, 0.80, 0.70), "sine_F1F2": (0.33, 0.75, 0.63), "sine_F1F2F3": (0.39, 0.77, 0.67)}


def line(cells, widths):
    """cells: str or (text, span); spans merge neighbouring columns."""
    out, col = [], 0
    for c in cells:
        text, span = (c, 1) if isinstance(c, str) else c
        w = sum(widths[col:col + span]) + 3 * (span - 1)
        out.append(str(text).center(w))
        col += span
    return "| " + " | ".join(out) + " |"


def show(title, header_rows, rows, widths):
    bar = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print("\n" + title)
    print(bar)
    for h in header_rows:
        print(line(h, widths))
        print(bar)
    for r in rows:
        print(line(r, widths))
    print(bar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/metrics", help="folder with the result JSON files")
    ap.add_argument("--speaker", default="speaker_results.json")
    ap.add_argument("--depression", default="depression_seeds_main.json")
    ap.add_argument("--level", choices=["segment", "participant"], default="segment")
    ap.add_argument("--std", action="store_true", help="show mean +- std over seeds")
    ap.add_argument("--decimals", type=int, default=2)
    args = ap.parse_args()
    d = args.decimals
    root = Path(args.dir)

    # ---------------- Table 1 ----------------
    sp = root / args.speaker
    if sp.exists():
        res = json.load(open(sp))["representations"]
        f = lambda x: "-" if x is None else f"{100 * x:.2f}"
        rows_o, rows_p = [], []
        for r in REPS:
            if r not in res:
                continue
            m, u = res[r]["matched"], res[r]["unmatched"]
            rows_o.append([NAMES[r], f(m["logistic_eer"]), f(m["dnn_eer"]),
                           f(u["logistic_eer"]) if u else "-", f(u["dnn_eer"]) if u else "-"])
            p = PAPER_T1[r]
            rows_p.append([NAMES[r]] + ["-" if v is None else f"{v:.2f}" for v in p])
        w = [14, 14, 8, 14, 8]
        hdr = [["Input", ("Matched", 2), ("Unmatched", 2)], ["Representation", "Logistic Regr.", "DNN", "Logistic Regr.", "DNN"]]
        show("Table 1 (this work): speaker classification, EER (%)", hdr, rows_o, w)
        show("Table 1R (paper): speaker classification, EER (%)", hdr, rows_p, w)
    else:
        print("missing", sp)

    # ---------------- Tables 2 and 3 ----------------
    dp = root / args.depression
    if not dp.exists():
        print("missing", dp)
        return
    data = json.load(open(dp))
    lvl = "segment_level" if args.level == "segment" else "participant_level"
    print(f"\n[depression tables: {args.level} level, seeds = {data['settings']['seeds']}, "
          f"FVTC variant = {data['settings']['fvtc_variant']}]")

    def cell(rep, model, metric):
        mean, std = data["reps"][rep]["summary"][model][lvl][metric]
        return f"{mean:.{d}f} ± {std:.{d}f}" if args.std else f"{mean:.{d}f}"

    w2 = [14] + [13 if args.std else 8] * 6
    hdr2 = [["Input", ("Spk-Emb", 3), ("FVTC-Formants", 3)],
            ["Represent", "F1(D)", "F1(C)", "Acc.", "F1(D)", "F1(C)", "Acc."]]
    rows2 = [[NAMES[r]] + [cell(r, "dnn", m) for m in ("F1_D", "F1_C", "Acc")] +
             [cell(r, "cnn", m) for m in ("F1_D", "F1_C", "Acc")] for r in REPS if r in data["reps"]]
    show(f"Table 2 (this work, {args.level} level): Spk-Emb DNN and FVTC-Formants CNN", hdr2, rows2, w2)
    rows2p = [[NAMES[r]] + [f"{v:.2f}" for v in PAPER_T2[r]] for r in REPS]
    show("Table 2R (paper)", [["Input", ("Spk-Emb", 3), ("FVTC-Formants", 3)],
                              ["Represent", "F1(D)", "F1(C)", "Acc.", "F1(D)", "F1(C)", "Acc."]], rows2p, [14] + [8] * 6)

    w3 = [16] + [13 if args.std else 8] * 3
    rows3 = [[NAMES[r]] + [cell(r, "combined", m) for m in ("F1_D", "F1_C", "Acc")]
             for r in ("speech", "sine_F1F2", "sine_F1F2F3") if r in data["reps"]]
    show(f"Table 3 (this work, {args.level} level): combined network", [["Input Represent", "F1(D)", "F1(C)", "Acc."]], rows3, w3)
    rows3p = [[NAMES[r]] + [f"{v:.2f}" for v in PAPER_T3[r]] for r in PAPER_T3]
    show("Table 3R (paper)", [["Input Represent", "F1(D)", "F1(C)", "Acc."]], rows3p, [16, 8, 8, 8])

    print("\nReference: predicting every test segment as 'control' gives Acc = 0.724 (segments), 0.702 (participants).")
    if args.level == "participant":
        print("Participant level = majority vote over each participant's segments (47 test participants, 14 depressed).")


if __name__ == "__main__":
    main()
