"""STEP 3 - read-only: how many segments does each plausible reading of the paper give?

The paper (Sec. 4) says only:
  "each recording is divided into non-overlapping segments of at least 5 seconds.
   Multiple contiguous responses are combined to form a segment if the duration of
   a response is less than 5 seconds."   -> 13386 (train 7255 / valid 2548 / test 3583)

This script does NOT change any project file. It counts segments under several
candidate rules so we can see whether ANY simple rule reproduces the paper.

Usage (from project root, venv active):
    python scripts/diagnose_segments.py --config config.yaml
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, participant_ids_for_split  # noqa: E402
from src.data.loader import DAICWOZLoader  # noqa: E402
from src.data.segments import build_participant_segments  # noqa: E402

PAPER = {"train": 7255, "dev": 2548, "test": 3583}
MIN = 5.0
PARTICIPANT_NAMES = {"participant", "patient", "subject"}


def groups_of_participant_turns(df):
    """List of groups; a group = consecutive participant rows (broken by any other speaker)."""
    df = df.copy()
    df["spk"] = df["speaker"].astype(str).str.strip().str.lower()
    df = df.sort_values("start_time").reset_index(drop=True)
    groups, cur = [], []
    for _, r in df.iterrows():
        s, e = float(r["start_time"]), float(r["stop_time"])
        if r["spk"] in PARTICIPANT_NAMES:
            if e > s:
                cur.append((s, e))
        else:
            if cur:
                groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


# ---- candidate rules: each returns a number of segments for one participant ----------
def rule_B(groups):
    """long response kept whole; short ones merged (span-based); leftover <5s dropped."""
    n = 0
    for g in groups:
        ps = pe = None
        for s, e in g:
            if e - s >= MIN:
                ps = pe = None
                n += 1
            else:
                if ps is None:
                    ps, pe = s, e
                else:
                    pe = e
                if pe - ps >= MIN:
                    n += 1
                    ps = pe = None
    return n


def rule_C(groups):
    """as B, but the merged length is the SUM of speech durations (pauses not counted)."""
    n = 0
    for g in groups:
        acc = 0.0
        for s, e in g:
            d = e - s
            if d >= MIN:
                acc = 0.0
                n += 1
            else:
                acc += d
                if acc >= MIN:
                    n += 1
                    acc = 0.0
    return n


def rule_D(groups):
    """long response cut into floor(d/5) chunks (tail dropped); short ones merged (span)."""
    n = 0
    for g in groups:
        ps = pe = None
        for s, e in g:
            d = e - s
            if d >= MIN:
                ps = pe = None
                n += int(d // MIN)
            else:
                if ps is None:
                    ps, pe = s, e
                else:
                    pe = e
                if pe - ps >= MIN:
                    n += 1
                    ps = pe = None
    return n


def rule_E(groups):
    """duration accumulator with carry inside a group: long turns chunked, remainder carried."""
    n = 0
    for g in groups:
        acc = 0.0
        for s, e in g:
            acc += e - s
            k = int(acc // MIN)
            n += k
            acc -= k * MIN
    return n


def rule_F(groups_all):
    """upper-bound style: floor(total participant speech / 5), ignoring interviewer turns."""
    total = sum(e - s for g in groups_all for s, e in g)
    return int(total // MIN)


def rule_A(df, pid, split):
    """your current code, imported unchanged (sanity check: must equal 11908 in total)."""
    return len(build_participant_segments(df, pid, split, 0, 0, min_segment_sec=MIN, max_segments=None))


RULES = {
    "A current code (whole long resp; 5.0s cut of merged)": None,
    "B long whole + merge short, span, drop leftover": rule_B,
    "C same as B, merged length = sum of speech time": rule_C,
    "D long resp cut into 5s chunks + merge short": rule_D,
    "E accumulate w/ carry inside a turn-group": rule_E,
    "F floor(total participant speech / 5s)": rule_F,
}


def read_transcript(cfg, loader, pid):
    """Read the cached transcript directly (no zip access needed once it is cached)."""
    import pandas as pd

    path = Path(cfg["cache_dir"]) / "transcripts" / f"{pid}_TRANSCRIPT.csv"
    if not path.exists():
        return loader.load_transcript(pid)
    df = pd.read_csv(path, sep="\t")
    return df.rename(columns={c: c.lower().strip() for c in df.columns})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    loader = DAICWOZLoader(cfg["dataset_root"], cfg["cache_dir"])

    counts = {name: Counter() for name in RULES}
    speaker_values = Counter()
    per_pid_A = {}
    scrub_rows = Counter()
    bad_rows = Counter()
    total_speech = {}

    for split in ("train", "dev", "test"):
        for pid in participant_ids_for_split(cfg, split):
            df = read_transcript(cfg, loader, int(pid))
            speaker_values.update(df["speaker"].astype(str).str.strip().str.lower().tolist())
            bad_rows["nan_time"] += int(df[["start_time", "stop_time"]].isna().any(axis=1).sum())
            bad_rows["end<=start"] += int((df["stop_time"] <= df["start_time"]).sum())
            scrub_rows[split] += int(df["value"].astype(str).str.contains("scrubbed", case=False).sum())
            groups = groups_of_participant_turns(df)
            total_speech[pid] = sum(e - s for g in groups for s, e in g)
            for name, fn in RULES.items():
                if fn is None:
                    n = rule_A(df, int(pid), split)
                    per_pid_A[pid] = n
                else:
                    n = fn(groups)
                counts[name][split] += n

    print("\nspeaker labels found in transcripts:", dict(speaker_values))
    print("rows with NaN time:", bad_rows["nan_time"], " rows with stop<=start:", bad_rows["end<=start"])
    print("rows containing 'scrubbed' (anonymised/muted text):", dict(scrub_rows))

    print("\n" + "=" * 100)
    print(f"{'rule':56s}{'train':>8s}{'dev':>8s}{'test':>8s}{'total':>9s}   sum|diff|")
    print("=" * 100)
    print(f"{'PAPER':56s}{PAPER['train']:8d}{PAPER['dev']:8d}{PAPER['test']:8d}{sum(PAPER.values()):9d}")
    for name in RULES:
        c = counts[name]
        tot = sum(c[s] for s in PAPER)
        sd = sum(abs(c[s] - PAPER[s]) for s in PAPER)
        print(f"{name:56s}{c['train']:8d}{c['dev']:8d}{c['test']:8d}{tot:9d}   {sd}")
    print("=" * 100)
    print("Ratios (rule / paper) per split, to see whether any rule is a uniform rescaling:")
    for name in RULES:
        c = counts[name]
        print(f"  {name:56s} " + "  ".join(f"{s}={c[s] / PAPER[s]:.3f}" for s in PAPER))

    zero = [p for p, n in per_pid_A.items() if n == 0]
    print("\nparticipants with 0 segments under current code:", zero)
    for p in zero:
        df = read_transcript(cfg, loader, int(p))
        print(f"\n--- transcript of participant {p}: {len(df)} rows; columns={list(df.columns)}")
        print(df.head(12).to_string())
        print("speaker value counts:", df['speaker'].value_counts().to_dict())

    tot_sp = np.array(list(total_speech.values()))
    print(f"\ntotal participant speech time per participant (s): min={tot_sp.min():.0f} "
          f"median={np.median(tot_sp):.0f} mean={tot_sp.mean():.0f} max={tot_sp.max():.0f}")
    print(f"whole corpus participant speech = {tot_sp.sum() / 3600:.2f} h  "
          f"(13386 segments x 5 s = {13386 * 5 / 3600:.2f} h)")


if __name__ == "__main__":
    main()
