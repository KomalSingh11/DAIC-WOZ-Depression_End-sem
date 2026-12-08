"""STEP 1 - read-only sanity check of cached features, labels and splits.

Nothing is modified (no dataset access except reading the split CSVs).
Writes one report file: outputs/metrics/feature_validation.json

Usage (from project root, venv active):
    python scripts/validate_features.py --config config.yaml
    python scripts/validate_features.py --config config.yaml --reps speech sine_F1F2F3
    python scripts/validate_features.py --config config.yaml --limit 300   # quick test
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_split_csv  # noqa: E402
from src.data.loader import DAICWOZLoader  # noqa: E402

PAPER_SEGMENTS = {"train": 7255, "dev": 2548, "test": 3583}
PAPER_PARTICIPANTS = {"train": 107, "dev": 35, "test": 47}


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def load_expected_labels(cfg):
    """PHQ-8 >= threshold -> 1, exactly as extract_features.py does it."""
    loader = DAICWOZLoader(cfg["dataset_root"], cfg["cache_dir"])
    thr = int(cfg["phq8_threshold"])
    pid2label, pid2split, pid2score = {}, {}, {}
    per_split_pids = defaultdict(list)
    for split in ("train", "dev", "test"):
        labels = loader.load_labels(resolve_split_csv(cfg, split))
        for pid, meta in labels.items():
            pid = int(pid)
            if pid in pid2split:
                print(f"[FAIL] participant {pid} appears in more than one split CSV")
            pid2split[pid] = split
            pid2score[pid] = int(meta["phq8_score"])
            pid2label[pid] = 1 if int(meta["phq8_score"]) >= thr else 0
            per_split_pids[split].append(pid)
    return pid2label, pid2split, pid2score, per_split_pids


def check_segments_json(cfg, pid2split):
    section("A. segments.json (segmentation output)")
    p = Path(cfg["cache_dir"]) / "segments.json"
    if not p.exists():
        print("[FAIL] segments.json not found:", p)
        return None
    segs = json.load(open(p))["segments"]
    print("total segments:", len(segs))
    by_split = Counter(s["split"] for s in segs)
    print(f"{'split':6s} {'mine':>7s} {'paper':>7s} {'diff':>7s}")
    for sp in ("train", "dev", "test"):
        print(f"{sp:6s} {by_split[sp]:7d} {PAPER_SEGMENTS[sp]:7d} {by_split[sp] - PAPER_SEGMENTS[sp]:+7d}")
    print(f"{'total':6s} {len(segs):7d} {sum(PAPER_SEGMENTS.values()):7d} "
          f"{len(segs) - sum(PAPER_SEGMENTS.values()):+7d}")

    dur = np.array([s["end"] - s["start"] for s in segs])
    print("\nsegment duration (s): min=%.2f  median=%.2f  mean=%.2f  max=%.2f" %
          (dur.min(), np.median(dur), dur.mean(), dur.max()))
    for thr in (10, 20, 30, 60):
        print(f"  segments longer than {thr:>2d}s: {(dur > thr).sum():6d}  ({100 * (dur > thr).mean():.1f}%)")

    per_pid = Counter(s["participant_id"] for s in segs)
    for sp in ("train", "dev", "test"):
        n_p = len({p for p in per_pid if pid2split.get(p) == sp})
        print(f"participants with >=1 segment in {sp}: {n_p} (paper: {PAPER_PARTICIPANTS[sp]})")
    missing = [p for p in pid2split if p not in per_pid]
    print("participants with ZERO segments:", missing if missing else "none")
    return segs


def check_rep(rep, cfg, pid2label, pid2split, seg_keys, limit):
    section(f"B. features: {rep}")
    feat_dir = Path(cfg["cache_dir"]) / "features"
    idx = feat_dir / f"index_{rep}.json"
    if not idx.exists():
        print("[FAIL] missing index:", idx)
        return {"rep": rep, "ok": False}
    items = json.load(open(idx))["items"]
    if limit:
        items = items[:limit]
    print("index items:", len(items))

    shapes = Counter()
    nonfinite = defaultdict(list)
    bad_load, label_mismatch, split_mismatch, pid_mismatch = [], [], [], []
    norms, voiced_frac, dup = [], [], Counter()
    fvtc_zero, fvtc_out_of_range = [], []
    seen_keys = set()

    for it in items:
        try:
            d = np.load(it["path"])
            emb, fv, fm = d["embedding"], d["fvtc"], d["formants"]
            lab, pid, sid = int(d["label"][0]), int(d["participant_id"][0]), int(d["segment_id"][0])
        except Exception as exc:  # noqa: BLE001
            bad_load.append((it["path"], str(exc)))
            continue

        key = (int(it["participant_id"]), int(it["segment_id"]))
        seen_keys.add(key)
        shapes[(tuple(emb.shape), tuple(fv.shape), (fm.shape[1] if fm.ndim == 2 else fm.shape))] += 1

        for name, arr in (("embedding", emb), ("fvtc", fv), ("formants", fm)):
            if not np.all(np.isfinite(arr)):
                nonfinite[name].append(key)

        if np.all(np.isfinite(emb)):
            norms.append(float(np.linalg.norm(emb)))
            dup[np.round(emb, 5).tobytes()] += 1

        if np.all(np.isfinite(fv)):
            if not np.any(fv):
                fvtc_zero.append(key)
            if np.abs(fv).max() > 1.001:
                fvtc_out_of_range.append(key)

        if fm.ndim == 2 and fm.shape[0] > 0:
            voiced_frac.append(float((fm[:, 0] > 0).mean()))

        if lab != int(it["label"]) or lab != pid2label.get(pid, -99):
            label_mismatch.append(key)
        if pid != int(it["participant_id"]) or sid != int(it["segment_id"]):
            pid_mismatch.append(key)
        if it["split"] != pid2split.get(pid):
            split_mismatch.append(key)

    print("\n-- shapes  (embedding, fvtc, n_formants)  : count")
    for k, v in shapes.most_common():
        print("  ", k, ":", v)

    print("\n-- NaN / Inf")
    if not nonfinite:
        print("   none found in embedding / fvtc / formants")
    for name, keys in nonfinite.items():
        print(f"   [FAIL] {name}: {len(keys)} files, first (pid,seg): {keys[:8]}")
    if bad_load:
        print(f"   [FAIL] {len(bad_load)} unreadable files, e.g. {bad_load[:2]}")

    if norms:
        n = np.array(norms)
        print("\n-- embedding L2 norm (Resemblyzer d-vectors should be ~1.0): "
              f"min={n.min():.4f} mean={n.mean():.4f} max={n.max():.4f}")
    if dup:
        top = dup.most_common(3)
        n_unique = len(dup)
        n_total = sum(dup.values())
        print(f"-- unique embeddings: {n_unique}/{n_total};  "
              f"largest identical group = {top[0][1]} files")
        if top[0][1] > 5:
            print("   [WARN] many identical embeddings -> Resemblyzer probably got silence/empty audio "
                  "for those segments")

    print(f"\n-- FVTC all zeros: {len(fvtc_zero)} files "
          f"| FVTC |value|>1.001: {len(fvtc_out_of_range)} files")
    if voiced_frac:
        v = np.array(voiced_frac)
        print(f"-- F1 non-zero (voiced) frame fraction: mean={v.mean():.3f}  min={v.min():.3f}  "
              f"segments with <5% voiced: {(v < 0.05).sum()}  with 0%: {(v == 0).sum()}")

    print("\n-- label / split consistency")
    print(f"   label mismatches: {len(label_mismatch)}   split mismatches: {len(split_mismatch)}"
          f"   id mismatches: {len(pid_mismatch)}")

    if seg_keys is not None and not limit:
        missing = seg_keys - seen_keys
        print(f"   segments in segments.json without a feature file for {rep}: {len(missing)}")

    # label balance at segment level (this is what accuracy is computed on)
    print("\n-- class balance (segment level)")
    bal = defaultdict(lambda: [0, 0])
    for it in items:
        bal[it["split"]][int(it["label"])] += 1
    for sp in ("train", "dev", "test"):
        c, dpr = bal[sp]
        tot = c + dpr
        if tot:
            print(f"   {sp:5s} control={c:5d} depressed={dpr:5d}  -> control fraction={c / tot:.3f}")

    ok = not nonfinite and not bad_load and not label_mismatch and not split_mismatch and not pid_mismatch
    print(f"\n>>> {rep}: {'PASS' if ok else 'FAIL (see above)'}")
    return {
        "rep": rep, "ok": bool(ok), "n_items": len(items),
        "shapes": {str(k): v for k, v in shapes.items()},
        "nonfinite": {k: [list(x) for x in v] for k, v in nonfinite.items()},
        "n_fvtc_all_zero": len(fvtc_zero), "fvtc_all_zero": [list(x) for x in fvtc_zero],
        "n_unique_embeddings": len(dup),
        "largest_identical_embedding_group": dup.most_common(1)[0][1] if dup else 0,
        "label_mismatch": len(label_mismatch), "split_mismatch": len(split_mismatch),
    }


def check_labels(pid2label, pid2score, per_split_pids):
    section("C. participants / labels / splits (from the CSVs)")
    for sp in ("train", "dev", "test"):
        pids = per_split_pids[sp]
        n_dep = sum(pid2label[p] for p in pids)
        print(f"{sp:5s} participants={len(pids):3d} (paper {PAPER_PARTICIPANTS[sp]})  "
              f"depressed={n_dep:3d}  control={len(pids) - n_dep:3d}")
    print("total participants:", len(pid2label), "(paper 189)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--reps", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0, help="only check first N items per rep (quick test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    reps = args.reps or list(cfg["representations"])

    pid2label, pid2split, pid2score, per_split_pids = load_expected_labels(cfg)
    check_labels(pid2label, pid2score, per_split_pids)
    segs = check_segments_json(cfg, pid2split)
    seg_keys = {(int(s["participant_id"]), int(s["segment_id"])) for s in segs} if segs else None

    results = [check_rep(r, cfg, pid2label, pid2split, seg_keys, args.limit) for r in reps]

    section("SUMMARY")
    for r in results:
        print(f"{r['rep']:12s} {'PASS' if r.get('ok') else 'FAIL'}")
    out = Path(cfg["output_dir"]) / "metrics" / "feature_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out, "w"), indent=2)
    print("\nreport written to:", out)


if __name__ == "__main__":
    main()
