#!/usr/bin/env python
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

RAW_BASE = Path("/media/NAS/DATASET/AV-Deepfake1M/orginal")
OUT_BASE = Path("/media/NAS/DATASET/inzi15_features_cache/AV1M")
DATA_LINKS = OUT_BASE / "data_links"
BANK_DIR = OUT_BASE / "bank"

GROUP = {(0, 0): "Real", (1, 0): "A-only", (0, 1): "V-only", (1, 1): "AV"}
SETS = {
    "audio_source": {"Real", "A-only"},
    "visual_source": {"Real", "V-only"},
    "mixed_source": {"Real", "A-only", "V-only", "AV"},
}

def merge(spans):
    spans = sorted((float(s), float(e)) for s, e in spans)
    out = []
    for s, e in spans:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [[a, b] for a, b in out]

def speaker_is_dev(file_rel: str) -> bool:
    spk = file_rel.split("/")[0]
    h = int(hashlib.md5(spk.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 20) == 0  # deterministic 5% speaker-disjoint dev split

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("list", "manifests"), required=True)
    args = ap.parse_args()

    OUT_BASE.mkdir(parents=True, exist_ok=True)
    DATA_LINKS.mkdir(parents=True, exist_ok=True)
    for split, target in [
        ("train", RAW_BASE / "train" / "extracted" / "train"),
        ("val", RAW_BASE / "val" / "extracted" / "val"),
    ]:
        link = DATA_LINKS / split
        if not link.exists():
            link.symlink_to(target)

    print("Loading AV-Deepfake1M train & val metadata...")
    train_recs = json.loads((RAW_BASE / "train_metadata.json").read_text())
    val_recs = json.loads((RAW_BASE / "val_metadata.json").read_text())
    print(f"Loaded train={len(train_recs):,}, val={len(val_recs):,}")

    if args.mode == "list":
        files = [f"train/{r['file']}" for r in train_recs] + [f"val/{r['file']}" for r in val_recs]
        (OUT_BASE / "full_files.json").write_text(json.dumps(files))
        print(f"Wrote full_files.json: {len(files):,} clips")
        return

    manifests_dir = OUT_BASE / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    kept, missing = [], 0
    for src_split, recs in [("train", train_recs), ("val", val_recs)]:
        for r in recs:
            rel = f"{src_split}/{r['file']}"
            feat = BANK_DIR / Path(rel).with_suffix("") / "features.npz"
            if not feat.is_file():
                missing += 1
                continue
            af = r.get("audio_fake_segments") or []
            vf = r.get("visual_fake_segments") or []
            ma = 1 if af else 0
            mv = 1 if vf else 0
            grp = GROUP[(ma, mv)]
            if src_split == "val":
                out_split = "test"
            else:
                out_split = "val" if speaker_is_dev(r["file"]) else "train"
            kept.append({
                "file": rel,
                "split": out_split,
                "video_frames": int(r.get("video_frames") or 0),
                "original": f"{src_split}_{Path(r.get('original') or r['file']).parent.as_posix().replace('/', '_')}",
                "modify_audio": ma,
                "modify_video": mv,
                "audio_fake_periods": af,
                "visual_fake_periods": vf,
                "fake_periods": merge(af + vf),
                "_group": grp,
                "_video_path": str(DATA_LINKS / rel),
                "_features_path": str(feat),
            })

    meta = [{k: v for k, v in r.items() if not k.startswith("_")} for r in kept]
    (OUT_BASE / "rebound_metadata.json").write_text(json.dumps(meta))
    print(f"rebound_metadata.json: {len(meta):,} valid clips (missing bank={missing:,})")

    plan = {
        ("train", "audio_source"): "train_audio_source.csv",
        ("train", "visual_source"): "train_visual_source.csv",
        ("train", "mixed_source"): "train_mixed_source.csv",
        ("dev", "audio_source"): "dev_audio_source.csv",
        ("dev", "visual_source"): "dev_visual_source.csv",
        ("dev", "mixed_source"): "dev_mixed_source.csv",
        ("test", "audio_source"): "test_A_only.csv",
        ("test", "visual_source"): "test_V_only.csv",
        ("test", "mixed_source"): "test_mixed.csv",
    }
    fields = ("split", "group", "video_path", "features_path", "modify_audio", "modify_video")
    for (split, source), name in sorted(plan.items()):
        want = "val" if split == "dev" else split
        rows = [r for r in kept if r["split"] == want and r["_group"] in SETS[source]]
        path = manifests_dir / name
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({
                    "split": split,
                    "group": r["_group"],
                    "video_path": r["_video_path"],
                    "features_path": r["_features_path"],
                    "modify_audio": r["modify_audio"],
                    "modify_video": r["modify_video"],
                })
        counts = dict(Counter(r["_group"] for r in rows))
        print(f"  {name:28s} {len(rows):8,}  {counts}")

if __name__ == "__main__":
    main()
