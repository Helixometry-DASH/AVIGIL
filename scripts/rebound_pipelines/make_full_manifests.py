#!/usr/bin/env python
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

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

def main():
    data = Path("/home/inzi15/DDLAV/data")
    bank = Path("/home/inzi15/DDLAV/bank")
    out = Path("/home/inzi15/DDLAV")
    manifests_dir = out / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    print("Loading full metadata.min.json...")
    records = json.loads((data / "metadata.min.json").read_text())
    print(f"Total raw records: {len(records):,}")

    kept, missing = [], 0
    for r in records:
        rel = r["file"]
        feat = bank / Path(rel).with_suffix("") / "features.npz"
        if not feat.is_file():
            missing += 1
            continue
        ma = 1 if r["audio_fake_periods"] else 0
        mv = 1 if r["visual_fake_periods"] else 0
        grp = GROUP[(ma, mv)]
        kept.append({
            "file": rel,
            "split": r["split"],
            "video_frames": r["video_frames"],
            "original": None,
            "modify_audio": ma,
            "modify_video": mv,
            "audio_fake_periods": r["audio_fake_periods"],
            "visual_fake_periods": r["visual_fake_periods"],
            "fake_periods": merge(r["audio_fake_periods"] + r["visual_fake_periods"]),
            "_group": grp,
            "_video_path": str(data / rel),
            "_features_path": str(feat),
        })

    meta = [{k: v for k, v in r.items() if not k.startswith("_")} for r in kept]
    (out / "rebound_metadata.json").write_text(json.dumps(meta))
    print(f"rebound_metadata.json: {len(meta):,} valid clips (skipped {missing:,} unextracted)")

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
                    "modify_video": r["modify_video"]
                })
        counts = dict(Counter(r["_group"] for r in rows))
        print(f"  {name:28s} {len(rows):8,}  {counts}")

if __name__ == "__main__":
    main()
