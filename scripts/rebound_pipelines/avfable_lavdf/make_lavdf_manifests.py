#!/usr/bin/env python
import json
from collections import Counter
from pathlib import Path

LAVDF = Path("/media/NAS/DATASET/LAV-DF/LAV-DF")
OUT = Path("/media/NAS/DATASET/inzi15_features_cache/AV_FABLE_LAVDF/manifests")
OUT.mkdir(parents=True, exist_ok=True)

records = json.loads((LAVDF / "metadata.min.json").read_text())
print(f"Loaded LAV-DF metadata.min.json: {len(records):,} clips")

split_map = {"train": "train", "dev": "validation", "test": "test"}
buckets = {"train": [], "validation": [], "test": [], "calibration": []}
counts = Counter()

for idx, r in enumerate(records):
    rel = r["file"]
    sp = split_map.get(r["split"])
    if sp is None:
        continue
    fps = 25.0
    vframes = int(r.get("video_frames") or 0)
    dur = max(0.5, vframes / fps)
    ma = bool(r.get("modify_audio"))
    mv = bool(r.get("modify_video"))
    fp = r.get("fake_periods") or []
    events = []
    if ma:
        for s, e in fp:
            events.append({"track": "audio", "start": float(s), "end": float(e)})
    if mv:
        for s, e in fp:
            events.append({"track": "visual", "start": float(s), "end": float(e)})
    row = {
        "sample_id": Path(rel).with_suffix("").as_posix().replace("/", "_"),
        "feature_key": Path(rel).with_suffix("").as_posix(),
        "media_path": str(LAVDF / rel),
        "duration": round(dur, 4),
        "split": sp,
        "modify_audio": ma,
        "modify_video": mv,
        "target": {"is_forged": bool(ma or mv), "events": events},
    }
    buckets[sp].append(row)
    counts[sp] += 1
    if sp == "validation" and not (ma or mv) and len(buckets["calibration"]) < 256:
        buckets["calibration"].append({**row, "split": "calibration"})

for name, rows in buckets.items():
    p = OUT / f"{name}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {p.name}: {len(rows):,} rows")
