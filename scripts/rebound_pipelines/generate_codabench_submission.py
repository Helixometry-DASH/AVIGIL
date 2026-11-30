#!/usr/bin/env python
import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/home/inzi15/ReBound/src")
from rebound.io import load_config
from rebound.inference import Predictor
from rebound.extract_batched import extract as extract_regions
from rebound.media import build_reference_inputs
from rebound.pipeline import cache_evidence

NAS_AV1M = Path("/media/NAS/DATASET/inzi15_features_cache/AV1M")
OUT_DIR = NAS_AV1M / "codabench_submission"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prep_list", "infer", "pack"), required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_parts = OUT_DIR / "parts"
    pred_parts.mkdir(parents=True, exist_ok=True)

    test_files = [l.strip() for l in Path("/media/NAS/DATASET/AV-Deepfake1M/orginal/test_files.txt").read_text().splitlines() if l.strip()]

    if args.mode == "prep_list":
        test_link = NAS_AV1M / "data_links" / "test_codabench"
        if not test_link.exists():
            test_link.symlink_to("/media/NAS/DATASET/AV-Deepfake1M/orginal/test/extracted/test")
        files = [f"test_codabench/{fn}" for fn in test_files]
        (NAS_AV1M / "test_codabench_files.json").write_text(json.dumps(files))
        print(f"Prepared test_codabench_files.json: {len(files):,} clips")
        return

    cfg = load_config("/home/inzi15/ReBound/configs/av1m_100pct.json")
    cfg = dict(cfg)
    cfg["workspace"] = str(NAS_AV1M / "runs" / "av1m_100pct")
    bank_root = NAS_AV1M / "test_bank"

    rows = []
    for fn in test_files:
        rel = f"test_codabench/{fn}"
        feat = bank_root / Path(rel).with_suffix("") / "features.npz"
        if not feat.is_file():
            continue
        rows.append({
            "file": rel,
            "orig_name": fn,
            "video_path": str(NAS_AV1M / "data_links" / rel),
            "features_path": str(feat),
            "split": "test",
            "modify_audio": False,
            "modify_video": False,
            "fake_periods": [],
        })

    if args.mode == "infer":
        device = torch.device("cuda:0")
        extract_regions(cfg, rows, device, args.rank, args.world)
        build_reference_inputs(cfg, rows, args.rank, args.world)
        # Note: cache_evidence uses Runtime; run single-rank or shard inference directly
        predictor = Predictor(cfg, "mixed_source", device)
        shard = rows[args.rank::args.world]
        for idx, row in enumerate(shard, 1):
            out_json = pred_parts / f"{Path(row['orig_name']).stem}.json"
            if out_json.exists():
                continue
            routes = predictor.routes(row)
            props = predictor.combine(routes)
            valid = props[props[:, 0] >= 0]
            out_json.write_text(json.dumps({
                "file": row["orig_name"],
                "proposals": valid.tolist(),
            }))
            if idx % 500 == 0 or idx == len(shard):
                print(f"[rank {args.rank}] {idx}/{len(shard)} inferred", flush=True)
        return

    if args.mode == "pack":
        tfl_json = {}
        dfd_lines = []
        csv_rows = []
        for fn in test_files:
            p = pred_parts / f"{Path(fn).stem}.json"
            if p.exists():
                props = json.loads(p.read_text()).get("proposals", [])
            else:
                props = []
            max_score = max((float(x[0]) for x in props), default=0.0)
            tfl_json[fn] = [[float(x[0]), float(x[1]), float(x[2])] for x in props]
            dfd_lines.append(f"{fn} {max_score:.6f}")
            csv_rows.append((fn, f"{max_score:.6f}", json.dumps([[round(float(x[1]), 4), round(float(x[2]), 4), round(float(x[0]), 6)] for x in props])))

        p_json = OUT_DIR / "prediction.json"
        p_txt = OUT_DIR / "prediction.txt"
        p_csv = OUT_DIR / "submission.csv"
        p_zip = OUT_DIR / "prediction.zip"

        p_json.write_text(json.dumps(tfl_json))
        p_txt.write_text("\n".join(dfd_lines) + "\n")
        with p_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "score", "fake_segments"])
            w.writerows(csv_rows)
        with zipfile.ZipFile(p_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(p_json, arcname="prediction.json")
            zf.write(p_txt, arcname="prediction.txt")
        print(f"Packed {len(test_files):,} test clips -> {p_zip} & {p_csv}")

if __name__ == "__main__":
    main()
