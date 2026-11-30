#!/usr/bin/env python
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/inzi15/ReBound/src")
from rebound.metrics import temporal_metrics

MANIFEST = Path("/media/NAS/DATASET/inzi15_features_cache/AV_FABLE_LAVDF/manifests/test.jsonl")
PRED_DIR = Path("/media/NAS/DATASET/inzi15_features_cache/AV_FABLE_LAVDF/predictions")
OUT_JSON = Path("/media/NAS/DATASET/inzi15_features_cache/AV_FABLE_LAVDF/LAVDF_AVFABLE_CANONICAL_RESULTS.json")

rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
test_npz = np.load(PRED_DIR / "test.npz", allow_pickle=True)

vid_ids = list(test_npz["video_ids"])
id_to_idx = {str(v): i for i, v in enumerate(vid_ids)}

def extract_props(track):
    offs = test_npz[f"{track}_offsets"]
    props = test_npz[f"{track}_proposals"]  # (start, end, conf) -> ReBound expects (conf, start, end)
    out = []
    for r in rows:
        idx = id_to_idx[r["sample_id"]]
        s, e = int(offs[idx]), int(offs[idx + 1])
        chunk = props[s:e]
        if len(chunk):
            rebound_fmt = np.column_stack([chunk[:, 2], chunk[:, 0], chunk[:, 1]]).astype(np.float32)
        else:
            rebound_fmt = np.zeros((0, 3), dtype=np.float32)
        out.append(rebound_fmt)
    return out

v_props = extract_props("visual")
a_props = extract_props("audio")

# Joint proposals: merge visual + audio ranked by score
m_props = []
for vp, ap in zip(v_props, a_props):
    cat = np.vstack([vp, ap]) if len(vp) + len(ap) else np.zeros((0, 3), dtype=np.float32)
    m_props.append(cat)

def subset_eval(filter_fn, props_list, track_filter=None):
    sel_p, sel_g = [], []
    for r, p in zip(rows, props_list):
        if not filter_fn(r):
            continue
        evs = r["target"]["events"]
        if track_filter:
            gt = [[e["start"], e["end"]] for e in evs if e["track"] == track_filter]
        else:
            seen = set()
            gt = []
            for e in evs:
                k = (round(e["start"], 4), round(e["end"], 4))
                if k not in seen:
                    seen.add(k)
                    gt.append([e["start"], e["end"]])
        sel_p.append(p)
        sel_g.append(gt)
    return temporal_metrics(sel_p, sel_g)

results = {
    "A_to_A": subset_eval(lambda r: not r["modify_video"], a_props, "audio"),
    "V_to_V": subset_eval(lambda r: not r["modify_audio"], v_props, "visual"),
    "V_to_A_cross": subset_eval(lambda r: not r["modify_video"], v_props, "audio"),
    "A_to_V_cross": subset_eval(lambda r: not r["modify_audio"], a_props, "visual"),
    "MIXED_to_MIXED": subset_eval(lambda r: True, m_props, None),
}

OUT_JSON.write_text(json.dumps(results, indent=2))
print("Saved canonical AV-FABLE LAV-DF metrics to", OUT_JSON)
for k, v in results.items():
    print(f"{k:16s} AP@50={v['ap_pct']['0.5']:.2f}%  AP@75={v['ap_pct']['0.75']:.2f}%  AP@95={v['ap_pct']['0.95']:.2f}%  AR@100={v['ar_pct']['100']:.2f}%")
