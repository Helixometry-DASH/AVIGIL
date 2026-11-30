# Dataset, Cache, and Checkpoint Locations

Model weights (`.pt`) and large feature caches are **not committed to GitHub**. All files are preserved on shared NAS and lab servers (`dash10`, `dash12`).

---

## 1. Shared NAS Storage (`/media/NAS/DATASET/inzi15_features_cache/`)

Filesystem: `192.168.102.2:/pool/vol/data` mounted at `/media/NAS` on both `dash10` and `dash12`.

| Folder | Size / Contents | Used By |
|---|---|---|
| `ReBound/cache/` | 115 GB (`regions2`, `reference_inputs`, `evidence_seed41`) | LAV-DF (symlinked at `/home/inzi15/ReBound/cache` on `dash10`) |
| `DDLAV/data/` | 87 GB (`train_data`, `val_data`, `test_data`, `metadata.min.json`) | DDL-AV (symlinked at `/home/inzi15/DDLAV/data` on `dash10`) |
| `DDLAV/bank/` | 227 GB (AV-HuBERT speech/visual banks) | DDL-AV (symlinked at `/home/inzi15/DDLAV/bank` on `dash10`) |
| `DDLAV/cache/` | 233 GB (`regions2`, `reference_inputs`, `evidence`) | DDL-AV (symlinked at `/home/inzi15/DDLAV/cache` on `dash10`) |
| `DDLAV/runs/ddlav_100pct/{projected,crossmodal_features}` | 55 GB (symlinked into `/home/inzi15/DDLAV/runs/ddlav_100pct/`) | DDL-AV |
| `ArEnAV/` | Full manifests + `cache/{regions2,reference_inputs,evidence}` | ArEnAV (`dash12`) |
| `AV1M/` | `bank/` (796k clips), `cache/{regions2,reference_inputs,evidence}`, `test_bank/` (343k), `runs/av1m_100pct/`, `codabench_submission/` | AV-Deepfake1M (`dash10` + `dash12`) |
| `qwen3_omni_encoders/` | 4.7 GB (`Qwen/Qwen3-Omni-30B-A3B-Instruct` shard 1 + configs) | AV-FABLE LAV-DF |
| `AV_FABLE_LAVDF/` | `manifests/`, `features/`, `runs/nfsr_lavdf/{visual,audio}/best.pt`, `predictions/`, `LAVDF_AVFABLE_CANONICAL_RESULTS.json` | AV-FABLE LAV-DF |

### Raw Datasets on NAS (`/media/NAS/DATASET/`)
- **LAV-DF:** `/media/NAS/DATASET/LAV-DF/LAV-DF`
- **DDL-AV:** `/media/NAS/DATASET/DDLAV/original`
- **ArEnAV:** `/media/NAS/DATASET/ArEnAV`
- **AV-Deepfake1M:** `/media/NAS/DATASET/AV-Deepfake1M/orginal`

---

## 2. Server Checkpoints & Reproduction Bundles

### `dash10` (`10.201.135.103`)
- **LAV-DF Checkpoints:**
  - `/home/inzi15/ReBound/runs/seed41/` (`pca`, `cca`, `genuine`, `transport`, `boundary`, `syncnet`, `experts_*`, `crossmodal_*`, `dense_crossmodal_*`, `calibration_*.json`, `FINAL_RESULTS.json`)
  - `/home/inzi15/ReBound/runs/mixed_seed41/` (`experts_mixed_source`, `calibration_mixed_source.json`, `FINAL_RESULTS.json`)
- **DDL-AV Checkpoints & Bundle:**
  - `/home/inzi15/DDLAV/runs/ddlav_100pct/` (`pca`, `cca`, `genuine`, `transport`, `boundary`, `experts_{audio,visual,mixed}_source`, `crossmodal_{audio,visual,mixed}_source`, `calibration_*.json`, `inference_*`, `fusion_ablation_visual_source_to_A.json`)
  - `/home/inzi15/rebound_avigil_ddlav_100pct_bundle.zip` (928 MB)
- **VideoMAEv2 Backbone:** `/home/inzi15/ReBound/backbones/videomaev2-base`
- **AV-HuBERT Assets:** `/home/inzi15/DDLAV/avhubert`
- **Conda Environments:** `cvpr` (ReBound / AV1M / DDL-AV), `avfable` (isolated AV-FABLE + Qwen3-Omni)

### `dash12` (`10.201.135.94`)
- **ArEnAV Checkpoints & Bundle:**
  - `/home/inzi15/ReBound/runs/arenav_100pct/` (`pca`, `cca`, `genuine`, `transport`, `boundary`, `experts_{audio,visual,mixed}_source`, `crossmodal_mixed_source`, `calibration_*.json`, `inference_*`)
  - `/home/inzi15/rebound_arenav_100pct_bundle.zip` (3.6 GB)
- **AV-HuBERT Assets:** `/home/inzi15/ArEnAV/avhubert`
- **Conda Environment:** `cvpr`
