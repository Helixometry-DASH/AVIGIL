# ReBound: Real-Referenced Boundary Transfer for Sub-Frame Audio-Visual Deepfake Localization

**ReBound** transforms audio-visual temporal deepfake localization from coarse discrete frame classification into **continuous millisecond sub-frame regression**, breaking the 40ms video quantization wall while enabling zero-shot cross-modal transfer ($V \to A$ and $A \to V$) and eliminating dual-forgery modality cross-talk.

Evaluated across **4 large-scale benchmarks** (**354,558 evaluated test clips** completed + **1,146,760-clip AV-Deepfake1M** active): **LAV-DF**, **DDL-AV**, **ArEnAV (Arabic-English)**, and **AV-Deepfake1M**, plus head-to-head comparison against **AVIGIL** and **AV-FABLE (Qwen3-Omni + NFSR)**.

---

## 1. Core Model & 6 Key Contributions

1. **Continuous Sub-Frame Boundary Regression (`+69.26%` AP@95 on LAV-DF `V→V`):**
   - Standard video localizers operate on discrete 25 fps (40ms) grids, collapsing at strict $\text{IoU} \ge 0.95$.
   - ReBound predicts continuous millisecond boundary shifts $b_t = t + \Delta t \cdot a \tanh(u_t)$ with only **1,280** extra head parameters (`<0.002M`), achieving **88.66% AP@95** on LAV-DF `V→V` vs. AVIGIL (**19.40%**) and AV-FABLE (**0.08%** on its 250ms grid).
2. **Real-Referenced CCA Bottleneck ($\mathcal{M}_{\text{real}}$):**
   - Instead of dense cross-attention that memorizes source generator artifacts, ReBound learns a Canonical Correlation Analysis (CCA) manifold + conditional normalizing flows strictly on **genuine speech** (`train` genuine-only split), enabling zero-shot cross-modal transfer (`31.56%` AP@50 on LAV-DF `V→A`, `16.22%–19.62%` on DDL-AV, `23.60%` on ArEnAV).
3. **Multi-Scale Directional MMD Boundary Profile:**
   - Captures sharp acoustic/visual transition discontinuities across **80ms, 160ms, and 320ms** temporal kernels inside the shared 12-layer boundary transformer.
4. **Decoupled Private MoE Router (`100.00%` Dual-Forgery Modality Accuracy):**
   - Preserves dedicated unimodal forensic experts (**Route A**: AASIST Sinc-filter/graph audio expert @ 15.19ms + VideoMAEv2 spatial-temporal visual expert @ 40ms) alongside shared real-referenced routes (**Route B**: $B_a, B_v$ / **Route C**: Cross-modal TCN+BiGRU), eliminating the `-21.9%` to `-44.4%` dual-manipulation cross-talk collapse in dense attention baselines.
5. **Genuine-Calibrated EVT Tail Ranking:**
   - Ranks raw proposal scores against held-out genuine empirical tail bounds $q_{rj} = s_{rj} \cdot \frac{1 + \sum \mathbf{1}[G_{r,i} < s_{rj}]}{N+1}$, suppressing expressive-speech false positives without target tuning.
6. **Deduplicated Proposal-Level Fusion (`ReBound-Fuse`):**
   - Removes slot duplication (`[A, C, C]` $\to$ `A + C`) before Hard-NMS (`suppress()`), boosting unseen `V→A` on DDL-AV from `16.16%` $\to$ **`19.62%` AP@50** and `11.70%` $\to$ **`14.51%` AP@95**.

See [`ARCHITECTURE.md`](ARCHITECTURE.md), [`AVIGIL_VS_REBOUND.md`](AVIGIL_VS_REBOUND.md), and [`V_TO_A_CROSSMODAL_TRANSFER_ANALYSIS.md`](V_TO_A_CROSSMODAL_TRANSFER_ANALYSIS.md) for full mathematical derivations and linguistic/physical analyses.

---

## 2. Master Benchmark Results Summary

Full tables (all 5 protocols, `MIX→MIX` `A-only / V-only / AV` sub-splits, and all 7 ablation dimensions) are in **[`EXPERIMENT_PROGRESS_AND_RESULTS.md`](EXPERIMENT_PROGRESS_AND_RESULTS.md)**.

| Dataset | Test Scale | Split | AVIGIL (AP@95) | AV-FABLE (AP@95) | ReBound Joint (AP@95) | ReBound Router (AP@95) | **ReBound-Fuse (AP@95)** |
|---|---|---|---|---|---|---|---|
| **LAV-DF** | 52,924 | `A→A` / `V→V` / `MIX→MIX` | 80.37 / 19.40 / 61.23 | 77.36 / 0.08 / 52.42 | 89.79 / 88.70 / 89.07 | 90.21 / 88.66 / 91.26 | **90.21 / 88.66 / 92.30** |
| **DDL-AV** | 224,498 | `A→A` / `V→V` / `MIX→MIX` | 9.95 / 8.71 / 5.26 | — | 20.86 / 42.85 / 25.91 | 20.86 / 42.85 / 31.39 | **20.86 / 42.85 / 32.85** |
| **ArEnAV** | 77,136 | `A→A` / `V→V` / `MIX→MIX` | — | — | 93.28 / 22.60 / 73.46 | 93.28 / 22.60 / 73.47 | **93.28 / 22.60 / 74.12** |
| **AV1M** | 56,875 *(val)* + 343,240 *(test)* | All 5 + Codabench | — | — | **Running (`S04_pca`+)** | **Running** | — |

---

## 3. Dataset, Cache, and Checkpoint Locations (Do Not Re-Download)

All heavy datasets, feature caches (`regions2`, `reference_inputs`, `evidence`), AV-HuBERT speech banks, and pretrained `.pt` checkpoints are stored on shared NAS and lab servers (`dash10` / `dash12`). **Model weights are not uploaded to Git** — see **[`CACHE_AND_CHECKPOINTS.md`](CACHE_AND_CHECKPOINTS.md)** for exact paths.

| Dataset | Server | Raw Data & NAS Feature Cache Path | Checkpoints & Reproduction Bundle |
|---|---|---|---|
| **LAV-DF** | `dash10` (`10.201.135.103`) | `/media/NAS/DATASET/LAV-DF/LAV-DF`<br>`/media/NAS/DATASET/inzi15_features_cache/ReBound/cache` | `/home/inzi15/ReBound/runs/{seed41,mixed_seed41}` |
| **DDL-AV** | `dash10` (`10.201.135.103`) | `/media/NAS/DATASET/inzi15_features_cache/DDLAV/{data,bank,cache}` | `/home/inzi15/DDLAV/runs/ddlav_100pct`<br>`/home/inzi15/rebound_avigil_ddlav_100pct_bundle.zip` |
| **ArEnAV** | `dash12` (`10.201.135.94`) | `/media/NAS/DATASET/ArEnAV`<br>`/media/NAS/DATASET/inzi15_features_cache/ArEnAV` | `/home/inzi15/ReBound/runs/arenav_100pct`<br>`/home/inzi15/rebound_arenav_100pct_bundle.zip` |
| **AV-Deepfake1M** | `dash10` + `dash12` | `/media/NAS/DATASET/AV-Deepfake1M/orginal`<br>`/media/NAS/DATASET/inzi15_features_cache/AV1M` | `/media/NAS/DATASET/inzi15_features_cache/AV1M/runs/av1m_100pct` |
| **AV-FABLE (LAV-DF)** | `dash10` (`10.201.135.103`) | `/media/NAS/DATASET/inzi15_features_cache/qwen3_omni_encoders`<br>`/media/NAS/DATASET/inzi15_features_cache/AV_FABLE_LAVDF` | `/media/NAS/DATASET/inzi15_features_cache/AV_FABLE_LAVDF/runs/nfsr_lavdf` |

---

## 4. How to Run Training, Testing & Submissions

### Environment Setup
```bash
conda activate cvpr
export PYTHONPATH=/home/inzi15/ReBound/src
```

### Step-by-Step ReBound Pipeline (Works Identically Across All 4 Datasets)
Replace `$CFG` with:
- LAV-DF: `configs/server.json`
- DDL-AV: `configs/ddlav_100pct.json`
- ArEnAV: `configs/arenav_100pct.json`
- AV-Deepfake1M: `configs/av1m_100pct.json`

```bash
# 1. Zero-leakage manifests & feature preparation
python -m rebound.cli prepare --config $CFG --execute
torchrun --standalone --nproc_per_node=2 -m rebound.cli extract --config $CFG --execute
torchrun --standalone --nproc_per_node=2 -m rebound.cli reference-inputs --config $CFG --execute

# 2. Genuine real-reference manifold & boundary pretraining
python -m rebound.cli fit-pca --config $CFG --execute
python -m rebound.cli fit-cca --config $CFG --execute
torchrun --standalone --nproc_per_node=2 -m rebound.cli train-genuine --config $CFG --execute --resume
torchrun --standalone --nproc_per_node=2 -m rebound.cli cache-evidence --config $CFG --execute
torchrun --standalone --nproc_per_node=2 -m rebound.cli fit-transport --config $CFG --execute --resume
torchrun --standalone --nproc_per_node=2 -m rebound.cli pretrain-boundary --config $CFG --execute --resume

# 3. Private experts, cross-modal heads & genuine EVT calibration
for SRC in audio_source visual_source mixed_source; do
  torchrun --standalone --nproc_per_node=2 -m rebound.cli train-experts --config $CFG --source $SRC --execute --resume
  python -m rebound.cli train-crossmodal --config $CFG --source $SRC --execute
  python -m rebound.cli calibrate --config $CFG --source $SRC --execute
done

# 4. Strict 5-Protocol Evaluation (A->A, V->V, V->A, A->V, MIXED->MIXED)
for PAIR in "audio_source A" "visual_source V" "visual_source A" "audio_source V" "mixed_source MIXED"; do
  set -- $PAIR
  torchrun --standalone --nproc_per_node=2 -m rebound.cli prepare-test --config $CFG --source $1 --target $2 --execute
  torchrun --standalone --nproc_per_node=2 -m rebound.cli infer --config $CFG --source $1 --target $2 --execute
  python -m rebound.cli evaluate --config $CFG --source $1 --target $2 --execute
done
```

### Ablation & Baseline Runners
- **Proposal-Level Fusion Ablation (`ReBound-Fuse` E0–E4 + Oracle Recall):**
  `python scripts/rebound_pipelines/run_ddlav_fusion_ablation.py`
- **AV-Deepfake1M Automated Master + Codabench (`prediction.zip` & `submission.csv`):**
  `scripts/rebound_pipelines/run_av1m_100pct_master.sh` + `scripts/rebound_pipelines/generate_codabench_submission.py`
- **AV-FABLE Baseline on LAV-DF (`avfable` isolated conda env):**
  `scripts/rebound_pipelines/avfable_lavdf/` (`make_lavdf_manifests.py` → `extract_lavdf_qwen3_omni.py` → `nfsr.training` → `nfsr.inference` → `eval_lavdf_canonical.py`)
