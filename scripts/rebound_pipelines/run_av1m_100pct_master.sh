#!/usr/bin/env bash
set -eo pipefail

# Single-instance lock so cron watchdog never spawns duplicates
exec 9>/tmp/av1m_master.lock
flock -n 9 || { echo "[$(date)] Already running, exiting."; exit 0; }

source /home/inzi15/miniconda3/etc/profile.d/conda.sh
conda activate cvpr

export PYTHONPATH=/home/inzi15/DDLAV:/home/inzi15/ReBound/src
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,7

NAS_AV1M="/media/NAS/DATASET/inzi15_features_cache/AV1M"
CFG="/home/inzi15/ReBound/configs/av1m_100pct.json"
LOG_DIR="/home/inzi15/av1m_pipeline/logs"
STAGE_DIR="/home/inzi15/av1m_pipeline/stages"
mkdir -p "$LOG_DIR" "$STAGE_DIR" "$NAS_AV1M/bank" "$NAS_AV1M/runs/av1m_100pct"

run_stage() {
  NAME="$1"
  shift
  if [ -f "$STAGE_DIR/${NAME}.done" ]; then
    echo "[$(date)] SKIP $NAME (already done)"
    return 0
  fi
  echo "[$(date)] >>> START $NAME"
  "$@"
  touch "$STAGE_DIR/${NAME}.done"
  echo "[$(date)] <<< DONE  $NAME"
}

# Stage 0: Generate full 803,520 clip list & data symlinks
run_stage "S00_list_files" python /home/inzi15/av1m_pipeline/prepare_av1m_manifests.py --mode list

# Stage 1: AV-HuBERT Speech Bank extraction on GPU 0 and GPU 7 (resumable: skips existing .npz)
if [ ! -f "$STAGE_DIR/S01_bank_extract.done" ]; then
  echo "[$(date)] >>> START S01_bank_extract (GPUs 0 & 7)"
  CUDA_VISIBLE_DEVICES=0 python /home/inzi15/DDLAV/extract_speech_bank.py \
    --root "$NAS_AV1M/data_links" \
    --subset "$NAS_AV1M/full_files.json" \
    --out "$NAS_AV1M/bank" \
    --assets /home/inzi15/DDLAV/avhubert \
    --rank 0 --world 2 > "$LOG_DIR/bank_gpu0.log" 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=7 python /home/inzi15/DDLAV/extract_speech_bank.py \
    --root "$NAS_AV1M/data_links" \
    --subset "$NAS_AV1M/full_files.json" \
    --out "$NAS_AV1M/bank" \
    --assets /home/inzi15/DDLAV/avhubert \
    --rank 1 --world 2 > "$LOG_DIR/bank_gpu7.log" 2>&1 &
  P1=$!
  wait $P0
  wait $P1
  touch "$STAGE_DIR/S01_bank_extract.done"
  echo "[$(date)] <<< DONE S01_bank_extract"
fi

# Stage 2: Build speaker-disjoint zero-leakage manifests + ReBound prepare
run_stage "S02_manifests" python /home/inzi15/av1m_pipeline/prepare_av1m_manifests.py --mode manifests
run_stage "S02b_prepare"  env CUDA_VISIBLE_DEVICES=0 python -m rebound.cli prepare --config "$CFG" --execute

# Stage 3: Region feature extraction & reference inputs (DDP 2 GPUs: 0 & 7)
run_stage "S03_extract"          torchrun --standalone --nproc_per_node=2 --master_port=29610 -m rebound.cli extract --config "$CFG" --execute
run_stage "S03b_ref_inputs"      torchrun --standalone --nproc_per_node=2 --master_port=29611 -m rebound.cli reference-inputs --config "$CFG" --execute

# Stage 4: Fit PCA & Real-Referenced CCA
run_stage "S04_pca"              env CUDA_VISIBLE_DEVICES=0 python -m rebound.cli fit-pca --config "$CFG" --execute
run_stage "S04b_cca"             env CUDA_VISIBLE_DEVICES=0 python -m rebound.cli fit-cca --config "$CFG" --execute

# Stage 5: Train Genuine Reference & Cache Evidence (DDP 2 GPUs)
run_stage "S05_genuine"          torchrun --standalone --nproc_per_node=2 --master_port=29612 -m rebound.cli train-genuine --config "$CFG" --execute --resume
run_stage "S05b_evidence"        torchrun --standalone --nproc_per_node=2 --master_port=29613 -m rebound.cli cache-evidence --config "$CFG" --execute

# Stage 6: Fit Transport & Pretrain Boundary Head (DDP 2 GPUs)
run_stage "S06_transport"        torchrun --standalone --nproc_per_node=2 --master_port=29614 -m rebound.cli fit-transport --config "$CFG" --execute --resume
run_stage "S06b_boundary"        torchrun --standalone --nproc_per_node=2 --master_port=29615 -m rebound.cli pretrain-boundary --config "$CFG" --execute --resume

# Stage 7: Train 3 Private Experts (one by one, DDP 2 GPUs)
for SRC in audio_source visual_source mixed_source; do
  run_stage "S07_expert_${SRC}" torchrun --standalone --nproc_per_node=2 --master_port=29616 -m rebound.cli train-experts --config "$CFG" --source "$SRC" --execute --resume
done

# Stage 8: Train Cross-Modal Heads & EVT Calibration (one by one)
for SRC in audio_source visual_source mixed_source; do
  run_stage "S08_cm_${SRC}"    env CUDA_VISIBLE_DEVICES=0 python -m rebound.cli train-crossmodal --config "$CFG" --source "$SRC" --execute
  run_stage "S08_cal_${SRC}"   env CUDA_VISIBLE_DEVICES=0 python -m rebound.cli calibrate --config "$CFG" --source "$SRC" --execute
done

# Stage 9: Full 5-Protocol Evaluation (A->A, V->V, V->A, A->V, MIXED->MIXED) + Sub-splits
for PAIR in "audio_source A" "visual_source V" "visual_source A" "audio_source V" "mixed_source MIXED"; do
  set -- $PAIR
  SRC="$1"
  TGT="$2"
  run_stage "S09_preptest_${SRC}_${TGT}" torchrun --standalone --nproc_per_node=2 --master_port=29617 -m rebound.cli prepare-test --config "$CFG" --source "$SRC" --target "$TGT" --execute
  run_stage "S09_infer_${SRC}_${TGT}"    torchrun --standalone --nproc_per_node=2 --master_port=29618 -m rebound.cli infer --config "$CFG" --source "$SRC" --target "$TGT" --execute
  run_stage "S09_eval_${SRC}_${TGT}"     env CUDA_VISIBLE_DEVICES=0 python -m rebound.cli evaluate --config "$CFG" --source "$SRC" --target "$TGT" --execute
done

# Mark full completion
touch "$NAS_AV1M/PIPELINE_COMPLETE"
echo "[$(date)] === AV-DEEPFAKE1M 100% PIPELINE COMPLETE ==="
