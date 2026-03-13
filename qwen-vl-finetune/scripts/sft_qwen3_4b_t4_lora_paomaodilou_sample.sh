#!/bin/bash
set -euo pipefail

# Make this script runnable from any working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

# 4xT4-friendly Qwen3-VL SFT (LoRA) on a 500-image balanced leak dataset.
# Dataset is registered as 'paomaodilou_train500_balanced' in qwenvl/data/__init__.py

# Default to the 4 T4 GPUs unless the caller overrides it.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3"}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}

# Match torchrun workers to visible GPUs by default.
if [[ -n "${NPROC_PER_NODE:-}" ]]; then
  NPROC_PER_NODE=${NPROC_PER_NODE}
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  NPROC_PER_NODE=$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")
else
  NPROC_PER_NODE=$(nvidia-smi --list-gpus | wc -l)
fi

# DeepSpeed config: use ZeRO-2 for better compatibility / lower overhead on small GPUs
DEEPSPEED_CONFIG=./scripts/zero2.json

MODEL_ID=${MODEL_ID:-"/opt/tjh/Qwen3VL/weight/Qwen3-VL-4B-Instruct"}
DATASETS=${DATASETS:-"paomaodilou_train500_balanced%100"}
EVAL_DATASETS=${EVAL_DATASETS:-"paomaodilou_val%100"}
OUTPUT_DIR=${OUTPUT_DIR:-"/opt/tjh/Qwen3VL/output/qwen3vl_4b_t4_lora_paomaodilou_train500_balanced_tuned"}
RUN_NAME=${RUN_NAME:-"qwen3vl-4b-t4-lora-paomaodilou-train500-balanced-tuned"}
LOG_FILE=${LOG_FILE:-"/opt/tjh/Qwen3VL/output/qwen3vl_4b_t4_lora_paomaodilou_train500_balanced_tuned/train.log"}

# Common hyperparams (override via env vars when needed)
NUM_EPOCHS=${NUM_EPOCHS:-15}
GRAD_ACCUM=${GRAD_ACCUM:-4}
LR=${LR:-5e-5}
LOGGING_STEPS=${LOGGING_STEPS:-5}
SAVE_STEPS=${SAVE_STEPS:-50}
EVAL_STEPS=${EVAL_STEPS:-50}
MAX_STEPS=${MAX_STEPS:--1}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-1}
EVAL_ACCUM_STEPS=${EVAL_ACCUM_STEPS:-4}
DDP_TIMEOUT=${DDP_TIMEOUT:-7200}
AUTO_RESUME=${AUTO_RESUME:-False}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LOAD_BEST_MODEL_AT_END=${LOAD_BEST_MODEL_AT_END:-True}
TUNE_MM_VISION=${TUNE_MM_VISION:-False}
TUNE_MM_MLP=${TUNE_MM_MLP:-True}
TUNE_MM_LLM=${TUNE_MM_LLM:-False}
VISION_TOWER_LR=${VISION_TOWER_LR:-1e-6}
MM_PROJECTOR_LR=${MM_PROJECTOR_LR:-5e-6}
WARMUP_RATIO=${WARMUP_RATIO:-0.1}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
ENABLE_COCO_MONITOR=${ENABLE_COCO_MONITOR:-True}
COCO_MONITOR_POLL_SECONDS=${COCO_MONITOR_POLL_SECONDS:-30}
COCO_EVAL_LIMIT=${COCO_EVAL_LIMIT:-0}
COCO_EVAL_DEVICE=${COCO_EVAL_DEVICE:-"cpu"}
COCO_EVAL_VISIBLE_DEVICES=${COCO_EVAL_VISIBLE_DEVICES:-""}
COCO_EVAL_MAX_NEW_TOKENS=${COCO_EVAL_MAX_NEW_TOKENS:-1024}
SYNC_COCO_EVAL_ENABLE=${SYNC_COCO_EVAL_ENABLE:-True}
COCO_DATASET_JSONL=${COCO_DATASET_JSONL:-"/opt/tjh/Qwen3VL/dataset/paomaodilou_val.jsonl"}
COCO_DATASET_ROOT=${COCO_DATASET_ROOT:-"/opt/tjh/Qwen3VL/dataset"}
DONE_FLAG="${OUTPUT_DIR}/.train_done"

if [[ "${SYNC_COCO_EVAL_ENABLE}" == "True" ]]; then
  ENABLE_COCO_MONITOR=False
fi

EVAL_STRATEGY=${EVAL_STRATEGY:-epoch}
SAVE_STRATEGY=${SAVE_STRATEGY:-epoch}

# Keep only the best checkpoint by default.
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1}

# T4 tips:
# - Use fp16 (no bf16)
# - Use SDPA attention (flash-attn often unavailable on T4)
# - Keep data_flatten/data_packing disabled initially

mkdir -p "$(dirname "${LOG_FILE}")"
mkdir -p "${OUTPUT_DIR}"
rm -f "${DONE_FLAG}"

MONITOR_PID=""
if [[ "${ENABLE_COCO_MONITOR}" == "True" ]]; then
  # Clean up stale monitor processes watching the same output dir.
  pkill -f "monitor_cocolike_checkpoints.py --model_path ${MODEL_ID} --output_dir ${OUTPUT_DIR}" 2>/dev/null || true

  MONITOR_CUDA_VISIBLE_DEVICES="${COCO_EVAL_VISIBLE_DEVICES}"
  if [[ -z "${MONITOR_CUDA_VISIBLE_DEVICES}" ]]; then
    MONITOR_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
  fi

  MONITOR_GPU_COUNT=$(awk -F',' '{print NF}' <<< "${MONITOR_CUDA_VISIBLE_DEVICES}")
  COCO_EVAL_DEVICE_EFFECTIVE="${COCO_EVAL_DEVICE}"
  if [[ "${COCO_EVAL_DEVICE_EFFECTIVE}" =~ ^cuda:([0-9]+)$ ]]; then
    eval_idx="${BASH_REMATCH[1]}"
    if (( eval_idx < 0 || eval_idx >= MONITOR_GPU_COUNT )); then
      echo "[WARN] COCO_EVAL_DEVICE=${COCO_EVAL_DEVICE} is invalid for monitor CUDA_VISIBLE_DEVICES=${MONITOR_CUDA_VISIBLE_DEVICES}. Using cuda:0 instead." | tee -a "${LOG_FILE}"
      COCO_EVAL_DEVICE_EFFECTIVE="cuda:0"
    fi
  fi

  CUDA_VISIBLE_DEVICES="${MONITOR_CUDA_VISIBLE_DEVICES}" python tools/monitor_cocolike_checkpoints.py \
    --model_path "${MODEL_ID}" \
    --output_dir "${OUTPUT_DIR}" \
    --dataset_jsonl "${COCO_DATASET_JSONL}" \
    --dataset_root "${COCO_DATASET_ROOT}" \
    --poll_seconds "${COCO_MONITOR_POLL_SECONDS}" \
    --eval_limit "${COCO_EVAL_LIMIT}" \
    --eval_device "${COCO_EVAL_DEVICE_EFFECTIVE}" \
    --done_flag "${DONE_FLAG}" 2>&1 | tee -a "${LOG_FILE}" &
  MONITOR_PID=$!
  echo "[INFO] COCO-like monitor started, pid=${MONITOR_PID}" | tee -a "${LOG_FILE}"
fi

cleanup_monitor() {
  touch "${DONE_FLAG}"
  if [[ -n "${MONITOR_PID}" ]] && kill -0 "${MONITOR_PID}" 2>/dev/null; then
    wait "${MONITOR_PID}" || true
  fi
}

trap cleanup_monitor EXIT

torchrun --nproc_per_node=${NPROC_PER_NODE} \
  --master_addr=${MASTER_ADDR} \
  --master_port=${MASTER_PORT} \
  qwenvl/train/train_qwen.py \
  --deepspeed ${DEEPSPEED_CONFIG} \
  --model_name_or_path ${MODEL_ID} \
  --attn_implementation sdpa \
  --dataset_use ${DATASETS} \
  --eval_dataset_use ${EVAL_DATASETS} \
  --output_dir ${OUTPUT_DIR} \
  --fp16 \
  --data_flatten False \
  --data_packing False \
  --tune_mm_vision ${TUNE_MM_VISION} \
  --tune_mm_mlp ${TUNE_MM_MLP} \
  --tune_mm_llm ${TUNE_MM_LLM} \
  --lora_enable True \
  --lora_r ${LORA_R} \
  --lora_alpha ${LORA_ALPHA} \
  --lora_dropout ${LORA_DROPOUT} \
  --num_train_epochs ${NUM_EPOCHS} \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size ${EVAL_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRAD_ACCUM} \
  --eval_accumulation_steps ${EVAL_ACCUM_STEPS} \
  --learning_rate ${LR} \
  --vision_tower_lr ${VISION_TOWER_LR} \
  --mm_projector_lr ${MM_PROJECTOR_LR} \
  --warmup_ratio ${WARMUP_RATIO} \
  --weight_decay ${WEIGHT_DECAY} \
  --lr_scheduler_type cosine \
  --max_grad_norm 1 \
  --max_steps ${MAX_STEPS} \
  --model_max_length 4096 \
  --max_pixels 200704 \
  --min_pixels 3136 \
  --gradient_checkpointing True \
  --ddp_timeout ${DDP_TIMEOUT} \
  --logging_steps ${LOGGING_STEPS} \
  --auto_resume ${AUTO_RESUME} \
  --prediction_loss_only True \
  --coco_sync_eval_enable ${SYNC_COCO_EVAL_ENABLE} \
  --coco_sync_eval_dataset_jsonl ${COCO_DATASET_JSONL} \
  --coco_sync_eval_dataset_root ${COCO_DATASET_ROOT} \
  --coco_sync_eval_device ${COCO_EVAL_DEVICE} \
  --coco_sync_eval_visible_devices ${COCO_EVAL_VISIBLE_DEVICES} \
  --coco_sync_eval_iou_thresholds "0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95" \
  --coco_sync_eval_limit ${COCO_EVAL_LIMIT} \
  --coco_sync_eval_max_new_tokens ${COCO_EVAL_MAX_NEW_TOKENS} \
  --do_eval True \
  --eval_strategy ${EVAL_STRATEGY} \
  --eval_steps ${EVAL_STEPS} \
  --save_strategy ${SAVE_STRATEGY} \
  --save_steps ${SAVE_STEPS} \
  --save_total_limit ${SAVE_TOTAL_LIMIT} \
  --load_best_model_at_end ${LOAD_BEST_MODEL_AT_END} \
  --metric_for_best_model eval_loss \
  --greater_is_better False \
  --dataloader_num_workers 4 \
  --run_name ${RUN_NAME} \
  --report_to none 2>&1 | tee -a "${LOG_FILE}"
