#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1

CUDA_VISIBLE_DEVICES=0,1 python train_net.py \
  --num-gpus 2 \
  --config-file configs/convnext_large_ovusis.yaml \
  MODEL.S3B.DEPTHANYTHING_MODEL vitb \
  OUTPUT_DIR output/convnext_l \
  SOLVER.IMS_PER_BATCH 8 \
  SOLVER.BASE_LR 0.00005 \
  SOLVER.MAX_ITER 50000 \
  INPUT.IMAGE_SIZE 1024
  # INPUT.IMAGE_SIZE 512  # Faster and more accurate
