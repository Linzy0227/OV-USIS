#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1

CUDA_VISIBLE_DEVICES=1 python -X faulthandler -u train_net.py \
  --num-gpus 1 \
  --eval-only \
  --config-file configs/convnext_large_ovusis.yaml \
  MODEL.S3B.DEPTHANYTHING_MODEL vitb \
  MODEL.WEIGHTS output/convnext_l/model_final.pth \
  OUTPUT_DIR output/convnext_l_test