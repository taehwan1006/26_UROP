#!/usr/bin/env bash
# DS 파인튜닝 → 대조군 파인튜닝을 순서대로 실행 (tmux 안에서 실행할 것).
# 사용 (Anti_UAV_Localization 폴더):  bash scripts/run_ds_experiments.sh
# 로그: logs/ds_20261128.log, logs/ctrl_20261128.log
set -euo pipefail
cd "$(dirname "$0")/.."
V2=checkpoints/frozen/v2_best_dut_v3.pth
mkdir -p logs

[ -f "$V2" ] || { echo "V2 체크포인트 없음: $V2"; exit 1; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

for name in ds ctrl; do
  echo "===== $name 시작 $(date '+%F %T')"
  python src/train_full.py --config configs/train_config_dut_${name}.yaml \
      --finetune "$V2" --train-split train_dut --val-split val_dut \
      2>&1 | tee logs/${name}_20261128.log
  echo "===== $name 종료 $(date '+%F %T')"
done
