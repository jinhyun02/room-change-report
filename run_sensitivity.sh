#!/bin/bash
# base 모델의 임계값/추론 해상도 민감도 분석. 분석용이며 설정 선택에 쓰지 않는다. (GPU가 비었을 때 실행, 약 5~10분)
set -e
cd "$(dirname "$0")"
mkdir -p logs
for t in 0.2 0.3 0.7; do
  python predict_change.py --ckpt ckpt/base_best.pt --out preds_base_thr$t --thr $t
  python eval_real.py --pred preds_base_thr$t --name base_thr$t --masks real_masks_blind | tee logs/base_thr${t}_eval.txt
done
for s in 768 1536; do
  python predict_change.py --ckpt ckpt/base_best.pt --out preds_base_s$s --size $s
  python eval_real.py --pred preds_base_s$s --name base_s$s --masks real_masks_blind | tee logs/base_s${s}_eval.txt
done
echo "=== 민감도 분석 완료 ==="
