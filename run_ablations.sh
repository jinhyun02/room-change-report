#!/bin/bash
# 어블레이션 2종을 이어서 실행한다. 약 80분. 터미널을 닫거나 Ctrl+Z 를 누르지 말 것. (중단하면 같은 명령으로 재개)
#  noneg  : hard negative 없음  (합성 데이터의 정상 쌍 0%, 온라인 negative 0%)
#  nowarp : 시점 변화 증강 없음 (합성 --warp 0, 온라인 negative 의 시점 변화 0)
# 모델 선택(val)은 두 경우 모두 기본 합성(synth)의 val 로 해서 기준을 맞춘다.
set -e
cd "$(dirname "$0")"
mkdir -p logs
if [ ! -f synth_noneg/manifest.jsonl ]; then
  python synth_damage.py --src raw --out synth_noneg --regions regions --per-image 6 --neg-ratio 0 \
      --val-spaces r06 --test-spaces r07 --seed 0 --preview 4
fi
if [ ! -f synth_nowarp/manifest.jsonl ]; then
  python synth_damage.py --src raw --out synth_nowarp --regions regions --per-image 8 --neg-ratio 0.25 --warp 0 \
      --val-spaces r06 --test-spaces r07 --seed 0 --preview 4
fi
python train_change.py --data synth_noneg --val-data synth --name noneg --p-neg 0 --epochs 60 2>&1 | grep -v "downloading bytes" | tee logs/noneg.log
python predict_change.py --ckpt ckpt/noneg_best.pt --out preds_noneg
python eval_real.py --pred preds_noneg --name noneg --masks real_masks_blind | tee logs/noneg_eval.txt
python train_change.py --data synth_nowarp --val-data synth --name nowarp --neg-warp 0 --epochs 60 2>&1 | grep -v "downloading bytes" | tee logs/nowarp.log
python predict_change.py --ckpt ckpt/nowarp_best.pt --out preds_nowarp
python eval_real.py --pred preds_nowarp --name nowarp --masks real_masks_blind | tee logs/nowarp_eval.txt
echo "=== 어블레이션 완료 ==="
