#!/bin/bash
# 공개본 재현 확인: 설정 동일(thr 0.5, 긴 변 1024), 결과를 보고 설정을 바꾸지 않는다.
# 입력 기본값 publish_v2(r05~r07 공개본). 실제 평가 쌍(r06·r07)은 publish/(12/1 오전 실행)와 파일 목록·md5가 같다.
# 사용: bash run_pubcheck.sh [공개본 폴더]   — 결과(preds_pub_*, results/pub_*.json)가 이미 있으면 덮어쓰지 않고 멈춘다.
set -e
cd ~/vision_final
PUB=${1:-publish_v2}
for n in base base2 base3 base4 base5; do
  if [ -e preds_pub_${n} ] || [ -e results/pub_${n}.json ]; then
    echo "!! preds_pub_${n} 또는 results/pub_${n}.json 이 이미 있음 -> 덮어쓰지 않고 멈춤 (옮기거나 이름을 바꾼 뒤 다시 실행)"; exit 1
  fi
done
for n in base base2 base3 base4 base5; do
  .venv/bin/python predict_change.py --ckpt ckpt/${n}_best.pt --out preds_pub_${n} --pairs ${PUB}/real_pairs
  .venv/bin/python eval_real.py --pred preds_pub_${n} --name pub_${n} --pairs ${PUB}/real_pairs --masks ${PUB}/real_masks_blind
done
echo ALL_DONE
