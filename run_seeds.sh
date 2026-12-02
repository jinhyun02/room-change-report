#!/bin/bash
# base와 같은 설정으로 base3~base5 재학습 -> 예측 -> 실제 평가 (시드 고정 없음 = 매번 다른 초기화·순서).
# base/base2 명령과 같음: train_change.py --data synth --name baseN --epochs 60 (나머지 기본값)
#                         predict_change.py (thr 0.5, 긴 변 1024 기본값), eval_real.py --masks real_masks_blind
# 상태: logs/seed_status.txt. 같은 이름의 결과가 이미 있으면 그 단계를 건너뛰고(학습은 _last.pt에서 자동 재개),
# 예측 폴더가 있는데 평가 결과가 없는 경우처럼 애매하면 덮어쓰지 않고 FAIL로 멈춘다.
cd "$(dirname "$0")"
exec 9>logs/.run_seeds.lock
flock -n 9 || { echo "이미 실행 중"; exit 1; }
PY=.venv/bin/python
S=logs/seed_status.txt
st() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$S"; }
wait_gpu() {
  while :; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$u" -lt 2500 ] && return
    st "WAIT  GPU 사용 중 ${u}MiB"; sleep 120
  done
}
set -o pipefail
st "===== run_seeds.sh 시작 (base3 base4 base5)"
for N in 3 4 5; do
  n=base$N
  if [ -e ckpt/${n}_best.pt ] && [ "$(wc -l < ckpt/${n}_log.csv)" -ge 61 ]; then
    st "SKIP  train $n (이미 60 epoch 완료)"
  else
    wait_gpu; st "START train $n"; t0=$SECONDS
    if $PY train_change.py --data synth --name $n --epochs 60 2>&1 | grep --line-buffered -v "downloading bytes" >> logs/$n.log; then
      st "OK    train $n ($((SECONDS - t0))s)"
    else st "FAIL  train $n — logs/$n.log 확인"; continue; fi
  fi
  if [ -e results/$n.json ]; then st "SKIP  eval $n (results/$n.json 있음)"; continue; fi
  if [ -e preds_$n ]; then st "FAIL  preds_$n 폴더가 이미 있는데 결과가 없음 — 덮어쓰지 않고 건너뜀"; continue; fi
  wait_gpu; st "START predict $n"; t0=$SECONDS
  if ! $PY predict_change.py --ckpt ckpt/${n}_best.pt --out preds_$n 2>&1 | grep --line-buffered -v "downloading bytes" >> logs/${n}_predict.log; then
    st "FAIL  predict $n"; continue; fi
  st "OK    predict $n ($((SECONDS - t0))s)"
  if $PY eval_real.py --pred preds_$n --name $n --masks real_masks_blind 2>&1 | tee logs/${n}_eval.txt >/dev/null; then
    st "OK    eval $n: $(sed -n 2,3p logs/${n}_eval.txt | tr '\n' ' ')"
  else st "FAIL  eval $n"; fi
done
st "===== run_seeds.sh 끝"
