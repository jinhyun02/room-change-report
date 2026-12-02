#!/usr/bin/env bash
# 야간 VLM 작업: 학습 2개 -> test 생성 4개 -> 지표 -> 실제 사진 리포트. 재실행하면 끝난 단계는 건너뛴다.
# 실행: cd ~/vision_final && nohup bash run_vlm.sh >> logs/run_vlm.log 2>&1 &
# 상태: cat logs/vlm_status.txt
# 실제 사진 단계를 빼려면: RUN_REAL=0 nohup bash run_vlm.sh >> logs/run_vlm.log 2>&1 &
set -u
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=.venv-vlm/bin/python
STATUS=logs/vlm_status.txt
SEED=0
EPOCHS=3
RUN_REAL=${RUN_REAL:-1}
mkdir -p logs logs/vlm_gen ckpt_vlm results

exec 9>logs/.run_vlm.lock
if ! flock -n 9; then echo "run_vlm.sh가 이미 실행 중" >&2; exit 1; fi

st() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

wait_gpu() {   # WSL에서는 nvidia-smi가 프로세스 목록을 못 보여서 사용 메모리로 판단
  local n=0
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "${used:-99999}" -lt 2500 ] && return 0
    [ $((n % 10)) -eq 0 ] && st "WAIT GPU 사용 중(${used}MiB) — 대기"
    n=$((n + 1)); sleep 60
  done
}

# step <이름> <완료 표시 파일> <gpu|cpu> <명령...>
step() {
  local name=$1 done=$2 kind=$3; shift 3
  if [ -e "$done" ]; then st "SKIP  $name (이미 있음: $done)"; return 0; fi
  [ "$kind" = gpu ] && wait_gpu
  st "START $name"
  local t0=$SECONDS
  "$@" >> "logs/vlm_${name}.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && [ -e "$done" ]; then st "OK    $name ($((SECONDS - t0))s)"
  else st "FAIL  $name rc=$rc ($((SECONDS - t0))s) — logs/vlm_${name}.log 확인"; fi
  return 0
}

st "===== run_vlm.sh 시작 (seed=$SEED, epochs=$EPOCHS, RUN_REAL=$RUN_REAL)"
step train_ft_img  ckpt_vlm/ft_img/done.json  gpu $PY train_vlm.py --cond img  --out ckpt_vlm/ft_img  --epochs $EPOCHS --seed $SEED
step train_ft_json ckpt_vlm/ft_json/done.json gpu $PY train_vlm.py --cond json --out ckpt_vlm/ft_json --epochs $EPOCHS --seed $SEED

G=logs/vlm_gen
step gen_template     $G/template_test.jsonl.done     cpu $PY eval_vlm.py --method template --name template --split test
step gen_zeroshot_img $G/zeroshot_img_test.jsonl.done gpu $PY eval_vlm.py --method zeroshot --cond img --name zeroshot_img --split test
if [ -e ckpt_vlm/ft_img/done.json ]; then
  step gen_ft_img  $G/ft_img_test.jsonl.done  gpu $PY eval_vlm.py --method ft --cond img  --adapter ckpt_vlm/ft_img/best  --name ft_img  --split test
else st "FAIL  gen_ft_img — 학습이 끝나지 않음(ckpt_vlm/ft_img/done.json 없음)"; fi
if [ -e ckpt_vlm/ft_json/done.json ]; then
  step gen_ft_json $G/ft_json_test.jsonl.done gpu $PY eval_vlm.py --method ft --cond json --adapter ckpt_vlm/ft_json/best --name ft_json --split test
else st "FAIL  gen_ft_json — 학습이 끝나지 않음(ckpt_vlm/ft_json/done.json 없음)"; fi

GENS=()
for n in template zeroshot_img ft_img ft_json; do
  [ -e $G/${n}_test.jsonl.done ] && GENS+=("$n=$G/${n}_test.jsonl")
done
if [ ${#GENS[@]} -eq 4 ]; then
  step metrics results/vlm_summary.md cpu $PY vlm_metrics.py --gt report_data/test.jsonl --gen "${GENS[@]}" --out results/vlm_summary.md
elif [ ${#GENS[@]} -gt 0 ]; then   # 일부만 끝났으면 부분 요약(새 파일)만 남기고, 재실행 때 전체 요약을 만든다
  st "WARN  생성 ${#GENS[@]}/4개만 완료 — 부분 요약 작성"
  $PY vlm_metrics.py --gt report_data/test.jsonl --gen "${GENS[@]}" --out results/vlm_summary_partial.md >> logs/vlm_metrics.log 2>&1
fi

if [ "$RUN_REAL" = 1 ]; then
  # 초기 설정(야간 작업 당시): min_area = report_facts.MIN_AREA 0.00005
  INIT=(--min-area 0.00005 --out real_reports/base --summary results/vlm_real_summary.md)
  step real_facts  real_reports/base/facts.jsonl gpu .venv/bin/python predict_for_report.py --stage facts "${INIT[@]}"
  if [ -e real_reports/base/facts.jsonl ] && [ -e ckpt_vlm/ft_img/done.json ]; then
    step real_report results/vlm_real_summary.md gpu $PY predict_for_report.py --stage report "${INIT[@]}"
  else st "FAIL  real_report — facts 또는 ft_img 어댑터 없음"; fi
  # [사후 수정 11/29] min_area = 평가 FP_AREA 0.0005 (predict_for_report.py 기본값) + 정답 겹침 비교
  step real_facts_minarea  real_reports/base_minarea/facts.jsonl gpu .venv/bin/python predict_for_report.py --stage facts
  if [ -e real_reports/base_minarea/facts.jsonl ] && [ -e ckpt_vlm/ft_img/done.json ]; then
    step real_report_minarea results/vlm_real_summary_minarea.md gpu $PY predict_for_report.py --stage report
  fi
  if [ -e real_reports/base/ft_img_real.jsonl.done ] && [ -e real_reports/base_minarea/ft_img_real.jsonl.done ]; then
    step real_compare results/vlm_real_compare_minarea.md cpu $PY vlm_real_gt.py --run 초기=real_reports/base 사후수정=real_reports/base_minarea
  fi
fi
st "===== run_vlm.sh 끝"
