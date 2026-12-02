#!/bin/bash
# 시연용 한 쌍: 사진 쌍 -> ChangeNet -> 사실(JSON) -> Qwen3-VL QLoRA 리포트. 학습 없음(추론만).
# 사용: bash demo_run.sh [출력 폴더]      (생략하면 real_reports/demo_<시각>/ 를 새로 만든다)
#   - 입력은 demo_run/ (사진 3장 + 한 줄 pairs.csv). 요약 표는 <출력 폴더>/summary.md.
#   - 출력 폴더가 이미 있으면 덮어쓰지 않고 멈춘다. 기본값은 실행 시각이 붙어 다시 실행해도 멈추지 않는다.
#   - 설정(기존 기본값 명시): base_best.pt, thr 0.5, 긴 변 1024, min-area 0.0005(사후 수정), ft_img 어댑터.
#   - predict_for_report.py --stage all 과 같은 두 단계(facts: .venv, report: .venv-vlm)를 나눠 불러 단계 표시를 한다.
#   - 전체 출력은 logs/demo_run_<시각>.log 에 남기고, 터미널에는 모델 로딩 경고를 뺀 줄만 보인다.
set -eo pipefail
cd ~/vision_final
STAMP=$(date +%m%d_%H%M%S)
OUT=${1:-real_reports/demo_$STAMP}
SUM=$OUT/summary.md
LOG=logs/demo_run_$STAMP.log
if [ -e "$OUT" ]; then echo "!! $OUT 이 이미 있음 -> 덮어쓰지 않고 멈춤"; exit 1; fi
[ -f demo_run/pairs.csv ] || { echo "!! demo_run/pairs.csv 없음"; exit 1; }
ARGS=(--pairs demo_run --out "$OUT" --summary "$SUM" --ckpt ckpt/base_best.pt --thr 0.5 --size 1024
      --min-area 0.0005 --backbone nvidia/mit-b2 --cond img --adapter ckpt_vlm/ft_img/best)
NOISE='Loading weights|UNEXPECTED|LOAD REPORT|\] Key +\||\] -+\+-|classifier\.|\] Notes:|can be ignored|\] *$'
T0=$(date +%s.%N)
el() { printf '%.1f' "$(echo "$(date +%s.%N) - $T0" | bc)"; }
run() { "$@" 2>&1 | while IFS= read -r l; do printf '[%6ss] %s\n' "$(el)" "$l"; done | tee -a "$LOG" | grep --line-buffered -vE "$NOISE" || true; }
echo "== 시연: $(sed -n 2p demo_run/pairs.csv | cut -d, -f1,2 | tr , _)  ->  $OUT" | tee -a "$LOG"
echo "[1/3] ChangeNet 추론 → 사실 JSON 추출 (변화 마스크, 성분별 위치·크기·면적·신뢰도)" | tee -a "$LOG"
run .venv/bin/python predict_for_report.py --stage facts "${ARGS[@]}"
T1=$(el)
echo "[2/3] 리포트 생성 (Qwen3-VL-2B + QLoRA, 오버레이 이미지 + 사실 JSON)" | tee -a "$LOG"
run .venv-vlm/bin/python predict_for_report.py --stage report "${ARGS[@]}" | { grep --line-buffered -E "건 중|\] +[0-9]+/[0-9]+ |완료 " || true; }
T2=$(el)
[ -f "$OUT/ft_img_real.jsonl" ] || { echo "!! 리포트가 만들어지지 않음 (로그: $LOG)"; exit 1; }
echo "[3/3] 결과" | tee -a "$LOG"
.venv/bin/python - "$OUT" <<'PY' | tee -a "$LOG"
import json, sys
out = sys.argv[1]
facts = {json.loads(l)["id"]: json.loads(l) for l in open(f"{out}/facts.jsonl", encoding="utf-8")}
name = {"A": "A: 입주 사진 → 퇴거 사진", "B": "B: 입주 사진 → 변화 없이 다시 찍은 사진"}
for l in open(f"{out}/ft_img_real.jsonl", encoding="utf-8"):
    g = json.loads(l); f = facts[g["id"]]
    print(f"\n──── {g['id']}  ({name[f['pair']]}, 검출 성분 {f['facts']['n_detected']}개, 오버레이 {out}/{f['image']}) ────")
    print(g["gen"].strip())
PY
echo "" | tee -a "$LOG"
echo "시간: ChangeNet·사실 추출 ${T1}s, 리포트 생성 $(echo "$T2 - $T1" | bc)s, 전체 $(el)s  |  출력 $OUT/ (reports.md, overlay/), 로그 $LOG" | tee -a "$LOG"
