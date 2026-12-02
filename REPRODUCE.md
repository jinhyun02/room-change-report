# 재현 순서

환경: Ubuntu 24.04 (WSL2), NVIDIA RTX 3060 Ti 8GB, Python 3.12, [uv](https://docs.astral.sh/uv/).
GPU 작업은 한 번에 하나만 돌린다(8GB에서 학습이 메모리를 거의 다 씀).

## 0. 데이터 받기

- Hugging Face 데이터셋: https://huggingface.co/datasets/chojh/room-change-report-data
- 받은 폴더를 이 저장소 루트에 풀면 `raw/`, `synth/`, `real_pairs/`, `real_masks_blind/`, `report_data/`가 생긴다.
- **주의 (재현 범위)**: 학습은 공간 r01–r05(합성 432쌍)로 했지만 공개 데이터에는 r05–r07만 있다(r01–r04 비공개).
  **공개 데이터만으로는 학습을 그대로 재현할 수 없고**(공개 학습 분할은 r05의 합성 96쌍·리포트 데이터 288건뿐),
  **평가는 재현 가능하다**: 실제 평가 쌍(r06·r07 23장면)과 정답 마스크, 평가 코드(`eval_real.py`)가 모두 공개되어 있어
  어떤 모델이든 같은 기준으로 평가할 수 있다. 축소된 공개본으로 우리 체크포인트를 다시 평가했을 때 F1 차이는 0.007 이하였다
  (`results/publish_recheck.md`). 단, 학습된 가중치와 예측 결과는 공개하지 않으므로(README의 라이선스 절) 보고한 수치 자체를
  외부에서 그대로 다시 계산할 수는 없고, 공개 데이터로 다시 학습한 모델의 수치는 달라질 수 있다.
- 공개 사진은 긴 변 2048로 줄이고 JPEG(품질 92)로 다시 저장했으며 EXIF를 지웠다.
- 사전학습 모델(`nvidia/mit-b2`, `nvidia/segformer-b2-finetuned-ade-512-512`, `facebook/dinov2-base`, `facebook/sam3`, `Qwen/Qwen3-VL-2B-Instruct`)은 처음 실행할 때 Hugging Face에서 내려받는다.
  `nvidia/mit-b2`는 NVIDIA Source Code License for SegFormer(비상업 연구·평가 용도)이고, `segformer-b2-finetuned-ade-512-512`는 HF에 라이선스가 "other"로만 표시되어 있다. 이 저장소는 두 모델의 가중치를 포함하지 않는다.
  베이스라인: `facebook/dinov2-base`, `facebook/sam3` (SAM 3는 접근 승인이 필요할 수 있음).

## 1. 가상환경 (두 개로 나눈다)

```bash
# 변화 탐지
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-detect.txt --extra-index-url https://download.pytorch.org/whl/cu128
# 리포트 생성 (Qwen3-VL, 4bit)
uv venv .venv-vlm --python 3.12
uv pip install --python .venv-vlm/bin/python -r requirements-vlm.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## 2. 합성 데이터 생성 (CPU)

공개 데이터셋에 `synth/`가 이미 들어 있으면 건너뛴다.

```bash
source .venv/bin/activate
python surface_regions.py                       # raw/ -> regions/ (훼손을 그릴 수 있는 영역)
python synth_damage.py --src raw --out synth --regions regions --per-image 8 --neg-ratio 0.25 \
    --val-spaces r06 --test-spaces r07 --seed 0  # -> synth/{before,after,mask}, manifest.jsonl
```
위 인자는 12/1에 기록과 대조했다: `synth/manifest.jsonl`이 536쌍(=67×8), 음성 134쌍(25%), val r06 48·test r07 56이고 `regions/` 생성 직후 `synth/`가 만들어졌다. `--seed 0`은 기본값과 같아 기록으로는 구분되지 않는다. 공개 데이터의 `raw/`(r05–r07 25장)로 다시 실행하면 최대 200쌍(재시도 실패 시 더 적음)이 나오며, 같은 seed라도 파일 순서(사진 번호)가 달라 공개된 `synth/`와 같은 쌍이 나오지 않는다(난수 시드가 사진 순번에 묶여 있음, `synth_damage.py:387`).

## 3. 변화 탐지 학습 (GPU)

모델 선택은 합성 val(r06)로만 한다. 실제 평가 쌍은 학습·선택에 쓰지 않는다.

```bash
python train_change.py --data synth --name base --epochs 60      # -> ckpt/base_best.pt (중단 시 같은 명령으로 재개)
python train_change.py --data synth --name base2 --epochs 60     # 같은 설정 재학습(편차 확인)
bash run_ablations.sh                                            # noneg / nowarp / ms 어블레이션
```

## 4. 실제 쌍 평가

정답은 `real_masks_blind/`만 쓴다.

```bash
python predict_change.py --ckpt ckpt/base_best.pt --out preds_base
python eval_real.py --pred preds_base --name base --masks real_masks_blind
# 베이스라인 (결과 키는 *_blind)
python baselines.py --method classical     --out preds_classical
python baselines.py --method classical_tol --out preds_classical_tol
python baselines.py --method dino          --out preds_dino
python baselines.py --method sam3          --out preds_sam3   # 정답 프롬프트 + after 한 장만 사용(변화 검출 아님, 참고치)
for k in classical classical_tol dino sam3; do
  python eval_real.py --pred preds_$k --name ${k}_blind --masks real_masks_blind
done
bash run_sensitivity.sh                                          # 임계값·해상도 민감도(분석용)
python make_tables.py                                            # -> results/summary.md, summary.csv (이미 있으면 summary_<시각>.md/.csv, 덮어쓰지 않음)
python eval_extra.py     # [사후 분석, 추론만] 5모델 앙상블·좌우 반전 TTA·임계값 운영점 -> results/ensemble_v1.md, operating_points.md (프로토콜 results/extra_protocol.md, 결과 전 고정)
```

## 5. 리포트 생성 (VLM, GPU)

```bash
source .venv/bin/activate
python make_report_data.py --data synth --out report_data        # 공개본에 report_data/가 있으면 건너뛴다
source .venv-vlm/bin/activate
bash run_vlm.sh       # 학습(이미지+JSON, JSON만; epoch 3, seed 0) -> test 생성(템플릿·제로샷·파인튜닝 2) -> results/vlm_summary.md
                      # -> 마지막에 실제 사진 리포트(predict_for_report.py, real_reports/base/)
cat logs/vlm_status.txt
```
- 체크포인트는 합성 val 손실로만 고른다(`ckpt_vlm/<name>/best`). test는 생성 평가에서 한 번만 쓴다.
- 단계별로 결과가 있으면 건너뛰므로 중단돼도 같은 명령으로 이어진다.

## 6. 실제 사진 → 리포트 (끝에서 끝까지)

```bash
# 초기 설정(성분 최소 면적 0.005%, 학습 데이터와 같은 값)
python predict_for_report.py --stage all --min-area 0.00005 --out real_reports/base --summary results/vlm_real_summary.md
# [사후 수정] 성분 최소 면적 = 평가 오탐 기준 0.05% (현재 기본값)
python predict_for_report.py --stage all       # -> real_reports/base_minarea/, results/vlm_real_summary_minarea.md
# 두 설정의 리포트 항목을 정답 마스크와 비교
.venv-vlm/bin/python vlm_real_gt.py --run 초기=real_reports/base 사후수정=real_reports/base_minarea
# -> results/vlm_real_compare_minarea.md
```
- `.venv`(ChangeNet) -> `.venv-vlm`(Qwen) 순서로 자동 실행한다. 출력: `<out>/{masks,overlay}/`, `facts.jsonl`, `ft_img_real.jsonl`, `reports.md`.
- 0.05% 기준은 실제 사진 결과를 본 뒤 맞춘 **사후 수정**이라 분석으로만 쓴다. 재학습은 하지 않았다.

## 7. 추가 평가 세트 (r08 강의실 / r09 야외, 비공개)

기존 46쌍과 별도로 평가하며 합산하지 않는다. 학습·튜닝 없이 기존 체크포인트 5개(`ckpt/base_best.pt`–`ckpt/base5_best.pt`)로 추론만 한다.
프로토콜은 결과 전에 `results/newset_protocol.md`로 고정했다.

- 입력: `real_pairs_extra/`(`pairs.csv` + `<공간>_<장면>_{before,after,same}.jpg`, 10장면), `real_masks_extra/<공간>_<장면>.png`(after와 같은 크기, 0/255, 밝기 장면은 빈 마스크).
- **이 입력 사진·마스크는 비공개라 Hugging Face 데이터셋과 제출 zip에 넣지 않는다.** 따라서 외부에서는 이 평가를 다시 실행할 수 없고, 결과 파일만 제공한다.
- 입력을 만든 도구: `import_pairs_extra.py`(장면 폴더 → before/after/same 정리, EXIF 제거), `label_real_extra.py`(브라우저 라벨링, 사전 라벨 없음).

```bash
source .venv/bin/activate
python eval_newset.py      # 임계값 0.5, 리포트 최소 면적 0.05%. 구성: base / base–base5 / 5모델 앙상블 / 앙상블+좌우 반전 TTA
                           # -> results/newset_v1.md, results/newset_raw.json (이미 있으면 멈춤, 덮어쓰지 않음)
```
- 실행 기록은 `logs/eval_newset_1202_1306.log`(모델 로드 7초, 추론+지표 31초, RTX 3060 Ti).

## 참고

- 시간(RTX 3060 Ti): ChangeNet 60 epoch 1회 약 34분(RTX 3060 Ti 8GB, 실측), VLM 학습 이미지+JSON 3시간 14분·JSON만 34분(실측), 생성 test 112건 약 2–3분(배치 8).
- 실제 평가 지표 정의는 `eval_real.py` 맨 위, 리포트 지표 정의는 `vlm_metrics.py` 맨 위 설명을 본다.
