# 추가 평가 프로토콜 (앙상블·TTA·운영점) — 결과를 보기 전에 고정

작성 시각: 2026-12-01 14:59:46 (평가 실행 전)

**이 구성은 결과를 보기 전에 고정하며 실제 세트에 맞춰 튜닝하지 않는다.** 학습·미세조정은 하지 않고 기존 체크포인트로 추론만 한다.

## 데이터·정답
- 실제 평가 46쌍 = 23장면 × (A: before→after, B: before→same). `real_pairs/pairs.csv`, 정답 `real_masks_blind/`.
- 변화 17쌍(A, 밝기 아닌 장면) / 음성 29쌍(B 23 + 밝기 장면 A 6). 기존 평가와 같다.

## 모델 (5개, 기존 체크포인트 그대로)
- base: `ckpt/base_best.pt`
- base2: `ckpt/base2_best.pt`
- base3: `ckpt/base3_best.pt`
- base4: `ckpt/base4_best.pt`
- base5: `ckpt/base5_best.pt`

## 추론 (기존 `predict_change.py`와 동일)
- 긴 변 1024로 축소(INTER_AREA), before를 비교 사진 크기로 맞춤, 32배수 reflect 패딩, bf16 autocast, backbone `nvidia/mit-b2`.
- 출력 6채널 softmax. 변화 확률 = 1 − p(배경).
- 좌우 반전 TTA: before·비교 사진을 함께 좌우 반전해 추론한 softmax를 다시 반전해, 원본 softmax와 **균등 평균**.
- 앙상블: 5개 모델 softmax(6채널)의 **균등 평균**(가중치 조정 없음). TTA 앙상블은 5모델 × (원본, 반전) 10개 softmax의 균등 평균.

## 평가 구성
- 평가 1 (임계값 0.5 = 기존 base 평가와 동일):
  (a) 5모델 균등 평균 앙상블, (b) (a) + 좌우 반전 TTA, (c) 각 모델 단독 + 좌우 반전 TTA.
  기준선으로 각 모델 단독(TTA 없음)도 같은 코드로 다시 계산해 기존 `results/base*.json`과 같은지 확인한다(재현 점검).
- 평가 2 (운영점): 임계값 0.2 / 0.3 / 0.5 / 0.7 각각에서 (a) 앙상블과 base–base5 단독 지표의 평균(5개 값의 산술평균)을
  detect(재현율), FP, F1, 음성 29쌍 중 '변화 없음' 판정 수로 비교한다.

## 지표 (기존 `eval_real.py`와 동일, 함수를 그대로 가져다 씀)
- 예측 마스크를 비교 사진 원본 크기로 INTER_NEAREST 확대 → 긴 변 1024 기준으로 축소(`to_work`) 후 계산.
- IoU, ±3px F1(평균), detect = F1 ≥ 0.5 비율(변화 17쌍), FP = 음성 29쌍 중 예측 면적 ≥ 0.05%(FP_AREA) 비율,
  AUROC = 예측 면적으로 변화 17 vs 음성 29 구분. **픽셀 지표에는 성분 거르기(min-area)를 적용하지 않는다**(기존 평가와 동일하게 유지).

## '변화 없음' 판정 (평가 2)
- min-area **0.05%**(0.0005, 사후 수정 리포트 설정과 동일). 사후 수정 리포트 파이프라인(`predict_for_report.py` facts 단계)과 같이
  idx = (변화 확률 > 임계값)인 화소에 유형 argmax(p1..p5), `report_facts.build_facts`로 성분을 뽑아 n_detected = 0 이면 '변화 없음'.
  앙상블은 평균 softmax로 같은 절차를 따른다.

## 출력
- `results/ensemble_v1.md`(평가 1), `results/operating_points.md`(평가 2), 장면별 원자료 `results/extra_eval_raw.json`. 기존 파일은 덮어쓰지 않는다.
- 결과는 개선 여부와 관계없이 전부 보고한다. 실제 세트는 17+29쌍뿐이라 장면 하나가 detect를 약 6%p 움직이므로 작은 차이는 주장하지 않는다.
