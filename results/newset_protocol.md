# 새 장면 평가(newset) 프로토콜 — 결과 보기 전 고정

작성 2026-12-02 (평가 실행 전). 스크립트 `eval_newset.py`(= `eval_extra.py` 복사본, 입력 경로·출력·요약 형식만 변경).

## 대상
- `real_pairs_extra/pairs.csv` / `real_masks_extra/*.png` (10장면: 변화 8, 밝기 2, 각 장면 same 1장)
- 공간: r08 강의실, r09 야외. 기존 46쌍(`real_pairs`/`real_masks_blind`)과 **합치지 않는다**. 별도 세트로만 보고.
- 쌍 구성(eval_extra.py와 동일): A = before→after, B = before→same.
  - 변화 쌍: memo에 "밝기"가 없는 장면의 A → 8쌍.
  - 음성 쌍: 모든 장면의 B(10) + 밝기 장면(r08_floor_01, r08_wall_03)의 A(2) → 12쌍. (pairs.csv의 `has_change` 열은 밝기 장면도 1로 적혀 있으나 판정은 eval_extra.py 70번 줄대로 memo의 "밝기"로 한다.)
- 입력 점검(모델 출력 없이 실행): 마스크 0/255, after와 같은 크기, 변화 8장면 비어 있지 않음, 밝기 2장면 빈 마스크 — 모두 확인. 중복 입력(바이트 동일·축소 후 화소 거의 동일) 없음. r08_wall_01·r08_wall_03은 before/same 4032×3024, after 5712×4284(비율 동일, 코드가 리사이즈로 처리).

## 모델
- 기존 ChangeNet 5개: `ckpt/{base,base2,base3,base4,base5}_best.pt`, eval_extra.py와 같은 로드(mit-b2, bf16, 긴 변 1024).
- base = 최종 선택 모델(합성 val 기준, 기존 결정 그대로). `ckpt/base_final.pt`는 없으며 `base_best.pt`를 쓴다(`_last.pt` 안 씀).
- 학습·튜닝·재선택 없음.

## 설정
- 임계값 0.5 하나만(다른 임계값 결과는 만들지 않는다).
- 리포트용 성분 거르기 min-area 0.05%(`report_facts.MIN_AREA = 0.0005`, 프로세스 안에서만).
- 픽셀 지표에는 성분 거르기를 하지 않는다(기존과 동일).

## 구성
1. base (단독)
2. base–base5 각각 → 지표별 mean ± sd(n-1) (앙상블 아님)
3. ensemble: 5개 softmax 균등 평균
4. ensemble + 좌우 반전 TTA

## 지표 (eval_extra.py / eval_real.py와 동일 정의, 긴 변 1024 작업 해상도)
- IoU, ±3px F1, detect(F1 ≥ 0.5, 변화 8쌍 중), FP(예측 면적 ≥ 0.05%, 음성 12쌍 중), AUROC(면적 기반, 변화 8 vs 음성 12)
- '변화 없음' = `build_facts`(min-area 0.05%) `n_detected == 0`. 음성 쌍에서는 맞는 판정, 변화 쌍에서는 놓침.
- 추가 표: 장면별(per-pair), 대용물 종류별(memo 기준), 밝기·정상 쌍 FP.

## 규칙
- 튜닝 금지: 결과를 보고 임계값·해상도·모델·min-area를 바꾸지 않는다.
- 46쌍과 합산 금지.
- 표본이 작다(변화 8장면, 음성 12쌍): 장면 하나가 detect 12.5%p, FP 약 8%p를 움직인다. 기술 통계로만 보고하고 유의성·우열을 주장하지 않는다.
- 대용물(커피 가루, 휴지, 포스트잇, 보드마커, 테이프, 물)은 실제 시설 훼손이 아닌 proxy다.
- 결과가 나빠도 그대로 보고한다.
