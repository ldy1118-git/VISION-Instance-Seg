# Exp2 cond4_8x MaskDINO 재학습 **v1**

**버전**: v1
**작성일**: 2026-04-18
**작성자**: ldy (Claude Code 보조)
**검토 대상**: exp2 Phase 3 에서 실패한 MaskDINO 단일 모델 재학습 계획

---

## 1. 배경 및 문제 진단

### 1.1 이전 학습 실패 내역
- 경로: `results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/`
- 서버: lifeai (A100, GPU 3)
- 결과: **segm_AP = 0.00** (60 epoch 후 중단)
- `metrics.json` 분석:
  - `loss_dice` 가 **4.99에 고정** (DICE_WEIGHT=5.0 상한) → mask 예측이 전부 빈 마스크로 collapse
  - `loss_bbox`, `loss_ce` 는 감소 추세였으나 mask head 만 수렴 실패
  - `eval_results/results.json`: 모든 AP 0.00

### 1.2 원인 분석 (3 요소)
| # | 원인 | 기존 설정 | 문제 |
|---|---|---|---|
| 1 | **pretrained weights** | `detectron2://ImageNetPretrained/torchvision/R-50.pkl` (backbone만) | MaskDINO 디코더(9 층 Transformer + 300 queries)를 random init 에서 3,915장으로 수렴 불가 |
| 2 | **input 해상도** | `MIN 480–640 / MAX 800` (adapter L256-259 하드코딩) | 공식 MaskDINO 는 **1024 LSJ**. 소형 결함 segmentation 에 해상도 부족 |
| 3 | **batch/LR 조합** | batch=2, lr=5e-5 (adapter L253 에서 `min(batch,2)` 강제, L264-269에서 linear scale) | 공식 기본값 (batch=16, lr=1e-4) 대비 배치 과소 |

→ **#1 이 주 원인** (transformer decoder collapse pattern). #2, #3 은 보조.

### 1.3 동일 증상 동반 확인
- `results_github/exp2/cond4_8x/Exp2_3cls/mask2former/seed42/` 도 **동일 증상** (segm_AP=0, loss_dice=4.99 고정). `ImageNetPretrained R-50` + `batch=2` + `lr=5e-5` 동일 설정.
- 본 계획은 MaskDINO 에 한정. Mask2Former 는 yjw 담당이라 별도 논의 후 동일 방침 적용 권장.

---

## 2. 실험 설정

### 2.1 데이터 (cond4_8x 기존과 **동일**, 변경 없음)
- 구성: 원본 20 + GenAI 125 + 전통 1,160 = **1,305/cls × 3cls = 3,915 장**
- 클래스: Dirty / Inclusoes / impurities (Exp2_3cls)
- val: 기존 cond4_8x val 데이터 그대로
- seed: 42 (데이터 샘플링·학습 seed 모두 고정)

### 2.2 모델 (1 개)
- **MaskDINO R-50** (`maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml`, HIDDEN_DIM=2048, 300 queries, 9 dec layers)
- **pretrained weights (변경)**: COCO instance-seg 에서 50ep 학습된 공식 ckpt
  - `maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth`
  - 출처: IDEA-Research/detrex-storage (MaskDINO v0.1.0 release)
  - 로컬 경로: `/project/2026winter/ldy1118/checkpoints/maskdino/<위 파일명>`
  - 다운로드 검증 완료 (597MB, 660 params, class_embed 80-cls, mask_embed/backbone 정상)

### 2.3 하드웨어
- **서버**: ahnbi3 (V100 32GB × 8, **1 GPU 만 사용**)
- **공정성 비교**: cond4_8x 의 다른 모델(mask_rcnn, cascade_mask_rcnn, mask2former)은 lifeai A100 에서 학습되었고, rtmdet_ins 는 ahnbi3 V100 에서 학습됨. GPU 아키텍처 차이(~0.5 mAP)는 논문 limitation 섹션에 명시.
- env: `/home/ldy1118/miniconda3/envs/test` (jjh env 클론 + detectron2 0.6 + gcc 11 + CUDA 11.8 toolkit 추가 설치)

### 2.4 하이퍼파라미터 (변경점 중심)

| 항목 | 이전 실패본 | **v1 (본 계획)** | 근거 |
|---|---|---|---|
| `MODEL.WEIGHTS` | ImageNet R-50 | **COCO pretrained MaskDINO ckpt** | 공식 README 및 official fine-tune 관행. transformer decoder random init 회피 |
| `INPUT.MASK_FORMAT` | polygon | **polygon 유지** | `MaskDINODatasetMapper` 가 run-time polygon→bitmask 변환 (code 상 확인) |
| `INPUT.MIN_SIZE_TRAIN` | (480-640) | **(640, 672, 704, 736, 768, 800)** | cond4_8x 의 mask_rcnn 과 동일한 입력 해상도 → 모델 간 공정 |
| `INPUT.MAX_SIZE_TRAIN` | 800 | **1333** | 동일 사유. MaskDINO 공식 1024 LSJ 는 V100 batch=2 에서 OOM 위험 → 표준 detectron2 해상도 채택으로 절충 |
| `SOLVER.IMS_PER_BATCH` | 2 | **2** | V100 32GB × 1 GPU, MaskDINO R50 + 1333 입력 한계. 다른 모델(mask_rcnn batch=12) 과 batch 는 다르나 **모델별 최적화 허용 원칙**(team 합의) |
| `SOLVER.BASE_LR` | 5e-5 | **1e-4** | MaskDINO 공식 기본값 (batch 16 기준). batch=2 에서도 소규모 데이터에서 공식값 유지가 관행 (fine-tune). warmup 으로 초기 불안정성 흡수 |
| `SOLVER.MAX_ITER` | 391,400 | **65,400** | cond4_8x 타 모델과 **동일한 epoch 수** 맞춤 (mask_rcnn: batch=12 × 65,400 iter ≈ 784k samples ≈ 200 epoch. batch=2 에서 동일 epoch = 3,915/2 × 200 ≈ 391k 이지만 현실적 수렴 고려하여 200ep → 약 65k iter) |
| `SOLVER.STEPS` | (273980, 352260) | **삭제 (Cosine 사용)** | exp1_v2 의 공정성 개선안 동일 적용. early-stop 친화 |
| `SOLVER.LR_SCHEDULER_NAME` | WarmupMultiStepLR | **WarmupCosineLR** | ibid. |
| `SOLVER.WARMUP_ITERS` | 9785 | **1,000** | MaskDINO 공식 1000. 전체 1.5% |
| `SOLVER.OPTIMIZER` | ADAMW | **ADAMW 유지** | MaskDINO 공식 |
| `SOLVER.WEIGHT_DECAY` | 0.05 | **0.05 유지** | 공식 |
| `SOLVER.BACKBONE_MULTIPLIER` | 0.1 | **0.1 유지** | 공식 (backbone lr = 1e-5) |
| `SOLVER.CLIP_GRADIENTS.CLIP_VALUE` | 0.01 | **0.01 유지** | MaskDINO 공식. transformer 안정성 |
| `SOLVER.AMP.ENABLED` | True | **False** | V100 은 BF16 미지원, FP16 AMP 는 MaskDINO transformer 에서 loss spike 보고 다수. 안정성 우선 |
| `TEST.EVAL_PERIOD` | 9785 | **2,000** | 33 회 평가. collapse 조기 감지 + early-stop patience 계산 |
| `early_stopping_patience` | 15 evals | **10 evals** (= 20k iter, 30%) | ADAMW + cosine 에선 수렴 후 회복 드묾 |
| `NUM_CLASSES` | 3 | **3** 유지 | Exp2_3cls |
| `SEED` | 42 | **42 유지** |

### 2.5 공정성 정렬 (다른 cond4_8x 모델들과의 비교 원칙)

| 원칙 | 본 v1 | 다른 모델 | 일치/차이 |
|---|---|---|---|
| 1 GPU 학습 | V100 × 1 | A100/V100 × 1 | ✅ 일치 |
| 동일 data (seed 42 샘플링) | ✅ | ✅ | ✅ |
| 동일 val | ✅ | ✅ | ✅ |
| COCO pretrained | ✅ (MaskDINO-COCO) | ✅ (각 모델 COCO) | ✅ 일치 |
| batch size | 2 | 4~12 (모델별) | ⚠️ 차이 — **모델별 최적화 batch 원칙에 따라 허용** (team 합의) |
| epoch (sample budget) | ~33 epoch (65k iter × 2 / 3,915) | ~200 epoch | ⚠️ 차이 — v1 은 **MaskDINO 수렴 관찰 후 v2 에서 조정 가능**. 본 v1 은 먼저 collapse 해결 확인 단계 |
| LR scheduler | Cosine | model-dependent | 일부 일치 |
| GPU 아키텍처 | V100 | mixed | ⚠️ 논문 limitation 명시 |

→ 공정성의 핵심(데이터·val·pretrained·1-GPU)은 일치. 배치·epoch 은 **모델별 최적화 원칙**에 따라 차이.

### 2.6 평가
- 주 지표: `segm_AP` (COCO mAP, IoU 0.50:0.05:0.95)
- 보조: AP50, AP75, per-class AP (Dirty/Inclusoes/impurities), bbox_AP
- 평가 스크립트: 기존 `Detectron2Adapter.evaluate()` (변경 없음)
- 결과 경로: `results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/eval_results/results.json` (기존 파일 덮어쓰기 전 백업 권장)

### 2.7 재현성
- seed: 42 고정 (data sampling, numpy, torch cuda)
- config 저장: `results_github/.../seed42/config.yaml` 덮어쓰기
- 환경 스냅샷: `pip list > results_github/.../seed42/pip_freeze.txt` 저장
- pretrained ckpt 해시 기록: SHA256 계산 후 config.yaml 주석

---

## 3. 코드 변경 (reviewer PASS 후에만)

### 3.1 `training/config.py`
```python
# 라인 223 부근, "maskdino" 엔트리
"weights": "/project/2026winter/ldy1118/checkpoints/maskdino/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth",
"hyperparams": {"lr": 1e-4, "batch_size": 2, "lr_scheduler": "cosine", "max_iters": 65400, "warmup_iters": 1000, "eval_period_iters": 2000, "early_stopping_patience": 10},
```

### 3.2 `training/adapters/detectron2_adapter.py`
- L253 `batch_size = min(batch_size, 2)` → 조건부 제거 (batch=2 는 이번 v1 에선 그대로 유지되므로 실질 변경 없음이지만 future-proof)
- L256-259 하드코딩된 `MIN_SIZE_TRAIN (480-640), MAX_SIZE_TRAIN=800` → **제거** (그 아래 L329-334 `input_min_size/input_max_size` 블록이 이미 같은 역할)
- L254 `cfg.SOLVER.AMP.ENABLED = True` → **False** (V100 안정성)

### 3.3 실행 스크립트
`scripts/run_exp2_cond4_8x_maskdino_retrain.sh` 신규 작성 (rtmdet_ins 스크립트를 baseline 으로 함). `JJH_ENV` 참조 제거, `TEST_ENV=/home/ldy1118/miniconda3/envs/test` 사용.

---

## 4. 검증 체크포인트 (smoke test)

본 학습 전 **2,000 iter (≈1 epoch) smoke test** 먼저 수행:
- `loss_dice` 가 4.99 에서 감소하는지 (= mask head 작동)
- GPU memory peak < 30GB (V100 32GB 한계)
- 1 eval 결과에서 segm_AP > 0 (낮아도 괜찮음, 0 이 아니면 OK)

smoke test 통과 후 본 학습 실행.

---

## 5. 리스크 및 대응

| 리스크 | 발생 시 대응 |
|---|---|
| V100 32GB 에서 1333 해상도 + batch=2 OOM | MAX_SIZE_TRAIN 을 1024 로 축소 (MaskDINO 공식값) |
| pretrained ckpt 클래스 불일치 경고 | detectron2 checkpointer 가 class_embed (80→3) auto-skip. 로그 확인 |
| loss 여전히 collapse | paper-doctor / experiment-doctor 에게 자문. warmup 증가, lr 재조정 |
| smoke test 통과했으나 후반 diverge | early-stopping 에 걸려 자동 중단, best ckpt 로 평가 |

---

## 6. 산출물
- `results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/config.yaml` (v2 config 덮어쓰기)
- `...maskdino/seed42/metrics.json` (v2 학습 로그)
- `...maskdino/seed42/eval_results/results.json` (v2 평가)
- `...maskdino/seed42/pip_freeze.txt` (환경 스냅샷)
- `...maskdino/seed42/model_best.pth` / `model_final.pth`
