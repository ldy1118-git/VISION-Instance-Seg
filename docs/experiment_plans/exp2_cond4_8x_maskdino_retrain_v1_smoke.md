# Exp2 cond4_8x MaskDINO 재학습 — **v1 (smoke test)**

**버전**: v1 (smoke test 전용, 논문 결과 불사용)
**작성일**: 2026-04-18
**작성자**: ldy (Claude Code 보조, experiment-doctor 자문 반영)
**이전 이력**: [v1 초안](./exp2_cond4_8x_maskdino_retrain_v1.md) reviewer FAIL → experiment-doctor 자문 → 본 문서 (v1 smoke) + [v2 full](./exp2_cond4_8x_maskdino_retrain_v2_full.md) 분리

---

## 1. 목적 (단 하나)

이전 MaskDINO 학습(cond4_8x)의 segm_AP=0.00 실패에서 진단된 **mask collapse (loss_dice=4.99 고정)**가 다음 조합으로 해소되는지만 확인:

- COCO pretrained MaskDINO ckpt (ImageNet R-50 대신)
- AMP off (V100 FP16 불안정 회피)
- INPUT 해상도 800→1333 복원 (min 640-800)
- LR 1e-4 (5e-5 대신, 공식 기본값 유지)

→ **AP 수치는 품질 기준이 아님**. 논문 결과로 사용하지 않음. 오직 v2 본 학습 실행 gate.

## 2. 데이터 / 모델 (v2 와 완전 동일)

| 항목 | 값 |
|---|---|
| 데이터 | cond4_8x (원본 60 + GenAI 375 + 전통 3,480 = **3,915 장**, 3 cls) |
| val | 기존 cond4_8x val (touch 금지) |
| 모델 | MaskDINO R-50 `maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml` |
| 모델 스펙 | HIDDEN_DIM=**256**, DIM_FEEDFORWARD=**2048**, 300 queries, 9 dec layers, 4-scale |
| pretrained | `/project/2026winter/ldy1118/checkpoints/maskdino/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth` (597MB, COCO instance, 46.3 AP) |
| seed | 42 |

## 3. 하이퍼파라미터

| 항목 | 값 | 근거 |
|---|---|---|
| `SOLVER.MAX_ITER` | **3,000** | ~1.5 epoch. COCO pretrained 에서 mask head 는 100-500 iter 안에 의미있는 예측 시작 (경험칙). 1.5 epoch 면 collapse 해소 여부 판단 충분 |
| `SOLVER.WARMUP_ITERS` | **300** (10%) | 짧은 run 이라 초반 안정성 확보를 위해 비율 높게 |
| `SOLVER.BASE_LR` | **1e-4** | v2 와 동일. single variable 원칙 (AMP/해상도/pretrained 3 변경만 테스트) |
| `SOLVER.IMS_PER_BATCH` | 2 | V100 32GB + 1333 해상도 한계 |
| `SOLVER.OPTIMIZER` | ADAMW | MaskDINO 공식 |
| `SOLVER.WEIGHT_DECAY` | 0.05 | 공식 |
| `SOLVER.BACKBONE_MULTIPLIER` | 0.1 | 공식 |
| `SOLVER.LR_SCHEDULER_NAME` | WarmupCosineLR | v2 와 동일 |
| `SOLVER.AMP.ENABLED` | **False** | V100 BF16 미지원, DETR 계열 FP16 불안정 (저자 repo issue #27, #45 및 Mask2Former "Training with AMP not supported") |
| `SOLVER.CLIP_GRADIENTS.CLIP_VALUE` | 0.01 (norm) | 공식. transformer 안정성 필수 |
| `INPUT.MIN_SIZE_TRAIN` | (640, 672, 704, 736, 768, 800) | cond4_8x mask_rcnn 동일 |
| `INPUT.MAX_SIZE_TRAIN` | 1333 | 동일 |
| `INPUT.MIN_SIZE_TEST` / `MAX_SIZE_TEST` | 800 / 1333 | 동일 |
| `INPUT.MASK_FORMAT` | polygon | `MaskDINODatasetMapper` 가 run-time bitmask 변환 |
| `TEST.EVAL_PERIOD` | **500** | 총 6회 eval (500,1000,1500,2000,2500,3000) → 추세 관찰 |
| `early_stopping_patience` | **999 (사실상 비활성)** | smoke 는 끝까지 돌려서 loss 곡선 전체 관찰 |

## 4. Pass/Fail 판정 기준 (AND 조건)

모든 항목 만족 시 **v2 진행 gate 통과**:

| # | 항목 | 기준 | 근거 |
|---|---|---|---|
| P1 | `loss_dice` @ iter 3,000 | **≤ 3.0** (이상적 ≤ 2.5) | DICE_WEIGHT=5.0, 정규화 dice ≤ 0.6. COCO pretrained → 3 cls 소규모는 1 epoch 내 0.3-0.5 가능 |
| P2 | `loss_dice` 감소 추세 | iter 2,500-3,000 평균 < iter 500-1,000 평균 | collapse 시 평평함 |
| P3 | `loss_mask` (BCE) @ iter 3,000 | 0 아니고 발산(>10) 아님 | 동반 지표 |
| P4 | `total_loss` | NaN/Inf 없음 | 안정성 |
| P5 | GPU peak memory | **< 31 GB** | V100 32GB 한계. v2 OOM 예방 |
| P6 | segm/AP @ 최종 eval | **> 0.0** (1 클래스라도) | collapse 해소 최종 증거. 수치 자체는 품질 평가 아님 |
| P7 | 학습 속도 | **< 3s/iter** | v2 391,600 iter × 3s = 326시간 = 13.6일 상한 |

**FAIL 시 대응**:
- P1 fail (dice 4.99 유지) → checkpointer 로그에서 `mask_embed` 로드 여부, `class_embed` skip 여부 확인 필수
- **P6 fail (segm_AP=0 at iter 3000) 이지만 P1/P2 통과** → **MAX_ITER 3000 → 5000 으로 연장 후 재판정** (AP 가 미세하게 late 로 올라오는 경우 대응). P1/P2 도 실패하면 연장 의미 없음 (doctor 재자문)
- P5 fail (OOM) → MAX_SIZE_TRAIN 1333 → 1024 (MaskDINO 공식값) 축소.
  ⚠️ **공정성 limitation**: 1024 로 fallback 시 타 cond4_8x 모델(1333) 과 해상도 불일치. 논문 §Limitation 또는 Table footnote 에 "MaskDINO was trained at max_size=1024 due to V100 32GB memory constraints, while other models used max_size=1333." 명시 필요.
- P7 fail → num_workers 증가, persistent_workers=True 또는 MAX_SIZE 축소 (상동 limitation 동반)

## 5. 실행 절차

### 5.1 사전 백업 (최초 1회)
```bash
RESULT_DIR="results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42"
if [ -d "${RESULT_DIR}" ]; then
    cp -r "${RESULT_DIR}" "${RESULT_DIR}_failed_v0_initial"
fi
```

### 5.2 환경 기록 (OUTPUT_DIR 에 저장)
```bash
git rev-parse HEAD > "${OUTPUT_DIR}/git_commit.txt"
git status --porcelain > "${OUTPUT_DIR}/git_dirty.txt"
/home/ldy1118/miniconda3/envs/test/bin/pip freeze > "${OUTPUT_DIR}/pip_freeze.txt"
sha256sum "${PRETRAINED_CKPT}" > "${OUTPUT_DIR}/pretrained_sha256.txt"
```

### 5.3 학습 실행
config.py 의 maskdino hyperparams 기본값이 smoke 용(max_iters=3000, warmup_iters=300, eval_period_iters=500)이지만, 명확성을 위해 CLI 로 재명시:

```bash
TEST_ENV=/home/ldy1118/miniconda3/envs/test
$TEST_ENV/bin/python -m training.train \
    --category Exp2_3cls --experiment exp2 --condition cond4_8x \
    --model maskdino --seed 42 \
    --max-iters 3000 --warmup-iters 300 \
    --eval-period-iters 500 \
    --early-stopping-patience 999 \
    --output-dir "${OUTPUT_DIR}"
```
(train.py 가 지원하지 않는 인자가 있다면 스크립트 구현 시 config.py 기본값에 의존 + 스크립트에서 해당 값 재확인 로그 출력)

### 5.4 Pass gate 자동 체크
smoke 스크립트 말미에서 P1-P7 자동 평가 후 통과 시 `.v1_smoke_passed` 파일 생성. v2 스크립트는 이 파일 존재 확인 후에만 실행.

### 5.5 체크포인트 로딩 검증 (log 기반)
스크립트에서 학습 로그에 다음 패턴이 있는지 확인:
- `Some model parameters or buffers are not found in the checkpoint: sem_seg_head.predictor.class_embed.*` (3 cls ≠ 80 cls 자동 skip)
- **`mask_embed` 관련 skip 메시지가 없어야 정상** (mask head COCO 지식 전이 확인)

## 6. 예상 소요

- V100 단일 + batch=2 + 1333 해상도 + AMP off 가정 → 약 2-3 시간 (3,000 iter × 2-3 s/iter)

## 7. 출력물

- `results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/` (v1 smoke 결과)
  - `config.yaml`, `metrics.json`, `eval_results/results.json`
  - `git_commit.txt`, `pip_freeze.txt`, `pretrained_sha256.txt`
  - `.v1_smoke_passed` (통과 시만)
  - `model_final.pth` (smoke 마지막 ckpt, v2 가 재활용하진 않음 — 깨끗한 COCO ckpt 에서 다시 시작)

## 8. 산출물 활용

- **논문 결과로 사용하지 않음**
- v1 PASS → v2 본 학습 실행 권한 부여
- v1 FAIL → experiment-doctor 재자문

## 9. 코드 변경 (v1 실행 전 완료 필수)

아래 변경은 v1/v2 공통 베이스. v1 실행 전 모두 반영:

### 9.1 `training/config.py` maskdino 엔트리 (L223-229)
```python
"maskdino": {
    "display_name": "MaskDINO",
    "config": "maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml",
    "weights": "/project/2026winter/ldy1118/checkpoints/maskdino/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth",
    "requires_repo": "MaskDINO",
    "hyperparams": {  # v1 smoke 기본값. CLI 로 override 가능
        "lr": 1e-4, "batch_size": 2,
        "lr_scheduler": "cosine",
        "max_iters": 3000, "warmup_iters": 300,
        "eval_period_iters": 500, "early_stopping_patience": 999,
    },
},
```

### 9.2 `training/adapters/detectron2_adapter.py` L252-260
**변경 전**:
```python
if self.model_name in ("maskdino", "mask2former"):
    batch_size = min(batch_size, 2)
    cfg.SOLVER.AMP.ENABLED = True
    cfg.INPUT.MIN_SIZE_TRAIN = (480, 512, 544, 576, 608, 640)
    cfg.INPUT.MAX_SIZE_TRAIN = 800
    cfg.INPUT.MIN_SIZE_TEST = 640
    cfg.INPUT.MAX_SIZE_TEST = 800
    print(f"  [{self.model_name}] batch_size={batch_size}, AMP=True, max_size=800 (메모리 절약)")
```

**변경 후**:
```python
# MaskDINO/Mask2Former 는 트랜스포머 기반이라 메모리 소비가 큼 → batch_size 상한 적용.
# AMP 는 _setup_maskdino/_setup_mask2former 의 False 설정을 유지 (덮어쓰지 않음).
# INPUT 해상도는 L328-334 의 hyperparams(input_min_size/input_max_size) 블록이 처리.
if self.model_name in ("maskdino", "mask2former"):
    batch_size = min(batch_size, 2)
    print(f"  [{self.model_name}] batch_size={batch_size}, AMP={cfg.SOLVER.AMP.ENABLED}")
```

### 9.3 신규 스크립트 `scripts/run_exp2_cond4_8x_maskdino_smoke_v1.sh`
- 기존 `run_exp2_cond4_8x_rtmdet_ins.sh` baseline
- `JJH_ENV` 제거 → `TEST_ENV=/home/ldy1118/miniconda3/envs/test` 로 대체
- 사전 백업 / 환경 기록 / P1-P7 자동 gate 체크 / `.v1_smoke_passed` 생성 로직 포함

## 10. 재현성

- seed 42 고정 (data sampler, numpy, torch, cuda)
- 코드 git commit hash 저장 (5.2)
- pretrained ckpt SHA256 저장 (5.2)
- pip freeze 저장 (5.2)

---

**v2 (full run) 계획은** [exp2_cond4_8x_maskdino_retrain_v2_full.md](./exp2_cond4_8x_maskdino_retrain_v2_full.md) **참조**
