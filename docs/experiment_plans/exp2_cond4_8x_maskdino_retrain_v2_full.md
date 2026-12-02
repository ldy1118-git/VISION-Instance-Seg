# Exp2 cond4_8x MaskDINO 재학습 — **v2 (full run)**

**버전**: v2 (논문 결과용 본 학습)
**작성일**: 2026-04-18
**작성자**: ldy (Claude Code 보조, experiment-doctor 자문 반영)
**선행 조건**: [v1 smoke](./exp2_cond4_8x_maskdino_retrain_v1_smoke.md) PASS (`.v1_smoke_passed` 파일 존재)

---

## 1. 목적

cond4_8x 에서 MaskDINO (R-50) 모델의 **논문용 본 결과** 확보. 타 cond4_8x 모델 (Mask R-CNN, Cascade Mask R-CNN, Mask2Former, RTMDet-Ins) 과 **동일한 sample budget** 으로 공정 비교.

## 2. 배경

v1 smoke 에서 검증된 조합 (COCO pretrained + AMP off + 1333 해상도 + LR 1e-4) 을 그대로 유지하면서, **타 모델과 동일한 "본 sample 수" 학습 예산**을 맞춤.

### 2.1 Sample budget 통일 (공정성 핵심 축)

| 모델 | batch | iter 수 | **samples seen** | epoch 환산 |
|---|---|---|---|---|
| Mask R-CNN | 12 | 65,400 | 784,800 | ≈ 200.5 |
| Cascade Mask R-CNN | 12 | 65,400 | 784,800 | ≈ 200.5 |
| Mask2Former | 2 | 391,400 | 782,800 | ≈ 200.0 |
| RTMDet-Ins | 4 | (epoch 기반 200ep) | 783,000 | 200.0 |
| **MaskDINO v2** | **2** | **391,600** | **783,200** | **200.1** |

→ 5개 모델 sample budget: 783,000 ± 1,000 (±0.13% 편차). **공정성 OK**.

**근거**: He et al. "Rethinking ImageNet Pre-training" (ICCV 2019, arXiv:1811.08883) — detection/segmentation 수렴은 iteration 이 아니라 **본 sample 수**에 지배됨. 따라서 sample budget 일치가 fair comparison 의 기본 축.

## 3. 데이터 / 모델 (v1 과 완전 동일)

| 항목 | 값 |
|---|---|
| 데이터 | cond4_8x (원본 60 + GenAI 375 + 전통 3,480 = **3,915 장**, 3 cls) |
| val | 기존 cond4_8x val (touch 금지) |
| 모델 | MaskDINO R-50 `maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml` |
| 모델 스펙 | HIDDEN_DIM=**256**, DIM_FEEDFORWARD=**2048**, 300 queries, 9 dec layers, 4-scale |
| pretrained | `/project/2026winter/ldy1118/checkpoints/maskdino/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth` |
| seed | 42 |
| 서버 | ahnbi3 V100 32GB × 1 GPU |
| env | `/home/ldy1118/miniconda3/envs/test` |

## 4. 하이퍼파라미터 (v2 확정본)

| 항목 | 값 | 근거 |
|---|---|---|
| `SOLVER.MAX_ITER` | **391,600** | 3,915 / 2 × 200 = 391,500, ceil 반영. sample budget 783,200 |
| `SOLVER.IMS_PER_BATCH` | **2** | V100 32GB + 1333 해상도 한계. Mask2Former 와 동일 batch (transformer 끼리 직접 비교 용이) |
| `SOLVER.BASE_LR` | **1e-4** | MaskDINO 공식 기본값. fine-tune 관행상 LSR 미적용 (He 2019, Li 2023, repo issue #27/#45). warmup 으로 초기 안정성 확보 |
| `SOLVER.OPTIMIZER` | **ADAMW** | MaskDINO 공식 |
| `SOLVER.WEIGHT_DECAY` | **0.05** | 공식 |
| `SOLVER.BACKBONE_MULTIPLIER` | **0.1** (→ backbone lr = 1e-5) | 공식 |
| `SOLVER.LR_SCHEDULER_NAME` | **WarmupCosineLR** | exp1_v2 정렬 + early-stop 친화. SGDR (Loshchilov 2017) 원리 |
| `SOLVER.WARMUP_ITERS` | **8,000** (2.04%) | reviewer 최소치 2% 충족. Goyal 2017 + RAdam (Liu 2020) AdamW 초기 variance 완화. 공식 1000 이탈 정당화: 소규모 fine-tune |
| `SOLVER.WARMUP_FACTOR` | **1/1000** | 공식 |
| `SOLVER.AMP.ENABLED` | **False** | V100 BF16 미지원, DETR 계열 FP16 불안정 |
| `SOLVER.CLIP_GRADIENTS.CLIP_VALUE` | **0.01** (norm) | 공식. transformer 안정성 필수 |
| `INPUT.MIN_SIZE_TRAIN` | **(640, 672, 704, 736, 768, 800)** | cond4_8x mask_rcnn 동일 해상도 → 해상도 공정 |
| `INPUT.MAX_SIZE_TRAIN` | **1333** | 동일. V100 OOM 시 1024 로 fallback |
| `INPUT.MIN_SIZE_TEST` / `MAX_SIZE_TEST` | **800 / 1333** | 동일 |
| `INPUT.MASK_FORMAT` | polygon | `MaskDINODatasetMapper` run-time 변환 |
| `TEST.EVAL_PERIOD` | **8,000** | 총 ≈49회 eval. ≈4 epoch 간격 |
| `SOLVER.CHECKPOINT_PERIOD` | **16,000** | eval 의 2배 (용량 관리), rotation max_to_keep=1 |
| `early_stopping_patience` | **15 evals** (=120,000 iter, 30.6%) | 소규모 + Cosine 환경 reviewer 권장 30-50% 하한 |
| `early_stopping_metric` | `segm/AP` | 주 평가 지표와 일치 |
| `SEED` | **42** | 일관성 |
| `NUM_CLASSES` | **3** | Exp2_3cls |

## 5. 공정성 정렬 요약 (논문 defense)

| 축 | 일치 여부 | 비고 |
|---|---|---|
| data (seed=42 샘플링) | ✅ | cond4_8x 고정 |
| val set (touch 금지) | ✅ | 동일 |
| COCO pretrained | ✅ | 각 모델 공식 ckpt (MaskDINO 46.3 AP 포함) |
| single GPU 학습 | ✅ | 전 모델 1 GPU |
| **sample budget (~200 epoch)** | ✅ | **783,200 ± 500** (다른 모델과 일치) |
| batch size | ⚠️ 차이 | 모델별 (2, 4, 12). transformer 계열은 per-image 메모리 4-5배 → 불가피. 공식 COCO bs 도 per-GPU=2 |
| LR scheduler | ⚠️ 일부 차이 | MaskDINO/mask_rcnn: Cosine. 타 모델: 원래 각자 |
| GPU 아키텍처 | ⚠️ V100/A100 mixed | FP32 강제로 수학적 재현성 동일. limitation 섹션 명시 |

**논문 defense 문장 draft** (experiment-doctor 제안):
> "For all five models in the cond4_8x comparison, we matched the effective training budget in terms of total samples seen (≈200 × |D| = 783,000, |D|=3,915), following the fair-comparison protocol of He et al. (ICCV 2019). Per-model batch sizes were chosen to maximize GPU utilization within each model's memory footprint on a single GPU (batch ∈ {2, 4, 12}), which is standard when comparing architectures with heterogeneous memory requirements (Transformer-based vs. CNN-based). All models use COCO-pretrained weights from the same pretraining regime, the identical augmentation-controlled training split (seed=42), and the untouched validation set."

## 6. 평가

- **주 지표**: `segm_AP` (COCO mAP, IoU 0.50:0.05:0.95)
- **보조**: AP50, AP75, per-class AP (Dirty/Inclusoes/impurities), bbox_AP
- **평가 스크립트**: 기존 `Detectron2Adapter.evaluate()` (변경 없음)
- **평가 대상 ckpt**: `model_best.pth` (EarlyStoppingHook 이 저장) 우선, 없으면 `model_final.pth`

## 7. 실행 절차

### 7.1 선행 체크 (v1 gate)
```bash
V1_FLAG="results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/.v1_smoke_passed"
if [ ! -f "${V1_FLAG}" ]; then
    echo "[ERROR] v1 smoke 가 PASS 되지 않음. v1 먼저 실행 및 통과 필요."
    exit 1
fi
```

### 7.2 v1 smoke 결과 정리 (v2 시작 직전)
```bash
RESULT_DIR="results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42"
# v1 smoke 결과 별도 보관
mv "${RESULT_DIR}" "${RESULT_DIR}_v1_smoke_$(date +%Y%m%d)"
mkdir -p "${RESULT_DIR}"
```

### 7.3 환경 기록 (OUTPUT_DIR 에 저장)
```bash
git rev-parse HEAD > "${OUTPUT_DIR}/git_commit.txt"
git status --porcelain > "${OUTPUT_DIR}/git_dirty.txt"
/home/ldy1118/miniconda3/envs/test/bin/pip freeze > "${OUTPUT_DIR}/pip_freeze.txt"
sha256sum "${PRETRAINED_CKPT}" > "${OUTPUT_DIR}/pretrained_sha256.txt"
```

### 7.4 학습 실행
```bash
TEST_ENV=/home/ldy1118/miniconda3/envs/test
$TEST_ENV/bin/python -m training.train \
    --category Exp2_3cls --experiment exp2 --condition cond4_8x \
    --model maskdino --seed 42 \
    --max-iters 391600 --warmup-iters 8000 \
    --eval-period 8000 --early-stopping-patience 15
```

### 7.5 체크포인트 로딩 검증
로그에서 다음 확인:
- `Some model parameters or buffers are not found in the checkpoint: sem_seg_head.predictor.class_embed.*` (3 vs 80 cls 자동 skip)
- `mask_embed` 관련 skip 메시지 **없어야 정상** (mask head COCO 지식 전이 확인)

## 8. 예상 소요

- V100 단일 + batch=2 + 1333 해상도 + AMP off → 2-3 s/iter
- 391,600 iter × 2.5 s/iter ≈ **979,000 s ≈ 272시간 ≈ 11.3일**
- early-stopping 으로 실제 30-50% 지점에서 종료 가능 → **실제 4-7일 예상**

## 9. 리스크 및 대응

| 리스크 | 대응 |
|---|---|
| V100 에서 1333 + batch=2 OOM | MAX_SIZE_TRAIN 1333 → 1024 (MaskDINO 공식 1024 LSJ) |
| pretrained ckpt class_embed skip 경고 | 정상. `mask_embed` 만 로드되면 OK |
| 학습 중 서버 재부팅/interrupt | `model_0xxxxxx.pth` 에서 resume (detectron2 기본 지원) |
| loss 후반 diverge | early-stopping patience=15 evals 에 걸려 자동 중단, best ckpt 평가 |
| v1 pass 했으나 v2 긴 학습 중 collapse 재발 | 저장된 중간 metrics 분석 → experiment-doctor 재자문 |

## 10. 산출물

- `results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/` (v2 결과, 최종본)
  - `config.yaml` (덮어쓰기)
  - `metrics.json` (학습 로그)
  - `eval_results/results.json` (최종 평가)
  - `model_best.pth` + `model_final.pth`
  - `git_commit.txt`, `pip_freeze.txt`, `pretrained_sha256.txt`
- 논문 Table/Figure 갱신: exp2 cond4_8x MaskDINO 수치 반영

## 11. 재현성

- seed 42 고정 (data sampler, numpy, torch, cuda)
- git commit hash + pip freeze + ckpt SHA256 저장
- (optional) PyTorch deterministic mode: `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` → 속도 10-20% 저하 trade-off. 최종 논문용은 켤지 검토

## 12. 참고 문헌

- Li et al. "Mask DINO". CVPR 2023. arXiv:2206.02777
- Cheng et al. "Mask2Former". CVPR 2022. arXiv:2112.01527
- He et al. "Rethinking ImageNet Pre-training". ICCV 2019. arXiv:1811.08883 — sample budget 공정성
- Goyal et al. "Accurate, Large Minibatch SGD". arXiv:1706.02677 — LSR, warmup
- Liu et al. "RAdam". ICLR 2020. arXiv:1908.03265 — AdamW 초기 variance
- Carion et al. "DETR". ECCV 2020. arXiv:2005.12872 — transformer detection warmup/LR 원류
- Loshchilov & Hutter. "SGDR: Stochastic Gradient Descent with Warm Restarts". ICLR 2017. arXiv:1608.03983 — Cosine scheduler
- Pineau et al. "Improving Reproducibility in ML Research". JMLR 2021. arXiv:2003.12206
- Vaswani et al. "Attention Is All You Need". NeurIPS 2017 — HIDDEN_DIM vs FFN 용어
