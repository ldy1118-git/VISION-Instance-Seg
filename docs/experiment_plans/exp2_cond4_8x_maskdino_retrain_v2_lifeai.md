# Exp2 cond4_8x MaskDINO 재학습 — **v2-lifeai (full run)**

**버전**: v2-lifeai (논문 결과용 본 학습, lifeai A100 환경 적응판)
**작성일**: 2026-04-19
**작성자**: ldy (Claude Code 보조)
**선행 조건**: ahnbi3 v1 smoke 결과 분석 완료 (loss_ce 500+ warmup 정상)
**기반 문서**: `exp2_cond4_8x_maskdino_retrain_v2_full.md` (ahnbi3 V100 기준 v2)

---

## 1. 목적

cond4_8x 에서 MaskDINO (R-50) 모델의 **논문용 본 결과** 확보. 타 cond4_8x 모델 (Mask R-CNN, Cascade Mask R-CNN, Mask2Former, RTMDet-Ins) 과 **동일한 sample budget** 으로 공정 비교.

**ahnbi3 v2 대비 변경 핵심**: 서버 이전 (V100→A100). batch_size 만 변경 (2→4), 그 외 모든 학습 동역학 (sample budget, lr, warmup ratio, eval ratio) 유지.

## 2. 배경

ahnbi3 v1 smoke 에서 검증된 조합 (COCO pretrained + AMP off + 1333 해상도 + LR 1e-4) 을 그대로 유지. lifeai A100 80GB 의 메모리 여유로 batch=4 로 상향 → iter 수 절반으로 학습 시간 단축.

### 2.1 Sample budget 통일 (공정성 핵심 축)

| 모델 | batch | iter 수 | **samples seen** | epoch 환산 |
|---|---|---|---|---|
| Mask R-CNN | 12 | 65,400 | 784,800 | ≈ 200.5 |
| Cascade Mask R-CNN | 12 | 65,400 | 784,800 | ≈ 200.5 |
| Mask2Former | 2 | 391,400 | 782,800 | ≈ 200.0 |
| RTMDet-Ins | 4 | (epoch 200) | 783,000 | 200.0 |
| **MaskDINO v2-lifeai** | **4** | **195,800** | **783,200** | **200.1** |

→ 5개 모델 sample budget: 783,000 ± 1,000 (±0.13% 편차). **공정성 OK 유지**.

**근거**: He et al. "Rethinking ImageNet Pre-training" (ICCV 2019, arXiv:1811.08883) — detection/segmentation 수렴은 iteration 이 아니라 **본 sample 수**에 지배됨.

### 2.2 batch 2→4 변경 정당화

- A100 80GB 는 MaskDINO 4-scale + 1333 해상도 + batch=4 충분 수용 (예상 peak ≈ 50GB)
- per-image 메모리 footprint 동일 → mask quality / convergence 영향 무시
- batch 가 클수록 gradient 안정성 ↑ (Goyal 2017) → 오히려 유리
- iter 수 절반 → 학습 시간 절반 → 빠른 결과 확보로 논문 일정 여유

**참고**: MaskDINO 공식 COCO 학습은 8 GPU × per-GPU bs=2 = effective bs=16. 우리는 단일 GPU bs=4 로 effective bs 차이 4배. 단 He 2019 의 "sample budget 일치" 원칙으로 fair comparison 정렬.

## 3. 데이터 / 모델 (ahnbi3 v2 와 완전 동일)

| 항목 | 값 |
|---|---|
| 데이터 | cond4_8x (원본 60 + GenAI 375 + 전통 3,480 = **3,915 장**, 3 cls) |
| val | 기존 cond4_8x val (touch 금지) |
| 모델 | MaskDINO R-50 `maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml` |
| 모델 스펙 | HIDDEN_DIM=**256**, DIM_FEEDFORWARD=**2048**, 300 queries, 9 dec layers, 4-scale |
| pretrained | MaskDINO COCO ckpt 다운로드 필요 (lifeai 로컬에 저장)<br>URL: `https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth` |
| 저장 경로 | `checkpoints/maskdino/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth` (PROJECT_ROOT 기준, `CHECKPOINTS_DIR`) |
| seed | 42 |
| 서버 | **lifeai A100 80GB × 1 GPU** |
| env | **`/home/jjh0709/.conda/envs/jjh`** (jjh 환경 빌려쓰기) |

## 4. 하이퍼파라미터 (v2-lifeai 확정본)

| 항목 | 값 | ahnbi3 v2 대비 | 근거 |
|---|---|---|---|
| `SOLVER.MAX_ITER` | **195,800** | 391,600 (50%) | sample budget 783,200 유지, batch 4배 → iter 절반 |
| `SOLVER.IMS_PER_BATCH` | **4** | 2 | A100 80GB 메모리 여유. gradient 안정성 ↑ |
| `SOLVER.BASE_LR` | **1e-4** | 동일 | MaskDINO 공식. fine-tune LSR 미적용 (He 2019) |
| `SOLVER.OPTIMIZER` | **ADAMW** | 동일 | |
| `SOLVER.WEIGHT_DECAY` | **0.05** | 동일 | |
| `SOLVER.BACKBONE_MULTIPLIER` | **0.1** | 동일 | |
| `SOLVER.LR_SCHEDULER_NAME` | **WarmupCosineLR** | 동일 | |
| `SOLVER.WARMUP_ITERS` | **4,000** (2.04%) | 8,000 → 50% | warmup 비율 동일 유지 |
| `SOLVER.WARMUP_FACTOR` | **1/1000** | 동일 | |
| `SOLVER.AMP.ENABLED` | **False** | 동일 | ahnbi3 와 비교 가능성 유지. A100 BF16 사용 안 함 |
| `SOLVER.CLIP_GRADIENTS.CLIP_VALUE` | **0.01** (norm) | 동일 | |
| `INPUT.MIN_SIZE_TRAIN` | **(640, 672, 704, 736, 768, 800)** | 동일 | |
| `INPUT.MAX_SIZE_TRAIN` | **1333** | 동일 | A100 메모리 여유로 1024 fallback 불필요 |
| `INPUT.MIN_SIZE_TEST` / `MAX_SIZE_TEST` | **800 / 1333** | 동일 | |
| `INPUT.MASK_FORMAT` | polygon | 동일 | |
| `TEST.EVAL_PERIOD` | **4,000** | 8,000 → 50% | 총 ≈49회 eval 유지 |
| `SOLVER.CHECKPOINT_PERIOD` | **8,000** | 16,000 → 50% | eval 의 2배 비율 유지 |
| `early_stopping_patience` | **15 evals** (=60,000 iter, 30.6%) | 동일 (eval 횟수 기준) | iter 기준은 50%지만 비율 동일 |
| `early_stopping_metric` | `segm/AP` | 동일 | |
| `SEED` | **42** | 동일 | |
| `NUM_CLASSES` | **3** | 동일 | Exp2_3cls |

## 5. 공정성 정렬 요약 (논문 defense)

| 축 | 일치 여부 | 비고 |
|---|---|---|
| data (seed=42 샘플링) | ✅ | cond4_8x 고정 |
| val set (touch 금지) | ✅ | 동일 |
| COCO pretrained | ✅ | 각 모델 공식 ckpt |
| single GPU 학습 | ✅ | 전 모델 1 GPU |
| **sample budget (~200 epoch)** | ✅ | **783,200 ± 500** (다른 모델과 일치) |
| batch size | ⚠️ 차이 | 모델별 (2, 4, 12). MaskDINO=4 (transformer 중 가장 큼). 메모리 여유 활용 |
| LR scheduler | ⚠️ 일부 차이 | MaskDINO/mask_rcnn: Cosine. 타 모델: 원래 각자 |
| GPU 아키텍처 | ⚠️ A100 사용 (rtmdet 만 V100) | FP32 강제로 수학적 재현성 동일. limitation 섹션 명시 |

**논문 defense**: ahnbi3 v2 와 동일 (samples seen 기준 공정 비교, He 2019 protocol).

## 6. 평가

- **주 지표**: `segm_AP` (COCO mAP, IoU 0.50:0.05:0.95)
- **보조**: AP50, AP75, per-class AP (Inclusoes/Dirty/impurities), bbox_AP
- **평가 스크립트**: 기존 `Detectron2Adapter.evaluate()` (변경 없음)
- **평가 대상 ckpt**: `model_best.pth` (EarlyStoppingHook) 우선, 없으면 `model_final.pth`

## 7. 실행 절차

### 7.1 사전 준비

```bash
cd /project/ahnailab/ldy1118/VISION-Instance-Seg

# pretrained ckpt 다운로드 (CHECKPOINTS_DIR = PROJECT_ROOT/checkpoints)
mkdir -p checkpoints/maskdino
cd checkpoints/maskdino
wget https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth
cd /project/ahnailab/ldy1118/VISION-Instance-Seg

# config.py에서 weights 경로 변경 (ahnbi3 변경분 포팅)
# - MaskDINO weights URL → 로컬 ckpt 경로
# - hyperparams 블록 추가 (lr, batch, max_iters 등)
```

### 7.2 환경 기록

```bash
mkdir -p results/training/exp2/cond4_8x/Exp2_3cls/maskdino/seed42
OUTPUT_DIR=results/training/exp2/cond4_8x/Exp2_3cls/maskdino/seed42

git rev-parse HEAD > "${OUTPUT_DIR}/git_commit.txt"
git status --porcelain > "${OUTPUT_DIR}/git_dirty.txt"
/home/jjh0709/.conda/envs/jjh/bin/pip freeze > "${OUTPUT_DIR}/pip_freeze.txt"
sha256sum checkpoints/maskdino/*.pth > "${OUTPUT_DIR}/pretrained_sha256.txt"
```

### 7.3 학습 실행

```bash
JJH_PY=/home/jjh0709/.conda/envs/jjh/bin/python

CUDA_VISIBLE_DEVICES=3 $JJH_PY -m training.train \
    --category Exp2_3cls --experiment exp2 --condition cond4_8x \
    --model maskdino --seed 42 \
    --max-iters 195800 --warmup-iters 4000 \
    --eval-period-iters 4000 --early-stopping-patience 15 \
    --lr 1e-4 --batch-size 4 \
    2>&1 | tee results/logs/exp2_cond4_8x_maskdino_v2_lifeai.log
```

tmux 권장:
```bash
tmux new-session -d -s ldy_maskdino_v2 "bash scripts/run_exp2_cond4_8x_maskdino_v2_lifeai.sh"
```

### 7.4 체크포인트 로딩 검증

로그에서 다음 확인:
- `Some model parameters or buffers are not found in the checkpoint: sem_seg_head.predictor.class_embed.*` (3 vs 80 cls 자동 skip → 정상)
- `mask_embed` 관련 skip 메시지 **없어야** (mask head COCO 지식 전이 확인)

### 7.5 학습 모니터링 체크포인트

| iter | 점검 사항 |
|---|---|
| 4,000 (warmup 완료) | loss_ce ≤ 50, total_loss ≤ 1000 |
| 8,000 (첫 eval) | segm_AP > 0 (조금이라도 나오면 OK) |
| 16,000 (2번째 eval) | segm_AP > 5 (mask R-CNN 65 epoch 의 5분의 1 수준) |
| 40,000 (≈10 eval) | segm_AP > 10 |
| 80,000+ | early-stopping 진입 가능성 |

기준 미달 시 → 즉시 중단 + experiment-doctor 재자문

## 8. 예상 소요

- A100 + batch=4 + 1333 해상도 + AMP off → ≈ 1.5 s/iter
- 195,800 iter × 1.5 s/iter ≈ **293,700 s ≈ 81시간 ≈ 3.4일**
- early-stopping 으로 30-50% 지점 종료 가능 → **실제 1.5-2일 예상**

## 9. 리스크 및 대응

| 리스크 | 대응 |
|---|---|
| A100 batch=4 + 1333 OOM | batch=3 → 2 fallback (lr scaling 없음, iter 비례 증가) |
| pretrained ckpt class_embed skip 경고 | 정상 |
| lifeai 점검/재부팅 | `model_0xxxxxx.pth` 에서 resume (detectron2 기본) |
| loss 후반 diverge | early-stopping 자동 중단, model_best 평가 |
| ahnbi3 결과와 segm_AP 큰 차이 | batch 2→4 영향. 공정성은 sample budget 으로 정렬 |

## 10. 산출물

- `results/training/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/` (v2-lifeai 결과)
  - `config.yaml`, `metrics.json`, `eval_results/results.json`
  - `model_best.pth`, `model_final.pth`
  - `git_commit.txt`, `pip_freeze.txt`, `pretrained_sha256.txt`
- `results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/` (모델 가중치 제외 결과 동기화)

## 11. 재현성

- seed 42 고정 (data sampler, numpy, torch, cuda)
- git commit hash + pip freeze + ckpt SHA256 저장
- ahnbi3 v2 plan 과 sample budget / lr / warmup ratio / eval ratio 완전 일치 → cross-server 재현성 보장

## 12. ahnbi3 v2 와의 차이점 요약

| 항목 | ahnbi3 v2 | lifeai v2 | 영향 |
|---|---|---|---|
| 서버 | V100 32GB | A100 80GB | 학습 속도 ↑, 메모리 여유 ↑ |
| batch_size | 2 | 4 | gradient 안정성 ↑, iter 절반 |
| iter 수 | 391,600 | 195,800 | 50% (sample budget 동일) |
| warmup_iters | 8,000 | 4,000 | 50% (비율 2.04% 동일) |
| eval_period | 8,000 | 4,000 | 50% (49회 eval 동일) |
| 예상 시간 | 4-7일 | 1.5-2일 | A100 약 2-3배 빠름 |

## 13. 참고 문헌

ahnbi3 v2 plan 동일 참조:
- Li et al. "Mask DINO". CVPR 2023.
- Cheng et al. "Mask2Former". CVPR 2022.
- He et al. "Rethinking ImageNet Pre-training". ICCV 2019. — sample budget 공정성
- Goyal et al. "Accurate, Large Minibatch SGD". 2017. — LSR, warmup
- Liu et al. "RAdam". ICLR 2020. — AdamW 초기 variance
- Loshchilov & Hutter. "SGDR". ICLR 2017. — Cosine scheduler
