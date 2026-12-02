# Exp2 cond4_8x MaskDINO 재학습 — **v3-lifeai (full run)**

**버전**: v3-lifeai (v2-lifeai에 reviewer 지적 반영 + defense 섹션 추가)
**작성일**: 2026-04-19
**작성자**: ldy (Claude Code 보조, experiment-plan-reviewer + experiment-doctor 자문 반영)
**기반 문서**: `exp2_cond4_8x_maskdino_retrain_v2_full.md` (ahnbi3), `v2_lifeai.md` (v2 초안 — FAIL)

---

## 1. 목적

cond4_8x 에서 MaskDINO (R-50) 모델의 **논문용 본 결과** 확보. 타 cond4_8x 모델 (Mask R-CNN, Cascade Mask R-CNN, Mask2Former, RTMDet-Ins) 과 **동일한 sample budget** 으로 공정 비교.

**v2 대비 변경**: experiment-doctor 자문으로 adapter 하드코딩 제거 + defense 섹션(val=test, batch 이종성, single-seed) 추가.

## 2. 배경

ahnbi3 v1 smoke 에서 검증된 조합 (COCO pretrained + AMP off + 1333 해상도 + LR 1e-4) 을 그대로 유지. lifeai A100 80GB 의 메모리 여유로 batch=4 로 상향 → iter 수 절반으로 학습 시간 단축.

### 2.1 Sample budget 통일 (공정성 핵심 축)

| 모델 | batch | iter 수 | **samples seen** | epoch 환산 |
|---|---|---|---|---|
| Mask R-CNN | 12 | 65,400 | 784,800 | ≈ 200.5 |
| Cascade Mask R-CNN | 12 | 65,400 | 784,800 | ≈ 200.5 |
| Mask2Former | 2 | 391,400 | 782,800 | ≈ 200.0 |
| RTMDet-Ins | 4 | (epoch 200) | 783,000 | 200.0 |
| **MaskDINO v3-lifeai** | **4** | **195,800** | **783,200** | **200.1** |

→ 5개 모델 sample budget: 783,000 ± 1,000 (±0.13% 편차). **공정성 OK**.

**근거**: He et al. "Rethinking ImageNet Pre-training" (ICCV 2019, arXiv:1811.08883) — detection/segmentation 수렴은 iteration 이 아니라 **본 sample 수**에 지배됨.

## 3. 데이터 / 모델

| 항목 | 값 |
|---|---|
| 데이터 | cond4_8x (원본 60 + GenAI 375 + 전통 3,480 = **3,915 장**, 3 cls) |
| val | 기존 cond4_8x val (touch 금지) |
| 모델 | MaskDINO R-50 `maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml` |
| 모델 스펙 | HIDDEN_DIM=**256**, DIM_FEEDFORWARD=**2048**, 300 queries, 9 dec layers, 4-scale |
| pretrained | MaskDINO COCO ckpt 로컬 저장<br>URL: `https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth` |
| 저장 경로 | `checkpoints/maskdino/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth` (PROJECT_ROOT 기준, `CHECKPOINTS_DIR`) |
| seed | 42 |
| 서버 | **lifeai A100 80GB × 1 GPU** |
| env | **`/home/jjh0709/.conda/envs/jjh`** (jjh 환경 빌려쓰기) |

## 4. 하이퍼파라미터 (v3-lifeai 확정본)

| 항목 | 값 | 검증 방법 |
|---|---|---|
| `SOLVER.IMS_PER_BATCH` | **4** | config.yaml grep |
| `SOLVER.BASE_LR` | **1e-4** | config.yaml grep |
| `SOLVER.MAX_ITER` | **195,800** | config.yaml grep |
| `SOLVER.WARMUP_ITERS` | **4,000** (2.04%) | config.yaml grep |
| `SOLVER.AMP.ENABLED` | **False** | config.yaml grep |
| `SOLVER.OPTIMIZER` | **ADAMW** | |
| `SOLVER.WEIGHT_DECAY` | **0.05** | |
| `SOLVER.BACKBONE_MULTIPLIER` | **0.1** | |
| `SOLVER.LR_SCHEDULER_NAME` | **WarmupCosineLR** | |
| `SOLVER.CLIP_GRADIENTS.CLIP_VALUE` | **0.01** (norm) | |
| `INPUT.MIN_SIZE_TRAIN` | **(640,672,704,736,768,800)** | config.yaml grep |
| `INPUT.MAX_SIZE_TRAIN` | **1333** | config.yaml grep |
| `INPUT.MIN_SIZE_TEST / MAX_SIZE_TEST` | **800 / 1333** | |
| `TEST.EVAL_PERIOD` | **4,000** | |
| `SOLVER.CHECKPOINT_PERIOD` | **8,000** | |
| `early_stopping_patience` | **15 evals** | |
| `SEED` | **42** (single-seed) | |
| `NUM_CLASSES` | **3** | |

## 5. 공정성 정렬 요약 (논문 defense)

| 축 | 일치 여부 | 비고 |
|---|---|---|
| data (seed=42 샘플링) | ✅ | cond4_8x 고정 |
| val set (touch 금지) | ✅ | 동일 |
| COCO pretrained | ✅ | 각 모델 공식 ckpt |
| single GPU 학습 | ✅ | 전 모델 1 GPU |
| **sample budget (~200 epoch)** | ✅ | **783,200 ± 500** |
| batch size | ⚠️ 차이 | 5.3 Defense |
| LR scheduler | ⚠️ 일부 차이 | |
| GPU 아키텍처 | ⚠️ A100/V100 mixed | limitation 명시 |

### 5.1 Val = Test 동일 셋 사용에 대한 명시와 defense

본 연구의 14개 카테고리 데이터는 카테고리별 val 샘플이 50-130장 규모로, 학계 관행(train/val/test 3-way split)을 적용하면 hold-out test set이 30장 이하로 축소되어 AP 신뢰구간이 과도하게 넓어진다(COCO 지표는 일반적으로 최소 100장 이상의 평가셋을 권장, Lin et al., "Microsoft COCO", ECCV 2014). 이에 본 실험은 val 세트를 학습 중 early-stopping trigger와 최종 평가에 **동일하게** 사용한다.

이로 인해 발생 가능한 편향 최소화를 위해 다음 프로토콜을 준수한다:

1. **model-selection metric과 보고 metric의 분리**: early-stopping trigger는 `segm/AP`(mask AP 전체), 최종 보고는 `segm/AP` 외에 AP50, AP75, per-class AP를 **동시 보고**하여 특정 지표 overfit 여부를 교차 검증.
2. **모든 비교 조건에 동일한 val 사용**: cond1~cond5 및 5개 모델 전부 **같은 val 파일** 고정. val leakage가 존재하더라도 **모든 조건에 균등하게 작용** → 조건 간 상대 비교 타당성 유지.
3. **Early-stopping의 selection bias 강도**: patience=15 evals → 총 15회 checkpoint comparison. Cawley & Talbot (JMLR 2010)의 분석에 따르면 고차원 hyperparameter tuning 대비 bias 영향 제한적.
4. **Limitation 섹션 명시**: 논문에 "본 AP 수치는 동일 val 셋에 대한 early-stopping 및 최종 평가 결과이므로 절대 수치의 일반화 주장은 제한적이며, 조건 간 상대 비교가 주된 기여"를 명시.

**참고**: Cawley & Talbot, "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation" (JMLR 2010).

### 5.2 Single-seed 학습의 한계

본 MaskDINO v3-lifeai 실행은 연산 자원 제약(A100 80GB × 1 GPU, 총 1.5-2일 예상 × seed 수)과 논문 일정 제약으로 **seed=42 단일 시드 진행**. Instance segmentation의 seed variance는 AP 지표에서 통상 ±0.5~1.5 point 수준으로 보고(Picard, "Torch.manual_seed(3407) is all you need", arXiv:2109.08203, 2021), 단일 seed 결과는 이 분산 범위 내 point estimate로 해석.

단, 본 실험의 주된 주장은 "**cond1 → cond5로 augmentation을 추가할 때의 AP 변화 방향성과 상대 크기**"이며 절대 AP 값이 아님. 동일 seed 하에서 5개 조건을 비교하므로 seed-level randomness는 모든 조건에 공통 bias로 작용 → 상대 비교 타당성 보존.

향후 연구에서 3-seed 이상의 평균 ± 표준편차 리포팅으로 본 결과 robustness 재검증 권장.

재현성 확보: (1) seed=42 고정 (numpy, torch, cuda, data sampler), (2) git commit hash, pip freeze, pretrained ckpt SHA256 기록, (3) val 셋 파일 hash 기록.

**참고**: Picard, D. "Torch.manual_seed(3407) is all you need" (arXiv:2109.08203, 2021).

### 5.3 Batch size 모델별 이종성에 대한 defense

본 실험은 5개 모델(Mask R-CNN/Cascade Mask R-CNN: bs=12, MaskDINO/RTMDet-Ins: bs=4, Mask2Former: bs=2)이 서로 다른 batch size로 학습된다. 이는 각 모델의 메모리 footprint 차이(transformer 기반 모델의 attention O(N²) 메모리, 단일 A100 80GB 제약)에서 기인하며 불가피. 이 이종성이 공정 비교 타당성을 해치지 않음을 다음 4가지 축으로 방어:

1. **Sample budget 동일** (He et al., ICCV 2019, arXiv:1811.08883): 5개 모델 모두 **783,000 ± 1,000 samples** (편차 0.13%) 학습. Fine-tuning 수렴은 iteration이 아닌 seen-sample 수에 지배되므로 batch 차이 흡수.

2. **Learning rate는 각 모델 공식 recipe 유지 (LSR 미적용)**: Goyal 2017 LSR은 from-scratch ImageNet + SGD 조건의 경험식. 본 실험은 (COCO pretrained, AdamW, transformer) 3중 예외로 적용 근거 약함. 각 모델 공식 lr 유지가 "모델별 최적 세팅 간 비교" 관점에서 일관적.

3. **Gradient variance regularization 관점** (Keskar et al., ICLR 2017, arXiv:1609.04836; Smith et al., ICLR 2018, arXiv:1711.00489): small-data fine-tuning에서 작은 batch의 gradient noise는 regularizer로 작용. bs=2/4/12 차이는 "불공정"이라기보다 각 모델 recipe에 내재된 trade-off의 일부.

4. **주된 비교 축에서는 batch 고정**: 논문의 주된 기여는 "같은 모델 내 augmentation 조건(cond1-cond5) 비교"이며, 해당 비교 내에서는 batch 고정 → batch 이종성 영향 없음. 모델 간 절대 AP 비교는 부차적 분석으로 한정.

**논문 defense 문장 draft**:
> "For all five models in the cond4_8x comparison, we matched the effective training budget in terms of total samples seen (≈200 × |D| = 783,000, |D|=3,915), following the fair-comparison protocol of He et al. (ICCV 2019). Per-model batch sizes were chosen to maximize GPU utilization within each model's memory footprint on a single GPU (batch ∈ {2, 4, 12}), which is standard when comparing architectures with heterogeneous memory requirements (Transformer-based vs. CNN-based). All models use COCO-pretrained weights from the same pretraining regime, the identical augmentation-controlled training split (seed=42), and the untouched validation set."

## 6. 평가

- **주 지표**: `segm_AP` (COCO mAP, IoU 0.50:0.05:0.95)
- **보조**: AP50, AP75, per-class AP (Inclusoes/Dirty/impurities), bbox_AP
- **평가 스크립트**: 기존 `Detectron2Adapter.evaluate()`
- **평가 대상 ckpt**: `model_best.pth` (EarlyStoppingHook) 우선

## 7. 실행 절차

### 7.1 사전 준비

```bash
cd /project/ahnailab/ldy1118/VISION-Instance-Seg

# pretrained ckpt 다운로드 (CHECKPOINTS_DIR = PROJECT_ROOT/checkpoints)
mkdir -p checkpoints/maskdino
cd checkpoints/maskdino
wget https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth
cd /project/ahnailab/ldy1118/VISION-Instance-Seg

# config.py에서 MaskDINO weights 경로를 로컬 ckpt로 변경 (hyperparams에 max_iters 등 추가)
```

### 7.2 환경 기록

```bash
mkdir -p results/training/exp2/cond4_8x/Exp2_3cls/maskdino/seed42
OUTPUT_DIR=results/training/exp2/cond4_8x/Exp2_3cls/maskdino/seed42

git rev-parse HEAD > "${OUTPUT_DIR}/git_commit.txt"
git status --porcelain > "${OUTPUT_DIR}/git_dirty.txt"
/home/jjh0709/.conda/envs/jjh/bin/pip freeze > "${OUTPUT_DIR}/pip_freeze.txt"
sha256sum checkpoints/maskdino/*.pth > "${OUTPUT_DIR}/pretrained_sha256.txt"
sha256sum /home/jjh0709/gitrepo/VISION-Instance-Seg/data/*/val/_annotations.coco.json > "${OUTPUT_DIR}/val_sha256.txt"
```

### 7.3 학습 실행

**스크립트**: `scripts/run_exp2_cond4_8x_maskdino_v3_lifeai.sh` (이 계획서와 1:1 대응)

주요 CLI (스크립트 내부):
```bash
JJH_PY=/home/jjh0709/.conda/envs/jjh/bin/python

CUDA_VISIBLE_DEVICES=$GPU $JJH_PY -m training.train \
    --category Exp2_3cls --experiment exp2 --condition cond4_8x \
    --model maskdino --seed 42 \
    --max-iters 195800 --warmup-iters 4000 \
    --eval-period-iters 4000 --checkpoint-period-iters 8000 \
    --patience 15 \
    --lr 1e-4 --batch-size 4 \
    --lr-scheduler cosine
```

tmux 실행:
```bash
tmux new-session -d -s ldy_maskdino_v3 \
    "bash scripts/run_exp2_cond4_8x_maskdino_v3_lifeai.sh 3"
```

Pre-flight check는 스크립트 내부에 **자동 통합**되어 있음 (§7.4 참조). config.yaml 값이 plan과 다르면 학습 자동 중단.

### 7.4 Pre-flight check (config.yaml 검증)

학습 시작 직후 config.yaml dump 확인:

```bash
$JJH_PY -c "
import yaml
cfg = yaml.safe_load(open('results/training/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/config.yaml'))
assert cfg['SOLVER']['IMS_PER_BATCH'] == 4, f'batch={cfg[\"SOLVER\"][\"IMS_PER_BATCH\"]}'
assert cfg['SOLVER']['AMP']['ENABLED'] == False, f'AMP={cfg[\"SOLVER\"][\"AMP\"][\"ENABLED\"]}'
assert cfg['INPUT']['MAX_SIZE_TRAIN'] == 1333, f'MAX_SIZE={cfg[\"INPUT\"][\"MAX_SIZE_TRAIN\"]}'
assert cfg['SOLVER']['MAX_ITER'] == 195800, f'MAX_ITER={cfg[\"SOLVER\"][\"MAX_ITER\"]}'
assert cfg['SOLVER']['BASE_LR'] == 1e-4, f'LR={cfg[\"SOLVER\"][\"BASE_LR\"]}'
print('Pre-flight check PASSED')
"
```

### 7.5 체크포인트 로딩 검증

로그에서 다음 확인:
- `Skip loading parameter 'sem_seg_head.predictor.class_embed.weight'` (3 vs 80 cls → 정상)
- `Skip loading parameter 'criterion.empty_weight'` (3+1 vs 80+1 → 정상)
- `mask_embed` 관련 skip 메시지 **없어야** (mask head COCO 지식 전이 확인)

### 7.6 학습 모니터링 체크포인트

| iter | 점검 사항 | 기준 미달 시 |
|---|---|---|
| 4,000 (warmup 완료) | loss_ce ≤ 50, total_loss ≤ 1000 | 즉시 중단 |
| 8,000 (첫 eval) | segm_AP > 0 | experiment-doctor 재자문 |
| 16,000 (2번째) | segm_AP > 5 | 학습 이상 진단 |
| 40,000 (10 eval) | segm_AP > 10 | |
| 80,000+ | early-stopping 진입 가능성 | |

## 8. 예상 소요

- A100 + batch=4 + 1333 해상도 + AMP off → ≈ 1.5 s/iter
- 195,800 × 1.5 ≈ 293,700 s ≈ **81시간 ≈ 3.4일** (최대)
- early-stopping 30-50% 지점 종료 가능 → **실제 1.5-2일 예상**

## 9. 리스크 및 대응

| 리스크 | 대응 |
|---|---|
| A100 batch=4 + 1333 OOM | batch=3 → 2 fallback (iter 비례 증가) |
| pretrained class_embed skip 경고 | 정상 |
| lifeai 점검/재부팅 | `model_0xxxxxx.pth` resume (detectron2 기본) |
| loss 후반 diverge | early-stopping 자동 중단 |
| ahnbi3 결과와 segm_AP 큰 차이 | batch 2→4 영향. sample budget으로 정렬 |

## 10. 산출물

- `results/training/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/`
  - `config.yaml`, `metrics.json`, `eval_results/results.json`
  - `model_best.pth`, `model_final.pth`
  - `git_commit.txt`, `pip_freeze.txt`, `pretrained_sha256.txt`, `val_sha256.txt`
- `results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/` (모델 가중치 제외)

## 11. 재현성

- seed 42 고정 (data sampler, numpy, torch, cuda)
- git commit hash + pip freeze + ckpt SHA256 + val SHA256 저장
- ahnbi3 v2 plan 과 sample budget / lr / warmup ratio / eval ratio 완전 일치
- **코드 변경 이력 문서화**: `detectron2_adapter.py`의 transformer 하드코딩 블록 제거. 이전 완료된 MaskDINO/Mask2Former 결과(segm_AP=0)는 수정 전 버전에서 학습됨 → git commit으로 구분

## 12. ahnbi3 v2 / lifeai v2 대비 차이점

| 항목 | ahnbi3 v2 | lifeai v2 (FAIL) | **lifeai v3 (확정)** |
|---|---|---|---|
| 서버 | V100 32GB | A100 80GB | A100 80GB |
| batch_size | 2 | 4 | 4 |
| iter 수 | 391,600 | 195,800 | 195,800 |
| AMP | False | False | False |
| MAX_SIZE | 1333 | 1333 | 1333 |
| adapter 하드코딩 | 있음 (ahnbi3 env) | 있음 (블로킹) | **제거됨** |
| val=test defense | 미명시 | 미명시 | **§5.1 추가** |
| batch 이종성 defense | sample budget만 | sample budget만 | **§5.3 4축 추가** |
| single-seed 한계 | 미명시 | 미명시 | **§5.2 추가** |
| Pre-flight check | 없음 | 없음 | **§7.4 추가** |

## 13. 참고 문헌

- Li et al. "Mask DINO". CVPR 2023. arXiv:2206.02777
- Cheng et al. "Mask2Former". CVPR 2022. arXiv:2112.01527
- He et al. "Rethinking ImageNet Pre-training". ICCV 2019. arXiv:1811.08883 — sample budget 공정성
- Goyal et al. "Accurate, Large Minibatch SGD". 2017. arXiv:1706.02677 — LSR, warmup
- Keskar et al. "On Large-Batch Training for Deep Learning". ICLR 2017. arXiv:1609.04836 — batch-generalization gap
- Smith et al. "Don't Decay the Learning Rate, Increase the Batch Size". ICLR 2018. arXiv:1711.00489 — gradient noise scale
- Liu et al. "RAdam". ICLR 2020. arXiv:1908.03265 — AdamW 초기 variance
- Loshchilov & Hutter. "SGDR". ICLR 2017. arXiv:1608.03983 — Cosine scheduler
- Cawley & Talbot. JMLR 2010 — model selection bias
- Picard, D. arXiv:2109.08203, 2021 — single-seed 한계
- Pineau et al. JMLR 2021. arXiv:2003.12206 — reproducibility crisis
- Lin et al. "Microsoft COCO". ECCV 2014 — mAP 평가 규모
