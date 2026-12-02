# MaskDINO / Mask2Former segm_AP=0 디버깅 전체 정리

**작성일**: 2026-04-19
**작성자**: ldy + Claude
**대상**: yjw (Mask2Former 디버깅 참고용), jjh (코드 변경 이력)
**관련 모델**: MaskDINO, Mask2Former (둘 다 detectron2 transformer 계열)

---

## 0. TL;DR

MaskDINO 학습이 5번 실패하고 6번째에 성공. 핵심 원인 4가지가 단계적으로 발견됨:

1. **LR too high** (1차)
2. **ImageNet backbone만 사용** (2차) → COCO pretrained 적용 필요
3. **Config-pretrained scale mismatch** (3차) → 4-scale config + 3-scale pretrained
4. **BF16 numerical underflow** (5차) → score가 정확히 0으로 quantize → AMP off (FP32) 필수

**Mask2Former는 1, 2번 동일 문제 발생 가능.** 같은 fix 적용 권장.

---

## 1. 시행착오 전체 로그

### 1차: lr=0.0015 default (lifeai, 첫 학습)
| 항목 | 값 |
|---|---|
| Config | `maskdino_R50_bs16_50ep_4s_dowsample1_2048.yaml` (4-scale) |
| Weights | `detectron2://ImageNetPretrained/torchvision/R-50.pkl` (backbone only) |
| LR | 0.0015 (DEFAULT_HYPERPARAMS) |
| Batch | 4 |
| AMP | True (강제, adapter 하드코딩) |
| Max size | 800 (강제) |
| **결과** | **60+ epoch, segm_AP=0, loss 발산** |
| 진단 | LR 너무 높음. Transformer엔 SGD/CNN 기준 LR 부적합 |

### 2차: lr=1e-4로 fix
| 항목 | 값 |
|---|---|
| Config | 4-scale (변경 없음) |
| Weights | ImageNet R-50 only (변경 없음) |
| LR | 1e-4 (MaskDINO 공식) |
| **결과** | **60 epoch, segm_AP=0, loss 233까지 감소** |
| 진단 | mask head/decoder가 random init → 3,915장으로 from-scratch 학습 불가 |

### 3차: COCO pretrained ckpt 적용 (lifeai v3 첫 시도)
| 항목 | 값 |
|---|---|
| Config | 4-scale (변경 없음) |
| Weights | `maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth` |
| LR | 1e-4 |
| **결과** | **60 epoch, segm_AP=0** |
| 진단 | pretrained ckpt 파일명 `3sd1`(3-scale) vs config `4s`(4-scale) **mismatch** |
| 증거 | 로그에 `pixel_decoder.input_proj.0~3` 전부 shape 불일치로 skip |

### 4차: 3-scale config로 변경
| 항목 | 값 |
|---|---|
| Config | `maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml` (3-scale) |
| Weights | 동일 (3sd1 pretrained) |
| LR | 1e-4 |
| AMP | **True (BF16)** |
| **결과** | **epoch 10, segm_AP=0** (이전과 다른 패턴) |
| 진단 시도 1 | "MaskDINO transformer는 epoch 30+ 까지 0이 정상" → **오진** |
| 진단 시도 2 | predictions 직접 분석:<br>- 8200개 prediction<br>- **모든 score = 정확히 0.0**<br>- bbox 위치는 다양 (x: 1311-3846, y: 963-2747)<br>- bbox 크기만 모두 0.01-0.04 픽셀 |
| **진단 결과** | **BF16 numerical underflow**<br>- BF16 mantissa 8bit 한계<br>- class_embed가 random init이라 logit 매우 음수<br>- sigmoid(매우 음수) → BF16에선 정확히 0으로 quantize<br>- 평가 시 모든 prediction filter out → segm_AP=0<br>- FP32였다면 sigmoid(-15) ≈ 3e-7 (작지만 0 아님)로 정상 평가 가능 |

### 5차: AMP off (FP32) — 성공!
| 항목 | 값 |
|---|---|
| Config | 3-scale (4차와 동일) |
| Weights | COCO pretrained (4차와 동일) |
| LR | 1e-4 (4차와 동일) |
| **AMP** | **False (FP32)** ← 핵심 변경 |
| **결과** | **epoch 3.1, segm_AP = 0.20** ← **0보다 크게 나옴!** |

---

## 2. 코드 수정 사항 (lifeai 적용 완료)

### 2.1 `training/adapters/detectron2_adapter.py`

**삭제된 하드코딩 (line 169, 205)**:
```python
# 삭제: cfg.SOLVER.AMP.ENABLED = False
# (AMP는 setup() 공통 블록에서 hyperparams[amp_enabled]로 일원 제어)
```

**삭제된 transformer 보호 블록 (line 248-260)**:
```python
# 기존:
if self.model_name in ("maskdino", "mask2former"):
    batch_size = min(batch_size, 2)        # CLI batch=4 무시당함
    cfg.SOLVER.AMP.ENABLED = True          # plan AMP=False 무시당함
    cfg.INPUT.MIN_SIZE_TRAIN = (480~640)
    cfg.INPUT.MAX_SIZE_TRAIN = 800         # plan 1333 무시당함
```

**대체 코드**: hyperparams/CLI 값 존중하도록 변경

**추가된 BF16 + TF32 가속 (train() 시작부)**:
```python
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

if self.cfg.SOLVER.AMP.ENABLED and hasattr(trainer, "_trainer"):
    inner = trainer._trainer
    if hasattr(inner, "precision"):
        inner.precision = torch.bfloat16
```
→ AMP=True여도 BF16 사용 (FP16보다 안정). 단 우리 결과는 **BF16조차 transformer에서 불안정**이므로 AMP=False가 안전.

**input_max_size fallback 변경 (line 328)**: 800 → 1333

### 2.2 `training/config.py`

**MaskDINO/Mask2Former hyperparams**:
```python
"maskdino": {
    "config": "maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml",  # 3-scale
    "weights": str(CHECKPOINTS_DIR / "maskdino" / "maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth"),
    "hyperparams": {
        "lr": 1e-4,
        "batch_size": 4,
        "lr_scheduler": "cosine",
        "amp_enabled": False,  # FP32 강제 (BF16 mode collapse 방지)
    },
},
"mask2former": {
    # weights는 아직 ImageNet R-50 (yjw가 fix 필요)
    "hyperparams": {
        "lr": 1e-4,
        "batch_size": 4,
        "lr_scheduler": "cosine",
        "amp_enabled": False,  # 동일하게 FP32 권장
    },
},
```

**DEFAULT_HYPERPARAMS**:
```python
"amp_enabled": False,  # 새로 추가
```

---

## 3. Mask2Former 적용 권장 사항 (yjw)

### 3.1 필수 변경

**A. COCO pretrained weights 다운로드 + 경로 변경**

Mask2Former COCO pretrained:
```
URL: https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/instance/maskformer2_R50_bs16_50ep/model_final_3c8ec9.pkl
```

또는 facebookresearch/Mask2Former 공식 model zoo에서 R50 instance segmentation:
```
maskformer2_R50_bs16_50ep — 43.7 mask AP
```

`config.py` 변경:
```python
"mask2former": {
    "weights": "/path/to/model_final_3c8ec9.pkl",  # ImageNet R-50.pkl 대신
}
```

**B. AMP off 확인**

이미 위 config.py에 `amp_enabled: False` 추가됨. 자동 적용.

**C. 현재 코드 pull 받기**

ldy 변경분이 git에 반영됐으면 `git pull`로 받아서 적용.

### 3.2 Mask2Former 특이점

Mask2Former는 MaskDINO와 달리 **scale 파일명 구분 없음** (config 한 종류만 R-50용).
→ 우리 3차 mismatch 같은 문제는 없을 것. **COCO pretrained만 적용하면 충분**.

### 3.3 검증 방법

학습 시작 후 첫 평가(epoch 5)에서 `segm_AP > 0` 확인:
- > 0: 정상 → 풀 학습 진행
- = 0: 추가 진단 필요 (predictions 직접 확인)

predictions 분석 코드:
```python
import json
preds = json.load(open('results/training/.../inference/coco_instances_results.json'))
scores = [p['score'] for p in preds]
print(f'score==0: {sum(1 for s in scores if s == 0.0)} / {len(preds)}')
print(f'score 분포: min={min(scores)}, max={max(scores)}, mean={sum(scores)/len(scores)}')
# 모두 정확히 0이면 BF16 underflow 의심
```

---

## 4. 핵심 교훈

1. **Pretrained는 backbone만 ≠ 전체 모델 pretrained**
   - `detectron2://ImageNetPretrained/.../R-50.pkl`은 backbone 가중치만
   - Transformer head (decoder, mask_embed)는 random init
   - 작은 데이터셋(< 10K)으로 from-scratch 학습 불가

2. **Pretrained ckpt와 config의 architecture 매칭 필수**
   - Scale, hidden dim, num queries 등 다르면 weights skip됨
   - 로그에서 `Skip loading parameter` 메시지 반드시 확인

3. **Transformer 모델은 BF16 numerical 위험**
   - FP16/BF16에서 sigmoid score가 0으로 quantize
   - 학습은 정상이지만 평가에서 모든 prediction filter out
   - **Detection/Segmentation 모델은 FP32가 안전**

4. **Loss 감소 ≠ 정상 학습**
   - Loss가 잘 내려가도 prediction이 degenerate일 수 있음
   - 평가 결과 (AP)와 raw prediction 둘 다 확인 필수

5. **하드코딩 silent override 위험**
   - adapter에서 CLI/plan 값 무시하고 강제 변경하면 디버깅 어려움
   - Pre-flight check (config.yaml dump 자동 검증) 권장

---

## 5. 참고 파일

### 코드
- `training/config.py` (model 설정)
- `training/adapters/detectron2_adapter.py` (학습 adapter)
- `training/train.py` (CLI)

### 스크립트
- `scripts/run_exp2_cond4_8x_maskdino_v3_lifeai.sh` (lifeai MaskDINO 학습)

### 계획서
- `docs/experiment_plans/exp2_cond4_8x_maskdino_retrain_v3_lifeai.md` (v3 plan, FP32 적용)

### 디버깅 결과
- `results/training/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/` (5차 성공 학습)

### Pretrained 다운로드
- MaskDINO: `https://github.com/IDEA-Research/detrex-storage/releases/tag/maskdino-v0.1.0`
- Mask2Former: `https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md`
