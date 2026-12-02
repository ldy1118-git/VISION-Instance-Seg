# ahnbi3 작업 이어가기 — 컨텍스트 핸드오프

**작성일**: 2026-04-18
**작성자**: ldy + Claude (lifeai 세션)
**목적**: lifeai 서버 점검 동안 ahnbi3에서 작업 이어하기

---

## 1. 현재 진행 상황

### 실험2 cond4_8x Phase3 (5모델 비교)

| 모델 | 담당 | 서버 | 상태 | segm_AP |
|---|---|---|---|---:|
| mask_rcnn | (Phase2 완료) | lifeai | 완료 | **14.13** |
| cascade_mask_rcnn | (Phase2 완료) | lifeai | 완료 | **16.41** ⭐ |
| **maskdino** | **ldy** | lifeai | **학습 중단** (60ep, segm_AP=0) | 0.00 |
| mask2former | yjw | lifeai | 진행 중? | - |
| cascade_rcnn | jjh | lifeai | mmdet 디버깅 보류 | - |
| solov2 | jjh | lifeai | mmdet 디버깅 보류 | - |
| **rtmdet_ins** | **ldy** | **ahnbi3** | **완료** | **0.041** (epoch 30 best) |

### 핵심 발견
- cond4_8x가 cond4_1x~10x 중 **mask_rcnn 계열 최고 성능** (segm_AP 16.41)
- MaskDINO: lr=0.0015 → 0.0001 바꿨는데도 segm_AP=0 → **근본 원인은 lr 아닌 듯**
- 의심: **MaskDINO weights가 ImageNet R-50 backbone만 → COCO pretrained 필요**
  - mmdet도 같은 문제였고 진호형이 commit 964d81c에서 고침
  - MaskDINO/Mask2Former도 같은 fix 필요

---

## 2. PR 상태

**PR #16 (생성 예정)**: `feat/ldy/exp2-phase3-results` → dev
- 브랜치: `feat/ldy/exp2-phase3-results`
- 푸시 완료, GitHub에서 PR 만들면 됨
- URL: https://github.com/Wlsghdh/VISION-Instance-Seg/pull/new/feat/ldy/exp2-phase3-results

**포함 파일:**
- `results_github/exp2/cond4_8x/Exp2_3cls/maskdino/seed42/{config.yaml, metrics.json}`
- `results_github/exp2/cond4_8x/Exp2_3cls/rtmdet_ins/seed42/{config.py, eval_results/results.json}`

---

## 3. ahnbi3 환경 셋업 (완료)

- conda 시스템 환경: `/opt/anaconda3/` (Python 3.12)
- conda 가상환경: `test` (Python 3.11) — `/home/ldy1118/.conda/envs/test/`
- Node.js: `~/local/node/bin/` (v22.16.0)
- Claude Code: `~/local/node/bin/claude` (v2.1.112)
- 프로젝트: `/project/2026winter/ldy1118/VISION-Instance-Seg/` (dev 브랜치)
- 데이터:
  - `data/`: jjh0709 폴더에 있음 (`/home/jjh0709/gitrepo/VISION-Instance-Seg/data/`)
  - `data_augmented/`: ldy 폴더에 복사 완료 (Casting, Console, Wood만)
- mmdet/torch: rtmdet_ins용 설치 완료

---

## 4. lifeai 환경 (참고)

- 작업 디렉토리: `/project/ahnailab/ldy1118/VISION-Instance-Seg/`
- conda 환경: jjh의 `/home/jjh0709/.conda/envs/jjh/` 빌려 씀 (`-p` 절대경로)
- MaskDINO/Mask2Former repo: `/project/ahnailab/ldy1118/{MaskDINO,Mask2Former}` 심볼릭 링크 → `/home/jjh0709/gitrepo/...`

---

## 5. 다음 할 일 (우선순위)

### A. PR #16 머지 (즉시)
- GitHub에서 PR 생성 → 진호형 리뷰 → merge

### B. MaskDINO 디버깅 (서버 점검 후)
1. 진호형한테 MaskDINO COCO pretrained weights 적용 가능한지 확인
2. config.py의 `MODELS["maskdino"]["weights"]` 변경
3. 재학습 → segm_AP > 0 확인
4. Mask2Former도 같은 작업 필요할 가능성

### C. 결과 분석 + 논문
- cond4_8x × 5모델 결과 정리
- mask_rcnn(14.13), cascade_mask_rcnn(16.41), rtmdet_ins(4.1) 비교
- maskdino, mask2former, cascade_rcnn, solov2는 디버깅 후 추가

---

## 6. 주요 파일/스크립트 위치

### 스크립트
- `scripts/run_exp2_cond4_8x_5models.sh` — 진호형이 만든 5모델 통합 (lifeai 경로 수정 버전)
- `scripts/run_exp2_phase3_ldy.sh` — ldy 전용 (maskdino만)
- `scripts/run_exp2_ldy.sh` — Phase2 (cond4_7x~10x × 2모델, 완료)

### 결과 (results_github/)
- `exp2/cond4_7x ~ cond4_10x/Exp2_3cls/{mask_rcnn, cascade_mask_rcnn}/` — Phase2 ldy 결과
- `exp2/cond4_8x/Exp2_3cls/{maskdino, rtmdet_ins}/` — Phase3 ldy 결과

### 문서
- `docs/정보과학회_논문_실험_전체계획서.md` — 전체 실험 계획
- `docs/exp2_assignment.md` — 담당 분배 (구버전, 무시)

---

## 7. 자주 쓰는 명령어 (ahnbi3 기준)

```bash
# conda
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate test

# tmux 세션 확인
tmux list-sessions
tmux attach -t rtmdet  # 또는 다른 세션명

# GPU 확인
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

# git
cd /project/2026winter/ldy1118/VISION-Instance-Seg
git status
git pull origin dev
```
