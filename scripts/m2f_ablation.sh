#!/bin/bash
# 사용법: bash m2f_ablation.sh <GPU> <suffix> <lr> <freeze:0|5> <num_q:0(default)|N> <batch>
set -e
cd /project/2026winter/ldy1118/VISION-Instance-Seg
GPU=${1:?}; SUFFIX=${2:?}; LR=${3:-1e-4}; FREEZE=${4:-5}; NUM_Q=${5:-0}; BATCH=${6:-2}
PY=/home/ldy1118/miniconda3/envs/test/bin/python
OUT=results/training/exp2/cond4_8x/Exp2_3cls/mask2former/seed42_${SUFFIX}
LOG=results/logs/exp2_cond4_8x_mask2former_${SUFFIX}.log
rm -rf "${OUT}"
[ "$FREEZE" -gt 0 ] && export MASK2FORMER_FREEZE_BACKBONE=$FREEZE || unset MASK2FORMER_FREEZE_BACKBONE
[ "$NUM_Q" -gt 0 ] && export MASK2FORMER_NUM_QUERIES=$NUM_Q || unset MASK2FORMER_NUM_QUERIES
echo "===== $SUFFIX lr=$LR fr=$FREEZE q=$NUM_Q batch=$BATCH ====="
CUDA_VISIBLE_DEVICES=$GPU $PY -m training.train \
  --category Exp2_3cls --experiment exp2 --condition cond4_8x \
  --model mask2former --seed 42 --output-suffix "${SUFFIX}" \
  --max-iters 195800 --warmup-iters 4000 \
  --eval-period-iters 1000 --checkpoint-period-iters 2000 \
  --patience 20 --lr ${LR} --batch-size ${BATCH} --lr-scheduler cosine \
  2>&1 | tee "${LOG}"
