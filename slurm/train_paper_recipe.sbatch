#!/bin/bash
# Retrain FiDIP HRNet-W48 with the paper recipe (default config) on SyRIP v1.1:
# 3 seeds x LAMBDA in {0, 5e-4} = 6 array tasks. Each task trains with --seed
# (deterministic kernels), then evaluates final_state.pth (last epoch, no test-set
# model selection) on Test100 (96) and Test500 (496).
#
#   mkdir -p slurm_logs && sbatch slurm/train_paper_recipe.sbatch
#   after all tasks finish:  cat runs/paper_recipe/*/result.txt
#   quick smoke test of the pipeline (not a result):
#     sbatch --array=3 --time=00:30:00 --export=ALL,RUN_TAG=smoke,EXTRA_OPTS="TRAIN.END_EPOCH 1" slurm/train_paper_recipe.sbatch
#
# Reference: the abuchele fork's paper-recipe runs (H200, 100 epochs) took ~1 h each;
# with corrected labels, one seed: LAMBDA 0 -> Test100 AP 0.935, LAMBDA 5e-4 -> 0.925
# (v1.0 Test100, so not directly comparable with v1.1 numbers).
#
#SBATCH --job-name=fidip-paper
#SBATCH --array=0-5
#SBATCH --partition=gpu                # CHECK: Explorer partition / time limit
#SBATCH --gres=gpu:h200:1              # CHECK: batch 64 at 384x288 needs ~80 GB (H200 / A100-80GB)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out

set -euo pipefail

SEEDS=(1 2 3)
LAMBDAS=(0.0 0.0005)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
LAMBDA=${LAMBDAS[$((SLURM_ARRAY_TASK_ID / 3))]}

REPO=${REPO:-$SLURM_SUBMIT_DIR}
DATA_ROOT=${DATA_ROOT:-$REPO/data/syrip}        # SyRIP v1.1 from HF omrastogi/Syrip (see README)
COCO_INIT=${COCO_INIT:-$REPO/models/coco/w48_384x288.pth}
CONDA_ENV=${CONDA_ENV:-fidip}
CFG=$REPO/experiments/coco/hrnet/w48_384x288_adam_lr1e-3_infant.yaml
# One directory per task: training auto-resumes from checkpoint.pth in its output
# dir and writes losses_*.npy to the working directory, so tasks must not share them.
RUN_DIR=$REPO/runs/paper_recipe${RUN_TAG:+_$RUN_TAG}/lambda${LAMBDA}_seed${SEED}
read -r -a EXTRA <<< "${EXTRA_OPTS:-}"   # extra config overrides, e.g. "TRAIN.END_EPOCH 1"

module load anaconda3                                 # CHECK: Explorer module name
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

for f in "$DATA_ROOT/annotations/person_keypoints_train_infant.json" \
         "$DATA_ROOT/annotations/person_keypoints_train_pre_infant.json" "$COCO_INIT"; do
    [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }
done
if [ -e "$RUN_DIR/result.txt" ]; then echo "$RUN_DIR already finished" >&2; exit 1; fi
mkdir -p "$RUN_DIR" && cd "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "task $SLURM_ARRAY_TASK_ID: seed $SEED, LAMBDA $LAMBDA, repo $(git -C "$REPO" rev-parse --short HEAD)"

COMMON=(DATASET.ROOT "$DATA_ROOT/" OUTPUT_DIR "$RUN_DIR/output" LOG_DIR "$RUN_DIR/log" WORKERS 8)

python "$REPO/tools/train_adaptive_model_hrnet.py" --cfg "$CFG" --seed "$SEED" \
    MODEL.PRETRAINED "$COCO_INIT" TRAIN.LAMBDA "$LAMBDA" "${COMMON[@]}" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee train.log

FINAL=$(find "$RUN_DIR/output" -name final_state.pth | head -n 1)
[ -n "$FINAL" ] || { echo "no final_state.pth" >&2; exit 1; }

RESULT="lambda=$LAMBDA seed=$SEED"
for split in validate_infant validate500_infant; do
    python "$REPO/tools/test_adaptive_model.py" --cfg "$CFG" \
        TEST.MODEL_FILE "$FINAL" TEST.USE_GT_BBOX True DATASET.TEST_SET "$split" \
        DEBUG.DEBUG False "${COMMON[@]}" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "test_$split.log"
    RESULT="$RESULT $(awk -F'|' -v s="$split" '/^\| adaptive/ {gsub(/ /,""); printf "%s_AP=%s %s_AR=%s", s, $3, s, $8}' "test_$split.log")"
done
echo "$RESULT" | tee result.txt
