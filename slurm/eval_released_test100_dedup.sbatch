#!/bin/bash
# Re-evaluate the released FiDIP HRNet-W48 checkpoint on SyRIP v1.1:
# deduplicated Test100 (96 images, main benchmark) and Test500 (496, for reference).
# Expected (checked locally on an RTX 3050): Test100 AP 0.929 / AR 0.947,
# Test500 AP 0.984 / AR 0.993. On v1.0 Test100 the same checkpoint gives 0.936 / 0.946.
#
#   mkdir -p slurm_logs && sbatch slurm/eval_released_test100_dedup.sbatch
#   (override paths with e.g. sbatch --export=ALL,DATA_ROOT=/path/to/syrip_v1.1 ...)
#
#SBATCH --job-name=fidip-eval-released
#SBATCH --partition=gpu                # CHECK: Explorer partition
#SBATCH --gres=gpu:v100-sxm2:1         # CHECK: any GPU works; eval needs < 8 GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
DATA_ROOT=${DATA_ROOT:-$REPO/data/syrip}       # SyRIP v1.1 from HF omrastogi/Syrip (see README)
MODEL_FILE=${MODEL_FILE:-$REPO/models/hrnet_fidip.pth}
CONDA_ENV=${CONDA_ENV:-fidip}                        # conda env create -f environment.yml
RUN_DIR=${RUN_DIR:-$REPO/runs/eval_released_${SLURM_JOB_ID}}

module load anaconda3                                # CHECK: Explorer module name
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

for f in "$DATA_ROOT/annotations/person_keypoints_validate_infant.json" \
         "$DATA_ROOT/annotations/person_keypoints_validate500_infant.json" "$MODEL_FILE"; do
    [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }
done
mkdir -p "$RUN_DIR" && cd "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "repo $(git -C "$REPO" rev-parse --short HEAD), data $DATA_ROOT, model $MODEL_FILE"

for split in validate_infant validate500_infant; do
    python "$REPO/tools/test_adaptive_model.py" \
        --cfg "$REPO/experiments/coco/hrnet/w48_384x288_adam_lr1e-3_infant.yaml" \
        TEST.MODEL_FILE "$MODEL_FILE" TEST.USE_GT_BBOX True \
        DATASET.ROOT "$DATA_ROOT/" DATASET.TEST_SET "$split" \
        OUTPUT_DIR "$RUN_DIR/output" LOG_DIR "$RUN_DIR/log" DEBUG.DEBUG False \
        WORKERS 4 2>&1 | tee "$RUN_DIR/$split.log"
done

echo "== summary (split  AP  AR)"
for split in validate_infant validate500_infant; do
    awk -F'|' -v s="$split" '/^\| adaptive/ {gsub(/ /,""); print s, $3, $8}' "$RUN_DIR/$split.log"
done | tee "$RUN_DIR/summary.txt"
