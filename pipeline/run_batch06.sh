#!/bin/bash
set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"
source configs/project_env.sh

test ! -e pipeline/batch06_jobs.tsv
test ! -e results/Batch06/summary.json

"$EEG_ROOT/.venv/bin/python" -m py_compile \
    src/Batch06_feature_robustness.py

bash -n slurm/Batch06_worker.slurm

JOBS=pipeline/batch06_jobs.tsv

printf "stage\tjob_id\n" > "$JOBS"

IDENTITY=$(sbatch --parsable \
    --job-name=B06_ID \
    slurm/Batch06_worker.slurm identity)

IDENTITY="${IDENTITY%%;*}"
printf "IDENTITY\t%s\n" "$IDENTITY" >> "$JOBS"

TRAIN=$(sbatch --parsable \
    --job-name=B06_TRAIN \
    --array=0-51%8 \
    slurm/Batch06_worker.slurm train)

TRAIN="${TRAIN%%;*}"
printf "TRAIN\t%s\n" "$TRAIN" >> "$JOBS"

REPORT=$(sbatch --parsable \
    --job-name=B06_REPORT \
    --dependency="afterok:${IDENTITY}:${TRAIN}" \
    --kill-on-invalid-dep=yes \
    --cpus-per-task=2 \
    --mem=8G \
    --time=01:00:00 \
    slurm/Batch06_worker.slurm report)

REPORT="${REPORT%%;*}"
printf "REPORT\t%s\n" "$REPORT" >> "$JOBS"

echo "========== BATCH06 SUBMITTED =========="
cat "$JOBS"
squeue -u "$USER"
