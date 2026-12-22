#!/bin/bash
set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

if [ -s pipeline/batch03_jobs.tsv ]; then
    echo "Batch03 already submitted. Check existing jobs."
    exit 1
fi

PY="$HOME/eeg_tic_prediction/.venv/bin/python"

"$PY" -m py_compile src/Batch03_extended.py

printf 'stage\tjob_id\n' > pipeline/batch03_jobs.tsv

PREP=$(sbatch --parsable \
    --job-name=B03_PREP \
    --cpus-per-task=2 \
    --mem=8G \
    --time=00:30:00 \
    slurm/Batch03_worker.slurm prepare)

PREP="${PREP%%;*}"

printf 'PREP\t%s\n' "$PREP" \
    >> pipeline/batch03_jobs.tsv

TRAIN=$(sbatch --parsable \
    --job-name=B03_TRAIN \
    --dependency="afterok:$PREP" \
    --kill-on-invalid-dep=yes \
    --array=0-216%8 \
    slurm/Batch03_worker.slurm train)

TRAIN="${TRAIN%%;*}"

printf 'TRAIN\t%s\n' "$TRAIN" \
    >> pipeline/batch03_jobs.tsv

REPORT=$(sbatch --parsable \
    --job-name=B03_REPORT \
    --dependency="afterok:$TRAIN" \
    --kill-on-invalid-dep=yes \
    --cpus-per-task=2 \
    --mem=8G \
    --time=00:30:00 \
    slurm/Batch03_worker.slurm aggregate)

REPORT="${REPORT%%;*}"

printf 'REPORT\t%s\n' "$REPORT" \
    >> pipeline/batch03_jobs.tsv

echo "========== BATCH03 SUBMITTED =========="
cat pipeline/batch03_jobs.tsv
squeue -u "$USER"
