#!/bin/bash
set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

if [ -s pipeline/batch04a_jobs.tsv ]; then
    echo "Batch04A already submitted."
    exit 1
fi

PY="$HOME/eeg_tic_prediction/.venv/bin/python"

"$PY" -m py_compile src/Batch04A_generalization.py

printf 'stage\tjob_id\n' > pipeline/batch04a_jobs.tsv

TRAIN=$(sbatch --parsable \
    --job-name=B04A_TRAIN \
    --array=0-51%8 \
    slurm/Batch04A_worker.slurm train)

TRAIN="${TRAIN%%;*}"

printf 'TRAIN\t%s\n' "$TRAIN" \
    >> pipeline/batch04a_jobs.tsv

REPORT=$(sbatch --parsable \
    --job-name=B04A_REPORT \
    --dependency="afterok:$TRAIN" \
    --kill-on-invalid-dep=yes \
    --cpus-per-task=2 \
    --mem=8G \
    --time=01:00:00 \
    slurm/Batch04A_worker.slurm aggregate)

REPORT="${REPORT%%;*}"

printf 'REPORT\t%s\n' "$REPORT" \
    >> pipeline/batch04a_jobs.tsv

echo "========== BATCH04A SUBMITTED =========="
cat pipeline/batch04a_jobs.tsv

squeue -u "$USER"
