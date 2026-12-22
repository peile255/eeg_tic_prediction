#!/bin/bash

set -euo pipefail

cd "$HOME/eeg_tic_prediction"
source configs/project_env.sh

umask 077

if [ -e pipeline/batch07i_jobs.tsv ]; then
    echo "Existing Batch07-I job manifest found."
    echo "Check existing jobs before resubmission."
    exit 1
fi

PREP=$(sbatch --parsable \
    --job-name=B07I_PREP \
    --output=logs/B07I_PREP_%j.out \
    --error=logs/B07I_PREP_%j.err \
    slurm/Batch07I_worker.slurm PREP)

PREP="${PREP%%;*}"

printf "PREP\t%s\n" "$PREP" \
    > pipeline/batch07i_jobs.tsv

AUDIT=$(sbatch --parsable \
    --job-name=B07I_AUDIT \
    --array=0-62%8 \
    --dependency=afterok:"$PREP" \
    --kill-on-invalid-dep=yes \
    --output=logs/B07I_AUDIT_%A_%a.out \
    --error=logs/B07I_AUDIT_%A_%a.err \
    slurm/Batch07I_worker.slurm AUDIT)

AUDIT="${AUDIT%%;*}"

printf "AUDIT\t%s\n" "$AUDIT" \
    >> pipeline/batch07i_jobs.tsv

REPORT=$(sbatch --parsable \
    --job-name=B07I_REPORT \
    --dependency=afterok:"$AUDIT" \
    --kill-on-invalid-dep=yes \
    --output=logs/B07I_REPORT_%j.out \
    --error=logs/B07I_REPORT_%j.err \
    slurm/Batch07I_worker.slurm REPORT)

REPORT="${REPORT%%;*}"

printf "REPORT\t%s\n" "$REPORT" \
    >> pipeline/batch07i_jobs.tsv

echo "========== BATCH07-I SUBMITTED =========="

cat pipeline/batch07i_jobs.tsv

squeue -u "$USER"
