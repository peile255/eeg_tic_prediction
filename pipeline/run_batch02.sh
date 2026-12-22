#!/bin/bash
set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

PY="$HOME/eeg_tic_prediction/.venv/bin/python"

"$PY" -m py_compile src/E03_E04_batch02.py

if [ -s pipeline/batch02_jobs.tsv ]; then
    echo "Batch02 registry already exists."
    echo "Check existing jobs before resubmission."
    exit 1
fi

printf 'stage\tjob_id\n' > pipeline/batch02_jobs.tsv

for stage in AUDIT CONTROL AUC PILOT; do

    case "$stage" in
        AUDIT|AUC)
            CPU=2
            MEM=8G
            TIME=00:30:00
            ;;
        CONTROL)
            CPU=4
            MEM=16G
            TIME=02:00:00
            ;;
        PILOT)
            CPU=8
            MEM=24G
            TIME=08:00:00
            ;;
    esac

    JOB=$(sbatch --parsable \
        --job-name="B02_${stage}" \
        --cpus-per-task="$CPU" \
        --mem="$MEM" \
        --time="$TIME" \
        slurm/Batch02_worker.slurm "$stage")

    JOB="${JOB%%;*}"

    printf '%s\t%s\n' "$stage" "$JOB" \
        >> pipeline/batch02_jobs.tsv

    echo "$stage submitted: $JOB"

done

echo "========== BATCH02 SUBMITTED =========="
cat pipeline/batch02_jobs.tsv
squeue -u "$USER"
