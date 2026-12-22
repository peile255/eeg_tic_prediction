#!/bin/bash
set -euo pipefail

cd "$HOME/eeg_tic_prediction"

echo "========== CURRENT JOBS =========="
squeue -u "$USER"

echo "========== ACCOUNTING =========="

while IFS=$'\t' read -r stage job
do
    [ "$stage" = "stage" ] && continue
    echo "----- $stage | $job -----"

    sacct -X -j "$job" \
        --format=JobID,JobName,State,Elapsed,ExitCode
done < pipeline/batch06_jobs.tsv

echo "========== TRAINING PROGRESS =========="

DONE=$(find results/Batch06/tasks \
    -name summary.json -type f | wc -l)

echo "Completed patient tasks: $DONE / 52"

echo "========== IDENTITY ANALYSIS =========="

if [ -f results/Batch06/identity_summary.csv ]; then
    cat results/Batch06/identity_summary.csv
fi

echo "========== FINAL RESULTS =========="

if [ -f results/Batch06/summary.json ]; then
    cat results/Batch06/summary.json
    echo
    cat results/Batch06/patient_macro_metrics.csv
else
    echo "Final report not available yet."
fi

echo "========== RECENT LOGS =========="
ls -lt logs/Batch06* 2>/dev/null | head -15 || true
