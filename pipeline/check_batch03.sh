#!/bin/bash

cd "$HOME/eeg_tic_prediction" || exit 1

echo "========== BATCH03 JOBS =========="
cat pipeline/batch03_jobs.tsv

IDS=$(awk 'NR>1 {print $2}' \
    pipeline/batch03_jobs.tsv | paste -sd, -)

sacct -X -j "$IDS" \
    --format=JobID,State \
    --noheader | awk '{print $2}' | sort | uniq -c

echo "========== COMPLETED TRAINING TASKS =========="

DONE=$(find results/Batch03/tasks \
    -name summary.json 2>/dev/null | wc -l)

echo "$DONE / 217"

echo "========== CURRENT JOBS =========="
squeue -u "$USER"

echo "========== FINAL REPORT =========="

if [ -f results/Batch03/summary.json ]; then
    cat results/Batch03/summary.json
    echo
    cat results/Batch03/patient_macro_metrics.csv
else
    echo "Final report is not ready."
fi
