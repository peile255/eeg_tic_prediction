#!/bin/bash

cd "$HOME/eeg_tic_prediction" || exit 1

echo "========== BATCH04A JOBS =========="
cat pipeline/batch04a_jobs.tsv

IDS=$(awk 'NR>1 {print $2}' \
    pipeline/batch04a_jobs.tsv | paste -sd, -)

sacct -X -j "$IDS" \
    --format=JobID,State \
    --noheader | awk '{print $2}' | sort | uniq -c

echo "========== COMPLETED PATIENT TASKS =========="

DONE=$(find results/Batch04A/tasks \
    -name summary.json 2>/dev/null | wc -l)

echo "$DONE / 52"

echo "========== COMPLETED MODEL CONFIGURATIONS =========="

grep -h '^COMPLETED ' \
    logs/Batch04A_B04A_TRAIN_*.out \
    2>/dev/null | wc -l

echo "Expected: 416"

echo "========== CURRENT JOBS =========="
squeue -u "$USER"

echo "========== FINAL REPORT =========="

if [ -f results/Batch04A/summary.json ]; then
    cat results/Batch04A/summary.json
else
    echo "Final report is not ready."
fi
