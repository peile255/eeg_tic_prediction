#!/bin/bash

cd "$HOME/eeg_tic_prediction"

echo "========== BATCH08 =========="
date

cat pipeline/batch08_jobs.tsv

COUNT=$(find results/Batch08/tasks \
    -name summary.json -type f | wc -l)

echo "Completed tasks: $COUNT / 728"

squeue -u "$USER"

if [ -f results/Batch08/summary.json ]; then
    cat results/Batch08/B08_report.txt
else
    echo "Final report pending."
fi
