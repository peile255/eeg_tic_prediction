#!/bin/bash

cd "$HOME/eeg_tic_prediction"

echo "========== BATCH07-II =========="
date

cat pipeline/batch07ii_jobs.tsv

COUNT=$(find results/Batch07II/tasks \
    -name summary.json -type f | wc -l)

echo "Completed patients: $COUNT / 63"

squeue -u "$USER"

if [ -f results/Batch07II/summary.json ]; then
    cat results/Batch07II/B07II_report.txt
else
    echo "Final report pending."
fi
