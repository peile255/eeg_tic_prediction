#!/bin/bash

cd "$HOME/eeg_tic_prediction"

echo "========== BATCH07-I MONITOR =========="
date

echo "========== JOB IDS =========="
cat pipeline/batch07i_jobs.tsv

echo "========== PATIENT PROGRESS =========="

COUNT=$(find results/Batch07I/tasks \
    -name summary.json -type f | wc -l)

echo "Completed patient tasks: $COUNT / 63"

echo "========== ACTIVE JOBS =========="
squeue -u "$USER"

echo "========== JOB ACCOUNTING =========="

IDS=$(cut -f2 pipeline/batch07i_jobs.tsv \
    | paste -sd, -)

sacct -j "$IDS" -X \
    --format=JobID,JobName,State,Elapsed,ExitCode

echo "========== FINAL REPORT =========="

if [ -f results/Batch07I/summary.json ]; then
    cat results/Batch07I/summary.json
    echo
else
    echo "Report pending."
fi
