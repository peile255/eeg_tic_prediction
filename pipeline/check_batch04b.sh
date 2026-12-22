#!/bin/bash

cd "$HOME/eeg_tic_prediction"

JOB=$(cat pipeline/batch04b_job_id.txt)

echo "========== JOB STATUS =========="
squeue -j "$JOB"

echo "========== ACCOUNTING =========="
sacct -j "$JOB" \
    --format=JobID,JobName,State,Elapsed,ExitCode

echo "========== RECENT LOG =========="
tail -60 "logs/Batch04B_${JOB}.out" 2>/dev/null

echo "========== ERROR LOG =========="
tail -30 "logs/Batch04B_${JOB}.err" 2>/dev/null

echo "========== SUMMARY =========="
if test -f results/Batch04B/summary.json; then
    cat results/Batch04B/summary.json
fi

echo
echo "========== RESULT FILES =========="
ls -lh results/Batch04B/

echo "========== STORAGE =========="
du -sh results/Batch04B/
