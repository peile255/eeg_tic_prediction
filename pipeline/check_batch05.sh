#!/bin/bash

cd "$HOME/eeg_tic_prediction"

JOB=$(cat pipeline/batch05_jobid.txt)

echo "========== JOB STATUS =========="
squeue -j "$JOB"

echo "========== ACCOUNTING =========="
sacct -j "$JOB" \
    --format=JobID,JobName,State,Elapsed,ExitCode

echo "========== RECENT LOG =========="
tail -40 "logs/Batch05_${JOB}.out" 2>/dev/null

echo "========== ERROR LOG =========="
tail -30 "logs/Batch05_${JOB}.err" 2>/dev/null

echo "========== FINAL SUMMARY =========="
if test -f results/Batch05/summary.json; then
    cat results/Batch05/summary.json
fi

echo
echo "========== PATIENT MACRO METRICS =========="
if test -f results/Batch05/patient_macro_metrics.csv; then
    cat results/Batch05/patient_macro_metrics.csv
fi

echo "========== STORAGE =========="
du -sh results/Batch05
