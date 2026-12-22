#!/bin/bash

cd "$HOME/eeg_tic_prediction"

JOB=$(cat pipeline/batch09_jobid.txt)

echo "========== BATCH09 =========="
date

sacct -j "$JOB" -X \
    --format=JobID,State,Elapsed,ExitCode

if [ -f results/Batch09/summary.json ]; then

    cat results/Batch09/B09_final_report.txt

    echo
    echo "========== RESEARCH PACKAGE =========="

    ls -lh \
        results/Batch09/B09_research_package.tar.gz

else

    echo "Final report pending."

    tail -n 15 \
        "logs/B09_${JOB}.out" 2>/dev/null || true

    tail -n 10 \
        "logs/B09_${JOB}.err" 2>/dev/null || true

fi
