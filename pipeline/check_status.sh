#!/bin/bash

set -euo pipefail

cd "$HOME/eeg_tic_prediction"

REGISTRY="pipeline/batch_E03_B5D_B6_jobs.tsv"

echo "========== BATCH JOBS =========="

cat "$REGISTRY"

IDS=$(awk 'NR>1 {print $2}' "$REGISTRY" | paste -sd, -)

echo "========== JOB ACCOUNTING =========="

sacct -j "$IDS" \
    --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS

echo "========== RECENT LOGS =========="

while IFS=$'\t' read -r STAGE JOB
do
    [ "$STAGE" = "stage" ] && continue

    echo "---------- $STAGE / $JOB ----------"

    if [ -f "logs/E03_${STAGE}_${JOB}.out" ]; then

        tail -n 8 \
            "logs/E03_${STAGE}_${JOB}.out"

    else

        echo "Waiting for job execution."

    fi

    if [ -s "logs/E03_${STAGE}_${JOB}.err" ]; then

        echo "Recent stderr messages:"

        tail -n 5 \
            "logs/E03_${STAGE}_${JOB}.err"

    fi

done < "$REGISTRY"
