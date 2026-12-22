#!/bin/bash
cd "$HOME/eeg_tic_prediction" || exit 1

echo "========== BATCH02 JOBS =========="
cat pipeline/batch02_jobs.tsv

IDS=$(awk 'NR>1 {print $2}' \
    pipeline/batch02_jobs.tsv | paste -sd, -)

sacct -j "$IDS" \
    --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS

while read -r STAGE JOB; do

    [ "$STAGE" = "stage" ] && continue

    echo "========== $STAGE / $JOB =========="

    if [ -f "results/Batch02_${STAGE}/summary.json" ]; then
        cat "results/Batch02_${STAGE}/summary.json"
        echo
    fi

    tail -n 8 "logs/Batch02_B02_${STAGE}_${JOB}.out" \
        2>/dev/null || true

    tail -n 5 "logs/Batch02_B02_${STAGE}_${JOB}.err" \
        2>/dev/null || true

done < pipeline/batch02_jobs.tsv
