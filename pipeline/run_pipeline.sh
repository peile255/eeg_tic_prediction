#!/bin/bash

set -euo pipefail

umask 077

cd "$HOME/eeg_tic_prediction"

PYTHON="$HOME/eeg_tic_prediction/.venv/bin/python"

echo "========== PRE-FLIGHT CHECK =========="

test -x "$PYTHON"

for FILE in \
    data/features/combined_PSD.npz \
    results/E03_B3_patient_calibration/all_predictions.csv.gz \
    results/E03_B4_rolling_normalization/all_predictions.csv.gz \
    results/E03_B5C_feature_variance/feature_variance_summary.json
do
    test -s "$FILE" || {
        echo "MISSING INPUT: $FILE"
        exit 1
    }

    echo "FOUND: $FILE"
done

"$PYTHON" -s -m py_compile \
    src/E03_B5D_B6_batch.py

bash -n slurm/E03_batch_worker.slurm

if squeue -h -u "$USER" -o "%j" | \
    grep -Eq '^E03_(B5D|B5E|B5F|B5G|B6)$'
then
    echo "An experiment batch is already active."
    exit 1
fi

echo "PRE-FLIGHT CHECK PASSED"

REGISTRY="pipeline/batch_E03_B5D_B6_jobs.tsv"

printf "stage\tjob_id\n" > "$REGISTRY"

submit() {

    local STAGE="$1"
    local CPU="$2"
    local MEM="$3"
    local TIME="$4"
    local DEP="${5:-}"

    local ARGS=()

    if [ -n "$DEP" ]; then
        ARGS+=("--dependency=afterok:$DEP")
        ARGS+=("--kill-on-invalid-dep=yes")
    fi

    local JOB

    JOB=$(sbatch --parsable \
        --job-name="E03_${STAGE}" \
        --cpus-per-task="$CPU" \
        --mem="$MEM" \
        --time="$TIME" \
        --output="logs/E03_${STAGE}_%j.out" \
        --error="logs/E03_${STAGE}_%j.err" \
        "${ARGS[@]}" \
        slurm/E03_batch_worker.slurm "$STAGE")

    JOB="${JOB%%;*}"

    printf "%s\t%s\n" \
        "$STAGE" "$JOB" >> "$REGISTRY"

    echo "$JOB"
}

D=$(submit B5D 2 8G 00:30:00)
E=$(submit B5E 2 8G 00:30:00)
F=$(submit B5F 4 16G 03:00:00)

G=$(submit B5G 2 8G 00:30:00 "$D:$E:$F")

R=$(submit B6 1 4G 00:15:00 "$G")

echo "========== BATCH SUBMITTED =========="

cat "$REGISTRY"

squeue -j "$D,$E,$F,$G,$R"

echo "All five jobs have been submitted."
echo "You may disconnect from SSH."
echo "Check status: bash pipeline/check_status.sh"
