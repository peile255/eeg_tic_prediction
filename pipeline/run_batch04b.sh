#!/bin/bash
set -euo pipefail
umask 077

cd "$HOME/eeg_tic_prediction"

echo "========== INPUT CHECK =========="

for file in \
    results/Batch04A/all_patient_metrics.csv \
    results/Batch04A/patient_macro_metrics.csv \
    results/Batch04A/bootstrap_ci.csv \
    results/Batch04A/wilcoxon_holm.csv \
    results/Batch04A/prevalence_robustness.csv \
    results/Batch04A/feature_stability.csv \
    results/Batch04A/paired_target_adjusted_ap.csv \
    results/Batch03/all_patient_metrics.csv
do
    test -s "$file" || {
        echo "MISSING INPUT: $file"
        exit 1
    }
done

echo "INPUT CHECK: PASS"

JOB=$(sbatch --parsable slurm/Batch04B_worker.slurm)
JOB=${JOB%%;*}

printf '%s\n' "$JOB" > pipeline/batch04b_job_id.txt

echo "========== BATCH04B SUBMITTED =========="
echo "Job ID: $JOB"
echo "Check: bash pipeline/check_batch04b.sh"
