#!/bin/bash

set -euo pipefail

cd "$HOME/eeg_tic_prediction"

bash pipeline/check_status.sh

OUT="results/E03_B6_integrated_report"

if [ ! -s "$OUT/summary.json" ]; then

    echo "Final report is not complete."
    exit 1

fi

echo "========== FINAL SUMMARY =========="

cat "$OUT/summary.json"

echo "========== INTEGRATED REPORT =========="

cat "$OUT/E03_B6_report.md"

echo "========== RESULT ARCHIVE =========="

ls -lh "$OUT/E03_B6_results.tar.gz"

echo "========== BATCH COMPLETED =========="
