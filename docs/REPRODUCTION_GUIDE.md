# Reproduction Guide

## Original environment

- Linux HPC environment.
- Python 3.12.7.
- Slurm workload manager.
- AutoGluon 1.3.1.

## Experimental workflow

1. E01: dataset and feature integrity audits.
2. E02: historical model and evaluation recovery.
3. E03: leakage, normalization and identity analysis.
4. Batch02: controlled validation and model comparisons.
5. Batch03: extended cross-patient evaluation.
6. Batch04A/B: calibration and statistical analysis.
7. Batch05: extended temporal leakage experiments.
8. Batch06/06B: feature and explanation analysis.
9. Batch07: independent signal reconstruction.
10. Batch08: reconstructed-feature evaluation.
11. Batch09: integrated evaluation and reporting.

The original scripts may contain HPC-specific dependencies
and paths. These must be reviewed before execution.

A complete end-to-end reproduction test has not yet been performed
outside the original HPC environment.
