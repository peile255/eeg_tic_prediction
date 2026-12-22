# EEG Tic Prediction

Research replication package for:

**Beyond Near-Perfect Accuracy: Investigating Temporal Leakage,
Evaluation Bias, and Cross-Patient Generalization in EEG-Based
Tic Prediction**

## Research objectives

- Temporal leakage and validation bias.
- Normalization and calibration sensitivity.
- Cross-patient generalization.
- Patient identity and feature interpretation.
- Retrospective event-level prediction utility.

## Repository structure

- `src/`: experimental Python programs.
- `pipeline/`: experimental workflow scripts.
- `slurm/`: HPC job specifications.
- `configs/`: environment configuration.
- `docs/`: reproduction documentation.

## Reproduction status

This repository is under preparation.

The original experiments were conducted on an institutional HPC
environment using restricted clinical EEG records.

Source-code availability does not imply that all experiments can
be independently reproduced without authorized data access.

See the documentation for experiment mapping and limitations.

## Data availability

Raw clinical EEG, participant-level records, derived feature
matrices, individual predictions and trained model artifacts
are not included in the public repository.

## Important limitations

The reconstructed event labels have not been independently
clinically validated. Retrospective performance should not
be interpreted as demonstrated clinical deployment utility.

## License

Licensing and public-release authorization remain subject
to confirmation by the research team.
