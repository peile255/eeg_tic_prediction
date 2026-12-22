#!/usr/bin/env bash

# Portable environment configuration.
# Override PROJECT_ROOT before sourcing if required.

_CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$_CONFIG_DIR/.." && pwd)}"
export EEG_PROJECT_ROOT="$PROJECT_ROOT"

export PYTHONNOUSERSITE=1

unset PYTHONPATH
unset PYTHONHOME
unset PYTHONUSERBASE

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_ROOT/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_ROOT/.cache/matplotlib}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export JOBLIB_TEMP_FOLDER="${JOBLIB_TEMP_FOLDER:-$PROJECT_ROOT/.cache/joblib}"

mkdir -p \
    "$XDG_CACHE_HOME" \
    "$MPLCONFIGDIR" \
    "$HF_HOME" \
    "$JOBLIB_TEMP_FOLDER"

export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
