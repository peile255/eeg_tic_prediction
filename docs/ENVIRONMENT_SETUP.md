# Environment Setup

The original experiments used Linux, Slurm and Python 3.12.7.

## Conda prefix environment

Run from the repository root:

```bash
conda env create --prefix ./.venv -f configs/environment.yml
source configs/project_env.sh
"$PYTHON_BIN" --version
"$PYTHON_BIN" -m pip check
```

The dependency specification is reconstructed from recorded
versions. It is not a fully verified dependency lock file.

Some historical scripts assume a project directory at
`$HOME/eeg_tic_prediction` and a Python environment at
`.venv/bin/python`.

Review these assumptions before running historical scripts.

Slurm resource requests must be adapted to the local cluster.

Restricted datasets and historical model artifacts must be
obtained through authorized research arrangements.

No full end-to-end reproduction outside the original HPC
environment has yet been verified.
