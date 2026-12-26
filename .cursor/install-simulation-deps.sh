#!/usr/bin/env bash
# Install Python packages needed to import and run simulation_studies.
# Idempotent: safe to rerun on a prepared machine.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

pick_python() {
  if command -v python3 >/dev/null 2>&1; then
    printf '%s\n' python3
  elif command -v python >/dev/null 2>&1; then
    printf '%s\n' python
  else
    return 1
  fi
}

python_is_312() {
  "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'
}

PY="$(pick_python)" || {
  echo "Python 3.12 or later is required." >&2
  exit 1
}

if ! python_is_312 "$PY"; then
  if command -v brew >/dev/null 2>&1; then
    brew list python@3.12 >/dev/null 2>&1 || brew install python@3.12
    PY="$(brew --prefix python@3.12)/bin/python3.12"
  else
    echo "Python 3.12 or later is required; found $("$PY" -V 2>&1)." >&2
    exit 1
  fi
fi

if ! python_is_312 "$PY"; then
  echo "Python 3.12 or later is required; found $("$PY" -V 2>&1)." >&2
  exit 1
fi

# Ubuntu cloud images keep system site-packages read-only; pip then uses --user.
"$PY" -m pip install --upgrade pip

# Linux with an NVIDIA GPU, and non-Linux hosts, follow the requirements file.
# CPU-only Linux uses the documented alternative so CUDA wheels are skipped.
if [ "$(uname -s)" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
  "$PY" -m pip install "jax>=0.8.1" "numpy>=1.26"
else
  "$PY" -m pip install -r simulation_studies/requirements.txt
fi

"$PY" -m pip install -e .

# Documented commands use `python`. Provide it on Ubuntu when missing.
if ! command -v python >/dev/null 2>&1; then
  if [ "$(uname -s)" = "Linux" ] && command -v sudo >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python-is-python3
  fi
fi

"$PY" -c 'import jax, numpy, NSFA_JAX; print("jax", jax.__version__); print("numpy", numpy.__version__); print("backend", jax.default_backend())'
