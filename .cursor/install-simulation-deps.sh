#!/usr/bin/env bash
# Install Python packages needed to import and run simulation_studies.
# Idempotent: safe to rerun on a prepared machine.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Keep the environment PATH for shim placement. Non-interactive macOS shells
# often omit Homebrew, so make those tools visible to this script only.
START_PATH="$PATH"
if [ -x /opt/homebrew/bin/brew ]; then
  PATH="/opt/homebrew/bin:/opt/homebrew/sbin:$PATH"
elif [ -x /usr/local/bin/brew ]; then
  PATH="/usr/local/bin:/usr/local/sbin:$PATH"
fi
export PATH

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

python_is_externally_managed() {
  "$1" -c 'import os, sys, sysconfig
stdlib = sysconfig.get_path("stdlib")
managed = sys.prefix == sys.base_prefix and os.path.exists(os.path.join(stdlib, "EXTERNALLY-MANAGED"))
raise SystemExit(0 if managed else 1)'
}

python_can_import_deps() {
  "$1" -c 'import jax, numpy, NSFA_JAX' >/dev/null 2>&1
}

absolute_python() {
  "$1" -c 'import os, sys; print(os.path.realpath(sys.executable))'
}

ensure_linux_venv_support() {
  if "$BASE_PY" -m venv --help >/dev/null 2>&1 && "$BASE_PY" -c 'import ensurepip' >/dev/null 2>&1; then
    return 0
  fi
  if [ "$(uname -s)" = "Linux" ] && command -v sudo >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    pyver="$("$BASE_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv
    if apt-cache show "python${pyver}-venv" >/dev/null 2>&1; then
      sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "python${pyver}-venv"
    fi
  fi
}

venv_is_usable() {
  [ -x "$ROOT/.venv/bin/python" ] && "$ROOT/.venv/bin/python" -m pip --version >/dev/null 2>&1
}

expose_venv_to_base_python() {
  user_site="$("$BASE_PY" -c 'import site; print(site.getusersitepackages())')"
  venv_site="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
  mkdir -p "$user_site"
  printf '%s\n' "$venv_site" > "$user_site/ibp_bfm_venv.pth"
}

place_shim() {
  dest="$1"
  target="$2"
  dir="$(dirname "$dest")"
  if [ -w "$dir" ]; then
    ln -sfn "$target" "$dest"
  elif command -v sudo >/dev/null 2>&1; then
    sudo ln -sfn "$target" "$dest"
  else
    return 1
  fi
}

# Put name on PATH ahead of any existing command, then confirm it resolves.
install_shim() {
  name="$1"
  target="$2"
  oldifs="$IFS"
  IFS=:
  for dir in $START_PATH; do
    IFS="$oldifs"
    if [ -z "$dir" ]; then
      dir="."
    fi
    if [ -d "$dir" ] && place_shim "$dir/$name" "$target"; then
      hash -r
      resolved="$(command -v "$name" || true)"
      if [ -n "$resolved" ] && python_can_import_deps "$name"; then
        return 0
      fi
    fi
    IFS=:
  done
  IFS="$oldifs"
  echo "Unable to put $name on PATH for the prepared interpreter." >&2
  return 1
}

BASE_PY="$(pick_python)" || {
  echo "Python 3.12 or later is required." >&2
  exit 1
}

if ! python_is_312 "$BASE_PY"; then
  if command -v brew >/dev/null 2>&1; then
    brew list python@3.12 >/dev/null 2>&1 || brew install python@3.12
    BASE_PY="$(brew --prefix python@3.12)/bin/python3.12"
  else
    echo "Python 3.12 or later is required; found $("$BASE_PY" -V 2>&1)." >&2
    exit 1
  fi
fi

if ! python_is_312 "$BASE_PY"; then
  echo "Python 3.12 or later is required; found $("$BASE_PY" -V 2>&1)." >&2
  exit 1
fi

PY="$BASE_PY"

# Homebrew and other PEP 668 interpreters reject bare pip installs.
if python_is_externally_managed "$BASE_PY"; then
  ensure_linux_venv_support
  if ! venv_is_usable; then
    rm -rf "$ROOT/.venv"
    "$BASE_PY" -m venv "$ROOT/.venv"
  fi
  PY="$ROOT/.venv/bin/python"
fi

"$PY" -m pip install --upgrade pip

linux_gpu_needs_cuda13() {
  cap=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]')"
  fi
  major="${cap%%.*}"
  [ -n "$major" ] && [ "$major" -ge 8 ] 2>/dev/null
}

# Linux with an NVIDIA GPU, and non-Linux hosts, follow the requirements file.
# CPU-only Linux uses the documented alternative so CUDA wheels are skipped.
# Ampere or newer GPUs need jax[cuda13] once unpinned JAX drops them from cuda12.
if [ "$(uname -s)" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
  "$PY" -m pip install "jax>=0.8.1" "numpy>=1.26"
elif [ "$(uname -s)" = "Linux" ] && linux_gpu_needs_cuda13; then
  "$PY" -m pip install "jax[cuda13]>=0.8.1" "numpy>=1.26"
else
  "$PY" -m pip install -r simulation_studies/requirements.txt
fi

"$PY" -m pip install -e .

if [ "$PY" != "$BASE_PY" ]; then
  expose_venv_to_base_python
fi

PREPARED_PY="$(absolute_python "$PY")"

# Judge python/python3 against the PATH agents inherit, not this script's PATH.
PATH="$START_PATH"
export PATH
hash -r

# Documented commands use `python`. Provide it when missing.
if ! command -v python >/dev/null 2>&1; then
  if [ "$(uname -s)" = "Linux" ] && command -v sudo >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python-is-python3
  fi
fi
if ! command -v python >/dev/null 2>&1 || ! python_can_import_deps python; then
  install_shim python "$PREPARED_PY"
fi

# If PATH python3 is older than 3.12 or cannot import the installed packages,
# point it at the interpreter that the setup actually prepared.
if ! command -v python3 >/dev/null 2>&1 || ! python_is_312 python3 || ! python_can_import_deps python3; then
  install_shim python3 "$PREPARED_PY"
fi

"$PY" -c 'import jax, numpy, NSFA_JAX; print("jax", jax.__version__); print("numpy", numpy.__version__); print("backend", jax.default_backend())'
python3 -c 'import jax, numpy, NSFA_JAX; print("python3 jax", jax.__version__); print("python3 numpy", numpy.__version__)'
python -c 'import jax, numpy, NSFA_JAX; print("python jax", jax.__version__); print("python numpy", numpy.__version__)'
