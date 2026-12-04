#!/usr/bin/env bash

# setup.sh — bootstrap the ARENA course dependencies on a fresh GPU machine
# (e.g. a Vast.ai rental), installing into the *currently activated* conda env.
# Written by GLM 5.3 Flash. Modified by minghinshi.

set -euo pipefail

REPO_URL="https://github.com/minghinshi/arena.git"
REPO_DIR="${ARENA_REPO_DIR:-$HOME/arena}"

log()  { printf '\033[1;36m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[setup]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[setup]\033[0m %s\n' "$*" >&2; exit 1; }

# Get backend: CUDA 13.2 or ROCm 10.1
BACKEND="${1:-}"
case "$BACKEND" in
    cu132 | cuda) BACKEND="cu132" ;;
    rocm | amd)   BACKEND="rocm" ;;
    *) die "Please specify a backend: cu132 or rocm." ;;
esac
log "PyTorch backend: $BACKEND"

# Check that uv and git are available
for tool in uv git; do
    command -v "$tool" >/dev/null 2>&1 || die "'$tool' not found on PATH. Have you installed it?"
done
log "uv and git found"

# Check that conda env is created
# The dependencies will be installed into this env
if [[ -z "${CONDA_PREFIX:-}" ]]; then
    die "No conda environment is activated. Run e.g. 'conda activate arena' first."
elif [[ "${CONDA_DEFAULT_ENV:-$(basename "$CONDA_PREFIX")}" == "base" ]]; then
    die "The activated conda environment is 'base'. Create and activate a dedicated
environment first, e.g.: conda create -n arena python=3.14 && conda activate arena"
elif [[ ! -x "$CONDA_PREFIX/bin/python" ]]; then
    die "The activated conda environment '$(basename "$CONDA_PREFIX")' has no python
interpreter at \$CONDA_PREFIX/bin/python. Recreate it with: conda create -n <name> python=3.14"
fi
log "Using conda environment: $(basename "$CONDA_PREFIX") ($CONDA_PREFIX)"

# Clone my ARENA repo (pull latest if it's already cloned)
if [[ -d "$REPO_DIR/.git" ]]; then
    url="$(git -C "$REPO_DIR" remote get-url origin 2>/dev/null || true)"
    if [[ "$url" == *"minghinshi/arena"* ]]; then
        log "$REPO_DIR already cloned. Pulling latest..."
        git -C "$REPO_DIR" pull --ff-only
    else
        die "$REPO_DIR is a git repo but not the ARENA repo (origin: ${url:-none})."
    fi
elif [[ -e "$REPO_DIR" ]]; then
    die "$REPO_DIR exists but is not a git repository. Remove it and rerun."
else
    log "Cloning $REPO_URL -> $REPO_DIR"
    git clone "$REPO_URL" "$REPO_DIR"
fi

# Install dependencies
log "Installing dependencies. This can take a while..."
(cd "$REPO_DIR" && uv pip install -e ".[$BACKEND]")

# Sanity check
log "Sanity check:"
python - <<'PY'
import torch
print(f"PyTorch {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device 0: {torch.cuda.get_device_name(0)}")
PY

log "All done. Go to $REPO_DIR and have fun!"
