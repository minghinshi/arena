#!/usr/bin/env bash

# setup.sh — bootstrap the ARENA course dependencies on a fresh GPU machine
# (e.g. a Vast.ai rental), installing into the *currently activated* conda env.
# Written by GLM 5.3 Flash. Modified by minghinshi.

set -euo pipefail

REPO_URL="https://github.com/minghinshi/arena.git"
REPO_DIR="${ARENA_REPO_DIR:-$HOME/arena}"
ENV_FILE="$REPO_DIR/.env"

# Helper functions for pretty-printing messages.
log()  { printf '\033[1;36m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[setup]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[setup]\033[0m %s\n' "$*" >&2; exit 1; }

# Read one line from the terminal into $REPLY.
# Usage: read_tty <prompt> [s]  — "s" makes the input silent (for secrets).
# Returns 1 if no terminal is available (e.g. CI); safe to use in `if`.
read_tty() {
    local prompt="$1" flags="${2:-}"
    if ! { : < /dev/tty; } 2>/dev/null; then
        return 1
    fi
    printf '%s' "$prompt" > /dev/tty
    IFS= read ${flags:+-$flags} -r REPLY < /dev/tty || return 0  # EOF/Ctrl-D -> empty
    if [[ -n "$flags" ]]; then printf '\n' > /dev/tty; fi
    # Trim surrounding whitespace (e.g. tokens pasted with a trailing space)
    REPLY="${REPLY#"${REPLY%%[![:space:]]*}"}"
    REPLY="${REPLY%"${REPLY##*[![:space:]]}"}"
}

# Write HF token to .env.
# Usage: upsert_env KEY VALUE — replace or append KEY=VALUE, preserving other lines.
upsert_env() {
    local key="$1" value="$2" tmp
    [[ -f "$ENV_FILE" ]] || touch "$ENV_FILE"
    tmp="$(mktemp)"
    grep -v "^${key}=" "$ENV_FILE" > "$tmp" || true
    printf '%s=%s\n' "$key" "$value" >> "$tmp"
    mv "$tmp" "$ENV_FILE"
    chmod 600 "$ENV_FILE"
}

# Soft check — warn only, never block.
validate_hf_token() {
    if ! command -v curl >/dev/null 2>&1; then
        log "curl not found. Skipping HF token validation."
        return 0
    fi
    local status
    status="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $1" https://huggingface.co/api/whoami-v2 || true)"
    if [[ "$status" == "200" ]]; then
        log "HF token validated."
    else
        warn "HF token may be invalid."
    fi
}

# Get backend: CUDA 13.2 or ROCm 10.1.
BACKEND="${ARENA_BACKEND:-}"
if [[ -z "$BACKEND" ]]; then
    while [[ -z "$BACKEND" ]]; do
        REPLY=""
        if ! read_tty $'Select PyTorch backend:\n  1) CUDA 13.2\n  2) ROCm 10.1\nChoice [1/2]: '; then
            BACKEND="cu132"
            log "No terminal available. Defaulting to CUDA 13.2."
            log "Set ARENA_BACKEND to 'cu132' or 'rocm' to override."
            break
        fi
        case "$REPLY" in
            1) BACKEND="cu132" ;;
            2) BACKEND="rocm" ;;
            *) printf 'Invalid choice, please enter 1 or 2.\n' > /dev/tty ;;
        esac
    done
fi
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
        git -C "$REPO_DIR" pull --depth=1 --ff-only
    else
        die "$REPO_DIR is a git repo but not the ARENA repo (origin: ${url:-none})."
    fi
elif [[ -e "$REPO_DIR" ]]; then
    die "$REPO_DIR exists but is not a git repository. Remove it and rerun."
else
    log "Cloning $REPO_URL -> $REPO_DIR"
    git clone --depth 1 --no-single-branch "$REPO_URL" "$REPO_DIR"
fi

# Safety net: .env must be gitignored before anything secret lands in it
if ! git -C "$REPO_DIR" check-ignore -q "$ENV_FILE"; then
    die "$ENV_FILE is not gitignored. Please report this bug."
fi

# Git identity (repo-local, does not touch global config)
if [[ -n "$(git -C "$REPO_DIR" config user.name || true)" && -n "$(git -C "$REPO_DIR" config user.email || true)" ]]; then
    log "Git identity already configured."
else
    if read_tty "git user.name: " && [[ -n "$REPLY" ]]; then
        git -C "$REPO_DIR" config user.name "$REPLY"
    fi
    if read_tty "git user.email: " && [[ -n "$REPLY" ]]; then
        git -C "$REPO_DIR" config user.email "$REPLY"
    fi
    if [[ -z "$(git -C "$REPO_DIR" config user.name || true)" || -z "$(git -C "$REPO_DIR" config user.email || true)" ]]; then
        warn "Git identity incomplete. Commits will complain until you set user.name/user.email."
    else
        log "Git identity configured for this repository."
    fi
fi

# Set Hugging Face token
if read_tty "Hugging Face token (leave empty to skip): " s && [[ -n "$REPLY" ]]; then
    upsert_env HF_TOKEN "$REPLY"
    log "Wrote HF_TOKEN to $ENV_FILE."
    validate_hf_token "$REPLY"
else
    log "Skipping HF token. Add HF_TOKEN=... to $ENV_FILE later."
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
