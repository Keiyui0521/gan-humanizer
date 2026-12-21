#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
SKILL_SRC="$REPO_DIR/skills/gan-humanizer"
SKILL_DST="${GAN_HUMANIZER_HOME:-$HOME/.agents/skills/gan-humanizer}"
VENV_DIR="$SKILL_DST/.venv"

REINSTALL_VENV=0
for arg in "$@"; do
  case "$arg" in
    --reinstall-venv) REINSTALL_VENV=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--reinstall-venv]"
      echo "Installs the gan-humanizer Agent Skill and its isolated Apple Silicon MLX virtualenv into $SKILL_DST."
      exit 0
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Warning: ai_detector.py uses Apple Silicon MLX (mlx-lm). Non-arm64 platforms are not supported out of the box." >&2
fi

mkdir -p "$SKILL_DST/scripts"
cp "$SKILL_SRC/SKILL.md" "$SKILL_DST/SKILL.md"
cp "$SKILL_SRC/scripts/ai_detector.py" "$SKILL_DST/scripts/ai_detector.py"
chmod 644 "$SKILL_DST/SKILL.md"
chmod 755 "$SKILL_DST/scripts/ai_detector.py"

if [[ "$REINSTALL_VENV" -eq 1 && -d "$VENV_DIR" ]]; then
  rm -rf "$VENV_DIR"
fi

USE_UV=0
if command -v uv >/dev/null 2>&1; then
  USE_UV=1
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  if [[ "$USE_UV" -eq 1 ]]; then
    echo "Creating isolated virtualenv at $VENV_DIR using uv..."
    uv venv "$VENV_DIR" --python 3.12 >/dev/null 2>&1 || uv venv "$VENV_DIR" >/dev/null
  else
    PYTHON_BIN="$(command -v python3)"
    echo "Creating isolated virtualenv at $VENV_DIR using $PYTHON_BIN..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
fi

echo "Installing dependencies from requirements.txt..."
if [[ "$USE_UV" -eq 1 ]]; then
  uv pip install --python "$VENV_DIR/bin/python" -r "$REPO_DIR/requirements.txt"
elif [[ -x "$VENV_DIR/bin/pip" ]]; then
  "$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
  "$VENV_DIR/bin/pip" install -r "$REPO_DIR/requirements.txt"
else
  "$VENV_DIR/bin/python" -m ensurepip --upgrade >/dev/null
  "$VENV_DIR/bin/python" -m pip install --upgrade pip >/dev/null
  "$VENV_DIR/bin/python" -m pip install -r "$REPO_DIR/requirements.txt"
fi

echo "Verifying ai_detector.py..."
"$VENV_DIR/bin/python" "$SKILL_DST/scripts/ai_detector.py" --help >/dev/null

echo ""
echo "Installed gan-humanizer to: $SKILL_DST"
echo "Detector CLI:    \"$VENV_DIR/bin/python\" \"$SKILL_DST/scripts/ai_detector.py\" score --file <path> --json"
echo "Pangram profile: \"$VENV_DIR/bin/python\" \"$SKILL_DST/scripts/ai_detector.py\" score --file <path> --calibration-profile pangram --cross-check --json"
echo "Note: First run downloads the MLX Qwen2.5-1.5B 4-bit pair (~1.76 GB) and RoBERTa classifier (~499 MB on --cross-check)."
