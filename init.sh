#!/usr/bin/env bash
# Prepares and checks the project on Windows with Git Bash. Safe to run again.
# From PowerShell: & "C:\Program Files\Git\bin\bash.exe" init.sh
#
# FAIL = nothing can work, exit code 1. WARN = only a later feature is blocked.
set -u
cd "$(dirname "$0")" || exit 1

VENV_PYTHON=".venv/Scripts/python.exe"
export PYTHONUTF8=1  # Arabic output crashes on the default Windows code page
failures=0

ok()   { echo "OK    $1"; }
warn() { echo "WARN  $1"; }
fail() { echo "FAIL  $1"; failures=$((failures + 1)); }

check_python() {
  if [ ! -x "$VENV_PYTHON" ]; then
    py -3.12 -m venv .venv || { fail "Python 3.12 is needed to create .venv"; return; }
  fi
  if "$VENV_PYTHON" -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"; then
    ok "$("$VENV_PYTHON" --version) in .venv"
  else
    fail ".venv does not use Python 3.12"
  fi
}

install_packages() {
  if "$VENV_PYTHON" -m pip install -q --disable-pip-version-check -r requirements.txt; then
    ok "packages from requirements.txt"
  else
    fail "could not install requirements.txt"
  fi
}

check_tesseract() {
  local tesseract
  tesseract="$(command -v tesseract || echo "/c/Program Files/Tesseract-OCR/tesseract.exe")"
  if [ ! -x "$tesseract" ]; then
    warn "Tesseract is not installed (blocks S02)"
  elif "$tesseract" --list-langs 2>&1 | tr -d '\r' | grep -qx "ara"; then
    ok "Tesseract with Arabic data"
  else
    warn "Tesseract has no Arabic data, 'ara' (blocks S02)"
  fi
}

check_env_file() {
  if [ -f .env ]; then ok ".env exists"; else warn "no .env yet; copy .env.example (needed from S07)"; fi
}

check_raw_files() {
  if "$VENV_PYTHON" scripts/check_sources.py; then
    ok "raw files match data/sources.csv"
  else
    fail "raw files do not match data/sources.csv"
  fi
}

check_python
if [ "$failures" -eq 0 ]; then
  install_packages
  check_raw_files
fi
check_tesseract
check_env_file

if [ "$failures" -gt 0 ]; then echo "init.sh: $failures check(s) failed"; exit 1; fi
echo "init.sh: ready"
