#!/usr/bin/env bash
set -euo pipefail
repo=$1
root=$2
${PYTHON:-python3} -m venv "$root/env-replay"
p="$root/env-replay/bin/python"
export PIP_TIMEOUT=10 PIP_RETRIES=1
"$p" -m pip install --only-binary=:all: --require-hashes --find-links "$root/locked-wheelhouse" -r "$repo/requirements.lock"
printf "%s\n" "filelock==3.32.3 --hash=sha256:7f0ca4bcc0e181c60dbbd8aa9ab5b120ebb99e4e064e83636340056f833a1f09" | "$p" -m pip install --require-hashes -r /dev/stdin
"$p" -m pip install --no-deps "$root"/archives2/dist/*.whl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$root/gridwaveforms"
cd "$root"
"$p" -m pytest --import-mode=importlib -q "$repo/tests/test_window_backend.py" "$repo/tools/stress-tests"
