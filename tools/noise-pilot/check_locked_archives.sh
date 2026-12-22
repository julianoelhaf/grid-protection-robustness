#!/usr/bin/env bash
set -euo pipefail
repo=$1
root=$2
artifacts=$root/archives2/dist
wheelhouse=$root/locked-wheelhouse
mkdir -p "$wheelhouse"
python=${PYTHON:-python3}
"$python" -m venv "$root/build-env"
export PATH="$root/build-env/bin:$PATH"
export PIP_TIMEOUT=10 PIP_RETRIES=1
bash "$repo/tools/build-antlr-wheel.sh" "$wheelhouse"
python -m pip download --only-binary=:all: --require-hashes --find-links "$wheelhouse" -r "$repo/benchmarks/dpsp/requirements.lock" -d "$wheelhouse"
grep '^seaborn==' "$repo/requirements.lock" > "$root/seaborn.lock"
python -m pip download --no-deps --only-binary=:all: --require-hashes -r "$root/seaborn.lock" -d "$wheelhouse"
for kind in wheel sdist; do
  "$python" -m venv "$root/env-$kind"
  p="$root/env-$kind/bin/python"
  "$p" -m pip install --no-index --find-links "$wheelhouse" --require-hashes -r "$repo/benchmarks/dpsp/requirements.lock" -r "$root/seaborn.lock"
  if [[ $kind == wheel ]]; then
    "$p" -m pip install --no-index --no-deps "$artifacts"/*.whl
  else
    grep -E '^(packaging|setuptools|wheel)==' "$repo/requirements.lock" > "$root/build.lock"
    "$p" -m pip install --require-hashes -r "$root/build.lock"
    "$p" -m pip install --no-index --no-build-isolation --no-deps "$artifacts"/*.tar.gz
  fi
  "$p" -m pip check
  cd "$root"
  "$p" -m pytest --import-mode=importlib -q "$repo/tests/noise" "$repo/tests/dpsp"
done
sha256sum -c "$root/archives2/SHA256SUMS"
