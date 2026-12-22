#!/usr/bin/env bash
set -euo pipefail
repo=$1
out=$2
py=${PYTHON:-python3}
pytest_site=${PYTEST_SITE:-}
mkdir -p "$out/snapshot" "$out/dist" "$out/wheel" "$out/sdist"
git -C "$repo" archive HEAD | tar -xf - -C "$out/snapshot"
cp "$repo"/src/grid_protection_stress/noise*.py "$out/snapshot/src/grid_protection_stress/"
mkdir -p "$out/snapshot/tests/noise"
cp "$repo"/tests/noise/*.py "$out/snapshot/tests/noise/"
mkdir -p "$out/snapshot/tools/noise-pilot"
cp "$repo/tools/noise-pilot/render_report.py" "$out/snapshot/tools/noise-pilot/"
cd "$out/snapshot"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$pytest_site"
"$py" -m pip wheel --no-build-isolation --no-deps --wheel-dir "$out/dist" .
"$py" -c 'from setuptools.build_meta import build_sdist; import sys; print(build_sdist(sys.argv[1]))' "$out/dist"
sha256sum "$out"/dist/* > "$out/SHA256SUMS"
"$py" -m pip install --no-deps --no-build-isolation --target "$out/wheel" "$out"/dist/*.whl
"$py" -m pip install --no-deps --no-build-isolation --target "$out/sdist" "$out"/dist/*.tar.gz
cd "$out"
for artifact in wheel sdist; do
  PYTHONPATH="$out/$artifact:$pytest_site" "$py" -m pytest --import-mode=importlib -q "$out/snapshot/tests/noise"
done
sha256sum -c "$out/SHA256SUMS"
