#!/usr/bin/env bash
set -euo pipefail
repo=$1
root=$2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
for kind in wheel sdist; do
  p="$root/env-$kind/bin/python"
  target="$root/archives3/locked-$kind"
  if [[ $kind == wheel ]]; then
    "$p" -m pip install --no-index --no-deps --target "$target" "$root"/archives3/dist/*.whl
  else
    "$p" -m pip install --no-index --no-build-isolation --no-deps --target "$target" "$root"/archives3/dist/*.tar.gz
  fi
  cd "$root"
  PYTHONPATH="$target" "$p" -m pytest --import-mode=importlib -q "$repo/tests/noise" "$repo/tests/dpsp"
done
sha256sum -c "$root/archives3/SHA256SUMS"
