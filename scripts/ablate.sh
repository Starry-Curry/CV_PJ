#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
data_dir="${DATA_DIR:-data/syntheworld}"
runs_dir="${RUNS_DIR:-runs}"
read -ra seeds <<< "${SEEDS:-42}"
runs=()
for seed in "${seeds[@]}"; do
  for method in baseline style edge full; do
    out="$runs_dir/$method-s$seed"
    resume=()
    if [[ -f "$out/config.json" ]]; then resume=(--resume); fi
    "$python_bin" -m groundcover.train --experiment "$method" --seed "$seed" --out "$out" \
      --data-dir "$data_dir" "${resume[@]}" "$@"
    runs+=("$out")
  done
done
"$python_bin" -m groundcover.report "${runs[@]}" --out "$runs_dir/comparison"
