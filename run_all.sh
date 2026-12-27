#!/usr/bin/env bash
# Reproduce every number and figure in the paper. About 4 minutes.
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/4 experiments (612 episodes, ~3 min)"
python3 code/run_experiments.py

echo "== 2/4 figures"
python3 code/make_figures.py

echo "== 3/4 MTTR correction check"
python3 code/verify_mttr_correction.py

echo "== 4/4 classifier split check"
python3 code/verify_classifier_split.py
