#!/usr/bin/env bash
set -euo pipefail

if [[ ! -x ".venv/bin/streamlit" ]]; then
  echo "NeuroSafe environment is not installed yet."
  echo "Run: python -m pip install -e '.[dev,dashboard]'"
  exit 1
fi

.venv/bin/streamlit run app/robotic_simulator.py
