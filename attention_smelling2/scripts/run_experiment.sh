#!/bin/bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${PROJECT_ROOT}/.." && pwd)"
cd "$REPO_ROOT"

CONFIG_PATH=${1:-"attention_smelling2/configs/config.yaml"}
SEED=${2:-42}
TIMESTAMP=$(date -u +"%Y%m%dT%H%M%SZ")

python -m attention_smelling2.main --config "$CONFIG_PATH" --seed "$SEED" --run-id "$TIMESTAMP"
