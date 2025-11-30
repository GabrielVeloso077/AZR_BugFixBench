#!/usr/bin/env bash
set -euo pipefail

# Uso:
#   bash evaluation/code_eval/scripts/run_bugfixbench.sh <cuda_devices> <model_name> [extra_args...]
#
# Exemplo:
#   bash evaluation/code_eval/scripts/run_bugfixbench.sh 0 andrewzh/Absolute_Zero_Reasoner-Coder-3b
#   bash evaluation/code_eval/scripts/run_bugfixbench.sh 0 deepseek-ai/DeepSeek-R1

if [ $# -lt 2 ]; then
  echo "Usage: $0 <cuda_visible_devices> <model_name> [extra_args...]"
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$1"
MODEL_NAME="$2"
shift 2

# Passamos o nome do modelo via env (pra call_model pegar)
export BUGFIXBENCH_MODEL_NAME="$MODEL_NAME"

# Você já está dentro do repo quando rodar isso
python -m evaluation.code_eval.coding.bugfixbench.runner \
  "$@"
