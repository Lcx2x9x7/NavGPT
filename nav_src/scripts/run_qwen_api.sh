#!/usr/bin/env bash
set -euo pipefail

# NavGPT + OpenAI 兼容 HTTP（百炼 / OpenAI / OpenRouter 等）
#
# 推荐：在 nav_src/parser.py 里填写 OPENAI_COMPAT_API_KEY / OPENAI_COMPAT_API_BASE，
# 此处可不设环境变量。
#
# 可选覆盖（会覆盖代码里的常量）:
#   export OPENAI_API_KEY=... / MICU_API_KEY=... / DASHSCOPE_API_KEY=...
#   export OPENAI_API_BASE=https://... 或 MICU_API_BASE=https://...
#   MODEL_NAME=... bash run_qwen_api.sh smoke
#
# preds/submit_${VAL_ENV_NAME}.json 已存在时 NavGPT 会跳过评测；
# smoke 会先删该文件；全量重跑可加 CLEAN_PREDS=1
#
# smoke 默认跑 2 条；跑 10 条示例：
#   SMOKE_ITERS=10 bash run_qwen_api.sh smoke
#   bash run_qwen_api.sh smoke10
# ConAct 方法分支：
#   USE_CONACT=1 bash run_qwen_api.sh smoke30
# One-call Topo-ConAct 方法分支：
#   USE_TOPO_CONACT=1 bash run_qwen_api.sh smoke30

ACTION="${1:-run}"

_SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
_REPO_ROOT="$(cd "${_SCRIPT_DIR}/../.." && pwd)"
NAV_SRC_DIR="${NAV_SRC_DIR:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
USE_CONACT="${USE_CONACT:-0}"
USE_TOPO_CONACT="${USE_TOPO_CONACT:-0}"
if [[ "${USE_CONACT}" == "1" && "${USE_TOPO_CONACT}" == "1" ]]; then
  echo "USE_CONACT and USE_TOPO_CONACT are mutually exclusive."
  exit 1
fi
if [[ -z "${OUTPUT_DIR:-}" ]]; then
  if [[ "${USE_TOPO_CONACT}" == "1" ]]; then
    OUTPUT_DIR="${_REPO_ROOT}/datasets/R2R/exprs/micu-deepseek-v4-pro-topo-conact"
  elif [[ "${USE_CONACT}" == "1" ]]; then
    OUTPUT_DIR="${_REPO_ROOT}/datasets/R2R/exprs/micu-deepseek-v4-pro-conact"
  else
    OUTPUT_DIR="${_REPO_ROOT}/datasets/R2R/exprs/micu-deepseek-v4-pro"
  fi
fi
VAL_ENV_NAME="${VAL_ENV_NAME:-R2R_val_unseen_instr}"

MODEL_NAME="${MODEL_NAME:-deepseek-v4-pro}"
KEY="${MICU_API_KEY:-${OPENAI_API_KEY:-${DASHSCOPE_API_KEY:-${API_KEY:-}}}}"
API_BASE="${API_BASE:-${MICU_API_BASE:-${OPENAI_API_BASE:-https://www.micuapi.ai/v1}}}"
API_USER_AGENT="${API_USER_AGENT:-${OPENAI_API_USER_AGENT:-${MICU_API_USER_AGENT:-Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:149.0) Gecko/20100101 Firefox/149.0}}}"

TEMPERATURE="${TEMPERATURE:-0.0}"
ITERS="${ITERS:-10}"
DISABLE_THINKING="${DISABLE_THINKING:-1}"
MAX_ITERATIONS="${MAX_ITERATIONS:-}"
if [[ -z "${MAX_ITERATIONS}" && "${USE_CONACT}" == "1" ]]; then
  MAX_ITERATIONS=20
fi
CONACT_MAX_MEMORY_UPDATES="${CONACT_MAX_MEMORY_UPDATES:-4}"

[[ -n "${KEY}" ]] && export OPENAI_API_KEY="${KEY}"
[[ -n "${API_BASE}" ]] && export OPENAI_API_BASE="${API_BASE}"
[[ -n "${API_USER_AGENT}" ]] && export OPENAI_API_USER_AGENT="${API_USER_AGENT}"

print_config() {
  echo "Resolved API config:"
  echo "  MODEL_NAME=${MODEL_NAME}"
  echo "  API_BASE=${API_BASE}"
  echo "  DISABLE_THINKING=${DISABLE_THINKING}"
  echo "  USE_CONACT=${USE_CONACT}"
  echo "  USE_TOPO_CONACT=${USE_TOPO_CONACT}"
  echo "  MAX_ITERATIONS=${MAX_ITERATIONS:-<parser default>}"
  echo "  CONACT_MAX_MEMORY_UPDATES=${CONACT_MAX_MEMORY_UPDATES}"
  echo "  OUTPUT_DIR=${OUTPUT_DIR}"
  echo "  API_USER_AGENT=${API_USER_AGENT}"
  if [[ -n "${KEY}" ]]; then
    echo "  API_KEY=***"
  else
    echo "  API_KEY=<empty>"
  fi
}

maybe_clean_submit_json() {
  local f="${OUTPUT_DIR}/preds/submit_${VAL_ENV_NAME}.json"
  if [[ -f "${f}" ]]; then
    echo "Removing ${f} so evaluation runs (NavGPT skips if this file exists)."
    rm -f "${f}"
  fi
}

run_navgpt() {
  if [[ "${CLEAN_PREDS:-}" == "1" ]]; then
    maybe_clean_submit_json
  fi
  print_config
  cd "${NAV_SRC_DIR}"
  CMD=(
    python NavGPT.py
    --temperature "${TEMPERATURE}"
    --output_dir "${OUTPUT_DIR}"
    --val_env_name "${VAL_ENV_NAME}"
    --iters "${ITERS}"
  )
  [[ -n "${MAX_ITERATIONS}" ]] && CMD+=(--max_iterations "${MAX_ITERATIONS}")
  [[ -n "${MODEL_NAME}" ]] && CMD+=(--llm_model_name "${MODEL_NAME}")
  [[ "${DISABLE_THINKING}" == "1" ]] && CMD+=(--disable_thinking)
  [[ "${USE_CONACT}" == "1" ]] && CMD+=(--use_conact)
  [[ "${USE_TOPO_CONACT}" == "1" ]] && CMD+=(--use_topo_conact)
  [[ "${USE_CONACT}" == "1" ]] && CMD+=(--conact_max_memory_updates "${CONACT_MAX_MEMORY_UPDATES}")
  [[ -n "${KEY}" ]] && CMD+=(--api_key "${KEY}")
  [[ -n "${API_BASE}" ]] && CMD+=(--api_base "${API_BASE}")
  [[ -n "${API_USER_AGENT}" ]] && CMD+=(--api_user_agent "${API_USER_AGENT}")
  "${CMD[@]}"
}

smoke_navgpt() {
  maybe_clean_submit_json
  ITERS="${SMOKE_ITERS:-2}" run_navgpt
}

case "${ACTION}" in
  run)
    run_navgpt
    ;;
  smoke)
    smoke_navgpt
    ;;
  smoke10)
    SMOKE_ITERS=10 smoke_navgpt
    ;;
  smoke30)
    if [[ "${VAL_ENV_NAME}" == "R2R_val_unseen_instr" ]]; then
      VAL_ENV_NAME="R2R_val_unseen_instr_0_smoke30"
    fi
    SMOKE_ITERS=30 smoke_navgpt
    ;;
  *)
    echo "Usage: bash run_qwen_api.sh [run|smoke|smoke10|smoke30]"
    exit 1
    ;;
esac
