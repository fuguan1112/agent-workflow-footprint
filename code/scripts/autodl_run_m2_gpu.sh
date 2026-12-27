#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${CODE_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/root/s8/.venv/bin/python}"
VLLM_BIN="${VLLM_BIN:-/root/s8/.venv/bin/vllm}"
MS_CLI="${MS_CLI:-/root/s8/.venv/bin/modelscope}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/models/Qwen2.5-14B-Instruct-AWQ}"
SERVED_MODEL="${SERVED_MODEL:-Qwen2.5-14B-Instruct-AWQ}"
VARIANT="${VARIANT:-qwen14b}"
OUT_DIR="${CODE_ROOT}/runs/_m2_${VARIANT}"
mkdir -p "${OUT_DIR}"

if ! nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi failed. Please boot the AutoDL instance with a GPU before running this script." >&2
  exit 1
fi

GPU_INFO_CSV="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
GPU_NAME="$(printf '%s' "${GPU_INFO_CSV}" | awk -F', ' '{print $1}')"
GPU_MEM="$(printf '%s' "${GPU_INFO_CSV}" | awk -F', ' '{print $2}')"
GPU_DRIVER="$(printf '%s' "${GPU_INFO_CSV}" | awk -F', ' '{print $3}')"
GPU_SLUG="$(printf '%s' "${GPU_NAME}" | tr '[:upper:]' '[:lower:]' | sed -E 's/nvidia geforce //; s/nvidia //; s/[^a-z0-9]+//g')"
DEFAULT_HOST_ID="autodl-${GPU_SLUG:-gpu}"

export PATH="/root/s8/.venv/bin:${PATH}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
export RUNNER_GPU_NAME="${RUNNER_GPU_NAME:-${GPU_NAME}}"
export RUNNER_HOST_ID="${RUNNER_HOST_ID:-${DEFAULT_HOST_ID}}"
export RUNNER_MEASUREMENT_LOCATION="${RUNNER_MEASUREMENT_LOCATION:-cloud_vm}"

"${PYTHON_BIN}" -c "
import json, os, pathlib, time, torch, vllm
hw = {
    'gpu_name': os.environ.get('RUNNER_GPU_NAME'),
    'gpu_memory_total': '${GPU_MEM}',
    'driver_version': '${GPU_DRIVER}',
    'host_id': os.environ.get('RUNNER_HOST_ID'),
    'location': os.environ.get('RUNNER_MEASUREMENT_LOCATION'),
    'torch_version': torch.__version__,
    'vllm_version': vllm.__version__,
    'model_path': '${MODEL_PATH}',
    'served_model': '${SERVED_MODEL}',
    'variant': '${VARIANT}',
    'started_at_unix': time.time(),
}
pathlib.Path('${OUT_DIR}/hardware.json').write_text(json.dumps(hw, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('[M2] Recorded hardware:', json.dumps(hw, ensure_ascii=False))
"

if [[ ! -f "${MODEL_PATH}/config.json" || ! -f "${MODEL_PATH}/model-00003-of-00003.safetensors" ]]; then
  echo "[M2] Downloading ${MODEL_REPO} to ${MODEL_PATH} via ModelScope..."
  "${MS_CLI}" download --model "${MODEL_REPO}" --local_dir "${MODEL_PATH}"
fi

# Never route local 127.0.0.1 vLLM traffic through external proxy
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true

VLLM_LOG="${OUT_DIR}/vllm.log"
VLLM_PID=""

cleanup() {
  local rc=$?
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  "${PYTHON_BIN}" -c "import json, os, time, pathlib; p=pathlib.Path('${OUT_DIR}/DONE.json'); p.write_text(json.dumps({'exit_code': ${rc}, 'finished_at_unix': time.time(), 'variant': '${VARIANT}', 'model': '${SERVED_MODEL}', 'host_id': os.environ.get('RUNNER_HOST_ID'), 'gpu_name': os.environ.get('RUNNER_GPU_NAME')}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')" || true
  exit "${rc}"
}
trap cleanup EXIT

echo "[M2] Starting vLLM for ${SERVED_MODEL} from ${MODEL_PATH}..."
"${VLLM_BIN}" serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL}" \
  --host 127.0.0.1 \
  --port 8000 \
  --quantization awq \
  --dtype half \
  --gpu-memory-utilization 0.80 \
  --max-model-len 32768 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --enable-prompt-tokens-details \
  >"${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

echo "[M2] Waiting for vLLM /health and /metrics..."
READY=0
for _ in $(seq 1 120); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited early; see ${VLLM_LOG}" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && curl -fsS http://127.0.0.1:8000/metrics >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 2
done

if [[ "${READY}" -ne 1 ]]; then
  echo "ERROR: vLLM did not become ready within 240s; see ${VLLM_LOG}" >&2
  tail -n 40 "${VLLM_LOG}" >&2 || true
  exit 1
fi

echo "[M2] vLLM is ready. Running L1 ${VARIANT} seeds 0 and 1 (16 runs)..."
"${PYTHON_BIN}" scripts/run_model_comparison.py --variant "${VARIANT}" --seed 0 --seed 1 --generate-only --force
"${PYTHON_BIN}" scripts/run_model_comparison.py --variant "${VARIANT}" --seed 0 --seed 1

echo "[M2] Running L2 ${VARIANT} seeds 0 and 1 (8 runs)..."
"${PYTHON_BIN}" scripts/run_l2_pilot.py --variant "${VARIANT}" --seed 0 --seed 1 --generate-only --force
"${PYTHON_BIN}" scripts/run_l2_pilot.py --variant "${VARIANT}" --seed 0 --seed 1 --run --report

echo "[M2] Completed L1 + L2 ${VARIANT} batch successfully."
