#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${CODE_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/root/s8/.venv/bin/python}"
VLLM_BIN="${VLLM_BIN:-/root/s8/.venv/bin/vllm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/models/Qwen3-30B-A3B-Instruct-2507}"
SERVED_MODEL="${SERVED_MODEL:-Qwen3-30B-A3B-Instruct-2507}"
VARIANT="${VARIANT:-qwen3_30b}"
PHASE="${PHASE:-all}"
OUT_DIR="${CODE_ROOT}/runs/_hardening_qwen3_30b"
mkdir -p "${OUT_DIR}" "${CODE_ROOT}/runs/analysis"

if ! nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi failed." >&2
  exit 1
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true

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
print('[HARDENING] Recorded hardware:', json.dumps(hw, ensure_ascii=False))
"

VLLM_PID=""

stop_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -9 "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  VLLM_PID=""
  sleep 2
}

cleanup() {
  local rc=$?
  stop_vllm
  "${PYTHON_BIN}" -c "import json, os, time, pathlib; p=pathlib.Path('${OUT_DIR}/DONE.json'); p.write_text(json.dumps({'exit_code': ${rc}, 'finished_at_unix': time.time(), 'variant': '${VARIANT}', 'model': '${SERVED_MODEL}', 'host_id': os.environ.get('RUNNER_HOST_ID'), 'gpu_name': os.environ.get('RUNNER_GPU_NAME'), 'phase': '${PHASE}'}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')" || true
  exit "${rc}"
}
trap cleanup EXIT

start_vllm() {
  local log_file="$1"
  shift
  stop_vllm
  echo "[HARDENING] Starting vLLM -> ${log_file}"
  "${VLLM_BIN}" serve "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL}" \
    --host 127.0.0.1 \
    --port 8000 \
    --dtype bfloat16 \
    "$@" >"${log_file}" 2>&1 &
  VLLM_PID=$!

  for _ in $(seq 1 150); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM exited early; see ${log_file}" >&2
      tail -n 40 "${log_file}" >&2 || true
      return 1
    fi
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && curl -fsS http://127.0.0.1:8000/metrics >/dev/null 2>&1; then
      echo "[HARDENING] vLLM is ready."
      return 0
    fi
    sleep 2
  done
  echo "ERROR: vLLM did not become ready within 300s; see ${log_file}" >&2
  tail -n 40 "${log_file}" >&2 || true
  return 1
}

if [[ "${PHASE}" == "all" || "${PHASE}" == "smoke" || "${PHASE}" == "l1" ]]; then
  start_vllm "${OUT_DIR}/vllm_l1.log" \
    --gpu-memory-utilization 0.90 \
    --max-model-len 32768 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --enable-prompt-tokens-details

  echo "[HARDENING] Running 2-task smoke (l1-iris-001, l1-swe-001)..."
  "${PYTHON_BIN}" scripts/run_model_comparison.py --variant "${VARIANT}" --task l1-iris-001 --task l1-swe-001 --seed 0 --generate-only --force
  "${PYTHON_BIN}" scripts/run_model_comparison.py --variant "${VARIANT}" --task l1-iris-001 --task l1-swe-001 --seed 0

  SMOKE_OK="$("${PYTHON_BIN}" -c "
import json, pathlib
out = {}
ok = 0
for t in ('l1-iris-001', 'l1-swe-001'):
    p = pathlib.Path('runs') / f'{t}-modelcmp-${VARIANT}-s0-oracle' / 'eval.json'
    d = json.loads(p.read_text(encoding='utf-8'))
    out[t] = {'status': d.get('status'), 'score': d.get('score')}
    if d.get('status') == 'pass' or (d.get('score') or 0) > 0.5:
        ok += 1
pathlib.Path('${OUT_DIR}/smoke_summary.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
print(ok)
")"
  if [[ "${SMOKE_OK}" -lt 1 ]]; then
    echo "ERROR: Smoke test failed (<1/2 passed or scored >0.5). Aborting before full L1." >&2
    exit 2
  fi

  if [[ "${PHASE}" == "all" || "${PHASE}" == "l1" ]]; then
    echo "[HARDENING] Smoke passed. Running full L1 ${VARIANT} seeds 0 and 1 (16 runs)..."
    "${PYTHON_BIN}" scripts/run_model_comparison.py --variant "${VARIANT}" --seed 0 --seed 1 --generate-only --force
    "${PYTHON_BIN}" scripts/run_model_comparison.py --variant "${VARIANT}" --seed 0 --seed 1
  fi
  stop_vllm
fi

if [[ "${PHASE}" == "all" || "${PHASE}" == "hitl" ]]; then
  echo "[HARDENING] Phase HITL-KV Benchmark (no_cache -> hbm_lru -> cpu_kv_offload)..."

  start_vllm "${OUT_DIR}/vllm_hitl_no_cache.log" \
    --kv-cache-memory-bytes 11500000000 \
    --max-model-len 24576 \
    --no-enable-prefix-caching \
    --enable-prompt-tokens-details
  "${PYTHON_BIN}" scripts/run_hitl_kv_benchmark.py \
    --base-url http://127.0.0.1:8000 \
    --model "${SERVED_MODEL}" \
    --mode no_cache \
    --concurrencies 1 2 4 8 16 \
    --target-prompt-tokens 14000 \
    --gate-wait-s 8.0 \
    --turns 3 \
    --max-tokens 48 \
    --vllm-log "${OUT_DIR}/vllm_hitl_no_cache.log" \
    --out "${OUT_DIR}/hitl_no_cache.json"
  stop_vllm

  start_vllm "${OUT_DIR}/vllm_hitl_hbm_lru.log" \
    --kv-cache-memory-bytes 11500000000 \
    --max-model-len 24576 \
    --enable-prefix-caching \
    --enable-prompt-tokens-details
  "${PYTHON_BIN}" scripts/run_hitl_kv_benchmark.py \
    --base-url http://127.0.0.1:8000 \
    --model "${SERVED_MODEL}" \
    --mode hbm_lru \
    --concurrencies 1 2 4 8 16 \
    --target-prompt-tokens 14000 \
    --gate-wait-s 8.0 \
    --turns 3 \
    --max-tokens 48 \
    --vllm-log "${OUT_DIR}/vllm_hitl_hbm_lru.log" \
    --out "${OUT_DIR}/hitl_hbm_lru.json"
  stop_vllm

  if ! start_vllm "${OUT_DIR}/vllm_hitl_cpu_kv_offload.log" \
    --kv-cache-memory-bytes 11500000000 \
    --max-model-len 24576 \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"num_cpu_blocks":16384}}'; then
    tail -n 60 "${OUT_DIR}/vllm_hitl_cpu_kv_offload.log" > "${OUT_DIR}/hitl_cpu_kv_offload_error.txt" || true
    echo "ERROR: OffloadingConnector failed to start." >&2
    exit 3
  fi
  "${PYTHON_BIN}" scripts/run_hitl_kv_benchmark.py \
    --base-url http://127.0.0.1:8000 \
    --model "${SERVED_MODEL}" \
    --mode cpu_kv_offload \
    --concurrencies 1 2 4 8 16 \
    --target-prompt-tokens 14000 \
    --gate-wait-s 8.0 \
    --turns 3 \
    --max-tokens 48 \
    --vllm-log "${OUT_DIR}/vllm_hitl_cpu_kv_offload.log" \
    --out "${OUT_DIR}/hitl_cpu_kv_offload.json"
  stop_vllm

  "${PYTHON_BIN}" scripts/run_hitl_kv_benchmark.py \
    --merge "${OUT_DIR}/hitl_no_cache.json" "${OUT_DIR}/hitl_hbm_lru.json" "${OUT_DIR}/hitl_cpu_kv_offload.json" \
    --out "${CODE_ROOT}/runs/analysis/hitl_kv_real_vllm.json"
fi

echo "[HARDENING] All phases completed successfully."
