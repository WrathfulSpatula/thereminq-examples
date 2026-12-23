#!/usr/bin/env bash
# Pre-launch wrapper for LR-QAOA Benchmarking on PyQrack & PyQrackIsing.
#
# Sets required QRACK_* environment variables BEFORE Python loads libqrack so
# spawned workers initialize cleanly and the main notebook kernel stays free
# of heavy pyqrack imports.
#
# Usage:
#   ./launch_lrqaoa_jupyter.sh [options]
#
# Options:
#   --cpu                 Force CPU fallback (QRACK_DEFAULT_DEVICE=-1 / LRQAOA_USE_CPU=1)
#   --device IDX          Explicit OpenCL device index (default: auto-detect or 0)
#   --max-paging-qb N     Override QRACK_MAX_PAGING_QB (default: auto-sized)
#   --max-alloc-qb N      Override QRACK_MAX_ALLOC_QB (default: auto-sized)
#   --max-cpu-qb N        Override QRACK_MAX_CPU_QB (default: auto-sized)
#   --max-alloc-mb N      Override QRACK_MAX_ALLOC_MB (default: auto-sized)
#   --dataset-dir PATH    Upstream LR-QAOA-QPU-Benchmarking path
#                         (default: ./upstream_data/LR-QAOA-QPU-Benchmarking)
#   --sync-dataset        Clone or fast-forward pull alejomonbar/LR-QAOA-QPU-Benchmarking
#   --out-json PATH       Audit JSON destination (default: ./lrqaoa_env_audit.json)
#   --env-only, --dry-run Write audit JSON and print launch command without starting Jupyter
#   -h, --help            Show this help message

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOTEBOOK_PATH="${SCRIPT_DIR}/lr_qaoa_benchmark.ipynb"
DEFAULT_DATASET_DIR="${SCRIPT_DIR}/upstream_data/LR-QAOA-QPU-Benchmarking"
UPSTREAM_REPO_URL="https://github.com/alejomonbar/LR-QAOA-QPU-Benchmarking.git"

FORCE_CPU="${LRQAOA_USE_CPU:-0}"
EXPLICIT_DEVICE=""
MAX_PAGING_QB="${QRACK_MAX_PAGING_QB:-}"
MAX_ALLOC_QB="${QRACK_MAX_ALLOC_QB:-}"
MAX_CPU_QB="${QRACK_MAX_CPU_QB:-}"
MAX_ALLOC_MB="${QRACK_MAX_ALLOC_MB:-}"
DATASET_DIR="${LRQAOA_DATASET_DIR:-${DEFAULT_DATASET_DIR}}"
SYNC_DATASET=0
OUT_JSON="${LRQAOA_ENV_JSON:-${SCRIPT_DIR}/lrqaoa_env_audit.json}"
ENV_ONLY=0
EXTRA_JUPYTER_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu)
            FORCE_CPU=1
            shift
            ;;
        --device)
            EXPLICIT_DEVICE="$2"
            shift 2
            ;;
        --max-paging-qb)
            MAX_PAGING_QB="$2"
            shift 2
            ;;
        --max-alloc-qb)
            MAX_ALLOC_QB="$2"
            shift 2
            ;;
        --max-cpu-qb)
            MAX_CPU_QB="$2"
            shift 2
            ;;
        --max-alloc-mb)
            MAX_ALLOC_MB="$2"
            shift 2
            ;;
        --dataset-dir)
            DATASET_DIR="$2"
            shift 2
            ;;
        --sync-dataset)
            SYNC_DATASET=1
            shift
            ;;
        --out-json)
            OUT_JSON="$2"
            shift 2
            ;;
        --env-only|--dry-run)
            ENV_ONLY=1
            shift
            ;;
        -h|--help)
            sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --)
            shift
            EXTRA_JUPYTER_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_JUPYTER_ARGS+=("$1")
            shift
            ;;
    esac
done

# Optionally clone / update upstream LR-QAOA reference dataset.
if [[ "${SYNC_DATASET}" == "1" ]]; then
    if [[ -d "${DATASET_DIR}/.git" ]]; then
        echo "[LR-QAOA pre-launch] Updating dataset in ${DATASET_DIR}..."
        git -C "${DATASET_DIR}" pull --ff-only
    else
        echo "[LR-QAOA pre-launch] Cloning dataset into ${DATASET_DIR}..."
        mkdir -p "$(dirname "${DATASET_DIR}")"
        git clone --depth 1 "${UPSTREAM_REPO_URL}" "${DATASET_DIR}"
    fi
fi

# Auto-detect OpenCL / Mesa Rusticl / NVIDIA / AMD GPU availability.
HAS_OPENCL_GPU=0
OPENCL_DEVICES_SUMMARY="none"
if command -v clinfo >/dev/null 2>&1; then
    CL_OUT="$(clinfo -l 2>/dev/null || true)"
    if [[ -n "${CL_OUT}" ]]; then
        OPENCL_DEVICES_SUMMARY="$(echo "${CL_OUT}" | tr '\n' ';' | sed 's/;*$//')"
        if echo "${CL_OUT}" | grep -qiE "device|gpu|nvidia|amd|radeon|intel|rusticl|pocl"; then
            HAS_OPENCL_GPU=1
        fi
    fi
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    OPENCL_DEVICES_SUMMARY="$(nvidia-smi -L 2>/dev/null | tr '\n' ';' | sed 's/;*$//')"
    HAS_OPENCL_GPU=1
fi

if [[ "${FORCE_CPU}" == "1" ]]; then
    SELECTED_DEVICE="-1"
    LRQAOA_USE_CPU="1"
elif [[ -n "${EXPLICIT_DEVICE}" ]]; then
    SELECTED_DEVICE="${EXPLICIT_DEVICE}"
    LRQAOA_USE_CPU="0"
elif [[ "${HAS_OPENCL_GPU}" == "1" ]]; then
    SELECTED_DEVICE="${QRACK_OCL_DEFAULT_DEVICE:-${QRACK_DEFAULT_DEVICE:-0}}"
    LRQAOA_USE_CPU="0"
else
    SELECTED_DEVICE="-1"
    LRQAOA_USE_CPU="1"
fi

# Export pre-import Qrack environment variables BEFORE starting Python/Jupyter.
export QRACK_DEFAULT_DEVICE="${SELECTED_DEVICE}"
export QRACK_OCL_DEFAULT_DEVICE="${SELECTED_DEVICE}"
export QRACK_DISABLE_QUNIT_FIDELITY_GUARD="${QRACK_DISABLE_QUNIT_FIDELITY_GUARD:-1}"
export LRQAOA_USE_CPU
export LRQAOA_ENV_JSON="${OUT_JSON}"
export LRQAOA_DATASET_DIR="${DATASET_DIR}"

if [[ -f "/usr/local/lib/qrack/libqrack_pinvoke.so" ]]; then
    export PYQRACK_SHARED_LIB_PATH="/usr/local/lib/qrack/libqrack_pinvoke.so"
fi

# Audit hardware resources and compute default QRACK_* ceilings WITHOUT importing pyqrack.
mkdir -p "$(dirname "${OUT_JSON}")"
AUTO_ENV_EXPORTS="$(python3 - "${OUT_JSON}" "${OPENCL_DEVICES_SUMMARY}" "${HAS_OPENCL_GPU}" "${MAX_PAGING_QB}" "${MAX_ALLOC_QB}" "${MAX_CPU_QB}" "${MAX_ALLOC_MB}" "${DATASET_DIR}" <<'PYEOF'
import datetime
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys

out_json = sys.argv[1]
opencl_summary = sys.argv[2]
has_opencl_gpu = sys.argv[3] == "1"
ov_paging = int(sys.argv[4]) if sys.argv[4] else None
ov_alloc_qb = int(sys.argv[5]) if sys.argv[5] else None
ov_cpu_qb = int(sys.argv[6]) if sys.argv[6] else None
ov_alloc_mb = int(sys.argv[7]) if sys.argv[7] else None
dataset_dir = sys.argv[8]

cpu_logical = os.cpu_count() or 1
numa_nodes = 1
if os.path.isdir("/sys/devices/system/node"):
    try:
        nodes = [d for d in os.listdir("/sys/devices/system/node") if re.fullmatch(r"node\d+", d)]
        if nodes:
            numa_nodes = len(nodes)
    except OSError:
        pass

mem_total_mb = None
mem_avail_mb = None
if os.path.exists("/proc/meminfo"):
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemTotal:"):
                mem_total_mb = round(int(line.split()[1]) / 1024.0, 2)
            elif line.startswith("MemAvailable:"):
                mem_avail_mb = round(int(line.split()[1]) / 1024.0, 2)

gpus = []
vram_total_mb = None
try:
    nv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=5,
    )
    for line in nv.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            tot, free = float(parts[1]), float(parts[2])
            gpus.append({"name": parts[0], "vram_total_mb": tot, "vram_free_mb": free})
            vram_total_mb = max(vram_total_mb or 0.0, tot)
except Exception:
    pass

# Size FP32 statevector limits safely (8 bytes per amplitude).
use_cpu = os.environ.get("LRQAOA_USE_CPU", "0") == "1"
budget_mb = (mem_avail_mb or mem_total_mb or 8192.0) * 0.70
if not use_cpu and vram_total_mb:
    gpu_budget_mb = vram_total_mb * 0.80
else:
    gpu_budget_mb = budget_mb

def _max_qb_for_mb(mb: float) -> int:
    amps = max(1.0, (mb * 1024.0 * 1024.0) / 8.0)
    return max(16, min(36, int(math.floor(math.log2(amps)))))

max_paging = ov_paging if ov_paging is not None else min(30, _max_qb_for_mb(gpu_budget_mb))
max_alloc_qb = ov_alloc_qb if ov_alloc_qb is not None else max_paging
max_cpu_qb = ov_cpu_qb if ov_cpu_qb is not None else min(30, _max_qb_for_mb(budget_mb))
max_alloc_mb = ov_alloc_mb if ov_alloc_mb is not None else int(min(gpu_budget_mb, 65536.0))

os.environ["QRACK_MAX_PAGING_QB"] = str(max_paging)
os.environ["QRACK_MAX_ALLOC_QB"] = str(max_alloc_qb)
os.environ["QRACK_MAX_CPU_QB"] = str(max_cpu_qb)
os.environ["QRACK_MAX_ALLOC_MB"] = str(max_alloc_mb)

opencl_devices = [s.strip() for s in opencl_summary.split(";") if s.strip() and s.strip() != "none"]
qrack_env = {
    k: v for k, v in sorted(os.environ.items())
    if k.startswith("QRACK_") or k.startswith("LRQAOA_") or k == "PYQRACK_SHARED_LIB_PATH"
}

audit = {
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "hostname": socket.gethostname(),
    "os": platform.platform(),
    "kernel": platform.release(),
    "architecture": platform.machine(),
    "python_version": sys.version.split()[0],
    "cpu_logical_cores": cpu_logical,
    "numa_nodes": numa_nodes,
    "ram_total_mb": mem_total_mb,
    "ram_available_mb": mem_avail_mb,
    "vram_total_mb": vram_total_mb,
    "gpus": gpus,
    "has_opencl_gpu": has_opencl_gpu,
    "opencl_devices": opencl_devices,
    "pre_import_shell_env": True,
    "pyqrack_imported_in_audit": False,
    "dataset_dir": dataset_dir,
    "dataset_present": os.path.isdir(os.path.join(dataset_dir, "Data")),
    "qrack_env": qrack_env,
}

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(audit, fh, indent=2)

print(f"{max_paging} {max_alloc_qb} {max_cpu_qb} {max_alloc_mb}")
PYEOF
)"

read -r MAX_PAGING_QB MAX_ALLOC_QB MAX_CPU_QB MAX_ALLOC_MB <<< "${AUTO_ENV_EXPORTS}"
export QRACK_MAX_PAGING_QB="${MAX_PAGING_QB}"
export QRACK_MAX_ALLOC_QB="${MAX_ALLOC_QB}"
export QRACK_MAX_CPU_QB="${MAX_CPU_QB}"
export QRACK_MAX_ALLOC_MB="${MAX_ALLOC_MB}"

echo "[LR-QAOA pre-launch] Wrote env audit JSON: ${OUT_JSON}"
echo "[LR-QAOA pre-launch] QRACK_OCL_DEFAULT_DEVICE=${QRACK_OCL_DEFAULT_DEVICE} LRQAOA_USE_CPU=${LRQAOA_USE_CPU} QRACK_MAX_PAGING_QB=${QRACK_MAX_PAGING_QB} QRACK_MAX_ALLOC_QB=${QRACK_MAX_ALLOC_QB} QRACK_MAX_CPU_QB=${QRACK_MAX_CPU_QB} QRACK_MAX_ALLOC_MB=${QRACK_MAX_ALLOC_MB}"

LAUNCH_CMD=(jupyter lab "${NOTEBOOK_PATH}")
if [[ ${#EXTRA_JUPYTER_ARGS[@]} -gt 0 ]]; then
    LAUNCH_CMD+=("${EXTRA_JUPYTER_ARGS[@]}")
fi

if [[ "${ENV_ONLY}" == "1" ]]; then
    echo "[LR-QAOA pre-launch] --env-only specified; command would be:"
    printf '  %q' "${LAUNCH_CMD[@]}"
    echo
    exit 0
fi

exec "${LAUNCH_CMD[@]}"
