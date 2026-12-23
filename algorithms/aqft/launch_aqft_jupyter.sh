#!/usr/bin/env bash
# Pre-launch wrapper for PyQrack ACE block-wise AQFT Jupyter Notebook.
#
# Sets required QRACK_* environment variables BEFORE Python loads
# libqrack_pinvoke.so, audits OS / CPU / NUMA / RAM / OpenCL devices,
# writes a structured JSON audit file read by Cell 0, and optionally
# starts Jupyter Lab.
#
# Usage:
#   ./launch_aqft_jupyter.sh [options]
#
# Options:
#   --cpu                 Force CPU fallback (QRACK_DEFAULT_DEVICE=-1 / AQFT_USE_CPU=1)
#   --device IDX          Explicit OpenCL device index (default: auto-detect or 0)
#   --max-paging-qb N     Override QRACK_MAX_PAGING_QB (default: 24)
#   --max-cpu-qb N        Override QRACK_MAX_CPU_QB (default: 24)
#   --max-alloc-mb N      Override QRACK_MAX_ALLOC_MB (default: 4096)
#   --out-json PATH       Audit JSON destination (default: ./aqft_env_audit.json)
#   --env-only, --dry-run Write audit JSON and print launch command without starting Jupyter
#   -h, --help            Show this help message

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOTEBOOK_PATH="${SCRIPT_DIR}/pyqrack_ace_aqft.ipynb"

FORCE_CPU="${AQFT_USE_CPU:-0}"
EXPLICIT_DEVICE=""
MAX_PAGING_QB="${QRACK_MAX_PAGING_QB:-}"
MAX_CPU_QB="${QRACK_MAX_CPU_QB:-}"
MAX_ALLOC_MB="${QRACK_MAX_ALLOC_MB:-}"
OUT_JSON="${AQFT_ENV_JSON:-${SCRIPT_DIR}/aqft_env_audit.json}"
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
        --max-cpu-qb)
            MAX_CPU_QB="$2"
            shift 2
            ;;
        --max-alloc-mb)
            MAX_ALLOC_MB="$2"
            shift 2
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
            sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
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

# Auto-detect OpenCL GPU availability unless forced to CPU or explicit device given.
HAS_OPENCL_GPU=0
OPENCL_DEVICES_SUMMARY="none"
if command -v clinfo >/dev/null 2>&1; then
    CL_OUT="$(clinfo -l 2>/dev/null || true)"
    if [[ -n "${CL_OUT}" ]]; then
        OPENCL_DEVICES_SUMMARY="$(echo "${CL_OUT}" | tr '\n' ';' | sed 's/;*$//')"
        if echo "${CL_OUT}" | grep -qiE "device|gpu|nvidia|amd|radeon|intel|pocl"; then
            HAS_OPENCL_GPU=1
        fi
    fi
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    OPENCL_DEVICES_SUMMARY="$(nvidia-smi -L 2>/dev/null | tr '\n' ';' | sed 's/;*$//')"
    HAS_OPENCL_GPU=1
fi

if [[ "${FORCE_CPU}" == "1" ]]; then
    SELECTED_DEVICE="-1"
    AQFT_USE_CPU="1"
elif [[ -n "${EXPLICIT_DEVICE}" ]]; then
    SELECTED_DEVICE="${EXPLICIT_DEVICE}"
    AQFT_USE_CPU="0"
elif [[ "${HAS_OPENCL_GPU}" == "1" ]]; then
    SELECTED_DEVICE="${QRACK_DEFAULT_DEVICE:-${QRACK_OCL_DEFAULT_DEVICE:-0}}"
    AQFT_USE_CPU="0"
else
    SELECTED_DEVICE="-1"
    AQFT_USE_CPU="1"
fi

# Export base pre-import Qrack environment variables BEFORE Python/Jupyter starts.
export QRACK_DEFAULT_DEVICE="${SELECTED_DEVICE}"
export QRACK_OCL_DEFAULT_DEVICE="${SELECTED_DEVICE}"
export QRACK_DISABLE_QUNIT_FIDELITY_GUARD="${QRACK_DISABLE_QUNIT_FIDELITY_GUARD:-1}"
export AQFT_USE_CPU
export AQFT_ENV_JSON="${OUT_JSON}"

if [[ -f "/usr/local/lib/qrack/libqrack_pinvoke.so" ]]; then
    export PYQRACK_SHARED_LIB_PATH="/usr/local/lib/qrack/libqrack_pinvoke.so"
fi

# Collect host hardware/OS/VRAM metadata, auto-size any unset QRACK_* ceilings
# via aqft_engine.plan_resource_profile (does NOT import pyqrack), and write JSON.
mkdir -p "$(dirname "${OUT_JSON}")"
AUTO_ENV_EXPORTS="$(python3 - "${SCRIPT_DIR}" "${OUT_JSON}" "${OPENCL_DEVICES_SUMMARY}" "${HAS_OPENCL_GPU}" "${MAX_PAGING_QB}" "${MAX_CPU_QB}" "${MAX_ALLOC_MB}" "${AQFT_USE_CPU}" <<'PYEOF'
import datetime
import json
import os
import platform
import re
import socket
import sys

script_dir = sys.argv[1]
out_json = sys.argv[2]
opencl_summary = sys.argv[3]
has_opencl_gpu = sys.argv[4] == "1"
ov_paging = int(sys.argv[5]) if sys.argv[5] else None
ov_cpu = int(sys.argv[6]) if sys.argv[6] else None
ov_alloc = int(sys.argv[7]) if sys.argv[7] else None
force_cpu = sys.argv[8] == "1"

if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

resource_profile = None
hw = None
try:
    import aqft_engine  # noqa: PLC0415
    hw = aqft_engine.probe_hardware_resources()
    resource_profile = aqft_engine.plan_resource_profile(
        hw=hw,
        force_cpu=force_cpu or (not has_opencl_gpu and not hw.get("has_gpu")),
        max_paging_qb_override=ov_paging,
        max_cpu_qb_override=ov_cpu,
        max_alloc_mb_override=ov_alloc,
    )
    max_paging = resource_profile["qrack_max_paging_qb"]
    max_cpu = resource_profile["qrack_max_cpu_qb"]
    max_alloc = resource_profile["qrack_max_alloc_mb"]
except Exception:
    max_paging = ov_paging if ov_paging else 24
    max_cpu = ov_cpu if ov_cpu else 24
    max_alloc = ov_alloc if ov_alloc else 4096

os.environ["QRACK_MAX_PAGING_QB"] = str(max_paging)
os.environ["QRACK_MAX_CPU_QB"] = str(max_cpu)
os.environ["QRACK_MAX_ALLOC_MB"] = str(max_alloc)

# CPU / NUMA info
cpu_logical = os.cpu_count() or 1
numa_nodes = 1
if os.path.isdir("/sys/devices/system/node"):
    try:
        nodes = [
            d for d in os.listdir("/sys/devices/system/node")
            if re.fullmatch(r"node\d+", d)
        ]
        if nodes:
            numa_nodes = len(nodes)
    except OSError:
        pass

# Memory info from probe or /proc/meminfo (Linux)
mem_total_mb = hw["ram_total_mb"] if hw else None
mem_avail_mb = hw["ram_available_mb"] if hw else None
if mem_total_mb is None and os.path.exists("/proc/meminfo"):
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemTotal:"):
                mem_total_mb = round(int(line.split()[1]) / 1024.0, 2)
            elif line.startswith("MemAvailable:"):
                mem_avail_mb = round(int(line.split()[1]) / 1024.0, 2)

opencl_devices = []
if opencl_summary and opencl_summary != "none":
    opencl_devices = [s.strip() for s in opencl_summary.split(";") if s.strip()]

qrack_env = {
    k: v for k, v in sorted(os.environ.items())
    if k.startswith("QRACK_") or k in ("PYQRACK_SHARED_LIB_PATH", "AQFT_USE_CPU", "AQFT_ENV_JSON")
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
    "vram_total_mb": hw["vram_total_mb"] if hw else None,
    "vram_available_mb": hw["vram_available_mb"] if hw else None,
    "gpus": hw["gpus"] if hw else [],
    "has_opencl_gpu": has_opencl_gpu,
    "opencl_devices": opencl_devices,
    "pre_import_shell_env": True,
    "qrack_env": qrack_env,
    "resource_profile": resource_profile,
}

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(audit, fh, indent=2)

print(f"{max_paging} {max_cpu} {max_alloc}")
PYEOF
)"
read -r MAX_PAGING_QB MAX_CPU_QB MAX_ALLOC_MB <<< "${AUTO_ENV_EXPORTS}"
export QRACK_MAX_PAGING_QB="${MAX_PAGING_QB}"
export QRACK_MAX_CPU_QB="${MAX_CPU_QB}"
export QRACK_MAX_ALLOC_MB="${MAX_ALLOC_MB}"

echo "[AQFT pre-launch] Wrote env audit JSON: ${OUT_JSON}"
echo "[AQFT pre-launch] QRACK_DEFAULT_DEVICE=${QRACK_DEFAULT_DEVICE} AQFT_USE_CPU=${AQFT_USE_CPU} QRACK_MAX_PAGING_QB=${QRACK_MAX_PAGING_QB} QRACK_MAX_CPU_QB=${QRACK_MAX_CPU_QB} QRACK_MAX_ALLOC_MB=${QRACK_MAX_ALLOC_MB}"

LAUNCH_CMD=(jupyter lab "${NOTEBOOK_PATH}")
if [[ ${#EXTRA_JUPYTER_ARGS[@]} -gt 0 ]]; then
    LAUNCH_CMD+=("${EXTRA_JUPYTER_ARGS[@]}")
fi

if [[ "${ENV_ONLY}" == "1" ]]; then
    echo "[AQFT pre-launch] --env-only specified; command would be:"
    printf '  %q' "${LAUNCH_CMD[@]}"
    echo
    exit 0
fi

exec "${LAUNCH_CMD[@]}"
