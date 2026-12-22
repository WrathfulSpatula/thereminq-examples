"""Abstract BlockEngine / SeamCoupler protocols, ShotBatchResult, and lazy simulator factory."""

from __future__ import annotations

import dataclasses
import os
import tempfile
from typing import Any, Dict, Optional, Protocol, Sequence

import numpy as np

from ..noise import SqaleNoiseParams
from ..precision import NumpyFP64Simulator, configure_fppow_env
from ..topology import BlockGraph

_NO_ICD_DIR = os.path.join(tempfile.gettempdir(), "squal_no_icd")
_QRACK_LOADED = False
_QrackSimulator: Any = None
_Qrack: Any = None
_Pauli: Any = None
_QrackBridge: Any = None


def _diagnose_qrack_missing_libs() -> str:
    """Inspect PyQrack's bundled shared library with ``ldd`` to surface missing .so deps."""
    try:
        import importlib.util
        import shutil
        import subprocess
        from pathlib import Path

        spec = importlib.util.find_spec("pyqrack")
        if spec is None or not spec.submodule_search_locations:
            return ""
        env_lib = os.environ.get("PYQRACK_SHARED_LIB_PATH")
        wheel_lib = (
            Path(spec.submodule_search_locations[0])
            / "qrack_system"
            / "qrack_lib"
            / "libqrack_pinvoke.so"
        )
        qrack_lib = Path(env_lib) if env_lib and Path(env_lib).exists() else wheel_lib
        if not qrack_lib.exists() or not shutil.which("ldd"):
            return ""
        proc = subprocess.run(
            ["ldd", str(qrack_lib)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        missing = sorted(
            {ln.split("=>")[0].strip() for ln in proc.stdout.splitlines() if "not found" in ln}
        )
        if not missing:
            return ""
        return (
            f" Missing shared libraries for {qrack_lib}: {', '.join(missing)}. "
            "Install via: apt-get install -y libopenblas0 libclblast1 ocl-icd-libopencl1 "
            "(or switch to pyqrack-cpu)."
        )
    except Exception:  # noqa: BLE001
        return ""


def ensure_pyqrack() -> Tuple_Qrack:
    """Lazily import PyQrack after environment variables (CPU/GPU/FPPOW) are configured."""
    global _QRACK_LOADED, _QrackSimulator, _Qrack, _Pauli, _QrackBridge
    if _QRACK_LOADED:
        return (_QrackSimulator, _Qrack, _Pauli, _QrackBridge)
    try:
        from pyqrack import Pauli as _P, QrackSimulator as _QS
        from pyqrack.qrack_system import Qrack as _Q

        _QrackSimulator = _QS
        _Qrack = _Q
        _Pauli = _P
        try:
            from pyqrack import QrackBridge as _QB

            _QrackBridge = _QB
        except Exception:  # noqa: BLE001
            _QrackBridge = None
        _QRACK_LOADED = True
        return (_QrackSimulator, _Qrack, _Pauli, _QrackBridge)
    except Exception as exc:  # noqa: BLE001
        diag = _diagnose_qrack_missing_libs()
        raise RuntimeError(
            "PyQrack failed to import. Install `pyqrack-cpu` (or OpenCL `pyqrack`) "
            f"and `libopenblas0`.{diag} Original error: {exc}"
        ) from exc


Tuple_Qrack = Any


def make_pyqrack_simulator(
    n_qubits: int,
    *,
    is_gpu: bool = False,
    is_stabilizer_hybrid: bool = False,
    is_schmidt_decompose: bool = True,
    is_cpu_gpu_hybrid: bool = True,
    device_id: Optional[int] = None,
    concurrency: Optional[int] = 1,
) -> Any:
    """Construct a PyQrack QrackSimulator with exact tensor-network-free settings."""
    if is_gpu:
        if os.environ.get("OCL_ICD_VENDORS") == _NO_ICD_DIR:
            os.environ.pop("OCL_ICD_VENDORS", None)
        os.environ.pop("QRACK_MAX_CPU_QB", None)
        if device_id is not None:
            dev_str = str(int(device_id))
            os.environ["QRACK_DEFAULT_DEVICE"] = dev_str
            os.environ["QRACK_OCL_DEFAULT_DEVICE"] = dev_str
            os.environ["QRACK_QUNITMULTI_DEVICES"] = dev_str
            os.environ["QRACK_QPAGER_DEVICES"] = dev_str
    else:
        if not _QRACK_LOADED:
            os.makedirs(_NO_ICD_DIR, exist_ok=True)
            os.environ["OCL_ICD_VENDORS"] = _NO_ICD_DIR
        os.environ["QRACK_MAX_CPU_QB"] = str(max(18, int(n_qubits)))

    QrackSimulator, Qrack, _, _ = ensure_pyqrack()
    use_paged = bool(int(n_qubits) > 20)

    if hasattr(Qrack, "qrack_lib") and hasattr(Qrack.qrack_lib, "init_count_type"):
        sim = QrackSimulator.__new__(QrackSimulator)
        sim.is_pure_stabilizer = False
        sim.sid = None
        sim.sid = Qrack.qrack_lib.init_count_type(
            int(n_qubits),
            False,                                  # is_tensor_network
            False,                                  # is_schmidt_decompose_multi
            bool(is_schmidt_decompose),             # is_schmidt_decompose
            bool(is_stabilizer_hybrid),             # is_stabilizer_hybrid
            False,                                  # is_binary_decision_tree
            use_paged,                              # is_paged (off <=20q; on >20q)
            False,                                  # use internal Qrack noise
            bool(is_gpu and is_cpu_gpu_hybrid),     # is_cpu_gpu_hybrid
            bool(is_gpu),                           # is_gpu
            False,                                  # is_host_pointer
            False,                                  # is_sparse
        )
        sim._throw_if_error()
    else:
        sim = QrackSimulator(
            int(n_qubits),
            is_stabilizer_hybrid=bool(is_stabilizer_hybrid),
            is_gpu=bool(is_gpu),
        )
    if concurrency is not None and hasattr(sim, "set_concurrency"):
        try:
            sim.set_concurrency(int(concurrency))
        except Exception:  # noqa: BLE001
            pass
    return sim


def make_simulator(
    n_qubits: int,
    *,
    fppow: int = 5,
    is_gpu: bool = False,
    seed: Optional[int] = None,
    device_id: Optional[int] = None,
    concurrency: Optional[int] = 1,
    is_schmidt_decompose: bool = True,
) -> Any:
    """Create a simulator honoring ``fppow`` (5=fp32 PyQrack, 6=fp64 PyQrack or NumpyFP64 fallback)."""
    pinfo = configure_fppow_env(fppow)
    if pinfo["uses_numpy_fp64_fallback"]:
        return NumpyFP64Simulator(n_qubits, seed=seed)
    return make_pyqrack_simulator(
        n_qubits,
        is_gpu=is_gpu,
        is_schmidt_decompose=is_schmidt_decompose,
        device_id=device_id,
        concurrency=concurrency,
    )


def make_qrack_bridge(
    n_qubits: int,
    *,
    max_bonds: int = 4,
    patches: int = 2,
    wrap: bool = False,
    is_gpu: bool = False,
    seed: Optional[int] = None,
) -> Any:
    """Lazily instantiate PyQrack's native QrackBridge with Schmidt-bounded seam bonds."""
    _, _, _, QrackBridge = ensure_pyqrack()
    if QrackBridge is None:
        raise RuntimeError("This PyQrack installation does not expose QrackBridge (requires PyQrack >= 2.30).")
    return QrackBridge(
        int(n_qubits),
        max_bonds=int(max_bonds),
        seed=int(seed) if seed is not None else None,
        patches=int(patches),
        wrap=bool(wrap),
        is_tensor_network=False,
        is_schmidt_decompose=True,
        is_schmidt_decompose_multi=False,
        is_stabilizer_hybrid=False,
        is_binary_decision_tree=False,
        is_paged=False,
        is_cpu_gpu_hybrid=bool(is_gpu),
        is_gpu=bool(is_gpu),
    )


@dataclasses.dataclass
class ShotBatchResult:
    """Standardized output container across all exact and seam-stitched backends."""

    records: np.ndarray                                    # uint8[N, 8*B] in {0, 1, ERASED=2}
    loss_stages: np.ndarray                                # int8[N, 8*B]
    log_probs: Optional[np.ndarray] = None                 # float64[N]
    log_survival_weights: Optional[np.ndarray] = None      # float64[N]
    discarded_schmidt_weights: Optional[np.ndarray] = None # float64[N]
    ghost_drifts: Optional[np.ndarray] = None              # float64[N]
    truncation_counts: Optional[np.ndarray] = None         # int64[N]
    wall_s: float = 0.0
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)


class BlockEngine(Protocol):
    """Protocol implemented by separable, sliding-window, and seam-stitched backends."""

    name: str

    def run_shots(
        self,
        graph: BlockGraph,
        noise: SqaleNoiseParams,
        n_shots: int,
        *,
        seed: int = 1001,
        track_log_probs: bool = False,
    ) -> ShotBatchResult: ...


class SeamCoupler(Protocol):
    """Protocol for pluggable inter-patch seam stitchers."""

    name: str

    def couple_seam(
        self,
        physical_sites: Sequence[int],
        p_u: Sequence[float],
        p_v: Sequence[float],
    ) -> Dict[str, Any]: ...
