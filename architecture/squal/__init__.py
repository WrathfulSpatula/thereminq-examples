"""Barebone, topology-general Sqale neutral-atom IQP scaling package (80 to 800+ qubits).

Imports are strictly lazy with respect to PyQrack/OpenCL: importing ``architecture.squal``
must never load ``pyqrack`` or initialize an OpenCL context.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "code_832",
    "noise",
    "topology",
    "precision",
    "backends",
    "decoders",
    "metrics",
    "runner",
    "cli",
    "SqaleNoiseParams",
    "NOISE_PROFILES",
    "make_noise_profile",
    "BlockGraph",
    "SeamEdge",
    "BlockGateSpec",
    "build_topology",
    "compute_elimination_schedule",
]

_SUBMODULES = {
    "code_832",
    "noise",
    "topology",
    "precision",
    "backends",
    "decoders",
    "metrics",
    "runner",
    "cli",
}

_ATTR_MAP = {
    "SqaleNoiseParams": ("noise", "SqaleNoiseParams"),
    "NOISE_PROFILES": ("noise", "NOISE_PROFILES"),
    "make_noise_profile": ("noise", "make_noise_profile"),
    "BlockGraph": ("topology", "BlockGraph"),
    "SeamEdge": ("topology", "SeamEdge"),
    "BlockGateSpec": ("topology", "BlockGateSpec"),
    "build_topology": ("topology", "build_topology"),
    "compute_elimination_schedule": ("topology", "compute_elimination_schedule"),
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name in _ATTR_MAP:
        mod_name, attr_name = _ATTR_MAP[name]
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
