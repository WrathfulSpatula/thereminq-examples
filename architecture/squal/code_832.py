"""Stateless [[8,3,2]] code operators, Fig. 2/FT state prep, Appendix C double-CZs,
and exact O(B) transfer-matrix support/marginal evaluators.

This module MUST NOT import ``pyqrack`` at module load time. Gate emitters accept any
simulator object exposing standard Qrack-compatible methods (``h``, ``x``, ``y``, ``z``,
``s``, ``adjs``, ``t``, ``adjt``, ``mcz``, ``mcx``, ``m``, and either ``r`` or ``u``).
"""

from __future__ import annotations

import functools
import math
import random
import sys
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from .noise import SqaleNoiseParams
    from .precision import LogProbAccumulator
    from .topology import BlockGraph

# ---------------------------------------------------------------------------
# Constants: Physical encoding & [[8,3,2]] circuit definitions (arXiv:2612.14493v1)
# ---------------------------------------------------------------------------

ERASED = 2  # Trit encoding: 0, 1, ERASED=2
LOSS_ALIVE = -1
LOSS_PREP_L0 = 0
LOSS_PREP_L1 = 1
LOSS_PREP_L2 = 2
LOSS_MCR = 3
LOSS_INTERBLOCK = 4
LOSS_FT_CHECK = 5

LOSS_STAGE_NAMES: Dict[int, str] = {
    LOSS_ALIVE: "alive",
    LOSS_PREP_L0: "prep_L0",
    LOSS_PREP_L1: "prep_L1",
    LOSS_PREP_L2: "prep_L2",
    LOSS_MCR: "mcr",
    LOSS_INTERBLOCK: "interblock_cz",
    LOSS_FT_CHECK: "ft_check",
}

# [[8,3,2]] code conventions (Section II.2, Eqs. 3-14): vertex j = 4*x + 2*y + z in F_2^3
LOGICAL_X_SUPPORTS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 3),  # Xbar_0
    (0, 1, 4, 5),  # Xbar_1
    (0, 2, 4, 6),  # Xbar_2
)
LOGICAL_Z_SUPPORTS: Tuple[Tuple[int, ...], ...] = (
    (0, 4),  # Zbar_0
    (0, 2),  # Zbar_1
    (0, 1),  # Zbar_2
)
Z_STABILIZER_SUPPORTS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7),  # S_Z,0
    (0, 1, 2, 3),              # S_Z,1
    (0, 1, 4, 5),              # S_Z,2
    (0, 2, 4, 6),              # S_Z,3
)

# Signed RZ phases in multiples of pi/4 (mod 8) on physical qubits 0..7
LOGICAL_Z_PHASES: Dict[int, Tuple[int, ...]] = {
    0: (4, 0, 0, 0, 4, 0, 0, 0),  # Z0 Z4
    1: (4, 0, 4, 0, 0, 0, 0, 0),  # Z0 Z2
    2: (4, 4, 0, 0, 0, 0, 0, 0),  # Z0 Z1
}
LOGICAL_CZ_PHASES: Dict[Tuple[int, int], Tuple[int, ...]] = {
    (0, 1): (-2, 0, 2, 0, 2, 0, -2, 0),   # S0^dg S2 S4 S6^dg
    (0, 2): (-2, 2, 0, 0, 2, -2, 0, 0),   # S0^dg S1 S4 S5^dg
    (1, 2): (-2, 2, 2, -2, 0, 0, 0, 0),   # S0^dg S1 S2 S3^dg
}
LOGICAL_CCZ_PHASES: Tuple[int, ...] = (1, -1, -1, 1, -1, 1, 1, -1)  # T0 T1^dg T2^dg T3 T4^dg T5 T6 T7^dg

# Exact Fig. 2 non-fault-tolerant |+++>_L preparation circuit (2x4 physical grid, 10 CZs)
PREP_INIT_H: Tuple[int, ...] = (1, 2, 5, 6)
PREP_LAYER0_CZ: Tuple[Tuple[int, int], ...] = ((1, 2), (5, 6))
PREP_LAYER0_POST_H: Tuple[int, ...] = (2, 6, 0, 3, 4, 7)
PREP_LAYER1_CZ: Tuple[Tuple[int, int], ...] = ((1, 0), (2, 3), (5, 4), (6, 7))
PREP_LAYER1_POST_H: Tuple[int, ...] = (1, 2, 5, 6)
PREP_LAYER2_CZ: Tuple[Tuple[int, int], ...] = ((0, 4), (1, 5), (2, 6), (3, 7))
PREP_LAYER2_POST_H: Tuple[int, ...] = (4, 5, 6, 7)

# Appendix C interblock double-CZ primitives (physical indices j paired between blocks A and B)
DOUBLE_CZ_12: Tuple[int, ...] = (0, 1, 2, 3)       # CZbar_{A1,B2} CZbar_{A2,B1}
DOUBLE_CZ_01: Tuple[int, ...] = (0, 2, 4, 6)       # CZbar_{A0,B1} CZbar_{A1,B0}
DOUBLE_CZ_02: Tuple[int, ...] = (0, 1, 4, 5)       # CZbar_{A0,B2} CZbar_{A2,B0}
# Product of DOUBLE_CZ_01 and DOUBLE_CZ_02 cancels j=0,4 -> 4 physical CZs per HGS seam
DOUBLE_CZ_HGS_SEAM: Tuple[int, ...] = (1, 2, 5, 6)

SEAM_PRIMITIVES: Dict[str, Tuple[int, ...]] = {
    "double_cz_12": DOUBLE_CZ_12,
    "double_cz_01": DOUBLE_CZ_01,
    "double_cz_02": DOUBLE_CZ_02,
    "hgs_seam": DOUBLE_CZ_HGS_SEAM,
}

SEAM_LOGICAL_CZ_PAIRS: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "double_cz_12": ((1, 2), (2, 1)),
    "double_cz_01": ((0, 1), (1, 0)),
    "double_cz_02": ((0, 2), (2, 0)),
    "hgs_seam": ((0, 1), (1, 0), (0, 2), (2, 0)),
}

ACTIVE_HGS_SEAM_MASK: Tuple[int, ...] = (1, 2, 5, 6)
IDLE_HGS_NON_SEAM_MASK: Tuple[int, ...] = (0, 3, 4, 7)

# Fig. 10 AOD reconfiguration partition: 4 moved atoms and 4 spectator atoms per block
MCR_MOVED_INDICES: Tuple[int, ...] = (0, 1, 2, 3)
MCR_SPECTATOR_INDICES: Tuple[int, ...] = (4, 5, 6, 7)

# Precomputed 15 non-identity 2-qubit Pauli pairs: (0=I, 1=X, 2=Y, 3=Z)
TWO_Q_PAULIS: Tuple[Tuple[int, int], ...] = tuple(
    (pa, pb) for pa in range(4) for pb in range(4) if (pa, pb) != (0, 0)
)


# ---------------------------------------------------------------------------
# Stateless, simulator-agnostic gate & noise-channel emitters
# ---------------------------------------------------------------------------


def _sample_cdf(u: float, cdf: Tuple[float, ...]) -> int:
    for idx, c in enumerate(cdf):
        if u <= c:
            return idx
    return len(cdf) - 1


def _pauli_z_token_for(sim: Any) -> Any:
    """Resolve PauliZ enum/code without importing pyqrack unconditionally."""
    if "pyqrack" in sim.__class__.__module__:
        pyqrack_mod = sys.modules.get("pyqrack")
        if pyqrack_mod is not None and hasattr(pyqrack_mod, "Pauli"):
            return pyqrack_mod.Pauli.PauliZ
    return 3


def apply_rz(sim: Any, q: int, angle: float) -> None:
    """Apply continuous R_Z(angle) across QrackSimulator, QrackBridge, and NumpyFP64Simulator."""
    ang = float(angle)
    if ang == 0.0:
        return
    if hasattr(sim, "r"):
        sim.r(_pauli_z_token_for(sim), ang, q)
    else:
        # QrackBridge exposes u(q, theta, phi, lambda) rather than r(Pauli, angle, q).
        sim.u(q, 0.0, 0.0, ang)


def apply_single_pauli(sim: Any, q: int, code: int) -> None:
    if code == 1:
        sim.x(q)
    elif code == 2:
        sim.y(q)
    elif code == 3:
        sim.z(q)


def apply_rz_eighth_turns(sim: Any, q: int, k_pi_over_4: int) -> int:
    """Apply diag(1, exp(i * k * pi / 4)) on qubit q; return 1 if non-identity gate applied."""
    k = int(k_pi_over_4) % 8
    if k == 0:
        return 0
    if k == 1:
        sim.t(q)
    elif k == 2:
        sim.s(q)
    elif k == 3:
        sim.s(q)
        sim.t(q)
    elif k == 4:
        sim.z(q)
    elif k == 5:
        sim.z(q)
        sim.t(q)
    elif k == 6:
        sim.adjs(q)
    elif k == 7:
        sim.adjt(q)
    return 1


def compile_intrablock_phases(
    z_qubits: Sequence[int] = (),
    cz_pairs: Sequence[Tuple[int, int]] = (),
    has_ccz: bool = False,
) -> Tuple[int, ...]:
    """Compile logical Z, CZ, CCZ on one [[8,3,2]] block into net physical RZ(k * pi/4) mod 8."""
    phases = [0] * 8
    for q in z_qubits:
        for j, d in enumerate(LOGICAL_Z_PHASES[q]):
            phases[j] += d
    for a, b in cz_pairs:
        key = (min(a, b), max(a, b))
        for j, d in enumerate(LOGICAL_CZ_PHASES[key]):
            phases[j] += d
    if has_ccz:
        for j, d in enumerate(LOGICAL_CCZ_PHASES):
            phases[j] += d
    return tuple(p % 8 for p in phases)


_HGS_PHASE_END = compile_intrablock_phases(cz_pairs=((0, 1), (0, 2)))
_HGS_PHASE_CCZ = compile_intrablock_phases(has_ccz=True)
_HGS_PHASE_ID = (0,) * 8


def hgs_block_phases(block_idx: int) -> Tuple[int, ...]:
    """Return net physical RZ(k * pi/4) phases for block b in the generalized B-block HGS graph."""
    if block_idx in (0, 1):
        return _HGS_PHASE_END
    if block_idx % 2 == 0:
        return _HGS_PHASE_CCZ
    return _HGS_PHASE_ID


def sample_shot_thermal_alpha(rng: random.Random, noise: "SqaleNoiseParams") -> float:
    """Return effective post-MCR thermal CZ multiplier for this shot."""
    base = max(0.0, float(noise.thermal_alpha))
    if noise.thermal_shot_sigma <= 0.0:
        return base
    sig = float(noise.thermal_shot_sigma)
    factor = math.exp(rng.gauss(-0.5 * sig * sig, sig))
    return max(0.1, base * factor)


def kill_and_reset_atom(
    sim: Any,
    slot: List[int],
    alive: List[bool],
    loss_stage: List[int],
    idx: int,
    stage: int,
) -> None:
    """Exact Stinespring partial trace of a lost atom: measure, discard outcome, reset to |0>."""
    if not alive[idx]:
        return
    q = slot[idx]
    alive[idx] = False
    loss_stage[idx] = stage
    if sim.m(q):
        sim.x(q)


def apply_partner_kick(
    sim: Any,
    q_surv: int,
    rng: random.Random,
    noise: "SqaleNoiseParams",
    alpha_eff: float,
) -> None:
    """Unblocked single-qubit Rydberg kick on surviving partner when paired atom was lost."""
    if not noise.early_loss_kick_enabled:
        return
    if noise.partner_kick_angle != 0.0:
        apply_rz(sim, q_surv, noise.partner_kick_angle)
    p_kick = min(0.75, noise.partner_kick_pauli_prob * (0.85 + 0.15 * alpha_eff))
    if p_kick > 0.0 and rng.random() < p_kick:
        if rng.random() < noise.partner_kick_z_fraction:
            sim.z(q_surv)
        else:
            sim.x(q_surv) if rng.random() < 0.5 else sim.y(q_surv)


def apply_physical_cz(
    sim: Any,
    slot_a: List[int],
    alive_a: List[bool],
    loss_a: List[int],
    ia: int,
    slot_b: List[int],
    alive_b: List[bool],
    loss_b: List[int],
    ib: int,
    rng: random.Random,
    noise: "SqaleNoiseParams",
    cz_cdf: Tuple[float, ...],
    *,
    stage: int,
    alpha_eff: float = 1.0,
    allow_post_loss: bool = False,
    apply_pauli: bool = True,
) -> None:
    """Apply a physical Rydberg CZ with Z-biased Pauli noise, partner kick, and optional post-CZ loss."""
    aa = alive_a[ia]
    ab = alive_b[ib]
    if not aa and not ab:
        return
    if aa and not ab:
        apply_partner_kick(sim, slot_a[ia], rng, noise, alpha_eff)
        return
    if ab and not aa:
        apply_partner_kick(sim, slot_b[ib], rng, noise, alpha_eff)
        return

    qa, qb = slot_a[ia], slot_b[ib]
    sim.mcz([qa], qb)

    if apply_pauli:
        p_err = min(0.9375, noise.cz_infidelity * alpha_eff)
        if p_err > 0.0 and rng.random() < p_err:
            pa, pb = TWO_Q_PAULIS[_sample_cdf(rng.random(), cz_cdf)]
            apply_single_pauli(sim, qa, pa)
            apply_single_pauli(sim, qb, pb)

    if allow_post_loss and not noise.importance_survival and noise.thermal_cz_loss_prob > 0.0:
        p_loss = min(0.5, noise.thermal_cz_loss_prob * alpha_eff)
        if rng.random() < p_loss:
            kill_and_reset_atom(sim, slot_a, alive_a, loss_a, ia, stage)
        if rng.random() < p_loss:
            kill_and_reset_atom(sim, slot_b, alive_b, loss_b, ib, stage)


def _apply_prep_layer_hazards(
    sim: Any,
    slot: List[int],
    alive: List[bool],
    loss_stage: List[int],
    rng: random.Random,
    p_loss: float,
    p_idle_z: float,
    stage: int,
) -> None:
    for j in range(8):
        if not alive[j]:
            continue
        if p_idle_z > 0.0 and rng.random() < p_idle_z:
            sim.z(slot[j])
        if p_loss > 0.0 and rng.random() < p_loss:
            kill_and_reset_atom(sim, slot, alive, loss_stage, j, stage)


def _apply_ideal_fig2_prep(sim: Any, slot: List[int], alive: List[bool], loss_stage: List[int]) -> None:
    for j in range(8):
        alive[j] = True
        loss_stage[j] = LOSS_ALIVE
    for j in PREP_INIT_H:
        sim.h(slot[j])
    for ia, ib in PREP_LAYER0_CZ:
        sim.mcz([slot[ia]], slot[ib])
    for j in PREP_LAYER0_POST_H:
        sim.h(slot[j])
    for ia, ib in PREP_LAYER1_CZ:
        sim.mcz([slot[ia]], slot[ib])
    for j in PREP_LAYER1_POST_H:
        sim.h(slot[j])
    for ia, ib in PREP_LAYER2_CZ:
        sim.mcz([slot[ia]], slot[ib])
    for j in PREP_LAYER2_POST_H:
        sim.h(slot[j])


def prep_block(
    sim: Any,
    slot: List[int],
    alive: List[bool],
    loss_stage: List[int],
    rng: random.Random,
    noise: "SqaleNoiseParams",
    cz_cdf: Tuple[float, ...],
    *,
    ft_ancilla: Optional[int] = None,
    max_ft_attempts: int = 8,
) -> int:
    """Prepare one [[8,3,2]] block in |+++>_L using the exact Fig. 2 2x4 circuit (10 CZs)."""
    if noise.ideal_ft_prep:
        _apply_ideal_fig2_prep(sim, slot, alive, loss_stage)
        return 1

    p_layer_loss = 0.0 if noise.importance_survival else noise.prep_layer_loss_prob
    iz0, iz1, iz2 = noise.prep_idle_z_layers

    attempts = 0
    while True:
        attempts += 1
        for j in range(8):
            alive[j] = True
            loss_stage[j] = LOSS_ALIVE

        for j in PREP_INIT_H:
            sim.h(slot[j])

        for ia, ib in PREP_LAYER0_CZ:
            apply_physical_cz(
                sim, slot, alive, loss_stage, ia, slot, alive, loss_stage, ib,
                rng, noise, cz_cdf, stage=LOSS_PREP_L0, alpha_eff=1.0,
            )
        _apply_prep_layer_hazards(sim, slot, alive, loss_stage, rng, p_layer_loss, iz0, LOSS_PREP_L0)
        for j in PREP_LAYER0_POST_H:
            if alive[j]:
                sim.h(slot[j])

        for ia, ib in PREP_LAYER1_CZ:
            apply_physical_cz(
                sim, slot, alive, loss_stage, ia, slot, alive, loss_stage, ib,
                rng, noise, cz_cdf, stage=LOSS_PREP_L1, alpha_eff=1.0,
            )
        _apply_prep_layer_hazards(sim, slot, alive, loss_stage, rng, p_layer_loss, iz1, LOSS_PREP_L1)
        for j in PREP_LAYER1_POST_H:
            if alive[j]:
                sim.h(slot[j])

        for ia, ib in PREP_LAYER2_CZ:
            apply_physical_cz(
                sim, slot, alive, loss_stage, ia, slot, alive, loss_stage, ib,
                rng, noise, cz_cdf, stage=LOSS_PREP_L2, alpha_eff=1.0,
            )
        _apply_prep_layer_hazards(sim, slot, alive, loss_stage, rng, p_layer_loss, iz2, LOSS_PREP_L2)
        for j in PREP_LAYER2_POST_H:
            if alive[j]:
                sim.h(slot[j])

        if ft_ancilla is None:
            return attempts

        if all(alive[j] for j in (0, 1, 2, 3)) and attempts < max_ft_attempts:
            sim.h(ft_ancilla)
            for j in (0, 1, 2, 3):
                sim.mcx([ft_ancilla], slot[j])
                if noise.cz_infidelity > 0.0 and rng.random() < noise.cz_infidelity:
                    pa, pb = TWO_Q_PAULIS[_sample_cdf(rng.random(), cz_cdf)]
                    apply_single_pauli(sim, ft_ancilla, pa)
                    apply_single_pauli(sim, slot[j], pb)
            sim.h(ft_ancilla)
            flag = sim.m(ft_ancilla)
            if flag:
                sim.x(ft_ancilla)
                for j in range(8):
                    if alive[j] and sim.m(slot[j]):
                        sim.x(slot[j])
                continue
        return attempts


def apply_mcr_noise(
    sim: Any,
    slot: List[int],
    alive: List[bool],
    loss_stage: List[int],
    rng: random.Random,
    noise: "SqaleNoiseParams",
) -> None:
    """Apply 3-move mid-circuit reconfiguration loss and Ramsey dephasing (continuous or Pauli-twirled)."""
    p_loss = 0.0 if noise.importance_survival else noise.mcr_atom_loss_prob
    sig_m = noise.sigma_moved
    sig_s = noise.sigma_spectator
    for j in range(8):
        if not alive[j]:
            continue
        if p_loss > 0.0 and rng.random() < p_loss:
            kill_and_reset_atom(sim, slot, alive, loss_stage, j, LOSS_MCR)
            continue
        sigma = sig_m if j in MCR_MOVED_INDICES else sig_s
        if sigma > 0.0:
            if noise.pauli_twirl:
                p_z = 0.5 * (1.0 - math.exp(-0.5 * sigma * sigma))
                if p_z > 0.0 and rng.random() < p_z:
                    sim.z(slot[j])
            else:
                apply_rz(sim, slot[j], rng.gauss(0.0, sigma))


def apply_seam_edge(
    sim: Any,
    slot_a: List[int],
    alive_a: List[bool],
    loss_a: List[int],
    slot_b: List[int],
    alive_b: List[bool],
    loss_b: List[int],
    physical_sites: Sequence[int],
    rng: random.Random,
    noise: "SqaleNoiseParams",
    cz_cdf: Tuple[float, ...],
    *,
    alpha_eff: float = 1.0,
) -> None:
    """Apply an interblock double-CZ seam edge across ``physical_sites``."""
    for j in physical_sites:
        if noise.seam_pauli_enabled:
            apply_physical_cz(
                sim, slot_a, alive_a, loss_a, j, slot_b, alive_b, loss_b, j,
                rng, noise, cz_cdf, stage=LOSS_INTERBLOCK,
                alpha_eff=alpha_eff, allow_post_loss=True, apply_pauli=True,
            )
        else:
            apply_physical_cz(
                sim, slot_a, alive_a, loss_a, j, slot_b, alive_b, loss_b, j,
                rng, noise, cz_cdf, stage=LOSS_INTERBLOCK,
                alpha_eff=alpha_eff, allow_post_loss=True, apply_pauli=False,
            )
            p_marg = min(0.5, 0.5 * noise.cz_infidelity * alpha_eff)
            if p_marg > 0.0:
                if alive_a[j] and rng.random() < p_marg:
                    apply_single_pauli(sim, slot_a[j], rng.choice((1, 2, 3)))
                if alive_b[j] and rng.random() < p_marg:
                    apply_single_pauli(sim, slot_b[j], rng.choice((1, 2, 3)))


def _measure_one_qubit(sim: Any, q: int, rng: random.Random, log_acc: Optional["LogProbAccumulator"]) -> int:
    if log_acc is not None:
        p1 = min(1.0, max(0.0, float(sim.prob(q))))
        try:
            bit = int(sim.m(q, rng=rng))
        except TypeError:
            bit = int(sim.m(q))
        log_acc.add_prob(p1 if bit else (1.0 - p1))
    else:
        try:
            bit = int(sim.m(q, rng=rng))
        except TypeError:
            bit = int(sim.m(q))
    return bit


def measure_and_reset_qubit(
    sim: Any,
    q: int,
    is_alive: bool,
    phase_eighth: int,
    rng: random.Random,
    noise: "SqaleNoiseParams",
    log_acc: Optional["LogProbAccumulator"] = None,
) -> int:
    """Apply compiled RZ phase + errors, X-basis readout, optional fp64 log-p tracking, and reset."""
    if not is_alive:
        return ERASED
    applied = apply_rz_eighth_turns(sim, q, phase_eighth)
    if applied and noise.single_qubit_rz_error > 0.0 and rng.random() < noise.single_qubit_rz_error:
        sim.z(q)
    if noise.readout_flip_prob > 0.0 and rng.random() < noise.readout_flip_prob:
        sim.z(q)
    sim.h(q)
    bit = _measure_one_qubit(sim, q, rng, log_acc)
    if bit:
        sim.x(q)
    return bit


def apply_compiled_phases(
    sim: Any,
    slot: List[int],
    alive: List[bool],
    phases_eighth_turns: Sequence[int],
    rng: random.Random,
    noise: "SqaleNoiseParams",
) -> None:
    """Apply compiled transversal single-qubit RZ gates with calibrated single-qubit error."""
    p_rz = noise.single_qubit_rz_error
    for j in range(8):
        if not alive[j]:
            continue
        applied = apply_rz_eighth_turns(sim, slot[j], phases_eighth_turns[j])
        if applied and p_rz > 0.0 and rng.random() < p_rz:
            sim.z(slot[j])


def measure_and_reset_slot(
    sim: Any,
    slot: List[int],
    alive: List[bool],
    rng: random.Random,
    noise: "SqaleNoiseParams",
    out_record: np.ndarray,
    offset: int,
    log_acc: Optional["LogProbAccumulator"] = None,
) -> None:
    """Measure surviving atoms in the X-basis (H + m), emit ERASED for lost atoms, reset to |0>."""
    p_ro = noise.readout_flip_prob
    for j in range(8):
        q = slot[j]
        if alive[j]:
            if p_ro > 0.0 and rng.random() < p_ro:
                sim.z(q)
            sim.h(q)
            bit = _measure_one_qubit(sim, q, rng, log_acc)
            if bit:
                sim.x(q)
            out_record[offset + j] = bit
        else:
            out_record[offset + j] = ERASED


# ---------------------------------------------------------------------------
# Exact O(B) HGS transfer matrices (arbitrary-precision Python ints for B=100+)
# ---------------------------------------------------------------------------


def _block_intra_type(block_idx: int) -> str:
    if block_idx in (0, 1):
        return "end"
    if block_idx % 2 == 0:
        return "ccz"
    return "id"


@functools.lru_cache(maxsize=64)
def _hgs_block_mat(has_prev: bool, intra_type: str, xb: int) -> Tuple[Tuple[int, ...], ...]:
    """4x4 exact Python-int transfer matrix M[xb][prev_s][curr_s] for 1D chains and rings."""
    x0, x1, x2 = (xb >> 2) & 1, (xb >> 1) & 1, xb & 1
    mat = []
    for ps in range(4):
        pa0, pa12 = (ps >> 1) & 1, ps & 1
        row = [0, 0, 0, 0]
        for z in range(8):
            z0, z1, z2 = (z >> 2) & 1, (z >> 1) & 1, z & 1
            cs = (z0 << 1) | (z1 ^ z2)
            if intra_type == "end":
                intra = z0 & (z1 ^ z2)
            elif intra_type == "ccz":
                intra = z0 & z1 & z2
            else:
                intra = 0
            ph = intra ^ (x0 & z0) ^ (x1 & z1) ^ (x2 & z2)
            if has_prev:
                ph ^= (pa0 & (z1 ^ z2)) ^ (pa12 & z0)
            row[cs] += -1 if ph else 1
        mat.append(tuple(row))
    return tuple(mat)


def _hgs_block_matrices(block_idx: int) -> Tuple[Tuple[Tuple[int, ...], ...], ...]:
    it = _block_intra_type(block_idx)
    hp = block_idx > 0
    return tuple(_hgs_block_mat(hp, it, xb) for xb in range(8))


def hgs_support_log2_size(n_blocks: int) -> int:
    """Exact log2 |S(B)| for the open 1D HGS chain."""
    return 2 * int(n_blocks) - 2


def hgs_chain_in_support(logical_bits_3b: Sequence[int]) -> bool:
    """Exact O(B) membership test in the uniform support |S(B)| = 2^{2B-2} of chain_1d."""
    n_blocks = len(logical_bits_3b) // 3
    if n_blocks == 0:
        return True
    x0 = (int(logical_bits_3b[0]) << 2) | (int(logical_bits_3b[1]) << 1) | int(logical_bits_3b[2])
    v = list(_hgs_block_mat(False, _block_intra_type(0), x0)[0])
    for b in range(1, n_blocks):
        xb = (
            (int(logical_bits_3b[3 * b]) << 2)
            | (int(logical_bits_3b[3 * b + 1]) << 1)
            | int(logical_bits_3b[3 * b + 2])
        )
        m = _hgs_block_mat(True, _block_intra_type(b), xb)
        v = [
            v[0] * m[0][c] + v[1] * m[1][c] + v[2] * m[2][c] + v[3] * m[3][c]
            for c in range(4)
        ]
        if not any(v):
            return False
    return (v[0] + v[1] + v[2] + v[3]) != 0


def hgs_ring_in_support(logical_bits_3b: Sequence[int]) -> bool:
    """Exact O(B) membership test via Tr(M_0 M_1 ... M_{B-1}) != 0 using arbitrary-precision ints."""
    n_blocks = len(logical_bits_3b) // 3
    if n_blocks < 3:
        return hgs_chain_in_support(logical_bits_3b)
    prod = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    for b in range(n_blocks):
        xb = (
            (int(logical_bits_3b[3 * b]) << 2)
            | (int(logical_bits_3b[3 * b + 1]) << 1)
            | int(logical_bits_3b[3 * b + 2])
        )
        m = _hgs_block_mat(True, _block_intra_type(b), xb)
        prod = [
            [
                prod[i][0] * m[0][j]
                + prod[i][1] * m[1][j]
                + prod[i][2] * m[2][j]
                + prod[i][3] * m[3][j]
                for j in range(4)
            ]
            for i in range(4)
        ]
        if not any(prod[i][j] for i in range(4) for j in range(4)):
            return False
    return (prod[0][0] + prod[1][1] + prod[2][2] + prod[3][3]) != 0


@functools.lru_cache(maxsize=2048)
def _hgs_ladder_col_mat(
    has_prev: bool,
    it_top: str,
    it_bot: str,
    xt: int,
    xb: int,
) -> Tuple[Tuple[int, ...], ...]:
    """16x16 exact Python-int column transfer matrix for column-major 2xN HGS ladder."""
    xt0, xt1, xt2 = (xt >> 2) & 1, (xt >> 1) & 1, xt & 1
    xb0, xb1, xb2 = (xb >> 2) & 1, (xb >> 1) & 1, xb & 1
    # Precompute single-block phase & output state tables for speed
    t_rows = []
    b_rows = []
    for p in range(4):
        pa0, pa12 = (p >> 1) & 1, p & 1
        tr = []
        br = []
        for z in range(8):
            z0, z1, z2 = (z >> 2) & 1, (z >> 1) & 1, z & 1
            cs = (z0 << 1) | (z1 ^ z2)
            it = (z0 & (z1 ^ z2)) if it_top == "end" else ((z0 & z1 & z2) if it_top == "ccz" else 0)
            ib = (z0 & (z1 ^ z2)) if it_bot == "end" else ((z0 & z1 & z2) if it_bot == "ccz" else 0)
            prev_ph = ((pa0 & (z1 ^ z2)) ^ (pa12 & z0)) if has_prev else 0
            pht = it ^ (xt0 & z0) ^ (xt1 & z1) ^ (xt2 & z2) ^ prev_ph
            phb = ib ^ (xb0 & z0) ^ (xb1 & z1) ^ (xb2 & z2) ^ prev_ph
            tr.append((z0, z1 ^ z2, cs, pht))
            br.append((z0, z1 ^ z2, cs, phb))
        t_rows.append(tr)
        b_rows.append(br)

    mat = []
    for ps in range(16):
        pt, pb = ps >> 2, ps & 3
        row = [0] * 16
        for zt0, zt12, ct, pht in t_rows[pt]:
            for zb0, zb12, cb, phb in b_rows[pb]:
                phr = (zt0 & zb12) ^ (zb0 & zt12)
                row[(ct << 2) | cb] += -1 if (pht ^ phb ^ phr) else 1
        mat.append(tuple(row))
    return tuple(mat)


def hgs_ladder_in_support(logical_bits_3b: Sequence[int]) -> bool:
    """Exact O(B) membership test for column-major 2xC ladder (blocks 2c top, 2c+1 bottom)."""
    n_blocks = len(logical_bits_3b) // 3
    if n_blocks < 4 or n_blocks % 2 != 0:
        raise ValueError(f"Ladder support test requires even n_blocks >= 4, got {n_blocks}")
    cols = n_blocks // 2
    xt0 = (int(logical_bits_3b[0]) << 2) | (int(logical_bits_3b[1]) << 1) | int(logical_bits_3b[2])
    xb0 = (int(logical_bits_3b[3]) << 2) | (int(logical_bits_3b[4]) << 1) | int(logical_bits_3b[5])
    v = list(_hgs_ladder_col_mat(False, _block_intra_type(0), _block_intra_type(1), xt0, xb0)[0])
    for c in range(1, cols):
        bt, bb = 2 * c, 2 * c + 1
        xt = (
            (int(logical_bits_3b[3 * bt]) << 2)
            | (int(logical_bits_3b[3 * bt + 1]) << 1)
            | int(logical_bits_3b[3 * bt + 2])
        )
        xb = (
            (int(logical_bits_3b[3 * bb]) << 2)
            | (int(logical_bits_3b[3 * bb + 1]) << 1)
            | int(logical_bits_3b[3 * bb + 2])
        )
        m = _hgs_ladder_col_mat(True, _block_intra_type(bt), _block_intra_type(bb), xt, xb)
        v = [sum(v[r] * m[r][col] for r in range(16)) for col in range(16)]
        if not any(v):
            return False
    return sum(v) != 0


def hgs_graph_in_support(logical_bits_3b: Sequence[int], graph: "BlockGraph") -> Optional[bool]:
    """Dispatch exact O(B) HGS support membership test when supported by ``graph``."""
    if not graph.edges:
        return None
    if any(e.primitive != "hgs_seam" for e in graph.edges):
        return None
    if graph.topology_kind == "chain_1d":
        return hgs_chain_in_support(logical_bits_3b)
    if graph.topology_kind == "ring_1d":
        return hgs_ring_in_support(logical_bits_3b)
    if graph.topology_kind == "ladder_2xN":
        return hgs_ladder_in_support(logical_bits_3b)
    return None


def _chain_pair_marginal(b_l: int, b_r: int, n_blocks: int, sums: List[np.ndarray], mat_sq_fixed: Any) -> List[float]:
    v_l = np.zeros(16, dtype=np.float64)
    v_l[0] = 1.0
    for b in range(b_l):
        v_l = v_l @ sums[b]
    v_r = np.ones(16, dtype=np.float64)
    for b in range(n_blocks - 1, b_r, -1):
        v_r = sums[b] @ v_r
    probs = np.zeros(64, dtype=np.float64)
    for x_l in range(8):
        v1 = v_l @ mat_sq_fixed(b_l, x_l)
        for x_r in range(8):
            v2 = v1 @ mat_sq_fixed(b_r, x_r)
            probs[(x_l << 3) | x_r] = float(v2 @ v_r)
    return probs.tolist()


def _make_chain_sq_helpers() -> Tuple[Any, Any]:
    @functools.lru_cache(maxsize=64)
    def mat_sq_fixed(b: int, xb: int) -> np.ndarray:
        m = np.array(_hgs_block_mat(b > 0, _block_intra_type(b), xb), dtype=np.float64)
        t = np.zeros((16, 16), dtype=np.float64)
        for p1 in range(4):
            for p2 in range(4):
                t[p1 * 4 + p2] = np.outer(m[p1], m[p2]).reshape(16) / 64.0
        return t

    @functools.lru_cache(maxsize=16)
    def mat_sq_sum_key(has_prev: bool, intra_type: str) -> np.ndarray:
        acc = np.zeros((16, 16), dtype=np.float64)
        for xb in range(8):
            m = np.array(_hgs_block_mat(has_prev, intra_type, xb), dtype=np.float64)
            t = np.zeros((16, 16), dtype=np.float64)
            for p1 in range(4):
                for p2 in range(4):
                    t[p1 * 4 + p2] = np.outer(m[p1], m[p2]).reshape(16) / 64.0
            acc += t
        return acc

    return mat_sq_fixed, mat_sq_sum_key


def hgs_pair_ideal_marginals(n_blocks: int = 10) -> List[List[float]]:
    """Exact 64-outcome 6LQ ideal marginals for disjoint pairs (0,1), (2,3), ..., (B-2,B-1)."""
    mat_sq_fixed, mat_sq_sum_key = _make_chain_sq_helpers()
    sums = [mat_sq_sum_key(b > 0, _block_intra_type(b)) for b in range(n_blocks)]
    return [
        _chain_pair_marginal(2 * p, 2 * p + 1, n_blocks, sums, mat_sq_fixed)
        for p in range(n_blocks // 2)
    ]


def hgs_chain_adjacent_pair_ideal_marginals(n_blocks: int) -> List[List[float]]:
    """Exact 64-outcome 6LQ ideal marginals for EVERY adjacent pair (k, k+1), k = 0..B-2."""
    if n_blocks < 2:
        return []
    mat_sq_fixed, mat_sq_sum_key = _make_chain_sq_helpers()
    sums = [mat_sq_sum_key(b > 0, _block_intra_type(b)) for b in range(n_blocks)]
    # Precompute prefix/suffix vectors in O(B) total time!
    prefixes: List[np.ndarray] = [np.zeros(16, dtype=np.float64)] * n_blocks
    v = np.zeros(16, dtype=np.float64)
    v[0] = 1.0
    for b in range(n_blocks):
        prefixes[b] = v.copy()
        v = v @ sums[b]
    suffixes: List[np.ndarray] = [np.ones(16, dtype=np.float64)] * n_blocks
    vr = np.ones(16, dtype=np.float64)
    for b in range(n_blocks - 1, -1, -1):
        suffixes[b] = vr.copy()
        vr = sums[b] @ vr

    marginals: List[List[float]] = []
    for k in range(n_blocks - 1):
        v_l = prefixes[k]
        v_r = suffixes[k + 1]
        probs = np.zeros(64, dtype=np.float64)
        for x_l in range(8):
            v1 = v_l @ mat_sq_fixed(k, x_l)
            for x_r in range(8):
                v2 = v1 @ mat_sq_fixed(k + 1, x_r)
                probs[(x_l << 3) | x_r] = float(v2 @ v_r)
        marginals.append(probs.tolist())
    return marginals


# Backwards-compatible alias
hgs_exact_in_support = hgs_chain_in_support
