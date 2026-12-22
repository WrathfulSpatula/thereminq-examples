"""Frozen SqaleNoiseParams and composable 800-qubit ablation profile factory."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Tuple

from .code_832 import TWO_Q_PAULIS

NOISE_PROFILES: Tuple[str, ...] = (
    "noiseless",
    "full_sqale80",
    "zero_loss",
    "zero_loss_ft_prep",
    "pauli_twirled",
    "importance_survival",
)


@dataclasses.dataclass(frozen=True)
class SqaleNoiseParams:
    """Unified physical error & loss model shared across all [[8,3,2]] circuits.

    Hardware-locked defaults match Cole et al. (arXiv:2612.14493v1):
      * ``cz_infidelity = 0.012``    -> 98.8% postselected CZ fidelity
      * ``prep_survival_80 = 0.235`` -> 23.5(7)% full 80-atom state-prep survival
      * ``mcr_survival_80 = 0.374``  -> 37.4(23)% full 80-atom 3-move MCR survival
      * ``ramsey_moved = 0.972``     -> 97.2(4)% moved-atom Ramsey fidelity
      * ``ramsey_spectator = 0.982`` -> 98.2(2)% spectator-atom Ramsey fidelity
    """

    # Locked Sqale telemetry
    cz_infidelity: float = 0.012
    prep_survival_80: float = 0.235
    mcr_survival_80: float = 0.374
    ramsey_moved: float = 0.972
    ramsey_spectator: float = 0.982

    # Calibrated physical channel shape
    cz_z_bias: float = 2.0
    prep_idle_z_layers: Tuple[float, float, float] = (0.0040, 0.0060, 0.0060)
    single_qubit_rz_error: float = 0.0018
    readout_flip_prob: float = 0.0235

    # Early-loss partner kick (unblocked single-qubit Rydberg evolution)
    partner_kick_angle: float = 0.90
    partner_kick_pauli_prob: float = 0.55
    partner_kick_z_fraction: float = 0.80

    # Post-MCR thermal acceleration
    thermal_alpha: float = 3.0
    thermal_cz_loss_prob: float = 0.0032
    thermal_shot_sigma: float = 0.55

    # Research & ablation toggles
    seam_pauli_enabled: bool = True
    early_loss_kick_enabled: bool = True
    ft_prep: bool = False
    ideal_ft_prep: bool = False
    pauli_twirl: bool = False
    importance_survival: bool = False

    @property
    def prep_atom_loss_total(self) -> float:
        return 1.0 - (self.prep_survival_80 ** (1.0 / 80.0))

    @property
    def prep_layer_loss_prob(self) -> float:
        surv_per_atom = self.prep_survival_80 ** (1.0 / 80.0)
        return 1.0 - (surv_per_atom ** (1.0 / 3.0))

    @property
    def mcr_atom_loss_prob(self) -> float:
        return 1.0 - (self.mcr_survival_80 ** (1.0 / 80.0))

    @property
    def sigma_moved(self) -> float:
        val = max(1e-9, 2.0 * self.ramsey_moved - 1.0)
        return math.sqrt(-2.0 * math.log(val))

    @property
    def sigma_spectator(self) -> float:
        val = max(1e-9, 2.0 * self.ramsey_spectator - 1.0)
        return math.sqrt(-2.0 * math.log(val))

    @property
    def pauli_twirl_z_prob_moved(self) -> float:
        """Exact channel-equivalent Z-flip probability for Gaussian R_Z(delta_phi)."""
        return 0.5 * (1.0 - math.exp(-0.5 * (self.sigma_moved ** 2)))

    @property
    def pauli_twirl_z_prob_spectator(self) -> float:
        """Exact channel-equivalent Z-flip probability for spectator Ramsey dephasing."""
        return 0.5 * (1.0 - math.exp(-0.5 * (self.sigma_spectator ** 2)))

    def cz_pauli_cdf(self) -> Tuple[float, ...]:
        weights = [
            self.cz_z_bias if (pa in (0, 3) and pb in (0, 3)) else 1.0
            for pa, pb in TWO_Q_PAULIS
        ]
        tot = sum(weights)
        acc = 0.0
        cdf = []
        for w in weights:
            acc += w / tot
            cdf.append(acc)
        cdf[-1] = 1.0
        return tuple(cdf)

    def analytical_log_survival(
        self,
        num_blocks: int,
        num_seam_czs: int,
        *,
        has_mcr: bool = True,
        alpha_eff: float = 1.0,
    ) -> float:
        """Exact float64 log P(all atoms survive) across prep, MCR, and thermal seam CZs."""
        b = int(num_blocks)
        log_s = 0.0
        if self.prep_survival_80 < 1.0:
            log_s += b * (1.0 / 10.0) * math.log(max(float(self.prep_survival_80), 1e-300))
        if has_mcr and self.mcr_survival_80 < 1.0:
            log_s += b * (1.0 / 10.0) * math.log(max(float(self.mcr_survival_80), 1e-300))
        if self.thermal_cz_loss_prob > 0.0 and num_seam_czs > 0:
            p_loss = min(0.5, float(self.thermal_cz_loss_prob) * float(alpha_eff))
            log_s += 2.0 * int(num_seam_czs) * math.log(max(1.0 - p_loss, 1e-300))
        return log_s

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def noiseless(cls) -> "SqaleNoiseParams":
        return cls(
            cz_infidelity=0.0,
            prep_survival_80=1.0,
            mcr_survival_80=1.0,
            ramsey_moved=1.0,
            ramsey_spectator=1.0,
            prep_idle_z_layers=(0.0, 0.0, 0.0),
            single_qubit_rz_error=0.0,
            readout_flip_prob=0.0,
            partner_kick_angle=0.0,
            partner_kick_pauli_prob=0.0,
            thermal_alpha=1.0,
            thermal_cz_loss_prob=0.0,
            thermal_shot_sigma=0.0,
            seam_pauli_enabled=False,
            early_loss_kick_enabled=False,
            ft_prep=False,
            ideal_ft_prep=False,
            pauli_twirl=False,
            importance_survival=False,
        )


def make_noise_profile(
    name: str,
    *,
    base: str = "full_sqale80",
    flagged_ancilla: bool = False,
    **overrides: Any,
) -> SqaleNoiseParams:
    """Construct one of the six composable Sqale ablation profiles."""
    key = name.strip().lower()
    if key == "noiseless":
        params = SqaleNoiseParams.noiseless()
    elif key == "full_sqale80":
        params = SqaleNoiseParams()
    elif key == "zero_loss":
        params = SqaleNoiseParams(
            prep_survival_80=1.0,
            mcr_survival_80=1.0,
            thermal_cz_loss_prob=0.0,
            early_loss_kick_enabled=False,
            partner_kick_angle=0.0,
            partner_kick_pauli_prob=0.0,
        )
    elif key == "zero_loss_ft_prep":
        params = SqaleNoiseParams(
            prep_survival_80=1.0,
            mcr_survival_80=1.0,
            thermal_cz_loss_prob=0.0,
            early_loss_kick_enabled=False,
            partner_kick_angle=0.0,
            partner_kick_pauli_prob=0.0,
            ft_prep=True,
            ideal_ft_prep=not bool(flagged_ancilla),
        )
    elif key == "pauli_twirled":
        if base.strip().lower() == "pauli_twirled":
            base_params = SqaleNoiseParams()
        else:
            base_params = make_noise_profile(base, flagged_ancilla=flagged_ancilla)
        params = dataclasses.replace(base_params, pauli_twirl=True)
    elif key == "importance_survival":
        if base.strip().lower() == "importance_survival":
            base_params = SqaleNoiseParams()
        else:
            base_params = make_noise_profile(base, flagged_ancilla=flagged_ancilla)
        params = dataclasses.replace(base_params, importance_survival=True)
    else:
        raise ValueError(f"Unknown noise profile {name!r}. Valid: {NOISE_PROFILES}")

    if overrides:
        params = dataclasses.replace(params, **overrides)
    return params
