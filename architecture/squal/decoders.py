"""Generalized [[8,3,2]] parity/erasure decoder and [[16,6,4]] Tesseract decoder
operating on any (even, for Tesseract) block count B.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .code_832 import ERASED

# [[16,6,4]] Tesseract code parity-check & logical matrices (arXiv:2612.14493v1 Appendix B)
TESSERACT_HX = np.array(
    [
        [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    ],
    dtype=np.uint8,
)
TESSERACT_LX = np.array(
    [
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    ],
    dtype=np.uint8,
)
TESSERACT_COL_SYNDROMES: Tuple[int, ...] = tuple(
    int(sum(int(TESSERACT_HX[r, c]) << r for r in range(5))) for c in range(16)
)
TESSERACT_SYN_TO_COL: Dict[int, int] = {syn: col for col, syn in enumerate(TESSERACT_COL_SYNDROMES)}
TESSERACT_POLICIES: Tuple[str, ...] = ("L0Z0", "L3Z0", "L0Z1", "L3Z0+L1Z1")


def decode_832_dataset(
    records: np.ndarray,
    max_recovered_blocks: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized [[8,3,2]] decoder with single-erasure recovery up to ``max_recovered_blocks``."""
    n_shots, n_phys = records.shape
    if n_phys % 8 != 0:
        raise ValueError(f"Expected multiple of 8 physical qubits, got {n_phys}")
    n_blocks = n_phys // 8
    blk = records.reshape(n_shots, n_blocks, 8)
    erased = blk == ERASED
    n_erased = erased.sum(axis=2)
    clean = np.where(erased, 0, blk).astype(np.uint8)
    parity = clean.sum(axis=2) & 1

    intact_ok = (n_erased == 0) & (parity == 0)
    one_erased = n_erased == 1
    block_ok = intact_ok | one_erased
    n_rec_total = one_erased.sum(axis=1)
    accepted = block_ok.all(axis=1) & (n_rec_total <= max_recovered_blocks)

    if not np.any(accepted):
        return accepted, np.empty((0, 3 * n_blocks), dtype=np.uint8), np.empty((0,), dtype=np.uint8)

    acc_clean = clean[accepted].copy()
    acc_erased = erased[accepted]
    acc_one = one_erased[accepted]
    acc_par = parity[accepted]
    fill_mask = acc_erased & acc_one[:, :, None]
    acc_clean[fill_mask] = np.broadcast_to(acc_par[:, :, None], acc_clean.shape)[fill_mask]

    x0 = acc_clean[:, :, 0] ^ acc_clean[:, :, 1] ^ acc_clean[:, :, 2] ^ acc_clean[:, :, 3]
    x1 = acc_clean[:, :, 0] ^ acc_clean[:, :, 1] ^ acc_clean[:, :, 4] ^ acc_clean[:, :, 5]
    x2 = acc_clean[:, :, 0] ^ acc_clean[:, :, 2] ^ acc_clean[:, :, 4] ^ acc_clean[:, :, 6]
    logical = np.stack([x0, x1, x2], axis=2).reshape(-1, 3 * n_blocks).astype(np.uint8)
    return accepted, logical, n_rec_total[accepted].astype(np.uint8)


def tesseract_decode_block(trits16: Sequence[int], policy: str) -> Optional[Tuple[int, ...]]:
    """Decode one 16-trit [[16,6,4]] tesseract block under policy in TESSERACT_POLICIES."""
    if policy not in TESSERACT_POLICIES:
        raise ValueError(f"Unknown tesseract policy: {policy}")
    lost = [i for i, v in enumerate(trits16) if v == ERASED]
    w_l = len(lost)
    vals = [0 if v == ERASED else int(v) for v in trits16]
    syn = 0
    for i, v in enumerate(vals):
        if v:
            syn ^= TESSERACT_COL_SYNDROMES[i]

    if policy == "L0Z0":
        return tuple(vals) if (w_l == 0 and syn == 0) else None

    if policy == "L0Z1":
        if w_l != 0:
            return None
        if syn == 0:
            return tuple(vals)
        col = TESSERACT_SYN_TO_COL.get(syn)
        if col is None:
            return None
        vals[col] ^= 1
        return tuple(vals)

    if policy in ("L3Z0", "L3Z0+L1Z1"):
        if w_l > 3:
            return None
        sols = []
        for mask in range(1 << w_l):
            s = syn
            for k, site in enumerate(lost):
                if (mask >> k) & 1:
                    s ^= TESSERACT_COL_SYNDROMES[site]
            if s == 0:
                sols.append(mask)
        if len(sols) == 1:
            mask = sols[0]
            for k, site in enumerate(lost):
                vals[site] = (mask >> k) & 1
            return tuple(vals)
        if policy == "L3Z0":
            return None

        if w_l <= 1:
            z_sols = []
            for mask in range(1 << w_l):
                s = syn
                for k, site in enumerate(lost):
                    if (mask >> k) & 1:
                        s ^= TESSERACT_COL_SYNDROMES[site]
                col = TESSERACT_SYN_TO_COL.get(s)
                if col is not None and col not in lost:
                    z_sols.append((mask, col))
            if len(z_sols) == 1:
                mask, col = z_sols[0]
                for k, site in enumerate(lost):
                    vals[site] = (mask >> k) & 1
                vals[col] ^= 1
                return tuple(vals)
        return None
    return None


def decode_tesseract_dataset(records: np.ndarray) -> Dict[str, Any]:
    """Analyze any even-block-count (multiple of 16 physical qubits) dataset as [[16,6,4]] pairs."""
    n_shots, n_phys = records.shape
    if n_phys % 16 != 0:
        raise ValueError(f"Expected multiple of 16 physical qubits (even block count B), got {n_phys}")
    n_pairs = n_phys // 16
    n_even_checks = 3 * n_pairs
    results: Dict[str, Any] = {}
    strict_kx = 0
    pair0_mixed_counts: Counter[Tuple[int, ...]] = Counter()

    for pol in TESSERACT_POLICIES:
        n_acc = 0
        k_x = 0
        for s in range(n_shots):
            row = records[s]
            ok = True
            on_target = True
            for p_idx in range(n_pairs):
                rec = tesseract_decode_block(row[16 * p_idx : 16 * (p_idx + 1)], pol)
                if rec is None:
                    ok = False
                    break
                lx = tuple(sum(int(TESSERACT_LX[j, c]) * rec[c] for c in range(16)) & 1 for j in range(6))
                if p_idx == 0 and pol == "L3Z0+L1Z1":
                    pair0_mixed_counts[lx] += 1
                if lx[0] != 0 or lx[2] != 0 or lx[4] != 0:
                    on_target = False
            if ok:
                n_acc += 1
                if on_target:
                    k_x += 1
        q_x = (k_x / n_acc) if n_acc > 0 else 0.0
        if pol == "L0Z0":
            strict_kx = k_x
        results[pol] = {
            "N_acc": n_acc,
            "acceptance_rate": n_acc / n_shots if n_shots else 0.0,
            "K_X": k_x,
            "Q_X": q_x,
            "per_logical_agreement": (q_x ** (1.0 / n_even_checks)) if q_x > 0 else 0.0,
            "K_X_gain_vs_strict": (k_x / strict_kx) if strict_kx > 0 else None,
        }

    tot_p0 = sum(pair0_mixed_counts.values())
    pair0_hist = [0.0] * 64
    if tot_p0 > 0:
        for (l0, l1, l2, l3, l4, l5), cnt in pair0_mixed_counts.items():
            even_idx = (l0 << 2) | (l2 << 1) | l4
            odd_idx = (l1 << 2) | (l3 << 1) | l5
            pair0_hist[(even_idx << 3) | odd_idx] = cnt / tot_p0

    return {
        "n_raw": n_shots,
        "n_pairs": n_pairs,
        "n_blocks": 2 * n_pairs,
        "policies": results,
        "pair0_mixed_6lq_hist": pair0_hist,
    }
