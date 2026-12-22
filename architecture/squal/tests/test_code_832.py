"""Phase 1 tests: lazy imports, [[8,3,2]] identities, double-CZ cancellation,
arbitrary-precision O(B) transfer matrices, and generalized Tesseract decoder.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from architecture.squal import code_832 as c832
from architecture.squal.decoders import decode_832_dataset, decode_tesseract_dataset, tesseract_decode_block
from architecture.squal.topology import chain_1d, ladder_2xN, ring_1d


def test_import_does_not_load_pyqrack():
    code = (
        "import sys; import architecture.squal; "
        "from architecture.squal import code_832, noise, topology, precision, decoders, metrics, backends, runner, cli; "
        "assert not any(m == 'pyqrack' or m.startswith('pyqrack.') for m in sys.modules), "
        "f'pyqrack loaded eagerly: {[m for m in sys.modules if \"pyqrack\" in m]}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_double_cz_cancellation_and_seam_masks():
    # Symmetric difference of DOUBLE_CZ_01 and DOUBLE_CZ_02 cancels j={0,4}, leaving {1,2,5,6}
    s01 = set(c832.DOUBLE_CZ_01)
    s02 = set(c832.DOUBLE_CZ_02)
    assert tuple(sorted(s01 ^ s02)) == c832.DOUBLE_CZ_HGS_SEAM
    assert c832.ACTIVE_HGS_SEAM_MASK == (1, 2, 5, 6)
    assert c832.IDLE_HGS_NON_SEAM_MASK == (0, 3, 4, 7)
    assert set(c832.ACTIVE_HGS_SEAM_MASK) | set(c832.IDLE_HGS_NON_SEAM_MASK) == set(range(8))
    assert set(c832.ACTIVE_HGS_SEAM_MASK).isdisjoint(c832.IDLE_HGS_NON_SEAM_MASK)


def test_transfer_matrix_exact_support_and_b100_non_overflow():
    # Verify chain_1d, ring_1d, ladder_2xN at small B against brute-force Walsh-Hadamard
    def _bf_support(n_blocks, edges, end_blocks, ccz_blocks):
        n = 3 * n_blocks
        z = np.arange(1 << n, dtype=np.int64)
        bits = [(z >> (n - 1 - i)) & 1 for i in range(n)]
        ph = np.zeros(1 << n, dtype=np.int64)
        for b in end_blocks:
            ph ^= bits[3 * b] & (bits[3 * b + 1] ^ bits[3 * b + 2])
        for b in ccz_blocks:
            ph ^= bits[3 * b] & bits[3 * b + 1] & bits[3 * b + 2]
        for u, v in edges:
            ph ^= (bits[3 * u] & (bits[3 * v + 1] ^ bits[3 * v + 2])) ^ (
                bits[3 * v] & (bits[3 * u + 1] ^ bits[3 * u + 2])
            )
        h = np.where(ph & 1, -1.0, 1.0)
        step = 1
        while step < (1 << n):
            h = h.reshape(-1, 2, step)
            a, b = h[:, 0, :].copy(), h[:, 1, :].copy()
            h[:, 0, :] = a + b
            h[:, 1, :] = a - b
            h = h.reshape(-1)
            step <<= 1
        return {x: (abs(h[x]) > 1e-9) for x in range(1 << n)}

    for topo, fn in (
        (chain_1d(4), c832.hgs_chain_in_support),
        (ring_1d(4), c832.hgs_ring_in_support),
        (ladder_2xN(4), c832.hgs_ladder_in_support),
    ):
        bf = _bf_support(4, [(e.u, e.v) for e in topo.edges], {0, 1}, {2})
        # Spot-check 256 spread samples across the 4096-state space
        for x in range(0, 4096, 16):
            xb = [(x >> (11 - i)) & 1 for i in range(12)]
            assert fn(xb) == bf[x], f"Mismatch on {topo.name} x={x}"

    # Verify B=100 executes cleanly with Python arbitrary-precision ints (zero overflow)
    zeros_300 = [0] * 300
    assert isinstance(c832.hgs_chain_in_support(zeros_300), bool)
    assert isinstance(c832.hgs_ring_in_support(zeros_300), bool)
    assert isinstance(c832.hgs_ladder_in_support(zeros_300), bool)


def test_chain_adjacent_pair_marginals_normalized():
    margs = c832.hgs_chain_adjacent_pair_ideal_marginals(10)
    assert len(margs) == 9
    for m in margs:
        arr = np.array(m, dtype=np.float64)
        assert arr.shape == (64,)
        assert np.all(arr >= -1e-12)
        assert abs(float(arr.sum()) - 1.0) < 1e-9


@pytest.mark.parametrize("n_blocks", [4, 10, 20])
def test_tesseract_decoder_generalized_even_blocks(n_blocks):
    rec = np.zeros((4, 8 * n_blocks), dtype=np.uint8)
    # Inject 1 erasure and 1 Z flip in first pair to exercise L3Z0+L1Z1
    rec[1, 0] = c832.ERASED
    rec[2, 3] = 1
    rec[3, 0] = c832.ERASED
    rec[3, 5] = 1
    res = decode_tesseract_dataset(rec)
    assert res["n_blocks"] == n_blocks
    assert res["n_pairs"] == n_blocks // 2
    assert res["policies"]["L0Z0"]["N_acc"] == 1
    assert res["policies"]["L3Z0+L1Z1"]["N_acc"] == 4
    assert res["policies"]["L3Z0+L1Z1"]["Q_X"] == 1.0

    # Direct single-block sanity
    row16 = [0] * 16
    row16[2] = c832.ERASED
    row16[9] = 1
    assert tesseract_decode_block(row16, "L3Z0+L1Z1") == (0,) * 16

    # In distance-2 [[8,3,2]], row 2 (intact odd parity) is rejected while row 3
    # (1 erasure + 1 Z flip) is reconstructed silently via parity fill.
    acc, log, nrec = decode_832_dataset(rec, max_recovered_blocks=1)
    assert acc.tolist() == [True, True, False, True]
    assert int(acc.sum()) == 3
    assert log.shape[1] == 3 * n_blocks
    assert len(nrec) == 3
