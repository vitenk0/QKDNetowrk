"""Classical post-processing: error correction (Cascade), verification, and
privacy amplification (Toeplitz hashing)."""
from __future__ import annotations

import math

import numpy as np


def h2(p: float) -> float:
    """Binary Shannon entropy."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


# ---------------------------------------------------------------------------
# Cascade (Brassard & Salvail 1993) with full back-tracking ("cascading")
# ---------------------------------------------------------------------------

def cascade(alice: np.ndarray, bob: np.ndarray, qber: float, n_passes: int,
            rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Reconcile Bob's key to Alice's.

    Returns (corrected Bob key, number of parity bits leaked on the public
    channel).  Only parities revealed by Alice are counted as leakage; Bob's
    own parities are computed locally.
    """
    n = len(alice)
    bob = bob.astype(np.uint8).copy()
    alice = alice.astype(np.uint8)
    if n == 0:
        return bob, 0
    leak = 0
    k1 = max(4, int(round(0.73 / max(qber, 1e-4))))

    # Per pass: permutation, block size, Alice's revealed block parities, position lookup
    perms: list[np.ndarray] = []
    sizes: list[int] = []
    a_pars: list[np.ndarray] = []
    pos_of: list[np.ndarray] = []

    def block(p: int, b: int) -> np.ndarray:
        s = sizes[p]
        return perms[p][b * s:(b + 1) * s]

    def binary_search(idx: np.ndarray) -> int:
        nonlocal leak
        while len(idx) > 1:
            half = len(idx) // 2
            left = idx[:half]
            leak += 1  # Alice reveals parity of the left half
            if (int(alice[left].sum()) ^ int(bob[left].sum())) & 1:
                idx = left
            else:
                idx = idx[half:]
        return int(idx[0])

    for p in range(n_passes):
        size = min(k1 << p, n)
        perm = np.arange(n) if p == 0 else rng.permutation(n)
        pos = np.empty(n, dtype=np.int64)
        pos[perm] = np.arange(n)
        starts = np.arange(0, n, size)
        a_par = np.add.reduceat(alice[perm].astype(np.int64), starts) & 1
        b_par = np.add.reduceat(bob[perm].astype(np.int64), starts) & 1
        leak += len(starts)
        perms.append(perm); sizes.append(size); a_pars.append(a_par); pos_of.append(pos)

        stack = [(p, int(b)) for b in np.flatnonzero(a_par != b_par)]
        while stack:
            q, b = stack.pop()
            idx = block(q, b)
            if (int(bob[idx].sum()) & 1) == a_pars[q][b]:
                continue  # already fixed by an earlier correction
            e = binary_search(idx)
            bob[e] ^= 1
            # Flipping bit e toggles the parity of the block containing it in every
            # other pass -> those blocks may now have odd error count.
            for r in range(len(perms)):
                if r != q:
                    stack.append((r, int(pos_of[r][e] // sizes[r])))
    return bob, leak


# ---------------------------------------------------------------------------
# Toeplitz hashing (2-universal) -- used for verification and PA
# ---------------------------------------------------------------------------

def toeplitz_hash(x: np.ndarray, m: int, seed: np.ndarray) -> np.ndarray:
    """Compute T @ x mod 2 for the m x n binary Toeplitz matrix defined by
    ``seed`` (length n + m - 1), using an FFT-based convolution."""
    n = len(x)
    if m <= 0 or n == 0:
        return np.zeros(max(m, 0), dtype=np.uint8)
    if len(seed) != n + m - 1:
        raise ValueError("Toeplitz seed must have length n + m - 1")
    # T[i, j] = seed[i - j + n - 1]  =>  y_i = (seed * x)[i + n - 1]
    L = len(seed) + n - 1
    nfft = 1 << (L - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(seed.astype(float), nfft) * np.fft.rfft(x.astype(float), nfft), nfft)
    y = np.rint(conv[n - 1:n - 1 + m]).astype(np.int64) & 1
    return y.astype(np.uint8)


def random_seed(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, n + m - 1, dtype=np.uint8)
