"""Bob's receiver: basis selection, threshold detectors, and detector non-idealities.

Detector model (per detector, per gate):
  * each arriving photon is registered independently with probability
    eta_Bob = T_internal * eta_det (photon loss inside Bob),
  * threshold (non-photon-number-resolving) response: >=1 photon -> click,
  * dark counts: independent Bernoulli(p_dark),
  * optical misalignment: in the matching basis a photon goes to the wrong
    detector with probability e_d; in the wrong basis it goes 50/50,
  * dead time: after any click the detector ignores the next D gates,
  * afterpulsing: a click triggers a spurious click after the dead time
    with probability p_ap (geometrically distributed delay).

Multi-clicks are handled with the standard squashing rule: a double click
within a basis is assigned a uniformly random bit; for a passive receiver,
clicks in both bases are assigned a uniformly random basis.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .channel import ChannelOutput
from .params import ReceiverParams

CAUSE_PHOTON, CAUSE_DARK, CAUSE_AFTERPULSE = 0, 1, 2
_NEG_INF = -(1 << 62)
_POS_INF = 1 << 62


@dataclass
class Detections:
    """Gates (within the current batch) where Bob registered a click."""

    local_index: np.ndarray   # int64, index into the batch
    bob_basis: np.ndarray     # uint8
    bob_bit: np.ndarray       # uint8
    double_click: np.ndarray  # bool, more than one detector fired
    photon_click: np.ndarray  # bool, at least one click caused by a signal photon
    afterpulse: np.ndarray    # bool, at least one click was an afterpulse


class Receiver:
    def __init__(self, params: ReceiverParams, rng: np.random.Generator):
        if params.basis_choice not in ("active", "passive"):
            raise ValueError("basis_choice must be 'active' or 'passive'")
        self.p = params
        self.rng = rng
        self.n_det = params.n_detectors
        self.eta = params.total_efficiency()
        # State carried across batches (dead time / afterpulse memory).
        self._last_click = [_NEG_INF] * self.n_det
        self._pending_ap: list[list[int]] = [[] for _ in range(self.n_det)]

    # ------------------------------------------------------------------
    def detect(self, ch: ChannelOutput, gate_offset: int) -> Detections:
        rng, p = self.rng, self.p
        N = len(ch.n_photons)
        active = p.basis_choice == "active"

        bob_setting = (rng.random(N) >= p.prob_z_basis).astype(np.uint8) if active else None

        # --- photons registered by Bob's detectors (loss inside Bob + QE) ---
        m = np.zeros(N, dtype=np.int32)
        nz = np.flatnonzero(ch.n_photons > 0)
        if len(nz):
            m[nz] = rng.binomial(ch.n_photons[nz], self.eta)
        hit = nz[m[nz] > 0]
        mh = m[hit]
        pb, pbit = ch.bases[hit], ch.bits[hit].astype(np.int64)
        rows = np.arange(len(hit))

        counts = np.zeros((len(hit), self.n_det), dtype=np.int32)
        if active:
            slots = [(bob_setting[hit], mh)]
        else:
            mz = rng.binomial(mh, p.prob_z_basis)
            slots = [(np.zeros(len(hit), np.uint8), mz), (np.ones(len(hit), np.uint8), mh - mz)]
        for s, (slot_basis, ms) in enumerate(slots):
            p_correct = np.where(slot_basis == pb, 1.0 - p.misalignment_error, 0.5)
            mc = rng.binomial(ms, p_correct)
            counts[rows, 2 * s + pbit] += mc
            counts[rows, 2 * s + 1 - pbit] += ms - mc

        # --- per-detector click candidates, then dead time / afterpulsing ---
        gate_list, det_list, cause_list = [], [], []
        for d in range(self.n_det):
            photon_gates = hit[counts[:, d] > 0]
            k = rng.binomial(N, p.dark_count_prob) if p.dark_count_prob > 0 else 0
            dark_gates = np.unique(rng.integers(0, N, k)) if k else np.empty(0, np.int64)
            cand = np.union1d(photon_gates, dark_gates).astype(np.int64)
            cause = np.where(np.isin(cand, photon_gates), CAUSE_PHOTON, CAUSE_DARK).astype(np.int8)
            g, c = self._apply_dynamics(d, cand, cause, gate_offset, N)
            gate_list.append(g)
            det_list.append(np.full(len(g), d, dtype=np.int8))
            cause_list.append(c)

        all_g = np.concatenate(gate_list)
        all_d = np.concatenate(det_list)
        all_c = np.concatenate(cause_list)
        ev, inv = np.unique(all_g, return_inverse=True)
        n_ev = len(ev)
        clicks = np.zeros((n_ev, self.n_det), dtype=bool)
        clicks[inv, all_d] = True
        photon_click = np.zeros(n_ev, dtype=bool)
        np.logical_or.at(photon_click, inv, all_c == CAUSE_PHOTON)
        ap = np.zeros(n_ev, dtype=bool)
        np.logical_or.at(ap, inv, all_c == CAUSE_AFTERPULSE)

        # --- decode clicks into (basis, bit) with squashing ---
        if active:
            basis = bob_setting[ev]
            c0, c1 = clicks[:, 0], clicks[:, 1]
        else:
            zc = clicks[:, 0] | clicks[:, 1]
            xc = clicks[:, 2] | clicks[:, 3]
            rand_basis = rng.integers(0, 2, n_ev, dtype=np.uint8)
            basis = np.where(zc & ~xc, 0, np.where(xc & ~zc, 1, rand_basis)).astype(np.uint8)
            c0 = np.where(basis == 0, clicks[:, 0], clicks[:, 2])
            c1 = np.where(basis == 0, clicks[:, 1], clicks[:, 3])
        rand_bit = rng.integers(0, 2, n_ev, dtype=np.uint8)
        bit = np.where(c0 & ~c1, 0, np.where(c1 & ~c0, 1, rand_bit)).astype(np.uint8)
        double = clicks.sum(axis=1) > 1

        return Detections(
            local_index=ev, bob_basis=basis, bob_bit=bit,
            double_click=double, photon_click=photon_click, afterpulse=ap,
        )

    # ------------------------------------------------------------------
    def _apply_dynamics(self, d, cand, cause, offset, N):
        """Apply dead time and afterpulsing to one detector's click candidates.

        Sequential by nature, but only touches gates that actually click, so
        the Python loop is over a sparse set.
        """
        p = self.p
        pending = self._pending_ap[d]
        if p.dead_time_gates <= 0 and p.afterpulse_prob <= 0 and not pending:
            return cand, cause

        rng = self.rng
        dead = int(p.dead_time_gates)
        pap = float(p.afterpulse_prob)
        p_geo = 1.0 / max(p.afterpulse_mean_delay_gates, 1.0)
        end = offset + N
        cg = (cand + offset).tolist()
        cc = cause.tolist()
        last = self._last_click[d]
        out_g, out_c = [], []
        i, nc = 0, len(cg)
        while True:
            nxt_c = cg[i] if i < nc else _POS_INF
            nxt_a = pending[0] if pending and pending[0] < end else _POS_INF
            if nxt_c == _POS_INF and nxt_a == _POS_INF:
                break
            if nxt_a < nxt_c:
                g, c = heapq.heappop(pending), CAUSE_AFTERPULSE
            else:
                g, c = nxt_c, cc[i]
                i += 1
                if nxt_a == nxt_c:
                    heapq.heappop(pending)  # afterpulse coincides with a real click
            if g - last <= dead:
                continue  # detector still recovering
            out_g.append(g)
            out_c.append(c)
            last = g
            if pap > 0 and rng.random() < pap:
                heapq.heappush(pending, g + dead + int(rng.geometric(p_geo)))
        self._last_click[d] = last
        return (np.asarray(out_g, dtype=np.int64) - offset,
                np.asarray(out_c, dtype=np.int8))
