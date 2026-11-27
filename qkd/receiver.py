"""Bob's receiver: basis selection, threshold detectors, and detector non-idealities.

Detector model (per detector, per gate):
  * each arriving photon is registered independently with probability
    eta_Bob = T_internal * eta_det (photon loss inside Bob),
  * threshold (non-photon-number-resolving) response: >=1 photon -> click,
  * dark counts: independent Bernoulli(p_dark),
  * optical misalignment: in the matching basis a photon goes to the wrong
    detector with probability e_d; in the wrong basis it goes 50/50,
  * dead time: after a click the detector ignores the next D gates.  In
    "global" mode (default, standard countermeasure to dead-time attacks)
    ALL detectors are disabled together, so Bob knows exactly which gates he
    was blind for and discards them; in "per_detector" mode each detector
    recovers independently,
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
        if params.dead_time_mode not in ("global", "per_detector"):
            raise ValueError("dead_time_mode must be 'global' or 'per_detector'")
        self.global_dead_time = params.dead_time_mode == "global"
        # State carried across batches (dead time / afterpulse memory):
        # one shared state in global mode, one per detector otherwise.
        n_states = 1 if self.global_dead_time else self.n_det
        self._states = [_DetState() for _ in range(n_states)]
        self.blind_gates = 0  # gates during which Bob was (globally) dead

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

        # --- click candidates (photons + dark counts) for every detector ---
        cg, cd, cc = [], [], []
        for d in range(self.n_det):
            photon_gates = hit[counts[:, d] > 0]
            k = rng.binomial(N, p.dark_count_prob) if p.dark_count_prob > 0 else 0
            dark_gates = np.unique(rng.integers(0, N, k)) if k else np.empty(0, np.int64)
            cand = np.union1d(photon_gates, dark_gates).astype(np.int64)
            cg.append(cand)
            cd.append(np.full(len(cand), d, dtype=np.int8))
            cc.append(np.where(np.isin(cand, photon_gates), CAUSE_PHOTON, CAUSE_DARK).astype(np.int8))

        # --- dead time / afterpulsing ---
        if self.global_dead_time:
            all_g, all_d, all_c = self._apply_dynamics(
                self._states[0], np.concatenate(cg), np.concatenate(cd), np.concatenate(cc),
                gate_offset, N)
        else:
            outs = [self._apply_dynamics(self._states[d], cg[d], cd[d], cc[d], gate_offset, N)
                    for d in range(self.n_det)]
            all_g = np.concatenate([o[0] for o in outs])
            all_d = np.concatenate([o[1] for o in outs])
            all_c = np.concatenate([o[2] for o in outs])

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
    def _apply_dynamics(self, st, g, d, c, offset, N):
        """Apply dead time and afterpulsing to a stream of click candidates.

        ``st`` is the recovery state of one detector (per_detector mode) or of
        the whole receiver (global mode).  Sequential by nature, but only
        touches gates that actually click, so the Python loop is sparse.
        """
        p = self.p
        dead = int(p.dead_time_gates)
        pap = float(p.afterpulse_prob)
        if dead <= 0 and pap <= 0 and not st.pending:
            return g, d, c

        rng = self.rng
        p_geo = 1.0 / max(p.afterpulse_mean_delay_gates, 1.0)
        end = offset + N
        order = np.lexsort((d, g))
        cg = (g[order] + offset).tolist()
        cd = d[order].tolist()
        cc = c[order].tolist()
        pending = st.pending  # heap of (gate, detector)
        out_g, out_d, out_c = [], [], []
        i, nc = 0, len(cg)
        while True:
            nxt_c = cg[i] if i < nc else _POS_INF
            nxt_a = pending[0][0] if pending and pending[0][0] < end else _POS_INF
            gate = min(nxt_c, nxt_a)
            if gate == _POS_INF:
                break
            clicks = {}
            while i < nc and cg[i] == gate:
                clicks.setdefault(cd[i], cc[i])
                i += 1
            while pending and pending[0][0] == gate:
                clicks.setdefault(heapq.heappop(pending)[1], CAUSE_AFTERPULSE)
            if gate - st.last <= dead:
                continue  # still recovering from the previous click
            # Accepted click(s): start a new dead-time window.
            if self.global_dead_time and dead > 0:
                self.blind_gates += dead  # trimmed to the run length by the caller
            st.last = gate
            for det, cause in clicks.items():
                out_g.append(gate); out_d.append(det); out_c.append(cause)
                if pap > 0 and rng.random() < pap:
                    heapq.heappush(pending, (gate + dead + int(rng.geometric(p_geo)), det))
        return (np.asarray(out_g, dtype=np.int64) - offset,
                np.asarray(out_d, dtype=np.int8),
                np.asarray(out_c, dtype=np.int8))


class _DetState:
    __slots__ = ("last", "pending")

    def __init__(self):
        self.last = _NEG_INF
        self.pending: list[tuple[int, int]] = []
