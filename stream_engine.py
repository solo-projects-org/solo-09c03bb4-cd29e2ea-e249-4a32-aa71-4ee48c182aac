"""Streaming engine for the two-layer temporal-conv scorer.

Semantics
---------
The recording has a fixed total length ``L``.  ``eof`` is the total end; it
may be declared up front (e.g. from a fragment's ``total``) or learned when
the final piece is sent / ``finish()`` is called.

A frame ``f`` is *final* when ``f < next_expected`` (its feature is committed)
or ``f >= eof`` (it cannot exist and is zero padding).  Then:

    layer-1 row j computable  <=>  j < eof  and  feature j+RIGHT1 is final
    layer-2 value t computable <=>  layer-1 row 2t+2*RIGHT2 is
    score(f) = u[f//2]         <=>  u[f//2] exists
                                    and f < next_expected

Scores are emitted strictly in frame order, as soon as computable.  So the
piece that delivers the last needed look-ahead frame reports that frame and
its score in the same reply.  Until the total end is known, the trailing
frames whose right context lies past the last delivered frame stay pending;
``finish()`` declares the end and they are emitted (the recording tail).

The valid range follows from the total length, so the result is identical to
``compute_whole(features[:eof])`` for any segmentation.  One consequence:
the streamer never holds more than a small constant number of feature frames
(bound is independent of L).

A piece is rejected *in full* (state untouched) when it contains a
non-finite/malformed feature value, does not start at ``next_expected``, or
would extend past ``L``.  A corrected piece resent at the same position
resumes normally; previously emitted scores and cut candidates stay valid.
"""

import math

from model import (
    NFEAT, DS, RIGHT1, RIGHT2, LEFT1, LEFT2, K1, C1,
    l1, l2, nz_for, ZERO6, ZERO8,
)

LOOKAHEAD_FRAMES = 2 * RIGHT2 + RIGHT1   # 7
TRUE_EOF = 10 ** 18
_ABSENT = object()

# Bound on retained feature frames, independent of L.
# Layer 2 lags layer 1 by up to 2*RIGHT2 rows; a layer-1 row may wait for
# RIGHT1 future feature frames; layer 1 retains K1-1 already-read inputs
# while the next rows are queued.  Peak <= K1 + 2*RIGHT2 + RIGHT2 + RIGHT1.
PENDING_FEATURE_BOUND = K1 + 2 * RIGHT2 + RIGHT2 + RIGHT1   # 14


def _finite(v):
    return (not isinstance(v, bool)) and isinstance(v, (int, float)) \
        and math.isfinite(float(v))


def bad_rows(rows):
    """Indices of rows that do not carry NFEAT finite numbers."""
    out = []
    for i, r in enumerate(rows):
        try:
            vals = list(r)
        except TypeError:
            out.append(i)
            continue
        if len(vals) != NFEAT:
            out.append(i)
            continue
        for v in vals:
            if not _finite(v):
                out.append(i)
                break
    return out


class Engine:
    def __init__(self, L, threshold=0.25, eof=None):
        if int(L) < 0:
            raise ValueError("L must be >= 0")
        self.L = int(L)
        self.threshold = float(threshold)
        self.eof = TRUE_EOF if eof is None else min(int(eof), self.L)
        self.nz = nz_for(self.L)

        self.nxt = 0            # next expected feature frame
        self.feat = {}          # feature rows still needed by layer 1
        self.l1_next = 0
        self.z = {}             # layer-1 rows at even frames, needed by layer 2
        self.l2_next = 0
        self.u = {}             # layer-2 values not yet consumed by scores
        self.score_next = 0

        self.emitted = {}       # frame -> score (final, reported)
        self.candidates = []    # ordered
        self.cand_set = set()
        self.counts = {"l1": 0, "l2": 0}
        self.peak_feat = 0
        self.finished = False
        self.pieces = []

    # -- boundary predicates --------------------------------------------
    def _final(self, f):
        return f < self.nxt or f >= self.eof

    def _l1_ready(self, j):
        return j < self.eof and self._final(j + RIGHT1)

    def _l2_ready(self, t):
        if t < 0 or t >= self.nz:
            return False
        # last layer-1 row actually read; inputs outside [0, nz) are padding,
        # but a row inside [0, nz) must be committed or past the total end
        q = min(t + RIGHT2, self.nz - 1)
        return self._l1_ready(2 * q)

    def _score_ready(self, f):
        return f < self.nxt and (f // DS) in self.u

    # -- accessors -------------------------------------------------------
    def _fget(self, i):
        if i < 0 or i >= self.nxt:
            return ZERO6
        return self.feat.get(i, ZERO6)

    def _zget(self, q):
        if q < 0 or q >= self.nz:
            return ZERO8
        return self.z[q]      # guaranteed present when _l2_ready(t) holds

    # -- drain -----------------------------------------------------------
    def _emit_ready_scores(self, out):
        f = self.score_next
        while self._score_ready(f):
            v = self.u[f // DS]
            cand = v >= self.threshold
            self.emitted[f] = v
            out.append({"frame": f, "score": v, "candidate": cand})
            if cand:
                self.candidates.append(f)
                self.cand_set.add(f)
            self.score_next = f + 1
            f += 1
        if self.u:
            keep = self.score_next // DS
            for q in [qq for qq in self.u if qq < keep]:
                del self.u[q]
        # emitted u values may be dropped once fully consumed

    def drain(self):
        out = []
        progress = True
        while progress:
            progress = False
            j = self.l1_next
            while self._l1_ready(j):
                row = l1(j, self._fget)
                self.counts["l1"] += 1
                if j % DS == 0:
                    self.z[j // DS] = row
                self.l1_next = j + 1
                if self.feat:
                    keep = j - LEFT1 + 1
                    for i in [ii for ii in self.feat if ii < keep]:
                        del self.feat[i]
                j += 1
                progress = True
            t = self.l2_next
            while self._l2_ready(t):
                self.u[t] = l2(t, self._zget)
                self.counts["l2"] += 1
                self.l2_next = t + 1
                if self.z:
                    keep = t - LEFT2 + 1
                    for q in [qq for qq in self.z if qq < keep]:
                        del self.z[q]
                t += 1
                progress = True
            before = len(out)
            self._emit_ready_scores(out)
            progress = progress or len(out) > before
        return out

    # -- API --------------------------------------------------------------
    def send(self, start, rows, ntotal=_ABSENT, eof=_ABSENT):
        """Send one piece.  On rejection the engine state is unchanged."""
        rows = list(rows)
        res = {"ok": False, "start": start, "frames": len(rows),
               "scores": [], "error": None, "next_expected": self.nxt}
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            res["error"] = "start must be a non-negative integer"
            return res
        if ntotal is not _ABSENT and ntotal is not None and int(ntotal) != self.L:
            res["error"] = (f"fragment announces total {ntotal}, but this "
                            f"recording has L={self.L}")
            return res
        if eof is not _ABSENT and eof is not None:
            e2 = min(int(eof), self.L)
            if e2 < self.eof:
                res["error"] = (f"eof {eof} conflicts with known total end "
                                f"{self.eof}")
                return res
        bad = bad_rows(rows)
        if bad:
            res["error"] = ("non-finite/malformed feature values in rows "
                            + ",".join(str(start + b) for b in bad[:6])
                            + (" ..." if len(bad) > 6 else "")
                            + f"; whole fragment rejected - resend at {self.nxt}")
            res["bad_rows"] = [start + b for b in bad]
            return res
        if self.finished:
            res["error"] = "recording already ended; pieces rejected"
            return res
        if start != self.nxt:
            res["error"] = (f"fragment starts at {start}, expected {self.nxt}; "
                            f"whole fragment rejected - resend at {self.nxt}")
            return res
        if start + len(rows) > self.L:
            res["error"] = (f"fragment {start}+{len(rows)} extends past "
                            f"recording end L={self.L}; rejected")
            return res

        # commit atomically
        if eof is not _ABSENT and eof is not None:
            self.eof = min(int(eof), self.L)
        for off, r in enumerate(rows):
            self.feat[start + off] = tuple(float(v) for v in r)
        self.nxt += len(rows)
        before = len(self.emitted)
        res["ok"] = True
        res["scores"] = self.drain()
        # retained feature frames after draining; this is the pending buffer
        self.peak_feat = max(self.peak_feat, len(self.feat))
        res["next_expected"] = self.nxt
        report = {"start": start, "frames": len(rows),
                  "reported_lo": before, "reported_hi": len(self.emitted)}
        self.pieces.append(report)
        res["reported_lo"] = before
        res["reported_hi"] = len(self.emitted)
        return res

    def finish(self, end=_ABSENT):
        """Declare the total end and emit the tail.  Idempotent."""
        if end is not _ABSENT and end is not None:
            e = min(int(end), self.L)
            if e < self.eof:
                raise ValueError(f"end {end} conflicts with known end {self.eof}")
            self.eof = e
        if self.eof >= TRUE_EOF:
            self.eof = self.nxt
        self.finished = True
        return {"end": self.eof, "scores": self.drain(),
                "candidates": list(self.candidates)}

    # -- reporting ---------------------------------------------------------
    def state(self):
        return {
            "L": self.L,
            "eof": None if self.eof >= TRUE_EOF else self.eof,
            "threshold": self.threshold,
            "next_expected": self.nxt,
            "reported_frames": len(self.emitted),
            "candidates": sorted(self.cand_set),
            "candidate_count": len(self.cand_set),
            "stored_feature_frames": len(self.feat),
            "stored_feature_peak": self.peak_feat,
            "stored_feature_bound": PENDING_FEATURE_BOUND,
            "stored_y1_rows": len(self.z),
            "stored_y2_rows": len(self.u),
            "pending_feature_frames": sorted(self.feat.keys()),
            "layer1_computed": self.counts["l1"],
            "layer2_computed": self.counts["l2"],
            "layer2_total": self.nz,
            "lookahead_frames": LOOKAHEAD_FRAMES,
            "finished": self.finished,
        }

    def piece_reports(self):
        return [dict(p) for p in self.pieces]
