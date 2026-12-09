"""Deterministic two-layer temporal-convolution scoring model.

Pure Python (standard library only).

Architecture
------------
Frames carry 6 features: theme, pitch, energy, silence, smile, partial.

Layer 1  full-rate causal-centred conv, kernel 7 (3 left / 3 right), 8 channels
         y1[j][c] = tanh(b1[c] + sum_{k=-3..3} sum_{i=0..5} W1[k][c][i] * g[j+k][i])

Downsampling  2x: z[q] = y1[2q]

Layer 2  half-rate causal-centred conv, kernel 5 (2 left / 2 right), 8 -> 1
         u[t] = tanh(b2 + sum_{k=-2..2} sum_{c=0..7} W2[k][c] * z[t+k][c])

Score of frame f = u[f // 2].

Boundaries (the "whole recording" definition)
--------------------------------------------
Features outside [0, N-1] are zero; layer-2 inputs outside z's range are zero.
A score f therefore needs layer-1 rows up to 2*(f//2)+4, i.e. feature frames
up to 2*(f//2)+7  ->  even f: f+7, odd f: f+6.  That is the right context.
"""

NFEAT = 6
K1, LEFT1, RIGHT1 = 7, 3, 3
DS = 2
C1 = 8
K2, LEFT2, RIGHT2 = 5, 2, 2
LOOKAHEAD_FRAMES = 2 * RIGHT2 + RIGHT1  # 7
ZERO6 = (0.0,) * NFEAT
ZERO8 = (0.0,) * C1


def _hash(a, b):
    """Deterministic pseudo-random value in [-1, 1]."""
    x = ((a * 73856093) ^ (b * 83492791) ^ ((a + b) * 15485863)) & 0xFFFFFFFF
    x = (x ^ (x >> 13)) * 1274126177 & 0xFFFFFFFF
    x = x ^ (x >> 16)
    return (x % 20001) / 10000.0 - 1.0


def _build():
    w1 = [[[_hash(101 + (k + LEFT1) * 131 + c * 23 + i * 7, 11) * 0.12
           for i in range(NFEAT)]
           for c in range(C1)] for k in range(K1)]
    b1 = [_hash(301 + c, 12) * 0.30 for c in range(C1)]
    w2 = [[_hash(501 + (k + LEFT2) * 71 + c * 19, 13)
           for c in range(C1)] for k in range(K2)]
    b2 = _hash(601, 14) * 0.8
    return w1, b1, w2, b2


W1, B1, W2, B2 = _build()


def _tanh(x):
    return __import__("math").tanh(x)


def make_features(i):
    """Built-in recording features of frame i: 6 finite floats.

    Phrase gaps every 60 frames (dip in energy/smile, rise in silence) give
    the scoring head a sensible phrase-boundary structure.
    """
    pos = i % 60
    in_gap = 48 <= pos < 56
    gap = min(1.0, (pos - 48) / 4.0, (56 - pos) / 4.0) if in_gap else 0.0
    theme = _hash(i, 0)
    pitch = 0.35 + 0.30 * _hash(i, 1) - 0.25 * gap
    energy = (0.45
              + 0.18 * _hash(i, 2)
              + 0.16 * _hash(i // 4, 3)
              + 0.10 * _hash(i // 9, 4)
              - 0.30 * gap)
    silence = _hash(i, 5) * 0.25 + 0.7 * gap
    smile = 0.5 + 0.25 * _hash(i // 13, 6) + 0.25 * _hash(i, 7) - 0.3 * gap
    partial = 0.15 + 0.8 * _hash(i // 5, 8)
    return (theme, pitch, energy, silence, smile, partial)


def built_in_recording(n):
    """List of n feature rows."""
    return [list(make_features(i)) for i in range(n)]


# -- single-position primitives (shared by streaming and whole reference) ---
def l1(j, get):
    """Layer-1 row at frame j. get(i) returns a 6-tuple or ZERO6."""
    acc = list(B1)
    for k in range(K1):
        row = get(j + k - LEFT1)
        wk = W1[k]
        for c in range(C1):
            rc = wk[c]
            s = 0.0
            for i in range(NFEAT):
                s += rc[i] * row[i]
            acc[c] += s
    return tuple(_tanh(v) for v in acc)


def l2(t, get):
    """Layer-2 value at downsampled position t. get(q) returns an 8-tuple."""
    acc = B2
    for k in range(K2):
        row = get(t + k - LEFT2)
        wk = W2[k]
        s = 0.0
        for c in range(C1):
            s += wk[c] * row[c]
        acc += s
    return _tanh(acc)


def nz_for(n):
    return (n + DS - 1) // DS


def score_frame(f, u_values):
    """Score of frame f given u values by downsampled index."""
    return u_values[f // DS]


def compute_whole(features, threshold=0.25):
    """Whole-recording reference over a list of N feature rows.

    Missing/None rows are treated as zero features (same as the streamer).
    """
    n = len(features)
    idx = {i: tuple(map(float, features[i]))
           for i in range(n) if features[i] is not None}
    gget = lambda i: idx[i] if 0 <= i < n else ZERO6
    y1 = {j: l1(j, gget) for j in range(n)}
    nz = nz_for(n)
    zget = lambda q: y1[2 * q] if 0 <= q < nz else ZERO8
    u = {t: l2(t, zget) for t in range(nz)}
    scores = [u[f // DS] for f in range(n)]
    cands = [f for f, s in enumerate(scores) if s >= threshold]
    return {
        "frames": n,
        "scores": scores,
        "candidates": cands,
        "layer1_computed": n,
        "layer2_computed": nz,
        "status": "ok",
    }
