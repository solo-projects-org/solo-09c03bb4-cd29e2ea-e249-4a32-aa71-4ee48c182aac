"""Sparse, annotation-driven scoring and exact analytic gradients.

The web workstation only needs scores for the *annotated* frames, so layer 1
is evaluated only on the output rows that can reach those scores through the
2x downsampling and the layer-2 kernel.  This keeps the reported
``layer1_computed`` independent of frames that sit in gaps far from any
annotation context: inserting unannotated frames between two distant
annotation regions (with the annotations shifted with their context) does not
change the set of layer-1 rows that have to be computed.

Frame/column conventions are identical to ``model.py``:

* feature frames are indexed ``0..N-1`` in row order, the six columns are
  theme, pitch, energy, silence, smile, partial;
* features outside the recording are zero padding;
* score of frame ``f`` is ``u[f // 2]``.

The loss is the mean squared error over the annotated frames::

    MSE = (1 / m) * sum_{f in A} (score(f) - label(f))^2,  label in {0, 1}

and the returned gradients are ``d MSE / d g[i][j]`` for every raw feature
value ``g[i][j]`` (only coordinates inside an annotation receptive context
can be nonzero).
"""

import math
import re

from model import (
    W1, B1, W2, B2,
    NFEAT, K1, LEFT1, RIGHT1,
    K2, LEFT2, RIGHT2,
    C1, DS, nz_for,
)

COLUMN_NAMES = ("theme", "pitch", "energy", "silence", "smile", "partial")

# Matches an integer token or an inclusive range "a-b" / "a–b".
_TOKEN_SPLIT_RE = re.compile(r"[\s,;，、|]+")
_INT_RE = re.compile(r"^[+-]?\d+$")
_RANGE_RE = re.compile(r"^([+-]?\d+)\s*[-–~]\s*([+-]?\d+)$")
MAX_RANGE_SPAN = 200_000


class AnalysisError(Exception):
    """User-facing validation/computation error."""

    def __init__(self, message, *, status=400, details=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.details = details or {}


# ---------------------------------------------------------------------------
# Input parsing / validation
# ---------------------------------------------------------------------------

def as_frame_number(value, where="frame"):
    """Coerce a JSON/form value to a non-negative-ish int frame index."""
    if isinstance(value, bool):
        raise AnalysisError(f"{where} 不能是布尔值")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        raise AnalysisError(f"{where} 不是整数帧号: {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if _INT_RE.match(text):
            return int(text)
        raise AnalysisError(f"{where} 不是整数帧号: {value!r}")
    raise AnalysisError(f"{where} 帧号类型无法识别: {type(value).__name__}")


def as_label(value, where="label"):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        lab = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        lab = int(value)
    elif isinstance(value, str) and _INT_RE.match(value.strip()):
        lab = int(value.strip())
    else:
        raise AnalysisError(f"{where} 必须是 0（非切句）或 1（切句）: {value!r}")
    if lab not in (0, 1):
        raise AnalysisError(f"{where} 只能是 0 或 1，收到 {lab}")
    return lab


def parse_frame_text(text):
    """Parse a free-text frame list (comma/space/Chinese-comma separated).

    Returns a list of ints (ranges ``a-b`` are expanded).  Malformed tokens
    raise AnalysisError naming the token.
    """
    if text is None:
        return []
    if not isinstance(text, str):
        raise AnalysisError("帧号文本必须是字符串")
    frames = []
    for raw in _TOKEN_SPLIT_RE.split(text.strip()):
        token = raw.strip()
        if not token:
            continue
        m = _RANGE_RE.match(token)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a > b:
                a, b = b, a
            if b - a + 1 > MAX_RANGE_SPAN:
                raise AnalysisError(f"帧号范围 {token} 过大（超过 {MAX_RANGE_SPAN} 帧）")
            frames.extend(range(a, b + 1))
        elif _INT_RE.match(token):
            frames.append(int(token))
        else:
            raise AnalysisError(f"无法识别的帧号 token: {token!r}")
    return frames


def _frame_list(value, label, where):
    if isinstance(value, str):
        return [(f, label) for f in parse_frame_text(value)]
    if isinstance(value, (list, tuple)):
        out = []
        for idx, item in enumerate(value):
            if isinstance(item, str):
                for f in parse_frame_text(item):
                    out.append((f, label))
            else:
                out.append((as_frame_number(item, where=f"{where}[{idx}]"), label))
        return out
    raise AnalysisError(f"{where} 必须是帧号数组或文本")


def annotation_entries_from_body(body):
    """Extract ``(frame, label)`` entries from any accepted request shape."""
    if not isinstance(body, dict):
        raise AnalysisError("请求体必须是 JSON 对象")
    entries = []

    anns = body.get("annotations")
    if anns is not None:
        if not isinstance(anns, list):
            raise AnalysisError("annotations 必须是数组")
        for idx, item in enumerate(anns):
            where = f"annotations[{idx}]"
            if isinstance(item, dict):
                if "frame" not in item:
                    raise AnalysisError(f"{where} 缺少 frame 字段")
                frame = as_frame_number(item["frame"], where=f"{where}.frame")
                if "label" in item:
                    label = as_label(item["label"], where=f"{where}.label")
                elif "y" in item:
                    label = as_label(item["y"], where=f"{where}.y")
                elif "cut" in item:
                    cut = item["cut"]
                    if isinstance(cut, bool):
                        label = 1 if cut else 0
                    else:
                        label = as_label(cut, where=f"{where}.cut")
                else:
                    raise AnalysisError(f"{where} 缺少 label 字段（切句=1，非切句=0）")
                entries.append((frame, label))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                entries.append((
                    as_frame_number(item[0], where=f"{where}[0]"),
                    as_label(item[1], where=f"{where}[1]"),
                ))
            else:
                raise AnalysisError(
                    f"{where} 格式无法识别；应为 {{\"frame\": 帧号, \"label\": 0|1}} "
                    "或 [帧号, 标签]")

    for key in ("cut_frames", "cut", "positive_frames", "positive", "pos",
                "cut_text"):
        if body.get(key) is not None:
            entries.extend(_frame_list(body[key], 1, key))
    for key in ("noncut_frames", "noncut", "negative_frames", "negative",
                "neg", "noncut_text"):
        if body.get(key) is not None:
            entries.extend(_frame_list(body[key], 0, key))

    groups = body.get("groups")
    if isinstance(groups, dict):
        for gk, vals in groups.items():
            gs = str(gk).strip().lower()
            if gs in ("1", "cut", "cuts", "positive", "pos", "yes", "true",
                      "切句", "切句帧", "正样本"):
                label = 1
            elif gs in ("0", "noncut", "non_cut", "negative", "neg", "no",
                        "false", "非切句", "非切句帧", "负样本"):
                label = 0
            else:
                try:
                    label = as_label(gs, where="groups 键")
                except AnalysisError:
                    raise AnalysisError(
                        f"groups 的键 {gk!r} 无法识别；请使用 'cut'/'noncut' 或 '1'/'0'")
            entries.extend(_frame_list(vals, label, f"groups[{gk!r}]"))

    return entries


def build_annotation_map(entries, n):
    """Validate against N and collapse to {frame: label}.

    Duplicates (same frame listed twice, or once per label) and out-of-range
    frames are reported together; the caller keeps its previous successful
    result on the client because this raises before any result is produced.
    """
    label_of = {}
    duplicate_frames = []
    out_of_range_frames = []
    for frame, label in entries:
        if frame < 0 or frame >= n:
            if frame not in out_of_range_frames:
                out_of_range_frames.append(frame)
            continue
        if frame in label_of:
            if frame not in duplicate_frames:
                duplicate_frames.append(frame)
        else:
            label_of[frame] = label

    duplicate_frames.sort()
    out_of_range_frames.sort()
    if duplicate_frames or out_of_range_frames:
        parts = []
        details = {"n": n,
                   "duplicate_frames": duplicate_frames,
                   "out_of_range_frames": out_of_range_frames}
        if duplicate_frames:
            parts.append("重复标注帧号：" + ", ".join(str(f) for f in duplicate_frames))
        if out_of_range_frames:
            parts.append(
                "越界标注帧号：" + ", ".join(str(f) for f in out_of_range_frames)
                + f"（载入录音共 {n} 帧，合法帧号为 0..{n - 1}）")
        raise AnalysisError("；".join(parts), details=details)
    if not label_of:
        raise AnalysisError("没有有效标注帧：请至少填写一个切句（1）或非切句（0）帧号",
                            details={"n": n})
    return label_of


def validate_features(features):
    """Validate a JSON feature matrix; return list[list[float]]."""
    if not isinstance(features, list) or not features:
        raise AnalysisError("特征数据为空：请先在网页载入六列录音特征")
    rows = []
    for i, row in enumerate(features):
        if isinstance(row, str) or not isinstance(row, (list, tuple)):
            raise AnalysisError(f"第 {i} 行特征必须是包含 {NFEAT} 个数值的数组")
        if len(row) != NFEAT:
            raise AnalysisError(
                f"第 {i} 行有 {len(row)} 列，录音特征必须恰好为 {NFEAT} 列")
        vals = []
        for j, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise AnalysisError(f"第 {i} 行第 {j + 1} 列不是数值: {v!r}")
            fv = float(v)
            if not math.isfinite(fv):
                raise AnalysisError(f"第 {i} 行第 {j + 1} 列不是有限数值（NaN/Inf）")
            vals.append(fv)
        rows.append(vals)
    return rows


def parse_feature_csv(text):
    """Parse CSV/TSV/TXT with exactly six numeric columns per data row.

    A leading header row (six non-numeric cells) is tolerated.  Raises
    AnalysisError with the offending line number otherwise.
    """
    if text is None or not isinstance(text, str) or not text.strip():
        raise AnalysisError("特征文件内容为空")
    rows = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if re.search(r"[,;\t]", line):
            tokens = [t.strip().strip('"').strip("'")
                      for t in re.split(r"[,;\t]+", line)]
        else:
            tokens = line.split()
        tokens = [t for t in tokens if t != ""]
        if len(tokens) != NFEAT:
            raise AnalysisError(
                f"特征文件第 {lineno} 行有 {len(tokens)} 列，需要恰好 {NFEAT} 列")
        vals = []
        numeric = True
        for tok in tokens:
            try:
                v = float(tok)
            except ValueError:
                numeric = False
                break
            if not math.isfinite(v):
                numeric = False
                break
            vals.append(v)
        if not numeric:
            # Tolerate a single header row such as theme,pitch,...
            if lineno <= 3 and all(not _looks_numeric(t) for t in tokens):
                continue
            raise AnalysisError(
                f"特征文件第 {lineno} 行含有非数值内容: {', '.join(tokens)!r}")
        rows.append(vals)
    if not rows:
        raise AnalysisError("特征文件中没有解析到任何六列数值行")
    return rows


def _looks_numeric(tok):
    try:
        return math.isfinite(float(tok))
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Sparse forward + analytic backward
# ---------------------------------------------------------------------------

def _l1_forward(j, features):
    """Mirror of model.l1 for one layer-1 row; returns (pre-act, post-tanh).

    Operation order is kept identical to model.l1 so scores are bit-for-bit
    the same as model.compute_whole on the shared nodes.
    """
    n = len(features)
    acc = list(B1)
    for k in range(K1):
        fi = j + k - LEFT1
        row = features[fi] if 0 <= fi < n else None
        wk = W1[k]
        for c in range(C1):
            rc = wk[c]
            s = 0.0
            if row is not None:
                for i in range(NFEAT):
                    s += rc[i] * row[i]
            acc[c] += s
    return acc, tuple(math.tanh(v) for v in acc)


def run_analysis(features, label_of, threshold=0.25):
    """Score annotated frames and differentiate the annotated MSE.

    ``features`` is the validated N x 6 matrix; ``label_of`` maps frame -> 0/1.
    Returns a JSON-ready result dict.
    """
    features = validate_features(features)
    n = len(features)
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise AnalysisError("threshold 必须是有限数值")

    frames = sorted(label_of)          # canonical order -> order-independent
    m = len(frames)
    nz = nz_for(n)

    # Layer-2 nodes actually consumed by annotated scores.
    t_set = sorted({f // DS for f in frames})

    # Layer-1 *output* rows needed: u[t] reads z[t-2..t+2] = y1[2q].
    j_set = set()
    for t in t_set:
        q_lo = max(0, t - LEFT2)
        q_hi = min(nz - 1, t + RIGHT2)
        for q in range(q_lo, q_hi + 1):
            j_set.add(2 * q)
    js = sorted(j_set)

    # -- forward -----------------------------------------------------------
    h1 = {}
    y1 = {}
    for j in js:
        pre, post = _l1_forward(j, features)
        h1[j] = pre
        y1[j] = post

    u = {}
    for t in t_set:
        acc = B2
        for k in range(K2):
            q = t + k - LEFT2
            if 0 <= q < nz:
                row = y1[2 * q]
                wk = W2[k]
                s = 0.0
                for c in range(C1):
                    s += wk[c] * row[c]
                acc += s
            # q outside [0, nz): model.l2 receives ZERO8 -> adds zero
        u[t] = math.tanh(acc)

    # -- loss and upstream gradient at u ----------------------------------
    annotations = []
    grad_u = {t: 0.0 for t in t_set}
    se_sum = 0.0
    n_cut = n_noncut = 0
    for f in frames:
        label = int(label_of[f])
        if label == 1:
            n_cut += 1
        else:
            n_noncut += 1
        t = f // DS
        score = u[t]
        err = score - float(label)
        se_sum += err * err
        grad_u[t] += (2.0 / m) * err
        annotations.append({
            "frame": f,
            "label": label,
            "label_name": "切句" if label == 1 else "非切句",
            "score": score,
            "residual": err,
            "candidate": score >= threshold,
        })
    mse = se_sum / m

    # -- backward layer 2 -> gradient of y1 (even rows) -------------------
    grad_y1 = {j: [0.0] * C1 for j in js}
    for t in t_set:
        da = grad_u[t] * (1.0 - u[t] * u[t])
        for k in range(K2):
            q = t + k - LEFT2
            if 0 <= q < nz:
                j = 2 * q
                wk = W2[k]
                gy = grad_y1[j]
                for c in range(C1):
                    gy[c] += da * wk[c]

    # -- backward layer 1 -> gradient of raw feature values ----------------
    grad = [[0.0] * NFEAT for _ in range(n)]
    touched = set()
    for j in js:
        y = y1[j]
        gy = grad_y1[j]
        dh = [gy[c] * (1.0 - y[c] * y[c]) for c in range(C1)]
        for k in range(K1):
            fi = j + k - LEFT1
            if not (0 <= fi < n):
                continue  # zero padding outside the recording is not a feature
            touched.add(fi)
            wk = W1[k]
            for c in range(C1):
                dhc = dh[c]
                wkc = wk[c]
                for i in range(NFEAT):
                    grad[fi][i] += dhc * wkc[i]

    # -- rank nonzero coordinates: |d| desc, frame asc, column asc ----------
    items = []
    for fi in range(n):
        row_g = grad[fi]
        for ci in range(NFEAT):
            d = row_g[ci]
            if d != 0.0:
                items.append((fi, ci, d))
    items.sort(key=lambda p: (-abs(p[2]), p[0], p[1]))
    top = items[:10]
    top_derivatives = [
        {
            "rank": r + 1,
            "frame": fi,
            "column": ci,
            "column_name": COLUMN_NAMES[ci],
            "derivative": d,
            "abs_derivative": abs(d),
            "signed_derivative": ("+" if d >= 0 else "") + repr(d),
        }
        for r, (fi, ci, d) in enumerate(top)
    ]

    key = "|".join(f"{fi},{ci},{d!r}" for fi, ci, d in top)

    return {
        "ok": True,
        "n": n,
        "nfeat": NFEAT,
        "columns": list(COLUMN_NAMES),
        "annotation_count": m,
        "cut_count": n_cut,
        "noncut_count": n_noncut,
        "threshold": threshold,
        "mse": mse,
        "layer1_computed": len(js),
        "layer2_computed": len(t_set),
        "layer1_rows": js,
        "layer2_rows": t_set,
        "feature_frames_touched": len(touched),
        "nonzero_derivative_count": len(items),
        "top_derivatives": top_derivatives,
        "annotations": annotations,
        "determinism_key": key,
    }


def analyze_body(body):
    """Full request pipeline for a parsed request body."""
    if not isinstance(body, dict):
        raise AnalysisError("请求体必须是 JSON 对象")

    if body.get("features") is not None:
        features = validate_features(body["features"])
    elif body.get("csv") is not None:
        features = parse_feature_csv(body["csv"])
    elif body.get("features_csv") is not None:
        features = parse_feature_csv(body["features_csv"])
    else:
        raise AnalysisError("缺少六列特征数据：请提交 features 数组或 csv 文本")

    entries = annotation_entries_from_body(body)
    label_of = build_annotation_map(entries, len(features))

    threshold = body.get("threshold", 0.25)
    if threshold is None:
        threshold = 0.25
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        raise AnalysisError(f"threshold 必须是数值，收到 {threshold!r}")

    return run_analysis(features, label_of, threshold=threshold)
