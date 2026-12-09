/* 字幕切句特征复查台 — frontend logic (no dependencies). */
(function () {
  "use strict";

  const COLUMNS = ["theme", "pitch", "energy", "silence", "smile", "partial"];
  const DEMO_CUT = [52, 112, 172, 232, 292, 352, 412, 472, 532, 592, 652, 712];
  const DEMO_NONCUT = [10, 27, 66, 88, 126, 148, 186, 208, 246, 268,
    306, 328, 366, 388, 426, 448, 486, 508, 546, 568, 606, 628, 666, 688];

  const state = {
    features: null,
    source: "",
    lastResult: null,      // most recent successful result
    lastSignature: null,   // top10 key of last success
    busy: false,
  };

  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ parsing
  function parseFrameText(text) {
    const frames = [];
    const bad = [];
    const tokens = String(text || "").split(/[\s,;，、|]+/).filter(Boolean);
    for (const tok of tokens) {
      const range = tok.match(/^([+-]?\d+)\s*[-–~]\s*([+-]?\d+)$/);
      if (range) {
        let a = parseInt(range[1], 10);
        let b = parseInt(range[2], 10);
        if (a > b) { const t = a; a = b; b = t; }
        if (b - a + 1 > 200000) { bad.push(tok); continue; }
        for (let f = a; f <= b; f++) frames.push(f);
      } else if (/^[+-]?\d+$/.test(tok)) {
        frames.push(parseInt(tok, 10));
      } else {
        bad.push(tok);
      }
    }
    return { frames, bad };
  }

  function parseFeatureCsv(text) {
    const rows = [];
    const lines = String(text).split(/\r?\n/);
    lines.forEach((rawLine, idx) => {
      const line = rawLine.trim();
      if (!line) return;
      const lineno = idx + 1;
      let tokens;
      if (/[,;\t]/.test(line)) {
        tokens = line.split(/[,;\t]+/).map((t) => t.trim().replace(/^["']|["']$/g, ""));
      } else {
        tokens = line.split(/\s+/);
      }
      tokens = tokens.filter((t) => t !== "");
      if (tokens.length !== 6) {
        throw new Error(`特征文件第 ${lineno} 行有 ${tokens.length} 列，需要恰好 6 列`);
      }
      const vals = [];
      let allNonNumeric = true;
      for (const tok of tokens) {
        const v = Number(tok);
        if (Number.isFinite(v)) { allNonNumeric = false; vals.push(v); }
        else { vals.push(NaN); }
      }
      if (vals.some((v) => !Number.isFinite(v))) {
        if (lineno <= 3 && allNonNumeric) return; // header row
        throw new Error(`特征文件第 ${lineno} 行含非数值内容: ${tokens.join(", ")}`);
      }
      rows.push(vals);
    });
    if (!rows.length) throw new Error("特征文件中没有解析到任何六列数值行");
    return rows;
  }

  // ------------------------------------------------------------------ rendering
  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  function fmtDeriv(d) {
    const sign = d > 0 ? "+" : d < 0 ? "−" : "";
    const a = Math.abs(d);
    let body;
    if (a !== 0 && (a < 1e-4 || a >= 1e5)) body = a.toExponential(6);
    else body = a.toFixed(8);
    return sign + body.replace("-", "−");
  }

  function fmtNum(d, digits) {
    return Number(d).toFixed(digits == null ? 6 : digits);
  }

  function setFeatureStatus(n, source) {
    const el = $("feature-status");
    el.dataset.state = "loaded";
    el.innerHTML = `已载入 <b>${n}</b> 帧 × <b>6</b> 列特征（来源：${esc(source)}）。`
      + `帧号即行号，合法范围 <b>0 … ${n - 1}</b>；列顺序为 `
      + COLUMNS.map((c, i) => `<code>${i}:${c}</code>`).join(" ");
  }

  function renderPreview(features) {
    const wrap = $("preview-wrap");
    const table = $("feature-preview");
    const head = "<thead><tr><th>帧号</th>" + COLUMNS.map((c) => `<th>${c}</th>`).join("") + "</tr></thead>";
    const shown = features.slice(0, 6);
    const body = "<tbody>" + shown.map((row, i) =>
      `<tr><td class="row-idx">${i}</td>` +
      row.map((v) => `<td>${fmtNum(v, 4)}</td>`).join("") + "</tr>").join("") +
      "</tbody>";
    table.innerHTML = head + body;
    wrap.hidden = false;
  }

  function updateCounts() {
    const c = parseFrameText($("cut-input").value);
    const n = parseFrameText($("noncut-input").value);
    $("cut-count").textContent = `${c.frames.length} 帧${c.bad.length ? ` · ${c.bad.length} 个无法识别` : ""}`;
    $("noncut-count").textContent = `${n.frames.length} 帧${n.bad.length ? ` · ${n.bad.length} 个无法识别` : ""}`;
  }

  function showError(err) {
    const banner = $("error-banner");
    $("error-message").textContent = err.message || String(err);
    const framesBox = $("error-frames");
    framesBox.innerHTML = "";
    const frames = [];
    if (err.details) {
      (err.details.duplicate_frames || []).forEach((f) => frames.push({ f, kind: "重复" }));
      (err.details.out_of_range_frames || []).forEach((f) => frames.push({ f, kind: "越界" }));
    }
    frames.forEach(({ f, kind }) => {
      const chip = document.createElement("span");
      chip.className = "frame-chip";
      chip.textContent = `${kind}帧号 ${f}`;
      framesBox.appendChild(chip);
    });
    banner.hidden = false;
    $("ok-banner").hidden = true;
  }

  function clearError() {
    $("error-banner").hidden = true;
    $("error-message").textContent = "";
    $("error-frames").innerHTML = "";
  }

  function renderResult(r) {
    clearError();

    $("stat-l1").textContent = String(r.layer1_computed);
    $("stat-l1-sub").textContent = `实际计算 ${r.layer1_computed} 个层 1 输出帧；触及 ${r.feature_frames_touched} 个原始特征帧`;
    $("stat-ann").textContent = String(r.annotation_count);
    $("stat-label-mix").textContent = `切句 ${r.cut_count} / 非切句 ${r.noncut_count}`;
    $("stat-mse").textContent = fmtNum(r.mse, 6);
    $("stat-mse").title = String(r.mse);
    $("stat-l2").textContent = String(r.layer2_computed);
    $("stat-grad-n").textContent = `非零导数坐标 ${r.nonzero_derivative_count} / ${r.n * 6}`;

    // Top-10 table
    const tbody = $("top-table").querySelector("tbody");
    const maxAbs = Math.max(...r.top_derivatives.map((t) => t.abs_derivative), 1e-300);
    tbody.innerHTML = r.top_derivatives.map((t) => {
      const pct = Math.max(2, (t.abs_derivative / maxAbs) * 100);
      const cls = t.derivative >= 0 ? "pos" : "neg";
      const rankCls = t.rank <= 3 ? "rank-badge top3" : "rank-badge";
      return `<tr>
        <td><span class="${rankCls}">${t.rank}</span></td>
        <td class="num"><b>${t.frame}</b></td>
        <td><span class="col-badge">${t.column}</span></td>
        <td>${esc(t.column_name)}</td>
        <td class="num deriv ${cls}" title="raw derivative: ${t.derivative}">${fmtDeriv(t.derivative)}</td>
        <td class="num">${t.abs_derivative.toExponential(6)}</td>
        <td class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(2)}%"></div></div></td>
      </tr>`;
    }).join("");

    // Annotation scores table
    const annTbody = $("ann-table").querySelector("tbody");
    annTbody.innerHTML = r.annotations.map((a) => `<tr>
      <td class="num"><b>${a.frame}</b></td>
      <td>${a.label_name}</td>
      <td class="num">${a.label}</td>
      <td class="num">${fmtNum(a.score, 6)}</td>
      <td class="num">${fmtNum(a.residual, 6)}</td>
      <td>${a.candidate ? '<span class="cand-yes">是（≥' + esc(r.threshold) + '）</span>' : '<span class="cand-no">否</span>'}</td>
    </tr>`).join("");
    $("ann-details-count").textContent = String(r.annotations.length);
    $("ann-details").hidden = false;

    const now = new Date();
    const hhmmss = now.toLocaleTimeString("zh-CN", { hour12: false });
    $("last-success").textContent =
      `上次成功结果：${hhmmss} · 录音 ${r.n} 帧 × 6 列 · 标注 ${r.annotation_count} 帧 · `
      + `第一层实际计算 ${r.layer1_computed} 帧 · MSE ${fmtNum(r.mse, 6)}`;
  }

  function compareWithPrevious(prev, cur) {
    const box = $("consistency-box");
    const txt = $("consistency-text");
    if (!prev) { box.hidden = true; return; }
    const prevTop = prev.top_derivatives;
    const curTop = cur.top_derivatives;
    const sameOrder = prevTop.length === curTop.length &&
      prevTop.every((t, i) => t.frame === curTop[i].frame && t.column === curTop[i].column);
    let maxDiff = 0;
    const prevMap = new Map(prevTop.map((t) => [`${t.frame}:${t.column}`, t.derivative]));
    for (const t of curTop) {
      const p = prevMap.get(`${t.frame}:${t.column}`);
      if (p != null) maxDiff = Math.max(maxDiff, Math.abs(p - t.derivative));
    }
    box.hidden = false;
    if (sameOrder && maxDiff <= 1e-6) {
      box.classList.remove("bad");
      txt.textContent = `一致确认：打乱后重新分组提交与整批提交的 Top 10 名单与顺序完全相同，`
        + `导数最大绝对差 = ${maxDiff.toExponential(3)}（要求 ≤ 1e-6）。`;
    } else {
      box.classList.add("bad");
      txt.textContent = `结果差异：两次结果名单顺序一致=${sameOrder}，导数最大绝对差=${maxDiff.toExponential(6)}`;
    }
  }

  // ------------------------------------------------------------------ API
  async function postAnalyze(payload) {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let data = null;
    try { data = await resp.json(); } catch (e) { /* non-json */ }
    if (!resp.ok || !data || data.ok === false) {
      const err = new Error((data && data.error) || `服务返回 HTTP ${resp.status}`);
      err.details = data || {};
      throw err;
    }
    return data;
  }

  function collectPayload() {
    if (!state.features) {
      const err = new Error("尚未载入六列录音特征，请先选择文件、粘贴内容或载入内置示范录音。");
      err.details = {};
      throw err;
    }
    const cut = parseFrameText($("cut-input").value);
    const noncut = parseFrameText($("noncut-input").value);
    if (cut.bad.length || noncut.bad.length) {
      const bad = [...cut.bad, ...noncut.bad];
      const err = new Error("标注帧号中存在无法识别的内容：" + bad.join("、"));
      err.details = {};
      throw err;
    }
    return {
      features: state.features,
      cut_frames: cut.frames,
      noncut_frames: noncut.frames,
    };
  }

  async function doSubmit(opts) {
    opts = opts || {};
    if (state.busy) return;
    let payload;
    try {
      payload = collectPayload();
    } catch (e) {
      showError(e);
      return; // keep last successful results on screen
    }

    const btn = $("submit-btn");
    const shuffleBtn = $("shuffle-btn");
    state.busy = true;
    btn.disabled = true;
    shuffleBtn.disabled = true;
    $("submit-note").textContent = "正在评分与反向传播…";
    const previous = state.lastResult;
    try {
      const result = await postAnalyze(payload);
      renderResult(result);
      state.lastResult = result;
      state.lastSignature = result.determinism_key;
      $("ok-banner").hidden = false;
      $("ok-banner").textContent =
        `计算成功：${result.annotation_count} 个标注帧，第一层实际计算 ${result.layer1_computed} 帧。`;
      if (opts.compare) compareWithPrevious(previous, result);
      else $("consistency-box").hidden = true;
    } catch (e) {
      showError(e); // results panel intentionally left untouched
      $("submit-note").textContent = "提交失败，已保留上次成功结果。";
    } finally {
      state.busy = false;
      btn.disabled = false;
      shuffleBtn.disabled = false;
      $("submit-note").textContent = "";
    }
  }

  function shuffleTextarea(ta) {
    const parsed = parseFrameText(ta.value);
    const arr = parsed.frames.slice();
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
    }
    ta.value = arr.join(", ");
    ta.dispatchEvent(new Event("input"));
  }

  // ------------------------------------------------------------------ loading
  function loadFeaturesIntoState(features, source) {
    state.features = features;
    setFeatureStatus(features.length, source);
    renderPreview(features);
  }

  async function loadBuiltin(n) {
    const status = $("feature-status");
    status.dataset.state = "empty";
    status.textContent = "正在载入内置示范录音…";
    const resp = await fetch(`/api/built-in?n=${n || 720}`);
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "内置录音载入失败");
    loadFeaturesIntoState(data.features, `内置确定性录音 ${data.n} 帧（model.make_features）`);
  }

  function handleFile(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const rows = parseFeatureCsv(String(reader.result));
        loadFeaturesIntoState(rows, `文件 ${file.name}`);
        clearError();
      } catch (e) {
        showError(e);
      }
    };
    reader.onerror = () => showError(new Error("文件读取失败"));
    reader.readAsText(file, "utf-8");
  }

  async function checkHealth() {
    const pill = $("health-pill");
    try {
      const resp = await fetch("/api/health");
      const data = await resp.json();
      if (resp.ok && data.ok) {
        pill.textContent = "● 服务在线 · 模型已加载";
        pill.className = "pill ok";
      } else {
        pill.textContent = "● 服务异常";
        pill.className = "pill bad";
      }
    } catch (e) {
      pill.textContent = "● 无法连接服务";
      pill.className = "pill bad";
    }
  }

  // ------------------------------------------------------------------ wiring
  function init() {
    $("cut-input").addEventListener("input", updateCounts);
    $("noncut-input").addEventListener("input", updateCounts);

    $("file-input").addEventListener("change", (e) => handleFile(e.target.files[0]));
    $("load-file-btn").addEventListener("click", () => {
      const input = $("file-input");
      if (input.files && input.files[0]) handleFile(input.files[0]);
      else input.click();
    });
    $("builtin-btn").addEventListener("click", async () => {
      try { await loadBuiltin(720); } catch (e) { showError(e); }
    });
    $("parse-paste-btn").addEventListener("click", () => {
      try {
        const rows = parseFeatureCsv($("paste-text").value);
        loadFeaturesIntoState(rows, "粘贴文本");
        clearError();
      } catch (e) { showError(e); }
    });
    $("submit-btn").addEventListener("click", () => doSubmit({ compare: false }));
    $("shuffle-btn").addEventListener("click", () => {
      shuffleTextarea($("cut-input"));
      shuffleTextarea($("noncut-input"));
      doSubmit({ compare: true });
    });

    updateCounts();
    checkHealth();

    // First-run demo: load the built-in recording, prefill sparse annotations
    // and compute once so the page immediately shows the required metrics.
    (async function firstRun() {
      try {
        await loadBuiltin(720);
        $("cut-input").value = DEMO_CUT.join(", ");
        $("noncut-input").value = DEMO_NONCUT.join(", ");
        updateCounts();
        await doSubmit({ compare: false });
      } catch (e) {
        // Offline / API trouble: leave the page usable for manual input.
        const el = $("feature-status");
        el.dataset.state = "empty";
        el.textContent = "内置示范载入失败：" + (e.message || e) + "。可手动选择六列特征文件。";
      }
    })();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
