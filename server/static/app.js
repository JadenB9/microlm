/* microlm control surface */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const api = async (path, opts) => {
    const res = await fetch(path, opts);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.statusText);
    return res.json();
  };
  const post = (path, body) =>
    api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });

  // ── state ───────────────────────────────────────────────────
  const S = {
    cfg: null,
    tensors: [],
    selected: null,
    heat: null,
    cell: null,
    controls: { headGain: [], attnGain: [], mlpGain: [] },
    history: [],
    lastAttention: null,
    lastAttnArgs: null,
    lastContext: null,
    busy: false,
  };

  const DECODE_DEFAULTS = {
    temperature: 0.8, topK: 0, topP: 0.95,
    repetitionPenalty: 1.1, maxTokens: 32, seed: "",
  };
  let decode = { ...DECODE_DEFAULTS };

  // ── toast ───────────────────────────────────────────────────
  let toastTimer;
  function toast(msg, kind) {
    const el = $("toast");
    el.textContent = msg;
    el.dataset.kind = kind || "ok";
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
  }

  // ── colour maps ─────────────────────────────────────────────
  // The endpoints live in app.css as "r g b" custom properties so each theme
  // picks its own: dark fades from black, light fades from the panel colour.
  let palette = readPalette();

  function readPalette() {
    const css = getComputedStyle(document.documentElement);
    const rgb = (name, fallback) => {
      const parts = css.getPropertyValue(name).trim().split(/\s+/).map(Number);
      return parts.length === 3 && parts.every((n) => !Number.isNaN(n)) ? parts : fallback;
    };
    return {
      zero: rgb("--hm-zero", [0, 0, 0]),
      pos: rgb("--hm-pos", [212, 160, 80]),
      neg: rgb("--hm-neg", [91, 138, 196]),
      attn: rgb("--attn-hi", [226, 172, 92]),
    };
  }

  function mix(from, to, m) {
    return [0, 1, 2].map((i) => Math.round(from[i] + (to[i] - from[i]) * m));
  }

  // Diverging blue → zero → amber, centred on zero.
  function divergingColor(v, limit) {
    const t = Math.max(-1, Math.min(1, v / (limit || 1)));
    const m = Math.pow(Math.abs(t), 0.65); // gamma lift so small weights stay visible
    return mix(palette.zero, t >= 0 ? palette.pos : palette.neg, m);
  }

  function sequentialColor(v) {
    const m = Math.pow(Math.max(0, Math.min(1, v)), 0.55);
    return mix(palette.zero, palette.attn, m);
  }

  function drawColorbar() {
    const cv = $("colorbar");
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(cv.width, cv.height);
    for (let x = 0; x < cv.width; x++) {
      const v = (x / (cv.width - 1)) * 2 - 1;
      const [r, g, b] = divergingColor(v, 1);
      for (let y = 0; y < cv.height; y++) {
        const i = (y * cv.width + x) * 4;
        img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = b; img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  // ── heatmap ─────────────────────────────────────────────────
  function drawHeatmap() {
    const h = S.heat;
    const cv = $("heatmap");
    cv.parentElement.classList.toggle("has-map", !!h);
    if (!h) { cv.width = cv.height = 0; return; }

    const rows = h.grid.length;
    const cols = h.grid[0].length;

    // Render one pixel per cell, then upscale with CSS for crisp blocks.
    cv.width = cols;
    cv.height = rows;

    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const [cr, cg, cb] = divergingColor(h.grid[r][c], h.limit);
        const i = (r * cols + c) * 4;
        img.data[i] = cr; img.data[i + 1] = cg; img.data[i + 2] = cb; img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Fit into the available box without exceeding ~7px per cell.
    const wrap = cv.parentElement;
    const availW = wrap.clientWidth - 24;
    const availH = wrap.clientHeight - 24;
    const scale = Math.max(1, Math.min(7, Math.floor(Math.min(availW / cols, availH / rows))));
    cv.style.width = cols * scale + "px";
    cv.style.height = rows * scale + "px";

    $("hm-min").textContent = (-h.limit).toFixed(3);
    $("hm-max").textContent = h.limit.toFixed(3);
    $("hm-hint").textContent = "";
  }

  function cellFromEvent(ev) {
    const h = S.heat;
    if (!h) return null;
    const cv = $("heatmap");
    const rect = cv.getBoundingClientRect();
    const cols = h.grid[0].length, rows = h.grid.length;
    const c = Math.floor(((ev.clientX - rect.left) / rect.width) * cols);
    const r = Math.floor(((ev.clientY - rect.top) / rect.height) * rows);
    if (r < 0 || c < 0 || r >= rows || c >= cols) return null;
    return { gridRow: r, gridCol: c, value: h.grid[r][c] };
  }

  function selectCell(cell) {
    S.cell = cell;
    const h = S.heat;
    if (!cell || !h) {
      $("cell-idx").textContent = "—";
      $("cell-val").textContent = "—";
      $("cell-note").textContent = "";
      return;
    }
    const row = cell.gridRow * h.rowStep;
    const col = cell.gridCol * h.colStep;
    const is1d = h.shape[0] === 1;

    $("cell-idx").textContent = is1d ? `[${col}]` : `[${row}, ${col}]`;
    $("cell-val").textContent = cell.value.toFixed(5);
    $("cell-note").textContent = h.downsampled
      ? `block ${h.rowStep}×${h.colStep} — edits apply to all ${h.rowStep * h.colStep} weights`
      : "";
    $("edit-value").value = cell.value.toFixed(4);
  }

  // ── tensor list ─────────────────────────────────────────────
  function renderTensorList() {
    const box = $("tensor-list");
    box.innerHTML = "";
    for (const t of S.tensors) {
      const b = document.createElement("button");
      b.className = "tensor-item" + (t.name === S.selected ? " is-active" : "");
      b.innerHTML =
        `<span class="ti-name">${t.modified ? '<span class="ti-dot"></span>' : ""}${t.name}</span>` +
        `<span class="ti-shape">${t.shape.join("×")} · σ ${t.std.toFixed(3)}</span>`;
      b.addEventListener("click", () => selectTensor(t.name));
      box.appendChild(b);
    }
  }

  async function selectTensor(name) {
    S.selected = name;
    renderTensorList();
    const t = S.tensors.find((x) => x.name === name);
    $("hm-name").textContent = name;
    $("hm-shape").textContent = t ? `${t.shape.join(" × ")} · ${t.size.toLocaleString()} weights` : "";
    S.heat = await api(`/api/tensor?name=${encodeURIComponent(name)}`);
    drawHeatmap();
    selectCell(null);
  }

  // ── decoding controls ───────────────────────────────────────
  const DECODE_SPEC = [
    { key: "temperature", label: "temperature", min: 0, max: 2, step: 0.05,
      help: "0 is greedy; higher flattens the distribution" },
    { key: "topP", label: "top-p", min: 0.05, max: 1, step: 0.05,
      help: "keep the smallest set of tokens covering this mass" },
    { key: "topK", label: "top-k", min: 0, max: 60, step: 1,
      help: "0 disables; otherwise keep only the k best tokens" },
    { key: "repetitionPenalty", label: "repetition penalty", min: 1, max: 2, step: 0.05,
      help: "divides logits of tokens already in context" },
    { key: "maxTokens", label: "max new tokens", min: 4, max: 64, step: 1,
      help: "hard cap on reply length" },
  ];

  function renderDecoding() {
    const box = $("decoding");
    box.innerHTML = "";
    for (const spec of DECODE_SPEC) {
      const wrap = document.createElement("div");
      wrap.className = "ctrl";
      wrap.innerHTML =
        `<div class="ctrl-top"><span class="ctrl-name">${spec.label}</span>` +
        `<span class="ctrl-val" data-val="${spec.key}"></span></div>` +
        `<input type="range" min="${spec.min}" max="${spec.max}" step="${spec.step}">` +
        `<div class="ctrl-help">${spec.help}</div>`;
      const range = wrap.querySelector("input");
      const out = wrap.querySelector("[data-val]");
      const sync = () => {
        out.textContent = spec.step >= 1 ? decode[spec.key] : Number(decode[spec.key]).toFixed(2);
      };
      range.value = decode[spec.key];
      sync();
      range.addEventListener("input", () => {
        decode[spec.key] = Number(range.value);
        sync();
      });
      box.appendChild(wrap);
    }

    const seed = document.createElement("div");
    seed.className = "ctrl ctrl-inline";
    seed.innerHTML =
      `<span class="ctrl-name">seed</span>` +
      `<input type="text" id="seed-input" placeholder="random" value="${decode.seed}">`;
    seed.querySelector("input").addEventListener("input", (e) => {
      decode.seed = e.target.value.trim();
    });
    box.appendChild(seed);
  }

  // ── layer / head controls ───────────────────────────────────
  function renderLayerControls() {
    const box = $("layer-controls");
    box.innerHTML = "";
    const { nLayer, nHead } = S.cfg;

    for (let l = 0; l < nLayer; l++) {
      const card = document.createElement("div");
      card.className = "layer-card";

      const branch = (key, label) => {
        const v = S.controls[key][l];
        return (
          `<div class="branch-ctrl">` +
          `<div class="ctrl-top"><span class="ctrl-name">${label}</span>` +
          `<span class="ctrl-val" data-out="${key}-${l}">${v.toFixed(2)}</span></div>` +
          `<input type="range" min="0" max="2" step="0.05" value="${v}" data-branch="${key}" data-layer="${l}">` +
          `</div>`
        );
      };

      let heads = `<div class="head-row"><span class="head-label">heads</span>`;
      for (let h = 0; h < nHead; h++) {
        const v = S.controls.headGain[l][h];
        heads +=
          `<button class="head-chip${v === 0 ? " is-off" : ""}" data-layer="${l}" data-head="${h}">` +
          `<span class="hc-name">h${h}</span><span class="hc-val">${v.toFixed(2)}</span></button>`;
      }
      heads += `</div>`;

      card.innerHTML =
        `<div class="layer-title"><span>layer ${l}</span>` +
        `<button class="link-btn" data-layer-reset="${l}">reset</button></div>` +
        `<div class="layer-body">${branch("attnGain", "attention branch")}` +
        `${branch("mlpGain", "mlp branch")}${heads}</div>`;
      box.appendChild(card);
    }

    box.querySelectorAll("input[data-branch]").forEach((el) => {
      el.addEventListener("input", () => {
        const key = el.dataset.branch, l = +el.dataset.layer;
        S.controls[key][l] = Number(el.value);
        box.querySelector(`[data-out="${key}-${l}"]`).textContent = Number(el.value).toFixed(2);
        pushControls();
      });
    });

    box.querySelectorAll(".head-chip").forEach((el) => {
      // Click toggles ablate/restore; shift-click steps the gain up.
      el.addEventListener("click", (ev) => {
        const l = +el.dataset.layer, h = +el.dataset.head;
        const cur = S.controls.headGain[l][h];
        S.controls.headGain[l][h] = ev.shiftKey
          ? Math.min(2, Math.round((cur + 0.25) * 100) / 100)
          : (cur === 0 ? 1 : 0);
        renderLayerControls();
        pushControls();
      });
    });

    box.querySelectorAll("[data-layer-reset]").forEach((el) => {
      el.addEventListener("click", () => {
        const l = +el.dataset.layerReset;
        S.controls.attnGain[l] = 1;
        S.controls.mlpGain[l] = 1;
        S.controls.headGain[l] = S.controls.headGain[l].map(() => 1);
        renderLayerControls();
        pushControls();
      });
    });
  }

  let controlTimer;
  function pushControls() {
    clearTimeout(controlTimer);
    controlTimer = setTimeout(() => post("/api/controls", S.controls).catch(() => {}), 80);
  }

  // ── attention ───────────────────────────────────────────────
  function renderAttention(maps, context, singleRow) {
    S.lastAttnArgs = [maps, context, singleRow];
    const box = $("attn-grid");
    if (!maps || !maps.length) {
      box.innerHTML = '<div class="empty-note">No attention captured yet.</div>';
      return;
    }
    box.innerHTML = "";

    maps.forEach((layer, l) => {
      const wrap = document.createElement("div");
      wrap.className = "attn-layer";
      wrap.innerHTML = `<div class="attn-layer-title">layer ${l}</div>`;
      const row = document.createElement("div");
      row.className = "attn-heads";

      layer.forEach((head, h) => {
        // `head` is either (T,T) for a probe or (T,) for the last query only.
        const rows2d = singleRow ? [head] : head;
        const n = rows2d[0].length;
        const cell = document.createElement("div");
        cell.className = "attn-head";

        const cv = document.createElement("canvas");
        cv.width = n;
        cv.height = rows2d.length;
        const ctx = cv.getContext("2d");
        const img = ctx.createImageData(cv.width, cv.height);
        let peak = 0;
        rows2d.forEach((r) => r.forEach((v) => { if (v > peak) peak = v; }));

        rows2d.forEach((r, ri) => {
          r.forEach((v, ci) => {
            const [cr, cg, cb] = sequentialColor(peak ? v / peak : 0);
            const i = (ri * cv.width + ci) * 4;
            img.data[i] = cr; img.data[i + 1] = cg; img.data[i + 2] = cb; img.data[i + 3] = 255;
          });
        });
        ctx.putImageData(img, 0, 0);

        // Short contexts get large cells; long ones shrink to stay on screen.
        const px = Math.max(2, Math.min(14, Math.floor(260 / n)));
        cv.style.width = n * px + "px";
        cv.style.height = rows2d.length * px * (singleRow ? 6 : 1) + "px";

        cell.appendChild(cv);
        const cap = document.createElement("span");
        cap.textContent = `head ${h}`;
        cell.appendChild(cap);
        row.appendChild(cell);
      });

      wrap.appendChild(row);
      box.appendChild(wrap);
    });

    if (context && context.length) {
      const ctxNote = document.createElement("div");
      ctxNote.className = "pane-note";
      ctxNote.style.borderBottom = "none";
      ctxNote.textContent = "context: " + context.join(" ");
      box.appendChild(ctxNote);
    }
  }

  // ── next-token distribution ─────────────────────────────────
  function renderDistribution(top, meta) {
    const box = $("dist");
    if (!top || !top.length) {
      box.innerHTML = '<div class="empty-note">No distribution yet.</div>';
      return;
    }
    const peak = top[0].prob || 1;
    box.innerHTML = top
      .map(
        (t) =>
          `<div class="dist-row">` +
          `<span class="dist-tok">${escapeHtml(t.token)}</span>` +
          `<span class="dist-bar-track"><span class="dist-bar" style="width:${(t.prob / peak) * 100}%"></span></span>` +
          `<span class="dist-pct">${(t.prob * 100).toFixed(1)}%</span>` +
          `</div>`
      )
      .join("");
    $("dist-meta").textContent = meta || "";
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // ── transcript ──────────────────────────────────────────────
  function renderTranscript() {
    const box = $("transcript");
    if (!S.history.length) {
      box.innerHTML = '<div class="empty-note">Send a message to run the model.</div>';
      return;
    }
    box.innerHTML = S.history
      .map(
        (t) =>
          `<div class="turn turn-${t.role}">` +
          `<div class="turn-role">${t.role}</div>` +
          `<div class="turn-text">${escapeHtml(t.text || "(empty)")}</div>` +
          (t.meta ? `<div class="turn-meta">${escapeHtml(t.meta)}</div>` : "") +
          `</div>`
      )
      .join("");
    box.scrollTop = box.scrollHeight;
  }

  // ── actions ─────────────────────────────────────────────────
  async function send(text) {
    if (!text || S.busy) return;
    S.busy = true;
    $("btn-send").disabled = true;

    S.history.push({ role: "user", text });
    renderTranscript();

    try {
      const t0 = performance.now();
      const res = await post("/api/chat", {
        history: S.history.map(({ role, text }) => ({ role, text })),
        sampling: decode,
      });
      const ms = Math.round(performance.now() - t0);

      S.history.push({
        role: "bot",
        text: res.reply,
        meta: `${res.tokens.length} tokens · ${ms} ms · ctx ${res.promptLength}`,
      });
      renderTranscript();

      S.lastAttention = res.attention;
      S.lastContext = res.context;
      renderAttention(res.attention, res.context, true);
      renderDistribution(res.topTokens, "first sampled position of the reply");
    } catch (e) {
      S.history.push({ role: "bot", text: "(request failed: " + e.message + ")" });
      renderTranscript();
      toast(e.message, "bad");
    } finally {
      S.busy = false;
      $("btn-send").disabled = false;
    }
  }

  async function refreshState() {
    const st = await api("/api/state");
    S.cfg = st.config;
    S.tensors = st.tensors;
    S.controls = st.controls;

    $("spec-params").textContent = st.paramCount.toLocaleString();
    $("spec-arch").textContent =
      `${st.config.nLayer}L × ${st.config.nHead}H × d${st.config.dModel} · ctx ${st.config.blockSize}`;
    $("spec-vocab").textContent = st.config.vocabSize;

    const pill = $("state-pill");
    pill.dataset.state = st.dirty ? "dirty" : "clean";
    pill.textContent = st.dirty ? "weights modified" : "checkpoint";

    renderTensorList();
    renderLayerControls();
    renderLog(st.edits);
  }

  function renderLog(edits) {
    const box = $("log");
    $("log-count").textContent = `${edits.length} edit${edits.length === 1 ? "" : "s"}`;
    if (!edits.length) {
      box.innerHTML = '<div class="empty-note">No weight edits yet.</div>';
      return;
    }
    box.innerHTML = edits
      .slice()
      .reverse()
      .map(
        (e) =>
          `<div class="log-row"><span class="log-tensor">${escapeHtml(e.tensor)}</span>` +
          `<span class="log-detail">${escapeHtml(e.detail)}</span></div>`
      )
      .join("");
  }

  async function applyEdit(op, value, wholeTensor) {
    if (!S.selected) { toast("select a tensor first", "bad"); return; }
    const h = S.heat;
    const body = { name: S.selected, op, value };

    if (!wholeTensor) {
      if (!S.cell) { toast("click a cell in the heatmap first", "bad"); return; }
      body.row = S.cell.gridRow * h.rowStep;
      body.col = S.cell.gridCol * h.colStep;
      body.rowSpan = h.rowStep;
      body.colSpan = h.colStep;
    } else if (op === "scale" || op === "noise" || op === "set") {
      body.row = 0; body.col = 0;
      body.rowSpan = h.shape[0]; body.colSpan = h.shape[1];
    }

    try {
      const res = await post("/api/edit", body);
      toast(`${S.selected}: ${res.detail}`);
      S.heat = await api(`/api/tensor?name=${encodeURIComponent(S.selected)}`);
      drawHeatmap();
      if (S.cell) {
        S.cell.value = S.heat.grid[S.cell.gridRow][S.cell.gridCol];
        selectCell(S.cell);
      }
      await refreshState();
      selectTensorHighlight();
    } catch (e) {
      toast(e.message, "bad");
    }
  }

  function selectTensorHighlight() {
    document.querySelectorAll(".tensor-item").forEach((el) => {
      el.classList.toggle("is-active", el.textContent.includes(S.selected));
    });
  }

  // ── wiring ──────────────────────────────────────────────────
  function wire() {
    $("composer").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("msg");
      const text = input.value.trim();
      input.value = "";
      send(text);
    });

    $("btn-clear").addEventListener("click", () => {
      S.history = [];
      renderTranscript();
    });

    $("btn-decode-reset").addEventListener("click", () => {
      decode = { ...DECODE_DEFAULTS };
      renderDecoding();
      toast("decoding reset to defaults");
    });

    document.querySelectorAll(".tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((t) => t.classList.remove("is-active"));
        document.querySelectorAll(".tabpane").forEach((p) => p.classList.remove("is-active"));
        tab.classList.add("is-active");
        document.querySelector(`[data-pane="${tab.dataset.tab}"]`).classList.add("is-active");
        if (tab.dataset.tab === "weights") drawHeatmap();
      });
    });

    const cv = $("heatmap");
    cv.addEventListener("click", (ev) => selectCell(cellFromEvent(ev)));
    cv.addEventListener("mousemove", (ev) => {
      const c = cellFromEvent(ev);
      if (c && S.heat) {
        const r = c.gridRow * S.heat.rowStep, col = c.gridCol * S.heat.colStep;
        cv.title = `[${r}, ${col}] = ${c.value.toFixed(5)}`;
      }
    });

    document.querySelectorAll(".cell-ops [data-op]").forEach((b) => {
      b.addEventListener("click", () =>
        applyEdit(b.dataset.op, Number($("edit-value").value), false));
    });

    document.querySelectorAll("[data-tensor-op]").forEach((b) => {
      b.addEventListener("click", () =>
        applyEdit(b.dataset.tensorOp, Number(b.dataset.value || 0), true));
    });

    $("btn-reset").addEventListener("click", async () => {
      await post("/api/reset");
      await refreshState();
      if (S.selected) {
        S.heat = await api(`/api/tensor?name=${encodeURIComponent(S.selected)}`);
        drawHeatmap();
      }
      toast("weights and gains restored to checkpoint");
    });

    $("btn-perplexity").addEventListener("click", async () => {
      const btn = $("btn-perplexity");
      btn.disabled = true;
      btn.textContent = "measuring…";
      try {
        const r = await api("/api/perplexity");
        toast(r.available
          ? `held-out loss ${r.loss.toFixed(4)} · perplexity ${r.perplexity.toFixed(2)}`
          : "corpus not found");
      } catch (e) {
        toast(e.message, "bad");
      } finally {
        btn.disabled = false;
        btn.textContent = "measure loss";
      }
    });

    $("btn-probe").addEventListener("click", async () => {
      const text = $("probe-text").value.trim();
      if (!text) { toast("enter some text to probe", "bad"); return; }
      try {
        // Probing is a diagnostic: show the model's true distribution rather
        // than whatever top-k/top-p the chat happens to be sampling with.
        const r = await post("/api/probe", {
          text,
          sampling: { temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1 },
        });
        renderDistribution(r.topTokens, `raw distribution · entropy ${r.entropy.toFixed(3)} nats`);
        S.lastAttention = r.attention;
        renderAttention(r.attention, r.context, false);
      } catch (e) {
        toast(e.message, "bad");
      }
    });

    $("probe-text").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); $("btn-probe").click(); }
    });

    window.addEventListener("resize", () => drawHeatmap());

    $("btn-theme").addEventListener("click", toggleTheme);
    syncThemeButton();
  }

  // ── theme ───────────────────────────────────────────────────
  function syncThemeButton() {
    const light = document.documentElement.getAttribute("data-theme") === "light";
    $("btn-theme").setAttribute("aria-label", light ? "switch to dark theme" : "switch to light theme");
  }

  function toggleTheme() {
    const root = document.documentElement;
    const toLight = root.getAttribute("data-theme") !== "light";
    if (toLight) root.setAttribute("data-theme", "light");
    else root.removeAttribute("data-theme");
    try { localStorage.setItem("theme", toLight ? "light" : "dark"); } catch (err) { /* no storage, fine */ }
    syncThemeButton();

    // canvases hold baked pixels, so they have to be repainted with the new zero colour
    palette = readPalette();
    drawColorbar();
    drawHeatmap();
    if (S.lastAttnArgs) renderAttention(...S.lastAttnArgs);
  }

  // ── boot ────────────────────────────────────────────────────
  (async function init() {
    drawColorbar();
    renderDecoding();
    wire();
    try {
      await refreshState();
      if (S.tensors.length) await selectTensor(S.tensors[0].name);
    } catch (e) {
      toast("could not reach the model server: " + e.message, "bad");
    }
  })();
})();
