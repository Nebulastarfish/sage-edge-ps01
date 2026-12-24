/* SAGE-EDGE Mission Control v2 — Smooth Offline-Safe Frontend (Zero CDN) */

const THEME_PRESETS = {
  deep_slate: {
    bg_primary: "#070b14", bg_surface: "#0f172a", bg_elevated: "#162033",
    border_subtle: "#24324a", text_primary: "#e2e8f0", text_secondary: "#94a3b8",
    accent_primary: "#38bdf8", int8_color: "#14b8a6", fp32_color: "#3b82f6", fp16_color: "#f59e0b",
  },
  cyber_amber: {
    bg_primary: "#0c0a07", bg_surface: "#17120c", bg_elevated: "#231b11",
    border_subtle: "#3e2f1c", text_primary: "#fef3c7", text_secondary: "#c4a87c",
    accent_primary: "#f59e0b", int8_color: "#10b981", fp32_color: "#60a5fa", fp16_color: "#fb923c",
  },
  minimal_obsidian: {
    bg_primary: "#050507", bg_surface: "#0d0d11", bg_elevated: "#16161d",
    border_subtle: "#272732", text_primary: "#f4f4f5", text_secondary: "#a1a1aa",
    accent_primary: "#a78bfa", int8_color: "#2dd4bf", fp32_color: "#60a5fa", fp16_color: "#fbbf24",
  },
  arctic_console: {
    bg_primary: "#061018", bg_surface: "#0b1c29", bg_elevated: "#122b3d",
    border_subtle: "#1e425c", text_primary: "#e0f2fe", text_secondary: "#7dd3fc",
    accent_primary: "#22d3ee", int8_color: "#34d399", fp32_color: "#38bdf8", fp16_color: "#facc15",
  },
};

const state = {
  theme: null,
  refreshMs: 1000,
  telemetryTimer: null,
  autoDemoTimer: null,
  autoDemoStep: 0,
  manifest: [],
  compReport: [],
  samples: [],
  digitGrid: Array(64).fill(0),
  drawing: false,
  connected: false,
};

const DEMO_SEQUENCE = [
  "normal", "memory_constrained", "strict_deadline",
  "low_energy", "extreme_infeasible", "recovery_normal",
];

function toast(msg, kind = "info") {
  const wrap = document.getElementById("toast-container");
  if (!wrap) return;
  const el = document.createElement("div");
  el.className = `toast ${kind === "ok" ? "toast-ok" : kind === "err" ? "toast-err" : ""}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

function formatBadgeHtml(precision, granularity) {
  if (precision === "mixed") {
    return `<span class="format-badge format-mixed">MIXED · per-layer</span>`;
  }
  if (precision === "int8") {
    const g = granularity && granularity !== "none" ? ` · ${granularity}` : "";
    return `<span class="format-badge format-int8">INT8${g}</span>`;
  }
  if (precision === "fp16") return `<span class="format-badge format-fp16">FP16</span>`;
  return `<span class="format-badge format-fp32">FP32</span>`;
}

function renderLayerPrecisionMap(layersMeta) {
  const el = document.getElementById("hero-layer-map");
  if (!el) return;
  if (!layersMeta || !layersMeta.length) {
    el.innerHTML = "";
    return;
  }
  const chips = layersMeta.map((m) => {
    const p = m.precision || "fp32";
    const kind = m.kind === "svd" ? ` SVD(k=${m.rank})` : "";
    const gran = p === "int8" && m.granularity && m.granularity !== "none"
      ? (m.granularity === "per_channel" ? ":pc" : ":pt")
      : "";
    return `<span class="layer-chip l-${p}">L${m.idx}: ${p.toUpperCase()}${gran}${kind}</span>`;
  });
  el.innerHTML = `<span class="small-status mono">Layer Map:</span> ` + chips.join(`<span class="layer-arrow">→</span>`);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`${resp.status}: ${text}`);
  }
  return resp.json();
}

function applyPalette(p) {
  const root = document.documentElement;
  const map = {
    "--bg-primary": p.bg_primary, "--bg-surface": p.bg_surface, "--bg-elevated": p.bg_elevated,
    "--border-subtle": p.border_subtle, "--text-primary": p.text_primary, "--text-secondary": p.text_secondary,
    "--accent-primary": p.accent_primary, "--fp32-color": p.fp32_color, "--fp16-color": p.fp16_color,
    "--int8-color": p.int8_color, "--mixed-color": p.mixed_color, "--measured-color": p.measured_color, "--estimated-color": p.estimated_color,
    "--simulated-color": p.simulated_color, "--unavailable-color": p.unavailable_color, "--danger-color": p.danger_color,
  };
  Object.entries(map).forEach(([k, v]) => { if (v) root.style.setProperty(k, v); });
}

function applyTheme(theme) {
  state.theme = theme;
  state.refreshMs = Math.max(400, Number(theme.refresh_ms || 1000));
  document.getElementById("brand-title").textContent = theme.title || "SAGE-EDGE MISSION CONTROL";
  document.getElementById("brand-subtitle").textContent = theme.subtitle || "";
  document.getElementById("brand-badge").textContent = theme.badge_text || "AICUXORA 2027";
  applyPalette(theme.palette || {});
  document.documentElement.style.setProperty("--font-scale", String(theme.font_scale || 1.0));
  document.body.classList.toggle("density-comfortable", theme.density === "comfortable");

  const ps = document.getElementById("ui-preset");
  if (ps && theme.preset) ps.value = theme.preset;
  document.getElementById("ui-density").value = theme.density || "compact";
  document.getElementById("ui-font-scale").value = String(theme.font_scale || 1.0);
  document.getElementById("ui-font-val").textContent = Number(theme.font_scale || 1.0).toFixed(2);
  document.getElementById("ui-refresh-ms").value = String(state.refreshMs);
  document.getElementById("ui-refresh-val").textContent = String(state.refreshMs);

  if (state.telemetryTimer) clearInterval(state.telemetryTimer);
  state.telemetryTimer = setInterval(pollTelemetryFast, state.refreshMs);
}

function setConnectionState(ok) {
  state.connected = ok;
  document.getElementById("heartbeat-dot").className = ok ? "dot dot-live" : "dot dot-dead";
  document.getElementById("heartbeat-label").textContent = ok ? "LIVE" : "DISCONNECTED";
  document.getElementById("disconnect-banner").classList.toggle("hidden", ok);
}

function updateGauge(fillId, textId, actual, budget, unit) {
  const fill = document.getElementById(fillId);
  const text = document.getElementById(textId);
  const pct = budget > 0 ? Math.min(100, (actual / budget) * 100) : 100;
  fill.style.width = `${pct.toFixed(1)}%`;
  fill.className = "gauge-fill" + (actual > budget ? " danger" : pct > 80 ? " warn" : "");
  text.textContent = `${actual} / ${budget} ${unit}`;
}

function renderFeasibilityMatrix(matrix) {
  const tbody = document.querySelector("#feasibility-table tbody");
  if (!tbody) return;
  tbody.innerHTML = (matrix || []).map((r) => {
    const lm = r.lat_margin_ms >= 0 ? `<span class="margin-pos">+${r.lat_margin_ms}</span>` : `<span class="margin-neg">${r.lat_margin_ms}</span>`;
    const mm = r.mem_margin_kb >= 0 ? `<span class="margin-pos">+${r.mem_margin_kb}</span>` : `<span class="margin-neg">${r.mem_margin_kb}</span>`;
    const em = r.eng_margin_mj >= 0 ? `<span class="margin-pos">+${r.eng_margin_mj}</span>` : `<span class="margin-neg">${r.eng_margin_mj}</span>`;
    return `<tr class="${r.is_active ? "row-active" : ""}">
      <td class="mono"><strong>${r.candidate_id}</strong>${r.is_active ? " ★" : ""}</td>
      <td>${formatBadgeHtml(r.precision, r.quant_granularity)}</td>
      <td><span class="pill ${r.feasible ? "pill-emerald" : "pill-danger"}">${r.feasible ? "PASS" : "FAIL"}</span></td>
      <td class="mono">${r.validation_accuracy_pct}%</td>
      <td class="mono">${lm}</td>
      <td class="mono">${mm}</td>
      <td class="mono">${em}</td>
      <td class="mono"><strong>${r.score}</strong></td>
      <td class="small-status">${r.violations.length ? r.violations.join(", ") : "All constraints satisfied"}</td>
    </tr>`;
  }).join("");
}

function renderOverview(eventsData) {
  const cand = eventsData.active_candidate;
  const prof = eventsData.active_profile;
  document.getElementById("active-profile-pill").textContent = `Profile: ${prof.profile_id}`;
  document.getElementById("policy-select").value = eventsData.active_policy_id || "balanced";

  if (cand) {
    document.getElementById("hero-candidate-id").textContent = cand.candidate_id;
    document.getElementById("hero-format-badge").outerHTML =
      formatBadgeHtml(cand.precision, cand.quant_granularity).replace('class="format-badge', 'id="hero-format-badge" class="format-badge');
    document.getElementById("hero-method-tag").textContent = `${cand.compression_method} · ${cand.architecture_id}`;

    const rep = state.compReport.find((r) => r.candidate_id === cand.candidate_id);
    const deltaEl = document.getElementById("hero-delta-pill");
    if (rep) {
      deltaEl.textContent = `${rep.compression_ratio_x}x RAM · ${rep.speedup_x}x speed vs FP32`;
    } else {
      deltaEl.textContent = `${cand.compression_ratio_vs_fp32}x RAM`;
    }

    document.getElementById("hero-val-acc").textContent = `${cand.validation_accuracy_pct}%`;
    document.getElementById("hero-tensor-kb").textContent = `${cand.tensor_memory_kb} KB`;
    document.getElementById("hero-macs").textContent = cand.mac_count.toLocaleString();
    document.getElementById("hero-energy").textContent = `${cand.energy_per_inference_mj} mJ`;
    renderLayerPrecisionMap(cand.layers_meta || []);

    const latestEvt = eventsData.events && eventsData.events[0];
    const liveLat = latestEvt && latestEvt.live_inference_ms != null ? latestEvt.live_inference_ms : cand.median_latency_ms;
    document.getElementById("hero-live-lat").textContent = `${liveLat} ms`;

    const banner = document.getElementById("hero-switch-banner");
    if (latestEvt) {
      banner.textContent = latestEvt.switch_reason;
      banner.className = latestEvt.switch_success ? "switch-reason-banner" : "switch-reason-banner banner-danger";
    }

    updateGauge("gauge-lat-fill", "gauge-lat-text", Number(cand.p95_latency_ms), Number(prof.deadline_ms), "ms");
    updateGauge("gauge-mem-fill", "gauge-mem-text", Number(cand.tensor_memory_kb), Number(prof.memory_budget_kb), "KB");
    updateGauge("gauge-eng-fill", "gauge-eng-text", Number(cand.energy_per_inference_mj), Number(prof.energy_budget_mj), "mJ");
  }

  renderFeasibilityMatrix(eventsData.feasibility_matrix || []);

  const cd = eventsData.cooldown_state || {};
  document.getElementById("cooldown-pill").textContent =
    `Cooldown: ${cd.steps_since_switch ?? 0}/${cd.cooldown_steps ?? 1} · Δ≥${cd.min_score_delta ?? 0.02}`;

  const events = eventsData.events || [];
  document.getElementById("events-count-pill").textContent = `${events.length} events`;
  document.querySelector("#events-table tbody").innerHTML = events.slice(0, 30).map((e) => {
    const ts = (e.timestamp || "").slice(11, 19);
    const trans = e.previous_candidate_id && e.previous_candidate_id !== e.selected_candidate_id
      ? `${e.previous_candidate_id} → ${e.selected_candidate_id}`
      : (e.selected_candidate_id || "—");
    const status = e.switch_success
      ? (String(e.switch_reason || "").includes("HOLD") ? "HOLD" : "OK")
      : "INFEASIBLE";
    return `<tr>
      <td class="mono">${ts}</td>
      <td>${e.profile_id}</td>
      <td>${e.policy_id}</td>
      <td class="mono">${trans}</td>
      <td>${formatBadgeHtml(e.precision, "")}</td>
      <td class="mono">${e.live_inference_ms ?? "—"}</td>
      <td><span class="pill ${e.switch_success ? "pill-emerald" : "pill-danger"}">${status}</span></td>
      <td>${e.switch_reason}</td>
    </tr>`;
  }).join("");

  renderInferenceHistory(eventsData.inference_records || []);
  renderSchedulerHistory(eventsData.scheduler_history || []);
}

/* ---- Interactive 8x8 Digit Canvas & Softmax Chart ---- */
function drawDigitCanvas() {
  const canvas = document.getElementById("digit-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const cell = canvas.width / 8;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const val = Math.max(0, Math.min(16, state.digitGrid[r * 8 + c] || 0));
      const t = val / 16;
      const rr = Math.round(10 + t * 46);
      const gg = Math.round(16 + t * 200);
      const bb = Math.round(28 + t * 220);
      ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
      ctx.fillRect(c * cell, r * cell, cell, cell);
      ctx.strokeStyle = "rgba(148,163,184,0.16)";
      ctx.strokeRect(c * cell, r * cell, cell, cell);
    }
  }
}

function renderProbsBars(probs, predClass) {
  const wrap = document.getElementById("probs-bars");
  if (!wrap) return;
  const list = probs || Array(10).fill(0);
  wrap.innerHTML = list.map((p, idx) => {
    const pct = (p * 100).toFixed(2);
    const isTop = idx === predClass;
    return `<div class="prob-row">
      <span class="mono"><strong>Class ${idx}</strong></span>
      <div class="prob-track"><div class="prob-fill ${isTop ? "top1" : ""}" style="width:${Math.min(100, p * 100)}%"></div></div>
      <span class="mono" style="text-align:right;">${pct}%</span>
    </div>`;
  }).join("");
}

function renderInputStats(stats) {
  const grid = document.getElementById("input-stats-grid");
  if (!grid || !stats) return;
  grid.innerHTML = [
    ["Tensor Shape", `[${stats.shape.join(" × ")}]`],
    ["Dtype / Bytes", `${stats.dtype} / ${stats.byte_size} B`],
    ["Min / Max", `${stats.min} / ${stats.max}`],
    ["Mean / Std", `${stats.mean} / ${stats.std}`],
    ["Sparsity (zeros)", `${stats.sparsity_pct}%`],
    ["L2 Norm", `${stats.l2_norm}`],
  ].map(([k, v]) => `<div class="counter-item"><span>${k}</span><strong class="mono">${v}</strong></div>`).join("");
}

function renderInferenceHistory(records) {
  const tbody = document.querySelector("#infer-history-table tbody");
  if (!tbody) return;
  tbody.innerHTML = (records || []).slice(0, 20).map((r) => `<tr>
    <td class="mono">${r.request_id}</td>
    <td class="mono">${r.candidate_id || "—"}</td>
    <td>${r.input_reference}</td>
    <td class="mono">${r.batch_size}</td>
    <td class="mono">${Array.isArray(r.prediction) ? `[${r.prediction.slice(0,4).join(",")}…]` : (r.prediction ?? "—")}</td>
    <td class="mono">${Array.isArray(r.confidence) ? `${(r.confidence[0]*100).toFixed(1)}%` : (r.confidence != null ? `${(r.confidence*100).toFixed(1)}%` : "—")}</td>
    <td class="mono">${r.latency_ms ?? "—"}</td>
    <td><span class="pill ${r.status === "ok" ? "pill-emerald" : "pill-danger"}">${r.status}</span></td>
  </tr>`).join("");
}

function renderSchedulerHistory(tasks) {
  const tbody = document.querySelector("#scheduler-table tbody");
  if (!tbody) return;
  tbody.innerHTML = (tasks || []).slice(0, 20).map((t) => `<tr>
    <td class="mono">${t.task_id}</td>
    <td class="mono">P${t.priority}</td>
    <td class="mono">${t.deadline_ms}</td>
    <td class="mono">${t.selected_candidate || "—"}</td>
    <td class="mono">${t.latency_ms ?? "—"}</td>
    <td><span class="pill ${t.deadline_met ? "pill-emerald" : "pill-danger"}">${t.deadline_met ? "MET" : "MISS"}</span></td>
    <td>${t.status}</td>
  </tr>`).join("");
}

/* ---- Sparklines & Telemetry ---- */
function drawSparkline(canvasId, values, color, maxVal = null) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const valid = values.filter((v) => typeof v === "number" && !Number.isNaN(v));
  if (!valid.length) return;
  const hi = maxVal ?? Math.max(...valid, 1);

  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, h * 0.5); ctx.lineTo(w, h * 0.5); ctx.stroke();

  const pts = values.map((v, i) => {
    const x = (i / Math.max(1, values.length - 1)) * (w - 8) + 4;
    const norm = typeof v === "number" ? Math.max(0, Math.min(1, v / (hi || 1))) : 0;
    return [x, h - 6 - norm * (h - 14)];
  });

  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, color + "44");
  grad.addColorStop(1, color + "00");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(pts[0][0], h);
  pts.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.lineTo(pts[pts.length - 1][0], h);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  ctx.stroke();
}

function renderTelemetry(data) {
  const host = data.host || {}, latest = data.latest || {}, hist = data.history || [];
  document.getElementById("host-pill").textContent =
    `${host.target_label || "Host"} · ${host.logical_cores || "?"} cores · ${Math.round((host.total_ram_mb || 0) / 1024)} GB`;
  document.getElementById("tm-host-label").textContent = `${host.os} ${host.machine} · Python ${host.python_version}`;

  document.getElementById("tm-cpu-val").textContent = `${latest.cpu_percent ?? "—"}%`;
  document.getElementById("tm-ram-val").textContent = `${latest.ram_used_mb ?? "—"} / ${latest.ram_total_mb ?? "—"} MB`;
  document.getElementById("tm-rss-val").textContent = `${latest.process_rss_mb ?? "—"} MB`;
  document.getElementById("tm-lat-val").textContent = latest.active_inference_ms != null ? `${latest.active_inference_ms} ms` : "unavailable";

  drawSparkline("spark-cpu", hist.map((s) => s.cpu_percent), "#38bdf8", 100);
  drawSparkline("spark-ram", hist.map((s) => s.ram_used_mb), "#10b981", latest.ram_total_mb || 1000);
  drawSparkline("spark-rss", hist.map((s) => s.process_rss_mb), "#f59e0b");
  drawSparkline("spark-lat", hist.map((s) => s.active_inference_ms ?? 0), "#14b8a6");

  document.getElementById("per-core-grid").innerHTML = (latest.per_core_percent || []).map((pct, i) => `
    <div class="core-bar-box">
      <div class="core-bar-top"><span>Core ${i}</span><span class="mono">${pct}%</span></div>
      <div class="core-track"><div class="core-fill" style="width:${pct}%"></div></div>
    </div>`).join("");

  document.getElementById("tm-freq").textContent = latest.cpu_freq_mhz === "unavailable" ? "unavailable" : `${latest.cpu_freq_mhz} MHz`;
  document.getElementById("tm-temp").textContent = latest.cpu_temp_c === "unavailable" ? "unavailable" : `${latest.cpu_temp_c} °C`;
  document.getElementById("tm-ram-avail").textContent = `${latest.ram_available_mb ?? "—"} MB`;
  document.getElementById("tm-swap").textContent = latest.swap_used_mb === "unavailable" ? "unavailable" : `${latest.swap_used_mb} / ${latest.swap_total_mb} MB`;
  document.getElementById("tm-threads").textContent = String(latest.thread_count ?? "—");
  document.getElementById("tm-disk").textContent = `${latest.disk_read_mb_s} / ${latest.disk_write_mb_s} MB/s`;
  document.getElementById("tm-net").textContent = `${latest.net_sent_kb_s} / ${latest.net_recv_kb_s} KB/s`;
  document.getElementById("tm-uptime").textContent = `${Math.round((latest.uptime_s || 0) / 60)} min`;
  document.getElementById("tm-tput").textContent = latest.throughput_samples_s != null ? `${latest.throughput_samples_s}/s` : "unavailable";
  document.getElementById("tm-misses").textContent = String(latest.deadline_misses ?? 0);
}

/* ---- Compression Impact Horizontal Bar Chart ---- */
function drawCompressionImpactChart() {
  const canvas = document.getElementById("comp-impact-canvas");
  if (!canvas || !state.compReport.length) return;
  const metric = document.getElementById("comp-metric-select").value;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const rows = [...state.compReport];
  const baseRow = rows.find((r) => r.candidate_id === "mlp_full_fp32");
  const baseVal = baseRow ? Number(baseRow[metric]) : 1;
  const maxVal = Math.max(...rows.map((r) => Number(r[metric])), 0.001);

  const padL = 215, padR = 135, rowH = (h - 28) / rows.length;
  const colors = { fp32: "#3b82f6", fp16: "#f59e0b", int8: "#14b8a6", mixed: "#a855f7" };

  rows.forEach((r, idx) => {
    const val = Number(r[metric]);
    const y = 14 + idx * rowH;
    const barW = Math.max(4, (val / maxVal) * (w - padL - padR));
    const col = colors[r.precision] || "#38bdf8";

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "12px ui-monospace, monospace";
    ctx.fillText(r.candidate_id, 12, y + rowH * 0.6);

    ctx.fillStyle = "rgba(148,163,184,0.1)";
    ctx.fillRect(padL, y + 4, w - padL - padR, rowH - 10);

    ctx.fillStyle = col;
    ctx.fillRect(padL, y + 4, barW, rowH - 10);

    const deltaPct = baseVal > 0 ? ((1 - val / baseVal) * 100) : 0;
    const tag = r.candidate_id === "mlp_full_fp32"
      ? `${val} (baseline)`
      : `${val} (${deltaPct >= 0 ? "-" : "+"}${Math.abs(deltaPct).toFixed(0)}%)`;
    ctx.fillStyle = deltaPct > 0 ? "#6ee7b7" : "#fcd34d";
    ctx.fillText(tag, padL + barW + 8, y + rowH * 0.6);
  });
}

function drawParetoPlot() {
  const canvas = document.getElementById("pareto-canvas");
  if (!canvas || !state.manifest.length) return;
  const xKey = document.getElementById("pareto-x-axis").value;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 64, r: 165, t: 22, b: 40 };
  const xs = state.manifest.map((c) => Number(c[xKey]));
  const ys = state.manifest.map((c) => Number(c.validation_accuracy_pct));
  const xMin = Math.min(...xs) * 0.85, xMax = Math.max(...xs) * 1.1 || 1;
  const yMin = Math.max(0, Math.min(...ys) - 1.5), yMax = Math.min(100, Math.max(...ys) + 0.8);

  ctx.strokeStyle = "#24324a"; ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  ctx.fillStyle = "#94a3b8"; ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(xKey, w / 2 - 60, h - 10);
  ctx.fillText("Val Acc (%)", 6, pad.t + 10);

  const colors = { fp32: "#3b82f6", fp16: "#f59e0b", int8: "#14b8a6", mixed: "#a855f7" };
  state.manifest.forEach((c) => {
    const px = pad.l + ((Number(c[xKey]) - xMin) / (xMax - xMin || 1)) * (w - pad.l - pad.r);
    const py = h - pad.b - ((Number(c.validation_accuracy_pct) - yMin) / (yMax - yMin || 1)) * (h - pad.t - pad.b);
    ctx.fillStyle = colors[c.precision] || "#38bdf8";
    ctx.beginPath();
    if (c.precision === "mixed") {
      ctx.rect(px - 6, py - 6, 12, 12);
    } else if (c.precision === "int8") {
      ctx.moveTo(px, py - 7); ctx.lineTo(px + 7, py); ctx.lineTo(px, py + 7); ctx.lineTo(px - 7, py); ctx.closePath();
    } else if (c.precision === "fp16") {
      ctx.moveTo(px, py - 7); ctx.lineTo(px + 6, py + 5); ctx.lineTo(px - 6, py + 5); ctx.closePath();
    } else {
      ctx.arc(px, py, 6, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(c.candidate_id, px + 10, py + 4);
  });
}

function renderManifest(manifestData) {
  state.manifest = manifestData.candidates || [];
  const benchSel = document.getElementById("bench-cand-select");
  if (benchSel && state.manifest.length) {
    const prev = benchSel.value;
    benchSel.innerHTML = state.manifest.map((c) => `<option value="${c.candidate_id}">${c.candidate_id}</option>`).join("");
    if (prev) benchSel.value = prev;
  }
  const q = (document.getElementById("manifest-search").value || "").toLowerCase();
  const filtered = state.manifest.filter(
    (c) => c.candidate_id.toLowerCase().includes(q) || c.precision.toLowerCase().includes(q) || c.compression_method.toLowerCase().includes(q)
  );
  document.querySelector("#manifest-table tbody").innerHTML = filtered.map((c) => `<tr>
    <td class="mono">${c.candidate_id}</td>
    <td>${c.compression_method}</td>
    <td>${formatBadgeHtml(c.precision, c.quant_granularity)}</td>
    <td class="mono">${c.validation_accuracy_pct}%</td>
    <td class="mono">${c.test_accuracy_pct}%</td>
    <td class="mono">${c.median_latency_ms} / ${c.p95_latency_ms}</td>
    <td class="mono">${c.tensor_memory_kb}</td>
    <td class="mono">${c.artifact_size_kb}</td>
    <td class="mono">${c.compression_ratio_vs_fp32}x</td>
    <td class="mono">${c.mac_count.toLocaleString()}</td>
    <td class="mono">${c.energy_per_inference_mj} <span class="prov-mini prov-estimated">E</span></td>
    <td class="mono">${c.sha256_short}</td>
  </tr>`).join("");
  drawParetoPlot();
}

function renderBaselines(data) {
  document.querySelector("#baselines-table tbody").innerHTML = (data.rows || []).map((r) => `<tr>
    <td><strong>${r.strategy}</strong></td>
    <td class="mono">${r.avg_test_accuracy_pct}%</td>
    <td class="mono">${r.total_median_latency_ms} ms</td>
    <td class="mono">${r.total_est_energy_mj} mJ</td>
    <td class="mono">${r.deadline_misses}</td>
    <td class="mono">${r.memory_violations}</td>
    <td class="mono">${r.auto_switches}</td>
    <td><span class="prov-badge prov-estimated">${r.energy_source.toUpperCase()}</span></td>
  </tr>`).join("");
}

function renderLedger(data) {
  document.querySelector("#ledger-table tbody").innerHTML = (data.rows || []).map((r) => `<tr>
    <td class="mono">${(r.timestamp || "").slice(0, 19)}</td>
    <td class="mono">${r.run_id}</td>
    <td class="mono">${r.candidate_id}</td>
    <td>${r.compression_method}</td>
    <td>${formatBadgeHtml(r.precision, r.quant_granularity)}</td>
    <td class="mono">${r.val_acc_pct}% (${r.delta_val_acc_pct})</td>
    <td class="mono">${r.median_latency_ms} (${r.delta_latency_ms})</td>
    <td class="mono">${r.tensor_memory_kb}</td>
    <td class="mono">${r.compression_ratio_vs_fp32}x</td>
    <td>${r.notes || ""}</td>
  </tr>`).join("");
}

/* ---- Test Runner Tab ---- */
async function loadTestsList() {
  try {
    const data = await apiJson("/api/tests/list");
    document.getElementById("test-cards-grid").innerHTML = (data.tests || []).map((t) => {
      const lr = t.last_run;
      const badge = lr ? `<span class="pill ${lr.status === "PASS" ? "pill-emerald" : "pill-danger"}">${lr.status} · ${lr.duration_ms}ms</span>` : `<span class="pill pill-subtle">NOT RUN</span>`;
      return `<div class="test-card">
        <div class="test-card-head"><strong>${t.name}</strong>${badge}</div>
        <p>${t.description}</p>
        <div class="mono small-status">cmd: python ${t.args.join(" ")}</div>
        <button class="btn btn-primary" data-run-test="${t.test_id}">Run Process</button>
      </div>`;
    }).join("");
    document.querySelectorAll("[data-run-test]").forEach((btn) => {
      btn.addEventListener("click", () => runTestProcess(btn.dataset.runTest, btn));
    });
  } catch { /* ignore */ }
}

async function runTestProcess(testId, btn = null) {
  if (btn) { btn.disabled = true; btn.textContent = "Running..."; }
  const consoleEl = document.getElementById("test-console-output");
  const metaEl = document.getElementById("console-meta-pill");
  metaEl.textContent = `RUNNING ${testId}...`;
  consoleEl.textContent = `[SAGE-EDGE] Executing ${testId}...\nPlease wait for subprocess completion.`;
  try {
    const res = await apiJson("/api/tests/run", {
      method: "POST",
      body: JSON.stringify({ test_id: testId }),
    });
    metaEl.textContent = `${res.status} · exit=${res.exit_code} · ${res.duration_ms} ms`;
    consoleEl.textContent = `$ ${res.command}\n\n${res.output}`;
    if (res.parsed_cases && res.parsed_cases.length) {
      const passed = res.parsed_cases.filter((c) => c.status === "PASSED").length;
      document.getElementById("parsed-cases-summary").textContent = `${passed}/${res.parsed_cases.length} PASSED`;
      document.getElementById("parsed-cases-grid").innerHTML = res.parsed_cases
        .map((c) => `<span class="case-chip ${c.status === "PASSED" ? "pass" : "fail"}">${c.status === "PASSED" ? "✓" : "✗"} ${c.name.split("::")[1] || c.name}</span>`)
        .join("");
    }
    toast(`${res.name}: ${res.status} (${res.duration_ms}ms)`, res.status === "PASS" ? "ok" : "err");
    await loadTestsList();
  } catch (err) {
    consoleEl.textContent = `Execution Error: ${err.message}`;
    toast(`Test failed: ${err.message}`, "err");
  }
}

/* ---- Constraint Tuner ---- */
function getTunerPayload() {
  return {
    deadline_ms: Number(document.getElementById("c-lat").value),
    memory_budget_kb: Number(document.getElementById("c-mem").value),
    energy_budget_mj: Number(document.getElementById("c-eng").value),
    min_val_acc_pct: Number(document.getElementById("c-acc").value),
    policy_id: document.getElementById("policy-select").value,
    weights: {
      accuracy: Number(document.getElementById("w-acc").value),
      latency: Number(document.getElementById("w-lat").value),
      memory: Number(document.getElementById("w-mem").value),
      energy: Number(document.getElementById("w-eng").value),
    },
  };
}

async function evaluateTunerLive() {
  document.getElementById("c-lat-val").textContent = Number(document.getElementById("c-lat").value).toFixed(2);
  document.getElementById("c-mem-val").textContent = document.getElementById("c-mem").value;
  document.getElementById("c-eng-val").textContent = Number(document.getElementById("c-eng").value).toFixed(1);
  document.getElementById("c-acc-val").textContent = Number(document.getElementById("c-acc").value).toFixed(1);
  document.getElementById("w-acc-val").textContent = Number(document.getElementById("w-acc").value).toFixed(2);
  document.getElementById("w-lat-val").textContent = Number(document.getElementById("w-lat").value).toFixed(2);
  document.getElementById("w-mem-val").textContent = Number(document.getElementById("w-mem").value).toFixed(2);
  document.getElementById("w-eng-val").textContent = Number(document.getElementById("w-eng").value).toFixed(2);
  try {
    const res = await apiJson("/api/evaluate_constraints", {
      method: "POST",
      body: JSON.stringify(getTunerPayload()),
    });
    document.getElementById("tuner-rec-pill").textContent =
      res.recommended_candidate_id ? `Recommended: ${res.recommended_candidate_id} (${res.feasible_count}/${res.total_candidates})` : "Recommended: NONE (Infeasible)";
    renderFeasibilityMatrix(res.matrix);
  } catch { /* ignore */ }
}

async function refreshAll() {
  try {
    const [tel, evts, man, base, led, rep] = await Promise.all([
      apiJson("/api/telemetry"),
      apiJson("/api/events"),
      apiJson("/api/manifest"),
      apiJson("/api/baselines"),
      apiJson("/api/ledger"),
      apiJson("/api/compression/report"),
    ]);
    state.compReport = rep.rows || [];
    setConnectionState(true);
    renderTelemetry(tel);
    renderOverview(evts);
    renderManifest(man);
    renderBaselines(base);
    renderLedger(led);
    drawCompressionImpactChart();
  } catch {
    setConnectionState(false);
  }
}

async function pollTelemetryFast() {
  try {
    const tel = await apiJson("/api/telemetry");
    setConnectionState(true);
    renderTelemetry(tel);
  } catch {
    setConnectionState(false);
  }
}

function setupTabs() {
  const activateTab = (tabId) => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
    if (tabId === "studio") { drawParetoPlot(); drawCompressionImpactChart(); }
    if (tabId === "tests") loadTestsList();
  };
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.jump));
  });
}

function setupDigitCanvas() {
  const canvas = document.getElementById("digit-canvas");
  if (!canvas) return;
  const paint = (evt) => {
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor(((evt.clientX - rect.left) / rect.width) * 8);
    const y = Math.floor(((evt.clientY - rect.top) / rect.height) * 8);
    if (x < 0 || x > 7 || y < 0 || y > 7) return;
    const idx = y * 8 + x;
    if (state.drawing) {
      state.digitGrid[idx] = evt.shiftKey ? 0 : 15;
      drawDigitCanvas();
    }
    document.getElementById("pixel-hover-info").textContent = `Pixel (${y}, ${x}) = ${state.digitGrid[idx].toFixed(1)} / 16`;
  };
  canvas.addEventListener("pointerdown", (e) => { state.drawing = true; paint(e); });
  canvas.addEventListener("pointermove", paint);
  window.addEventListener("pointerup", () => { state.drawing = false; });

  document.getElementById("btn-digit-clear").addEventListener("click", () => {
    state.digitGrid = Array(64).fill(0); drawDigitCanvas();
  });
  document.getElementById("btn-digit-invert").addEventListener("click", () => {
    state.digitGrid = state.digitGrid.map((v) => Math.max(0, 16 - v)); drawDigitCanvas();
  });
  document.getElementById("btn-digit-restore").addEventListener("click", () => {
    const idx = Number(document.getElementById("infer-sample-select").value || 0);
    const s = state.samples.find((x) => x.index === idx);
    if (s) { state.digitGrid = [...s.raw_pixels]; drawDigitCanvas(); }
  });
  document.getElementById("infer-sample-select").addEventListener("change", () => {
    const idx = Number(document.getElementById("infer-sample-select").value || 0);
    const s = state.samples.find((x) => x.index === idx);
    if (s) { state.digitGrid = [...s.raw_pixels]; drawDigitCanvas(); }
  });
}

function setupControls() {
  document.getElementById("btn-open-settings").addEventListener("click", () => {
    document.getElementById("settings-drawer").classList.toggle("hidden");
  });
  document.getElementById("btn-close-settings").addEventListener("click", () => {
    document.getElementById("settings-drawer").classList.add("hidden");
  });
  document.getElementById("ui-preset").addEventListener("change", (e) => {
    const p = THEME_PRESETS[e.target.value];
    if (p) applyPalette(p);
  });
  document.getElementById("ui-density").addEventListener("change", (e) => {
    document.body.classList.toggle("density-comfortable", e.target.value === "comfortable");
  });
  document.getElementById("ui-font-scale").addEventListener("input", (e) => {
    document.getElementById("ui-font-val").textContent = Number(e.target.value).toFixed(2);
    document.documentElement.style.setProperty("--font-scale", e.target.value);
  });
  document.getElementById("ui-refresh-ms").addEventListener("input", (e) => {
    document.getElementById("ui-refresh-val").textContent = e.target.value;
  });
  document.getElementById("btn-save-theme").addEventListener("click", async () => {
    const preset = document.getElementById("ui-preset").value;
    const theme = await apiJson("/api/theme", {
      method: "POST",
      body: JSON.stringify({
        preset,
        density: document.getElementById("ui-density").value,
        font_scale: Number(document.getElementById("ui-font-scale").value),
        refresh_ms: Number(document.getElementById("ui-refresh-ms").value),
        palette: THEME_PRESETS[preset],
      }),
    });
    applyTheme(theme);
    toast("Saved UI personalization to theme_config.json", "ok");
  });

  document.querySelectorAll(".profile-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const res = await apiJson("/api/profile", {
        method: "POST", body: JSON.stringify({ profile_id: btn.dataset.profile }),
      });
      toast(`Profile ${btn.dataset.profile} → ${res.selected_candidate.candidate_id}`, res.event.switch_success ? "ok" : "err");
      await refreshAll();
    });
  });

  ["c-lat", "c-mem", "c-eng", "c-acc", "w-acc", "w-lat", "w-mem", "w-eng"].forEach((id) => {
    document.getElementById(id).addEventListener("input", evaluateTunerLive);
  });
  document.getElementById("btn-apply-custom").addEventListener("click", async () => {
    const res = await apiJson("/api/profile/custom", {
      method: "POST", body: JSON.stringify(getTunerPayload()),
    });
    toast(`Applied custom constraints → ${res.selected_candidate.candidate_id}`, res.event.switch_success ? "ok" : "err");
    await refreshAll();
  });

  document.getElementById("policy-select").addEventListener("change", async (e) => {
    await apiJson("/api/policy", { method: "POST", body: JSON.stringify({ policy_id: e.target.value }) });
    await refreshAll();
  });
  document.getElementById("btn-run-6step").addEventListener("click", async () => {
    const res = await apiJson("/api/adaptation/run", { method: "POST" });
    toast(`6-step adaptation complete (${res.steps.length} decisions logged)`, "ok");
    await refreshAll();
  });
  document.getElementById("btn-reset").addEventListener("click", async () => {
    await apiJson("/api/reset", { method: "POST" });
    toast("Event log reset", "ok");
    await refreshAll();
  });
  document.getElementById("btn-auto-demo").addEventListener("click", (e) => {
    const btn = e.target;
    if (state.autoDemoTimer) {
      clearInterval(state.autoDemoTimer); state.autoDemoTimer = null;
      btn.textContent = "Auto-Stress Demo: OFF"; return;
    }
    btn.textContent = "Auto-Stress Demo: ON";
    state.autoDemoTimer = setInterval(async () => {
      const prof = DEMO_SEQUENCE[state.autoDemoStep % DEMO_SEQUENCE.length];
      state.autoDemoStep += 1;
      await apiJson("/api/profile", { method: "POST", body: JSON.stringify({ profile_id: prof }) });
      await refreshAll();
    }, 3500);
  });

  document.getElementById("btn-run-infer").addEventListener("click", async () => {
    const idx = Number(document.getElementById("infer-sample-select").value || 0);
    const batch = Number(document.getElementById("infer-batch").value || 1);
    const compute_mode = document.getElementById("infer-compute-mode").value;
    const sample = state.samples.find((s) => s.index === idx);
    const isModified = sample && state.digitGrid.some((v, i) => Math.abs(v - sample.raw_pixels[i]) > 0.1);
    const payload = isModified
      ? { pixels: state.digitGrid, batch_size: batch, standardize: true, compute_mode }
      : { sample_index: idx, batch_size: batch, compute_mode };
    const res = await apiJson("/api/infer", { method: "POST", body: JSON.stringify(payload) });
    const rec = res.record;
    const pred = Array.isArray(rec.prediction) ? rec.prediction[0] : rec.prediction;
    const conf = Array.isArray(rec.confidence) ? rec.confidence[0] : rec.confidence;
    document.getElementById("infer-result-box").textContent = rec.status === "ok"
      ? `Predicted Digit: ${pred} · Confidence: ${(conf * 100).toFixed(2)}% · Latency: ${rec.latency_ms} ms (${res.compute_mode}) · Candidate: ${rec.candidate_id}`
      : `Error: ${rec.error_message}`;
    document.getElementById("top2-margin-pill").textContent = `Top1-Top2 Margin: ${res.top2_margin != null ? (res.top2_margin * 100).toFixed(1) + "%" : "—"}`;
    renderProbsBars(res.all_probs, pred);
    renderInputStats(res.input_stats);
    renderInferenceHistory(res.recent);
  });

  document.getElementById("btn-run-burst").addEventListener("click", async () => {
    const res = await apiJson("/api/scheduler/burst", {
      method: "POST",
      body: JSON.stringify({
        num_tasks: Number(document.getElementById("burst-count").value || 12),
        deadline_ms: Number(document.getElementById("burst-deadline").value || 2.0),
      }),
    });
    document.getElementById("burst-summary-box").textContent =
      `Executed ${res.tasks_executed} tasks · Throughput: ${res.throughput_tasks_s} tasks/s · Deadline Misses: ${res.deadline_miss_count}`;
    renderSchedulerHistory(res.tasks);
    toast(`EDF burst complete: ${res.deadline_miss_count} misses`, res.deadline_miss_count === 0 ? "ok" : "info");
  });

  document.getElementById("btn-run-lab").addEventListener("click", async () => {
    const data = await apiJson("/api/lab/matrix", {
      method: "POST",
      body: JSON.stringify({
        size: Number(document.getElementById("lab-size").value),
        repeats: Number(document.getElementById("lab-repeats").value),
      }),
    });
    document.querySelector("#lab-table tbody").innerHTML = (data.results || []).map((r) => `<tr>
      <td>${r.label}</td>
      <td class="mono">${r.weight_ram_kb}</td>
      <td class="mono">${r.ratio_vs_fp32}x</td>
      <td class="mono">${r.median_ms}</td>
      <td class="mono">${r.p95_ms}</td>
      <td class="mono">${r.mae_vs_fp32}</td>
      <td class="mono">${r.cosine_sim_vs_fp32}</td>
      <td class="mono">${r.saturation_pct}%</td>
    </tr>`).join("");
  });

  document.getElementById("builder-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = document.getElementById("builder-status");
    status.textContent = "Building & benchmarking...";
    try {
      const [precision, quant_granularity] = document.getElementById("b-prec").value.split(":");
      const res = await apiJson("/api/experiments/build", {
        method: "POST",
        body: JSON.stringify({
          candidate_id: document.getElementById("b-cid").value.trim(),
          architecture_id: document.getElementById("b-arch").value,
          prune_ratio: Number(document.getElementById("b-prune").value) / 100.0,
          fine_tune_epochs: Number(document.getElementById("b-ft").value),
          svd_rank: Number(document.getElementById("b-svd").value) || null,
          precision, quant_granularity,
        }),
      });
      status.textContent = `Registered ${res.candidate.candidate_id} (${res.candidate.validation_accuracy_pct}% val)`;
      toast(`Built ${res.candidate.candidate_id}`, "ok");
      await refreshAll();
    } catch (err) {
      status.textContent = `Error: ${err.message}`;
      toast(err.message, "err");
    }
  });

  document.getElementById("btn-run-bench").addEventListener("click", async () => {
    const cid = document.getElementById("bench-cand-select").value;
    const box = document.getElementById("bench-result-box");
    box.textContent = `Benchmarking ${cid}...`;
    const res = await apiJson("/api/benchmark/run", {
      method: "POST",
      body: JSON.stringify({
        candidate_id: cid,
        warmup_runs: Number(document.getElementById("bench-warmup").value || 5),
        measured_runs: Number(document.getElementById("bench-runs").value || 30),
      }),
    });
    const c = res.candidate;
    box.textContent = `${c.candidate_id} (${c.benchmark_run_id}): val=${c.validation_accuracy_pct}% · med=${c.median_latency_ms}ms · p95=${c.p95_latency_ms}ms · peak=${c.peak_memory_mb}MB`;
    toast(`Benchmark finished for ${cid}`, "ok");
  });

  document.getElementById("btn-run-arch-search").addEventListener("click", async () => {
    const res = await apiJson("/api/arch_search/run", {
      method: "POST",
      body: JSON.stringify({
        max_latency_ms: Number(document.getElementById("as-lat").value || 1.5),
        max_memory_kb: Number(document.getElementById("as-mem").value || 55),
        min_val_acc_pct: Number(document.getElementById("as-acc").value || 95),
      }),
    });
    document.querySelector("#arch-search-table tbody").innerHTML = (res.results || []).map((r) => `<tr>
      <td class="mono">${r.arch_id}</td>
      <td class="mono">[${r.hidden_layers.join(",")}]</td>
      <td class="mono">${r.validation_accuracy_pct}%</td>
      <td class="mono">${r.p95_latency_ms}</td>
      <td class="mono">${r.tensor_memory_kb}</td>
      <td><span class="pill ${r.feasible ? "pill-emerald" : "pill-danger"}">${r.feasible ? "YES" : "NO"}</span></td>
      <td class="mono">${r.feasible ? r.objective_score : r.reject_reasons.join(", ")}</td>
    </tr>`).join("");
    toast(`Arch search complete. Best: ${res.best_arch_id || "none"}`, "ok");
  });

  document.getElementById("btn-run-all-tests").addEventListener("click", async () => {
    for (const tid of ["smoke_test", "adaptation_test", "pytest_suite"]) {
      await runTestProcess(tid);
    }
  });
  document.getElementById("btn-copy-console").addEventListener("click", () => {
    navigator.clipboard.writeText(document.getElementById("test-console-output").textContent);
    toast("Copied console output", "ok");
  });
  document.getElementById("btn-clear-console").addEventListener("click", () => {
    document.getElementById("test-console-output").textContent = "";
    document.getElementById("console-meta-pill").textContent = "Cleared";
  });

  document.getElementById("comp-metric-select").addEventListener("change", drawCompressionImpactChart);
  document.getElementById("pareto-x-axis").addEventListener("change", drawParetoPlot);
  document.getElementById("manifest-search").addEventListener("input", () => renderManifest({ candidates: state.manifest }));

  setupLiveEdgeLab();
}

const WL_DEFAULTS = { prime: 100000, pi_approx: 1000000, matrix: 256, game: 100 };

async function refreshLiveEdgeLab() {
  try {
    const [snapRes, wlRes, evRes] = await Promise.all([
      apiJson("/api/telemetry/snapshot"),
      apiJson("/api/workloads/status"),
      apiJson("/api/evidence/recent?limit=12"),
    ]);
    const monBtn = document.getElementById("btn-toggle-monitor");
    if (monBtn) {
      monBtn.textContent = snapRes.monitoring_active ? "Stop Monitoring" : "Start Monitoring";
      monBtn.dataset.active = snapRes.monitoring_active ? "1" : "0";
    }
    const s = snapRes.snapshot || {};
    const tempTxt = s.temperature_c !== null && s.temperature_c !== undefined ? `${s.temperature_c}°C` : "N/A (unavailable)";
    const thrTxt = s.throttle_flag ? s.throttle_flag : "N/A (unavailable)";
    const snapEl = document.getElementById("live-snap-summary");
    if (snapEl) {
      snapEl.textContent = `CPU: ${s.cpu_percent}% | RAM: ${s.memory_percent}% | Temp: ${tempTxt} | Throttle: ${thrTxt}`;
    }
    const wlEl = document.getElementById("wl-status-line");
    if (wlEl) {
      const rssMb = s.worker_rss_bytes ? `${(s.worker_rss_bytes / (1024 * 1024)).toFixed(2)} MB` : "N/A (unavailable)";
      if (wlRes.running && wlRes.active) {
        wlEl.textContent = `Status: RUNNING (${wlRes.active.workload}, ${wlRes.active.elapsed_seconds}s) | PID: ${wlRes.active.pid} | Worker RSS: ${rssMb}`;
      } else if (wlRes.last_result) {
        const lr = wlRes.last_result;
        const link = lr.output_file ? ` | Saved: ${lr.run_id}` : "";
        wlEl.textContent = `Status: ${lr.status.toUpperCase()} (${lr.workload}, ${lr.elapsed_seconds}s)${link}${lr.error_message ? " | " + lr.error_message : ""}`;
      } else {
        wlEl.textContent = `Status: idle | Worker PID: N/A | Worker RSS: ${rssMb}`;
      }
    }
    const tbody = document.querySelector("#evidence-table tbody");
    if (tbody) {
      const rows = evRes.rows || [];
      tbody.innerHTML = rows.length
        ? rows.map((r) => `<tr>
            <td class="mono">${r.run_id}</td>
            <td class="mono">${r.workload}</td>
            <td><span class="prov-badge ${r.profile_source === "live-derived" ? "prov-measured" : "prov-simulated"}">${r.profile_source}</span></td>
            <td class="mono">${r.cpu_percent ?? "N/A"}</td>
            <td class="mono">${r.memory_percent ?? "N/A"}</td>
            <td class="mono">${r.candidate_before || "none"} &rarr; ${r.candidate_after || "none"}</td>
            <td><span class="pill ${r.inference_status === "success" ? "pill-emerald" : "pill-danger"}">${r.inference_status}</span></td>
            <td class="mono">${r.latency_ms ?? "N/A"}</td>
            <td class="mono">${r.energy_status}</td>
          </tr>`).join("")
        : `<tr><td colspan="9" class="small-status">No live-snapshot evidence rows logged yet.</td></tr>`;
    }
  } catch { /* ignore when disconnected */ }
}

function setupLiveEdgeLab() {
  const monBtn = document.getElementById("btn-toggle-monitor");
  if (monBtn) {
    monBtn.addEventListener("click", async () => {
      const active = monBtn.dataset.active !== "0";
      const res = await apiJson("/api/telemetry/monitor", {
        method: "POST",
        body: JSON.stringify({ action: active ? "stop" : "start" }),
      });
      toast(`Live telemetry monitor ${res.monitoring_active ? "started" : "stopped"}`, "ok");
      await refreshLiveEdgeLab();
    });
  }
  const wlSel = document.getElementById("wl-select");
  const wlInp = document.getElementById("wl-input");
  const gameRow = document.getElementById("wl-game-row");
  if (wlSel && wlInp) {
    wlSel.addEventListener("change", () => {
      wlInp.value = WL_DEFAULTS[wlSel.value] || 100000;
      if (gameRow) gameRow.classList.toggle("hidden", wlSel.value !== "game");
    });
  }
  const startBtn = document.getElementById("btn-wl-start");
  if (startBtn) {
    startBtn.addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/workloads/start", {
          method: "POST",
          body: JSON.stringify({
            workload: wlSel.value,
            input_size: Number(wlInp.value),
            repeats: wlSel.value === "matrix" ? 20 : 1,
            timeout_s: 30,
          }),
        });
        toast(`Started ${res.workload} (run=${res.run_id}${res.pid ? `, pid=${res.pid}` : ""})`, "ok");
        if (res.workload === "game") {
          document.getElementById("wl-game-msg").textContent = res.message;
        }
        await refreshLiveEdgeLab();
      } catch (err) {
        toast(`Workload error: ${err.message}`, "err");
      }
    });
  }
  const stopBtn = document.getElementById("btn-wl-stop");
  if (stopBtn) {
    stopBtn.addEventListener("click", async () => {
      const res = await apiJson("/api/workloads/stop", { method: "POST" });
      toast(`Workload stop: ${res.status}`, "ok");
      await refreshLiveEdgeLab();
    });
  }
  const guessBtn = document.getElementById("btn-wl-guess");
  if (guessBtn) {
    guessBtn.addEventListener("click", async () => {
      try {
        const val = Number(document.getElementById("wl-guess-input").value);
        const res = await apiJson("/api/workloads/game/guess", {
          method: "POST",
          body: JSON.stringify({ guess: val }),
        });
        document.getElementById("wl-game-msg").textContent = `${res.message} (attempts: ${res.attempts})`;
      } catch (err) {
        toast(`Game error: ${err.message}`, "err");
      }
    });
  }
  const adaptBtn = document.getElementById("btn-live-adapt");
  if (adaptBtn) {
    adaptBtn.addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/adaptation/live_step", {
          method: "POST",
          body: JSON.stringify({ workload: wlSel ? wlSel.value : "inference" }),
        });
        const ev = res.evidence || {};
        document.getElementById("live-decision-box").textContent =
          `run=${ev.run_id} | source=${ev.profile_source} (${ev.profile_id}) | ` +
          `${ev.candidate_before || "none"} -> ${ev.candidate_after} | ` +
          `inference=${ev.inference_status} (${ev.latency_ms} ms) | reason=${ev.decision_reason}`;
        toast(`Live snapshot adapted: ${ev.candidate_after}`, "ok");
        await refreshAll();
        await refreshLiveEdgeLab();
      } catch (err) {
        toast(`Live adaptation failed: ${err.message}`, "err");
      }
    });
  }
  setInterval(refreshLiveEdgeLab, 1500);
}

async function loadSamples() {
  try {
    const data = await apiJson("/api/samples?limit=16");
    state.samples = data.samples || [];
    const sel = document.getElementById("infer-sample-select");
    if (sel) {
      sel.innerHTML = state.samples.map((s) => `<option value="${s.index}">Sample #${s.index} (True Digit: ${s.true_label})</option>`).join("");
    }
    if (state.samples.length) {
      state.digitGrid = [...state.samples[0].raw_pixels];
      drawDigitCanvas();
    }
  } catch { /* ignore */ }
}

async function init() {
  setupTabs();
  setupDigitCanvas();
  setupControls();
  try {
    const theme = await apiJson("/api/theme");
    applyTheme(theme);
  } catch {
    state.telemetryTimer = setInterval(pollTelemetryFast, state.refreshMs);
  }
  await refreshAll();
  await refreshLiveEdgeLab();
  await loadSamples();
  await loadTestsList();
  evaluateTunerLive();
  document.getElementById("btn-run-lab").click();
}

init();
