/* SAGE-EDGE Final Dashboard One — Live Client & Interactive Benchmarking Terminal */

const VIEW_META = {
  overview: ["Mission Control", "Self-Adaptive, Energy-Aware Edge AI Framework · AICUXORA 2027 PS-01"],
  terminal: ["Benchmark Terminal", "Interactive CLI for real model benchmarks, NAS, hardware audits & pytest"],
  taskmanager: ["Live Task Manager", "Real-time host CPU, per-core load, RAM, RSS, and inference latency"],
  adaptive: ["Adaptive Intelligence", "What-if constraint budgets, objective weights & live feasibility matrix"],
  compression: ["Compression Lab", "FP32 / FP16 / INT8 / MIXED analysis, Matrix Ops Lab & Pareto frontier"],
  inference: ["Inference & EDF Queue", "Validated live inference console & Priority + EDF workload scheduler"],
  audit: ["Baselines & Audit", "Static vs Fixed vs Adaptive comparison & verifiable artifact manifest"],
};

const state = {
  refreshMs: 1000,
  manifest: [],
  compReport: [],
  autoDemoTimer: null,
  autoDemoStep: 0,
  termHistory: [],
  termHistIdx: -1,
};

const DEMO_SEQUENCE = ["normal", "memory_constrained", "strict_deadline", "low_energy", "extreme_infeasible", "recovery_normal"];

function toast(msg, kind = "info") {
  const wrap = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

function fmtBadge(precision, gran) {
  if (precision === "mixed") return `<span class="fmt-badge fmt-mixed">MIXED</span>`;
  if (precision === "int8") return `<span class="fmt-badge fmt-int8">INT8${gran && gran !== "none" ? " · " + gran : ""}</span>`;
  if (precision === "fp16") return `<span class="fmt-badge fmt-fp16">FP16</span>`;
  return `<span class="fmt-badge fmt-fp32">FP32</span>`;
}

async function apiJson(url, opts = {}) {
  const r = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  return r.json();
}

function setConnected(ok) {
  document.getElementById("heartbeat-dot").className = ok ? "dot dot-live" : "dot dot-dead";
  document.getElementById("heartbeat-label").textContent = ok ? "LIVE" : "OFFLINE";
  document.getElementById("disconnect-banner").classList.toggle("hidden", ok);
}

function updateGauge(fillId, textId, actual, budget, unit) {
  const pct = budget > 0 ? Math.min(100, (actual / budget) * 100) : 100;
  const f = document.getElementById(fillId);
  f.style.width = `${pct.toFixed(1)}%`;
  f.className = "gauge-fill" + (actual > budget ? " danger" : pct > 80 ? " warn" : "");
  document.getElementById(textId).textContent = `${actual} / ${budget} ${unit}`;
}

function renderFeasibility(matrix) {
  const tb = document.querySelector("#feasibility-table tbody");
  if (!tb) return;
  tb.innerHTML = (matrix || []).map((r) => {
    const lm = r.lat_margin_ms >= 0 ? `<span class="margin-pos">+${r.lat_margin_ms}</span>` : `<span class="margin-neg">${r.lat_margin_ms}</span>`;
    const mm = r.mem_margin_kb >= 0 ? `<span class="margin-pos">+${r.mem_margin_kb}</span>` : `<span class="margin-neg">${r.mem_margin_kb}</span>`;
    const em = r.eng_margin_mj >= 0 ? `<span class="margin-pos">+${r.eng_margin_mj}</span>` : `<span class="margin-neg">${r.eng_margin_mj}</span>`;
    return `<tr class="${r.is_active ? "row-active" : ""}">
      <td class="mono"><strong>${r.candidate_id}</strong>${r.is_active ? " ★" : ""}</td>
      <td>${fmtBadge(r.precision, r.quant_granularity)}</td>
      <td><span class="chip ${r.feasible ? "chip-ok" : "chip-bad"}">${r.feasible ? "PASS" : "FAIL"}</span></td>
      <td class="mono">${r.validation_accuracy_pct}%</td>
      <td class="mono">${lm}</td><td class="mono">${mm}</td><td class="mono">${em}</td>
      <td class="mono"><strong>${r.score}</strong></td>
      <td class="small-lbl">${r.violations.length ? r.violations.join(", ") : "OK"}</td>
    </tr>`;
  }).join("");
}

function renderOverview(evts) {
  const c = evts.active_candidate;
  const p = evts.active_profile || { profile_id: "normal", deadline_ms: 1.5, memory_budget_kb: 100, energy_budget_mj: 12 };
  document.getElementById("active-profile-pill").textContent = `profile: ${p.profile_id}`;
  document.getElementById("policy-select").value = evts.active_policy_id || "balanced";

  if (c) {
    document.getElementById("hero-candidate-id").textContent = c.candidate_id;
    document.getElementById("hero-format-badge").outerHTML = fmtBadge(c.precision, c.quant_granularity).replace('class="fmt-badge', 'id="hero-format-badge" class="fmt-badge');
    document.getElementById("hero-method-tag").textContent = `${c.compression_method} · ${c.architecture_id}`;
    const rep = state.compReport.find((r) => r.candidate_id === c.candidate_id);
    document.getElementById("hero-delta-pill").textContent = rep ? `${rep.compression_ratio_x}x RAM · ${rep.speedup_x}x speed` : `${c.compression_ratio_vs_fp32}x RAM`;
    document.getElementById("hero-val-acc").textContent = `${c.validation_accuracy_pct}%`;
    document.getElementById("hero-tensor-kb").textContent = `${c.tensor_memory_kb} KB`;
    document.getElementById("hero-macs").textContent = c.mac_count.toLocaleString();
    document.getElementById("hero-energy").textContent = `${c.energy_per_inference_mj} mJ`;

    const lm = document.getElementById("hero-layer-map");
    lm.innerHTML = (c.layers_meta || []).map((m) => `<span class="layer-chip mono">L${m.idx}: ${m.precision.toUpperCase()}</span>`).join(`<span class="small-lbl">→</span>`);

    const last = evts.events && evts.events[0];
    document.getElementById("hero-live-lat").textContent = `${last && last.live_inference_ms != null ? last.live_inference_ms : c.median_latency_ms} ms`;
    const banner = document.getElementById("hero-switch-banner");
    if (last) {
      banner.textContent = last.switch_reason;
      banner.className = last.switch_success ? "reason-banner" : "reason-banner danger";
    }
    updateGauge("gauge-lat-fill", "gauge-lat-text", Number(c.p95_latency_ms), Number(p.deadline_ms), "ms");
    updateGauge("gauge-mem-fill", "gauge-mem-text", Number(c.tensor_memory_kb), Number(p.memory_budget_kb), "KB");
    updateGauge("gauge-eng-fill", "gauge-eng-text", Number(c.energy_per_inference_mj), Number(p.energy_budget_mj), "mJ");
  }

  renderFeasibility(evts.feasibility_matrix || []);
  const cd = evts.cooldown_state || {};
  document.getElementById("cooldown-pill").textContent = `Cooldown: ${cd.steps_since_switch ?? 0}/${cd.cooldown_steps ?? 1}`;
  const list = evts.events || [];
  document.getElementById("events-count-pill").textContent = `${list.length} events`;
  document.querySelector("#events-table tbody").innerHTML = list.slice(0, 25).map((e) => `<tr>
    <td class="mono">${(e.timestamp || "").slice(11, 19)}</td>
    <td>${e.profile_id}</td><td>${e.policy_id}</td>
    <td class="mono">${e.previous_candidate_id && e.previous_candidate_id !== e.selected_candidate_id ? `${e.previous_candidate_id} → ${e.selected_candidate_id}` : (e.selected_candidate_id || "—")}</td>
    <td>${fmtBadge(e.precision, "")}</td>
    <td class="mono">${e.live_inference_ms ?? "—"}</td>
    <td><span class="chip ${e.switch_success ? "chip-ok" : "chip-bad"}">${e.switch_success ? "OK" : "FAIL"}</span></td>
    <td>${e.switch_reason}</td>
  </tr>`).join("");

  renderScheduler(evts.scheduler_history || []);
}

function drawSpark(id, vals, color, maxVal = null) {
  const c = document.getElementById(id);
  if (!c) return;
  const ctx = c.getContext("2d"), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const nums = vals.filter((v) => typeof v === "number" && !Number.isNaN(v));
  if (!nums.length) return;
  const hi = maxVal ?? Math.max(...nums, 1);
  const pts = vals.map((v, i) => [(i / Math.max(1, vals.length - 1)) * (w - 8) + 4, h - 6 - (Math.max(0, Math.min(1, (v || 0) / (hi || 1))) * (h - 14))]);
  ctx.fillStyle = color + "26";
  ctx.beginPath(); ctx.moveTo(pts[0][0], h); pts.forEach(([x, y]) => ctx.lineTo(x, y)); ctx.lineTo(pts[pts.length - 1][0], h); ctx.closePath(); ctx.fill();
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath(); pts.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke();
}

function renderTelemetry(data) {
  const h = data.host || {}, l = data.latest || {}, hist = data.history || [];
  document.getElementById("sidebar-host").textContent = `${h.target_label || "Host"} · ${h.logical_cores || "?"}c`;
  document.getElementById("tm-host-label").textContent = `${h.os} ${h.machine} · py${h.python_version}`;
  document.getElementById("tm-cpu-val").textContent = `${l.cpu_percent ?? "—"}%`;
  document.getElementById("tm-ram-val").textContent = `${l.ram_used_mb ?? "—"} MB`;
  document.getElementById("tm-rss-val").textContent = `${l.process_rss_mb ?? "—"} MB`;
  document.getElementById("tm-lat-val").textContent = l.active_inference_ms != null ? `${l.active_inference_ms} ms` : "unavailable";
  drawSpark("spark-cpu", hist.map((s) => s.cpu_percent), "#A3B86A", 100);
  drawSpark("spark-ram", hist.map((s) => s.ram_used_mb), "#43C98B", l.ram_total_mb || 1000);
  drawSpark("spark-rss", hist.map((s) => s.process_rss_mb), "#E9AD48");
  drawSpark("spark-lat", hist.map((s) => s.active_inference_ms ?? 0), "#60A5FA");

  document.getElementById("per-core-grid").innerHTML = (l.per_core_percent || []).map((pct, i) => `
    <div class="core-box"><div class="core-top"><span>C${i}</span><span class="mono">${pct}%</span></div>
    <div class="core-track"><div class="core-fill" style="width:${pct}%"></div></div></div>`).join("");

  document.getElementById("tm-freq").textContent = l.cpu_freq_mhz === "unavailable" ? "unavailable" : `${l.cpu_freq_mhz} MHz`;
  document.getElementById("tm-temp").textContent = l.cpu_temp_c === "unavailable" ? "unavailable" : `${l.cpu_temp_c} °C`;
  document.getElementById("tm-ram-avail").textContent = `${l.ram_available_mb ?? "—"} MB`;
  document.getElementById("tm-swap").textContent = l.swap_used_mb === "unavailable" ? "unavailable" : `${l.swap_used_mb} MB`;
  document.getElementById("tm-threads").textContent = String(l.thread_count ?? "—");
  document.getElementById("tm-disk").textContent = `${l.disk_read_mb_s}/${l.disk_write_mb_s} MB/s`;
  document.getElementById("tm-net").textContent = `${l.net_sent_kb_s}/${l.net_recv_kb_s} KB/s`;
  document.getElementById("tm-uptime").textContent = `${Math.round((l.uptime_s || 0) / 60)} min`;
  document.getElementById("tm-tput").textContent = l.throughput_samples_s != null ? `${l.throughput_samples_s}/s` : "—";
  document.getElementById("tm-misses").textContent = String(l.deadline_misses ?? 0);
}

function drawCompChart() {
  const c = document.getElementById("comp-impact-canvas");
  if (!c || !state.compReport.length) return;
  const metric = document.getElementById("comp-metric-select").value;
  const ctx = c.getContext("2d"), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const rows = state.compReport;
  const maxV = Math.max(...rows.map((r) => Number(r[metric])), 0.001);
  const padL = 220, padR = 110, rowH = (h - 20) / rows.length;
  const colors = { fp32: "#60A5FA", fp16: "#E9AD48", int8: "#43C98B", mixed: "#A3B86A" };
  rows.forEach((r, i) => {
    const val = Number(r[metric]), y = 10 + i * rowH, bw = Math.max(4, (val / maxV) * (w - padL - padR));
    ctx.fillStyle = "#E8EEE9"; ctx.font = "11px monospace"; ctx.fillText(r.candidate_id, 10, y + rowH * 0.62);
    ctx.fillStyle = colors[r.precision] || "#A3B86A"; ctx.fillRect(padL, y + 4, bw, rowH - 10);
    ctx.fillStyle = "#8D9990"; ctx.fillText(String(val), padL + bw + 8, y + rowH * 0.62);
  });
}

function drawPareto() {
  const c = document.getElementById("pareto-canvas");
  if (!c || !state.manifest.length) return;
  const xk = document.getElementById("pareto-x-axis").value;
  const ctx = c.getContext("2d"), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 54, r: 140, t: 18, b: 36 };
  const xs = state.manifest.map((m) => Number(m[xk])), ys = state.manifest.map((m) => Number(m.validation_accuracy_pct));
  const x0 = Math.min(...xs) * 0.85, x1 = Math.max(...xs) * 1.1 || 1;
  const y0 = Math.max(0, Math.min(...ys) - 1.5), y1 = Math.min(100, Math.max(...ys) + 0.8);
  ctx.strokeStyle = "#2B322F"; ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  const colors = { fp32: "#60A5FA", fp16: "#E9AD48", int8: "#43C98B", mixed: "#A3B86A" };
  state.manifest.forEach((m) => {
    const px = pad.l + ((Number(m[xk]) - x0) / (x1 - x0 || 1)) * (w - pad.l - pad.r);
    const py = h - pad.b - ((Number(m.validation_accuracy_pct) - y0) / (y1 - y0 || 1)) * (h - pad.t - pad.b);
    ctx.fillStyle = colors[m.precision] || "#A3B86A";
    ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#E8EEE9"; ctx.font = "10px monospace"; ctx.fillText(m.candidate_id, px + 8, py + 3);
  });
}

function renderManifest(d) {
  state.manifest = d.candidates || [];
  const q = (document.getElementById("manifest-search").value || "").toLowerCase();
  const filt = state.manifest.filter((c) => c.candidate_id.toLowerCase().includes(q) || c.precision.toLowerCase().includes(q));
  document.querySelector("#manifest-table tbody").innerHTML = filt.map((c) => `<tr>
    <td class="mono">${c.candidate_id}</td><td>${c.compression_method}</td><td>${fmtBadge(c.precision, c.quant_granularity)}</td>
    <td class="mono">${c.validation_accuracy_pct}%</td><td class="mono">${c.test_accuracy_pct}%</td>
    <td class="mono">${c.median_latency_ms}/${c.p95_latency_ms}</td><td class="mono">${c.tensor_memory_kb}</td>
    <td class="mono">${c.artifact_size_kb}</td><td class="mono">${c.compression_ratio_vs_fp32}x</td>
    <td class="mono">${c.mac_count.toLocaleString()}</td><td class="mono">${c.sha256_short}</td>
  </tr>`).join("");
  drawPareto();
}

function renderBaselines(d) {
  document.querySelector("#baselines-table tbody").innerHTML = (d.rows || []).map((r) => `<tr>
    <td><strong>${r.strategy}</strong></td><td class="mono">${r.avg_test_accuracy_pct}%</td>
    <td class="mono">${r.total_median_latency_ms}</td><td class="mono">${r.total_est_energy_mj}</td>
    <td class="mono">${r.deadline_misses}</td><td class="mono">${r.memory_violations}</td><td class="mono">${r.auto_switches}</td>
  </tr>`).join("");
}

function renderScheduler(tasks) {
  document.querySelector("#scheduler-table tbody").innerHTML = (tasks || []).slice(0, 15).map((t) => `<tr>
    <td class="mono">${t.task_id}</td><td class="mono">P${t.priority}</td><td class="mono">${t.deadline_ms}</td>
    <td class="mono">${t.selected_candidate || "—"}</td><td class="mono">${t.latency_ms ?? "—"}</td>
    <td><span class="chip ${t.deadline_met ? "chip-ok" : "chip-bad"}">${t.deadline_met ? "MET" : "MISS"}</span></td>
  </tr>`).join("");
}

/* ---- Interactive Benchmarking Terminal ---- */
async function execTerminalCommand(raw) {
  const cmd = raw.trim();
  if (!cmd) return;
  const out = document.getElementById("term-output");
  const st = document.getElementById("term-status-pill");
  if (cmd.toLowerCase() === "clear") { out.textContent = ""; return; }
  state.termHistory.unshift(cmd);
  state.termHistIdx = -1;
  out.textContent += `\nsage-edge@node:~$ ${cmd}\n`;
  st.textContent = "RUNNING..."; st.className = "chip chip-sim mono";
  try {
    const res = await apiJson("/api/terminal/run", { method: "POST", body: JSON.stringify({ command: cmd }) });
    out.textContent += `${res.output}\n[${res.status} · exit=${res.exit_code} · ${res.duration_ms} ms]\n`;
    st.textContent = `${res.status} (${res.duration_ms}ms)`;
    st.className = `chip mono ${res.exit_code === 0 ? "chip-ok" : "chip-bad"}`;
  } catch (err) {
    out.textContent += `Error: ${err.message}\n`;
    st.textContent = "ERROR"; st.className = "chip chip-bad mono";
  }
  out.scrollTop = out.scrollHeight;
}

async function refreshAll() {
  try {
    const [tel, evts, man, base, rep] = await Promise.all([
      apiJson("/api/telemetry"), apiJson("/api/events"), apiJson("/api/manifest"),
      apiJson("/api/baselines"), apiJson("/api/compression/report"),
    ]);
    state.compReport = rep.rows || [];
    setConnected(true);
    renderTelemetry(tel); renderOverview(evts); renderManifest(man); renderBaselines(base); drawCompChart();
  } catch { setConnected(false); }
}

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

async function evalTuner() {
  ["c-lat", "c-mem", "c-eng", "c-acc", "w-acc", "w-lat", "w-mem", "w-eng"].forEach((id) => {
    document.getElementById(`${id}-val`).textContent = document.getElementById(id).value;
  });
  try {
    const res = await apiJson("/api/evaluate_constraints", { method: "POST", body: JSON.stringify(getTunerPayload()) });
    document.getElementById("tuner-rec-pill").textContent = res.recommended_candidate_id ? `Recommended: ${res.recommended_candidate_id}` : "NONE (Infeasible)";
    renderFeasibility(res.matrix);
  } catch {}
}

function setup() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.tab;
      document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${id}`));
      const [t, s] = VIEW_META[id] || ["SAGE-EDGE", ""];
      document.getElementById("view-title").textContent = t;
      document.getElementById("view-subtitle").textContent = s;
      if (id === "compression") { drawCompChart(); drawPareto(); }
      if (id === "terminal") document.getElementById("term-input").focus();
    });
  });

  document.getElementById("term-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = document.getElementById("term-input");
    execTerminalCommand(inp.value); inp.value = "";
  });
  document.getElementById("term-input").addEventListener("keydown", (e) => {
    if (e.key === "ArrowUp" && state.termHistory.length) {
      state.termHistIdx = Math.min(state.termHistory.length - 1, state.termHistIdx + 1);
      e.target.value = state.termHistory[state.termHistIdx];
    } else if (e.key === "ArrowDown") {
      state.termHistIdx = Math.max(-1, state.termHistIdx - 1);
      e.target.value = state.termHistIdx >= 0 ? state.termHistory[state.termHistIdx] : "";
    }
  });
  document.querySelectorAll(".chip-btn").forEach((b) => b.addEventListener("click", () => execTerminalCommand(b.dataset.cmd)));
  document.getElementById("btn-term-clear").addEventListener("click", () => { document.getElementById("term-output").textContent = ""; });
  document.getElementById("btn-term-copy").addEventListener("click", () => {
    navigator.clipboard.writeText(document.getElementById("term-output").textContent); toast("Terminal log copied", "ok");
  });

  document.querySelectorAll(".profile-btn").forEach((b) => b.addEventListener("click", async () => {
    const r = await apiJson("/api/profile", { method: "POST", body: JSON.stringify({ profile_id: b.dataset.profile }) });
    toast(`${b.dataset.profile} → ${r.selected_candidate.candidate_id}`, r.event.switch_success ? "ok" : "err");
    refreshAll();
  }));
  document.getElementById("policy-select").addEventListener("change", async (e) => {
    await apiJson("/api/policy", { method: "POST", body: JSON.stringify({ policy_id: e.target.value }) }); refreshAll();
  });
  document.getElementById("btn-run-6step").addEventListener("click", async () => {
    await apiJson("/api/adaptation/run", { method: "POST" }); toast("6-step adaptation complete", "ok"); refreshAll();
  });
  document.getElementById("btn-reset").addEventListener("click", async () => {
    await apiJson("/api/reset", { method: "POST" }); toast("Log reset", "ok"); refreshAll();
  });
  document.getElementById("btn-auto-demo").addEventListener("click", (e) => {
    if (state.autoDemoTimer) { clearInterval(state.autoDemoTimer); state.autoDemoTimer = null; e.target.textContent = "Auto-Demo: OFF"; return; }
    e.target.textContent = "Auto-Demo: ON";
    state.autoDemoTimer = setInterval(async () => {
      const p = DEMO_SEQUENCE[state.autoDemoStep++ % DEMO_SEQUENCE.length];
      await apiJson("/api/profile", { method: "POST", body: JSON.stringify({ profile_id: p }) }); refreshAll();
    }, 3000);
  });

  ["c-lat", "c-mem", "c-eng", "c-acc", "w-acc", "w-lat", "w-mem", "w-eng"].forEach((id) => document.getElementById(id).addEventListener("input", evalTuner));
  document.getElementById("btn-apply-custom").addEventListener("click", async () => {
    const r = await apiJson("/api/profile/custom", { method: "POST", body: JSON.stringify(getTunerPayload()) });
    toast(`Applied → ${r.selected_candidate.candidate_id}`, r.event.switch_success ? "ok" : "err"); refreshAll();
  });

  document.getElementById("btn-run-lab").addEventListener("click", async () => {
    const d = await apiJson("/api/lab/matrix", { method: "POST", body: JSON.stringify({ size: Number(document.getElementById("lab-size").value), repeats: Number(document.getElementById("lab-repeats").value) }) });
    document.querySelector("#lab-table tbody").innerHTML = (d.results || []).map((r) => `<tr>
      <td>${r.label}</td><td class="mono">${r.weight_ram_kb}</td><td class="mono">${r.ratio_vs_fp32}x</td>
      <td class="mono">${r.median_ms}</td><td class="mono">${r.p95_ms}</td><td class="mono">${r.mae_vs_fp32}</td><td class="mono">${r.cosine_sim_vs_fp32}</td>
    </tr>`).join("");
  });

  document.getElementById("builder-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const st = document.getElementById("builder-status"); st.textContent = "Building...";
    try {
      const [precision, quant_granularity] = document.getElementById("b-prec").value.split(":");
      const r = await apiJson("/api/experiments/build", { method: "POST", body: JSON.stringify({
        candidate_id: document.getElementById("b-cid").value.trim(), architecture_id: document.getElementById("b-arch").value,
        prune_ratio: Number(document.getElementById("b-prune").value) / 100, fine_tune_epochs: Number(document.getElementById("b-ft").value),
        precision, quant_granularity,
      }) });
      st.textContent = `Built ${r.candidate.candidate_id}`; toast(`Built ${r.candidate.candidate_id}`, "ok"); refreshAll();
    } catch (err) { st.textContent = err.message; toast(err.message, "err"); }
  });

  document.getElementById("btn-run-infer").addEventListener("click", async () => {
    const r = await apiJson("/api/infer", { method: "POST", body: JSON.stringify({
      sample_index: Number(document.getElementById("infer-sample-select").value || 0),
      batch_size: Number(document.getElementById("infer-batch").value || 1),
      compute_mode: document.getElementById("infer-compute-mode").value,
    }) });
    const rec = r.record, pred = Array.isArray(rec.prediction) ? rec.prediction[0] : rec.prediction;
    const conf = Array.isArray(rec.confidence) ? rec.confidence[0] : rec.confidence;
    document.getElementById("infer-result-box").textContent = rec.status === "ok"
      ? `Predicted: ${pred} · Confidence: ${(conf*100).toFixed(2)}% · Latency: ${rec.latency_ms} ms · ${rec.candidate_id}`
      : `Error: ${rec.error_message}`;
    document.getElementById("probs-bars").innerHTML = (r.all_probs || []).map((p, i) => `
      <div class="prob-row"><span class="mono">D${i}</span>
      <div class="prob-track"><div class="prob-fill ${i === pred ? "top1" : ""}" style="width:${p*100}%"></div></div>
      <span class="mono">${(p*100).toFixed(1)}%</span></div>`).join("");
  });

  document.getElementById("btn-run-burst").addEventListener("click", async () => {
    const r = await apiJson("/api/scheduler/burst", { method: "POST", body: JSON.stringify({
      num_tasks: Number(document.getElementById("burst-count").value || 12),
      deadline_ms: Number(document.getElementById("burst-deadline").value || 2),
    }) });
    document.getElementById("burst-summary-box").textContent = `Executed ${r.tasks_executed} · Throughput: ${r.throughput_tasks_s}/s · Misses: ${r.deadline_miss_count}`;
    renderScheduler(r.tasks);
  });

  document.getElementById("comp-metric-select").addEventListener("change", drawCompChart);
  document.getElementById("pareto-x-axis").addEventListener("change", drawPareto);
  document.getElementById("manifest-search").addEventListener("input", () => renderManifest({ candidates: state.manifest }));
}

async function init() {
  setup();
  await refreshAll();
  try {
    const s = await apiJson("/api/samples?limit=12");
    document.getElementById("infer-sample-select").innerHTML = (s.samples || []).map((x) => `<option value="${x.index}">Sample #${x.index} (True: ${x.true_label})</option>`).join("");
  } catch {}
  document.getElementById("btn-run-lab").click();
  setInterval(async () => {
    try { renderTelemetry(await apiJson("/api/telemetry")); setConnected(true); } catch { setConnected(false); }
  }, state.refreshMs);
}

init();
