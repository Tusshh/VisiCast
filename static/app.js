const DEFAULTS = {
  temperature_c: 16.8,
  apparent_temperature_c: 16.8,
  humidity_pct: 68,
  wind_speed_ms: 7.2,
  pressure_hpa: 1008,
  hour: 12,
  month: 5,
  day_of_month: 15,
  wind_bearing_deg: 240,
  precipitation: 0,
  vis_lag1: 15.0,
  vis_lag2: 15.5,
  vis_lag3: 15.5,
  precip_lag1: 0,
  temp_delta1: 0,
  rh_delta1: 0,
  pres_delta1: 0,
  spread_delta1: 0,
  wind_delta1: 0,
};

const PRESETS = [
  { label: "Clear Day", temperature_c: 20, apparent_temperature_c: 20, humidity_pct: 40, wind_speed_ms: 3, pressure_hpa: 1025, hour: 14, month: 6, day_of_month: 20, wind_bearing_deg: 210, precipitation: 0, vis_lag1: 16.1, vis_lag2: 16.1, vis_lag3: 16.1, precip_lag1: 0, temp_delta1: 1.2, rh_delta1: -4, pres_delta1: 0.5, spread_delta1: 1.4, wind_delta1: 0 },
  { label: "Hot & Dry", temperature_c: 35, apparent_temperature_c: 33.8, humidity_pct: 20, wind_speed_ms: 4, pressure_hpa: 1018, hour: 15, month: 7, day_of_month: 15, wind_bearing_deg: 180, precipitation: 0, vis_lag1: 16.0, vis_lag2: 16.0, vis_lag3: 16.0, precip_lag1: 0, temp_delta1: 1.5, rh_delta1: -3, pres_delta1: -0.5, spread_delta1: 1.8, wind_delta1: 0.5 },
  { label: "Misty Morning", temperature_c: 10, apparent_temperature_c: 8.6, humidity_pct: 85, wind_speed_ms: 2, pressure_hpa: 1010, hour: 6, month: 10, day_of_month: 15, wind_bearing_deg: 90, precipitation: 0, vis_lag1: 7.2, vis_lag2: 8.0, vis_lag3: 8.6, precip_lag1: 0, temp_delta1: -0.8, rh_delta1: 4, pres_delta1: -0.5, spread_delta1: -0.7, wind_delta1: -0.5 },
  { label: "Snowy", temperature_c: -5, apparent_temperature_c: -11.1, humidity_pct: 80, wind_speed_ms: 5, pressure_hpa: 1025, hour: 9, month: 1, day_of_month: 15, wind_bearing_deg: 350, precipitation: 1, vis_lag1: 4.5, vis_lag2: 5.2, vis_lag3: 6.0, precip_lag1: 1, temp_delta1: -0.5, rh_delta1: 3, pres_delta1: -1.0, spread_delta1: -0.4, wind_delta1: 1.0 },
  { label: "Dense Fog", temperature_c: 2, apparent_temperature_c: 2, humidity_pct: 98, wind_speed_ms: 0.5, pressure_hpa: 1000, hour: 6, month: 12, day_of_month: 15, wind_bearing_deg: 110, precipitation: 0, vis_lag1: 1.2, vis_lag2: 1.8, vis_lag3: 2.5, precip_lag1: 0, temp_delta1: -1.0, rh_delta1: 2, pres_delta1: 0, spread_delta1: -0.5, wind_delta1: -0.3 },
  { label: "Thunderstorm", temperature_c: 18, apparent_temperature_c: 18, humidity_pct: 96, wind_speed_ms: 12, pressure_hpa: 985, hour: 17, month: 6, day_of_month: 18, wind_bearing_deg: 290, precipitation: 1, vis_lag1: 4.2, vis_lag2: 6.8, vis_lag3: 9.5, precip_lag1: 1, temp_delta1: -3.5, rh_delta1: 14, pres_delta1: -3.5, spread_delta1: -2.8, wind_delta1: 5.0 },
  { label: "Dust Storm", temperature_c: 30, apparent_temperature_c: 29, humidity_pct: 15, wind_speed_ms: 18, pressure_hpa: 1000, hour: 14, month: 8, day_of_month: 10, wind_bearing_deg: 150, precipitation: 0, vis_lag1: 11.0, vis_lag2: 12.0, vis_lag3: 13.5, precip_lag1: 0, temp_delta1: 0.5, rh_delta1: -2, pres_delta1: -2.0, spread_delta1: 0.9, wind_delta1: 4.5 },
];

const ARC_LEN = 333;
let appMetrics = null;

function computeDewpoint(t, rh) {
  const a = 17.625, b = 243.04;
  const r = Math.max(1, Math.min(100, rh)) / 100;
  const g = Math.log(r) + (a * t) / (b + t);
  return (b * g) / (a - g);
}

function degToCompass(deg) {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const idx = Math.round((((deg % 360) + 360) % 360) / 45) % 8;
  return dirs[idx];
}

function updateLiveDerived() {
  const t = parseFloat(document.getElementById("in-temp").value) || 0;
  const rh = parseFloat(document.getElementById("in-humidity").value) || 1;
  const dp = computeDewpoint(t, rh);
  const spread = Math.max(0, t - dp);
  document.getElementById("live-dp").textContent = `${dp.toFixed(1)} °C`;
  document.getElementById("live-spread").textContent = `${spread.toFixed(1)} °C`;

  const deg = parseFloat(document.getElementById("in-bearing").value) || 0;
  document.getElementById("compass-dir").textContent = degToCompass(deg);
  document.getElementById("compass-arrow").style.transform = `rotate(${deg}deg)`;
}

function setInputs(obj) {
  const map = {
    "in-temp": obj.temperature_c,
    "in-apparent": obj.apparent_temperature_c ?? obj.temperature_c,
    "in-humidity": obj.humidity_pct,
    "in-wind": obj.wind_speed_ms,
    "in-pressure": obj.pressure_hpa,
    "in-hour": obj.hour,
    "in-month": obj.month,
    "in-day": obj.day_of_month,
    "in-bearing": obj.wind_bearing_deg,
    "in-precip": obj.precipitation !== undefined ? String(obj.precipitation) : undefined,
    "in-lag1": obj.vis_lag1,
    "in-lag2": obj.vis_lag2,
    "in-lag3": obj.vis_lag3 ?? obj.vis_lag2,
    "in-precip-lag1": obj.precip_lag1 !== undefined ? String(obj.precip_lag1) : undefined,
    "in-dt": obj.temp_delta1,
    "in-drh": obj.rh_delta1,
    "in-dpres": obj.pres_delta1,
    "in-dspread": obj.spread_delta1,
    "in-dwind": obj.wind_delta1,
  };
  Object.entries(map).forEach(([id, val]) => {
    const el = document.getElementById(id);
    if (el && val !== undefined) el.value = val;
  });
  updateLiveDerived();
}

function toggleLagSection() {
  const mk = document.getElementById("tabular-model-select").value;
  const sec = document.getElementById("lag-inputs-section");
  if (sec) sec.style.display = mk === "nowcast_8km" ? "block" : "none";
}

function updateKpiStrip(modelKey) {
  const m = appMetrics?.tabular?.models?.[modelKey];
  if (!m) return;
  const s1 = m.stage1_classifier;
  const e2e = m.end_to_end_pipeline;
  const tmp = m.temporal_2015_2016_holdout;
  document.getElementById("kpi-acc").textContent = `${(s1.accuracy * 100).toFixed(2)}%`;
  document.getElementById("kpi-split").textContent = `${m.test_samples.toLocaleString()} test rows · F1 ${s1.f1_reduced.toFixed(3)}`;
  document.getElementById("kpi-auc").textContent = s1.roc_auc.toFixed(4);
  document.getElementById("kpi-mae").textContent = `${e2e.mae_km.toFixed(3)} km`;
  document.getElementById("kpi-r2").textContent = `R² ${e2e.r2.toFixed(4)} · RMSE ${e2e.rmse_km.toFixed(2)}`;
  document.getElementById("kpi-temp").textContent = tmp ? `${(tmp.accuracy * 100).toFixed(2)}%` : "—";
  document.getElementById("kpi-feats").textContent = `${m.feature_count} features · ${m.best_n_estimators?.stage1_classifier ?? "—"} trees`;
  document.getElementById("fi-model-label").textContent = m.model;

  const imp = m.feature_importance || {};
  const entries = Object.entries(imp).map(([k, v]) => [k.replace(/_/g, " "), v]);
  renderBarList("tab-feat-imp", entries, Math.max(0.01, ...entries.map((x) => x[1])));
}

function updateHorizon(visKm) {
  const skyTop = document.getElementById("sky-top");
  const skyBot = document.getElementById("sky-bot");
  const sun = document.getElementById("horizon-sun");
  const clouds = document.getElementById("horizon-clouds");
  const fog = document.getElementById("fog-layer");
  const caption = document.getElementById("horizon-caption");

  if (visKm >= 8.0) {
    skyTop.setAttribute("stop-color", "#0284c7");
    skyBot.setAttribute("stop-color", "#bae6fd");
    sun.setAttribute("opacity", "0.95");
    clouds.setAttribute("opacity", "0.5");
    fog.setAttribute("opacity", visKm >= 12 ? "0.03" : "0.14");
    caption.textContent = "CLEAR HORIZON";
  } else if (visKm >= 4.0) {
    skyTop.setAttribute("stop-color", "#475569");
    skyBot.setAttribute("stop-color", "#cbd5e1");
    sun.setAttribute("opacity", "0.35");
    clouds.setAttribute("opacity", "0.25");
    fog.setAttribute("opacity", "0.52");
    caption.textContent = "HAZY · REDUCED VISIBILITY";
  } else {
    skyTop.setAttribute("stop-color", "#334155");
    skyBot.setAttribute("stop-color", "#94a3b8");
    sun.setAttribute("opacity", "0.1");
    clouds.setAttribute("opacity", "0.1");
    fog.setAttribute("opacity", "0.84");
    caption.textContent = "DENSE FOG · LOW VISIBILITY";
  }
}

function updateGauge(visKm, thrKm) {
  const frac = Math.max(0, Math.min(1, visKm / 16.1));
  const arc = document.getElementById("gauge-arc");
  arc.style.strokeDashoffset = (ARC_LEN * (1 - frac)).toFixed(1);
  arc.style.stroke = visKm >= 8.0 ? "#059669" : visKm >= 4.0 ? "#d97706" : "#e11d48";

  const thrFrac = Math.max(0, Math.min(1, thrKm / 16.1));
  const angle = Math.PI * (1 - thrFrac);
  const cx = 130, cy = 130;
  const x1 = cx + 96 * Math.cos(angle);
  const y1 = cy - 96 * Math.sin(angle);
  const x2 = cx + 116 * Math.cos(angle);
  const y2 = cy - 116 * Math.sin(angle);
  const line = document.getElementById("gauge-thr-line");
  line.setAttribute("x1", x1.toFixed(1));
  line.setAttribute("y1", y1.toFixed(1));
  line.setAttribute("x2", x2.toFixed(1));
  line.setAttribute("y2", y2.toFixed(1));
  const txt = document.getElementById("gauge-thr-text");
  txt.setAttribute("x", (cx + 125 * Math.cos(angle)).toFixed(1));
  txt.setAttribute("y", Math.max(10, cy - 122 * Math.sin(angle)).toFixed(1));
  txt.textContent = `${thrKm} km`;
}

function collectPayload() {
  return {
    model: document.getElementById("tabular-model-select").value,
    temperature_c: parseFloat(document.getElementById("in-temp").value),
    apparent_temperature_c: parseFloat(document.getElementById("in-apparent").value),
    humidity_pct: parseFloat(document.getElementById("in-humidity").value),
    wind_speed_ms: parseFloat(document.getElementById("in-wind").value),
    pressure_hpa: parseFloat(document.getElementById("in-pressure").value),
    hour: parseInt(document.getElementById("in-hour").value, 10),
    month: parseInt(document.getElementById("in-month").value, 10),
    day_of_month: parseInt(document.getElementById("in-day").value, 10),
    wind_bearing_deg: parseFloat(document.getElementById("in-bearing").value),
    precipitation: parseInt(document.getElementById("in-precip").value, 10),
    vis_lag1: parseFloat(document.getElementById("in-lag1").value),
    vis_lag2: parseFloat(document.getElementById("in-lag2").value),
    vis_lag3: parseFloat(document.getElementById("in-lag3").value),
    precip_lag1: parseInt(document.getElementById("in-precip-lag1").value, 10),
    temp_delta1: parseFloat(document.getElementById("in-dt").value),
    rh_delta1: parseFloat(document.getElementById("in-drh").value),
    pres_delta1: parseFloat(document.getElementById("in-dpres").value),
    spread_delta1: parseFloat(document.getElementById("in-dspread").value),
    wind_delta1: parseFloat(document.getElementById("in-dwind").value),
  };
}

async function runTabularPrediction() {
  const errEl = document.getElementById("tabular-error");
  const btn = document.getElementById("btn-predict");
  errEl.hidden = true;
  btn.disabled = true;
  const origHtml = btn.innerHTML;
  btn.textContent = "Computing…";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectPayload()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || data.detail || "Prediction failed.");

    const thrKm = data.threshold_km ?? 8.0;
    document.getElementById("res-vis").textContent = data.visibility_km.toFixed(2);
    document.getElementById("res-conf").textContent = `${data.confidence_pct.toFixed(1)}% confidence`;
    document.getElementById("res-condition").textContent = data.condition;
    document.getElementById("res-clear-prob").textContent = `${data.clear_prob_pct.toFixed(1)}%`;
    document.getElementById("res-red-prob").textContent = `${data.reduced_prob_pct.toFixed(1)}%`;
    document.getElementById("bar-clear").style.width = `${data.clear_prob_pct}%`;
    document.getElementById("bar-red").style.width = `${data.reduced_prob_pct}%`;
    document.getElementById("res-advisory").innerHTML = `<strong>${data.risk_level}:</strong> ${data.advisory}`;

    const warnEl = document.getElementById("res-warnings");
    if (warnEl) {
      const warns = Array.isArray(data.warnings) ? data.warnings : [];
      if (warns.length > 0) {
        warnEl.innerHTML = `<ul>${warns.map((w) => `<li>${w.replace(/</g, "&lt;").replace(/>/g, "&gt;")}</li>`).join("")}</ul>`;
        warnEl.hidden = false;
      } else {
        warnEl.hidden = true;
        warnEl.innerHTML = "";
      }
    }

    const blendEl = document.getElementById("res-blend-note");
    if (blendEl) {
      if (data.vis_hard_km !== undefined && data.vis_blended_km !== undefined) {
        blendEl.textContent = `Blended E[vis]: ${data.vis_blended_km.toFixed(2)} km · Hard-switch: ${data.vis_hard_km.toFixed(2)} km (Clear: ${(data.vis_clear_km ?? 0).toFixed(2)} | Red.: ${(data.vis_reduced_km ?? 0).toFixed(2)})`;
        blendEl.hidden = false;
      } else {
        blendEl.hidden = true;
      }
    }
    document.getElementById("res-model-meta").textContent = `${data.model_name} · ${data.feature_count} feats`;

    const tele = data.telemetry || {};
    document.getElementById("res-dewpoint").textContent = `${(tele.dewpoint_c ?? data.inputs.dewpoint_c).toFixed(1)} °C`;
    document.getElementById("res-wetbulb").textContent = tele.wet_bulb_c !== undefined ? `${tele.wet_bulb_c.toFixed(1)} °C` : "—";
    document.getElementById("res-vpd").textContent = tele.vpd_hpa !== undefined ? `${tele.vpd_hpa.toFixed(2)} hPa` : "—";
    document.getElementById("res-fogpot").textContent = tele.fog_potential !== undefined ? `${tele.fog_potential.toFixed(1)}` : "—";
    document.getElementById("res-lcl").textContent = tele.lcl_m !== undefined ? `${Math.round(tele.lcl_m)} m` : "—";
    document.getElementById("res-mix").textContent = tele.mixing_ratio_gkg !== undefined ? `${tele.mixing_ratio_gkg.toFixed(2)} g/kg` : "—";
    document.getElementById("res-dens").textContent = tele.air_density_kgm3 !== undefined ? `${tele.air_density_kgm3.toFixed(3)}` : "—";

    const riskBadge = document.getElementById("res-risk");
    riskBadge.textContent = data.condition === "Clear" ? `Clear (≥ ${thrKm} km)` : (thrKm <= 4 ? `Hazard (< ${thrKm} km)` : `Reduced (< ${thrKm} km)`);
    riskBadge.className = "risk-badge " + (data.visibility_km >= 8 ? "clear" : data.visibility_km >= 4 ? "reduced" : "severe");

    updateGauge(data.visibility_km, thrKm);
    updateHorizon(data.visibility_km);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
  } finally {
    btn.disabled = false;
    btn.innerHTML = origHtml;
  }
}

function renderScenariosTable(modelKey) {
  const tbody = document.querySelector("#scenarios-table tbody");
  tbody.innerHTML = "";
  const scenarios = appMetrics?.tabular?.models?.[modelKey]?.scenarios || [];
  scenarios.forEach((s) => {
    const tr = document.createElement("tr");
    const tagCls = s.condition === "Clear" ? "tag-clear" : "tag-reduced";
    const appT = s.apparent_temperature_c ?? s.temperature_c;
    const hrStr = s.hour !== undefined ? `${String(s.hour).padStart(2, "0")}:00 · M${s.month ?? "-"}` : "—";
    tr.innerHTML = `
      <td><strong>${s.name}</strong></td>
      <td class="mono">${s.temperature_c.toFixed(1)}° <span class="muted">(${appT.toFixed(1)}°)</span></td>
      <td class="mono">${s.humidity_pct}%</td>
      <td class="mono">${s.wind_speed_ms} m/s</td>
      <td class="mono">${s.pressure_hpa} hPa</td>
      <td class="mono muted">${hrStr}</td>
      <td class="mono"><strong>${s.visibility_km.toFixed(2)} km</strong></td>
      <td><span class="tag ${tagCls}">${s.condition}</span></td>
      <td class="mono">${s.confidence_pct.toFixed(1)}%</td>
      <td><button class="btn-xs" type="button">Load</button></td>
    `;
    const loadFn = () => {
      const preset = PRESETS.find((p) => s.name.toLowerCase().includes(p.label.toLowerCase()));
      setInputs({
        temperature_c: s.temperature_c,
        apparent_temperature_c: s.apparent_temperature_c ?? preset?.apparent_temperature_c ?? s.temperature_c,
        humidity_pct: s.humidity_pct,
        wind_speed_ms: s.wind_speed_ms,
        pressure_hpa: s.pressure_hpa,
        hour: s.hour ?? preset?.hour ?? 12,
        month: s.month ?? preset?.month ?? 5,
        day_of_month: s.day_of_month ?? preset?.day_of_month ?? 15,
        wind_bearing_deg: s.wind_bearing_deg ?? preset?.wind_bearing_deg ?? 180,
        precipitation: s.precipitation ?? preset?.precipitation ?? 0,
        vis_lag1: s.vis_lag1 ?? preset?.vis_lag1 ?? s.visibility_km,
        vis_lag2: s.vis_lag2 ?? preset?.vis_lag2 ?? s.visibility_km,
        vis_lag3: s.vis_lag3 ?? preset?.vis_lag3 ?? s.vis_lag2 ?? s.visibility_km,
        precip_lag1: s.precip_lag1 ?? preset?.precip_lag1 ?? s.precipitation ?? 0,
        temp_delta1: preset?.temp_delta1 ?? 0,
        rh_delta1: preset?.rh_delta1 ?? 0,
        pres_delta1: preset?.pres_delta1 ?? 0,
        spread_delta1: preset?.spread_delta1 ?? 0,
        wind_delta1: preset?.wind_delta1 ?? 0,
      });
      runTabularPrediction();
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
    tr.addEventListener("click", loadFn);
    tbody.appendChild(tr);
  });
}

function renderBarList(containerId, entries, maxVal = 1.0) {
  const el = document.getElementById(containerId);
  el.innerHTML = "";
  entries.forEach(([label, val]) => {
    const pct = Math.max(0, Math.min(100, (val / maxVal) * 100));
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span title="${label}">${label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
      <span class="bar-val">${(val * 100).toFixed(1)}%</span>
    `;
    el.appendChild(row);
  });
}

function renderMetricsTab() {
  if (!appMetrics) return;
  const tab = appMetrics.tabular;
  if (tab?.dataset) {
    document.getElementById("tab-dataset-summary").textContent =
      `${tab.dataset.source} · XGBoost Only · ${tab.dataset.clean_rows.toLocaleString()} clean rows · ${tab.dataset.clear_pct}% Clear / ${tab.dataset.reduced_pct}% Reduced`;
  }

  const cardsWrap = document.getElementById("bench-cards");
  const tabBody = document.querySelector("#tabular-metrics-table tbody");
  const cmGrid = document.getElementById("tab-cm-grid");
  cardsWrap.innerHTML = "";
  tabBody.innerHTML = "";
  cmGrid.innerHTML = "";

  Object.entries(tab?.models || {}).forEach(([key, m]) => {
    const s1 = m.stage1_classifier;
    const e2e = m.end_to_end_pipeline;
    const temp = m.temporal_2015_2016_holdout;
    const isBest = key === tab.best_model;

    const card = document.createElement("div");
    card.className = "bench-card" + (isBest ? " best" : "");
    card.innerHTML = `
      <h3>${m.model} ${isBest ? '<span class="tag tag-clear">Best</span>' : ""}</h3>
      <span class="muted" style="font-size:12px;">${m.feature_count} features · thr=${m.threshold_prob} · ${m.best_n_estimators?.stage1_classifier ?? "—"} trees</span>
      <div class="bench-acc">${(s1.accuracy * 100).toFixed(2)}%</div>
      <div class="bench-bar"><div style="width:${(s1.accuracy * 100).toFixed(1)}%"></div></div>
      <div class="bench-meta">
        <span>AUC <strong class="mono">${s1.roc_auc.toFixed(4)}</strong></span>
        <span>MAE <strong class="mono">${e2e.mae_km.toFixed(3)} km</strong></span>
        <span>Temp <strong class="mono">${temp ? (temp.accuracy * 100).toFixed(2) + "%" : "—"}</strong></span>
      </div>
    `;
    cardsWrap.appendChild(card);

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${m.model}</strong> ${isBest ? '<span class="tag tag-clear">Best</span>' : ""}</td>
      <td class="mono">${m.feature_count}</td>
      <td class="mono"><strong>${(s1.accuracy * 100).toFixed(2)}%</strong></td>
      <td class="mono">${(s1.balanced_accuracy * 100).toFixed(2)}%</td>
      <td class="mono">${s1.f1_reduced.toFixed(4)}</td>
      <td class="mono">${(s1.recall_reduced * 100).toFixed(2)}%</td>
      <td class="mono">${s1.roc_auc.toFixed(4)}</td>
      <td class="mono">${temp ? (temp.accuracy * 100).toFixed(2) + "%" : "—"}</td>
      <td class="mono">${e2e.mae_km.toFixed(3)} km</td>
      <td class="mono">${e2e.r2.toFixed(4)}</td>
    `;
    tabBody.appendChild(tr);

    const cm = s1.confusion_matrix;
    const cmCard = document.createElement("div");
    cmCard.className = "cm-card";
    cmCard.innerHTML = `
      <div class="cm-title">${m.model} · Confusion Matrix</div>
      <div class="cm-grid-2x2">
        <div class="cm-cell good"><strong>${cm.true_clear.toLocaleString()}</strong><span>True Clear</span></div>
        <div class="cm-cell bad"><strong>${cm.false_reduced.toLocaleString()}</strong><span>False Red.</span></div>
        <div class="cm-cell bad"><strong>${cm.false_clear.toLocaleString()}</strong><span>False Clear</span></div>
        <div class="cm-cell good"><strong>${cm.true_reduced.toLocaleString()}</strong><span>True Red.</span></div>
      </div>
    `;
    cmGrid.appendChild(cmCard);
  });
}

function populateModelSelectLabels() {
  const sel = document.getElementById("tabular-model-select");
  const models = appMetrics?.tabular?.models || {};
  Array.from(sel.options).forEach((opt) => {
    const m = models[opt.value];
    if (m) {
      opt.textContent = `${m.model} (${(m.stage1_classifier.accuracy * 100).toFixed(2)}%)`;
    }
  });
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  document.getElementById("theme-label").textContent = theme === "light" ? "Dark" : "Light";
  localStorage.setItem("visicast-theme", theme);
}

async function init() {
  // Theme restore
  const savedTheme = localStorage.getItem("visicast-theme") || localStorage.getItem("vista-theme") || "light";
  applyTheme(savedTheme);
  document.getElementById("btn-theme").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "light" ? "dark" : "light");
  });

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      document.getElementById(`panel-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Presets
  const presetRow = document.getElementById("scenario-presets");
  PRESETS.forEach((p) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset-chip";
    b.textContent = p.label;
    b.addEventListener("click", () => {
      setInputs(p);
      runTabularPrediction();
    });
    presetRow.appendChild(b);
  });

  ["in-temp", "in-humidity", "in-bearing"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateLiveDerived);
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    setInputs(DEFAULTS);
    runTabularPrediction();
  });
  document.getElementById("btn-predict").addEventListener("click", runTabularPrediction);
  document.getElementById("tabular-model-select").addEventListener("change", (e) => {
    toggleLagSection();
    updateKpiStrip(e.target.value);
    renderScenariosTable(e.target.value);
    runTabularPrediction();
  });

  updateLiveDerived();
  try {
    const res = await fetch("/api/metrics");
    appMetrics = await res.json();

    const tabCount = appMetrics.available_tabular_models?.length || 0;
    const chip = document.getElementById("status-tabular");
    if (tabCount > 0) {
      chip.classList.add("ready");
      chip.innerHTML = `<span class="dot"></span> ${tabCount} XGBoost models ready`;
    } else {
      chip.innerHTML = `<span class="dot"></span> Models not trained`;
    }

    populateModelSelectLabels();
    const bestTab = appMetrics.tabular?.best_model || "nowcast_8km";
    const tabSel = document.getElementById("tabular-model-select");
    if (appMetrics.available_tabular_models?.includes(bestTab)) tabSel.value = bestTab;

    toggleLagSection();
    renderMetricsTab();
    updateKpiStrip(tabSel.value);
    renderScenariosTable(tabSel.value);
    if (tabCount > 0) runTabularPrediction();
  } catch (err) {
    console.error("Failed to load metrics:", err);
  }
}

document.addEventListener("DOMContentLoaded", init);
