const DEFAULTS = {
  temperature_c: 16.8,
  humidity_pct: 68,
  wind_speed_ms: 7.2,
  pressure_hpa: 1008,
  hour: 12,
  month: 5,
  precipitation: 0,
};

const PRESETS = [
  { label: "Clear Day", temperature_c: 20, humidity_pct: 40, wind_speed_ms: 3, pressure_hpa: 1025, hour: 14, month: 6, precipitation: 0 },
  { label: "Hot & Dry", temperature_c: 35, humidity_pct: 20, wind_speed_ms: 4, pressure_hpa: 1018, hour: 15, month: 7, precipitation: 0 },
  { label: "Misty Morning", temperature_c: 10, humidity_pct: 85, wind_speed_ms: 2, pressure_hpa: 1010, hour: 6, month: 10, precipitation: 0 },
  { label: "Snowy", temperature_c: -5, humidity_pct: 80, wind_speed_ms: 5, pressure_hpa: 1025, hour: 9, month: 1, precipitation: 1 },
  { label: "Dense Fog", temperature_c: 2, humidity_pct: 98, wind_speed_ms: 0.5, pressure_hpa: 1000, hour: 6, month: 12, precipitation: 0 },
  { label: "Thunderstorm", temperature_c: 18, humidity_pct: 96, wind_speed_ms: 12, pressure_hpa: 985, hour: 17, month: 6, precipitation: 1 },
  { label: "Dust Storm", temperature_c: 30, humidity_pct: 15, wind_speed_ms: 18, pressure_hpa: 1000, hour: 14, month: 8, precipitation: 0 },
];

let appMetrics = null;
let selectedSample = null;
let selectedFile = null;

function computeDewpoint(t, rh) {
  const a = 17.625, b = 243.04;
  const r = Math.max(1, Math.min(100, rh)) / 100;
  const g = Math.log(r) + (a * t) / (b + t);
  return (b * g) / (a - g);
}

function updateLiveSpread() {
  const t = parseFloat(document.getElementById("in-temp").value) || 0;
  const rh = parseFloat(document.getElementById("in-humidity").value) || 1;
  const dp = computeDewpoint(t, rh);
  const spread = Math.max(0, t - dp);
  document.getElementById("live-spread").textContent = `${spread.toFixed(1)} °C`;
}

function setInputs(obj) {
  document.getElementById("in-temp").value = obj.temperature_c;
  document.getElementById("in-humidity").value = obj.humidity_pct;
  document.getElementById("in-wind").value = obj.wind_speed_ms;
  document.getElementById("in-pressure").value = obj.pressure_hpa;
  if (obj.hour !== undefined) document.getElementById("in-hour").value = obj.hour;
  if (obj.month !== undefined) document.getElementById("in-month").value = obj.month;
  if (obj.precipitation !== undefined) document.getElementById("in-precip").value = String(obj.precipitation);
  updateLiveSpread();
}

function updateHorizon(visKm) {
  const skyTop = document.getElementById("sky-top");
  const skyBot = document.getElementById("sky-bot");
  const sun = document.getElementById("horizon-sun");
  const fog = document.getElementById("fog-layer");
  const caption = document.getElementById("horizon-caption");

  if (visKm >= 8.0) {
    skyTop.setAttribute("stop-color", "#0b2c3a");
    skyBot.setAttribute("stop-color", "#175464");
    sun.setAttribute("opacity", "0.9");
    fog.setAttribute("opacity", visKm >= 11 ? "0.05" : "0.18");
    caption.textContent = "CLEAR HORIZON";
  } else if (visKm >= 4.0) {
    skyTop.setAttribute("stop-color", "#202b36");
    skyBot.setAttribute("stop-color", "#4d5963");
    sun.setAttribute("opacity", "0.35");
    fog.setAttribute("opacity", "0.52");
    caption.textContent = "HAZY / REDUCED VISIBILITY";
  } else {
    skyTop.setAttribute("stop-color", "#262b30");
    skyBot.setAttribute("stop-color", "#6e7a82");
    sun.setAttribute("opacity", "0.12");
    fog.setAttribute("opacity", "0.86");
    caption.textContent = "DENSE FOG / SEVERELY REDUCED";
  }
}

async function runTabularPrediction() {
  const errEl = document.getElementById("tabular-error");
  const btn = document.getElementById("btn-predict");
  errEl.hidden = true;
  btn.disabled = true;
  btn.textContent = "Predicting…";

  const payload = {
    model: document.getElementById("tabular-model-select").value,
    temperature_c: parseFloat(document.getElementById("in-temp").value),
    humidity_pct: parseFloat(document.getElementById("in-humidity").value),
    wind_speed_ms: parseFloat(document.getElementById("in-wind").value),
    pressure_hpa: parseFloat(document.getElementById("in-pressure").value),
    hour: parseInt(document.getElementById("in-hour").value, 10),
    month: parseInt(document.getElementById("in-month").value, 10),
    precipitation: parseInt(document.getElementById("in-precip").value, 10),
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed.");

    document.getElementById("res-vis").textContent = data.visibility_km.toFixed(2);
    document.getElementById("res-conf").textContent = `${data.confidence_pct.toFixed(1)}% conf.`;
    document.getElementById("res-condition").textContent = data.condition;
    document.getElementById("res-model").textContent = data.model_name;
    document.getElementById("res-red-prob").textContent = `${data.reduced_prob_pct.toFixed(1)}%`;
    document.getElementById("res-dewpoint").textContent = `${data.inputs.dewpoint_c.toFixed(1)} °C`;
    document.getElementById("res-advisory").innerHTML = `<strong>${data.risk_level}:</strong> ${data.advisory}`;

    const riskBadge = document.getElementById("res-risk");
    riskBadge.textContent = data.condition === "Clear" ? "Clear (>= 8 km)" : "Reduced (< 8 km)";
    riskBadge.className = "risk-badge " + (data.visibility_km >= 8 ? "clear" : data.visibility_km >= 4 ? "reduced" : "severe");

    const pct = Math.max(0, Math.min(100, (data.visibility_km / 16.1) * 100));
    document.getElementById("res-scale-marker").style.left = `${pct}%`;
    updateHorizon(data.visibility_km);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict visibility";
  }
}

function renderScenariosTable(modelKey) {
  const tbody = document.querySelector("#scenarios-table tbody");
  tbody.innerHTML = "";
  const scenarios = appMetrics?.tabular?.models?.[modelKey]?.scenarios || [];
  scenarios.forEach((s) => {
    const tr = document.createElement("tr");
    const tagCls = s.condition === "Clear" ? "tag-clear" : "tag-reduced";
    tr.innerHTML = `
      <td><strong>${s.name}</strong></td>
      <td class="mono">${s.temperature_c.toFixed(1)}°C</td>
      <td class="mono">${s.humidity_pct}%</td>
      <td class="mono">${s.wind_speed_ms} m/s</td>
      <td class="mono">${s.pressure_hpa} hPa</td>
      <td class="mono"><strong>${s.visibility_km.toFixed(2)} km</strong></td>
      <td><span class="tag ${tagCls}">${s.condition}</span></td>
      <td class="mono">${s.confidence_pct.toFixed(1)}%</td>
      <td><button class="btn-xs" type="button">Load</button></td>
    `;
    tr.querySelector("button").addEventListener("click", () => {
      const preset = PRESETS.find((p) => s.name.toLowerCase().includes(p.label.toLowerCase()));
      setInputs({
        temperature_c: s.temperature_c,
        humidity_pct: s.humidity_pct,
        wind_speed_ms: s.wind_speed_ms,
        pressure_hpa: s.pressure_hpa,
        hour: preset?.hour ?? 12,
        month: preset?.month ?? 5,
        precipitation: preset?.precipitation ?? 0,
      });
      runTabularPrediction();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    tbody.appendChild(tr);
  });
}

function renderBarList(containerId, entries, maxVal = 1.0, formatFn = (v) => `${(v * 100).toFixed(1)}%`) {
  const el = document.getElementById(containerId);
  el.innerHTML = "";
  entries.forEach(([label, val]) => {
    const pct = Math.max(0, Math.min(100, (val / maxVal) * 100));
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span>${label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
      <span class="bar-val">${formatFn(val)}</span>
    `;
    el.appendChild(row);
  });
}

function renderMetricsTab() {
  if (!appMetrics) return;
  const tab = appMetrics.tabular;
  if (tab?.dataset) {
    document.getElementById("tab-dataset-summary").textContent =
      `${tab.dataset.source} · ${tab.dataset.clean_rows.toLocaleString()} rows · ${tab.dataset.clear_pct}% Clear / ${tab.dataset.reduced_pct}% Reduced`;
  }

  const tabBody = document.querySelector("#tabular-metrics-table tbody");
  tabBody.innerHTML = "";
  const cmGrid = document.getElementById("tab-cm-grid");
  cmGrid.innerHTML = "";

  Object.entries(tab?.models || {}).forEach(([key, m]) => {
    const s1 = m.stage1_classifier;
    const s2 = m.stage2_reduced_only;
    const e2e = m.end_to_end_pipeline;
    const isBest = key === tab.best_model;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${m.model}</strong> ${isBest ? '<span class="tag tag-clear">Best</span>' : ""}</td>
      <td class="mono">${(s1.accuracy * 100).toFixed(2)}%</td>
      <td class="mono">${(s1.balanced_accuracy * 100).toFixed(2)}%</td>
      <td class="mono">${(s1.recall_reduced * 100).toFixed(2)}%</td>
      <td class="mono">${s1.roc_auc.toFixed(4)}</td>
      <td class="mono">${s2.mae_km.toFixed(2)} km</td>
      <td class="mono">${e2e.mae_km.toFixed(2)} km</td>
      <td class="mono">${e2e.r2.toFixed(3)}</td>
    `;
    tabBody.appendChild(tr);

    const cm = s1.confusion_matrix;
    const cmCard = document.createElement("div");
    cmCard.className = "cm-card";
    cmCard.innerHTML = `
      <div class="eyebrow">${m.model} CM</div>
      <div class="cm-grid-2x2">
        <div class="cm-cell good"><strong>${cm.true_clear.toLocaleString()}</strong><span>True Clear</span></div>
        <div class="cm-cell bad"><strong>${cm.false_reduced.toLocaleString()}</strong><span>False Reduced</span></div>
        <div class="cm-cell bad"><strong>${cm.false_clear.toLocaleString()}</strong><span>False Clear</span></div>
        <div class="cm-cell good"><strong>${cm.true_reduced.toLocaleString()}</strong><span>True Reduced</span></div>
      </div>
    `;
    cmGrid.appendChild(cmCard);
  });

  const xgbImp = tab?.models?.xgboost?.feature_importance || tab?.models?.random_forest?.feature_importance || {};
  const impEntries = Object.entries(xgbImp).map(([k, v]) => [k.replace(/_/g, " "), v]);
  renderBarList("tab-feat-imp", impEntries, Math.max(0.01, ...impEntries.map((x) => x[1])));

  // Image metrics
  const img = appMetrics.image;
  if (img?.dataset) {
    document.getElementById("img-dataset-summary").textContent =
      `${img.dataset.source} · ${img.dataset.total_images.toLocaleString()} images (${img.dataset.train_images} train / ${img.dataset.test_images} test)`;

    const imgBody = document.querySelector("#image-metrics-table tbody");
    imgBody.innerHTML = "";
    Object.entries(img.models || {}).forEach(([key, m]) => {
      const isBest = key === img.best_model;
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${m.name}</strong> ${isBest ? '<span class="tag tag-clear">Best</span>' : ""}</td>
        <td class="mono">${(m.accuracy * 100).toFixed(2)}%</td>
        <td class="mono">${m.macro_f1.toFixed(4)}</td>
      `;
      imgBody.appendChild(tr);
    });

    const bestImg = img.models?.[img.best_model];
    if (bestImg) {
      document.getElementById("img-cm-title").textContent = `CONFUSION MATRIX (${bestImg.name.toUpperCase()})`;
      const classes = img.dataset.classes;
      let html = `<table class="data-table cm-table"><thead><tr><th>True \\ Pred</th>${classes.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
      bestImg.confusion_matrix.forEach((row, i) => {
        html += `<tr><th>${classes[i]}</th>${row.map((val, j) => `<td class="mono ${i === j ? "diag" : ""}">${val}</td>`).join("")}</tr>`;
      });
      html += "</tbody></table>";
      document.getElementById("img-cm-wrap").innerHTML = html;

      const f1Entries = classes.map((c) => [c, bestImg.per_class[c].f1]);
      renderBarList("img-per-class", f1Entries, 1.0);
    }

    // Samples gallery
    const gallery = document.getElementById("samples-grid");
    gallery.innerHTML = "";
    (img.samples || []).forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.innerHTML = `<img src="${s.url}" alt="${s.class} sample" /><span>${s.class}</span>`;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        selectedFile = null;
        selectedSample = s.filename;
        showImagePreview(s.url);
        runImagePrediction();
      });
      gallery.appendChild(btn);
    });
  }
}

function showImagePreview(src) {
  const prev = document.getElementById("image-preview");
  prev.src = src;
  prev.hidden = false;
  document.getElementById("dropzone-empty").hidden = true;
}

async function runImagePrediction() {
  const errEl = document.getElementById("image-error");
  const btn = document.getElementById("btn-img-predict");
  errEl.hidden = true;

  if (!selectedFile && !selectedSample) {
    errEl.textContent = "Please upload an image or select one of the sample thumbnails below.";
    errEl.hidden = false;
    return;
  }

  btn.disabled = true;
  btn.textContent = "Analyzing…";
  const modelKey = document.getElementById("image-model-select").value;

  try {
    let res;
    if (selectedFile) {
      const fd = new FormData();
      fd.append("model", modelKey);
      fd.append("image", selectedFile);
      res = await fetch("/api/predict-image", { method: "POST", body: fd });
    } else {
      res = await fetch("/api/predict-image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: modelKey, sample: selectedSample }),
      });
    }
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Image analysis failed.");

    const est = data.visibility_estimate;
    document.getElementById("img-res-class").textContent = data.predicted_class;
    document.getElementById("img-res-conf").textContent = `${data.confidence_pct.toFixed(1)}% conf.`;
    document.getElementById("img-res-km").textContent = est.estimated_visibility_km.toFixed(1);
    document.getElementById("img-res-range").textContent = `${est.reference_range_km[0]} – ${est.reference_range_km[1]} km`;

    const badge = document.getElementById("img-res-condition");
    badge.textContent = est.condition;
    badge.className = "risk-badge " + (est.condition === "Clear" ? "clear" : est.condition === "Reduced" ? "reduced" : "severe");

    const entries = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
    renderBarList("img-probs-list", entries, 1.0);

    const vm = data.visual_metrics;
    document.getElementById("vm-haze").textContent = vm.haze_index.toFixed(3);
    document.getElementById("vm-dark").textContent = vm.dark_channel.toFixed(3);
    document.getElementById("vm-contrast").textContent = vm.contrast.toFixed(3);
    document.getElementById("vm-sat").textContent = vm.saturation.toFixed(3);
    document.getElementById("vm-bright").textContent = vm.brightness.toFixed(3);
    document.getElementById("vm-sharp").textContent = (vm.sharpness * 1000).toFixed(2);
    document.getElementById("img-res-advisory").innerHTML = `<strong>${data.model_name}:</strong> ${est.advisory}`;
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze image";
  }
}

async function init() {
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

  ["in-temp", "in-humidity"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateLiveSpread);
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    setInputs(DEFAULTS);
    runTabularPrediction();
  });
  document.getElementById("btn-predict").addEventListener("click", runTabularPrediction);
  document.getElementById("tabular-model-select").addEventListener("change", (e) => {
    renderScenariosTable(e.target.value);
    runTabularPrediction();
  });

  // Image upload & drag/drop
  const fileInput = document.getElementById("image-file-input");
  const dropzone = document.getElementById("dropzone");
  fileInput.addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    selectedFile = f;
    selectedSample = null;
    document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("selected"));
    showImagePreview(URL.createObjectURL(f));
  });
  ["dragover", "dragenter"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (!f) return;
    selectedFile = f;
    selectedSample = null;
    showImagePreview(URL.createObjectURL(f));
  });
  document.getElementById("btn-img-clear").addEventListener("click", () => {
    selectedFile = null;
    selectedSample = null;
    fileInput.value = "";
    document.getElementById("image-preview").hidden = true;
    document.getElementById("dropzone-empty").hidden = false;
    document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("selected"));
  });
  document.getElementById("btn-img-predict").addEventListener("click", runImagePrediction);

  // Load metrics & initial prediction
  updateLiveSpread();
  try {
    const res = await fetch("/api/metrics");
    appMetrics = await res.json();

    const tabCount = appMetrics.available_tabular_models?.length || 0;
    const imgCount = appMetrics.available_image_models?.length || 0;
    const tabChip = document.getElementById("status-tabular");
    const imgChip = document.getElementById("status-image");
    if (tabCount > 0) {
      tabChip.classList.add("ready");
      tabChip.innerHTML = `<span class="dot"></span> Tabular: ${tabCount} models ready`;
    } else {
      tabChip.innerHTML = `<span class="dot"></span> Tabular: not trained`;
    }
    if (imgCount > 0) {
      imgChip.classList.add("ready");
      imgChip.innerHTML = `<span class="dot"></span> Vision: ${imgCount} models ready`;
    } else {
      imgChip.innerHTML = `<span class="dot"></span> Vision: training…`;
    }

    const bestTab = appMetrics.tabular?.best_model || "random_forest";
    const tabSel = document.getElementById("tabular-model-select");
    if (appMetrics.available_tabular_models?.includes(bestTab)) tabSel.value = bestTab;

    const bestImg = appMetrics.image?.best_model || "mobilenet_lr";
    const imgSel = document.getElementById("image-model-select");
    if (appMetrics.available_image_models?.includes(bestImg)) imgSel.value = bestImg;

    renderScenariosTable(tabSel.value);
    renderMetricsTab();
    if (tabCount > 0) runTabularPrediction();
  } catch (err) {
    console.error("Failed to load metrics:", err);
  }
}

document.addEventListener("DOMContentLoaded", init);
