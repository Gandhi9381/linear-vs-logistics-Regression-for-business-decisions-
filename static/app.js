let datasetId = null;
let columns = [];
let dtypes = {};
let recommended = null;
let linearChart = null;
let logisticChart = null;
let confusionChart = null;
let reservedTargetCols = new Set();

const csvFile = document.getElementById("csvFile");
const uploadBtn = document.getElementById("uploadBtn");
const localSampleBtn = document.getElementById("localSampleBtn");
const sampleBtn = document.getElementById("sampleBtn");
const pretrainedBtn = document.getElementById("pretrainedBtn");
const targetCol = document.getElementById("targetCol");
const modelType = document.getElementById("modelType");
const presetLinearBtn = document.getElementById("presetLinearBtn");
const presetLogisticBtn = document.getElementById("presetLogisticBtn");
const featureCols = document.getElementById("featureCols");
const inputFields = document.getElementById("inputFields");
const trainBtn = document.getElementById("trainBtn");
const datasetMeta = document.getElementById("datasetMeta");
const statusBox = document.getElementById("status");
const tableWrap = document.getElementById("tableWrap");
const predictionOutput = document.getElementById("predictionOutput");
const comparisonOutput = document.getElementById("comparisonOutput");
const kpiSummary = document.getElementById("kpiSummary");

function setStatus(message, isError = false) {
  statusBox.textContent = message;
  statusBox.style.color = isError ? "#dc2626" : "#059669";
}

function selectedFeatures() {
  return [...document.querySelectorAll('input[name="feature"]:checked')].map((x) => x.value);
}

function renderTable(rows) {
  if (!rows?.length) {
    tableWrap.innerHTML = "";
    return;
  }

  const cols = Object.keys(rows[0]);
  const head = `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
  const body = rows
    .map((row) => `<tr>${cols.map((c) => `<td>${row[c] ?? ""}</td>`).join("")}</tr>`)
    .join("");

  tableWrap.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

function renderColumnControls() {
  targetCol.innerHTML = columns.map((c) => `<option value="${c}">${c}</option>`).join("");

  featureCols.innerHTML = columns
    .map(
      (c) => `
      <label class="checkbox-item">
        <input type="checkbox" name="feature" value="${c}" checked />
        <span>${c}</span>
      </label>
    `
    )
    .join("");

  targetCol.onchange = () => {
    const target = targetCol.value;
    document.querySelectorAll('input[name="feature"]').forEach((input) => {
      const isReserved = reservedTargetCols.has(input.value);
      input.checked = input.value !== target && !isReserved;
      input.disabled = input.value === target || isReserved;
    });
    renderInputFields();
  };

  featureCols.onchange = () => {
    renderInputFields();
  };

  const firstTarget = targetCol.value;
  document.querySelectorAll('input[name="feature"]').forEach((input) => {
    const isReserved = reservedTargetCols.has(input.value);
    input.checked = input.value !== firstTarget && !isReserved;
    input.disabled = input.value === firstTarget || isReserved;
  });

  renderInputFields();
}

function applyPreset(mode) {
  if (!recommended || !recommended[mode]) {
    setStatus("No preset found for this dataset. Upload data first.", true);
    return;
  }

  const preset = recommended[mode];
  if (!preset.target_col || !columns.includes(preset.target_col)) {
    setStatus("Preset target not found in this dataset.", true);
    return;
  }

  targetCol.value = preset.target_col;
  targetCol.dispatchEvent(new Event("change"));
  modelType.value = preset.model_type;

  const wanted = new Set(preset.feature_cols || []);
  document.querySelectorAll('input[name="feature"]').forEach((input) => {
    const isReserved = reservedTargetCols.has(input.value);
    input.checked = wanted.has(input.value) && input.value !== targetCol.value && !isReserved;
    input.disabled = input.value === targetCol.value || isReserved;
  });

  renderInputFields();
  const useCaseLabel =
    mode === "linear"
      ? preset.target_col === "sales"
        ? "Linear (sales forecasting)"
        : "Linear regression"
      : preset.target_col === "churned"
        ? "Logistic (churn classification)"
        : "Logistic regression";
  setStatus(`Preset applied: ${useCaseLabel}.`);
}

function renderInputFields() {
  const features = selectedFeatures();
  inputFields.innerHTML = features
    .map((f) => {
      const type = /int|float|double|number/.test((dtypes[f] || "").toLowerCase()) ? "number" : "text";
      return `
      <label>
        ${f}
        <input id="input-${f}" type="${type}" placeholder="Enter ${f}" />
      </label>
    `;
    })
    .join("");
}

async function loadFromResponse(data) {
  datasetId = data.dataset_id;
  columns = data.columns;
  dtypes = data.dtypes;
  recommended = data.recommended || null;
  reservedTargetCols = new Set(
    [recommended?.linear?.target_col, recommended?.logistic?.target_col].filter(Boolean)
  );

  datasetMeta.textContent = `Loaded dataset: ${data.shape.rows} rows × ${data.shape.columns} columns`;
  renderTable(data.sample_rows);
  renderColumnControls();
  predictionOutput.innerHTML = "";
  comparisonOutput.innerHTML = "";
  kpiSummary.innerHTML = "";

  // Apply a clean default so users can train immediately without target leakage.
  if (recommended?.linear?.target_col) {
    applyPreset("linear");
  }

  setStatus(data.message || "Dataset loaded successfully.");
}

function riskLevel(probability) {
  if (probability >= 0.7) return "High";
  if (probability >= 0.4) return "Medium";
  return "Low";
}

function actionRecommendation(churnRisk, upliftPercent) {
  if (churnRisk === "High") {
    return "Trigger retention playbook: offer proactive support and a targeted discount.";
  }
  if (upliftPercent >= 10) {
    return "Scale campaign budget and inventory to capture expected revenue growth.";
  }
  if (churnRisk === "Medium") {
    return "Run segment-level outreach and monitor weekly churn signals.";
  }
  return "Maintain current strategy and continue monitoring model performance.";
}

function renderBusinessKpis(results) {
  const linearPrediction = results.linear?.prediction;
  const logisticProbability = results.logistic?.prediction?.probability_of_positive_class;

  let upliftPercent = null;
  if (typeof linearPrediction === "number") {
    upliftPercent = Math.max(-100, Math.min(1000, (linearPrediction / 50000) * 100 - 100));
  }

  const churnRisk =
    typeof logisticProbability === "number" ? riskLevel(logisticProbability) : "Not available";
  const recommendation = actionRecommendation(churnRisk, upliftPercent ?? 0);

  const upliftClass =
    upliftPercent === null ? "neutral" : upliftPercent >= 0 ? "positive" : "negative";
  const riskClass =
    churnRisk === "High" ? "negative" : churnRisk === "Medium" ? "neutral" : "positive";

  kpiSummary.innerHTML = `
    <article class="kpi-box">
      <p>Predicted Sales Uplift</p>
      <h3 class="${upliftClass}">${
        upliftPercent === null ? "N/A" : `${upliftPercent >= 0 ? "+" : ""}${upliftPercent.toFixed(2)}%`
      }</h3>
      <span>Derived from linear prediction versus baseline sales.</span>
    </article>
    <article class="kpi-box">
      <p>Churn Risk Level</p>
      <h3 class="${riskClass}">${churnRisk}</h3>
      <span>${
        typeof logisticProbability === "number"
          ? `Positive-class probability: ${(logisticProbability * 100).toFixed(1)}%`
          : "Run logistic model to compute churn risk."
      }</span>
    </article>
    <article class="kpi-box full">
      <p>Recommended Action</p>
      <h3>${recommendation}</h3>
      <span>Use this as a decision aid, then validate with business constraints.</span>
    </article>
  `;
}

uploadBtn.addEventListener("click", async () => {
  if (!csvFile.files.length) {
    setStatus("Please choose a CSV file.", true);
    return;
  }

  const formData = new FormData();
  formData.append("file", csvFile.files[0]);

  setStatus("Uploading dataset...");
  const res = await fetch("/api/upload", { method: "POST", body: formData });
  const data = await res.json();
  if (data.status !== "ok") {
    setStatus(data.message || "Upload failed", true);
    return;
  }

  await loadFromResponse(data);
});

localSampleBtn.addEventListener("click", async () => {
  setStatus("Loading local sample CSV...");

  try {
    const fileRes = await fetch("/static/data/sample_business.csv");
    if (!fileRes.ok) {
      setStatus("Could not load local sample CSV.", true);
      return;
    }

    const blob = await fileRes.blob();
    const file = new File([blob], "sample_business.csv", { type: "text/csv" });
    const formData = new FormData();
    formData.append("file", file);

    const uploadRes = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await uploadRes.json();

    if (data.status !== "ok") {
      setStatus(data.message || "Failed to load local sample CSV", true);
      return;
    }

    await loadFromResponse(data);
    setStatus("Local sample CSV loaded successfully.");
  } catch (error) {
    setStatus("Failed to load local sample CSV", true);
  }
});

sampleBtn.addEventListener("click", async () => {
  setStatus("Loading business sample dataset...");
  const res = await fetch("/api/sample");
  const data = await res.json();
  if (data.status !== "ok") {
    setStatus(data.message || "Failed to load sample data", true);
    return;
  }

  await loadFromResponse(data);
});

pretrainedBtn.addEventListener("click", async () => {
  setStatus("Loading pretrained dataset...");
  const res = await fetch("/api/pretrained");
  const data = await res.json();
  if (data.status !== "ok") {
    setStatus(data.message || "Failed to load pretrained data", true);
    return;
  }

  await loadFromResponse(data);
});

presetLinearBtn.addEventListener("click", () => {
  applyPreset("linear");
});

presetLogisticBtn.addEventListener("click", () => {
  applyPreset("logistic");
});

function collectInputValues(features) {
  const values = {};
  for (const f of features) {
    const el = document.getElementById(`input-${f}`);
    if (!el) continue;
    const raw = el.value;
    if (raw === "") {
      values[f] = null;
      continue;
    }
    values[f] = el.type === "number" ? Number(raw) : raw;
  }
  return values;
}

function renderLinearChart(result) {
  const ctx = document.getElementById("linearChart");
  const chartData = result?.charts?.actual_vs_predicted;
  if (!chartData) {
    if (linearChart) linearChart.destroy();
    return;
  }

  if (linearChart) linearChart.destroy();
  linearChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: chartData.labels,
      datasets: [
        { label: "Actual", data: chartData.actual, borderColor: "#2563eb", fill: false },
        { label: "Predicted", data: chartData.predicted, borderColor: "#16a34a", fill: false },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
    },
  });
}

function renderLogisticChart(result) {
  const ctx = document.getElementById("logisticChart");
  const points = result?.charts?.probabilities || [];
  if (!points.length) {
    if (logisticChart) logisticChart.destroy();
    return;
  }

  if (logisticChart) logisticChart.destroy();
  logisticChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: points.map((p) => p.x),
      datasets: [
        {
          label: "Predicted Probability (Positive Class)",
          data: points.map((p) => p.probability),
          borderColor: "#f97316",
          fill: false,
        },
        {
          label: "Actual Class (0/1)",
          data: points.map((p) => p.actual),
          borderColor: "#7c3aed",
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { min: 0, max: 1 } },
    },
  });
}

function renderConfusionChart(result) {
  const ctx = document.getElementById("confusionChart");
  const cm = result?.metrics?.confusion_matrix;
  const labels = result?.metrics?.labels;
  if (!cm || !labels) {
    if (confusionChart) confusionChart.destroy();
    return;
  }

  const flattened = [cm[0][0], cm[0][1], cm[1][0], cm[1][1]];

  if (confusionChart) confusionChart.destroy();
  confusionChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: [
        `True ${labels[0]} / Pred ${labels[0]}`,
        `True ${labels[0]} / Pred ${labels[1]}`,
        `True ${labels[1]} / Pred ${labels[0]}`,
        `True ${labels[1]} / Pred ${labels[1]}`,
      ],
      datasets: [
        {
          label: "Counts",
          data: flattened,
          backgroundColor: ["#34d399", "#facc15", "#f97316", "#60a5fa"],
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
    },
  });
}

function renderOutputs(data) {
  const { results, comparison, errors } = data;
  const lines = [];

  if (results.linear) {
    lines.push(`<h3>Linear Regression</h3>`);
    lines.push(`<p>Single Prediction: <strong>${results.linear.prediction.toFixed(4)}</strong></p>`);
    lines.push(
      `<p>MAE: <strong>${results.linear.metrics.mae.toFixed(4)}</strong> | RMSE: <strong>${results.linear.metrics.rmse.toFixed(4)}</strong></p>`
    );
  }

  if (results.logistic) {
    lines.push(`<h3>Logistic Regression</h3>`);
    lines.push(
      `<p>Predicted Class: <strong>${results.logistic.prediction.class}</strong> | Probability of ${results.logistic.prediction.positive_class_label}: <strong>${results.logistic.prediction.probability_of_positive_class.toFixed(4)}</strong></p>`
    );
    lines.push(`<p>Accuracy: <strong>${results.logistic.metrics.accuracy.toFixed(4)}</strong></p>`);
  }

  predictionOutput.innerHTML = lines.join("");

  if (errors && Object.keys(errors).length) {
    const warnLines = Object.entries(errors)
      .map(([model, message]) => `<p><strong>${model}</strong>: ${message}</p>`)
      .join("");
    predictionOutput.innerHTML += `<div class="warning">${warnLines}</div>`;
  }

  comparisonOutput.innerHTML = `
    <p>${comparison.linear_use_case}</p>
    <p>${comparison.logistic_use_case}</p>
    <p>${comparison.linear_performance || ""}</p>
    <p>${comparison.logistic_performance || ""}</p>
  `;

  renderLinearChart(results.linear);
  renderLogisticChart(results.logistic);
  renderConfusionChart(results.logistic);
  renderBusinessKpis(results);
}

trainBtn.addEventListener("click", async () => {
  if (!datasetId) {
    setStatus("Upload a dataset first.", true);
    return;
  }

  const features = selectedFeatures();
  if (!features.length) {
    setStatus("Select at least one feature column.", true);
    return;
  }

  const payload = {
    dataset_id: datasetId,
    model_type: modelType.value,
    target_col: targetCol.value,
    feature_cols: features,
    input_values: collectInputValues(features),
  };

  setStatus("Training model and generating predictions...");
  const res = await fetch("/api/train_predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  const data = await res.json();
  if (data.status !== "ok") {
    setStatus(data.message || "Training failed.", true);
    return;
  }

  renderOutputs(data);
  setStatus("Model training and prediction completed.");
});
