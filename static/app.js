const fieldSpec = [
  { key: "date", label: "Date", type: "date", full: true },
  { key: "store_id", label: "Store", type: "select" },
  { key: "region", label: "Region", type: "select" },
  { key: "city", label: "City", type: "select" },
  { key: "store_type", label: "Store type", type: "select" },
  { key: "channel", label: "Channel", type: "select" },
  { key: "product_category", label: "Product category", type: "select" },
  { key: "promotion_type", label: "Promotion type", type: "select" },
  { key: "holiday_name", label: "Holiday", type: "select" },
  { key: "weather_event", label: "Weather event", type: "select" },
  { key: "season", label: "Season", type: "select" },
  { key: "is_weekend", label: "Weekend flag", type: "checkbox" },
  { key: "is_holiday", label: "Holiday flag", type: "checkbox" },
  { key: "local_event_flag", label: "Local event flag", type: "checkbox" },
  { key: "weather_alert_flag", label: "Weather alert flag", type: "checkbox" },
  { key: "stockout_flag", label: "Stockout flag", type: "checkbox" },
  { key: "store_size_sqft", label: "Store size (sq ft)", type: "number" },
  { key: "employees_on_shift", label: "Employees on shift", type: "number" },
  { key: "foot_traffic", label: "Foot traffic", type: "number" },
  { key: "ad_spend_usd", label: "Ad spend (USD)", type: "number" },
  { key: "discount_pct", label: "Discount (%)", type: "number" },
  { key: "competitor_price_index", label: "Competitor price index", type: "number" },
  { key: "temperature_c", label: "Temperature (C)", type: "number" },
  { key: "humidity_pct", label: "Humidity (%)", type: "number" },
  { key: "rainfall_mm", label: "Rainfall (mm)", type: "number" },
  { key: "inventory_level", label: "Inventory level", type: "number" },
  { key: "customer_rating", label: "Customer rating", type: "number" },
  { key: "return_rate_pct", label: "Return rate (%)", type: "number" },
  { key: "sales_lag_1", label: "Sales lag 1", type: "number" },
  { key: "sales_lag_7", label: "Sales lag 7", type: "number" },
  { key: "sales_lag_30", label: "Sales lag 30", type: "number" },
];

const labels = {
  baseline_validation: "Baseline validation",
  validation: "Model validation",
  train_final: "Train fit",
  test: "Test",
};

async function loadMeta() {
  const response = await fetch("/api/meta");
  if (!response.ok) {
    throw new Error("Model artifact is not available yet.");
  }
  return response.json();
}

function formatMetrics(metrics) {
  return Object.entries(metrics)
    .map(([name, values]) => {
      const rows = Object.entries(values)
        .map(([metric, value]) => `  ${metric.toUpperCase()}: ${value.toFixed(2)}`)
        .join("\n");
      return `${labels[name] || name}\n${rows}`;
    })
    .join("\n\n");
}

function createField(spec, defaults, options) {
  const wrapper = document.createElement("div");
  wrapper.className = `field${spec.full ? " full" : ""}`;

  const label = document.createElement("label");
  label.setAttribute("for", spec.key);
  label.textContent = spec.label;
  wrapper.appendChild(label);

  if (spec.type === "checkbox") {
    wrapper.classList.add("check");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.id = spec.key;
    input.checked = Boolean(Number(defaults[spec.key] ?? 0));
    wrapper.innerHTML = "";
    wrapper.appendChild(input);
    const checkboxLabel = document.createElement("label");
    checkboxLabel.setAttribute("for", spec.key);
    checkboxLabel.textContent = spec.label;
    wrapper.appendChild(checkboxLabel);
    return wrapper;
  }

  let input;
  if (spec.type === "select") {
    input = document.createElement("select");
    input.id = spec.key;
    const values = options[spec.key] || [defaults[spec.key]];
    values.forEach((value) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value;
      input.appendChild(option);
    });
    input.value = defaults[spec.key];
  } else {
    input = document.createElement("input");
    input.id = spec.key;
    input.type = spec.type;
    if (spec.type === "number") {
      input.step = "any";
    }
    input.value = defaults[spec.key];
  }
  wrapper.appendChild(input);
  return wrapper;
}

function gatherPayload() {
  const payload = {};
  for (const spec of fieldSpec) {
    const element = document.getElementById(spec.key);
    if (!element) continue;
    if (spec.type === "checkbox") {
      payload[spec.key] = element.checked ? 1 : 0;
    } else if (spec.type === "number") {
      payload[spec.key] = element.value === "" ? null : Number(element.value);
    } else {
      payload[spec.key] = element.value;
    }
  }
  return payload;
}

async function main() {
  const meta = await loadMeta();
  const stats = document.getElementById("stats");
  stats.innerHTML = [
    { label: "Target", value: meta.target },
    { label: "Rows", value: meta.training_rows.toLocaleString() },
    { label: "Date window", value: `${meta.date_range.start} to ${meta.date_range.end}` },
    { label: "Test R2", value: meta.metrics.test.r2.toFixed(3) },
  ]
    .map(({ label, value }) => `
      <div class="stat">
        <span>${label}</span>
        <strong>${value}</strong>
      </div>
    `)
    .join("");

  const form = document.getElementById("forecast-form");
  fieldSpec.forEach((spec) => form.appendChild(createField(spec, meta.ui_defaults, meta.ui_options)));

  document.getElementById("metrics").textContent = formatMetrics(meta.metrics);

  const figures = document.getElementById("figures");
  const captions = [
    "Target distribution from the cleaned dataset.",
    "Actual vs predicted values on the holdout split.",
    "Residual spread after the final fit.",
    "Top absolute coefficients from the Ridge model.",
  ];
  meta.figures.forEach((src, index) => {
    const card = document.createElement("article");
    card.className = "figure-card";
    card.innerHTML = `<img src="${src}" alt="figure ${index + 1}"><p>${captions[index]}</p>`;
    figures.appendChild(card);
  });

  document.getElementById("predict-btn").addEventListener("click", async () => {
    const prediction = document.getElementById("prediction");
    prediction.textContent = "Running forecast...";
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(gatherPayload()),
    });
    if (!response.ok) {
      prediction.textContent = "Prediction failed.";
      return;
    }
    const result = await response.json();
    prediction.textContent = `${result.currency} ${result.prediction.toLocaleString()}`;
    document.getElementById("metrics").textContent = formatMetrics({ test: result.metrics });
  });
}

main().catch((error) => {
  document.getElementById("prediction").textContent = error.message;
});
