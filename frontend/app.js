// If the page is opened from the backend (/app/) we use the same address.
// If you open index.html directly (file://) we call the API on port 8000.
const API_URL = location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8000";

const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const form = document.getElementById("form");

// Optional number fields: send null when empty (the model fills missing values)
const OPTIONAL_NUMBERS = ["years_employed", "monthly_income_npr", "account_age_years",
  "avg_monthly_balance_npr", "late_payments_12m", "credit_utilization"];
const INTEGER_FIELDS = ["age", "dependents", "existing_loans", "late_payments_12m", "previous_default"];

async function loadOptions() {
  try {
    const health = await fetch(`${API_URL}/health`).then(r => r.json());
    statusEl.textContent = `API connected (model: ${health.model})`;
    statusEl.className = "status ok";

    const options = await fetch(`${API_URL}/options`).then(r => r.json());
    for (const [field, values] of Object.entries(options)) {
      const select = document.getElementById(field);
      if (!select) continue;
      select.innerHTML = values.map(v => `<option value="${v}">${v}</option>`).join("");
    }
  } catch (err) {
    statusEl.textContent = "Cannot reach the API. Start it with: uvicorn backend.main:app --reload";
    statusEl.className = "status bad";
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const raw = Object.fromEntries(new FormData(form).entries());
  const payload = {};

  for (const [key, value] of Object.entries(raw)) {
    if (value === "") {
      payload[key] = OPTIONAL_NUMBERS.includes(key) ? null : value;
    } else if (INTEGER_FIELDS.includes(key)) {
      payload[key] = parseInt(value, 10);
    } else if (form.elements[key] && form.elements[key].type === "number") {
      // only real number boxes become numbers (dropdowns like "+2" stay text)
      payload[key] = parseFloat(value);
    } else {
      payload[key] = value;
    }
  }

  resultEl.className = "result";
  resultEl.textContent = "Checking...";

  try {
    const res = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(JSON.stringify(data.detail));

    resultEl.className = `result ${data.approved ? "approved" : "rejected"}`;
    resultEl.innerHTML = `
      <h3>${data.decision}</h3>
      <p>Approval probability: <b>${(data.approval_probability * 100).toFixed(1)}%</b></p>
      <p>${data.reason}</p>
      <small>Model: ${data.model_used}</small>`;
  } catch (err) {
    resultEl.className = "result rejected";
    resultEl.textContent = "Error: " + err.message;
  }
});

loadOptions();