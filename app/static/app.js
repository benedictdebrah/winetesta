const form = document.querySelector("#prediction-form");
const result = document.querySelector("#result-content");
const button = document.querySelector("#submit-button");
const marker = document.querySelector("#scale-marker");

const sample = {
  wine_type: "red",
  alcohol: 10.5,
  citric_acid: 0.27,
  density: 0.996,
  ph: 3.2,
  residual_sugar: 2.2,
  total_sulfur_dioxide: 50,
  fixed_acidity: 7.4,
};

document.querySelector("#sample-button").addEventListener("click", () => {
  for (const [name, value] of Object.entries(sample)) {
    form.elements.namedItem(name).value = value;
  }
  form.elements.namedItem("wine_type").focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;

  const formData = new FormData(form);
  const payload = Object.fromEntries(formData.entries());
  for (const name of Object.keys(sample)) {
    if (name !== "wine_type") payload[name] = Number(payload[name]);
  }

  button.disabled = true;
  button.querySelector("span:first-child").textContent = "Estimating…";
  result.innerHTML = '<p class="result-hint">Evaluating this sample with the trained model…</p>';

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json();
    if (!response.ok) {
      const detail = typeof body.detail === "string" ? body.detail : "Please check the sensor values and try again.";
      throw new Error(detail);
    }

    const score = Number(body.quality_score);
    if (!Number.isFinite(score)) throw new Error("The model returned an invalid score.");
    result.innerHTML = `
      <p class="score-label">Estimated quality</p>
      <p class="score-value">${score.toFixed(2)}<span> / 10</span></p>
      <p class="score-caption">Model prediction for this production sample.</p>
    `;
    marker.style.left = `${Math.max(0, Math.min(100, (score - 1) / 9 * 100))}%`;
  } catch (error) {
    result.innerHTML = `<p class="error-message" role="alert">${escapeHtml(error.message)}</p>`;
  } finally {
    button.disabled = false;
    button.querySelector("span:first-child").textContent = "Estimate quality";
  }
});

function escapeHtml(value) {
  const element = document.createElement("span");
  element.textContent = value;
  return element.innerHTML;
}
