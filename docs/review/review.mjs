const byId = (id) => document.getElementById(id);
const format = (value) => new Intl.NumberFormat("en-CA").format(value);
const percent = (value) => (100 * value).toFixed(2) + "%";
const modelNames = { gradient: "Gradient boosting", logistic: "Logistic baseline" };

function node(tag, text = "", attrs = {}) {
  const element = document.createElement(tag);
  element.textContent = text;
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  return element;
}

function renderQueue(evidence) {
  const test = evidence.splits.test;
  const policy = Number(byId("rate").value);
  const models = ["gradient", "logistic"];
  const modelCases = models.map((name) => evidence.evaluation[name].cases.find((row) => row.validationRate === policy));
  byId("comparison-rows").replaceChildren();
  byId("alerts").replaceChildren();
  for (const [index, name] of models.entries()) {
    const workload = modelCases[index];
    const values = [
      format(workload.reviews), format(workload.trueAlerts), format(workload.falseAlerts),
      format(workload.missed), percent(workload.reviews ? workload.trueAlerts / workload.reviews : 0),
      percent(workload.trueAlerts / test.frauds),
    ];
    const row = node("tr");
    row.append(node("th", modelNames[name], { scope: "row" }), ...values.map((value) => node("td", value)));
    byId("comparison-rows").append(row);

    const card = node("div");
    const chart = node("div", "", { class: "alert-bar", "aria-hidden": "true" });
    const mark = node("div");
    mark.style.width = percent(workload.trueAlerts / test.frauds);
    chart.append(mark);
    card.append(node("h3", modelNames[name]), chart,
      node("p", workload.trueAlerts + " of " + test.frauds + " fraud labels found · " +
        percent(workload.reviews / test.rows) + " of holdout payments reviewed"));
    byId("alerts").append(card);
  }
  byId("ap").textContent = models.map((key) => modelNames[key] + " " +
    percent(evidence.evaluation[key].averagePrecision)).join(" · ");
}

function renderSample(evidence) {
  const total = Math.max(...evidence.timeline.map(([, count]) => count));
  const select = (index) => {
    const [hour, transactions, frauds] = evidence.timeline[index];
    for (const [i, bar] of Array.from(byId("bins").children).entries()) {
      bar.setAttribute("aria-pressed", String(index === i));
    }
    byId("bin-detail").textContent = "Hour " + hour + "–" + (hour + 3) + " · " +
      format(transactions) + " distinct payments · " + format(frauds) + " fraud labels";
  };
  for (const [index, [hour, transactions]] of evidence.timeline.entries()) {
    const bar = node("button", "", { type: "button", "aria-label": "Hours " + hour + " to " + (hour + 3) });
    bar.style.height = Math.max(5, 100 * transactions / total) + "%";
    bar.addEventListener("click", () => select(index));
    byId("bins").append(bar);
  }
  select(0);
  byId("source-total").textContent = format(evidence.sourceRows);
  byId("sample-info").textContent = format(evidence.fraudRows) + " fraud labels remained after removing " +
    format(evidence.duplicateRows) + " exact duplicate rows, leaving " + format(evidence.rows) + " unique rows.";
  for (const [name, data] of Object.entries(evidence.splits)) {
    const row = node("div");
    row.append(node("strong", name === "test" ? "Holdout" : name[0].toUpperCase() + name.slice(1)),
      node("span", format(data.rows) + " payments · " + format(data.frauds) + " fraud labels"));
    byId("splits").append(row);
  }
}

async function initialize() {
  const response = await fetch(new URL("evidence.json", import.meta.url));
  if (!response.ok) throw new Error("Evidence could not be loaded");
  const evidence = await response.json();
  const { rows, frauds } = evidence.splits.test;
  byId("holdout").textContent = format(rows);
  byId("positives").textContent = format(frauds);
  byId("prevalence").textContent = percent(frauds / rows);
  for (const { validationRate } of evidence.evaluation.gradient.cases) {
    byId("rate").append(node("option", validationRate + "%", { value: validationRate }));
  }
  byId("rate").value = .25;
  byId("rate").addEventListener("change", () => renderQueue(evidence));
  renderQueue(evidence);
  renderSample(evidence);
  byId("notice").hidden = true;
  byId("operation").hidden = false;
  byId("sample").hidden = false;
}

initialize().catch((error) => {
  byId("notice").textContent = "The results could not be loaded. The reproducible benchmark is available from the source repository.";
  console.error(error);
});
