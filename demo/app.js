const data = window.SYNTHETIC_DEMO;
const slider = document.querySelector("#max-weight");
const capOutput = document.querySelector("#cap-output");
const rows = document.querySelector("#comparison-rows");
const weights = document.querySelector("#weights");
const chart = document.querySelector("#holdout-chart");
const svgNS = "http://www.w3.org/2000/svg";

function addSvg(tag, attributes, parent = chart) {
  const element = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attributes)) {
    element.setAttribute(key, String(value));
  }
  parent.append(element);
  return element;
}

function addText(parent, x, y, text, size = 14, weight = 400) {
  const element = addSvg("text", { x, y, "font-size": size, "font-weight": weight }, parent);
  element.textContent = text;
  return element;
}

function percent(value, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`;
}

function renderChart(scenario) {
  chart.replaceChildren();
  const small = window.matchMedia("(max-width: 600px)").matches;
  const chartWidth = small ? 360 : 720;
  const chartHeight = small ? 270 : 392;
  chart.setAttribute("viewBox", `0 0 ${chartWidth} ${chartHeight}`);
  const title = addSvg("title", { id: "chart-title" });
  title.textContent = "Synthetic holdout returns";
  const description = addSvg("desc", { id: "chart-description" });
  description.textContent = `Cumulative returns for the fitted portfolio and equal weights over ${scenario.holdout_days} synthetic holdout days.`;
  addSvg("rect", { width: chartWidth, height: chartHeight, fill: "#FBF1E7" });

  const plot = small
    ? { x: 40, y: 85, width: 300, height: 135 }
    : { x: 68, y: 88, width: 610, height: 210 };
  const values = [...scenario.curves.max_sharpe, ...scenario.curves.equal_weight, 0];
  let low = Math.min(...values);
  let high = Math.max(...values);
  const padding = Math.max((high - low) * 0.12, 0.015);
  low -= padding;
  high += padding;
  const yFor = value => plot.y + plot.height * (high - value) / (high - low);
  const xFor = index => plot.x + plot.width * index / (scenario.holdout_days - 1);
  const colors = { midnight: "#181724", amber: "#F2A60C", ice: "#9DC9D7", linen: "#FBF1E7" };

  addText(chart, small ? 16 : 32, small ? 25 : 44, "Cumulative return", small ? 22 : 28, 700);
  if (!small) addText(chart, 32, 68, `${scenario.holdout_days} later days · fitted on ${scenario.train_days} earlier days`, small ? 18 : 15);
  addSvg("line", { x1: plot.x, y1: plot.y + plot.height, x2: plot.x + plot.width, y2: plot.y + plot.height, stroke: colors.midnight, "stroke-width": 3 });
  addSvg("line", { x1: plot.x, y1: plot.y, x2: plot.x, y2: plot.y + plot.height, stroke: colors.midnight, "stroke-width": 3 });
  addSvg("line", { x1: plot.x, y1: yFor(0), x2: plot.x + plot.width, y2: yFor(0), stroke: colors.midnight, "stroke-width": 2 });
  addText(chart, plot.x - 35, yFor(0) + 5, "0%", small ? 18 : 15);
  addText(chart, plot.x, small ? 248 : 324, "Day 1", small ? 18 : 15);
  addText(chart, plot.x + plot.width - 56, small ? 248 : 324, `Day ${scenario.holdout_days}`, small ? 18 : 15);

  if (!small) addText(chart, 32, 360, "Daily rebalancing · Synthetic prices", 16);

  for (const [key, color, label, y] of [
    ["max_sharpe", colors.amber, small ? "Fitted" : "Max-Sharpe portfolio", small ? 64 : 38],
    ["equal_weight", colors.ice, "Equal weights", small ? 64 : 61],
  ]) {
    const points = scenario.curves[key].map((value, index) => `${xFor(index).toFixed(1)},${yFor(value).toFixed(1)}`).join(" ");
    addSvg("polyline", { fill: "none", stroke: color, "stroke-width": 3, points });
    const legendX = small ? (key === "max_sharpe" ? 16 : 163) : 438;
    addSvg("rect", { x: legendX, y: y - (small ? 10 : 12), width: small ? 9 : 12, height: small ? 9 : 12, fill: color });
    addText(chart, legendX + (small ? 13 : 20), y, `${label} ${percent(scenario.holdout[key].cumulative_return, 1)}`, small ? 17 : 15);
  }
}

function renderScenario() {
  const cap = Number(slider.value) / 100;
  const scenario = data.find(item => Math.abs(item.max_weight - cap) < 1e-9);
  capOutput.value = `${slider.value}%`;
  capOutput.textContent = `${slider.value}%`;
  const comparisons = [
    ["Max-Sharpe", scenario.holdout.max_sharpe],
    ["Equal weights", scenario.holdout.equal_weight],
  ];
  rows.replaceChildren();
  for (const [label, metrics] of comparisons) {
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = label;
    row.append(heading);
    for (const [key, name, value] of [
      ["cumulative_return", "Cumulative return", percent(metrics.cumulative_return)],
      ["annual_return", "Annualised log return", percent(metrics.annual_return)],
      ["volatility", "Volatility", percent(metrics.volatility)],
      ["sharpe_ratio", "Sharpe", metrics.sharpe_ratio.toFixed(2)],
    ]) {
      const cell = document.createElement("td");
      cell.dataset.label = name;
      cell.dataset.metric = key;
      cell.textContent = value;
      row.append(cell);
    }
    rows.append(row);
  }
  weights.textContent = Object.entries(scenario.weights)
    .map(([ticker, value]) => `${ticker} ${percent(value, 0)}`)
    .join(" · ");
  renderChart(scenario);
}

slider.addEventListener("input", renderScenario);
window.addEventListener("resize", renderScenario);
renderScenario();
