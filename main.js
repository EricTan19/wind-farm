"use strict";

const { runs, winds } = window.wakeSteeringData;

const policies = {
  shared_reward: { label: "Shared-reward IPPO", color: "#22604d", shape: "shared" },
  difference_reward: { label: "Difference-reward IPPO", color: "#a44627", shape: "difference" },
  mappo_shared_reward: { label: "Shared-reward MAPPO", color: "#006b80", shape: "mappo-shared" },
  mappo_difference_reward: { label: "Difference-reward MAPPO", color: "#8d3b72", shape: "mappo-difference" },
  floris_lookup: { label: "Static FLORIS lookup", color: "#425b90", shape: "lookup" },
  greedy_alignment: { label: "Greedy alignment", color: "#566a62", shape: "greedy" },
};

const windNames = {
  all: "All three traces",
  crosses_270: "Crosses 270°",
  above_270: "Stays above 270°",
  below_270: "Stays below 270°",
  constant_8ms_270: "Fixed at 8 m/s, 270°",
};

const captions = {
  main: "Each learned controller averages three matched seeds per trace. IPPO and MAPPO share one lookup and one greedy rollout per trace.",
  transfer: "Each learned controller averages five matched seeds per trace. Greedy alignment and static FLORIS lookup each reuse one rollout per trace from the changing-wind comparison.",
  constant: "All controllers were tested at 8 m/s and 270°. Each learned controller averages five matched seeds. Greedy alignment and static FLORIS lookup each ran once.",
};

const view = {
  test: document.querySelector("#comparison"),
  wind: document.querySelector("#wind"),
  plot: document.querySelector("#plot"),
  axes: document.querySelector("#axes"),
  markers: document.querySelector("#markers"),
  table: document.querySelector("#controller-table"),
  caption: document.querySelector("#figure-caption"),
  fixedBaselineSource: document.querySelector("#fixed-baseline-source"),
  scope: document.querySelector("#plot-scope"),
  selection: document.querySelector("#selection"),
};

const decimals = new Intl.NumberFormat("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const integers = new Intl.NumberFormat("en", { maximumFractionDigits: 0 });
let shown = [];
let selected = "shared_reward";

function getRows() {
  const test = view.test.value;
  const wind = view.wind.value;
  const filtered = runs.filter(row => {
    if (wind !== "all" && row.wind !== wind) return false;
    const sharedBaseline = test === "transfer" && row.test === "main" &&
      (row.controller === "floris_lookup" || row.controller === "greedy_alignment");
    return row.test === test || sharedBaseline;
  });

  const group = new Map();
  for (const row of filtered) {
    const sum = group.get(row.controller) || { count: 0, energy: 0, yaw: 0 };
    sum.count += 1;
    sum.energy += row.energy;
    sum.yaw += row.yaw;
    group.set(row.controller, sum);
  }

  return Object.entries(policies).flatMap(([id, policy]) => {
    const sum = group.get(id);
    return sum ? [{ id, ...policy, count: sum.count, energy: sum.energy / sum.count, yaw: sum.yaw / sum.count }] : [];
  });
}

function updateWindOptions() {
  const isConstant = view.test.value === "constant";
  const previous = view.wind.value;
  const choices = isConstant ? ["constant_8ms_270"] : ["all", "crosses_270", "above_270", "below_270"];
  view.wind.replaceChildren(...choices.map(id => new Option(windNames[id], id)));
  view.wind.disabled = isConstant;
  if (choices.includes(previous)) view.wind.value = previous;
}

function makeDot(item) {
  const dot = document.createElement("span");
  dot.className = "dot " + item.shape;
  dot.style.setProperty("--policy-color", item.color);
  dot.setAttribute("aria-hidden", "true");
  return dot;
}

function selectPolicy(id) {
  selected = id;
  const row = shown.find(item => item.id === id);
  if (!row) return;
  for (const marker of view.markers.querySelectorAll("button")) {
    marker.setAttribute("aria-pressed", String(marker.dataset.policy === id));
  }
  for (const tableRow of view.table.rows) {
    const isActive = tableRow.dataset.policy === id;
    tableRow.dataset.active = String(isActive);
    tableRow.querySelector("button").setAttribute("aria-pressed", String(isActive));
  }
  const rollout = row.count === 1 ? "rollout" : "rollouts";
  view.selection.textContent = row.label + " averaged " + decimals.format(row.energy) +
    " kWh and " + decimals.format(row.yaw) + "° across " + row.count + " " + rollout + ".";
}

function labelCell(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}

function niceStep(span) {
  const scale = 10 ** Math.floor(Math.log10(Math.max(1, span)));
  const unit = span / scale;
  const factor = [1, 2, 2.5, 5, 10].find(value => value >= unit) || 10;
  return factor * scale;
}

function drawChart() {
  if (!shown.length) return;
  const width = view.plot.clientWidth;
  const height = view.plot.clientHeight;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  const canvas = view.axes;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  const left = width > 430 ? 72 : 62;
  const right = width - 20;
  const top = 30;
  const bottom = height - 47;
  const minEnergy = Math.min(...shown.map(row => row.energy));
  const maxEnergy = Math.max(...shown.map(row => row.energy));
  const yStep = niceStep((maxEnergy - minEnergy || maxEnergy * .08) / 4);
  const low = Math.max(0, Math.floor((minEnergy - yStep * .22) / yStep) * yStep);
  const high = Math.ceil((maxEnergy + yStep * .29) / yStep) * yStep;
  const maxYaw = Math.max(...shown.map(row => row.yaw));
  const xStep = niceStep(maxYaw / 4);
  const xMax = Math.max(xStep, Math.ceil((maxYaw + xStep * .2) / xStep) * xStep);
  const x = yaw => left + (right - left) * yaw / xMax;
  const y = energy => bottom - (bottom - top) * (energy - low) / (high - low);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#fffffa";
  ctx.fillRect(0, 0, width, height);
  ctx.lineWidth = 1;
  ctx.font = "11px system-ui";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#586a63";
  ctx.strokeStyle = "#dfe6dd";
  ctx.textAlign = "right";
  for (let tick = low; tick <= high; tick += yStep) {
    const pos = y(tick);
    ctx.beginPath();
    ctx.moveTo(left, pos);
    ctx.lineTo(right, pos);
    ctx.stroke();
    ctx.fillText(integers.format(tick), left - 8, pos);
  }

  ctx.textAlign = "center";
  for (let tick = 0; tick <= xMax; tick += xStep) {
    const pos = x(tick);
    ctx.beginPath();
    ctx.moveTo(pos, top);
    ctx.lineTo(pos, bottom);
    ctx.stroke();
    ctx.fillText(integers.format(tick), pos, bottom + 15);
  }

  ctx.strokeStyle = "#9aaea0";
  ctx.strokeRect(left, top, right - left, bottom - top);
  ctx.fillStyle = "#364d44";
  ctx.font = "600 11px system-ui";
  ctx.fillText("Measured yaw travel (°)", (left + right) / 2, height - 9);
  ctx.textAlign = "left";
  ctx.fillText("Farm energy (kWh)", left, 13);
  for (const mark of view.markers.children) {
    const item = shown.find(row => row.id === mark.dataset.policy);
    mark.style.left = x(item.yaw) + "px";
    mark.style.top = y(item.energy) + "px";
  }
}

function rebuild() {
  shown = getRows();
  if (!shown.some(row => row.id === selected)) selected = shown[0].id;
  view.markers.replaceChildren();
  view.table.replaceChildren();
  for (const item of shown) {
    const mark = document.createElement("button");
    mark.type = "button";
    mark.className = "marker";
    mark.dataset.policy = item.id;
    mark.style.setProperty("--policy-color", item.color);
    mark.setAttribute("aria-label", item.label + ", " + decimals.format(item.energy) + " kWh, " +
      decimals.format(item.yaw) + " degrees of yaw travel");
    mark.append(makeDot(item));
    mark.addEventListener("click", () => selectPolicy(item.id));
    view.markers.append(mark);

    const row = document.createElement("tr");
    row.dataset.policy = item.id;
    const title = document.createElement("th");
    title.scope = "row";
    const choice = document.createElement("button");
    choice.type = "button";
    choice.className = "controller-button";
    const name = document.createTextNode(item.label);
    choice.append(makeDot(item), name);
    choice.addEventListener("click", () => selectPolicy(item.id));
    title.append(choice);
    row.append(title, labelCell("td", decimals.format(item.energy)), labelCell("td", decimals.format(item.yaw) + "°"));
    view.table.append(row);
  }

  view.scope.textContent = windNames[view.wind.value];
  if (view.fixedBaselineSource) view.fixedBaselineSource.hidden = view.test.value !== "constant";
  const trace = winds[view.wind.value];
  const range = trace ? " Recorded wind direction ranged from " +
    decimals.format(Math.min(...trace.map(sample => sample[1]))) + "° to " +
    decimals.format(Math.max(...trace.map(sample => sample[1]))) + "°." : "";
  view.caption.textContent = captions[view.test.value] + " Each rollout scores 45 minutes after warm-up." + range;
  selectPolicy(selected);
  drawChart();
}

view.test.addEventListener("change", () => {
  updateWindOptions();
  rebuild();
});
view.wind.addEventListener("change", rebuild);
new ResizeObserver(drawChart).observe(view.plot);
updateWindOptions();
rebuild();
