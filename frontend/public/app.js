import { DAY, METHODS, centeredWindow } from "./search.js";

const el = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en");
const pct = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 2 });
const ratio = (value) => value === null ? "—" : pct.format(value);
const ms = (value) => value < 0.01 ? "<0.01 ms" : `${value.toFixed(2)} ms`;
const dataset = el("dataset");
const queryVector = el("query-vector");
const startDay = el("start-day");
const endDay = el("end-day");
const presets = [...document.querySelectorAll("[data-window]")];
const neighborMethod = el("neighbor-method");
const sweepMetric = el("sweep-metric");
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

let manifest;
let preset = 0.01;
let request = 0;
let active;
let lastSearch;
let lastSweep;

function option(value, label) {
  return Object.assign(document.createElement("option"), { value, textContent: label });
}

function workload() {
  return manifest.workloads.find(({ id }) => dataset.value === id);
}

function setPreset(fraction) {
  preset = fraction;
  for (const button of presets) button.setAttribute("aria-pressed", Number(button.dataset.window) === fraction);
  if (fraction === null) return;
  endDay.setCustomValidity("");
  const anchor = queryVector.value === "custom"
    ? manifest.duration / 2
    : workload().anchors[Number(queryVector.value)];
  const range = centeredWindow(anchor, fraction, manifest.duration);
  startDay.value = (range.start / DAY).toFixed(6).replace(/\.?0+$/, "");
  endDay.value = (range.end / DAY).toFixed(6).replace(/\.?0+$/, "");
}

function refreshQueries() {
  const selected = queryVector.value;
  const options = workload().anchors.map((anchor, i) => option(i, `#${i + 1} · Day ${(anchor / DAY).toFixed(2)}`));
  queryVector.replaceChildren(...options, option("custom", "Custom vector"));
  if (selected) queryVector.value = selected;
  updateQuery();
}

function updateQuery() {
  el("custom-field").hidden = queryVector.value !== "custom";
  el("custom-vector").setCustomValidity("");
  setPreset(preset);
}

function readConfig(action) {
  const k = el("top-k");
  const ef = el("ef-search");
  if (!k.reportValidity() || !ef.reportValidity()) return;
  const config = { k: k.valueAsNumber, ef: ef.valueAsNumber, overfetch: Number(el("overfetch").value) };
  if (action === "sweep") return config;
  if (!el("query-form").reportValidity()) return;
  const start = Math.round(startDay.valueAsNumber * DAY);
  const end = Math.round(endDay.valueAsNumber * DAY);
  if (start >= end) {
    endDay.setCustomValidity("End day must be after start day.");
    endDay.reportValidity();
    return;
  }

  config.start = start;
  config.end = end;
  if (queryVector.value === "custom") {
    const custom = el("custom-vector");
    try {
      const coords = JSON.parse(custom.value);
      if (!Array.isArray(coords) || coords.length !== manifest.dimensions ||
        coords.some((value) => typeof value !== "number" || !Number.isFinite(value) || Math.abs(value) > 1e15)) {
        throw new Error("Invalid coordinates");
      }
      config.vector = Float32Array.from(coords);
    } catch {
      custom.setCustomValidity(`Enter a JSON array of ${manifest.dimensions} finite numbers within ±1e15.`);
      custom.reportValidity();
      return;
    }
  } else {
    config.queryIndex = Number(queryVector.value);
  }
  return config;
}

function setBusy(busy, message) {
  el("query-controls").disabled = busy;
  el("sweep-button").disabled = busy;
  el("results-column").setAttribute("aria-busy", busy);
  el("status").textContent = message;
}

function run(action) {
  if (!manifest || active) return;
  const config = readConfig(action);
  if (!config) return;
  const { id, anchors, drift } = workload();
  const anchor = anchors[config.queryIndex] ?? null;
  active = { action, config, anchor, drift, request: ++request };
  el("error").hidden = true;
  setBusy(true, action === "search" ? "Running search…" : "Testing five window widths…");
  worker.postMessage({ action, config, manifest, workload: id, request });
}

function updateTimeline(histogram, query) {
  const { start, end } = query.config;
  const length = manifest.duration;
  const maximum = Math.max(1, ...histogram);
  el("timeline-bars").replaceChildren(...histogram.map((count, i) => {
    const bar = document.createElement("span");
    const lower = i * length / histogram.length;
    const upper = (i + 1) * length / histogram.length;
    bar.style.height = `${100 * count / maximum}%`;
    bar.classList.toggle("eligible", lower >= start && upper <= end);
    return bar;
  }));
  const zone = el("window-zone");
  zone.hidden = false;
  zone.style.left = pctPrecise(start / length);
  zone.style.width = pctPrecise((end - start) / length);
  const anchor = el("anchor-line");
  anchor.hidden = query.anchor === null;
  if (query.anchor !== null) anchor.style.left = pctPrecise(query.anchor / length);
  el("timeline").setAttribute("aria-label",
    `Vector density from day 0 to day 90, with the time window from day ${(start / DAY).toFixed(2)} to day ${(end / DAY).toFixed(2)}.`);
}

function pctPrecise(fraction) {
  return `${100 * fraction}%`;
}

function cell(content, tag = "td") {
  const element = document.createElement(tag);
  element.textContent = content;
  if (tag === "th") element.scope = "row";
  return element;
}

function noRows(cols, message) {
  const row = document.createElement("tr");
  const text = cell(message);
  text.colSpan = cols;
  text.className = "empty-row";
  row.append(text);
  return row;
}

function renderSearch(search, histogram) {
  lastSearch = search;
  const { results, config, drift } = search;
  el("dataset-note").textContent = `${number.format(manifest.rows)} vectors · ${manifest.dimensions} dimensions · 90 days · Drift ${drift}`;
  el("eligible").textContent = number.format(results.eligible);
  el("selectivity").textContent = ratio(results.eligible / manifest.rows);
  el("requested").textContent = config.k;
  updateTimeline(histogram, search);
  el("comparison-body").replaceChildren(...results.methods.map((result, i) => {
    const { id, name, detail } = METHODS[i];
    const row = document.createElement("tr");
    const method = cell("", "th");
    const link = Object.assign(document.createElement("button"), { className: "method-link", type: "button", textContent: name });
    link.addEventListener("click", () => {
      neighborMethod.value = id;
      renderNeighbors();
      neighborMethod.focus();
    });
    const caption = Object.assign(document.createElement("span"), { className: "method-note", textContent: detail });
    method.append(link, caption);
    const recall = cell("");
    const score = Object.assign(document.createElement("span"), { className: "score" });
    if (result.recall !== null) {
      const track = Object.assign(document.createElement("span"), { className: "recall-track" });
      track.setAttribute("aria-hidden", "true");
      const bar = document.createElement("span");
      bar.style.width = pctPrecise(result.recall);
      track.append(bar);
      score.append(track);
    }
    score.append(ratio(result.recall));
    recall.append(score);
    row.append(method, recall, cell(`${result.matches.length} / ${Math.min(config.k, results.eligible)}`), cell(ms(result.p50)));
    return row;
  }));
  neighborMethod.disabled = false;
  renderNeighbors();
}

function renderNeighbors() {
  const result = lastSearch?.results.methods.find(({ id }) => id === neighborMethod.value);
  if (!result) return;
  const body = el("neighbors-body");
  const label = METHODS.find(({ id }) => id === result.id).name;
  el("neighbor-note").textContent = `${label} · ${result.matches.length} matches`;
  if (!result.matches.length) {
    body.replaceChildren(noRows(5, lastSearch.results.eligible ? "No matches found by this strategy." : "The time window contains no vectors."));
    return;
  }
  body.replaceChildren(...result.matches.map((match, i) => {
    const row = document.createElement("tr");
    const exact = cell(match.exact ? "Yes" : "No");
    exact.className = match.exact ? "match-yes" : "match-no";
    row.append(cell(i + 1, "th"), cell(number.format(match.id)), cell((match.timestamp / DAY).toFixed(3)),
      cell(match.distance.toFixed(3)), exact);
    return row;
  }));
}

function renderSweep() {
  if (!lastSweep) return;
  const { results, drift, config } = lastSweep;
  const metric = sweepMetric.value;
  el("sweep-description").textContent = `${workload().anchors.length} bundled queries per width · drift ${drift} · k = ${config.k} · efSearch = ${config.ef}`;
  const head = document.createElement("tr");
  for (const name of ["Method", ...results.map(({ fraction }) => ratio(fraction))]) {
    const header = cell(name, "th");
    header.scope = "col";
    head.append(header);
  }
  el("sweep-columns").replaceChildren(head);
  el("sweep-body").replaceChildren(...METHODS.map(({ id, name }) => {
    const row = document.createElement("tr");
    row.append(cell(name, "th"));
    for (const group of results) {
      const value = group.methods.find((method) => method.id === id)[metric];
      const data = cell(metric === "p95" ? ms(value) : ratio(value));
      if (metric !== "p95" && value !== null) {
        data.className = "sweep-score";
        data.style.setProperty("--recall", value);
      }
      row.append(data);
    }
    return row;
  }));
  el("sweep-card").hidden = false;
}

function showError(message) {
  el("error").textContent = message;
  el("error").hidden = false;
}

worker.addEventListener("message", ({ data }) => {
  if (data.request !== active?.request) return;
  const query = active;
  active = null;
  if (data.error) {
    setBusy(false, "Search did not complete.");
    showError(data.error);
    return;
  }
  if (query.action === "sweep") {
    lastSweep = { ...query, results: data.results };
    renderSweep();
    el("sweep-card").scrollIntoView({ block: "nearest" });
    setBusy(false, "Window sweep complete.");
  } else {
    renderSearch({ ...query, results: data.results }, data.histogram);
    setBusy(false, `Search complete · Index setup ${ms(data.setup)}`);
  }
});

worker.addEventListener("error", () => {
  active = null;
  el("status").textContent = "Search engine unavailable.";
  el("results-column").setAttribute("aria-busy", false);
  showError("The WebAssembly worker could not start. Reload the page to try again.");
});

el("query-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run("search");
});
el("sweep-button").addEventListener("click", () => run("sweep"));
dataset.addEventListener("change", refreshQueries);
queryVector.addEventListener("change", updateQuery);
neighborMethod.addEventListener("change", renderNeighbors);
sweepMetric.addEventListener("change", renderSweep);
for (const button of presets) button.addEventListener("click", () => setPreset(Number(button.dataset.window)));
for (const input of [startDay, endDay]) input.addEventListener("input", () => {
  endDay.setCustomValidity("");
  setPreset(null);
});
el("custom-vector").addEventListener("input", () => el("custom-vector").setCustomValidity(""));

async function initialize() {
  try {
    const response = await fetch(new URL("./data/manifest.json", import.meta.url));
    if (!response.ok) throw new Error("Could not load the benchmark dataset.");
    manifest = await response.json();
    dataset.replaceChildren(...manifest.workloads.map(({ id, drift }) => option(id,
      drift ? `Topic drift (${drift})` : "Steady topics (0 drift)")));
    neighborMethod.replaceChildren(...METHODS.map(({ id, name }) => option(id, name)));
    neighborMethod.value = "post";
    refreshQueries();
    el("query-controls").disabled = false;
    run("search");
  } catch (error) {
    el("status").textContent = "Dataset unavailable.";
    el("results-column").setAttribute("aria-busy", false);
    showError(error.message);
  }
}

initialize();
