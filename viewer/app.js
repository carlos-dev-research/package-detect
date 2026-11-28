// Results viewer: loads results/results.jsonl (one result per line), lists the
// results by name, and renders the selected one with Chart.js. The result
// format is described in CLAUDE.md ("Result format").

const RESULTS_FILE = "results/results.jsonl";
const PALETTE = ["#2f6fde", "#e0782f", "#2a9d6b", "#c2417e", "#7b5cd6", "#b8962e"];

// Draws each bar's value above it, so every result is readable on the chart
// itself, including bad ones: a 0 still gets a visible stub and a "0" label.
const barValueLabels = {
  id: "barValueLabels",
  afterDatasetsDraw(chart) {
    const { ctx } = chart;
    ctx.save();
    ctx.fillStyle = cssVar("--text");
    ctx.font = `11px ${Chart.defaults.font.family}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    chart.data.datasets.forEach((dataset, i) => {
      const meta = chart.getDatasetMeta(i);
      if (meta.hidden) return;
      meta.data.forEach((bar, j) => {
        const value = dataset.data[j];
        if (value == null) return;
        ctx.fillText(formatNumber(value), bar.x, Math.min(bar.y, bar.base) - 3);
      });
    });
    ctx.restore();
  },
};

const listEl = document.getElementById("result-list");
const viewEl = document.getElementById("result-view");
const results = new Map(); // name -> result object, newest first
let charts = [];
let current = null; // { result, name } of the result on screen

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function formatDate(iso) {
  const d = new Date(iso);
  return isNaN(d) ? iso || "" : d.toLocaleString();
}

function formatNumber(value) {
  return typeof value === "number" ? value.toFixed(4).replace(/\.?0+$/, "") : String(value);
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function chartDefaults() {
  Chart.defaults.color = cssVar("--muted");
  Chart.defaults.borderColor = cssVar("--grid");
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
}

// One parsed object per non-empty line. A line that isn't valid JSON or has no
// name is reported and skipped.
async function loadResults() {
  const response = await fetch(RESULTS_FILE, { cache: "no-store" });
  if (response.status === 404) return { records: [], bad: [] };
  if (!response.ok) throw new Error(`${RESULTS_FILE}: HTTP ${response.status}`);
  const records = [];
  const bad = [];
  (await response.text()).split("\n").forEach((line, i) => {
    if (!line.trim()) return;
    try {
      const record = JSON.parse(line);
      if (record && typeof record.name === "string") records.push(record);
      else bad.push(i + 1);
    } catch {
      bad.push(i + 1);
    }
  });
  return { records, bad };
}

// ---------- index ----------

async function init() {
  let loaded;
  try {
    loaded = await loadResults();
  } catch (err) {
    listEl.replaceChildren(el("li", { class: "error" }, `Could not load ${RESULTS_FILE}.`));
    viewEl.replaceChildren(
      el("p", { class: "error" }, String(err.message)),
      el("p", { class: "muted" },
        "If you opened this file directly from disk, serve the repo instead: " +
        "uv run python -m http.server, then open http://localhost:8000."),
    );
    return;
  }

  // The file is oldest first; show newest first.
  for (const r of [...loaded.records].reverse()) if (!results.has(r.name)) results.set(r.name, r);

  const items = [...results.values()].map((r) =>
    el("li", {},
      el("a", { href: "#" + encodeURIComponent(r.name), "data-name": r.name },
        el("span", { class: "name" }, r.title || r.name),
        el("span", { class: "meta" }, `${r.script || ""} · ${formatDate(r.created_at)}`),
      ),
    ),
  );
  if (results.size === 0) items.push(el("li", { class: "muted" }, "No results yet."));
  if (loaded.bad.length) {
    items.push(el("li", { class: "error" }, `Skipped unreadable line(s): ${loaded.bad.join(", ")}`));
  }
  listEl.replaceChildren(...items);

  window.addEventListener("hashchange", route);
  route();
}

function route() {
  const name = decodeURIComponent(location.hash.slice(1)) || results.keys().next().value;
  if (!name) return;
  for (const a of listEl.querySelectorAll("a")) {
    a.classList.toggle("active", a.dataset.name === name);
  }
  show(results.get(name), name);
}

// ---------- result view ----------

function show(result, name) {
  charts.forEach((c) => c.destroy());
  charts = [];
  if (!result) {
    viewEl.replaceChildren(el("p", { class: "error" }, `No result named ${name}.`));
    return;
  }

  current = { result, name };
  const exportButton = el("button", { class: "export", type: "button" }, "Export PDF");
  exportButton.addEventListener("click", exportPdf);

  const parts = [
    exportButton,
    el("h2", {}, result.title || result.name),
    el("p", { class: "meta" }, `${result.script || ""} · ${formatDate(result.created_at)} · ${result.name}`),
  ];
  if (result.description) parts.push(el("p", {}, result.description));

  const pending = [];
  let rendered = false;
  if (result.metrics && Object.keys(result.metrics).length) {
    parts.push(...renderMetrics(result.metrics, pending));
    rendered = true;
  }
  for (const series of result.series || []) {
    parts.push(...renderSeries(series, pending));
    rendered = true;
  }
  if (result.config && typeof result.config === "object") {
    parts.push(el("h3", {}, "Configuration"), renderKeyValue(result.config));
  }
  if (!rendered) {
    parts.push(
      el("p", { class: "muted" }, "No metrics or series to chart in this result. Raw content:"),
      el("pre", {}, JSON.stringify(result, null, 2)),
    );
  }

  viewEl.replaceChildren(...parts);
  // Charts are drawn once their canvases are in the DOM.
  for (const { canvas, config } of pending) charts.push(new Chart(canvas, config));
}

// ---------- PDF export ----------

// Exports the result on screen through the browser's print dialog ("Save as
// PDF"), so it works offline with no extra library. The charts are redrawn in
// light colours at 2x resolution and swapped for images, so they print sharp
// and readable whatever the screen theme is; print CSS hides the sidebar. The
// page title becomes the result name, which browsers use as the file name.
async function exportPdf() {
  if (!current) return;
  const root = document.documentElement;
  const saved = {
    title: document.title,
    animation: Chart.defaults.animation,
    devicePixelRatio: Chart.defaults.devicePixelRatio,
  };

  root.classList.add("exporting");
  Chart.defaults.animation = false;
  Chart.defaults.devicePixelRatio = 2;
  chartDefaults();
  show(current.result, current.name);
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  for (const chart of charts) {
    const image = el("img", { class: "chart-img", src: chart.toBase64Image("image/png", 1), alt: "chart" });
    chart.canvas.parentElement.replaceWith(image);
  }
  document.title = current.result.name;

  const restore = () => {
    window.removeEventListener("afterprint", restore);
    document.title = saved.title;
    root.classList.remove("exporting");
    Chart.defaults.animation = saved.animation;
    Chart.defaults.devicePixelRatio = saved.devicePixelRatio;
    chartDefaults();
    show(current.result, current.name);
  };
  window.addEventListener("afterprint", restore);
  window.print();
}

function chartBox(config, pending) {
  const canvas = el("canvas");
  pending.push({ canvas, config });
  return el("div", { class: "chart-box" }, canvas);
}

// metrics: { "<group>": { "<metric>": number, ... }, ... }
// -> grouped bar chart (one bar colour per group) + table.
function renderMetrics(metrics, pending) {
  const groups = Object.keys(metrics);
  const names = [...new Set(groups.flatMap((g) => Object.keys(metrics[g] || {})))];

  const config = {
    type: "bar",
    plugins: [barValueLabels],
    data: {
      labels: names,
      datasets: groups.map((g, i) => ({
        label: g,
        data: names.map((n) => metrics[g]?.[n] ?? null),
        backgroundColor: PALETTE[i % PALETTE.length],
        borderRadius: 4,
        minBarLength: 3, // a 0 shows as a thin stub instead of nothing
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      layout: { padding: { top: 18 } }, // room for the value labels
      scales: { y: { beginAtZero: true, suggestedMax: 1 } },
      plugins: {
        tooltip: { callbacks: { label: (ctx) => `${ctx.dataset.label}: ${formatNumber(ctx.raw)}` } },
      },
    },
  };

  const table = el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "Metric"), ...groups.map((g) => el("th", { class: "num" }, g)))),
    el("tbody", {},
      ...names.map((n) =>
        el("tr", {},
          el("td", {}, n),
          ...groups.map((g) => el("td", { class: "num" }, metrics[g]?.[n] == null ? "–" : formatNumber(metrics[g][n]))),
        ),
      ),
    ),
  );

  return [el("h3", {}, "Metrics"), chartBox(config, pending), table];
}

// series: { "title", "x_label"?, "y_label"?, "x": [...], "lines": { "<name>": [...] } }
// -> line chart.
function renderSeries(series, pending) {
  const lines = Object.entries(series.lines || {});
  const config = {
    type: "line",
    data: {
      labels: series.x || [],
      datasets: lines.map(([name, values], i) => ({
        label: name,
        data: values,
        borderColor: PALETTE[i % PALETTE.length],
        backgroundColor: PALETTE[i % PALETTE.length],
        pointRadius: 2,
        tension: 0.2,
        spanGaps: true,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { title: { display: !!series.x_label, text: series.x_label } },
        y: { title: { display: !!series.y_label, text: series.y_label } },
      },
    },
  };
  return [el("h3", {}, series.title || "Series"), chartBox(config, pending)];
}

function renderKeyValue(obj) {
  return el("table", {},
    el("tbody", {},
      ...Object.entries(obj).map(([k, v]) =>
        el("tr", {}, el("th", {}, k), el("td", {}, typeof v === "object" ? JSON.stringify(v) : String(v))),
      ),
    ),
  );
}

chartDefaults();
init();
