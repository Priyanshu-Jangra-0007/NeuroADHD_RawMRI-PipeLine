"""Integrity, CSP, offline behavior, and backend wiring tests for the dashboard frontend."""

from __future__ import annotations

import html.parser
import os
import re
import subprocess
import threading
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
INDEX_HTML = FRONTEND_DIR / "index.html"
APP_JS = FRONTEND_DIR / "app.js"
STYLES_CSS = FRONTEND_DIR / "styles.css"
FRONTEND_DESIGN_HTML = FRONTEND_DIR / "website_design.html"
DOC_DESIGN_HTML = PROJECT_ROOT / "project_documentation" / "website_design.html"
SERVE_DASHBOARD_PY = PROJECT_ROOT / "scripts" / "serve_dashboard.py"


class _HtmlSecurityParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.inline_scripts: list[str] = []
        self.style_tags: int = 0
        self.inline_style_attrs: list[tuple[str, str]] = []
        self.inline_event_attrs: list[tuple[str, str]] = []
        self.script_srcs: list[str] = []
        self.stylesheet_hrefs: list[str] = []
        self._in_script_without_src = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag.lower() == "script":
            if "src" in attr_map and attr_map["src"]:
                self.script_srcs.append(attr_map["src"])
            else:
                self._in_script_without_src = True
                self.inline_scripts.append("")
        elif tag.lower() == "style":
            self.style_tags += 1
        elif tag.lower() == "link" and "stylesheet" in attr_map.get("rel", "").lower():
            if attr_map.get("href"):
                self.stylesheet_hrefs.append(attr_map["href"])

        for key, value in attrs:
            lower_key = key.lower()
            if lower_key == "style":
                self.inline_style_attrs.append((tag, value or ""))
            if lower_key.startswith("on"):
                self.inline_event_attrs.append((tag, key))

    def handle_data(self, data: str) -> None:
        if self._in_script_without_src and data.strip():
            self.inline_scripts[-1] += data

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script":
            self._in_script_without_src = False


def test_index_html_has_no_inline_scripts_styles_or_handlers() -> None:
    content = INDEX_HTML.read_text(encoding="utf-8")
    parser = _HtmlSecurityParser()
    parser.feed(content)

    assert parser.inline_scripts == [], f"Unexpected inline <script> blocks: {parser.inline_scripts}"
    assert parser.style_tags == 0, "index.html must not contain <style> blocks under CSP style-src 'self'"
    assert parser.inline_style_attrs == [], f"Unexpected style= attributes: {parser.inline_style_attrs}"
    assert parser.inline_event_attrs == [], f"Unexpected inline event handlers: {parser.inline_event_attrs}"
    assert "/app.js" in parser.script_srcs
    assert "/styles.css" in parser.stylesheet_hrefs


def test_website_design_duplicates_removed_and_replaced() -> None:
    assert not FRONTEND_DESIGN_HTML.exists(), "frontend/website_design.html must be deleted"
    assert DOC_DESIGN_HTML.is_file(), "project_documentation/website_design.html pointer page must exist"

    doc_content = DOC_DESIGN_HTML.read_text(encoding="utf-8")
    parser = _HtmlSecurityParser()
    parser.feed(doc_content)
    assert parser.inline_scripts == []
    assert parser.style_tags == 0
    assert parser.inline_style_attrs == []
    assert parser.inline_event_attrs == []
    assert "/" in doc_content
    for banned in ("Math.sin", "Math.random", "simulatePipelineRun", "52.4%", "47.6%"):
        assert banned not in doc_content
    docs_html = (PROJECT_ROOT / "project_documentation" / "project docs.html").read_text(encoding="utf-8")
    assert "frontend/website_design.html" not in docs_html
    assert "../frontend/index.html" in docs_html


def test_frontend_contains_no_simulated_results_or_stale_placeholders() -> None:
    index_text = INDEX_HTML.read_text(encoding="utf-8")
    app_text = APP_JS.read_text(encoding="utf-8")

    for forbidden in (
        "Math.sin",
        "Math.random",
        "simulatePipelineRun",
        "52.4%",
        "47.6%",
        'id="kpiRuns">4<',
        'id="kpiSubjects">8<',
        "0.0 BRAIN TISSUE LOSS",
        "VERIFIED SAFE",
        "/api/pilot/tracker",
        "/api/inference",
        "/api/artifacts/{id}",
        'style="',
        "style='",
    ):
        assert forbidden not in index_text, f"Forbidden pattern found in index.html: {forbidden}"
        assert forbidden not in app_text, f"Forbidden pattern found in app.js: {forbidden}"

    assert not re.search(r"\.style\.\w+\s*=", app_text), "app.js must not assign inline .style.* properties"

    # Required copy & safety checks
    assert 'id="pilot-readiness"' in index_text
    assert "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED" in index_text
    assert "Model not run" in index_text
    assert "Backend not connected" in index_text
    assert "not for clinical diagnosis" in index_text.lower()
    assert 'max="200"' in index_text
    assert 'value="synthetic_phantom"' in index_text
    assert 'value="canonical"' in index_text
    assert 'value="phantom"' not in index_text

    # Node syntax validation
    proc = subprocess.run(["node", "--check", str(APP_JS)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"node --check failed: {proc.stderr}"


def test_serve_dashboard_csp_and_static_routes() -> None:
    server_src = SERVE_DASHBOARD_PY.read_text(encoding="utf-8")
    assert "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'" in server_src

    import scripts.serve_dashboard as serve_dashboard

    httpd = serve_dashboard.ThreadingHTTPServer(("127.0.0.1", 0), serve_dashboard.DashboardHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        for route in ("/", "/index.html", "/styles.css", "/app.js", "/theme-init.js", "/website_design.html"):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{route}", headers={"Host": f"127.0.0.1:{port}"})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=5) as resp:
                assert resp.status == 200
                csp = resp.headers.get("Content-Security-Policy", "")
                assert "script-src 'self'" in csp
                assert "style-src 'self'" in csp
                assert "unsafe-inline" not in csp
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_app_js_offline_model_not_run_and_click_only_timeseries_behavior() -> None:
    node_script = r"""
const assert = require("assert");
const path = require("path");

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => (force === undefined ? (set.has(c) ? set.delete(c) : set.add(c)) : (force ? set.add(c) : set.delete(c))),
    contains: (c) => set.has(c),
  };
}

function makeEl(id, initialClasses = []) {
  return {
    id,
    textContent: "",
    innerHTML: "",
    value: "",
    disabled: false,
    checked: false,
    options: [],
    dataset: {},
    classList: makeClassList(initialClasses),
    listeners: {},
    addEventListener(evt, fn) { this.listeners[evt] = fn; },
    appendChild(child) { this.options.push(child); },
    replaceChildren() { this.options = []; },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    getAttribute() { return null; },
    scrollIntoView() {},
    getBoundingClientRect() { return { left: 0, top: 0, width: 200, height: 200 }; },
    getContext() {
      return {
        scale() {}, clearRect() {}, fillRect() {}, strokeRect() {}, fillText() {},
        beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, drawImage() {},
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
        putImageData() {},
      };
    },
  };
}

const elements = {};
for (const id of [
  "backendOfflineBanner", "serverStatus", "serverPill", "serverDot",
  "modeCard", "modeDot", "modeTitle", "modeSub", "btnRunPipeline",
  "modelInference", "modelAvailability", "viewRunLog", "subjectSelect",
  "kpiRuns", "kpiRunsDesc", "kpiSubjects", "kpiSubjectsDesc",
  "kpiAtlasFeatures", "kpiAtlasDesc", "kpiAuthStatus", "kpiAuthDesc",
  "selectedRunTitle", "selectedRunSub", "verifBadgeTop", "stageListWrap",
  "runsBody", "pilotPersistentWarning", "authBadge", "verificationBadge",
  "metricRuntime", "metricPeakMem", "metricMeanFd", "metricMaxFd",
  "fdSummaryText", "qcStudioBadge", "qcFacts", "qcImages", "fdChart",
  "matrixRange", "inspectPairText", "inspectValText", "roiSelect",
  "timeseriesNote", "heatmapCanvas", "timeseriesCanvas",
  "modelPredictionStatus", "probAdhd", "probCtrl", "modelOutput", "toast",
]) {
  elements[id] = makeEl(id);
}

global.document = {
  readyState: "complete",
  getElementById: (id) => elements[id] || null,
  querySelectorAll: () => [],
  querySelector: () => null,
  createElement: () => makeEl("created"),
  addEventListener() {},
};
global.window = { devicePixelRatio: 1 };

const fetchCalls = [];
global.fetch = async (url) => {
  fetchCalls.push(url);
  if (url === "/api/health") {
    return {
      ok: true,
      status: 200,
      headers: { get: () => "text/html" },
      blob: async () => ({}),
    };
  }
  return {
    ok: true,
    status: 200,
    headers: { get: () => "application/json" },
    json: async () => ({ roi: 1, n_timepoints: 3, values: [0.1, 0.2, 0.3] }),
  };
};

const app = require(path.resolve(process.argv[1]));

(async () => {
  await app.init();
  assert.strictEqual(elements.backendOfflineBanner.classList.contains("is-hidden"), false);
  assert.strictEqual(elements.serverStatus.textContent, "Backend not connected");
  assert.strictEqual(elements.kpiRuns.textContent, "—");
  assert.strictEqual(elements.kpiSubjects.textContent, "—");
  assert.strictEqual(elements.btnRunPipeline.disabled, true);
  assert.strictEqual(elements.probAdhd.textContent, "Model not run");
  assert.strictEqual(elements.probCtrl.textContent, "Model not run");
  assert.strictEqual(elements.modelPredictionStatus.textContent, "Model not run");
  assert.strictEqual(
    elements.pilotPersistentWarning.textContent,
    "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED"
  );

  app.renderModel(null);
  assert.strictEqual(elements.probAdhd.textContent, "Model not run");
  assert.strictEqual(elements.probCtrl.textContent, "Model not run");

  app.renderModel({ class_label: "Control", adhd_probability: 0.25, control_probability: 0.75 });
  assert.strictEqual(elements.probAdhd.textContent, "25.0%");
  assert.strictEqual(elements.probCtrl.textContent, "75.0%");

  // Hover must read loaded matrix without network fetch; click must fetch timeseries
  const n = 200;
  const mat = Array.from({ length: n }, () => Array(n).fill(0));
  mat[4][9] = 0.42;
  mat[9][4] = 0.42;
  app.state.connectivityMatrix = mat;
  app.state.selectedRunId = "cohort_demo";
  app.state.selectedSubjectId = "sub-01";
  fetchCalls.length = 0;

  const hoverHit = app.handleHeatmapHover({ clientX: 9.5, clientY: 4.5 });
  assert.strictEqual(hoverHit.roiA, 5);
  assert.strictEqual(hoverHit.roiB, 10);
  assert.strictEqual(fetchCalls.length, 0, "Hover must not trigger network requests");
  assert.ok(elements.inspectValText.textContent.includes("0.420"));

  await app.handleHeatmapClick({ clientX: 9.5, clientY: 4.5 });
  assert.strictEqual(fetchCalls.length, 2, "Clicking off-diagonal ROI pair must fetch ROI timeseries");
  assert.ok(fetchCalls.some((u) => u.includes("/api/runs/cohort_demo/subjects/sub-01/timeseries?roi=5")));
  assert.ok(fetchCalls.some((u) => u.includes("/api/runs/cohort_demo/subjects/sub-01/timeseries?roi=10")));

  // Online init must hide offline banner, populate KPIs from backend, and keep "Model not run" when model_prediction is null
  global.fetch = async (url) => {
    const jsonResp = (data) => ({
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => data,
    });
    if (url === "/api/health") {
      return jsonResp({ status: "READY", execution_policy: "STRICTLY_SYNTHETIC_ONLY", real_data_authorized: false, model_dir_available: false });
    }
    if (url === "/api/authorization") {
      return jsonResp({ execution_policy: "STRICTLY_SYNTHETIC_ONLY", authorization_status: "NOT_AUTHORIZED", pending_items_count: 23, blockers: ["Missing approval"] });
    }
    if (url === "/api/authorization/readiness") {
      return jsonResp({ display_readiness_state: "PENDING", overall_authorization_state: "NOT_AUTHORIZED" });
    }
    if (url === "/api/pilot/readiness") {
      return jsonResp({ persistent_warning: "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED", pilot_slots_count: 6, slots: [] });
    }
    if (url === "/api/pipeline/verification") {
      return jsonResp({ status: "VERIFIED", badge: "SYNTHETIC VERIFIED", stages_total: 23, stages_verified: 23, stages: [], parcellation: { rois: 200, edges: 19900 } });
    }
    if (url === "/api/runs") {
      return jsonResp({ runs: [{ cohort_id: "cohort_01", status: "SUCCESS", total_subjects: 1, succeeded: 1 }] });
    }
    if (url === "/api/intake/sessions") {
      return jsonResp({ sessions: [] });
    }
    if (url === "/api/runs/cohort_01") {
      return jsonResp({ cohort_id: "cohort_01", status: "SUCCESS", subjects: [{ subject_id: "sub-01", status: "SUCCESS" }] });
    }
    if (url === "/api/runs/cohort_01/subjects/sub-01") {
      return jsonResp({ subject_id: "sub-01", status: "SUCCESS", runtime_seconds: 1.2, peak_rss_gb: 0.4, mean_fd_mm: 0.05, max_fd_mm: 0.1, fd_series: [0.05, 0.1], model_prediction: null });
    }
    if (url === "/api/runs/cohort_01/subjects/sub-01/connectivity") {
      return jsonResp({ n_rois: 200, n_edges: 19900, matrix: mat });
    }
    return jsonResp({});
  };

  await app.init();
  assert.strictEqual(elements.backendOfflineBanner.classList.contains("is-hidden"), true);
  assert.strictEqual(elements.kpiRuns.textContent, "1");
  assert.strictEqual(elements.kpiSubjects.textContent, "1");
  assert.strictEqual(elements.btnRunPipeline.disabled, false);

  await app.selectCohort("cohort_01");
  assert.strictEqual(elements.probAdhd.textContent, "Model not run");
  assert.strictEqual(elements.probCtrl.textContent, "Model not run");
  assert.strictEqual(elements.modelPredictionStatus.textContent, "Model not run");
  if (app.state.refreshTimer) clearInterval(app.state.refreshTimer);
})();
"""
    proc = subprocess.run(
        ["node", "-e", node_script, str(APP_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node behavior test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_dark_mode_toggle_theme_init_and_storage_guard() -> None:
    index_text = INDEX_HTML.read_text(encoding="utf-8")
    app_text = APP_JS.read_text(encoding="utf-8")
    styles_text = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")
    theme_init_js = FRONTEND_DIR / "theme-init.js"
    assert theme_init_js.is_file(), "frontend/theme-init.js must exist"
    theme_init_text = theme_init_js.read_text(encoding="utf-8")

    # Toggle button & head init script order
    assert 'id="themeToggle"' in index_text
    assert 'aria-label="Switch to dark mode"' in index_text
    assert '<script src="/theme-init.js"></script>' in index_text
    assert index_text.index('/theme-init.js') < index_text.index('/styles.css')
    assert ':root[data-theme="dark"]' in styles_text

    # No inline style assignments in theme-init.js
    assert not re.search(r"\.style\.\w+\s*=", theme_init_text)

    # All localStorage accesses in theme-init.js and app.js must be inside try/catch blocks
    for label, src in (("theme-init.js", theme_init_text), ("app.js", app_text)):
        for match in re.finditer(r"localStorage", src):
            preceding = src[max(0, match.start() - 200):match.start()]
            assert "try {" in preceding or "try{" in preceding, f"{label} localStorage access must be inside try/catch"

    proc_check = subprocess.run(["node", "--check", str(theme_init_js)], capture_output=True, text=True, check=False)
    assert proc_check.returncode == 0, f"node --check theme-init.js failed: {proc_check.stderr}"

    # Behavioral check: data-theme applied from prefers-color-scheme, toggle switches & persists, and storage errors don't crash
    node_script = r"""
const assert = require("assert");
const path = require("path");
const attrs = {};
const elMap = {};
function makeEl(id) {
  if (!elMap[id]) {
    elMap[id] = {
      id,
      textContent: "",
      innerHTML: "",
      className: "",
      options: [],
      attrs: {},
      setAttribute(k, v) { this.attrs[k] = String(v); },
      getAttribute(k) { return this.attrs[k]; },
      addEventListener() {},
      appendChild() {},
      classList: { add() {}, remove() {}, contains() { return false; } },
    };
  }
  return elMap[id];
}
global.document = {
  documentElement: {
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k] ?? null; },
  },
  getElementById: (id) => makeEl(id),
  createElement: () => makeEl("opt"),
  addEventListener: () => {},
  querySelectorAll: () => [],
};
global.window = {
  matchMedia: (q) => ({ matches: q.includes("dark") }),
  get localStorage() { throw new Error("storage blocked"); },
};
require(path.resolve(process.argv[1]));
assert.strictEqual(attrs["data-theme"], "dark");

// Now enable localStorage and verify toggleTheme switches dark -> light -> dark
const store = {};
Object.defineProperty(global.window, "localStorage", {
  value: {
    getItem: (k) => (k in store ? store[k] : null),
    setItem: (k, v) => { store[k] = String(v); },
  },
  configurable: true,
});
const app = require(path.resolve(process.argv[2]));
assert.strictEqual(app.getCurrentTheme(), "dark");
assert.strictEqual(app.getChartPalette().bg, "#1c1c1e");
app.toggleTheme();
assert.strictEqual(attrs["data-theme"], "light");
assert.strictEqual(store.neuroadhd_theme, "light");
assert.strictEqual(elMap.themeToggle.attrs["aria-label"], "Switch to dark mode");
assert.strictEqual(elMap.themeToggle.attrs["aria-pressed"], "false");
app.toggleTheme();
assert.strictEqual(attrs["data-theme"], "dark");
assert.strictEqual(store.neuroadhd_theme, "dark");
assert.strictEqual(elMap.themeToggle.attrs["aria-label"], "Switch to light mode");
assert.strictEqual(elMap.themeToggle.attrs["aria-pressed"], "true");
"""
    proc = subprocess.run(
        ["node", "-e", node_script, str(theme_init_js), str(APP_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Dark mode node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_apple_design_pages_clean_copy_and_demo_hiding() -> None:
    """Verify 3-page layout, removed internal codes/API paths, collapsed technical details, and demo hiding."""
    index_text = INDEX_HTML.read_text(encoding="utf-8")
    css_text = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")

    # 3 pages
    for tab_id in ("tab-overview", "tab-results", "tab-governance"):
        assert f'id="{tab_id}"' in index_text
    assert "/api/" not in index_text
    assert "DEC-STC-01" not in index_text
    assert "DEC-SDC-02" not in index_text
    for eyebrow in ("POC V2 ENGINE", "ARCHITECTURE ORDER", "FAIL-CLOSED GOVERNANCE GATE"):
        assert eyebrow not in index_text

    # Accessibility & responsive media queries
    for rule in (
        "prefers-reduced-motion",
        "prefers-reduced-transparency",
        "prefers-contrast",
        ":focus-visible",
        "@media (max-width:768px)",
        "body.is-demo .demo-hide",
    ):
        assert rule in css_text

    # Demo-hidden sections and classifier one-liner
    assert 'id="launchRunSection"' in index_text
    assert 'id="classifierDemoNote"' in index_text
    assert "Classifier runs locally only." in index_text
    assert 'id="stageListWrap"' in index_text
    assert "<details class=\"tech-details\">" in index_text
    assert ".qc-image img" in css_text
    assert 'id="toggleRunsButton"' in index_text
    app_text = (FRONTEND_DIR / "app.js").read_text(encoding="utf-8")
    assert "state.runs.slice(0, 4)" in app_text
    assert "neuroadhd_active_tab" in app_text
    assert "neuroadhd_scroll_y" in app_text
    assert "neuroadhd_selected_run_id" in app_text

