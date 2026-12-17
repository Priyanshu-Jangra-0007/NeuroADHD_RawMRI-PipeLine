"use strict";

const state = {
  backendConnected: false,
  health: null,
  runs: [],
  selectedRunId: null,
  selectedSubjectId: null,
  selectedSubjectDetail: null,
  connectivityMatrix: null,
  selectedRois: { roiA: null, roiB: null },
  refreshTimer: null,
  loadingSubject: false,
  toastTimer: null,
  currentDicomSessionId: null,
  lastDetailRun: null,
  lastTimeseriesSeries: null,
  lastTimeseriesEmptyMsg: "No ROI time series loaded",
  lastFdSeries: null,
  showAllRuns: false,
  activePollTimer: null,
  initialized: false,
};

const THEME_STORAGE_KEY = "neuroadhd_theme";

function getSystemPreferredTheme() {
  try {
    if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
      return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
  } catch (_) {
    // Ignore restricted matchMedia access
  }
  return "light";
}

function readStoredTheme() {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "dark" || saved === "light") return saved;
    }
  } catch (_) {
    // Fallback when storage is blocked
  }
  return null;
}

function getCurrentTheme() {
  if (typeof document !== "undefined" && document.documentElement?.getAttribute) {
    const attr = document.documentElement.getAttribute("data-theme");
    if (attr === "dark" || attr === "light") return attr;
  }
  return readStoredTheme() || getSystemPreferredTheme();
}

function getChartPalette() {
  if (getCurrentTheme() === "dark") {
    return {
      bg: "#1c1c1e",
      emptyBg: "#18181a",
      border: "#2c2c30",
      grid: "#28282c",
      axisText: "#b8b8be",
      primaryLine: "#7da4cc",
      secondaryLine: "#86b89e",
    };
  }
  return {
    bg: "#f7f7f9",
    emptyBg: "#f1f1f4",
    border: "#d4d4dc",
    grid: "#e2e2e8",
    axisText: "#4a4a4f",
    primaryLine: "#3b6998",
    secondaryLine: "#246a47",
  };
}

function syncThemeToggleUi(theme) {
  const isDark = theme === "dark";
  const btn = $("themeToggle");
  if (btn) {
    btn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
    btn.setAttribute("aria-pressed", isDark ? "true" : "false");
  }
  if ($("themeToggleIcon")) $("themeToggleIcon").textContent = "";
  if ($("themeToggleLabel")) $("themeToggleLabel").textContent = isDark ? "Light" : "Dark";
}

function redrawChartsForTheme() {
  if ($("heatmapCanvas")) {
    if (Array.isArray(state.connectivityMatrix) && state.connectivityMatrix.length) {
      drawHeatmap($("heatmapCanvas"), state.connectivityMatrix);
    } else {
      drawEmptyCanvas($("heatmapCanvas"), "No connectivity matrix loaded");
    }
  }
  if ($("fdChart")) {
    if (Array.isArray(state.lastFdSeries) && state.lastFdSeries.length) {
      drawLineChart($("fdChart"), state.lastFdSeries, "#0879aa", "FD (mm)");
    } else {
      drawEmptyCanvas($("fdChart"), "No Framewise Displacement series loaded");
    }
  }
  if ($("timeseriesCanvas")) {
    if (Array.isArray(state.lastTimeseriesSeries) && state.lastTimeseriesSeries.length) {
      drawMultipleTimeseries($("timeseriesCanvas"), state.lastTimeseriesSeries, state.lastTimeseriesEmptyMsg);
    } else {
      drawEmptyCanvas($("timeseriesCanvas"), state.lastTimeseriesEmptyMsg || "No ROI time series loaded");
    }
  }
}

function applyTheme(theme, persist = false) {
  const normalized = theme === "dark" ? "dark" : "light";
  if (typeof document !== "undefined" && document.documentElement?.setAttribute) {
    document.documentElement.setAttribute("data-theme", normalized);
  }
  if (persist) {
    try {
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.setItem(THEME_STORAGE_KEY, normalized);
      }
    } catch (_) {
      // Ignore storage write errors when blocked
    }
  }
  syncThemeToggleUi(normalized);
  redrawChartsForTheme();
  return normalized;
}

let themeTransitionTimer = null;

function toggleTheme() {
  const next = getCurrentTheme() === "dark" ? "light" : "dark";
  const reducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const toggleBtn = $("themeToggle");

  if (
    typeof document !== "undefined" &&
    typeof document.startViewTransition === "function" &&
    typeof window !== "undefined" &&
    !reducedMotion &&
    toggleBtn &&
    typeof toggleBtn.getBoundingClientRect === "function"
  ) {
    const rect = toggleBtn.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    const endRadius = Math.hypot(
      Math.max(x, (window.innerWidth || 0) - x),
      Math.max(y, (window.innerHeight || 0) - y)
    );
    const transition = document.startViewTransition(() => {
      applyTheme(next, true);
    });
    if (transition?.ready && typeof document.documentElement?.animate === "function") {
      transition.ready
        .then(() => {
          document.documentElement.animate(
            {
              clipPath: [
                `circle(0px at ${x}px ${y}px)`,
                `circle(${endRadius}px at ${x}px ${y}px)`,
              ],
            },
            {
              duration: 420,
              easing: "cubic-bezier(0.25, 1, 0.5, 1)",
              pseudoElement: "::view-transition-new(root)",
            }
          );
        })
        .catch(() => {});
    }
    return next;
  }

  if (typeof document !== "undefined" && document.documentElement?.classList) {
    document.documentElement.classList.add("theme-transitioning");
    if (themeTransitionTimer) clearTimeout(themeTransitionTimer);
    if (typeof setTimeout === "function") {
      themeTransitionTimer = setTimeout(() => {
        document.documentElement?.classList?.remove("theme-transitioning");
        themeTransitionTimer = null;
      }, 320);
      if (typeof themeTransitionTimer.unref === "function") themeTransitionTimer.unref();
    }
  }
  return applyTheme(next, true);
}

const $ = (id) => (typeof document !== "undefined" ? document.getElementById(id) : null);

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

async function api(url, options = {}) {
  if (typeof fetch !== "function") {
    throw new Error("Backend not connected");
  }
  const method = String(options.method || "GET").toUpperCase();
  if (method !== "GET" && method !== "HEAD" && state.health?.demo_mode) {
    throw new Error("Demo website: running the pipeline and uploads are disabled. Run the dashboard locally to use them.");
  }
  const response = await fetch(url, { cache: "no-store", ...options });
  const contentType = response.headers?.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload?.error || `Request failed (${response.status})`);
    }
    return payload;
  }
  if (!response.ok) {
    throw new Error(`Request failed (${response.status})`);
  }
  if (url.startsWith("/api/")) {
    throw new Error("Backend not connected (unexpected non-JSON response)");
  }
  return response.blob();
}

function showToast(message) {
  const el = $("toast");
  if (!el) return;
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.remove("show"), 3600);
}

function fmtDate(value) {
  if (!value) return "—";
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? String(value) : d.toLocaleString();
}

function statusClass(status) {
  if (status === "SUCCESS") return "status-success";
  if (status === "RUNNING" || status === "STARTING") return "status-running";
  if (status === "FAILED" || status === "PARTIAL_FAILURE") return "status-failed";
  if (status === "TERMINATED") return "status-terminated";
  return "status-other";
}

const TAB_ORDER = ["overview", "results", "governance"];
const TAB_STORAGE_KEY = "neuroadhd_active_tab";
const SCROLL_STORAGE_KEY = "neuroadhd_scroll_y";
const RUN_STORAGE_KEY = "neuroadhd_selected_run_id";
const SUBJECT_STORAGE_KEY = "neuroadhd_selected_subject_id";
let activeTabName = "overview";

function readSessionValue(key) {
  try {
    const val = typeof window !== "undefined" ? window.sessionStorage?.getItem(key) : null;
    if (val) return val;
  } catch {
    // Ignore blocked storage
  }
  try {
    return typeof window !== "undefined" ? window.localStorage?.getItem(key) || null : null;
  } catch {
    return null;
  }
}

function writeSessionValue(key, value) {
  try {
    if (typeof window !== "undefined" && window.sessionStorage) {
      if (value == null || value === "") window.sessionStorage.removeItem(key);
      else window.sessionStorage.setItem(key, String(value));
    }
  } catch {
    // Ignore blocked storage
  }
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      if (value == null || value === "") window.localStorage.removeItem(key);
      else window.localStorage.setItem(key, String(value));
    }
  } catch {
    // Ignore blocked storage
  }
}

function getInitialRunId() {
  try {
    if (typeof window !== "undefined" && window.location?.search) {
      const fromUrl = new URLSearchParams(window.location.search).get("run");
      if (fromUrl) return fromUrl;
    }
  } catch {
    // Ignore restricted location access
  }
  return readSessionValue(RUN_STORAGE_KEY);
}

function syncUrlState(tabName = activeTabName, runId = state.selectedRunId) {
  try {
    if (typeof window === "undefined" || !window.history?.replaceState) return;
    const basePath = window.location?.pathname || "/";
    const params = new URLSearchParams(window.location?.search || "");
    if (runId) params.set("run", runId);
    else params.delete("run");
    const qs = params.toString();
    const hash = TAB_ORDER.includes(tabName) ? `#${tabName}` : (window.location?.hash || "");
    const nextUrl = `${basePath}${qs ? `?${qs}` : ""}${hash}`;
    window.history.replaceState(null, "", nextUrl);
  } catch {
    // Ignore restricted history
  }
}

function getInitialTab() {
  try {
    const hashTab = typeof window !== "undefined" ? String(window.location?.hash || "").replace(/^#/, "") : "";
    if (TAB_ORDER.includes(hashTab)) return hashTab;
  } catch {
    // Ignore restricted location access
  }
  try {
    const stored = typeof window !== "undefined" ? window.sessionStorage?.getItem(TAB_STORAGE_KEY) : null;
    if (TAB_ORDER.includes(stored)) return stored;
  } catch {
    // Ignore blocked storage
  }
  return "overview";
}

function persistTab(tabName) {
  if (!TAB_ORDER.includes(tabName)) return;
  writeSessionValue(TAB_STORAGE_KEY, tabName);
  syncUrlState(tabName, state.selectedRunId);
}

function readSavedScrollY() {
  try {
    const raw = typeof window !== "undefined" ? window.sessionStorage?.getItem(SCROLL_STORAGE_KEY) : null;
    const val = Number(raw);
    return Number.isFinite(val) && val > 0 ? val : 0;
  } catch {
    return 0;
  }
}

function saveScrollPosition() {
  try {
    if (typeof window !== "undefined" && window.sessionStorage) {
      window.sessionStorage.setItem(SCROLL_STORAGE_KEY, String(Math.round(window.scrollY || 0)));
    }
  } catch {
    // Ignore blocked storage
  }
}

function switchView(tabName, animate = true) {
  if (typeof document === "undefined") return;
  const prevIdx = TAB_ORDER.indexOf(activeTabName);
  const nextIdx = TAB_ORDER.indexOf(tabName);
  const directionClass =
    animate && prevIdx !== -1 && nextIdx !== -1 && prevIdx !== nextIdx
      ? (nextIdx > prevIdx ? "tab-enter-forward" : "tab-enter-back")
      : "";

  document.querySelectorAll(".tab-content").forEach((el) => {
    el.classList.remove("active", "tab-enter-forward", "tab-enter-back");
  });
  document.querySelectorAll(".view-tab[data-switch-tab]").forEach((btn) => {
    const isActive = btn.dataset.switchTab === tabName;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", isActive ? "true" : "false");
  });
  const targetTab = $(`tab-${tabName}`);
  if (targetTab) {
    targetTab.classList.add("active");
    if (directionClass) {
      void targetTab.offsetWidth;
      targetTab.classList.add(directionClass);
    }
  }
  activeTabName = tabName;
  if (animate) {
    persistTab(tabName);
    if (typeof window !== "undefined" && typeof window.scrollTo === "function") {
      window.scrollTo(0, 0);
      saveScrollPosition();
    }
  }
  if (tabName === "results" && typeof redrawChartsForTheme === "function") {
    redrawChartsForTheme();
  }
}

function setNav(activeLink) {
  if (typeof document === "undefined" || !activeLink) return;
  document.querySelectorAll(".wb-nav-item").forEach((item) => item.classList.remove("active"));
  activeLink.classList.add("active");
}

function setMetric(id, value, suffix = "") {
  const el = $(id);
  if (!el) return;
  el.textContent = value === null || value === undefined ? "—" : `${value}${suffix}`;
}

function drawEmptyCanvas(canvas, message) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
  const dataset = canvas.dataset || {};
  if (!dataset.baseWidth) dataset.baseWidth = String(Number(canvas.getAttribute?.("width")) || canvas.width || 400);
  if (!dataset.baseHeight) dataset.baseHeight = String(Number(canvas.getAttribute?.("height")) || canvas.height || 160);
  const width = canvas.clientWidth || Number(dataset.baseWidth);
  const height = canvas.clientHeight || Number(dataset.baseHeight);
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  if (typeof ctx.setTransform === "function") {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  } else if (typeof ctx.scale === "function") {
    ctx.scale(dpr, dpr);
  }
  const palette = getChartPalette();
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = palette.emptyBg;
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, Math.max(0, width - 1), Math.max(0, height - 1));
  ctx.fillStyle = palette.axisText;
  ctx.font = '500 13px -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(message, width / 2, height / 2);
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
}

function clearConnectomeAndTimeseries(emptyMsg = "No connectivity matrix loaded") {
  state.connectivityMatrix = null;
  state.selectedRois = { roiA: null, roiB: null };
  state.lastTimeseriesSeries = null;
  state.lastTimeseriesEmptyMsg = "No ROI time series loaded";
  if ($("matrixRange")) $("matrixRange").textContent = "No connectivity matrix loaded";
  if ($("inspectPairText")) $("inspectPairText").textContent = "No connectivity data loaded";
  if ($("inspectValText")) $("inspectValText").textContent = "—";
  if ($("roiSelect")) $("roiSelect").disabled = true;
  if ($("timeseriesNote")) {
    $("timeseriesNote").textContent = "No ROI time series loaded. Run or select a synthetic cohort and click any matrix cell or pick an ROI.";
  }
  drawEmptyCanvas($("heatmapCanvas"), emptyMsg);
  drawEmptyCanvas($("timeseriesCanvas"), "No ROI time series loaded");
}

function clearSubjectView() {
  state.selectedSubjectDetail = null;
  state.lastFdSeries = null;
  ["metricRuntime", "metricPeakMem", "metricMeanFd", "metricMaxFd"].forEach((id) => setMetric(id, null));
  if ($("fdSummaryText")) $("fdSummaryText").textContent = "—";
  if ($("qcStudioBadge")) {
    $("qcStudioBadge").textContent = "NO DATA";
    $("qcStudioBadge").className = "panel-badge badge-amber";
  }
  if ($("qcFacts")) {
    $("qcFacts").innerHTML = '<div class="qc-empty-state">No subject QC facts loaded. Select a completed synthetic subject to inspect preprocessing metrics.</div>';
  }
  if ($("qcImages")) {
    $("qcImages").innerHTML = '<div class="qc-empty-state">No QC PNG artifacts loaded. Generated overlays appear here when a backend subject finishes.</div>';
  }
  drawEmptyCanvas($("fdChart"), "No Framewise Displacement series loaded");
  clearConnectomeAndTimeseries();
  renderModel(null);
}

function setOfflineState(reason = "Backend not connected") {
  state.backendConnected = false;
  if (typeof document !== "undefined" && document.body?.classList) {
    document.body.classList.remove("is-demo");
  }
  state.health = null;
  state.runs = [];
  state.selectedRunId = null;
  state.selectedSubjectId = null;
  state.lastDetailRun = null;

  if (state.refreshTimer) {
    clearInterval(state.refreshTimer);
    state.refreshTimer = null;
  }

  if ($("backendOfflineBanner")) $("backendOfflineBanner").classList.remove("is-hidden");
  if ($("serverStatus")) $("serverStatus").textContent = "Backend not connected";
  if ($("serverPill")) {
    $("serverPill").classList.remove("is-online");
    $("serverPill").classList.add("is-offline");
  }
  if ($("serverDot")) {
    $("serverDot").classList.remove("is-pending");
    $("serverDot").classList.add("is-offline");
  }
  if ($("modeCard")) $("modeCard").classList.add("is-offline");
  if ($("modeDot")) {
    $("modeDot").classList.remove("is-pending");
    $("modeDot").classList.add("is-offline");
  }
  if ($("modeTitle")) $("modeTitle").textContent = "Backend not connected";
  if ($("modeSub")) $("modeSub").textContent = reason;

  if ($("btnRunPipeline")) $("btnRunPipeline").disabled = true;
  if ($("modelInference")) {
    $("modelInference").checked = false;
    $("modelInference").disabled = true;
  }
  if ($("modelAvailability")) $("modelAvailability").textContent = "Backend not connected — model availability unknown.";
  if ($("viewRunLog")) $("viewRunLog").disabled = true;
  if ($("subjectSelect")) {
    $("subjectSelect").innerHTML = '<option value="">No subject loaded</option>';
    $("subjectSelect").disabled = true;
  }

  if ($("kpiRuns")) $("kpiRuns").textContent = "—";
  if ($("kpiRunsDesc")) $("kpiRunsDesc").textContent = "Backend not connected";
  if ($("kpiSubjects")) $("kpiSubjects").textContent = "—";
  if ($("kpiSubjectsDesc")) $("kpiSubjectsDesc").textContent = "Backend not connected";
  if ($("kpiAtlasFeatures")) $("kpiAtlasFeatures").textContent = "—";
  if ($("kpiAtlasDesc")) $("kpiAtlasDesc").textContent = "Backend not connected";
  if ($("kpiAuthStatus")) $("kpiAuthStatus").textContent = "—";
  if ($("kpiAuthDesc")) $("kpiAuthDesc").textContent = "Backend not connected";

  if ($("selectedRunTitle")) $("selectedRunTitle").textContent = "Quality Control Studio — Backend not connected";
  if ($("selectedRunSub")) $("selectedRunSub").textContent = "Connect to scripts/serve_dashboard.py to inspect synthetic cohort runs.";
  if ($("verifBadgeTop")) {
    $("verifBadgeTop").textContent = "BACKEND NOT CONNECTED";
    $("verifBadgeTop").className = "panel-badge badge-amber";
  }
  if ($("verifMotionQcBadge")) {
    $("verifMotionQcBadge").textContent = "";
    $("verifMotionQcBadge").className = "panel-badge is-hidden";
  }
  if ($("verifRunMeta")) {
    $("verifRunMeta").innerHTML = "";
    $("verifRunMeta").className = "verif-run-meta is-hidden";
  }
  if ($("stageListWrap")) {
    $("stageListWrap").innerHTML = '<div class="empty-cell">Backend not connected. Stage verification requires the Python dashboard server.</div>';
  }
  if ($("runsBody")) {
    $("runsBody").innerHTML = '<tr><td colspan="5" class="empty-cell">Backend not connected. No results available.</td></tr>';
  }
  if ($("pilotPersistentWarning")) {
    $("pilotPersistentWarning").textContent = "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED";
  }
  if ($("authBadge")) $("authBadge").textContent = "BACKEND NOT CONNECTED";
  if ($("verificationBadge")) $("verificationBadge").textContent = "BACKEND NOT CONNECTED";

  clearSubjectView();
}

function setOnlineState(health) {
  state.backendConnected = true;
  state.health = health;

  if ($("backendOfflineBanner")) $("backendOfflineBanner").classList.add("is-hidden");
  if ($("serverPill")) {
    $("serverPill").classList.remove("is-offline");
    $("serverPill").classList.add("is-online");
  }
  if ($("serverDot")) {
    $("serverDot").classList.remove("is-offline", "is-pending");
  }
  if ($("modeCard")) $("modeCard").classList.remove("is-offline");
  if ($("modeDot")) $("modeDot").classList.remove("is-offline", "is-pending");

  const safePolicy =
    health.real_data_authorized === false && health.execution_policy === "STRICTLY_SYNTHETIC_ONLY";

  if (typeof document !== "undefined" && document.body?.classList) {
    document.body.classList.toggle("is-demo", Boolean(safePolicy && health.demo_mode === true));
  }

  if (safePolicy && health.demo_mode === true) {
    if ($("demoBanner")) $("demoBanner").classList.remove("is-hidden");
    if ($("serverStatus")) $("serverStatus").textContent = "DEMO (saved synthetic results)";
    if ($("modeTitle")) $("modeTitle").textContent = "Demo: Synthetic Only";
    if ($("modeSub")) $("modeSub").textContent = "Real-data gate locked";
    if ($("btnRunPipeline")) {
      $("btnRunPipeline").disabled = true;
      $("btnRunPipeline").title = "Disabled on the public demo: the Python pipeline cannot run on static hosting.";
    }
    for (const id of [
      "uploadZipButton", "uploadFilesButton", "uploadReportsButton", "resumeSessionButton",
      "convertDicomButton", "inspectDicomAgainButton", "runUploadButton",
      "sessionZipInput", "scanFilesInput", "reportFilesInput",
    ]) {
      if ($(id)) $(id).disabled = true;
    }
  } else if (safePolicy) {
    if ($("serverStatus")) $("serverStatus").textContent = `${health.status || "READY"} (127.0.0.1)`;
    if ($("modeTitle")) $("modeTitle").textContent = "Synthetic Mode Only";
    if ($("modeSub")) $("modeSub").textContent = "Real-data gate locked";
    if ($("btnRunPipeline")) $("btnRunPipeline").disabled = false;
  } else {
    if ($("serverStatus")) $("serverStatus").textContent = "Safety policy mismatch";
    if ($("modeTitle")) $("modeTitle").textContent = "Execution blocked";
    if ($("modeSub")) $("modeSub").textContent = "Unexpected safety state";
    if ($("btnRunPipeline")) $("btnRunPipeline").disabled = true;
    showToast("Unexpected server safety configuration. Run controls disabled.");
  }

  if ($("modelInference")) $("modelInference").disabled = !health.model_dir_available;
  if ($("modelAvailability") && health.demo_mode === true) {
    $("modelAvailability").textContent =
      "Not available on this public demo: the frozen model files are private and need the Python server. Run the dashboard locally with the model folder to use the classifier.";
  } else if ($("modelAvailability")) {
    $("modelAvailability").textContent = health.model_dir_available
      ? "Trusted frozen model mount detected. Outputs apply to synthetic data only."
      : "No frozen model mount configured. Runs compute MRI & connectivity outputs without classifier inference.";
  }
}

function updateStats() {
  if ($("kpiRuns")) $("kpiRuns").textContent = String(state.runs.length);
  if ($("kpiRunsDesc")) $("kpiRunsDesc").textContent = "Saved synthetic cohorts";
  const completedSubjects = state.runs.reduce((sum, item) => sum + (item.succeeded || 0), 0);
  if ($("kpiSubjects")) $("kpiSubjects").textContent = String(completedSubjects);
  if ($("kpiSubjectsDesc")) $("kpiSubjectsDesc").textContent = "Completed synthetic subjects";
}

function renderRuns() {
  const body = $("runsBody");
  if (!body) return;
  const toggleRow = $("runsToggleRow");
  const toggleBtn = $("toggleRunsButton");
  if (!state.runs.length) {
    body.innerHTML = '<tr><td colspan="5" class="empty-cell">No synthetic cohort runs yet. Launch a run above.</td></tr>';
    if (toggleRow) toggleRow.classList.add("is-hidden");
    return;
  }
  const hasMore = state.runs.length > 4;
  const visibleRuns = hasMore && !state.showAllRuns ? state.runs.slice(0, 4) : state.runs;
  if (toggleRow) toggleRow.classList.toggle("is-hidden", !hasMore);
  if (toggleBtn) toggleBtn.textContent = state.showAllRuns ? "View less" : "View more";

  body.innerHTML = visibleRuns.map((run) => {
    const selected = run.cohort_id === state.selectedRunId ? "selected" : "";
    return `<tr class="${selected}" data-cohort="${escapeHtml(run.cohort_id)}">
      <td><span class="run-id">${escapeHtml(run.cohort_id)}</span></td>
      <td>${escapeHtml(fmtDate(run.created_utc))}</td>
      <td><span class="sub-count">${run.succeeded || 0} / ${run.total_subjects || 0} completed</span></td>
      <td><span class="status-tag ${statusClass(run.status)}">${escapeHtml(run.status || "UNKNOWN")}</span></td>
      <td>Inspect ↗</td>
    </tr>`;
  }).join("");
  body.querySelectorAll("tr[data-cohort]").forEach((row) => {
    row.addEventListener("click", () => selectCohort(row.dataset.cohort));
  });
}

function motionQcSummary(qc) {
  if (!qc || typeof qc !== "object") return "Motion QC: not recorded for this prediction.";
  const meanFd = Number.isFinite(qc.mean_fd_mm) ? `${qc.mean_fd_mm.toFixed(3)} mm` : "n/a";
  const parts = [
    `Motion QC verdict: ${qc.verdict || "n/a"}`,
    `status: ${qc.pipeline_status || "n/a"}`,
    `mean FD: ${meanFd}`,
    `scrubbed frames: ${qc.scrubbed_frames ?? "n/a"} / ${qc.total_frames ?? "n/a"}`
  ];
  if (qc.short_duration_expected_synthetic) {
    parts.push("short synthetic run: real data of this duration would be rejected");
  }
  if (qc.provisional_notice) parts.push(qc.provisional_notice);
  return parts.join(" · ");
}

function renderModel(prediction) {
  const targets = [
    {
      status: $("modelPredictionStatus"),
      adhd: $("probAdhd"),
      ctrl: $("probCtrl"),
      detail: $("modelOutput"),
    },
    {
      status: $("resultsModelPredictionStatus"),
      adhd: $("resultsProbAdhd"),
      ctrl: $("resultsProbCtrl"),
      detail: $("resultsModelOutput"),
    },
  ];

  const applyAll = (statusText, adhdText, ctrlText, detailHtml, detailText) => {
    for (const t of targets) {
      if (t.status) t.status.textContent = statusText;
      if (t.adhd) t.adhd.textContent = adhdText;
      if (t.ctrl) t.ctrl.textContent = ctrlText;
      if (t.detail) {
        if (detailHtml != null) t.detail.innerHTML = detailHtml;
        else if (detailText != null) t.detail.textContent = detailText;
      }
    }
  };

  if (prediction && typeof prediction.status === "string" && prediction.status.startsWith("BLOCKED_")) {
    const degenerate = prediction.status === "BLOCKED_DEGENERATE_SCAN";
    applyAll(
      degenerate ? "Prediction blocked: degenerate scan" : "Prediction blocked by motion QC",
      "Blocked",
      "Blocked",
      `<div class="model-synthetic-notice">${escapeHtml(prediction.block_reason || "Inference was not allowed for this scan.")}</div>
       <div class="model-disclaimer">${escapeHtml(motionQcSummary(prediction.motion_qc))}</div>`,
      null
    );
    return;
  }

  const hasValidProbs =
    prediction &&
    typeof prediction === "object" &&
    prediction.adhd_probability !== null &&
    prediction.adhd_probability !== undefined &&
    prediction.control_probability !== null &&
    prediction.control_probability !== undefined &&
    Number.isFinite(Number(prediction.adhd_probability)) &&
    Number.isFinite(Number(prediction.control_probability));

  if (!hasValidProbs) {
    applyAll(
      "Model not run",
      "Model not run",
      "Model not run",
      null,
      "No prediction recorded for this subject."
    );
    return;
  }

  const adhdPct = `${(Number(prediction.adhd_probability) * 100).toFixed(1)}%`;
  const ctrlPct = `${(Number(prediction.control_probability) * 100).toFixed(1)}%`;
  const statusText = prediction.class_label
    ? `Backend output: ${prediction.class_label}`
    : "Backend classifier prediction loaded";
  const detailHtml = `
    <div class="model-synthetic-notice">Synthetic data only · Not for clinical diagnosis.</div>
    <div class="model-disclaimer">${escapeHtml(motionQcSummary(prediction.motion_qc))}</div>`;
  applyAll(statusText, adhdPct, ctrlPct, detailHtml, null);
}

function drawLineChart(canvas, values, stroke, yLabel) {
  drawMultipleTimeseries(
    canvas,
    Array.isArray(values) && values.length ? [{ values, color: stroke, label: yLabel }] : [],
    `No ${yLabel} values loaded`
  );
}

function drawMultipleTimeseries(canvas, seriesList, emptyMessage = "No ROI time series loaded") {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const validSeries = (seriesList || []).filter((s) => Array.isArray(s.values) && s.values.length > 0);
  if (!validSeries.length) {
    drawEmptyCanvas(canvas, emptyMessage);
    return;
  }

  const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
  // Remember the original CSS-pixel size once. Setting canvas.width/height below also rewrites the
  // width/height attributes, so reading them back on the next draw would multiply the size by dpr every time.
  const dataset = canvas.dataset || {};
  if (!dataset.baseWidth) dataset.baseWidth = String(Number(canvas.getAttribute?.("width")) || canvas.width || 520);
  if (!dataset.baseHeight) dataset.baseHeight = String(Number(canvas.getAttribute?.("height")) || canvas.height || 160);
  const width = canvas.clientWidth || Number(dataset.baseWidth);
  const height = canvas.clientHeight || Number(dataset.baseHeight);
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const palette = getChartPalette();
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, width, height);

  const left = 46;
  const right = 14;
  const top = 16;
  const bottom = 26;
  const plotW = Math.max(10, width - left - right);
  const plotH = Math.max(10, height - top - bottom);

  ctx.strokeStyle = palette.grid;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = top + (plotH * i) / 3;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(width - right, y);
    ctx.stroke();
  }

  const allVals = validSeries.flatMap((s) => s.values);
  let min = Math.min(...allVals);
  let max = Math.max(...allVals);
  if (max - min < 1e-9) {
    min -= 0.5;
    max += 0.5;
  }
  const pad = (max - min) * 0.12;
  min -= pad;
  max += pad;

  const maxLen = Math.max(...validSeries.map((s) => s.values.length));
  ctx.font = "10px monospace";
  ctx.fillStyle = palette.axisText;
  ctx.fillText(max.toFixed(2), 4, top + 6);
  ctx.fillText(min.toFixed(2), 4, top + plotH);
  ctx.fillText("t=0", left, height - 7);
  ctx.fillText(`t=${maxLen - 1}`, Math.max(left + 40, width - 54), height - 7);

  validSeries.forEach((series, sIdx) => {
    let lineColor = series.color || palette.primaryLine;
    if (getCurrentTheme() === "dark") {
      if (lineColor === "#0879aa") lineColor = palette.primaryLine;
      else if (lineColor === "#087f8e") lineColor = palette.secondaryLine;
    }
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    series.values.forEach((v, idx) => {
      const x = left + (series.values.length === 1 ? 0 : (idx / (series.values.length - 1)) * plotW);
      const y = top + (1 - (v - min) / (max - min)) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = lineColor;
    ctx.fillText(series.label || `ROI ${series.roi}`, left + sIdx * 90, 11);
  });
}

function drawHeatmap(canvas, matrix) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  if (!Array.isArray(matrix) || !matrix.length) {
    drawEmptyCanvas(canvas, "No connectivity matrix loaded");
    return;
  }
  const ctx = canvas.getContext("2d");
  const n = matrix.length;
  const image = ctx.createImageData(n, n);
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      maxAbs = Math.max(maxAbs, Math.abs(matrix[i][j]));
    }
  }
  maxAbs = maxAbs || 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const value = Math.max(-1, Math.min(1, matrix[i][j] / maxAbs));
      const offset = (i * n + j) * 4;
      if (value < 0) {
        const t = value + 1;
        image.data[offset] = Math.round(43 + 183 * t);
        image.data[offset + 1] = Math.round(108 + 124 * t);
        image.data[offset + 2] = Math.round(176 + 64 * t);
      } else {
        const t = 1 - value;
        image.data[offset] = Math.round(229 + 16 * t);
        image.data[offset + 1] = Math.round(62 + 170 * t);
        image.data[offset + 2] = Math.round(62 + 178 * t);
      }
      image.data[offset + 3] = 255;
    }
  }
  if (typeof document !== "undefined") {
    const temp = document.createElement("canvas");
    temp.width = n;
    temp.height = n;
    temp.getContext("2d").putImageData(image, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(temp, 0, 0, canvas.width, canvas.height);
  }
}

function canvasEventToRoiPair(canvas, event) {
  if (!canvas || !Array.isArray(state.connectivityMatrix) || !state.connectivityMatrix.length) {
    return null;
  }
  const rect = canvas.getBoundingClientRect();
  if (!rect || rect.width <= 0 || rect.height <= 0) return null;
  const n = state.connectivityMatrix.length;
  const col = Math.max(0, Math.min(n - 1, Math.floor(((event.clientX - rect.left) / rect.width) * n)));
  const row = Math.max(0, Math.min(n - 1, Math.floor(((event.clientY - rect.top) / rect.height) * n)));
  return {
    row,
    col,
    roiA: row + 1,
    roiB: col + 1,
    fisherZ: Number(state.connectivityMatrix[row][col]),
  };
}

function handleHeatmapHover(event) {
  if (!Array.isArray(state.connectivityMatrix) || !state.connectivityMatrix.length) return null;
  const hit = canvasEventToRoiPair($("heatmapCanvas"), event);
  if (!hit) return null;
  const pad = (n) => String(n).padStart(3, "0");
  const rVal = Math.tanh(hit.fisherZ);
  if ($("inspectPairText")) {
    $("inspectPairText").textContent = `Hover: ROI_${pad(hit.roiA)} ↔ ROI_${pad(hit.roiB)} (matrix cache)`;
  }
  if ($("inspectValText")) {
    $("inspectValText").textContent = `z = ${hit.fisherZ.toFixed(3)} · r = ${rVal >= 0 ? "+" : ""}${rVal.toFixed(3)}`;
  }
  return hit;
}

async function handleHeatmapClick(event) {
  if (!Array.isArray(state.connectivityMatrix) || !state.connectivityMatrix.length) return null;
  const hit = canvasEventToRoiPair($("heatmapCanvas"), event);
  if (!hit) return null;
  state.selectedRois = { roiA: hit.roiA, roiB: hit.roiB };
  if ($("roiSelect")) $("roiSelect").value = String(hit.roiA);
  const pad = (n) => String(n).padStart(3, "0");
  const rVal = Math.tanh(hit.fisherZ);
  if ($("inspectPairText")) {
    $("inspectPairText").textContent = `Selected: ROI_${pad(hit.roiA)} ↔ ROI_${pad(hit.roiB)}`;
  }
  if ($("inspectValText")) {
    $("inspectValText").textContent = `z = ${hit.fisherZ.toFixed(3)} · r = ${rVal >= 0 ? "+" : ""}${rVal.toFixed(3)}`;
  }
  await loadTimeseriesPair(hit.roiA, hit.roiB);
  return hit;
}

async function loadTimeseries(roiOverride = null) {
  if (!state.selectedRunId || !state.selectedSubjectId) return;
  const roi = Number(roiOverride ?? $("roiSelect")?.value ?? 1);
  const token = (state.timeseriesToken = (state.timeseriesToken || 0) + 1);
  const data = await api(
    `/api/runs/${encodeURIComponent(state.selectedRunId)}/subjects/${encodeURIComponent(state.selectedSubjectId)}/timeseries?roi=${roi}`
  );
  if (token !== state.timeseriesToken) return; // a newer ROI click superseded this response
  const pad = (n) => String(n).padStart(3, "0");
  if ($("inspectPairText") && !state.selectedRois.roiB) {
    $("inspectPairText").textContent = `Selected: ROI_${pad(roi)}`;
  }
  const series = [{ roi, values: data.values || [], color: "#0879aa", label: `ROI_${pad(roi)}` }];
  state.lastTimeseriesSeries = series;
  state.lastTimeseriesEmptyMsg = "No ROI time series loaded";
  drawMultipleTimeseries($("timeseriesCanvas"), series);
  const detail = state.selectedSubjectDetail;
  if ($("timeseriesNote")) {
    $("timeseriesNote").textContent = `Backend extracted BOLD series for ROI_${pad(roi)} (${data.n_timepoints ?? (data.values || []).length} volumes${detail?.tr_seconds != null ? `, TR = ${detail.tr_seconds} s` : ""}).`;
  }
}

async function loadTimeseriesPair(roiA, roiB) {
  if (!state.selectedRunId || !state.selectedSubjectId) return;
  const pad = (n) => String(n).padStart(3, "0");
  const base = `/api/runs/${encodeURIComponent(state.selectedRunId)}/subjects/${encodeURIComponent(state.selectedSubjectId)}/timeseries`;
  if (roiA === roiB || !roiB) {
    return loadTimeseries(roiA);
  }
  const token = (state.timeseriesToken = (state.timeseriesToken || 0) + 1);
  const [dataA, dataB] = await Promise.all([
    api(`${base}?roi=${roiA}`),
    api(`${base}?roi=${roiB}`),
  ]);
  if (token !== state.timeseriesToken) return; // a newer ROI click superseded this response
  const pairSeries = [
    { roi: roiA, values: dataA.values || [], color: "#0879aa", label: `ROI_${pad(roiA)}` },
    { roi: roiB, values: dataB.values || [], color: "#087f8e", label: `ROI_${pad(roiB)}` },
  ];
  state.lastTimeseriesSeries = pairSeries;
  state.lastTimeseriesEmptyMsg = "No ROI time series loaded";
  drawMultipleTimeseries($("timeseriesCanvas"), pairSeries);
  const detail = state.selectedSubjectDetail;
  if ($("timeseriesNote")) {
    $("timeseriesNote").textContent = `Backend extracted BOLD series for ROI_${pad(roiA)} & ROI_${pad(roiB)} (${dataA.n_timepoints ?? (dataA.values || []).length} volumes${detail?.tr_seconds != null ? `, TR = ${detail.tr_seconds} s` : ""}).`;
  }
}

async function loadConnectivity() {
  if (!state.selectedRunId || !state.selectedSubjectId) return;
  const data = await api(
    `/api/runs/${encodeURIComponent(state.selectedRunId)}/subjects/${encodeURIComponent(state.selectedSubjectId)}/connectivity`
  );
  state.connectivityMatrix = data.matrix || null;
  drawHeatmap($("heatmapCanvas"), data.matrix || []);
  const vals = [];
  const matrix = data.matrix || [];
  for (let i = 0; i < matrix.length; i++) {
    for (let j = i + 1; j < matrix.length; j++) {
      vals.push(matrix[i][j]);
    }
  }
  if (vals.length && $("matrixRange")) {
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    $("matrixRange").textContent = `${data.n_edges ?? vals.length} edges · z ${min.toFixed(2)} to ${max.toFixed(2)}`;
  }
  if ($("inspectPairText")) {
    $("inspectPairText").textContent = "Hover matrix cell to read z/r; click cell to load ROI BOLD timeseries";
  }
  if ($("inspectValText")) {
    $("inspectValText").textContent = "Ready";
  }
  if ($("roiSelect")) $("roiSelect").disabled = false;
}

async function loadSubject(subjectId) {
  if (!state.selectedRunId || !subjectId || state.loadingSubject) return;
  state.loadingSubject = true;
  state.selectedSubjectId = subjectId;
  writeSessionValue(SUBJECT_STORAGE_KEY, subjectId);
  try {
    const root = `/api/runs/${encodeURIComponent(state.selectedRunId)}/subjects/${encodeURIComponent(subjectId)}`;
    const detail = await api(root);
    state.selectedSubjectDetail = detail;

    setMetric("metricRuntime", detail.runtime_seconds == null ? null : Number(detail.runtime_seconds).toFixed(1), " s");
    setMetric("metricPeakMem", detail.peak_rss_gb == null ? null : Number(detail.peak_rss_gb).toFixed(2), " GB");
    setMetric("metricMeanFd", detail.mean_fd_mm == null ? null : Number(detail.mean_fd_mm).toFixed(3), " mm");
    setMetric("metricMaxFd", detail.max_fd_mm == null ? null : Number(detail.max_fd_mm).toFixed(3), " mm");

    if ($("fdSummaryText")) {
      $("fdSummaryText").textContent =
        detail.mean_fd_mm != null
          ? `mean ${Number(detail.mean_fd_mm).toFixed(3)} mm · max ${Number(detail.max_fd_mm ?? 0).toFixed(3)} mm`
          : "—";
    }
    if ($("qcStudioBadge")) {
      $("qcStudioBadge").textContent = detail.status || "LOADED";
      $("qcStudioBadge").className =
        detail.status === "SUCCESS" ? "panel-badge badge-green" : "panel-badge badge-amber";
    }

    const stc = detail.slice_timing_correction;
    const sdc = detail.susceptibility_distortion_correction;
    const defacing = detail.defacing;
    const formatSdcState = (sdcObj) => {
      if (!sdcObj || !sdcObj.status) return "Not assessed";
      const st = String(sdcObj.status);
      if (st.startsWith("APPLIED_")) return `Applied (${sdcObj.method || st})`;
      if (st.startsWith("SKIPPED_")) return `Skipped (${st.replace("SKIPPED_", "")})`;
      if (st.startsWith("FAILED_")) return `Failed (${st.replace("FAILED_", "")})`;
      return st;
    };
    const sdcDispMax =
      sdc?.displacement_stats?.max_abs_mm != null
        ? `${Number(sdc.displacement_stats.max_abs_mm).toFixed(2)} mm`
        : "—";
    const sdcJacMin =
      sdc?.jacobian_qc?.min_jacobian != null
        ? `${Number(sdc.jacobian_qc.min_jacobian).toFixed(3)} (fold=${sdc.jacobian_qc.folding_voxel_count ?? 0})`
        : "—";
    const defaceHashText = defacing?.input_sha256
      ? `in:${String(defacing.input_sha256).slice(0, 10)}… / out:${defacing.output_sha256 ? `${String(defacing.output_sha256).slice(0, 10)}…` : "unchanged"}`
      : "—";

    const reg = detail.registration;
    const regProfileLabel = reg?.profile || detail.registration_profile || "Not recorded";
    const regItersLabel = reg
      ? `EPI ${(reg.epi_to_t1w_level_iters || []).join("/")} · Aff ${(reg.t1w_to_mni_affine_level_iters || []).join("/")} · SyN ${(reg.t1w_to_mni_syn_level_iters || []).join("/")}`
      : "—";

    const facts = [
      ["TR", detail.tr_seconds == null ? "—" : `${detail.tr_seconds} s`],
      ["BOLD volumes", detail.n_volumes ?? "—"],
      ["CC200 ROIs", detail.n_rois ?? "—"],
      ["Connectivity edges", detail.n_connectivity_features != null ? Number(detail.n_connectivity_features).toLocaleString() : "—"],
      ["Confound columns", detail.confound_columns ?? "—"],
      ["Confound rank", detail.confound_rank ?? "—"],
      ["Zero-variance ROIs", detail.zero_variance_rois ?? "—"],
      ["Registration profile", regProfileLabel],
      ["Registration iters", regItersLabel],
      ["QC thresholds", detail.qc_threshold_status ?? "Pending approval"],
      ["STC status", stc?.status ?? "Not recorded"],
      ["STC direction", stc?.slice_encoding_direction ?? "—"],
      ["STC reference", stc?.reference_time_seconds == null ? "—" : `${stc.reference_time_seconds} s (+shift)`],
      ["STC method", stc?.interpolation_method ?? "—"],
      ["SDC status", formatSdcState(sdc)],
      ["SDC PE / readout", sdc?.bold_phase_encoding_direction ? `${sdc.bold_phase_encoding_direction} (${sdc.bold_total_readout_time_seconds ?? "—"} s)` : "—"],
      ["SDC max displacement", sdcDispMax],
      ["SDC min Jacobian", sdcJacMin],
      ["Defacing status", defacing?.status ?? "Not recorded"],
      ["Defacing algorithm", defacing?.algorithm ? `${defacing.algorithm} (${defacing.algorithm_version || "n/a"})` : "—"],
      ["Defacing modality / mask", defacing ? `${defacing.modality || "T1w"} · mask=${defacing.defacing_mask_available ? "available" : "none"}` : "—"],
      ["Defacing hashes", defaceHashText],
      ["Metadata sanitization", defacing?.metadata_sanitization?.status ?? "—"],
      ["Privacy audit", defacing?.privacy_export_gate?.overall_status ?? "—"],
      ["Manual review", defacing?.manual_visual_review_required === false ? "Reviewed" : "REQUIRED"],
    ];

    if ($("qcFacts")) {
      $("qcFacts").innerHTML = facts
        .map(([label, value]) => `<div class="qc-fact"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`)
        .join("");
    }

    state.lastFdSeries = detail.fd_series || [];
    drawLineChart($("fdChart"), state.lastFdSeries, "#0879aa", "FD (mm)");

    const imageNames = [
      ["qc_registration_epi_to_t1w.png", "EPI → T1w registration"],
      ["qc_registration_t1w_to_mni.png", "T1w → MNI normalization"],
      ["qc_tissue_masks.png", "Tissue masks"],
      ["qc_parcellation_cc200.png", "CC200 parcellation"],
    ];
    if ($("qcImages")) {
      $("qcImages").innerHTML = imageNames
        .map(([filename, label]) => `
          <figure class="qc-image">
            <a href="${root}/artifact/${filename}" target="_blank" rel="noopener">
              <img loading="lazy" src="${root}/artifact/${filename}" alt="${escapeHtml(label)}">
            </a>
            <figcaption>${escapeHtml(label)}</figcaption>
          </figure>`)
        .join("");
    }

    renderModel(detail.model_prediction);
    await loadConnectivity();
    state.lastTimeseriesSeries = null;
    state.lastTimeseriesEmptyMsg = "Click a connectivity cell or select an ROI";
    drawEmptyCanvas($("timeseriesCanvas"), state.lastTimeseriesEmptyMsg);
  } catch (error) {
    showToast(error.message);
  } finally {
    state.loadingSubject = false;
  }
}

async function refreshSelectedCohort() {
  if (!state.selectedRunId) return;
  try {
    const id = encodeURIComponent(state.selectedRunId);
    const [cohort, procData, logData] = await Promise.all([
      api(`/api/runs/${id}`),
      api(`/api/runs/${id}/process`).catch(() => null),
      api(`/api/runs/${id}/log`).catch(() => null),
    ]);
    const subjects = cohort.subjects || [];
    const done = subjects.filter((s) => s.status === "SUCCESS").length;
    const failed = subjects.filter((s) => s.status === "FAILED" || s.status === "TERMINATED").length;
    const total = subjects.length;
    const terminal =
      cohort.status === "SUCCESS" ||
      cohort.status === "FAILED" ||
      cohort.status === "PARTIAL_FAILURE" ||
      cohort.status === "TERMINATED";

    let currentStageNum = null;
    let currentStageTitle = "";
    if (logData?.available && logData.text) {
      const stageMatches = Array.from(String(logData.text).matchAll(/\[Stage\s+(\d+)\/23\]\s*([^\n]*)/g));
      if (stageMatches.length) {
        const last = stageMatches[stageMatches.length - 1];
        const parsed = Number(last[1]);
        if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 23) {
          currentStageNum = parsed;
          currentStageTitle = String(last[2] || "").replace(/\.{3}$/, "").trim();
        }
      }
    }

    const cohortPct = total ? Math.round((done / total) * 100) : 0;
    const stagePct = terminal && done === total
      ? 100
      : currentStageNum !== null
        ? Math.round((currentStageNum / 23) * 100)
        : 0;
    const procLabel = procData?.status ? ` · proc=${procData.status}` : "";

    if ($("runnerStepper")) $("runnerStepper").classList.remove("is-hidden");
    if ($("stepStageName")) {
      $("stepStageName").textContent = terminal
        ? `Cohort ${cohort.status} (${done}/${total} subjects${procLabel})`
        : `Executing cohort (${done}/${total} subjects completed${procLabel})`;
    }
    if ($("stepPct")) $("stepPct").textContent = `${cohortPct}%`;
    if ($("stepProgressBar")) $("stepProgressBar").value = cohortPct;

    if ($("stepSubStageName")) {
      $("stepSubStageName").textContent = terminal && done === total
        ? "Stage 23/23 · Completed"
        : currentStageNum !== null
          ? `Stage ${currentStageNum}/23${currentStageTitle ? ` · ${currentStageTitle}` : ""}`
          : "Stage 0/23 · Starting";
    }
    if ($("stepSubStagePct")) $("stepSubStagePct").textContent = `${stagePct}%`;
    if ($("stepSubStageBar")) $("stepSubStageBar").value = stagePct;

    if (state.activePollTimer) {
      clearTimeout(state.activePollTimer);
      state.activePollTimer = null;
    }
    if (!terminal && typeof setTimeout === "function" && !state.health?.demo_mode) {
      state.activePollTimer = setTimeout(() => {
        refreshSelectedCohort();
      }, 1000);
      if (state.activePollTimer && typeof state.activePollTimer.unref === "function") {
        state.activePollTimer.unref();
      }
    }
    if ($("stepLogBox")) {
      if (logData?.available && logData.text) {
        const lines = String(logData.text).trim().split("\n");
        $("stepLogBox").textContent = lines.slice(-6).join("\n");
      } else {
        $("stepLogBox").textContent = cohort.status === "TERMINATED"
          ? (cohort.terminated_reason || "Run was terminated.")
          : failed
          ? `${failed} subject(s) failed. Open Runner Log for details.`
          : terminal
          ? "Cohort completed cleanly."
          : "Pipeline running sequentially; subject artifacts appear on completion.";
      }
    }

    if ($("selectedRunTitle")) {
      $("selectedRunTitle").textContent = `Quality Control Studio — ${cohort.cohort_run_id || cohort.cohort_id}`;
    }
    if ($("selectedRunSub")) {
      $("selectedRunSub").textContent =
        cohort.status === "TERMINATED" && cohort.terminated_reason
          ? `${cohort.status} (${cohort.terminated_reason}) · ${fmtDate(cohort.created_utc)} · STRICTLY_SYNTHETIC_ONLY`
          : `${cohort.status} · ${fmtDate(cohort.created_utc)} · STRICTLY_SYNTHETIC_ONLY`;
    }
    if ($("viewRunLog")) $("viewRunLog").disabled = false;

    const previous = state.selectedSubjectId;
    const selectable = subjects.filter((s) => s.status === "SUCCESS");
    if ($("subjectSelect")) {
      $("subjectSelect").innerHTML = subjects.length
        ? subjects
            .map(
              (s) =>
                `<option value="${escapeHtml(s.subject_id)}" ${s.status !== "SUCCESS" ? "disabled" : ""}>${escapeHtml(s.subject_id)} · ${escapeHtml(s.status)}</option>`
            )
            .join("")
        : '<option value="">No subjects recorded yet</option>';
      $("subjectSelect").disabled = selectable.length === 0;
    }

    if (selectable.length) {
      const chosen = selectable.some((s) => s.subject_id === previous) ? previous : selectable[0].subject_id;
      if ($("subjectSelect")) $("subjectSelect").value = chosen;
      if (state.selectedSubjectId !== chosen || state.lastDetailRun !== state.selectedRunId) {
        state.lastDetailRun = state.selectedRunId;
        await loadSubject(chosen);
        await refreshPipelineVerification();
      }
    } else {
      state.selectedSubjectId = null;
      clearSubjectView();
      if (terminal) {
        await refreshPipelineVerification();
      }
    }
  } catch (error) {
    showToast(error.message);
  }
}

function clearSelectedRun() {
  state.selectedRunId = null;
  state.selectedSubjectId = null;
  state.lastDetailRun = null;
  writeSessionValue(RUN_STORAGE_KEY, "");
  writeSessionValue(SUBJECT_STORAGE_KEY, "");
  syncUrlState(activeTabName, null);
  renderRuns();
  clearSubjectView();
  if ($("runnerStepper")) $("runnerStepper").classList.add("is-hidden");
  if ($("viewRunLog")) $("viewRunLog").disabled = true;
  if ($("selectedRunTitle")) $("selectedRunTitle").textContent = "Quality control — No run selected";
  if ($("selectedRunSub")) $("selectedRunSub").textContent = "Select a synthetic cohort to inspect quality control metrics and overlays.";
}

async function selectCohort(cohortId) {
  state.selectedRunId = cohortId;
  state.selectedSubjectId = null;
  state.lastDetailRun = null;
  writeSessionValue(RUN_STORAGE_KEY, cohortId);
  writeSessionValue(SUBJECT_STORAGE_KEY, "");
  syncUrlState("results", cohortId);
  renderRuns();
  clearSubjectView();
  switchView("results", true);
  await refreshSelectedCohort();
}

async function refreshRuns() {
  try {
    const data = await api("/api/runs");
    state.runs = data.runs || [];
    if (!state.selectedRunId) {
      const savedRun = getInitialRunId();
      if (savedRun && state.runs.some((r) => r.cohort_id === savedRun)) {
        state.selectedRunId = savedRun;
        state.selectedSubjectId = readSessionValue(SUBJECT_STORAGE_KEY);
        writeSessionValue(RUN_STORAGE_KEY, savedRun);
        syncUrlState(activeTabName, savedRun);
      }
    }
    renderRuns();
    updateStats();
    if (state.selectedRunId) {
      await refreshSelectedCohort();
    }
  } catch (error) {
    showToast(error.message);
  }
}

async function startRun(event) {
  if (event && typeof event.preventDefault === "function") event.preventDefault();
  if (!state.backendConnected) {
    showToast("Backend not connected.");
    return;
  }
  const button = $("btnRunPipeline");
  if (button) {
    button.disabled = true;
    button.textContent = "Starting synthetic pipeline…";
  }
  const payload = {
    n_subjects: Number($("ctrlSubjects")?.value || 1),
    t_vol: Number($("ctrlVolumes")?.value || 130),
    seed: Number($("ctrlSeed")?.value || 42),
    atlas_mode: $("ctrlAtlas")?.value || "synthetic_phantom",
    synthetic_fieldmap: $("ctrlFieldmap")?.value || "direct_hz",
    registration_profile: $("ctrlRegistrationProfile")?.value || "full",
    model_inference: Boolean($("modelInference")?.checked),
  };
  try {
    const started = await api("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.selectedRunId = started.cohort_id;
    state.selectedSubjectId = null;
    state.lastDetailRun = null;
    clearSubjectView();
    await refreshRuns();
    showToast(`Synthetic MRI cohort ${started.cohort_id} started.`);
  } catch (error) {
    showToast(error.message);
  } finally {
    if (button) {
      button.disabled = !state.backendConnected || Boolean(state.health?.demo_mode);
      button.innerHTML = '<span>▶</span> Run Synthetic Pipeline';
    }
  }
}

async function refreshAuthorizationStatus() {
  try {
    const [auth, readinessDirect] = await Promise.all([
      api("/api/authorization"),
      api("/api/authorization/readiness").catch(() => null),
    ]);

    if ($("authExecPolicy")) $("authExecPolicy").textContent = auth.execution_policy || "STRICTLY_SYNTHETIC_ONLY";
    if ($("authOverallState")) $("authOverallState").textContent = auth.authorization_status || "NOT_AUTHORIZED";
    if ($("kpiAuthStatus")) {
      $("kpiAuthStatus").textContent = auth.authorization_status === "AUTHORIZED" ? "AUTHORIZED" : "LOCKED";
    }
    if ($("kpiAuthDesc")) {
      $("kpiAuthDesc").textContent = `${auth.pending_items_count ?? 23} requirements pending`;
    }
    if ($("authDatasetStatus")) {
      $("authDatasetStatus").textContent = `${auth.dataset_authorization_status || "PENDING"} (${auth.dataset_id || "sub-01"})`;
    }
    if ($("authSignatureStatus")) $("authSignatureStatus").textContent = auth.signature_status || "MISSING_SIGNATURE";
    if ($("authApprovalRef")) {
      $("authApprovalRef").textContent = auth.institutional_approval_reference || auth.approval_reference_status || "PENDING_APPROVAL_REFERENCE";
    }
    if ($("authExpiryStatus")) $("authExpiryStatus").textContent = auth.expiry_status || "NO_EXPIRY_DATE";
    if ($("statPendingCount")) $("statPendingCount").textContent = String(auth.pending_items_count ?? 23);
    if ($("authBadge")) $("authBadge").textContent = auth.badge || "REAL DATA PROCESSING LOCKED";

    const blockersList = $("authBlockersList");
    const uniqueBlockers = Array.isArray(auth.blockers)
      ? Array.from(new Set(auth.blockers.map((b) => String(b).trim()).filter(Boolean)))
      : [];
    if (blockersList) {
      blockersList.innerHTML = uniqueBlockers.map((b) => `<li>${escapeHtml(b)}</li>`).join("");
    }

    const readiness = auth.evidence_readiness || readinessDirect;
    if (readiness) {
      if ($("authReadinessStateBadge")) {
        $("authReadinessStateBadge").textContent = `${readiness.display_readiness_state || "PENDING"} (${readiness.overall_authorization_state || "NOT_AUTHORIZED"})`;
      }
      if ($("authReadinessIec")) $("authReadinessIec").textContent = readiness.iec_evidence_status || "PENDING";
      if ($("authReadinessDua")) $("authReadinessDua").textContent = readiness.dataset_dua_status || "PENDING";
      if ($("authReadinessInst")) $("authReadinessInst").textContent = readiness.institutional_authorization_status || "PENDING";
      if ($("authReadinessPrivacy")) $("authReadinessPrivacy").textContent = readiness.privacy_infosec_status || "PENDING";
      if ($("authReadinessParticipant")) $("authReadinessParticipant").textContent = readiness.participant_scope_status || "PENDING";
      if ($("authReadinessProtocolExpiry")) {
        $("authReadinessProtocolExpiry").textContent = `${readiness.protocol_version || "PoC-V2-23stage"} · ${readiness.evidence_expiry_state || "NO_EXPIRY_DATE"}`;
      }
      const outList = $("authReadinessOutstanding");
      if (outList && Array.isArray(readiness.outstanding_requirements)) {
        const seen = new Set(uniqueBlockers);
        const uniqueOut = Array.from(new Set(readiness.outstanding_requirements.map((r) => String(r).trim()).filter(Boolean)))
          .filter((r) => !seen.has(r));
        outList.innerHTML = uniqueOut.map((req) => `<li>${escapeHtml(req)}</li>`).join("");
      }
    }
  } catch (err) {
    if ($("authBlockersList")) {
      $("authBlockersList").innerHTML = "<li>Could not fetch research authorization status from server.</li>";
    }
  }
}

async function refreshPilotReadiness() {
  try {
    const pilot = await api("/api/pilot/readiness");
    if ($("pilotPersistentWarning")) {
      $("pilotPersistentWarning").textContent =
        pilot.persistent_warning || "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED";
    }
    if ($("pilotSlotsCount")) $("pilotSlotsCount").textContent = String(pilot.pilot_slots_count ?? 6);
    if ($("pilotSynthStatus")) $("pilotSynthStatus").textContent = pilot.synthetic_execution_status || "—";
    if ($("pilotAuthStatus")) {
      $("pilotAuthStatus").textContent = `${pilot.authorization_status || "NOT_AUTHORIZED"} (${pilot.readiness_state || "PENDING_EVIDENCE"})`;
    }
    if ($("pilotQcSummary")) $("pilotQcSummary").textContent = pilot.qc_threshold_status || "—";

    const dry = pilot.latest_dry_run;
    if ($("pilotResourceSummary")) {
      $("pilotResourceSummary").textContent = dry
        ? `${dry.succeeded ?? 0}/${dry.total_subjects ?? 6} OK · max ${dry.max_peak_rss_gb ?? "—"} GB · ${dry.total_runtime_seconds ?? "—"} s`
        : "No synthetic dry run recorded yet";
    }

    const avail = pilot.tool_availability || {};
    const presentCount = Object.values(avail).filter(Boolean).length;
    const totalTools = Object.keys(avail).length || 0;
    if ($("pilotToolsSummary")) {
      $("pilotToolsSummary").textContent = `${presentCount}/${totalTools} host tools present (dcm2niix=${avail.dcm2niix ? "yes" : "no"})`;
    }

    const warnEl = $("pilotToolWarningsList");
    if (warnEl) {
      const items = [...(Array.isArray(pilot.missing_tool_warnings) ? pilot.missing_tool_warnings : [])];
      if (dry && Array.isArray(dry.failures) && dry.failures.length) {
        dry.failures.forEach((f) => items.push(`Dry-run failure (${f.subject_id}): ${f.error}`));
      }
      if (!items.length) items.push("All checked host tools available.");
      warnEl.innerHTML = items.map((w) => `<li>${escapeHtml(w)}</li>`).join("");
    }

    const body = $("pilotSlotsBody");
    if (body && Array.isArray(pilot.slots)) {
      body.innerHTML = pilot.slots.map((slot) => {
        const synthLabel = slot.synthetic_status || slot.pipeline_status || "PENDING";
        const qcText = slot.n_rois != null
          ? `${slot.n_rois} ROIs / ${(slot.n_connectivity_features ?? 0).toLocaleString()} edges`
          : (slot.qc_status || "PENDING");
        const resText = slot.error
          ? `ERROR: ${slot.error}`
          : slot.runtime_seconds != null
          ? `${slot.runtime_seconds} s · ${slot.peak_rss_gb ?? "—"} GB`
          : "Pending dry run";
        return `<tr>
          <td><strong>${escapeHtml(slot.placeholder_id)}</strong></td>
          <td><span class="status-tag status-failed">${escapeHtml(slot.authorization_status || "PENDING_NOT_AUTHORIZED")}</span></td>
          <td>${escapeHtml(synthLabel)}</td>
          <td>${escapeHtml(slot.stc_status || "—")}</td>
          <td>${escapeHtml(slot.sdc_status || "—")}</td>
          <td>${escapeHtml(slot.defacing_status || "—")}</td>
          <td>${escapeHtml(qcText)}</td>
          <td>${escapeHtml(resText)}</td>
        </tr>`;
      }).join("");
    }
  } catch (err) {
    // Non-blocking
  }
}

async function refreshPipelineVerification() {
  try {
    const data = await api("/api/pipeline/verification");
    const stages = Array.isArray(data.stages) ? data.stages : [];
    const totalStages = data.stages_total ?? 23;
    const isPassStatus = (st) => st === "VERIFIED" || st === "PASSED" || st === "APPLIED" || st === "COMPLETE" || String(st).startsWith("APPLIED_");
    const isFailStatus = (st) => st === "FAILED" || String(st).startsWith("FAILED_") || String(st).startsWith("REJECTED_");
    const isWarnStatus = (st) => st === "WARN" || String(st).startsWith("WARN_");
    const isIncompleteStatus = (st) => st === "INCOMPLETE" || String(st).startsWith("INCOMPLETE_");
    const isSkipStatus = (st) => String(st).startsWith("SKIPPED_");
    const isPreFailCompletedStatus = (st) => st === "COMPLETED_BEFORE_FAILURE";

    const verifiedCount = data.stages_verified ?? stages.filter((s) => isPassStatus(s.status)).length;
    const skippedCount = data.stages_skipped ?? stages.filter((s) => isSkipStatus(s.status)).length;
    const hasFailure = data.status === "FAILED" || stages.some((s) => isFailStatus(s.status));
    const anyExecuted = stages.some((s) => s.status && s.status !== "NOT_RUN") || verifiedCount > 0 || skippedCount > 0;
    const allPassOrSkip = stages.length > 0 && stages.every((s) => isPassStatus(s.status) || isSkipStatus(s.status));
    const mqc = data.motion_qc && typeof data.motion_qc === "object" ? data.motion_qc : null;
    const mqcVerdict = mqc && mqc.verdict ? String(mqc.verdict) : "";
    const mqcReason = mqc && mqc.reason ? String(mqc.reason) : "";
    const mqcVerdictUpper = mqcVerdict ? mqcVerdict.toUpperCase() : "";
    const baseStatus = data.status || (hasFailure ? "FAILED" : !anyExecuted ? "NOT_RUN" : allPassOrSkip ? "VERIFIED" : "PARTIAL");
    const derivedStatus = (baseStatus === "VERIFIED" && mqcVerdictUpper !== "PASS") ? "STAGES_RAN" : baseStatus;
    const qcLabel = mqcVerdictUpper || "NOT_EVALUATED";
    const fallbackBadge = derivedStatus === "STAGES_RAN"
      ? `STAGES RAN (${verifiedCount}/${totalStages} passed, ${skippedCount} skipped) · MOTION QC: ${qcLabel}`
      : `SYNTHETIC PIPELINE ${derivedStatus} (${verifiedCount}/${totalStages} passed, ${skippedCount} skipped)`;
    const topBadgeText = derivedStatus === "STAGES_RAN"
      ? `STAGES RAN (${verifiedCount}/${totalStages} passed, ${skippedCount} skipped) · MOTION QC: ${qcLabel}`
      : `${derivedStatus} (${verifiedCount}/${totalStages} passed, ${skippedCount} skipped)`;

    if ($("verificationBadge")) {
      $("verificationBadge").textContent = (derivedStatus === "STAGES_RAN" && data.status === "VERIFIED")
        ? fallbackBadge
        : (data.badge || fallbackBadge);
      $("verificationBadge").className = derivedStatus === "VERIFIED" ? "auth-approved-badge" : "auth-locked-badge";
    }
    if ($("verifBadgeTop")) {
      $("verifBadgeTop").textContent = topBadgeText;
      if (derivedStatus === "FAILED" || hasFailure) {
        $("verifBadgeTop").className = "panel-badge badge-red";
      } else if (derivedStatus === "VERIFIED") {
        $("verifBadgeTop").className = "panel-badge badge-green";
      } else {
        $("verifBadgeTop").className = "panel-badge badge-amber";
      }
    }
    const isSavedRun = typeof data.stage_status_source === "string" && data.stage_status_source.startsWith("run:");
    const savedRunDate = data.stage_status_created_utc ? fmtDate(data.stage_status_created_utc) : "";
    if ($("verifMotionQcBadge")) {
      if (mqcVerdict) {
        $("verifMotionQcBadge").textContent = `Motion QC: ${mqcVerdict}`;
        if (mqcVerdict === "REJECT") {
          $("verifMotionQcBadge").className = "panel-badge badge-red";
        } else if (mqcVerdict === "PASS") {
          $("verifMotionQcBadge").className = "panel-badge badge-green";
        } else {
          $("verifMotionQcBadge").className = "panel-badge badge-amber";
        }
      } else {
        $("verifMotionQcBadge").textContent = "";
        $("verifMotionQcBadge").className = "panel-badge is-hidden";
      }
    }
    if ($("verifRunMeta")) {
      const parts = [];
      if (isSavedRun) {
        const datePart = savedRunDate && savedRunDate !== "—" ? ` · ${savedRunDate}` : "";
        parts.push(`<span class="verif-prev-run">Previous run (${escapeHtml(data.stage_status_source.slice(4))}${escapeHtml(datePart)})</span>`);
      }
      if (mqcVerdict) {
        const cls = mqcVerdict === "REJECT" ? "verif-mqc-reject" : mqcVerdict === "PASS" ? "verif-mqc-pass" : "verif-mqc-warn";
        const reasonText = mqcReason ? ` — ${escapeHtml(mqcReason)}` : "";
        parts.push(`<span class="${cls}">Motion QC: ${escapeHtml(mqcVerdict)}${reasonText}</span>`);
      }
      if (parts.length > 0) {
        $("verifRunMeta").innerHTML = parts.join(" ");
        $("verifRunMeta").className = mqcVerdict === "REJECT" ? "verif-run-meta is-reject" : "verif-run-meta";
      } else {
        $("verifRunMeta").innerHTML = "";
        $("verifRunMeta").className = "verif-run-meta is-hidden";
      }
    }
    if ($("verifPipelineStatus")) {
      const srcParts = [];
      if (isSavedRun) {
        srcParts.push(savedRunDate && savedRunDate !== "—" ? `Previous run · ${savedRunDate} · ${data.stage_status_source}` : `Previous run · ${data.stage_status_source}`);
      } else if (data.stage_status_source && data.stage_status_source !== "NOT_RUN") {
        srcParts.push(data.stage_status_source);
      }
      if (mqcVerdict) {
        srcParts.push(`Motion QC: ${mqcVerdict}`);
      }
      const srcSuffix = srcParts.length ? ` · ${srcParts.join(" · ")}` : "";
      $("verifPipelineStatus").textContent = `${derivedStatus} (${verifiedCount}/${totalStages} passed, ${skippedCount} skipped${srcSuffix})`;
    }
    if ($("verifRealDataStatus")) {
      $("verifRealDataStatus").textContent = data.safety_gate?.real_scan_pipeline_status || "LOCKED (Pending Auth)";
    }
    if ($("verifAtlasStatus")) {
      $("verifAtlasStatus").textContent = `${data.parcellation?.atlas || "Craddock CC200"} (${data.parcellation?.rois ?? 200} ROIs)`;
    }
    if ($("verifFeaturesStatus")) {
      $("verifFeaturesStatus").textContent = `${(data.parcellation?.edges ?? 19900).toLocaleString()} Edges (All Finite)`;
    }
    if ($("kpiAtlasFeatures")) {
      $("kpiAtlasFeatures").textContent = (data.parcellation?.edges ?? 19900).toLocaleString();
    }
    if ($("kpiAtlasDesc")) {
      $("kpiAtlasDesc").textContent = `CC200 · ${data.parcellation?.rois ?? 200} ROIs`;
    }

    const stagesWrap = $("stageListWrap");
    if (stagesWrap && Array.isArray(data.stages)) {
      stagesWrap.innerHTML = data.stages.map((s) => {
        const st = String(s.status || "NOT_RUN");
        let itemClass = "not-run";
        if (isPassStatus(st)) itemClass = "completed";
        else if (isFailStatus(st)) itemClass = "failed";
        else if (isWarnStatus(st)) itemClass = "warn";
        else if (isIncompleteStatus(st)) itemClass = "incomplete";
        else if (isSkipStatus(st)) itemClass = "skipped";
        else if (isPreFailCompletedStatus(st)) itemClass = "completed-before-failure";
        return `<div class="stage-item ${itemClass}">
          <span class="stage-dot"></span>
          <span class="stage-num">${String(s.stage).padStart(2, "0")}</span>
          <span class="stage-title">${escapeHtml(s.name)}</span>
          <span class="stage-status-lbl">${escapeHtml(st)}</span>
        </div>`;
      }).join("");
    }

    if (data.report?.correlation_recovery) {
      const cr = data.report.correlation_recovery;
      if ($("verifCorrPos")) {
        $("verifCorrPos").textContent = `r = +${cr.positive_pair.recovered_pearson_r.toFixed(4)} (Target > 0.70)`;
      }
      if ($("verifCorrNeg")) {
        $("verifCorrNeg").textContent = `r = ${cr.negative_pair.recovered_pearson_r.toFixed(4)} (Target < -0.65)`;
      }
    } else {
      const corrFallback = data.correlation_recovery?.status || "NOT_RUN";
      if ($("verifCorrPos")) $("verifCorrPos").textContent = corrFallback;
      if ($("verifCorrNeg")) $("verifCorrNeg").textContent = corrFallback;
    }

    const fmtSource = (obj) => {
      if (!obj) return "—";
      const lbl = obj.source_label || "—";
      const dt = obj.source_date_utc ? fmtDate(obj.source_date_utc) : "";
      return dt && dt !== "—" ? `${lbl} · ${dt}` : lbl;
    };

    const stc = data.slice_timing;
    if (stc) {
      if ($("verifStcBadge")) $("verifStcBadge").textContent = stc.badge || data.slice_timing_badge || "STC STATUS";
      if ($("verifStcSource")) $("verifStcSource").textContent = fmtSource(stc);
      if ($("verifStcStatus")) $("verifStcStatus").textContent = stc.status || "—";
      if ($("verifStcTr")) $("verifStcTr").textContent = stc.tr_seconds == null ? "BIDS-driven" : `${stc.tr_seconds.toFixed(2)} s`;
      if ($("verifStcSliceCount")) $("verifStcSliceCount").textContent = stc.slice_count == null ? "Per-axis NIfTI" : `${stc.slice_count} slices`;
      if ($("verifStcDirection")) $("verifStcDirection").textContent = stc.acquisition_direction || "Header-validated";
      if ($("verifStcRefTime")) {
        $("verifStcRefTime").textContent = stc.reference_time_seconds == null
          ? (stc.temporal_origin_shift_note || "+TR/2")
          : `${stc.reference_time_seconds.toFixed(2)} s`;
      }
      if ($("verifStcInterp")) $("verifStcInterp").textContent = stc.interpolation_method || "cubic_spline";
      if ($("verifStcCorrectedSlices")) $("verifStcCorrectedSlices").textContent = stc.corrected_slices ?? "—";
      const vm = stc.validation_metrics;
      if ($("verifStcMetrics")) {
        $("verifStcMetrics").textContent = vm
          ? `RMSE ${vm.rmse_before.toFixed(4)} → ${vm.rmse_after.toFixed(5)} (${vm.rmse_reduction_percent.toFixed(2)}% drop)`
          : "No external STC validation summary";
      }
      if ($("verifStcAuthStatus")) $("verifStcAuthStatus").textContent = stc.real_data_authorization_status || "NOT_AUTHORIZED";
      const warnList = $("verifStcWarnings");
      if (warnList) {
        const items = Array.isArray(stc.missing_metadata_warnings) ? stc.missing_metadata_warnings : [];
        warnList.innerHTML = items.map((w) => `<li>${escapeHtml(w)}</li>`).join("");
      }
    }

    const sdc = data.susceptibility_distortion;
    if (sdc) {
      if ($("verifSdcBadge")) $("verifSdcBadge").textContent = sdc.badge || data.susceptibility_distortion_badge || "SDC STATUS";
      if ($("verifSdcSource")) $("verifSdcSource").textContent = fmtSource(sdc);
      if ($("verifSdcStatus")) {
        const stEl = $("verifSdcStatus");
        stEl.textContent = sdc.status || "NOT_ASSESSED";
        stEl.className = "auth-item-val";
        if (String(sdc.status).startsWith("APPLIED_")) stEl.classList.add("sdc-status-applied");
        else if (String(sdc.status).startsWith("SKIPPED_") || String(sdc.status).startsWith("MODULE_READY")) stEl.classList.add("sdc-status-skipped");
        else if (String(sdc.status).startsWith("FAILED_")) stEl.classList.add("sdc-status-failed");
      }
      if ($("verifSdcAssoc")) $("verifSdcAssoc").textContent = sdc.bids_association || "B0FieldIdentifier / IntendedFor";
      if ($("verifSdcPe")) {
        const dirs = Array.isArray(sdc.pe_directions_verified) ? sdc.pe_directions_verified.join(", ") : "—";
        $("verifSdcPe").textContent = sdc.readout_time_seconds != null
          ? `${sdc.primary_pe_direction || "j"} (${dirs}) · TRT=${sdc.readout_time_seconds} s`
          : dirs;
      }
      if ($("verifSdcTools")) $("verifSdcTools").textContent = sdc.external_tools_summary || "—";
      if ($("verifSdcPepolarStatus")) $("verifSdcPepolarStatus").textContent = sdc.pepolar_tool_status || "—";
      const sm = sdc.validation_metrics;
      if ($("verifSdcJacobian")) {
        $("verifSdcJacobian").textContent = sm?.min_jacobian != null
          ? `min J = ${Number(sm.min_jacobian).toFixed(4)} | folding = ${sm.folding_voxel_count ?? 0}`
          : "J > 0 enforced";
      }
      if ($("verifSdcMetrics")) {
        $("verifSdcMetrics").textContent = sm?.ncc_after != null
          ? `NCC ${Number(sm.ncc_before).toFixed(4)} → ${Number(sm.ncc_after).toFixed(4)}`
          : "No external SDC validation summary";
      }
      if ($("verifSdcAuthStatus")) $("verifSdcAuthStatus").textContent = sdc.real_data_authorization_status || "NOT_AUTHORIZED";
      const sdcWarn = $("verifSdcWarnings");
      if (sdcWarn) {
        const items = Array.isArray(sdc.warnings) ? sdc.warnings : [];
        sdcWarn.innerHTML = items.map((w) => `<li>${escapeHtml(w)}</li>`).join("");
      }
    }

    const def = data.defacing;
    if (def) {
      if ($("verifDefaceBadge")) $("verifDefaceBadge").textContent = def.badge || data.defacing_badge || "DEFACING STATUS";
      if ($("verifDefaceSource")) $("verifDefaceSource").textContent = fmtSource(def);
      if ($("verifDefaceStatus")) $("verifDefaceStatus").textContent = def.status || "—";
      if ($("verifDefaceAlgo")) $("verifDefaceAlgo").textContent = def.selected_algorithm || "none";
      if ($("verifDefaceVersion")) {
        $("verifDefaceVersion").textContent = def.algorithm_version || (def.pydeface_available ? "installed" : "unavailable");
      }
      if ($("verifDefaceHashes")) $("verifDefaceHashes").textContent = def.input_output_hashes || "—";
      if ($("verifDefaceModality")) $("verifDefaceModality").textContent = def.anatomical_modality || "T1w";
      if ($("verifDefaceMask")) $("verifDefaceMask").textContent = def.defacing_mask_availability || "Not available";
      if ($("verifDefaceOutputVal")) $("verifDefaceOutputVal").textContent = def.output_validation_status || "—";
      if ($("verifDefaceMetaStatus")) $("verifDefaceMetaStatus").textContent = def.metadata_sanitization_status || "—";
      if ($("verifDefacePrivacyStatus")) $("verifDefacePrivacyStatus").textContent = def.privacy_audit_status || "—";
      if ($("verifDefaceManualReview")) {
        $("verifDefaceManualReview").textContent = def.manual_visual_review_required
          ? "REQUIRED (Manual Visual Review)"
          : "Approved";
      }
      const defWarn = $("verifDefaceWarnings");
      if (defWarn) {
        const allItems = [
          ...(Array.isArray(def.warnings) ? def.warnings : []),
          ...(Array.isArray(def.failure_reasons) ? def.failure_reasons : []),
        ];
        defWarn.innerHTML = (allItems.length ? allItems : ["No warnings recorded."])
          .map((w) => `<li>${escapeHtml(w)}</li>`)
          .join("");
      }
    }
  } catch (err) {
    // Non-blocking
  }
}

function metadataSummary(metadata) {
  if (!metadata || typeof metadata !== "object") return "";
  const list = (items) => (Array.isArray(items) && items.length ? items.join(", ") : "none");
  const parts = [
    `Missing acquisition fields: ${list(metadata.missing)}`,
    `Invalid: ${list(metadata.invalid)}`
  ];
  if (metadata.required_missing_or_invalid?.length) {
    parts.push(`Processing cannot continue without: ${list(metadata.required_missing_or_invalid)}`);
  }
  return parts.join(" · ");
}

function readParticipantInfo() {
  const info = {};
  const text = (id) => String($(id)?.value ?? "").trim();
  if (text("participantAge")) info.age_years = Number(text("participantAge"));
  if (text("participantSex")) info.sex = text("participantSex");
  if (text("participantSite")) info.site = text("participantSite");
  if (text("participantScanner")) info.scanner = text("participantScanner");
  return info;
}

function describeUploadRun(result) {
  const labels = {
    NOT_VALIDATED: "Not run: upload did not pass validation",
    BLOCKED_AUTHORIZATION: "Blocked: research authorization not granted",
    BLOCKED_EXECUTION_DISABLED: "Blocked: real-scan processing is disabled",
    COMPLETED: "Run completed",
    FAILED: "Run failed"
  };
  return `${labels[result?.status] || "Not run"}. ${result?.reason || ""}`.trim();
}

async function runUpload() {
  const sessionId = state.uploadRunSessionId;
  const status = $("uploadRunStatus");
  const button = $("runUploadButton");
  if (!sessionId) return;
  if (button) button.disabled = true;
  if (status) status.textContent = "Checking authorization…";
  try {
    const result = await api(`/api/intake/sessions/${encodeURIComponent(sessionId)}/run`, { method: "POST" });
    if (status) status.textContent = describeUploadRun(result);
  } catch (error) {
    if (status) status.textContent = `Not run. ${error.message}`;
  } finally {
    if (button) button.disabled = false;
  }
}

function renderIntakeResult(sessionId, result) {
  $("intakeResult")?.classList.remove("hidden");
  if ($("intakeResultTitle")) {
    $("intakeResultTitle").textContent = `${result.kind === "report" ? "Report extraction" : "MRI scan validation"} · ${result.status || result.validation?.status || result.report_extraction?.status || "COMPLETE"}`;
  }
  const canRequestRun = result.validation?.status === "VALIDATED_WAITING_FOR_RESEARCH_AUTHORIZATION";
  state.uploadRunSessionId = canRequestRun ? sessionId : null;
  $("uploadRunBox")?.classList.toggle("hidden", !canRequestRun);
  if ($("uploadRunStatus")) $("uploadRunStatus").textContent = "";
  if ($("intakeMetadataSummary")) {
    $("intakeMetadataSummary").textContent = metadataSummary(result.validation?.acquisition_metadata);
  }
  if ($("intakeResultText")) {
    $("intakeResultText").textContent = JSON.stringify({ session_id: sessionId, ...result }, null, 2);
  }
  const links = $("intakeArtifactLinks");
  if (!links) return;
  links.replaceChildren();

  const downloadZip = result.download_zip_filename || result.dicom_conversion?.download_zip_filename;
  if (downloadZip && typeof document !== "undefined") {
    const zipBtn = document.createElement("a");
    zipBtn.className = "download-bids-btn";
    zipBtn.href = `/api/intake/sessions/${encodeURIComponent(sessionId)}/download_bids`;
    zipBtn.textContent = `⬇ Download validated BIDS session ZIP (${downloadZip})`;
    links.appendChild(zipBtn);
  }

  const reports = result.report_extraction?.files || [];
  if (typeof document !== "undefined") {
    reports
      .filter((item) => item.text_artifact)
      .forEach((item) => {
        const link = document.createElement("a");
        const filename = item.text_artifact.split("/").pop();
        link.href = `/api/intake/sessions/${encodeURIComponent(sessionId)}/artifacts/${encodeURIComponent(filename)}`;
        link.textContent = `Download extracted text: ${item.filename}`;
        link.target = "_blank";
        link.rel = "noopener";
        links.appendChild(link);
      });
  }
}

function renderDicomInspection(sessionId, data) {
  state.currentDicomSessionId = sessionId;
  const workbench = $("dicomWorkbench");
  if (!workbench) return;
  workbench.classList.remove("hidden");
  if ($("dicomSessionInfo")) {
    $("dicomSessionInfo").textContent = `Session: ${sessionId} · Detected ${data.series_count || 0} series (dcm2niix: ${data.dcm2niix_version || "available"}).`;
  }

  const tbody = $("dicomSeriesTableBody");
  if (!tbody) return;
  tbody.replaceChildren();

  let hasAmbiguous = false;
  const ambiguityReasons = [];

  const seriesList = data.series || [];
  seriesList.forEach((s) => {
    const tr = document.createElement("tr");

    let badgeClass = "badge-other";
    if (s.candidate_scan_type === "T1w") badgeClass = "badge-t1";
    else if (s.candidate_scan_type === "BOLD") badgeClass = "badge-bold";

    if (s.classification_ambiguous) {
      hasAmbiguous = true;
      ambiguityReasons.push(`Series ${s.series_number || s.series_crc}: ${s.ambiguity_reason || "ambiguous modality"}`);
    }

    const trText = s.repetition_time_ms ? `${(s.repetition_time_ms / 1000).toFixed(2)}s` : "—";
    const dimsText = s.dimensions ? s.dimensions.join("×") : "—";
    const crcVal = s.series_crc || s.series_id || "—";
    const sNumVal = s.series_number != null ? s.series_number : "—";

    tr.innerHTML = `
      <td><strong>${escapeHtml(sNumVal)}</strong></td>
      <td><code class="crc-tag">${escapeHtml(String(crcVal))}</code></td>
      <td><div><strong>${escapeHtml(s.series_description || "Series")}</strong></div><small class="protocol-sub">${escapeHtml(s.protocol_name || "")}</small></td>
      <td>${escapeHtml(s.image_count || 1)}</td>
      <td>${escapeHtml(dimsText)}</td>
      <td>${escapeHtml(s.modality || "MR")}</td>
      <td>${escapeHtml(trText)}</td>
      <td><span class="badge ${badgeClass}">${escapeHtml(s.candidate_scan_type)}</span></td>
      <td class="text-center"><input type="radio" name="dicomT1wRadio" value="${escapeHtml(String(crcVal))}" ${s.candidate_scan_type === "T1w" && !s.classification_ambiguous ? "checked" : ""}></td>
      <td class="text-center"><input type="checkbox" name="dicomBoldCheckbox" value="${escapeHtml(String(crcVal))}" ${s.candidate_scan_type === "BOLD" ? "checked" : ""}></td>
    `;
    tbody.appendChild(tr);
  });

  if (hasAmbiguous) {
    $("dicomConfirmRow")?.classList.remove("hidden");
    if ($("dicomAmbiguityText")) $("dicomAmbiguityText").textContent = ambiguityReasons.join(" · ");
    if ($("dicomConfirmCheckbox")) $("dicomConfirmCheckbox").checked = false;
  } else {
    $("dicomConfirmRow")?.classList.add("hidden");
    if ($("dicomConfirmCheckbox")) $("dicomConfirmCheckbox").checked = true;
  }
}

async function inspectDicom(sessionId) {
  const progress = $("intakeProgress");
  if (progress) {
    progress.classList.remove("hidden", "is-auth-blocked");
    progress.textContent = "Inspecting DICOM files with dcm2niix (inspect-only, no images converted)…";
  }
  try {
    const data = await api(`/api/intake/sessions/${encodeURIComponent(sessionId)}/inspect_dicom`, {
      method: "POST",
    });
    if (data.errors && data.errors.length) {
      showToast(data.errors.join("; "));
    }
    renderDicomInspection(sessionId, data);
    if (progress) progress.textContent = `DICOM inspection complete · ${data.series_count || 0} series identified.`;
  } catch (err) {
    if (progress) progress.textContent = `DICOM inspection failed: ${err.message}`;
    showToast(err.message);
  }
}

async function convertDicom() {
  if (!state.currentDicomSessionId) {
    return showToast("No active DICOM session selected.");
  }
  const t1Radio = document.querySelector('input[name="dicomT1wRadio"]:checked');
  if (!t1Radio) {
    return showToast("Select one anatomical T1w series.");
  }
  const boldCheckboxes = Array.from(document.querySelectorAll('input[name="dicomBoldCheckbox"]:checked'));
  if (!boldCheckboxes.length) {
    return showToast("Select at least one resting-state BOLD series.");
  }

  const subjectId = ($("bidsSubjectInput")?.value || "").trim();
  if (!subjectId) {
    return showToast("Enter a BIDS Subject ID (e.g. sub-001).");
  }
  const sessionIdLabel = ($("bidsSessionInput")?.value || "").trim();
  const confirmAmbiguous = Boolean($("dicomConfirmCheckbox")?.checked);

  const boldSeries = boldCheckboxes.map((cb, idx) => ({
    series_id: cb.value,
    run: boldCheckboxes.length > 1 ? idx + 1 : null,
    task: "rest",
  }));

  const payload = {
    subject_id: subjectId,
    session_id_label: sessionIdLabel || null,
    t1w_series: t1Radio.value,
    bold_series: boldSeries,
    confirm_ambiguous: confirmAmbiguous,
  };

  const progress = $("intakeProgress");
  if (progress) {
    progress.classList.remove("hidden", "is-auth-blocked");
    progress.textContent = `Converting series to BIDS (${subjectId}): executing dcm2niix anonymization and NIfTI compression…`;
  }

  const btn = $("convertDicomButton");
  if (btn) btn.disabled = true;
  try {
    const result = await api(
      `/api/intake/sessions/${encodeURIComponent(state.currentDicomSessionId)}/convert_dicom`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    );
    renderIntakeResult(state.currentDicomSessionId, result);
    if (progress) progress.textContent = `Conversion and BIDS validation complete · ${subjectId}`;
    showToast("DICOM converted to valid BIDS session successfully!");
  } catch (err) {
    const rawMsg = err?.message || "Unknown conversion error.";
    const isAuthBlocked =
      rawMsg.includes("Conversion blocked:") ||
      /research authorization|authorization|not approved|hmac|signature|permitted|expired|revoked|rejected|pending/i.test(rawMsg);
    const displayMsg = isAuthBlocked
      ? (rawMsg.includes("Conversion blocked: research authorization not approved for this dataset")
          ? rawMsg
          : `Conversion blocked: research authorization not approved for this dataset (${rawMsg})`)
      : `Conversion stopped: ${rawMsg}`;
    if (progress) {
      progress.classList.remove("hidden");
      progress.classList.toggle("is-auth-blocked", isAuthBlocked);
      progress.textContent = displayMsg;
    }
    showToast(displayMsg);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function uploadIntake(kind, files, button) {
  if (!files || !files.length) {
    showToast("Choose at least one file first.");
    return;
  }
  const progress = $("intakeProgress");
  if (button) button.disabled = true;
  if (progress) progress.classList.remove("hidden", "is-auth-blocked");
  let sessionId = null;
  try {
    if (progress) progress.textContent = "Creating a secure local intake session…";
    const created = await api("/api/intake/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind }),
    });
    sessionId = created.session_id;
    const participant = kind === "scan" ? readParticipantInfo() : {};
    if (Object.keys(participant).length) {
      await api(`/api/intake/sessions/${encodeURIComponent(sessionId)}/participant`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(participant),
      });
    }
    let hasDicom = false;
    for (let index = 0; index < files.length; index++) {
      const file = files[index];
      const fnameLower = file.name.toLowerCase();
      if (fnameLower.endsWith(".dcm") || fnameLower.endsWith(".ima") || fnameLower.endsWith(".zip")) {
        hasDicom = true;
      }
      if (progress) {
        progress.textContent = `Uploading ${index + 1} of ${files.length}: ${file.name} (${(file.size / 1048576).toFixed(1)} MB)…`;
      }
      await api(`/api/intake/sessions/${encodeURIComponent(sessionId)}/files`, {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Upload-Filename": encodeURIComponent(file.name),
        },
        body: file,
      });
    }
    if (progress) {
      progress.textContent = kind === "scan"
        ? "Checking NIfTI dimensions, BOLD metadata and required scan pairing…"
        : "Extracting report text with locally installed PDF/OCR tools…";
    }
    const action = kind === "scan" ? "validate" : "process-reports";
    const result = await api(`/api/intake/sessions/${encodeURIComponent(sessionId)}/${action}`, {
      method: "POST",
    });
    renderIntakeResult(sessionId, result);

    if (kind === "scan" && (hasDicom || result.validation?.dicom_file_count > 0 || result.validation?.status === "DICOM_SERIES_STAGED")) {
      await inspectDicom(sessionId);
    }

    if (progress) progress.textContent = `Intake complete · session ${sessionId}`;
    if (kind === "scan") {
      const vStatus = result.validation?.status;
      const ok = vStatus === "VALIDATED_WAITING_FOR_RESEARCH_AUTHORIZATION";
      showToast(ok
        ? "MRI files uploaded and passed validation."
        : `MRI files uploaded, but validation did not pass (${vStatus || "unknown status"}).`);
    } else {
      showToast("Report upload and extraction completed.");
    }
    await refreshStagedSessions();
  } catch (error) {
    if (progress) {
      progress.textContent = sessionId
        ? `Upload stopped. Intake session ${sessionId} was retained for review. ${error.message}`
        : `Could not create intake session. ${error.message}`;
    }
    showToast(error.message);
  } finally {
    if (button) button.disabled = false;
  }
}

async function refreshStagedSessions() {
  try {
    const data = await api("/api/intake/sessions");
    const select = $("existingSessionSelect");
    if (!select) return;
    const currentVal = select.value;
    select.replaceChildren();
    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = "Select a staged session…";
    select.appendChild(defaultOpt);

    const scanSessions = (data.sessions || []).filter((s) => s.kind === "scan");
    scanSessions.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.session_id;
      const createdStr = s.created_utc ? s.created_utc.slice(0, 16).replace("T", " ") : "";
      opt.textContent = `${s.session_id} (${s.status}, ${createdStr})`;
      select.appendChild(opt);
    });
    if (currentVal && scanSessions.some((s) => s.session_id === currentVal)) {
      select.value = currentVal;
    }
  } catch (err) {
    // Non-blocking
  }
}

function populateRoiSelector() {
  const select = $("roiSelect");
  if (!select || select.options.length > 0 || typeof document === "undefined") return;
  for (let roi = 1; roi <= 200; roi++) {
    const option = document.createElement("option");
    option.value = String(roi);
    option.textContent = `ROI ${String(roi).padStart(3, "0")}`;
    if (roi === 1) option.selected = true;
    select.appendChild(option);
  }
}

function bindEvents() {
  if (typeof document === "undefined") return;

  document.querySelectorAll("[data-switch-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.switchTab));
  });

  document.querySelectorAll(".wb-nav-item[data-nav]").forEach((link) => {
    link.addEventListener("click", () => setNav(link));
  });

  $("runForm")?.addEventListener("submit", startRun);
  $("resumeSessionButton")?.addEventListener("click", () => {
    const sel = $("existingSessionSelect")?.value;
    if (!sel) return showToast("Select a staged session first.");
    inspectDicom(sel);
  });
  $("uploadZipButton")?.addEventListener("click", () => {
    const files = $("sessionZipInput")?.files;
    if (!files || files.length !== 1) return showToast("Choose one complete MRI session ZIP.");
    uploadIntake("scan", files, $("uploadZipButton"));
  });
  $("uploadFilesButton")?.addEventListener("click", () => {
    uploadIntake("scan", $("scanFilesInput")?.files, $("uploadFilesButton"));
  });
  $("uploadReportsButton")?.addEventListener("click", () => {
    uploadIntake("report", $("reportFilesInput")?.files, $("uploadReportsButton"));
  });
  $("closeDicomWorkbench")?.addEventListener("click", () => $("dicomWorkbench")?.classList.add("hidden"));
  $("convertDicomButton")?.addEventListener("click", convertDicom);
  $("inspectDicomAgainButton")?.addEventListener("click", () => {
    if (state.currentDicomSessionId) inspectDicom(state.currentDicomSessionId);
  });
  $("runUploadButton")?.addEventListener("click", runUpload);
  $("closeIntakeResult")?.addEventListener("click", () => $("intakeResult")?.classList.add("hidden"));
  $("refreshRuns")?.addEventListener("click", () => {
    clearSelectedRun();
    refreshRuns();
  });
  $("toggleRunsButton")?.addEventListener("click", () => {
    state.showAllRuns = !state.showAllRuns;
    renderRuns();
  });
  $("subjectSelect")?.addEventListener("change", (event) => loadSubject(event.target.value));
  $("roiSelect")?.addEventListener("change", () => {
    state.selectedRois = { roiA: Number($("roiSelect")?.value || 1), roiB: null };
    loadTimeseries().catch((e) => showToast(e.message));
  });
  $("heatmapCanvas")?.addEventListener("mousemove", handleHeatmapHover);
  $("heatmapCanvas")?.addEventListener("click", (event) => {
    handleHeatmapClick(event).catch((e) => showToast(e.message));
  });
  $("viewRunLog")?.addEventListener("click", async () => {
    if (!state.selectedRunId) return;
    try {
      const result = await api(`/api/runs/${encodeURIComponent(state.selectedRunId)}/log`);
      if ($("runLogText")) {
        $("runLogText").textContent = result.available ? result.text : "No runner log has been written yet.";
      }
      $("runLogPanel")?.classList.remove("hidden");
    } catch (error) {
      showToast(error.message);
    }
  });
  $("closeRunLog")?.addEventListener("click", () => $("runLogPanel")?.classList.add("hidden"));
  $("themeToggle")?.addEventListener("click", () => toggleTheme());
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("scroll", saveScrollPosition, { passive: true });
    window.addEventListener("pagehide", saveScrollPosition);
    window.addEventListener("hashchange", () => {
      const hashTab = String(window.location?.hash || "").replace(/^#/, "");
      if (TAB_ORDER.includes(hashTab) && hashTab !== activeTabName) {
        switchView(hashTab, true);
      }
    });
  }
}

async function init() {
  const savedScrollY = readSavedScrollY();
  const initialTab = getInitialTab();
  applyTheme(getCurrentTheme(), false);
  switchView(initialTab, false);
  populateRoiSelector();
  clearSubjectView();

  try {
    const health = await api("/api/health");
    if (!health || typeof health !== "object" || !("execution_policy" in health)) {
      throw new Error("Backend not connected");
    }
    setOnlineState(health);
    await Promise.all([
      refreshAuthorizationStatus(),
      refreshPilotReadiness(),
      refreshPipelineVerification(),
      refreshRuns(),
      refreshStagedSessions(),
    ]);
    if (state.refreshTimer) clearInterval(state.refreshTimer);
    if (typeof setInterval === "function" && !health.demo_mode) {
      state.refreshTimer = setInterval(refreshRuns, 3000);
      if (state.refreshTimer && typeof state.refreshTimer.unref === "function") {
        state.refreshTimer.unref();
      }
    }
  } catch (error) {
    setOfflineState(error?.message || "Backend not connected");
  }
  if (savedScrollY > 0 && typeof window !== "undefined" && typeof window.scrollTo === "function") {
    const restore = () => window.scrollTo(0, savedScrollY);
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(restore);
    else restore();
  }
}

function bootstrapDashboard() {
  if (state.initialized) return;
  state.initialized = true;
  bindEvents();
  init();
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrapDashboard);
  } else {
    bootstrapDashboard();
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    state,
    api,
    bootstrapDashboard,
    init,
    bindEvents,
    setOfflineState,
    setOnlineState,
    renderModel,
    metadataSummary,
    readParticipantInfo,
    describeUploadRun,
    clearSubjectView,
    clearConnectomeAndTimeseries,
    drawMultipleTimeseries,
    handleHeatmapHover,
    handleHeatmapClick,
    loadConnectivity,
    loadTimeseries,
    loadTimeseriesPair,
    loadSubject,
    selectCohort,
    refreshRuns,
    refreshSelectedCohort,
    refreshAuthorizationStatus,
    refreshPilotReadiness,
    refreshPipelineVerification,
    startRun,
    convertDicom,
    switchView,
    getCurrentTheme,
    applyTheme,
    toggleTheme,
    getChartPalette,
  };
}
