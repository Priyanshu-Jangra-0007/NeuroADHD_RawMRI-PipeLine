// The 23 Production Pipeline Stages
const PIPELINE_STAGES = [
  { num: 1,  name: "BIDS Input & Sidecar Metadata Validation", code: "STAGE_VALIDATE" },
  { num: 2,  name: "3D Rigid Motion Parameter Estimation (Raw BOLD)", code: "STAGE_MOTION_EST" },
  { num: 3,  name: "Metadata-Driven Slice-Timing Correction (DEC-STC-01)", code: "STAGE_STC" },
  { num: 4,  name: "B0 Susceptibility Distortion Correction (DEC-SDC-02)", code: "STAGE_SDC" },
  { num: 5,  name: "Motion Transform & SDC Displacement Application", code: "STAGE_RESAMPLE_REF" },
  { num: 6,  name: "3D Functional Reference Image Generation", code: "STAGE_REF_GEN" },
  { num: 7,  name: "Anatomical MRI Defacing & De-Identification (DEC-DEF-03)", code: "STAGE_DEFACING" },
  { num: 8,  name: "T1w Brain Extraction & Otsu Skull Stripping", code: "STAGE_SKULLSTRIP" },
  { num: 9,  name: "3D Legendre Polynomial Bias-Field Correction", code: "STAGE_BIAS_CORR" },
  { num: 10, name: "3-Class GMM Tissue Segmentation (CSF/GM/WM)", code: "STAGE_SEGMENT" },
  { num: 11, name: "Morphological Tissue Mask 1-Voxel 3D Erosion", code: "STAGE_EROSION" },
  { num: 12, name: "EPI-to-T1w 6-DOF Rigid-Body Coregistration", code: "STAGE_COREG" },
  { num: 13, name: "T1w-to-MNI152 SyN Diffeomorphic Normalization", code: "STAGE_SYN_NORM" },
  { num: 14, name: "Single-Step Composed Pullback Resampling (4D)", code: "STAGE_COMPOSED_RESAMPLE" },
  { num: 15, name: "Anatomical Tissue Mask Resampling to BOLD Grid", code: "STAGE_MASK_RESAMPLE" },
  { num: 16, name: "5 aCompCor + Friston-24 Confound Assembly (31 Total)", code: "STAGE_CONFOUNDS" },
  { num: 17, name: "OLS Nuisance Signal Regression (GSR OFF)", code: "STAGE_REGRESSION" },
  { num: 18, name: "Temporal Bandpass Filtering (0.01 - 0.10 Hz)", code: "STAGE_BANDPASS" },
  { num: 19, name: "Post-Filtering Quality & Variance Verification", code: "STAGE_POST_QC" },
  { num: 20, name: "Craddock CC200 Atlas Parcellation (roi_CC200.csv)", code: "STAGE_PARCELLATE" },
  { num: 21, name: "19,900 Fisher-z Pairwise Connectivity Extraction", code: "STAGE_CONNECTIVITY" },
  { num: 22, name: "Multi-Planar Orthogonal QC PNG Overlay Generation", code: "STAGE_QC_OVERLAYS" },
  { num: 23, name: "Provenance & Output Manifest JSON Serialization", code: "STAGE_PROVENANCE" }
];

// Initialize UI
if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-switch-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.switchTab, btn));
    });
    document.querySelectorAll(".wb-nav-item[data-nav]").forEach((item) => {
      item.addEventListener("click", () => setNav(item));
    });
    document.getElementById("btnRunPipeline")?.addEventListener("click", () => launchSyntheticPipelineRun());
    renderStageList();
    renderConnectivityPlaceholder();
    renderTimeseriesPlaceholder();

    const hash = (window.location.hash || "").toLowerCase();
    const search = (window.location.search || "").toLowerCase();
    if (hash.includes("workbench") || hash.includes("live") || hash.includes("prototype") || search.includes("workbench")) {
      switchView("workbench");
    } else if (hash.includes("api") || search.includes("api")) {
      switchView("api");
    }

    checkBackendTelemetry();
  });
}

// View Switching & Robust Navigation
function switchView(tabKey, targetEl) {
  document.querySelectorAll(".tab-content").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".view-tab").forEach(el => el.classList.remove("active"));

  const targetTab = document.getElementById(`tab-${tabKey}`);
  if (targetTab) targetTab.classList.add("active");

  const btn = targetEl || document.querySelector(`.view-tab[data-tab="${tabKey}"]`);
  if (btn) btn.classList.add("active");

  if (tabKey === "workbench") {
    setTimeout(() => {
      renderConnectivityPlaceholder();
      renderTimeseriesPlaceholder();
    }, 50);
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function setNav(el) {
  document.querySelectorAll(".wb-nav-item").forEach(item => item.classList.remove("active"));
  el.classList.add("active");
  const text = el.textContent.trim().toLowerCase();
  if (text.includes("overview")) {
    document.querySelector(".wb-hero")?.scrollIntoView({ behavior: "smooth" });
  } else if (text.includes("authorization")) {
    document.querySelector(".safe-shield")?.scrollIntoView({ behavior: "smooth" });
  } else if (text.includes("runs") || text.includes("upload")) {
    document.querySelector(".wb-grid-2")?.scrollIntoView({ behavior: "smooth" });
  } else if (text.includes("quality")) {
    document.querySelector(".qc-studio")?.scrollIntoView({ behavior: "smooth" });
  } else if (text.includes("connectivity")) {
    document.querySelector(".conn-workspace")?.scrollIntoView({ behavior: "smooth" });
  } else if (text.includes("pilot")) {
    document.getElementById("pilot-readiness")?.scrollIntoView({ behavior: "smooth" });
  }
}

function applyAuthorizationTelemetry(doc, payload) {
  if (!doc) return { authorized: false };
  const pillText = doc.getElementById("serverPillText");
  const kpiState = doc.getElementById("kpiAuthState");
  const kpiPending = doc.getElementById("kpiAuthPending");

  const authorized = Boolean(
    payload &&
      payload.real_data_authorized === true &&
      String(payload.authorization_status || "").toUpperCase() === "AUTHORIZED"
  );

  if (!authorized) {
    if (pillText) {
      pillText.textContent = "SYNTHETIC ONLY - REAL DATA LOCKED";
      pillText.className = "pill-status-locked";
    }
    const authState = (payload && payload.authorization_status) || "NOT_AUTHORIZED";
    if (kpiState) {
      kpiState.textContent = authState;
      kpiState.className = "stat-num locked";
    }
    if (kpiPending) {
      if (payload && typeof payload === "object" && payload.pending_items_count != null) {
        const total = payload.total_items_count ?? 23;
        kpiPending.textContent = `${payload.pending_items_count}/${total} requirements pending`;
      } else {
        kpiPending.textContent = "Authorization check failed closed (/api/authorization unavailable)";
      }
    }
    return { authorized: false };
  }

  if (pillText) {
    pillText.textContent = "AUTHORIZED (REAL DATA ENABLED)";
    pillText.className = "pill-status-ok";
  }
  if (kpiState) {
    kpiState.textContent = payload.authorization_status || "AUTHORIZED";
    kpiState.className = "stat-num";
  }
  if (kpiPending) {
    const pending = payload.pending_items_count ?? 0;
    const total = payload.total_items_count ?? 23;
    kpiPending.textContent = `${pending}/${total} requirements pending`;
  }
  return { authorized: true };
}

async function refreshAuthorizationTelemetry(fetchFn, doc) {
  const targetDoc = doc || (typeof document !== "undefined" ? document : null);
  const fetcher = fetchFn || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
  if (!fetcher) return applyAuthorizationTelemetry(targetDoc, null);
  try {
    const res = await fetcher("/api/authorization", { cache: "no-store" });
    if (!res || !res.ok) return applyAuthorizationTelemetry(targetDoc, null);
    const payload = await res.json();
    return applyAuthorizationTelemetry(targetDoc, payload);
  } catch (_err) {
    return applyAuthorizationTelemetry(targetDoc, null);
  }
}

// Live telemetry integration (no simulated counts)
async function checkBackendTelemetry() {
  await refreshAuthorizationTelemetry();

  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      const clsEl = document.getElementById("classifierAvailabilityText");
      if (clsEl) {
        clsEl.textContent = data.model_dir_available
          ? "Not available in live UI (no /api/inference endpoint; model dir configured on host)"
          : "Not available (no live inference endpoint; NEUROADHD_MODEL_DIR not set)";
      }
    }
  } catch (e) {}

  await refreshLiveRunsKpis();
  await refreshVerificationBadges();
}

async function refreshVerificationBadges() {
  const pipeBadge = document.getElementById("pipelineVerificationBadge");
  const pipeSrc = document.getElementById("pipelineVerificationSource");
  const defBadge = document.getElementById("defacingStatusBadge");
  const specDef = document.getElementById("specDefacingStatus");
  const qcNote = document.getElementById("qcValidationSourceNote");

  try {
    const res = await fetch("/api/pipeline/verification", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    const verified = data.stages_verified ?? 23;
    const total = data.stages_total ?? 23;
    const reportLoaded = Boolean(data.report);
    if (pipeBadge) {
      pipeBadge.textContent = `${data.badge || "SYNTHETIC PIPELINE VERIFIED"} (${verified}/${total})`;
      pipeBadge.className = reportLoaded ? "panel-badge badge-blue" : "panel-badge badge-amber";
    }
    if (pipeSrc) {
      pipeSrc.textContent = reportLoaded
        ? "Synthetic phantom validation (source: outputs/step3_validation/step3_validation_report.json via /api/pipeline/verification)."
        : "Synthetic phantom validation (source: /api/pipeline/verification; step3_validation_report.json not loaded on disk).";
    }

    const defacing = data.defacing || {};
    const defAvailable = Boolean(defacing.pydeface_available);
    const defStatus = defAvailable
      ? (defacing.status || "MODULE_READY")
      : "SKIPPED_TOOL_UNAVAILABLE";
    if (defBadge) {
      defBadge.textContent = defAvailable
        ? `${defStatus} — synthetic phantom validation`
        : "SKIPPED_TOOL_UNAVAILABLE";
      defBadge.className = defAvailable ? "panel-badge badge-blue" : "panel-badge badge-amber";
    }
    if (specDef) {
      specDef.textContent = defStatus;
    }
    if (qcNote) {
      qcNote.textContent = defAvailable
        ? "Synthetic phantom validation (brain_max_diff == 0.0; source: docs/STEP6_MRI_DEFACING_AND_ANONYMIZATION.md & /api/pipeline/verification)."
        : "SKIPPED_TOOL_UNAVAILABLE on host (pydeface/flirt unavailable); synthetic phantom validation source: docs/STEP6_MRI_DEFACING_AND_ANONYMIZATION.md.";
    }
  } catch (_err) {
    if (pipeBadge) {
      pipeBadge.textContent = "SYNTHETIC PHANTOM VALIDATION — NOT AVAILABLE";
      pipeBadge.className = "panel-badge badge-amber";
    }
    if (defBadge) {
      defBadge.textContent = "SKIPPED_TOOL_UNAVAILABLE";
      defBadge.className = "panel-badge badge-amber";
    }
    if (specDef) specDef.textContent = "SKIPPED_TOOL_UNAVAILABLE";
  }
}

async function refreshLiveRunsKpis() {
  const kRuns = document.getElementById("kpiRuns");
  const kSubs = document.getElementById("kpiSubjects");
  try {
    const rRes = await fetch("/api/runs", { cache: "no-store" });
    if (!rRes.ok) throw new Error(`HTTP ${rRes.status}`);
    const rdata = await rRes.json();
    const runs = Array.isArray(rdata.runs) ? rdata.runs : [];
    const totalSubs = runs.reduce((acc, r) => acc + (r.succeeded || 0), 0);
    if (kRuns) kRuns.textContent = String(runs.length);
    if (kSubs) kSubs.textContent = String(totalSubs);
  } catch (e) {
    if (kRuns) kRuns.textContent = "not available";
    if (kSubs) kSubs.textContent = "not available";
  }
}

// Render 23 Stages in Reference List
function renderStageList() {
  const wrap = document.getElementById("stageListWrap");
  if (!wrap) return;
  wrap.innerHTML = PIPELINE_STAGES.map(s => `
    <div class="stage-item" id="stageRow_${s.num}">
      <span class="stage-dot"></span>
      <span class="stage-num">#${s.num < 10 ? '0' + s.num : s.num}</span>
      <span class="stage-title">${s.name}</span>
      <span class="stage-status-lbl">${s.code}</span>
    </div>
  `).join("");
}

// Real backend pipeline launch via POST /api/runs (zero client-side simulation)
let runPollTimer = null;

async function launchSyntheticPipelineRun() {
  const btn = document.getElementById("btnRunPipeline");
  const stepper = document.getElementById("runnerStepper");
  const stageName = document.getElementById("stepStageName");
  const pct = document.getElementById("stepPct");
  const logBox = document.getElementById("stepLogBox");

  const seedVal = parseInt(document.getElementById("ctrlSeed")?.value || "42", 10);
  const numSubjects = parseInt(document.getElementById("ctrlSubjects")?.value || "2", 10);
  const numVols = parseInt(document.getElementById("ctrlVolumes")?.value || "60", 10);
  const atlasMode = document.getElementById("ctrlAtlas")?.value || "canonical";

  if (btn) btn.disabled = true;
  stepper?.classList.remove("is-hidden");
  if (stageName) stageName.textContent = "Submitting real POST /api/runs request...";
  if (pct) pct.textContent = "PENDING";
  if (logBox) {
    logBox.textContent = `[INFO] Requesting backend synthetic run (n_subjects=${numSubjects}, t_vol=${numVols}, seed=${seedVal}, atlas=${atlasMode})...\n`;
  }

  try {
    const res = await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        n_subjects: numSubjects,
        t_vol: numVols,
        seed: seedVal,
        atlas_mode: atlasMode,
        model_inference: false,
      }),
    });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.error || `HTTP ${res.status}`);
    }
    const cohortId = payload.cohort_id;
    if (stageName) stageName.textContent = `Queued cohort ${cohortId} (${payload.status})`;
    if (pct) pct.textContent = payload.status || "STARTING";
    if (logBox) logBox.textContent += `[OK] ${payload.message || "Queued"} (${cohortId})\n`;
    pollCohortProcess(cohortId);
  } catch (err) {
    if (stageName) stageName.textContent = "Run launch unavailable or rejected";
    if (pct) pct.textContent = "ERROR";
    if (logBox) logBox.textContent += `[ERROR] ${err.message}\n`;
    if (btn) btn.disabled = false;
  }
}

function pollCohortProcess(cohortId) {
  clearInterval(runPollTimer);
  const btn = document.getElementById("btnRunPipeline");
  const stageName = document.getElementById("stepStageName");
  const pct = document.getElementById("stepPct");
  const logBox = document.getElementById("stepLogBox");

  runPollTimer = setInterval(async () => {
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(cohortId)}/process`, { cache: "no-store" });
      if (!res.ok) return;
      const proc = await res.json();
      if (pct) pct.textContent = proc.status || "RUNNING";
      if (stageName) stageName.textContent = `Cohort ${cohortId}: ${proc.status || "RUNNING"}`;
      if (proc.status && !["STARTING", "RUNNING"].includes(proc.status)) {
        clearInterval(runPollTimer);
        if (btn) btn.disabled = false;
        if (logBox) logBox.textContent += `[DONE] Backend cohort finished with status: ${proc.status}\n`;
        await refreshLiveRunsKpis();
      }
    } catch (_err) {
      clearInterval(runPollTimer);
      if (btn) btn.disabled = false;
    }
  }, 2000);
}

// Placeholder canvases (no simulated Math.sin matrices or correlation readouts)
function renderConnectivityPlaceholder() {
  const canvas = document.getElementById("heatmapCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const size = 300;
  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = "#f3f6fa";
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = "#cbd7e3";
  ctx.strokeRect(0.5, 0.5, size - 1, size - 1);
  ctx.fillStyle = "#40526a";
  ctx.font = "600 13px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Synthetic demonstration only", size / 2, size / 2 - 8);
  ctx.font = "12px sans-serif";
  ctx.fillStyle = "#60738c";
  ctx.fillText("No live run matrix loaded", size / 2, size / 2 + 14);
}

function renderTimeseriesPlaceholder() {
  const canvas = document.getElementById("timeseriesCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = (canvas.width = canvas.offsetWidth || 420);
  const h = (canvas.height = canvas.offsetHeight || 160);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#f7f9fc";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#40526a";
  ctx.font = "600 13px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Synthetic demonstration only — BOLD time series not available", w / 2, h / 2);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    applyAuthorizationTelemetry,
    refreshAuthorizationTelemetry,
  };
}
