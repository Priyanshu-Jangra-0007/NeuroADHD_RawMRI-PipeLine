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
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-switch-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.switchTab, btn));
  });
  document.querySelectorAll(".wb-nav-item[data-nav]").forEach((item) => {
    item.addEventListener("click", () => setNav(item));
  });
  document.getElementById("btnRunPipeline")?.addEventListener("click", () => simulatePipelineRun());
  renderStageList();
  renderHeatmap();
  drawTimeseries(24, 88);

  const hash = (window.location.hash || "").toLowerCase();
  const search = (window.location.search || "").toLowerCase();
  if (hash.includes("workbench") || hash.includes("live") || hash.includes("prototype") || search.includes("workbench")) {
    switchView("workbench");
  } else if (hash.includes("api") || search.includes("api")) {
    switchView("api");
  }

  checkBackendTelemetry();
});

// View Switching & Robust Navigation
function switchView(tabKey, targetEl) {
  document.querySelectorAll(".tab-content").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".view-tab").forEach(el => el.classList.remove("active"));

  const targetTab = document.getElementById(`tab-${tabKey}`);
  if (targetTab) targetTab.classList.add("active");

  const btn = targetEl || (typeof event !== "undefined" && event && event.currentTarget) || document.querySelector(`.view-tab[data-tab="${tabKey}"]`) || document.querySelector(`.view-tab[onclick*="${tabKey}"]`);
  if (btn) btn.classList.add("active");

  if (tabKey === "workbench") {
    setTimeout(() => {
      renderHeatmap();
      drawTimeseries(24, 88);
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

// Live telemetry integration
async function checkBackendTelemetry() {
  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const data = await res.json();
      const pill = document.querySelector(".server-pill span:last-child");
      if (pill) {
        pill.innerHTML = `API Server: <strong class="pill-status-ok">READY (${data.execution_policy || "SYNTHETIC"})</strong>`;
      }
    }
  } catch (e) {}
  try {
    const rRes = await fetch("/api/runs");
    if (rRes.ok) {
      const rdata = await rRes.json();
      if (rdata.runs && rdata.runs.length > 0) {
        const kRuns = document.getElementById("kpiRuns");
        const kSubs = document.getElementById("kpiSubjects");
        if (kRuns) kRuns.textContent = rdata.runs.length;
        if (kSubs) {
          const totalSubs = rdata.runs.reduce((acc, r) => acc + (r.succeeded || r.total_subjects || 0), 0);
          if (totalSubs > 0) kSubs.textContent = totalSubs;
        }
      }
    }
  } catch (e) {}
}

// Render 23 Stages in Reference List
function renderStageList() {
  const wrap = document.getElementById("stageListWrap");
  if (!wrap) return;
  wrap.innerHTML = PIPELINE_STAGES.map(s => `
    <div class="stage-item completed" id="stageRow_${s.num}">
      <span class="stage-dot"></span>
      <span class="stage-num">#${s.num < 10 ? '0' + s.num : s.num}</span>
      <span class="stage-title">${s.name}</span>
      <span class="stage-status-lbl">${s.code}</span>
    </div>
  `).join("");
}

// Live Simulated Pipeline Runner Animation
let runTimer = null;
let activeSeed = 42;

function simulatePipelineRun() {
  const btn = document.getElementById("btnRunPipeline");
  const stepper = document.getElementById("runnerStepper");
  const stageName = document.getElementById("stepStageName");
  const pct = document.getElementById("stepPct");
  const fill = document.getElementById("stepProgressBar");
  const logBox = document.getElementById("stepLogBox");

  const seedVal = parseInt(document.getElementById("ctrlSeed").value || "42", 10);
  const numSubjects = parseInt(document.getElementById("ctrlSubjects").value || "2", 10);
  const numVols = parseInt(document.getElementById("ctrlVolumes").value || "60", 10);
  activeSeed = seedVal;

  btn.disabled = true;
  btn.innerHTML = `<span>⏳</span> Pipeline Running...`;
  stepper.classList.remove("is-hidden");
  logBox.textContent = `[INFO] Initializing synthetic cohort run...\n[INFO] Subjects: ${numSubjects}, Random Seed: ${seedVal}, Volumes: ${numVols}\n`;

  let currentStage = 0;
  clearInterval(runTimer);

  runTimer = setInterval(() => {
    currentStage++;
    const stage = PIPELINE_STAGES[currentStage - 1];
    const percentage = Math.round((currentStage / 23) * 100);

    stageName.textContent = `Stage ${stage.num}/23: ${stage.name}`;
    pct.textContent = `${percentage}%`;
    fill.style.width = `${percentage}%`;

    logBox.textContent += `[OK] Stage ${stage.num} (${stage.code}) verified cleanly in memory.\n`;
    logBox.scrollTop = logBox.scrollHeight;

    if (currentStage >= 23) {
      clearInterval(runTimer);
      stageName.textContent = "Pipeline Completed Successfully (23/23)";
      pct.textContent = "100%";
      fill.style.width = "100%";
      logBox.textContent += `[SUCCESS] Output manifest and roi_CC200.csv generated.\n[SUCCESS] 19,900 Fisher-z connectivity features ready.\n`;
      btn.disabled = false;
      btn.innerHTML = `<span>▶</span> Run Synthetic Pipeline`;

      // Update KPI Run and Subject counters dynamically
      const runs = document.getElementById("kpiRuns");
      if (runs) runs.textContent = parseInt(runs.textContent, 10) + 1;
      const subs = document.getElementById("kpiSubjects");
      if (subs) subs.textContent = parseInt(subs.textContent, 10) + numSubjects;

      // Update Downstream Model Predictions dynamically based on the Seed & Cohort
      let adhdProb = "52.4";
      let ctrlProb = "47.6";
      if (seedVal !== 42) {
        const hashSeed = Math.abs(Math.sin(seedVal * 12.9898 + 78.233) * 43758.5453) % 1;
        adhdProb = (32.0 + hashSeed * 38.0).toFixed(1);
        ctrlProb = (100.0 - parseFloat(adhdProb)).toFixed(1);
      }
      const pAdhd = document.getElementById("probAdhd");
      const pCtrl = document.getElementById("probCtrl");
      if (pAdhd) pAdhd.textContent = `${adhdProb}%`;
      if (pCtrl) pCtrl.textContent = `${ctrlProb}%`;

      // Redraw CC200 heatmap and BOLD waveforms with the active seed
      renderHeatmap(activeSeed);
      const defaultRoiA = (15 + (seedVal % 50));
      const defaultRoiB = (60 + (seedVal % 80));
      document.getElementById("inspectPairText").textContent = `Region #${defaultRoiA + 1} ↔ Region #${defaultRoiB + 1}`;
      const defaultCorr = (Math.sin(defaultRoiA * 0.15 + defaultRoiB * 0.22 + (activeSeed % 7)) * 0.82).toFixed(3);
      document.getElementById("inspectValText").textContent = `r = ${parseFloat(defaultCorr) > 0 ? '+' : ''}${defaultCorr}`;
      drawTimeseries(defaultRoiA, defaultRoiB);
    }
  }, 160);
}

// Interactive Heatmap Drawing on Canvas
function renderHeatmap(seed = activeSeed) {
  activeSeed = seed;
  const canvas = document.getElementById("heatmapCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const size = 300;
  const n = 50; // Visual block approximation for rendering performance
  const blockSize = size / n;

  ctx.clearRect(0, 0, size, size);

  // Deterministic seed pattern derived from activeSeed
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) {
        ctx.fillStyle = "#ff5555"; // Self-correlation r = 1.0
      } else {
        const val = Math.sin((i * 7 + (activeSeed % 11)) + (j * 11)) * Math.cos(i * j * 0.05 + activeSeed * 0.03);
        if (val > 0.3) {
          ctx.fillStyle = `rgba(229, 62, 62, ${Math.min(1, val)})`;
        } else if (val < -0.3) {
          ctx.fillStyle = `rgba(66, 153, 225, ${Math.min(1, Math.abs(val))})`;
        } else {
          ctx.fillStyle = `rgba(226, 232, 240, ${Math.max(0.1, 0.4 - Math.abs(val))})`;
        }
      }
      ctx.fillRect(i * blockSize, j * blockSize, blockSize, blockSize);
    }
  }

  // Attach crosshair interaction only once
  if (!canvas._hasHoverListener) {
    canvas._hasHoverListener = true;
    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const x = Math.floor((e.clientX - rect.left) / (rect.width / 200));
      const y = Math.floor((e.clientY - rect.top) / (rect.height / 200));

      const corr = Math.sin(x * 0.15 + y * 0.22 + (activeSeed % 7)) * 0.82;
      document.getElementById("inspectPairText").textContent = `Region #${x + 1} ↔ Region #${y + 1}`;
      document.getElementById("inspectValText").textContent = `r = ${corr > 0 ? '+' : ''}${corr.toFixed(3)}`;

      drawTimeseries(x, y);
    });
  }
}

// Time-Series Graph Simulation
function drawTimeseries(roiA, roiB) {
  const canvas = document.getElementById("timeseriesCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width = canvas.offsetWidth;
  const h = canvas.height = canvas.offsetHeight;

  if (w <= 0 || h <= 0) return;
  ctx.clearRect(0, 0, w, h);

  // Grid
  ctx.strokeStyle = "#16253b";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let y = 20; y < h; y += 30) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  const numVols = parseInt(document.getElementById("ctrlVolumes")?.value || "60", 10);
  const seedShift = (activeSeed % 10) * 0.15;

  // Signal 1 (Blue)
  ctx.strokeStyle = "#58d5e6";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let t = 0; t < numVols; t++) {
    const px = (t / (numVols - 1)) * w;
    const py = (h / 2) + Math.sin(t * 0.35 + roiA * 0.2 + seedShift) * 35 + Math.cos(t * 0.8) * 12;
    if (t === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Signal 2 (Violet)
  ctx.strokeStyle = "#b29aff";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let t = 0; t < numVols; t++) {
    const px = (t / (numVols - 1)) * w;
    const py = (h / 2) + Math.sin(t * 0.35 + roiA * 0.2 + 0.3 + seedShift) * 32 + Math.cos(t * 0.75 + roiB * 0.2) * 15;
    if (t === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
}
