(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.NeuroPilotReadiness = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const DEFAULT_BLOCKED_WARNING =
    "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED";
  const DEFAULT_BLOCKED_SUBTEXT =
    "Feasibility rehearsal on synthetic placeholders only · No clinical diagnoses or real participant IDs";

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, function (ch) {
      return {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      }[ch];
    });
  }

  /**
   * Fail closed: real-data pilot authorization is granted only when the readiness
   * payload explicitly sets real_data_authorized === true AND authorization_status === "AUTHORIZED".
   */
  function isPilotAuthorized(payload) {
    return Boolean(
      payload &&
        payload.real_data_authorized === true &&
        String(payload.authorization_status || "").toUpperCase() === "AUTHORIZED"
    );
  }

  function setHiddenState(el, shouldHide, stateLabel) {
    if (!el) return;
    el.hidden = Boolean(shouldHide);
    if (typeof el.setAttribute === "function") {
      if (shouldHide) {
        el.setAttribute("hidden", "");
      } else if (typeof el.removeAttribute === "function") {
        el.removeAttribute("hidden");
      }
      el.setAttribute("data-auth-state", stateLabel);
    }
    if (el.dataset) {
      el.dataset.authState = stateLabel;
    }
    if (el.classList) {
      el.classList.toggle("is-hidden", Boolean(shouldHide));
      el.classList.toggle("is-blocked", !shouldHide);
      el.classList.toggle("is-authorized", Boolean(shouldHide));
    }
  }

  function applyPilotReadiness(doc, payload) {
    if (!doc) return { authorized: false, warningShown: true };
    const byId = function (id) {
      return typeof doc.getElementById === "function" ? doc.getElementById(id) : null;
    };

    const authorized = isPilotAuthorized(payload);
    const warningText =
      (payload && payload.persistent_warning) || DEFAULT_BLOCKED_WARNING;
    const stateLabel = authorized ? "authorized" : "blocked";

    // Warning banners show whenever authorization is not granted (fail-closed)
    // and hide when the readiness endpoint reports AUTHORIZED.
    const topBar = byId("pilotTopWarningBar");
    const topText = byId("pilotTopWarningText");
    const banner = byId("pilotWarningBanner");
    const warningEl = byId("pilotPersistentWarning");
    const subtextEl = byId("pilotWarningSubtext");

    if (authorized) {
      setHiddenState(topBar, true, stateLabel);
      setHiddenState(banner, true, stateLabel);
    } else {
      setHiddenState(topBar, false, stateLabel);
      setHiddenState(banner, false, stateLabel);
      if (topText) topText.textContent = warningText;
      if (warningEl) warningEl.textContent = warningText;
      if (subtextEl) subtextEl.textContent = DEFAULT_BLOCKED_SUBTEXT;
    }

    const badgeEl = byId("pilotAuthBadge");
    if (badgeEl) {
      badgeEl.textContent = authorized
        ? "REAL MRI AUTHORIZED"
        : "NOT AUTHORIZED FOR REAL MRI";
      badgeEl.className = authorized
        ? "panel-badge badge-green"
        : "panel-badge badge-amber";
    }

    const authStatusEl = byId("pilotAuthStatus");
    if (authStatusEl) {
      const authStatus = (payload && payload.authorization_status) || "NOT_AUTHORIZED";
      const readinessState = (payload && payload.readiness_state) || "PENDING_EVIDENCE";
      authStatusEl.textContent = `${authStatus} (${readinessState})`;
      if (authStatusEl.classList) {
        authStatusEl.classList.toggle("locked", !authorized);
      }
    }

    if (!payload || typeof payload !== "object") {
      return { authorized: false, warningShown: true };
    }

    const slotsCountEl = byId("pilotSlotsCount");
    if (slotsCountEl) {
      slotsCountEl.textContent = String(payload.pilot_slots_count ?? 6);
    }

    const synthEl = byId("pilotSynthStatus");
    if (synthEl) {
      synthEl.textContent =
        payload.synthetic_execution_status || "READY_FOR_SYNTHETIC_DRY_RUN";
    }

    const qcEl = byId("pilotQcSummary");
    if (qcEl) {
      qcEl.textContent =
        payload.qc_threshold_status || "QC_THRESHOLDS_PENDING_SUPERVISOR_APPROVAL";
    }

    const dry = payload.latest_dry_run;
    const resEl = byId("pilotResourceSummary");
    if (resEl) {
      resEl.textContent = dry
        ? `${dry.succeeded ?? 0}/${dry.total_subjects ?? 6} OK · max ${dry.max_peak_rss_gb ?? "—"} GB · ${dry.total_runtime_seconds ?? "—"} s`
        : "No synthetic dry run recorded yet";
    }

    const avail = payload.tool_availability || {};
    const availValues = Object.values(avail);
    const presentCount = availValues.filter(Boolean).length;
    const totalTools = Object.keys(avail).length || 7;
    const toolsEl = byId("pilotToolsSummary");
    if (toolsEl) {
      toolsEl.textContent = `${presentCount}/${totalTools} host tools present (dcm2niix=${avail.dcm2niix ? "yes" : "no"})`;
    }

    const warnListEl = byId("pilotToolWarningsList");
    if (warnListEl) {
      const items = Array.isArray(payload.missing_tool_warnings)
        ? payload.missing_tool_warnings.slice()
        : [];
      if (dry && Array.isArray(dry.failures) && dry.failures.length) {
        dry.failures.forEach(function (failure) {
          items.push(`Dry-run failure (${failure.subject_id}): ${failure.error}`);
        });
      }
      if (!items.length) {
        items.push("All external binaries detected on host.");
      }
      warnListEl.innerHTML = items
        .map(function (item) {
          return `<li>${escapeHtml(item)}</li>`;
        })
        .join("");
    }

    const bodyEl = byId("pilotSlotsBody");
    if (bodyEl && Array.isArray(payload.slots)) {
      bodyEl.innerHTML = payload.slots
        .map(function (slot) {
          const synthLabel =
            slot.synthetic_status || slot.pipeline_status || "PENDING";
          const qcText =
            slot.n_rois != null
              ? `${slot.n_rois} ROIs / ${(slot.n_connectivity_features ?? 0).toLocaleString()} edges`
              : slot.qc_status || "PENDING";
          const resText = slot.error
            ? `ERROR: ${slot.error}`
            : slot.runtime_seconds != null
              ? `${slot.runtime_seconds} s · ${slot.peak_rss_gb ?? "—"} GB`
              : "Pending dry run";
          return `<tr>
            <td><strong>${escapeHtml(slot.placeholder_id)}</strong></td>
            <td><span class="status-tag status-locked">${escapeHtml(slot.authorization_status || "PENDING_NOT_AUTHORIZED")}</span></td>
            <td>${escapeHtml(synthLabel)}</td>
            <td>${escapeHtml(slot.stc_status || "—")}</td>
            <td>${escapeHtml(slot.sdc_status || "—")}</td>
            <td>${escapeHtml(slot.defacing_status || "—")}</td>
            <td>${escapeHtml(qcText)}</td>
            <td>${escapeHtml(resText)}</td>
          </tr>`;
        })
        .join("");
    }

    return { authorized: authorized, warningShown: !authorized };
  }

  async function refreshPilotReadiness(fetchFn, doc) {
    const targetDoc = doc || (typeof document !== "undefined" ? document : null);
    const fetcher =
      fetchFn || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
    if (!fetcher) {
      return applyPilotReadiness(targetDoc, null);
    }
    try {
      const response = await fetcher("/api/pilot/readiness", {
        cache: "no-store",
      });
      if (!response || !response.ok) {
        return applyPilotReadiness(targetDoc, null);
      }
      const payload = await response.json();
      return applyPilotReadiness(targetDoc, payload);
    } catch (_err) {
      return applyPilotReadiness(targetDoc, null);
    }
  }

  if (typeof document !== "undefined" && typeof window !== "undefined") {
    const boot = function () {
      refreshPilotReadiness();
    };
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", boot);
    } else {
      boot();
    }
  }

  return {
    DEFAULT_BLOCKED_WARNING: DEFAULT_BLOCKED_WARNING,
    isPilotAuthorized: isPilotAuthorized,
    applyPilotReadiness: applyPilotReadiness,
    refreshPilotReadiness: refreshPilotReadiness,
  };
});
