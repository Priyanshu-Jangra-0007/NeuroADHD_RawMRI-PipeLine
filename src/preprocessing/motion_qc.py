"""Motion QC thresholds, verdict evaluation, and reporting (Step 3).

Builds on top of ``compute_framewise_displacement`` in ``src.preprocessing.motion``
without modifying the motion optimizer or duplicating FD math.

All default thresholds are PROVISIONAL (conventional literature values, not
validated on NeuroADHD real data).

TODO(Step 8): Motion QC verdicts and scrubbed frame indices are produced for
reporting only in this module and are not yet wired into nuisance censoring or
model feature extraction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.preprocessing.motion import compute_framewise_displacement

PROVISIONAL_NOTICE = "PROVISIONAL thresholds - not validated on real data"
MEASURED_IDENTICAL_VOLUME_TRANS_MM = 0.0454
MEASURED_IDENTICAL_VOLUME_ROT_DEG = 0.2896
MEASURED_IDENTICAL_VOLUME_FD_MM = 0.0
STEP8_TODO_NOTE = (
    "TODO(Step 8): Motion QC verdict and scrubbed frame masks are produced for "
    "reporting only and are NOT yet wired into model feature extraction."
)


@dataclass(frozen=True)
class MotionQCConfig:
    """Configurable PROVISIONAL motion QC thresholds.

    All defaults are conventional literature values and are NOT validated on
    this project's real data.
    """

    head_radius_mm: float = 50.0
    scrub_fd_mm: float = 0.5
    pass_mean_fd_mm: float = 0.2
    warn_mean_fd_mm: float = 0.5
    pass_scrub_fraction: float = 0.10
    warn_scrub_fraction: float = 0.25
    min_usable_duration_s: float = 240.0

    def __post_init__(self) -> None:
        validate_motion_qc_config(self)


def validate_motion_qc_config(config: MotionQCConfig) -> None:
    """Validate that all motion QC thresholds are finite, positive, and ordered."""
    numeric_fields = {
        "head_radius_mm": config.head_radius_mm,
        "scrub_fd_mm": config.scrub_fd_mm,
        "pass_mean_fd_mm": config.pass_mean_fd_mm,
        "warn_mean_fd_mm": config.warn_mean_fd_mm,
        "pass_scrub_fraction": config.pass_scrub_fraction,
        "warn_scrub_fraction": config.warn_scrub_fraction,
        "min_usable_duration_s": config.min_usable_duration_s,
    }
    for name, val in numeric_fields.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Motion QC config '{name}' must be a finite positive number, got {val!r}")
        if not math.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"Motion QC config '{name}' must be finite and > 0, got {val!r}")

    if not (config.pass_mean_fd_mm < config.warn_mean_fd_mm):
        raise ValueError(
            "Motion QC config mean FD thresholds must satisfy pass_mean_fd_mm < warn_mean_fd_mm "
            f"(got {config.pass_mean_fd_mm} >= {config.warn_mean_fd_mm})"
        )
    if not (config.pass_scrub_fraction < config.warn_scrub_fraction <= 1.0):
        raise ValueError(
            "Motion QC config scrub fraction thresholds must satisfy "
            "0 < pass_scrub_fraction < warn_scrub_fraction <= 1.0 "
            f"(got pass={config.pass_scrub_fraction}, warn={config.warn_scrub_fraction})"
        )


def compute_noise_floor_fd_contribution(head_radius_mm: float = 50.0) -> Dict[str, Any]:
    """Return measured identical-volume noise floor metrics at the configured radius."""
    if not math.isfinite(float(head_radius_mm)) or float(head_radius_mm) <= 0.0:
        raise ValueError(f"head_radius_mm must be finite and > 0, got {head_radius_mm!r}")
    return {
        "head_radius_mm": float(head_radius_mm),
        "measured_identical_volume_max_trans_mm": MEASURED_IDENTICAL_VOLUME_TRANS_MM,
        "measured_identical_volume_max_rot_deg": MEASURED_IDENTICAL_VOLUME_ROT_DEG,
        "measured_identical_volume_fd_mm": MEASURED_IDENTICAL_VOLUME_FD_MM,
        "measurement_scope": "deterministic_identical_copy_synthetic_phantom",
        "real_scanner_noise_floor_known": False,
    }


def evaluate_motion_qc(
    motion_params: np.ndarray,
    *,
    tr_seconds: Optional[float],
    config: Optional[MotionQCConfig] = None,
    is_synthetic: bool = False,
) -> Dict[str, Any]:
    """Evaluate Power-style FD motion QC thresholds and return a structured report.

    Reuses ``src.preprocessing.motion.compute_framewise_displacement`` directly.
    """
    cfg = config if config is not None else MotionQCConfig()
    validate_motion_qc_config(cfg)

    params_arr = np.asarray(motion_params, dtype=np.float64)
    fd = compute_framewise_displacement(params_arr, radius_mm=float(cfg.head_radius_mm))

    total_frames = int(fd.shape[0])
    scrubbed_mask = fd > float(cfg.scrub_fd_mm)
    scrubbed_indices = [int(idx) for idx in np.flatnonzero(scrubbed_mask)]
    scrubbed_frames = len(scrubbed_indices)
    usable_frames = total_frames - scrubbed_frames
    scrubbed_fraction = float(scrubbed_frames / total_frames)
    mean_fd_mm = float(np.mean(fd))
    max_fd_mm = float(np.max(fd))
    noise_floor = compute_noise_floor_fd_contribution(cfg.head_radius_mm)

    tr_valid = (
        tr_seconds is not None
        and not isinstance(tr_seconds, bool)
        and isinstance(tr_seconds, (int, float))
        and math.isfinite(float(tr_seconds))
        and float(tr_seconds) > 0.0
    )

    motion_reject_reasons: List[str] = []
    warn_reasons: List[str] = []

    if mean_fd_mm > float(cfg.warn_mean_fd_mm):
        motion_reject_reasons.append(
            f"mean FD {mean_fd_mm:.4f} mm > {cfg.warn_mean_fd_mm:.4f} mm"
        )
    elif mean_fd_mm > float(cfg.pass_mean_fd_mm):
        warn_reasons.append(
            f"mean FD {mean_fd_mm:.4f} mm in ({cfg.pass_mean_fd_mm:.4f}, {cfg.warn_mean_fd_mm:.4f}] mm"
        )

    if scrubbed_fraction > float(cfg.warn_scrub_fraction):
        motion_reject_reasons.append(
            f"scrubbed fraction {scrubbed_fraction:.4%} > {cfg.warn_scrub_fraction:.2%}"
        )
    elif scrubbed_fraction > float(cfg.pass_scrub_fraction):
        warn_reasons.append(
            f"scrubbed fraction {scrubbed_fraction:.4%} in "
            f"({cfg.pass_scrub_fraction:.2%}, {cfg.warn_scrub_fraction:.2%}]"
        )

    short_duration_expected_synthetic = False
    real_data_duration_rule_would_reject = False

    if not tr_valid:
        usable_duration_s: Optional[float] = None
        tr_out: Optional[float] = None
        if motion_reject_reasons:
            verdict = "REJECT"
            pipeline_status = "REJECTED_MOTION"
            reason = (
                "REJECT: "
                + "; ".join(motion_reject_reasons)
                + "; TR (RepetitionTime) is also missing or non-positive."
            )
        else:
            verdict = "INCOMPLETE"
            pipeline_status = "INCOMPLETE"
            reason = (
                "TR (RepetitionTime) is missing or non-positive; usable duration after "
                "scrubbing cannot be computed, so motion QC cannot pass."
            )
    else:
        tr_out = float(tr_seconds)
        usable_duration_s = float(usable_frames * tr_out)
        duration_below_min = usable_duration_s < float(cfg.min_usable_duration_s)
        real_data_duration_rule_would_reject = bool(duration_below_min)
        reject_reasons = list(motion_reject_reasons)

        if duration_below_min and is_synthetic and not motion_reject_reasons:
            short_duration_expected_synthetic = True
            verdict = "REJECT"
            pipeline_status = "WARN" if warn_reasons else "PASSED"
            reason = (
                f"REJECT: usable duration {usable_duration_s:.2f} s < {cfg.min_usable_duration_s:.2f} s "
                "(expected short synthetic duration; report verdict remains REJECT with "
                "real_data_duration_rule_would_reject=true, and only dashboard pipeline_status "
                f"is softened to {pipeline_status})"
            )
            if warn_reasons:
                reason += "; " + "; ".join(warn_reasons)
        else:
            if duration_below_min:
                reject_reasons.append(
                    f"usable duration {usable_duration_s:.2f} s < {cfg.min_usable_duration_s:.2f} s"
                )

            if reject_reasons:
                verdict = "REJECT"
                pipeline_status = "REJECTED_MOTION"
                reason = "REJECT: " + "; ".join(reject_reasons)
            elif warn_reasons:
                verdict = "WARN"
                pipeline_status = "WARN"
                reason = "WARN: " + "; ".join(warn_reasons)
            else:
                verdict = "PASS"
                pipeline_status = "PASSED"
                reason = (
                    f"PASS: mean FD {mean_fd_mm:.4f} mm <= {cfg.pass_mean_fd_mm:.4f} mm, "
                    f"scrubbed fraction {scrubbed_fraction:.4%} <= {cfg.pass_scrub_fraction:.2%}, "
                    f"usable duration {usable_duration_s:.2f} s >= {cfg.min_usable_duration_s:.2f} s"
                )

    return {
        "verdict": verdict,
        "pipeline_status": pipeline_status,
        "reason": reason,
        "provisional_notice": PROVISIONAL_NOTICE,
        "step8_todo": STEP8_TODO_NOTE,
        "is_synthetic_run": bool(is_synthetic),
        "short_duration_expected_synthetic": short_duration_expected_synthetic,
        "real_data_duration_rule_would_reject": real_data_duration_rule_would_reject,
        "tr_seconds": tr_out,
        "total_frames": total_frames,
        "scrubbed_frames": scrubbed_frames,
        "usable_frames": usable_frames,
        "scrubbed_fraction": scrubbed_fraction,
        "scrubbed_frame_indices": scrubbed_indices,
        "usable_duration_s": usable_duration_s,
        "mean_fd_mm": mean_fd_mm,
        "max_fd_mm": max_fd_mm,
        "per_frame_fd_mm": [float(v) for v in fd],
        "thresholds": asdict(cfg),
        "noise_floor_limitation": {
            **noise_floor,
            "note": (
                f"Deterministic identical-copy synthetic phantom test measured per-volume "
                f"offsets up to {MEASURED_IDENTICAL_VOLUME_ROT_DEG:.4f} deg and "
                f"{MEASURED_IDENTICAL_VOLUME_TRANS_MM:.3f} mm (0.0454 mm), with identical-volume "
                f"FD = {MEASURED_IDENTICAL_VOLUME_FD_MM:.1f} mm because frame-to-frame differences "
                "cancel. The noise floor under real scanner noise is unknown."
            ),
        },
    }


def format_motion_qc_summary_text(report: Dict[str, Any]) -> str:
    """Format a concise human-readable text summary for a motion QC report."""
    thr = report["thresholds"]
    nf = report["noise_floor_limitation"]
    usable_dur = (
        f"{report['usable_duration_s']:.2f} s"
        if report.get("usable_duration_s") is not None
        else "UNKNOWN (TR missing/invalid)"
    )
    tr_str = f"{report['tr_seconds']:.3f} s" if report.get("tr_seconds") is not None else "MISSING"
    lines = [
        "Motion QC Summary",
        "=================",
        report["provisional_notice"],
        f"Verdict          : {report['verdict']} (pipeline_status={report['pipeline_status']})",
        f"Reason           : {report['reason']}",
        f"TR               : {tr_str}",
        f"Frames           : {report['total_frames']} total | {report['scrubbed_frames']} scrubbed | {report['usable_frames']} usable ({report['scrubbed_fraction']:.2%} scrubbed)",
        f"Usable Duration  : {usable_dur}",
        f"Mean / Max FD    : {report['mean_fd_mm']:.4f} mm / {report['max_fd_mm']:.4f} mm",
        (
            "Thresholds       : "
            f"radius={thr['head_radius_mm']:.1f} mm, scrub>{thr['scrub_fd_mm']:.2f} mm, "
            f"PASS<={thr['pass_mean_fd_mm']:.2f} mm & <={thr['pass_scrub_fraction']:.0%}, "
            f"WARN<=({thr['warn_mean_fd_mm']:.2f} mm, {thr['warn_scrub_fraction']:.0%}), "
            f"min_usable>={thr['min_usable_duration_s']:.1f} s"
        ),
        f"Noise Floor Note : {nf['note']}",
        *(
            [
                "Synthetic Note   : Expected short synthetic duration (< 240 s); report verdict remains REJECT "
                f"with real_data_duration_rule_would_reject=true, and only dashboard pipeline_status is softened to {report['pipeline_status']}."
            ]
            if report.get("short_duration_expected_synthetic")
            else []
        ),
        f"Integration Note : {report['step8_todo']}",
    ]
    return "\n".join(lines) + "\n"


def format_motion_qc_summary_html(report: Dict[str, Any]) -> str:
    """Format a self-contained human-readable HTML summary for a motion QC report."""
    text_summary = format_motion_qc_summary_text(report)
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head><meta charset=\"utf-8\">"
        "<title>Motion QC Summary</title></head>\n<body>\n"
        f"<h1>Motion QC Summary ({html.escape(str(report['verdict']))})</h1>\n"
        f"<p><strong>{html.escape(str(report['provisional_notice']))}</strong></p>\n"
        f"<pre>{html.escape(text_summary)}</pre>\n"
        "</body>\n</html>\n"
    )


def write_motion_qc_reports(
    report: Dict[str, Any],
    out_dir: Union[str, Path],
) -> Dict[str, Path]:
    """Write machine-readable JSON and human-readable text/HTML motion QC reports."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "motion_qc_report.json"
    txt_path = target_dir / "motion_qc_summary.txt"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    txt_path.write_text(format_motion_qc_summary_text(report), encoding="utf-8")
    return {
        "motion_qc_report_json": json_path,
        "motion_qc_summary_txt": txt_path,
    }
