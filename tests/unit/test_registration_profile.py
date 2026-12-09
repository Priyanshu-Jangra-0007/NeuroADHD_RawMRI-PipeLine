"""Tests for named registration iteration profiles ('full' and 'fast')."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
import pytest
from dipy.align.imaffine import AffineMap
from dipy.align.imwarp import DiffeomorphicMap

from scripts.run_poc_v2 import generate_synthetic_phantom_session, run_poc_v2_pipeline
from scripts.run_synthetic_cohort import run_synthetic_cohort
from scripts.serve_dashboard import DashboardApplication
from src.dashboard.service import DashboardDataService
from src.preprocessing import (
    DEFAULT_REGISTRATION_PROFILE,
    REGISTRATION_PROFILES,
    get_registration_profile,
    register_epi_to_t1w,
    register_t1w_to_mni,
    resolve_registration_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_full_profile_matches_library_defaults_and_design_config() -> None:
    """Profile 'full' must match configs/preprocessing_config.example.json and register_* defaults."""
    assert DEFAULT_REGISTRATION_PROFILE == "full"
    design_cfg = json.loads(
        (REPO_ROOT / "configs" / "preprocessing_config.example.json").read_text(encoding="utf-8")
    )
    spatial = design_cfg["spatial_preprocessing"]
    expected_full = {
        "epi_to_t1w_level_iters": spatial["coregistration"]["levels"],
        "t1w_to_mni_affine_level_iters": spatial["normalization"]["affine_stage"]["levels"],
        "t1w_to_mni_syn_level_iters": spatial["normalization"]["nonlinear_stage"]["levels"],
    }
    assert expected_full == {
        "epi_to_t1w_level_iters": [40, 20, 10],
        "t1w_to_mni_affine_level_iters": [40, 20, 10],
        "t1w_to_mni_syn_level_iters": [10, 5],
    }
    assert REGISTRATION_PROFILES["full"] == expected_full
    assert REGISTRATION_PROFILES["fast"] == {
        "epi_to_t1w_level_iters": [10],
        "t1w_to_mni_affine_level_iters": [10],
        "t1w_to_mni_syn_level_iters": [5],
    }

    shape = (16, 16, 12)
    aff = np.eye(4, dtype=np.float64)
    vol = np.ones(shape, dtype=np.float32)
    img_epi = nib.Nifti1Image(vol, aff)
    img_t1 = nib.Nifti1Image(vol, aff)
    img_mni = nib.Nifti1Image(vol, aff)

    with mock.patch("src.preprocessing.registration.transform_centers_of_mass") as mock_com, mock.patch(
        "src.preprocessing.registration.AffineRegistration"
    ) as mock_affreg, mock.patch(
        "src.preprocessing.registration.SymmetricDiffeomorphicRegistration"
    ) as mock_sdr:
        identity_aff = AffineMap(np.eye(4), domain_grid2world=aff, codomain_grid2world=aff)
        identity_syn = DiffeomorphicMap(
            3,
            disp_shape=shape,
            disp_grid2world=aff,
            domain_shape=shape,
            domain_grid2world=aff,
            codomain_shape=shape,
            codomain_grid2world=aff,
        )
        mock_com.return_value = identity_aff
        mock_affreg.return_value.optimize.return_value = identity_aff
        mock_sdr.return_value.optimize.return_value = identity_syn

        register_epi_to_t1w(img_epi, img_t1)
        assert mock_affreg.call_args.kwargs["level_iters"] == expected_full["epi_to_t1w_level_iters"]

        register_t1w_to_mni(img_t1, img_mni)
        assert mock_affreg.call_args_list[1].kwargs["level_iters"] == expected_full["t1w_to_mni_affine_level_iters"]
        assert mock_sdr.call_args.kwargs["level_iters"] == expected_full["t1w_to_mni_syn_level_iters"]

        register_epi_to_t1w(img_epi, img_t1, registration_profile="fast")
        assert mock_affreg.call_args_list[2].kwargs["level_iters"] == REGISTRATION_PROFILES["fast"]["epi_to_t1w_level_iters"]


def test_invalid_profile_and_get_registration_profile_returns_copy() -> None:
    prof = get_registration_profile("full")
    prof["epi_to_t1w_level_iters"].append(999)
    assert REGISTRATION_PROFILES["full"]["epi_to_t1w_level_iters"] == [40, 20, 10]

    with pytest.raises(ValueError, match="Unsupported registration profile"):
        get_registration_profile("turbo")


def test_run_poc_v2_passes_profile_and_records_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_poc_v2_pipeline defaults to 'full', passes profile iterations through, and records provenance."""
    monkeypatch.setenv("NEUROADHD_HMAC_KEY", "test_hmac_key")
    inputs_dir = tmp_path / "inputs"
    synth = generate_synthetic_phantom_session(inputs_dir, t_vol=55, seed=7)

    target_aff = nib.load(str(synth["cc200_atlas"])).affine
    target_shape = nib.load(str(synth["cc200_atlas"])).shape[:3]
    epi_aff = nib.load(str(synth["bold_nii"])).affine
    epi_shape = nib.load(str(synth["bold_nii"])).shape[:3]

    captured_calls: list[dict] = []

    def _fake_reg_epi(mean_epi, t1_brain, level_iters=None, **kwargs):
        captured_calls.append({"stage": "epi_to_t1w", "level_iters": level_iters})
        return np.eye(4, dtype=np.float64), AffineMap(
            np.eye(4, dtype=np.float64),
            domain_grid_shape=t1_brain.shape[:3],
            domain_grid2world=t1_brain.affine,
            codomain_grid_shape=epi_shape,
            codomain_grid2world=epi_aff,
        )

    def _fake_reg_mni(t1_brain, mni_img, affine_level_iters=None, syn_level_iters=None, **kwargs):
        captured_calls.append(
            {
                "stage": "t1w_to_mni",
                "affine_level_iters": affine_level_iters,
                "syn_level_iters": syn_level_iters,
            }
        )
        syn_map = DiffeomorphicMap(
            3,
            disp_shape=target_shape,
            disp_grid2world=target_aff,
            domain_shape=t1_brain.shape[:3],
            domain_grid2world=t1_brain.affine,
            codomain_shape=target_shape,
            codomain_grid2world=target_aff,
        )
        syn_map.forward = np.zeros((*target_shape, 3), dtype=np.float32)
        syn_map.backward = np.zeros((*target_shape, 3), dtype=np.float32)
        syn_map.is_inverse = True
        return np.eye(4, dtype=np.float64), syn_map

    # Fast synthetic motion substitute keeps this unit test focused strictly on registration routing
    def _fast_motion(bold_img):
        t_vol = bold_img.shape[3]
        ident = AffineMap(
            np.eye(4, dtype=np.float64),
            domain_grid_shape=bold_img.shape[:3],
            domain_grid2world=bold_img.affine,
            codomain_grid_shape=bold_img.shape[:3],
            codomain_grid2world=bold_img.affine,
        )
        rng = np.random.default_rng(123)
        params = rng.normal(0.0, 0.05, size=(t_vol, 6))
        fd = np.abs(rng.normal(0.0, 0.02, size=t_vol))
        fd[0] = 0.0
        return [ident] * t_vol, params, fd

    for requested_profile, expected_key in [(None, "full"), ("fast", "fast")]:
        captured_calls.clear()
        out_dir = tmp_path / f"out_{expected_key}"
        kwargs = {
            "bold_path": synth["bold_nii"],
            "bold_json_path": synth["bold_json"],
            "t1w_path": synth["t1w_nii"],
            "atlas_path": synth["cc200_atlas"],
            "template_path": synth["mni_template"],
            "output_dir": out_dir,
            "manifest_path": synth["synthetic_manifest"],
        }
        if requested_profile is not None:
            kwargs["registration_profile"] = requested_profile

        with mock.patch("scripts.run_poc_v2.estimate_motion_parameters", side_effect=_fast_motion), mock.patch(
            "scripts.run_poc_v2.register_epi_to_t1w", side_effect=_fake_reg_epi
        ), mock.patch("scripts.run_poc_v2.register_t1w_to_mni", side_effect=_fake_reg_mni):
            res = run_poc_v2_pipeline(**kwargs)

        expected_spec = get_registration_profile(expected_key)
        assert captured_calls == [
            {"stage": "epi_to_t1w", "level_iters": expected_spec["epi_to_t1w_level_iters"]},
            {
                "stage": "t1w_to_mni",
                "affine_level_iters": expected_spec["t1w_to_mni_affine_level_iters"],
                "syn_level_iters": expected_spec["t1w_to_mni_syn_level_iters"],
            },
        ]
        prov = json.loads((Path(res["output_dir"]) / "provenance.json").read_text(encoding="utf-8"))
        assert prov["registration"] == {
            "profile": expected_key,
            **expected_spec,
        }


def test_cohort_runner_passes_registration_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROADHD_HMAC_KEY", "test_hmac_key")
    seen_profiles: list[str] = []

    def _fake_pipe(**kwargs):
        seen_profiles.append(kwargs["registration_profile"])
        sub = kwargs["subject_id"]
        run_dir = Path(kwargs["output_dir"]) / sub / "run_1"
        run_dir.mkdir(parents=True, exist_ok=True)
        prov_path = run_dir / "provenance.json"
        prov_path.write_text(json.dumps({"registration": {"profile": kwargs["registration_profile"]}}), encoding="utf-8")
        import hashlib

        digest = hashlib.sha256(prov_path.read_bytes()).hexdigest()
        (run_dir / "output_manifest.json").write_text(
            json.dumps({"status": "SUCCESS", "artifacts": {"provenance": {"filename": "provenance.json", "sha256": digest}}}),
            encoding="utf-8",
        )
        return {"status": "SUCCESS", "output_dir": run_dir, "runtime_seconds": 0.1, "peak_rss_gb": 0.1}

    with mock.patch("scripts.run_synthetic_cohort.run_poc_v2_pipeline", side_effect=_fake_pipe):
        run_synthetic_cohort(tmp_path / "cohort_default", n_subjects=1)
        run_synthetic_cohort(tmp_path / "cohort_fast", n_subjects=1, registration_profile="fast")

    assert seen_profiles == ["full", "fast"]

    from scripts.run_synthetic_cohort import build_parser

    assert build_parser().parse_args([]).registration_profile == "full"
    assert build_parser().parse_args(["--registration-profile", "fast"]).registration_profile == "fast"


def test_fast_profile_refused_on_non_synthetic_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROADHD_HMAC_KEY", "test_hmac_key")
    with pytest.raises(ValueError, match="permitted only on strictly synthetic runs"):
        resolve_registration_profile("fast", is_synthetic=False)

    # 1. Refused when allow_real_scans=True even if authorization gate were bypassed
    synth = generate_synthetic_phantom_session(tmp_path / "inputs", t_vol=50, seed=1)
    with mock.patch("src.validation.authorization_gate.ResearchAuthorizationGate.evaluate_register") as mock_eval:
        mock_eval.return_value = {"overall_authorization_state": "APPROVED_SCOPED"}
        with pytest.raises(ValueError, match="Registration profile 'fast'.*refused"):
            run_poc_v2_pipeline(
                bold_path=synth["bold_nii"],
                bold_json_path=synth["bold_json"],
                t1w_path=synth["t1w_nii"],
                atlas_path=synth["cc200_atlas"],
                template_path=synth["mni_template"],
                output_dir=tmp_path / "out_real",
                allow_real_scans=True,
                manifest_path=synth["synthetic_manifest"],
                registration_profile="fast",
            )

    # 2. Refused if check_safety_guards yields non-synthetic origin even with allow_real_scans=False
    with mock.patch(
        "scripts.run_poc_v2.check_safety_guards",
        return_value={"status": "REAL_DATA_UNVERIFIED"},
    ):
        with pytest.raises(ValueError, match="Registration profile 'fast'.*refused"):
            run_poc_v2_pipeline(
                bold_path=synth["bold_nii"],
                bold_json_path=synth["bold_json"],
                t1w_path=synth["t1w_nii"],
                atlas_path=synth["cc200_atlas"],
                template_path=synth["mni_template"],
                output_dir=tmp_path / "out_nonsynth",
                allow_real_scans=False,
                manifest_path=synth["synthetic_manifest"],
                registration_profile="fast",
            )

    # 3. Refused in cohort runner if mode='real' and gate bypassed
    with mock.patch("scripts.run_synthetic_cohort.ResearchAuthorizationGate") as mock_gate:
        mock_gate.return_value.check_execution_allowed.return_value = None
        with pytest.raises(ValueError, match="Registration profile 'fast'.*refused"):
            run_synthetic_cohort(
                tmp_path / "cohort_real",
                n_subjects=1,
                mode="real",
                allow_real_scans=True,
                registration_profile="fast",
            )

    # 4. CLI refuses --allow-real-scans --registration-profile fast and defaults to 'full'
    cli_real = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_poc_v2.py"),
            "--allow-real-scans",
            "--registration-profile",
            "fast",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert cli_real.returncode != 0
    assert "Registration profile 'fast'" in (cli_real.stderr + cli_real.stdout)

    help_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_poc_v2.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert help_proc.returncode == 0
    norm_help = " ".join(help_proc.stdout.split())
    assert "--registration-profile {full,fast,converged}" in norm_help
    assert "'full' (default, scientific specification)" in norm_help


def test_no_duplicate_reduced_registration_iterations_in_src_or_scripts() -> None:
    """Grep-style guard ensuring reduced [10]/[5] and duplicate [40,20,10]/[10,5] profiles live only in REGISTRATION_PROFILES."""
    reg_file = (REPO_ROOT / "src" / "preprocessing" / "registration.py").resolve()
    reduced_pattern = re.compile(
        r"(level_iters\s*=\s*\[\s*10\s*\]|affine_level_iters\s*=\s*\[\s*10\s*\]|syn_level_iters\s*=\s*\[\s*5\s*\])"
    )
    full_copy_pattern = re.compile(r"\[\s*40\s*,\s*20\s*,\s*10\s*\]")

    for directory in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
        for py_path in sorted(directory.rglob("*.py")):
            resolved = py_path.resolve()
            content = resolved.read_text(encoding="utf-8")
            if resolved == reg_file:
                # Inside registration.py, [40, 20, 10] and [10]/[5] may appear only in REGISTRATION_PROFILES
                assert len(full_copy_pattern.findall(content)) == 2, (
                    "Full iteration list [40, 20, 10] must be defined only once inside REGISTRATION_PROFILES['full']"
                )
                assert not reduced_pattern.search(content)
            else:
                assert not reduced_pattern.search(content), f"Found duplicate reduced iteration override in {py_path}"
                assert not full_copy_pattern.search(content), f"Found duplicate [40, 20, 10] list in {py_path}"


def test_dashboard_surfaces_registration_profile_in_launch_log_and_qc_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.serve_dashboard as serve_dashboard

    cohort_root = tmp_path / "cohorts"
    cohort_root.mkdir(parents=True)
    monkeypatch.setattr(serve_dashboard, "OUTPUT_ROOT", cohort_root)
    app = DashboardApplication()

    with pytest.raises(ValueError, match="Unsupported registration profile"):
        app.start_run({"n_subjects": 1, "registration_profile": "invalid"})

    captured_cmds: list[list[str]] = []
    mock_proc = mock.MagicMock()
    mock_proc.pid = 999999
    mock_proc.wait.return_value = 0

    def _fake_popen(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return mock_proc

    with mock.patch("scripts.serve_dashboard.subprocess.Popen", side_effect=_fake_popen):
        started_default = app.start_run({"n_subjects": 1, "atlas_mode": "canonical"})
        for t in list(serve_dashboard.threading.enumerate()):
            if t.name == f"neuroadhd-{started_default['cohort_id']}":
                t.join(timeout=5.0)
        started_fast = app.start_run({"n_subjects": 1, "atlas_mode": "canonical", "registration_profile": "fast"})
        for t in list(serve_dashboard.threading.enumerate()):
            if t.name == f"neuroadhd-{started_fast['cohort_id']}":
                t.join(timeout=5.0)

    assert started_default["registration_profile"] == "full"
    assert "--registration-profile" in captured_cmds[0]
    idx = captured_cmds[0].index("--registration-profile")
    assert captured_cmds[0][idx + 1] == "full"
    assert started_fast["registration_profile"] == "fast"
    idx_fast = captured_cmds[1].index("--registration-profile")
    assert captured_cmds[1][idx_fast + 1] == "fast"
    log_text = app.process_log(started_default["cohort_id"])["text"]
    assert "registration_profile=full" in log_text

    # Subject QC detail surfaces provenance["registration"] cleanly
    cid = "cohort_20261209T090000_000001Z"
    sid = "sub-synthetic001"
    run_dir = cohort_root / cid / "runs" / sid / "run_20261209_090001"
    run_dir.mkdir(parents=True)
    prov_obj = {
        "timestamp_utc": "2026-12-09T09:00:01+00:00",
        "subject_id": sid,
        "site": "SYNTHETIC_BENCHMARK",
        "cohort_split": "synthetic",
        "registration": {"profile": "full", **get_registration_profile("full")},
        "validation_gates": {
            "gate1_resources": {"status": "PASSED", "peak_rss_gb": 0.4, "memory_ceiling_gb": 2.5, "runtime_seconds": 10.0},
            "gate2_bids_input": {"status": "PASSED", "tr_seconds": 2.0, "t_vol": 60},
            "gate5_roi_coverage": {"status": "PASSED", "n_rois": 200, "zero_variance_rois": 0},
            "gate6_feature_schema_conformance": {"status": "PASSED", "n_features": 19900, "finite_features": True, "edge_names_ordered": True, "historical_concordance_assessed": False, "historical_concordance_status": "NOT_ASSESSED"},
        },
        "hardware_execution": {"runtime_seconds": 10.0, "peak_rss_gb": 0.4},
    }
    prov_bytes = json.dumps(prov_obj).encode("utf-8")
    (run_dir / "provenance.json").write_bytes(prov_bytes)
    conf_bytes = json.dumps({"num_columns": 31, "matrix_rank": 31, "condition_number": 100.0}).encode("utf-8")
    (run_dir / "confound_report.json").write_bytes(conf_bytes)
    fd_bytes = b"framewise_displacement_mm\n0.0\n0.1\n"
    (run_dir / "framewise_displacement.tsv").write_bytes(fd_bytes)
    import hashlib

    (run_dir / "output_manifest.json").write_text(
        json.dumps(
            {
                "status": "SUCCESS",
                "artifacts": {
                    "provenance": {"filename": "provenance.json", "sha256": hashlib.sha256(prov_bytes).hexdigest()},
                    "confound": {"filename": "confound_report.json", "sha256": hashlib.sha256(conf_bytes).hexdigest()},
                    "fd": {"filename": "framewise_displacement.tsv", "sha256": hashlib.sha256(fd_bytes).hexdigest()},
                },
            }
        ),
        encoding="utf-8",
    )
    (cohort_root / cid / "cohort_manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": "1.0.0",
                "run_type": "SYNTHETIC_COHORT_ONLY",
                "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                "real_data_authorized": False,
                "status": "SUCCESS",
                "subjects": [{"subject_id": sid, "status": "SUCCESS", "run_output_dir": str(run_dir), "runtime_seconds": 10.0, "peak_rss_gb": 0.4}],
            }
        ),
        encoding="utf-8",
    )
    detail = DashboardDataService(cohort_root).get_subject_detail(cid, sid)
    assert detail["registration_profile"] == "full"
    assert detail["registration"]["epi_to_t1w_level_iters"] == [40, 20, 10]

    index_html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert 'id="ctrlRegistrationProfile"' in index_html
    assert '<option value="full" selected>' in index_html
    assert '<option value="fast">' in index_html
    assert "Registration profile" in app_js
    assert "Registration iters" in app_js
    assert 'registration_profile: $("ctrlRegistrationProfile")?.value || "full"' in app_js


def test_real_dipy_diagnostics_recorded_in_provenance_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real registration records executed_iterations and stop_reason per level in provenance.json."""
    monkeypatch.setenv("NEUROADHD_HMAC_KEY", "test_hmac_key")
    synth = generate_synthetic_phantom_session(tmp_path / "inputs", t_vol=50, seed=11)

    res = run_poc_v2_pipeline(
        bold_path=synth["bold_nii"],
        bold_json_path=synth["bold_json"],
        t1w_path=synth["t1w_nii"],
        atlas_path=synth["cc200_atlas"],
        template_path=synth["mni_template"],
        output_dir=tmp_path / "out_diag",
        manifest_path=synth["synthetic_manifest"],
        registration_profile="full",
    )
    assert res["status"] == "SUCCESS"
    prov = json.loads((Path(res["output_dir"]) / "provenance.json").read_text(encoding="utf-8"))
    reg = prov["registration"]
    assert reg["profile"] == "full"
    assert [lv["requested_iterations"] for lv in reg["epi_to_t1w_levels"]] == [40, 20, 10]
    assert [lv["requested_iterations"] for lv in reg["t1w_to_mni_affine_levels"]] == [40, 20, 10]
    assert [lv["requested_iterations"] for lv in reg["t1w_to_mni_syn_levels"]] == [10, 5]

    for stage_key in ("epi_to_t1w_levels", "t1w_to_mni_affine_levels", "t1w_to_mni_syn_levels"):
        for lv in reg[stage_key]:
            assert isinstance(lv["executed_iterations"], int)
            assert lv["executed_iterations"] >= 0
            assert isinstance(lv["stop_reason"], str) and len(lv["stop_reason"]) > 0
            assert lv["metric_start"] is not None
            assert lv["metric_end"] is not None


def test_converged_profile_and_non_synthetic_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'converged' profile matches measured schedules and is the default on non-synthetic paths."""
    monkeypatch.setenv("NEUROADHD_HMAC_KEY", "test_hmac_key")
    assert REGISTRATION_PROFILES["full"] == {
        "epi_to_t1w_level_iters": [40, 20, 10],
        "t1w_to_mni_affine_level_iters": [40, 20, 10],
        "t1w_to_mni_syn_level_iters": [10, 5],
    }
    assert REGISTRATION_PROFILES["converged"] == {
        "epi_to_t1w_level_iters": [200, 100, 50],
        "t1w_to_mni_affine_level_iters": [1000, 500, 250],
        "t1w_to_mni_syn_level_iters": [100, 50, 25],
    }

    assert resolve_registration_profile(is_synthetic=False) == {
        "profile": "converged",
        **REGISTRATION_PROFILES["converged"],
    }
    assert resolve_registration_profile(is_synthetic=True) == {
        "profile": "full",
        **REGISTRATION_PROFILES["full"],
    }
    assert resolve_registration_profile("full", is_synthetic=False) == {
        "profile": "full",
        **REGISTRATION_PROFILES["full"],
    }

    synth = generate_synthetic_phantom_session(tmp_path / "inputs", t_vol=50, seed=5)
    seen_profiles: list[str] = []

    with mock.patch(
        "scripts.run_synthetic_cohort.ResearchAuthorizationGate"
    ) as mock_gate, mock.patch(
        "scripts.run_synthetic_cohort.run_poc_v2_pipeline",
        side_effect=lambda **kw: seen_profiles.append(kw["registration_profile"])
        or (_ for _ in ()).throw(RuntimeError("stop_after_dispatch")),
    ):
        mock_gate.return_value.check_execution_allowed.return_value = None
        res_cohort = run_synthetic_cohort(
            tmp_path / "cohort_real_default",
            n_subjects=1,
            mode="real",
            allow_real_scans=True,
        )
    assert seen_profiles == ["converged"]
    cohort_manifest = json.loads(Path(res_cohort["manifest_path"]).read_text(encoding="utf-8"))
    assert cohort_manifest["configuration"]["registration_profile"] == "converged"

    captured_poc_reg: list[dict] = []

    def _stop_after_coreg(mean_epi, t1_brain, level_iters=None, **kwargs):
        captured_poc_reg.append({"level_iters": list(level_iters)})
        raise RuntimeError("stop_after_epi_to_t1w")

    with mock.patch(
        "scripts.run_poc_v2.check_safety_guards",
        return_value={"status": "REAL_DATA_UNVERIFIED"},
    ), mock.patch("scripts.run_poc_v2.estimate_motion_parameters") as mock_motion, mock.patch(
        "scripts.run_poc_v2.register_epi_to_t1w", side_effect=_stop_after_coreg
    ):
        bold_img = nib.load(str(synth["bold_nii"]))
        ident = AffineMap(
            np.eye(4),
            domain_grid_shape=bold_img.shape[:3],
            domain_grid2world=bold_img.affine,
            codomain_grid_shape=bold_img.shape[:3],
            codomain_grid2world=bold_img.affine,
        )
        mock_motion.return_value = ([ident] * bold_img.shape[3], np.zeros((bold_img.shape[3], 6)), np.zeros(bold_img.shape[3]))
        with pytest.raises(RuntimeError, match="stop_after_epi_to_t1w"):
            run_poc_v2_pipeline(
                bold_path=synth["bold_nii"],
                bold_json_path=synth["bold_json"],
                t1w_path=synth["t1w_nii"],
                atlas_path=synth["cc200_atlas"],
                template_path=synth["mni_template"],
                output_dir=tmp_path / "out_nonsynth_default",
                allow_real_scans=False,
                manifest_path=synth["synthetic_manifest"],
            )
    assert captured_poc_reg == [{"level_iters": [200, 100, 50]}]


def test_syn_stop_reason_callback_with_mock_energy_lists() -> None:
    """SyN stop_reason accurately distinguishes CONVERGED_OPT_TOL from MAX_ITERATIONS_REACHED."""
    from types import SimpleNamespace
    from dipy.align.imwarp import RegistrationStages, SymmetricDiffeomorphicRegistration
    from src.preprocessing.registration import _build_syn_diagnostics_callback

    def _run_cb(energy_list: list[float], niter: int, max_iter: int, dipy_level: int = 1) -> dict:
        records: list[dict] = []
        cb = _build_syn_diagnostics_callback(records)
        sdr_mock = SimpleNamespace(
            current_level=dipy_level,
            levels=2,
            level_iters=[max_iter, 10],
            niter=niter,
            energy_window=12,
            opt_tol=1e-5,
            energy_list=list(energy_list),
            _approximate_derivative_direct=lambda x, y: SymmetricDiffeomorphicRegistration._approximate_derivative_direct(
                None, x, y
            ),
        )
        cb(sdr_mock, RegistrationStages.SCALE_END)
        assert len(records) == 1
        return records[0]

    # Case 1: Early stopping (niter=14 < max_iter=50). Energies 1..12 were constant (-100.0) so pre-append
    # derivative is 0.0 <= 1e-5 even though appended iter 14 dropped sharply (-120.0).
    diag_converged = _run_cb([-100.0] * 13 + [-120.0], niter=14, max_iter=50)
    assert diag_converged["executed_iterations"] == 14
    assert diag_converged["requested_iterations"] == 50
    assert diag_converged["stop_reason"].startswith("CONVERGED_OPT_TOL")
    assert diag_converged["last_energy_derivative"] == pytest.approx(0.0, abs=1e-9)

    # Case 2: Budget exhaustion with descending energy above opt_tol (niter=20 == max_iter=20).
    decreasing = [-100.0 - 5.0 * i for i in range(20)]
    diag_max_above = _run_cb(decreasing, niter=20, max_iter=20)
    assert diag_max_above["executed_iterations"] == 20
    assert diag_max_above["stop_reason"].startswith("MAX_ITERATIONS_REACHED (niter=20 == max_iter=20")
    assert abs(diag_max_above["last_energy_derivative"]) > 1e-5

    # Case 3: Budget exhaustion below or at energy_window (niter=10 == max_iter=10 <= 12).
    diag_short = _run_cb([-100.0 - float(i) for i in range(10)], niter=10, max_iter=10)
    assert diag_short["executed_iterations"] == 10
    assert diag_short["last_energy_derivative"] is None
    assert "iterations <= energy_window=12" in diag_short["stop_reason"]

    # Case 4: Reached max_iter on the exact iteration where derivative hit <= opt_tol.
    diag_boundary = _run_cb([-100.0] * 14 + [-105.0], niter=15, max_iter=15)
    assert diag_boundary["stop_reason"].startswith("MAX_ITERATIONS_REACHED_AND_OPT_TOL_MET")
