"""The public Vercel site serves saved synthetic results; guard what it may and may not contain."""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO = PROJECT_ROOT / "frontend" / "demo"
VERCEL = PROJECT_ROOT / "vercel.json"


def _load(name: str):
    return json.loads((DEMO / name).read_text(encoding="utf-8"))


def test_demo_health_is_flagged_synthetic_and_locked() -> None:
    health = _load("health.json")
    assert health["demo_mode"] is True
    assert health["execution_policy"] == "STRICTLY_SYNTHETIC_ONLY"
    assert health["real_data_authorized"] is False
    assert health["authorization_state"] == "NOT_AUTHORIZED"
    assert health["model_dir_available"] is False


def test_demo_snapshot_has_no_local_paths_and_no_uploads() -> None:
    for path in DEMO.rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"/(home|Users|tmp|root)/", text), f"local path leaked in {path.name}"
    assert _load("intake_sessions.json") == {"sessions": []}
    assert _load("subject.json")["subject_id"].startswith("sub-synthetic")


def test_demo_snapshot_is_complete() -> None:
    assert len(list((DEMO / "timeseries").glob("*.json"))) == 200
    for name in (
        "qc_registration_epi_to_t1w.png",
        "qc_registration_t1w_to_mni.png",
        "qc_tissue_masks.png",
        "qc_parcellation_cc200.png",
    ):
        assert (DEMO / "artifacts" / name).stat().st_size > 1000
    assert _load("connectivity.json")["n_edges"] == 19900


def test_vercel_config_maps_every_api_route_to_the_snapshot_and_keeps_csp() -> None:
    cfg = json.loads(VERCEL.read_text(encoding="utf-8"))
    assert cfg["outputDirectory"] == "frontend"
    for rewrite in cfg["rewrites"]:
        dest = rewrite["destination"]
        assert dest.startswith("/demo/")
        static = dest.replace(":name", "qc_tissue_masks.png").replace(":roi", "1")
        assert (PROJECT_ROOT / "frontend" / static.lstrip("/")).exists(), dest
    csp = next(h["value"] for h in cfg["headers"][0]["headers"] if h["key"] == "Content-Security-Policy")
    assert "script-src 'self'" in csp and "style-src 'self'" in csp
    assert "unsafe-inline" not in csp
