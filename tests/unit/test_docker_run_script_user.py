"""docker_run_synthetic.sh must run the container as the caller so the output directory is writable."""
from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "docker_run_synthetic.sh"


def _run_with_fake_docker(tmp_path: Path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "docker_args.txt"
    docker = fake_bin / "docker"
    docker.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$FAKE_DOCKER_LOG"\n')
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    out = tmp_path / "out"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "FAKE_DOCKER_LOG": str(log),
        "NEUROADHD_HMAC_KEY": "unit_test_key",
    }
    env.pop("NEUROADHD_MODEL_DIR", None)
    res = subprocess.run([str(SCRIPT), str(out)], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr + res.stdout
    return log.read_text().splitlines(), res


@pytest.mark.skipif(not (REPO_ROOT / "data" / "atlases" / "cc200_roi_atlas.nii.gz").is_file(), reason="atlas missing")
def test_container_runs_as_calling_user_unless_root(tmp_path):
    args, res = _run_with_fake_docker(tmp_path)
    if os.getuid() == 0:
        assert "--user" not in args
        assert "running as root" in res.stderr
    else:
        i = args.index("--user")
        assert args[i + 1] == f"{os.getuid()}:{os.getgid()}"
        assert "HOME=/tmp" in args
    # Hardening that must always remain
    assert "--memory=2560m" in args and "--memory-swap=2560m" in args
    assert any(a.endswith("/opt/neuro_adhd/data/atlases:ro") for a in args)
