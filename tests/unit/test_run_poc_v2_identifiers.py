"""Subject/session identifiers must not be able to escape the output directory."""
import pytest

from scripts.run_poc_v2 import _resolve_defacing_algorithm, validate_bids_identifiers


@pytest.mark.parametrize("sub", ["../../escaped", "sub-a/b", "sub-..", "sub-", "x", "sub-a b"])
def test_rejects_unsafe_subject(sub):
    with pytest.raises(ValueError):
        validate_bids_identifiers(sub, "ses-1")


@pytest.mark.parametrize("ses", ["../x", "ses-1/..", "ses-", "1"])
def test_rejects_unsafe_session(ses):
    with pytest.raises(ValueError):
        validate_bids_identifiers("sub-synthetic001", ses)


@pytest.mark.parametrize("sub", ["sub-synthetic001", "sub-synthetic-nometa", "sub-pilot-01"])
def test_accepts_valid(sub):
    validate_bids_identifiers(sub, "ses-1")


def test_auto_defacing_falls_back_to_quickshear(monkeypatch):
    monkeypatch.setattr("scripts.run_poc_v2.shutil.which", lambda _n: None)
    assert _resolve_defacing_algorithm(None, None, None) == "quickshear"
    assert _resolve_defacing_algorithm("auto", None, None) == "quickshear"
    assert _resolve_defacing_algorithm("pydeface", None, None) == "pydeface"
    assert _resolve_defacing_algorithm(None, None, lambda *_: None) is None
