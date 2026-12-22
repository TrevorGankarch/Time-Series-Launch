"""
Pytest entry point for the repository's own checks.

`tests/test_coesa.py` is a standalone script with no `def test_` functions, so
`pytest` used to collect zero tests and report success — the most misleading
possible result. These wrappers give `pytest` something real to run and fail
loudly when a guarantee is missing.

    pytest            # everything
    pytest -k readme  # just the documentation/census agreement check
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, *args], cwd=REPO, capture_output=True, text=True)


def payload_present() -> bool:
    return (REPO / "dataset" / "data" / "telemetry_analysed.csv").exists()


def test_coesa_atmosphere_model():
    """The COESA-1976 model still reproduces the published standard table."""
    r = subprocess.run([PY, "tests/test_coesa.py"], cwd=REPO,
                       capture_output=True, text=True,
                       env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-800:]
    assert "ALL COESA CHECKS PASSED" in r.stdout


def test_generated_notebooks_match_sources():
    """No committed .ipynb has drifted from its .py source of truth."""
    r = run("make_notebooks.py", "--check")
    assert r.returncode == 0, r.stdout[-1200:] + r.stderr[-800:]


def test_readme_numbers_match_payload():
    """Quoted counts still agree with the builder's census."""
    if not payload_present():
        pytest.skip("payload not built — run build_dataset.py")
    r = run("check_readme.py")
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1200:]


def test_kernel_metadata_is_pushable():
    """Kaggle rejects kernel titles that do not slugify to the id, with a bare 400."""
    r = run("sync_kernels.py", "--check")
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1200:]


@pytest.mark.skipif(not payload_present(), reason="payload not built")
def test_animation_renders(tmp_path):
    """The README's animated figure can still be regenerated from the payload."""
    out = tmp_path / "track.gif"
    r = subprocess.run([PY, "animate_launch.py", "--root", str(REPO / "dataset"),
                        "--out", str(out), "--seconds", "1", "--fps", "4"],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1200:]
    assert out.exists() and out.stat().st_size > 10_000, "gif suspiciously small"
    assert "46 launches" in r.stdout


def test_no_secrets_in_tracked_files():
    """Cheap guard: no credential-shaped string in anything tracked by git."""
    import re
    pat = re.compile(
        r"(KGAT_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|sk-[A-Za-z0-9]{20,}|olp_[A-Za-z0-9]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY)")
    listing = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True)
    assert listing.returncode == 0
    hits = []
    for rel in listing.stdout.split():
        p = REPO / rel
        try:
            if pat.search(p.read_text(errors="ignore")):
                hits.append(rel)
        except (OSError, UnicodeError):
            continue
    assert not hits, f"credential-shaped strings in: {hits}"
