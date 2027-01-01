"""Pure-CPU regression tests for M5 frozen provenance integrity & paper claim-audit gates."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_m0_m4_frozen_provenance_integrity() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "systems_paper/scripts/verify_frozen_provenance.py"), "--verify"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Provenance verification failed:\n{res.stdout}\n{res.stderr}"
    assert "21/21 frozen M0-M4 artifacts" in res.stdout
    assert "5/5 frozen M4 Fair v2 artifacts verified bit-identical" in res.stdout


def test_paper_claim_audit_zero_errors() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "systems_paper/scripts/audit_paper_claims.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Paper claim audit failed:\n{res.stdout}\n{res.stderr}"
    assert "0 FAILED" in res.stdout
