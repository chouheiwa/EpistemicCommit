"""M0 Unit & Invariant Tests: Canonical EED, SportContracts, Monotonic EpochLedger, & Zero-Overlap Pinning."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from epistemic_commit.async_calib import (
    DEFAULT_FROZEN_CERTICOURT_ROOT,
    PINNED_CERTICOURT_GIT_HEAD,
    FrozenCertiCourtProvider,
)
from epistemic_commit.eed import (
    EpistemicEnvelope,
    EpochLedger,
    EpochViolationError,
    canonical_json_bytes,
    compute_eed,
    compute_graph_sha256,
    len_frame,
    load_sport_contract,
    round_finite,
)
from epistemic_commit.verifier import VERIFIER_POLICY_SHA256


def test_round_finite_ieee754_half_to_even_and_edge_cases() -> None:
    assert round_finite(-0.0, 2) == 0.0
    assert math.copysign(1.0, round_finite(-0.0, 2)) == 1.0  # strictly +0.0
    assert round_finite(float("nan"), 2) is None
    assert round_finite(float("inf"), 2) is None
    assert round_finite(float("-inf"), 2) is None
    assert round_finite(None, 2) is None
    assert round_finite(True, 2) is None
    # Half-to-even checks
    assert round_finite(2.5, 0) == 2.0
    assert round_finite(3.5, 0) == 4.0
    assert round_finite(1.25, 1) == 1.2
    assert round_finite(1.35, 1) == 1.4


def test_length_framing_prevents_boundary_collisions() -> None:
    a = len_frame("ab", "c")
    b = len_frame("a", "bc")
    assert a != b
    eed1 = compute_eed("ab", "c", "p", "v", "1")
    eed2 = compute_eed("a", "bc", "p", "v", "1")
    assert eed1 != eed2


def test_eed_bit_identical_determinism_and_wall_clock_idempotency() -> None:
    g1 = {
        "schema_version": "1.0.0",
        "sport": "table_tennis",
        "video_meta": {"video_id": "v000001", "fps": 25.000001, "total_frames": 125},
        "wall_clock_ts": "2026-12-30T10:00:00Z",
        "request_id": "req_1",
        "bounces": [
            {"bounce_id": 1, "frame_id": 45, "x_2d": 1002.54, "y_2d": 349.19, "pos_3d_m": [0.1435, -1.2509, -0.0], "side": "far", "zone_9grid": "long_mid"},
            {"bounce_id": 0, "frame_id": 23, "x_2d": 1096.07, "y_2d": 353.97, "pos_3d_m": [0.6468, -1.1598, float("nan")], "side": "far", "zone_9grid": "long_bh"},
        ],
        "arcs": [
            {"arc_id": 1, "start_frame": 20, "end_frame": 23, "speed_reliable": False, "speed_kmh": 8.05, "raw_speed_kmh": 8.05, "reproj_err_px": 8.9, "n_obs": 4},
        ],
    }
    # Reordered dict keys + reversed bounce order + different wall-clock metadata -> MUST produce identical hash
    g2 = {
        "arcs": [
            {"n_obs": 4, "reproj_err_px": 8.90001, "raw_speed_kmh": 8.05, "speed_kmh": None, "speed_reliable": False, "end_frame": 23, "start_frame": 20, "arc_id": 1},
        ],
        "bounces": list(reversed(g1["bounces"])),
        "request_id": "req_999",
        "wall_clock_ts": "2027-01-01T00:00:00Z",
        "video_meta": {"total_frames": 125, "fps": 25.0, "video_id": "v000001"},
        "sport": "table_tennis",
        "schema_version": "1.0.0",
    }
    assert compute_graph_sha256(g1) == compute_graph_sha256(g2)

    # Mutating any epistemic fact MUST change EED
    g3 = json.loads(json.dumps(g2, default=str))
    g3["bounces"][0]["frame_id"] = 24
    assert compute_graph_sha256(g3) != compute_graph_sha256(g1)


def test_all_three_sport_contracts_load_and_malformed_yaml_fails_closed(tmp_path: Path) -> None:
    contracts = {s: load_sport_contract(s) for s in ("table_tennis", "tennis", "badminton")}
    assert len({c.contract_sha256 for c in contracts.values()}) == 3
    assert contracts["table_tennis"].regime == 2
    assert contracts["tennis"].regime == 1
    assert contracts["badminton"].regime == 1
    assert contracts["table_tennis"].resolve_zone("反手长球").code == "long_bh"
    assert contracts["tennis"].resolve_zone("一区发球区").code == "deuce_service"
    assert contracts["badminton"].resolve_zone("左网前").code == "front_net_left"

    bad_yaml = tmp_path / "malformed.yaml"
    bad_yaml.write_text("sport: broken\nregime: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required field"):
        load_sport_contract(bad_yaml)


def test_epoch_ledger_monotonicity_and_tamper_detection() -> None:
    ledger = EpochLedger()
    c_tt = load_sport_contract("table_tennis")
    env1 = EpistemicEnvelope.build(
        video_id="v1",
        sport="table_tennis",
        epoch_seq=1,
        graph_sha256="a" * 64,
        sport_contract_sha256=c_tt.contract_sha256,
        calib_provider_sha256="b" * 64,
        verifier_policy_sha256=VERIFIER_POLICY_SHA256,
    )
    assert env1.verify_integrity()
    ledger.commit(env1)

    # Idempotent commit at same epoch & same EED succeeds
    ledger.commit(env1)

    # Regression fails
    env0 = EpistemicEnvelope.build(
        video_id="v1",
        sport="table_tennis",
        epoch_seq=0,
        graph_sha256="a" * 64,
        sport_contract_sha256=c_tt.contract_sha256,
        calib_provider_sha256="b" * 64,
        verifier_policy_sha256=VERIFIER_POLICY_SHA256,
    )
    with pytest.raises(EpochViolationError):
        ledger.commit(env0)

    # Conflicting EED at same epoch fails
    env1_conflict = EpistemicEnvelope.build(
        video_id="v1",
        sport="table_tennis",
        epoch_seq=1,
        graph_sha256="c" * 64,
        sport_contract_sha256=c_tt.contract_sha256,
        calib_provider_sha256="b" * 64,
        verifier_policy_sha256=VERIFIER_POLICY_SHA256,
    )
    with pytest.raises(EpochViolationError):
        ledger.commit(env1_conflict)

    # Tampered EED fails
    tampered = EpistemicEnvelope(
        video_id="v1",
        sport="table_tennis",
        epoch_seq=2,
        graph_sha256="c" * 64,
        sport_contract_sha256=c_tt.contract_sha256,
        calib_provider_sha256="b" * 64,
        verifier_policy_sha256=VERIFIER_POLICY_SHA256,
        schema_ver="epistemic_commit.v1",
        eed="f" * 64,
    )
    assert not tampered.verify_integrity()
    with pytest.raises(EpochViolationError):
        ledger.commit(tampered)


def test_zero_overlap_frozen_certicourt_pinning_audit(tmp_path: Path) -> None:
    """Exp E0: Verify frozen CertiCourt pinning is deterministic and tamper-evident."""
    from epistemic_commit.async_calib import FROZEN_CERTICOURT_FILES

    if DEFAULT_FROZEN_CERTICOURT_ROOT.is_dir():
        p1 = FrozenCertiCourtProvider()
        p2 = FrozenCertiCourtProvider()
        assert len(p1.provider_sha256) == 64
        assert p1.provider_sha256 == p2.provider_sha256
        companion_repo = DEFAULT_FROZEN_CERTICOURT_ROOT.parent
        if (companion_repo / ".git").exists():
            subprocess.check_call(
                ["git", "-C", str(companion_repo), "cat-file", "-e", f"{PINNED_CERTICOURT_GIT_HEAD}^{{commit}}"],
            )
            src_diff = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(companion_repo),
                    "diff",
                    PINNED_CERTICOURT_GIT_HEAD,
                    "HEAD",
                    "--",
                    "racket_calib_paper/src/certicourt",
                ],
                text=True,
            ).strip()
            assert src_diff == "", f"Frozen CertiCourt source diverged from pinned commit: {src_diff}"
    else:
        # Standalone public release mode: verify deterministic cryptographic pinning & tamper sensitivity
        synth_root = tmp_path / "frozen_certicourt"
        for rel in FROZEN_CERTICOURT_FILES:
            fp = synth_root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(f"# frozen module {rel}\n", encoding="utf-8")
        p1 = FrozenCertiCourtProvider(certicourt_root=synth_root)
        p2 = FrozenCertiCourtProvider(certicourt_root=synth_root)
        assert len(p1.provider_sha256) == 64
        assert p1.provider_sha256 == p2.provider_sha256
        # Modifying any pinned byte MUST change provider_sha256
        target_fp = synth_root / FROZEN_CERTICOURT_FILES[-1]
        target_fp.write_text("# modified\n", encoding="utf-8")
        p3 = FrozenCertiCourtProvider(certicourt_root=synth_root)
        assert p3.provider_sha256 != p1.provider_sha256
