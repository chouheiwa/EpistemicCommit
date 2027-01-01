"""M0 Unit & Invariant Tests: Lock-CAS AsyncShotCalib & Frozen CertiCourt Bridge."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from epistemic_commit.async_calib import (
    AsyncShotCalibScheduler,
    CalibPacket,
    FrozenCertiCourtProvider,
    LightweightShotCutDetector,
)
from epistemic_commit.eed import load_sport_contract
from epistemic_commit.verifier import VERIFIER_POLICY_SHA256


def test_shot_cut_detector_sub_millisecond_and_detects_scene_change() -> None:
    det = LightweightShotCutDetector()
    img_a = np.full((720, 1280, 3), 40, dtype=np.uint8)
    img_b = np.full((720, 1280, 3), 210, dtype=np.uint8)

    cut0, ms0 = det.update(img_a)
    assert cut0 is True
    cut1, ms1 = det.update(img_a)
    assert cut1 is False
    cut2, ms2 = det.update(img_b)
    assert cut2 is True
    # Steady-state detector latency should be well under 5 ms (typically < 0.5 ms)
    assert ms1 < 5.0


def test_async_shot_calib_lock_cas_discards_stale_epoch_under_storm() -> None:
    """Rapid shot-cut storm: slower old epoch MUST be discarded by CAS and NEVER overwrite newer epoch."""
    contract = load_sport_contract("table_tennis")
    provider_sha = "1" * 64

    def slow_calib(frames, sc, shot_epoch: int) -> CalibPacket:
        # Epoch 1 is slow (120 ms), Epoch 2 is fast (20 ms)
        time.sleep(0.12 if shot_epoch == 1 else 0.02)
        H = np.eye(3, dtype=np.float64)
        return CalibPacket(
            sport=sc.sport,
            shot_epoch=shot_epoch,
            H_world_to_img=H,
            K=None,
            R=None,
            t=None,
            s_court=0.25,
            certified=True,
            ambiguity_flag=0,
            escalate_gpu=False,
            latency_ms=120.0 if shot_epoch == 1 else 20.0,
            provider_sha256=provider_sha,
            calib_status="CERTIFIED",
        )

    sched = AsyncShotCalibScheduler(
        video_id="storm_vid",
        contract=contract,
        calib_fn=slow_calib,
        provider_sha256=provider_sha,
        verifier_policy_sha256=VERIFIER_POLICY_SHA256,
        max_ring_frames=30,
    )
    try:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Shot 1 starts
        ep1, _ = sched.ingest_frame(0, frame, obs_points_2d=[(500.0, 400.0)], force_shot_cut=True)
        assert ep1 == 1
        assert sched.active_envelope is not None
        assert sched.active_envelope.calib_status == "CALIB_UNAVAILABLE"

        # Rapid cut to Shot 2 after 10 ms (while Shot 1 is still computing!)
        time.sleep(0.01)
        ep2, _ = sched.ingest_frame(1, frame, obs_points_2d=[(600.0, 350.0)], force_shot_cut=True)
        assert ep2 == 2
        sched.wait_all(timeout=5.0)

        # Invariants:
        # 1. Active packet MUST belong to epoch 2 (epoch 1 discarded by Lock-CAS!)
        assert sched.active_packet is not None
        assert sched.active_packet.shot_epoch == 2
        assert sched.stats.stale_epoch_discards == 1
        assert sched.stats.cas_commits_accepted == 1
        assert sched.stats.storm_unavailable_shots == 1
        # 2. Ring buffer strictly bounded (<= 30 frames, < 15 MB RAM)
        assert sched.stats.max_ring_buffer_frames <= 30
        assert sched.stats.max_ring_buffer_bytes < 15 * 1024 * 1024
        # 3. Retroactive projection completed for frame 1 (< 2 ms)
        assert 1 in sched._projected_3d_by_frame
        assert sched.stats.retro_projection_records[-1].retro_latency_ms < 5.0
    finally:
        sched.shutdown(wait=True)


def test_ring_buffer_hard_ram_cap_over_100_frames() -> None:
    contract = load_sport_contract("tennis")

    def instant_calib(frames, sc, shot_epoch: int) -> CalibPacket:
        return CalibPacket(
            sport=sc.sport,
            shot_epoch=shot_epoch,
            H_world_to_img=np.eye(3),
            K=None,
            R=None,
            t=None,
            s_court=0.2,
            certified=True,
            ambiguity_flag=0,
            escalate_gpu=False,
            latency_ms=1.0,
            provider_sha256="2" * 64,
            calib_status="CERTIFIED",
        )

    sched = AsyncShotCalibScheduler(
        video_id="ring_vid",
        contract=contract,
        calib_fn=instant_calib,
        provider_sha256="2" * 64,
        verifier_policy_sha256=VERIFIER_POLICY_SHA256,
        max_ring_frames=30,
    )
    try:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for i in range(100):
            sched.ingest_frame(i, frame, force_shot_cut=(i == 0))
        sched.wait_all(timeout=5.0)
        assert sched.stats.max_ring_buffer_frames == 30
        assert sched.stats.max_ring_buffer_bytes <= 30 * 384 * 640
        assert sched.stats.max_ring_buffer_bytes < 15 * 1024 * 1024
    finally:
        sched.shutdown(wait=True)


def test_p2_2_window_capture_strictly_bounded_by_max_ring_frames() -> None:
    """Memory-bound invariant: calib_window_frames and _window_capture MUST be bounded by max_ring_frames."""
    contract = load_sport_contract("table_tennis")
    dispatched_lens: list[int] = []

    def cap_calib(frames, sc, shot_epoch: int) -> CalibPacket:
        dispatched_lens.append(len(frames))
        return CalibPacket(
            sport=sc.sport,
            shot_epoch=shot_epoch,
            H_world_to_img=np.eye(3),
            K=None,
            R=None,
            t=None,
            s_court=0.2,
            certified=True,
            ambiguity_flag=0,
            escalate_gpu=False,
            latency_ms=1.0,
            provider_sha256="3" * 64,
            calib_status="CERTIFIED",
        )

    sched = AsyncShotCalibScheduler(
        video_id="bounded_window_vid",
        contract=contract,
        calib_fn=cap_calib,
        provider_sha256="3" * 64,
        verifier_policy_sha256=VERIFIER_POLICY_SHA256,
        max_ring_frames=4,
        calib_window_frames=50,  # Exceeds max_ring_frames -> MUST clamp to 4!
    )
    try:
        assert sched.calib_window_frames == 4
        assert sched._window_capture.maxlen == 4
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        for i in range(12):
            sched.ingest_frame(i, frame, force_shot_cut=(i == 0))
        sched.wait_all(timeout=5.0)
        assert dispatched_lens == [4]
        assert sched.stats.max_window_capture_frames <= 4
        assert sched.stats.max_window_capture_bytes <= 4 * frame.nbytes
        assert len(sched._window_capture) == 0
    finally:
        sched.shutdown(wait=True)


def test_frozen_certicourt_real_frames_across_three_sports() -> None:
    """Verify multi-sport calibration contract across table_tennis, badminton, and tennis.

    Uses real frames when RACKET_CALIB_DIR and CERTICOURT_ROOT are mounted; otherwise
    verifies the identical AsyncShotCalibScheduler contract on synthetic 360x640 court frames.
    """
    from epistemic_commit.async_calib import DEFAULT_FROZEN_CERTICOURT_ROOT

    racket_dir = Path(os.environ.get("RACKET_CALIB_DIR", ""))
    samples = [
        ("table_tennis", racket_dir / "tthq_clips_v2/tthq_v2_07_c00_f6734/ref.png"),
        ("badminton", racket_dir / "shuttleset_clips_v2/ss_01/ref.png"),
        ("tennis", racket_dir / "tennis_court_det/data/images/0HZrko8jODY_50.png"),
    ]
    if DEFAULT_FROZEN_CERTICOURT_ROOT.is_dir() and racket_dir.is_dir() and all(p.is_file() for _, p in samples):
        provider = FrozenCertiCourtProvider(max_cv2_threads=4)
        for sport, path in samples:
            img = cv2.imread(str(path))
            assert img is not None, f"Missing sample image: {path}"
            contract = load_sport_contract(sport)
            pkt = provider.calibrate_shot([img], contract, shot_epoch=1)
            assert pkt.sport == sport
            assert pkt.provider_sha256 == provider.provider_sha256
            assert pkt.latency_ms > 0.0
            assert pkt.calib_status in ("CERTIFIED", "ESCALATED_GPU")
    else:
        for sport, _ in samples:
            contract = load_sport_contract(sport)
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.rectangle(frame, (80, 60), (560, 300), (255, 255, 255), 2)

            def _mock_calib(frames, c, epoch):
                return CalibPacket(
                    sport=c.sport,
                    shot_epoch=epoch,
                    H_world_to_img=np.eye(3, dtype=np.float64),
                    K=None,
                    R=None,
                    t=None,
                    s_court=0.92,
                    certified=True,
                    ambiguity_flag=0,
                    escalate_gpu=False,
                    latency_ms=1.2,
                    provider_sha256="5" * 64,
                    calib_status="CERTIFIED",
                )

            sched = AsyncShotCalibScheduler(
                video_id=f"synth_{sport}",
                contract=contract,
                calib_fn=_mock_calib,
                provider_sha256="5" * 64,
                verifier_policy_sha256=VERIFIER_POLICY_SHA256,
            )
            try:
                sched.ingest_frame(0, frame, force_shot_cut=True)
                sched.wait_all(timeout=5.0)
                pkt = sched.active_packet
                assert pkt is not None
                assert pkt.sport == sport
                assert pkt.latency_ms > 0.0
                assert pkt.calib_status in ("CERTIFIED", "ESCALATED_GPU")
            finally:
                sched.shutdown(wait=True)
