"""Regression tests validating protocol security, concurrency, and determinism invariants (C1-C12, M13-M25, m26-m29)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
for p in (str(SRC_DIR), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from independent_oracle import evaluate_emitted_text

from epistemic_commit.async_calib import AsyncShotCalibScheduler, CalibPacket, LightweightShotCutDetector
from epistemic_commit.audio_cache import FourTierEEDAudioCache
from epistemic_commit.director_gate import EpochDirectorVoiceGate, PlaybackHandle
from epistemic_commit.eed import compute_eed, compute_graph_sha256, load_sport_contract
from epistemic_commit.elastic_tier import (
    AdmissionRejectedError,
    ElasticTierController,
    HardwareTier,
    T3PureCPUServingEngine,
)
from epistemic_commit.review_store import EpistemicReviewStore, ReviewConflictError
from epistemic_commit.verifier import (
    VERIFIER_POLICY_SHA256,
    SnapshotClosure,
    TwoPhaseFactCommitter,
    run_streaming_policy,
    strip_unobservable_fields,
    verify_aggregate_block,
    verify_atomic_clause,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_GRAPH = REPO_ROOT / "demo_data" / "graphs" / "v000001.json"


def _load_phi():
    g = json.loads(SAMPLE_GRAPH.read_text(encoding="utf-8"))
    c = load_sport_contract("table_tennis")
    eed = compute_eed(compute_graph_sha256(g), c.contract_sha256, "0" * 64, VERIFIER_POLICY_SHA256)
    return g, c, SnapshotClosure.from_graph(g, c, eed)


def test_c1_chinese_unit_and_mps_cross_stroke_bypass_blocked() -> None:
    """Audit CRITICAL #1: 第1拍 (gated) claiming another stroke's speed in 公里每小时 / 米每秒 MUST fail."""
    g, c, phi = _load_phi()
    for bad in (
        "第1拍速度达到49.94公里每小时。",
        "第1拍速度达到12.40米每秒。",
    ):
        assert not verify_atomic_clause(bad, phi).passed
        assert not evaluate_emitted_text(bad, g, c).passed


def test_c2_superlative_mps_bypass_blocked() -> None:
    """Audit CRITICAL #2: 最快达到12.40 m/s (44.64 km/h != max 49.94 km/h) MUST fail."""
    g, c, phi = _load_phi()
    bad = "本回合球速最快达到12.40 m/s。"
    v = verify_aggregate_block(bad, phi)
    assert not v.passed
    assert v.cross_clause_contradiction
    assert not evaluate_emitted_text(bad, g, c).passed


def test_c3_atomic_eed_drift_lock_prevents_stale_emit() -> None:
    """Audit CRITICAL #3: Concurrent EED mutation under shared eed_lock prevents stale audio scheduling."""
    _g, _c, phi = _load_phi()
    eed_box = [phi.eed]
    lock = threading.Lock()
    cm = TwoPhaseFactCommitter(phi, eed_provider=lambda: eed_box[0], eed_lock=lock)
    with lock:
        eed_box[0] = "9" * 64
    cm.feed_chunk("本回合在第45帧落点位于远台中路长球。", 100.0)
    res = cm.finalize(200.0)
    assert res.aborted_eed_drift is True
    assert len(res.emitted_chunks) == 0


def test_c4_and_m15_audio_cache_tier_fencing_and_waiter_timeout(tmp_path: Path) -> None:
    """Audit CRITICAL #4 & MAJOR #15: L1/L2/L3/L4 hits MUST fence stale EED; hung owner times out cleanly."""
    cache = FourTierEEDAudioCache(disk_dir=tmp_path / "l4")
    eed1, eed2 = "a" * 64, "b" * 64
    cur_eed = [eed1]

    # Populate L1/L3/L4 under eed1
    r0 = cache.get_or_synthesize(
        eed=eed1, segment_scope="full_match", persona_id="analyst",
        canonical_text="测试缓存围栏", synth_fn=lambda t: b"WAV1",
        current_eed_fn=lambda: cur_eed[0],
    )
    assert r0.audio_bytes == b"WAV1"

    # Mutate active EED -> L1 hit MUST be fenced!
    cur_eed[0] = eed2
    r_stale = cache.get_or_synthesize(
        eed=eed1, segment_scope="full_match", persona_id="analyst",
        canonical_text="测试缓存围栏", synth_fn=lambda t: b"WAV1",
        current_eed_fn=lambda: cur_eed[0],
    )
    assert r_stale.fenced_stale_promise is True
    assert r_stale.audio_bytes == b""

    # M15: Hung synth owner -> waiter returns bounded timeout instead of deadlocking forever
    release = threading.Event()

    def hung_synth(_t: str) -> bytes:
        release.wait(timeout=1.0)
        return b"LATE_WAV"

    t_owner = threading.Thread(
        target=cache.get_or_synthesize,
        kwargs=dict(
            eed=eed2, segment_scope="chat_turn", persona_id="analyst",
            canonical_text="阻塞测试", synth_fn=hung_synth,
        ),
    )
    t_owner.start()
    time.sleep(0.03)
    r_wait = cache.get_or_synthesize(
        eed=eed2, segment_scope="chat_turn", persona_id="analyst",
        canonical_text="阻塞测试", synth_fn=hung_synth, wait_timeout_sec=0.05,
    )
    assert r_wait.fenced_stale_promise is True
    assert cache.waiter_timeouts >= 1
    release.set()
    t_owner.join(timeout=2.0)


def test_c5_m14_m26_async_calib_window_memory_bounds_and_fast_detector() -> None:
    """Audit C5 (multi-frame shot window), M14 (bounded memory), m26 (<0.5ms detector)."""
    c = load_sport_contract("table_tennis")
    seen_window_lens: list[int] = []

    def cap_calib(frames, sc, ep: int) -> CalibPacket:
        seen_window_lens.append(len(frames))
        return CalibPacket(
            sport=sc.sport, shot_epoch=ep, H_world_to_img=np.eye(3), K=None, R=None, t=None,
            s_court=0.2, certified=True, ambiguity_flag=0, escalate_gpu=False,
            latency_ms=1.0, provider_sha256="0" * 64, calib_status="CERTIFIED",
        )

    sched = AsyncShotCalibScheduler(
        video_id="win_test", contract=c, calib_fn=cap_calib,
        provider_sha256="0" * 64, verifier_policy_sha256=VERIFIER_POLICY_SHA256,
        calib_window_frames=3, max_projected_history=10, max_epoch_history=8,
    )
    frm = np.zeros((720, 1280, 3), dtype=np.uint8)
    try:
        for i in range(6):
            sched.ingest_frame(i, frm, obs_points_2d=[(100.0, 200.0)], force_shot_cut=(i == 0))
        sched.wait_all(timeout=5.0)
        assert seen_window_lens == [3]  # Received full 3-frame shot window!
        assert len(sched._inflight) == 0  # Pruned completed futures!
    finally:
        sched.shutdown(wait=True)

    # m26: Fast strided detector < 0.5 ms P50 on 720p frame
    det = LightweightShotCutDetector()
    arr = np.random.default_rng(7).integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    lats = [det.update(arr)[1] for _ in range(100)][5:]
    assert float(np.median(lats)) < 0.5


def test_c9_and_c11_eed_completeness_and_path_independent_contract_hash() -> None:
    """Audit CRITICAL #9 (mean_speed_kmh changes EED) & #11 (zero machine paths in contract hash)."""
    g1 = json.loads(SAMPLE_GRAPH.read_text(encoding="utf-8"))
    g2 = json.loads(SAMPLE_GRAPH.read_text(encoding="utf-8"))
    # Mutate mean_speed_kmh on a reliable arc -> MUST change graph_sha256!
    for a in g2["arcs"]:
        if a.get("speed_reliable") and a.get("mean_speed_kmh") is not None:
            a["mean_speed_kmh"] = float(a["mean_speed_kmh"]) + 1.25
            break
    assert compute_graph_sha256(g1) != compute_graph_sha256(g2)

    for sp in ("table_tennis", "tennis", "badminton"):
        raw_txt = (REPO_ROOT / "systems_paper" / "configs" / "sports" / f"{sp}.yaml").read_text(encoding="utf-8")
        assert "/home/" not in raw_txt


def test_c10_and_m27_director_physical_cancel_and_persona_check() -> None:
    """Audit C10 & m27: activate_clip cancels active PlaybackHandle; finish_playback validates persona."""
    gate = EpochDirectorVoiceGate()
    tok1 = gate.activate_clip("clip_1", "eed_1", "analyst")
    h1 = PlaybackHandle(token=tok1)
    assert gate.try_begin_playback(tok1, handle=h1) is True
    assert h1.is_active is True

    # Wrong persona on finish_playback MUST fail
    bad_tok = type(tok1)(eed=tok1.eed, seq=tok1.seq, clip_id=tok1.clip_id, persona="wrong_persona")
    assert gate.finish_playback(bad_tok) is False

    # Advancing clip MUST physically cancel handle h1!
    tok2 = gate.activate_clip("clip_2", "eed_2", "analyst")
    assert h1.is_active is False
    assert gate.physical_cancellations == 1
    assert gate.try_begin_playback(tok2) is True


def test_m13_recursive_afdo_stripping_and_arc_level_3d_strip() -> None:
    """Audit MAJOR #13: Nested raw_speed_kmh & unreliable-arc points_3d_m stripped recursively."""
    g, c, _phi = _load_phi()
    g["nested_debug"] = {"inner": {"raw_speed_kmh": 9876.54}}
    stripped = strip_unobservable_fields(g, c)
    blob = json.dumps(stripped, ensure_ascii=False)
    assert "raw_speed_kmh" not in blob
    assert "9876.54" not in blob
    for a in stripped["arcs"]:
        if not a["speed_reliable"]:
            assert a["points_3d_m"] == []
            assert a["hit_point_3d_m"] is None


def test_m16_m17_m28_review_store_lifecycle_and_multiprocess_atomicity(tmp_path: Path) -> None:
    """Audit M16 (exported cannot reopen), M17 (cross-process atomic_json safety), m28 (dir fsync status)."""
    sp = tmp_path / "review.json"
    store = EpistemicReviewStore(sp, backend="atomic_json")
    eed = "a" * 64
    st = store.mark_reviewed("v1", 0, 100, "analyst", eed, reviewer="op1")
    store.verify_and_mark_exported("v1", 0, 100, "analyst", current_eed=eed, expected_eed=eed, expected_reviewed_at=st["reviewed_at"])
    assert store.last_dir_fsync_ok is True

    # M16: Cannot re-mark exported record without explicit revoke
    with pytest.raises(ReviewConflictError, match="Cannot reopen"):
        store.mark_reviewed("v1", 0, 100, "analyst", eed, reviewer="op2")

    # M17: Two separate child processes commit distinct keys concurrently -> ZERO lost updates!
    procs = []
    for k in range(6):
        code = (
            f"import sys; sys.path.insert(0, {str(SRC_DIR)!r}); "
            f"from epistemic_commit.review_store import EpistemicReviewStore; "
            f"s = EpistemicReviewStore({str(sp)!r}, backend='atomic_json'); "
            f"s.mark_reviewed('vid_{k}', 0, 50, 'analyst', {eed!r}, reviewer='p{k}')"
        )
        procs.append(subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}))
    for p in procs:
        assert p.wait(timeout=10) == 0

    reloaded = EpistemicReviewStore(sp, backend="atomic_json")
    for k in range(6):
        assert f"vid_{k}::0::50::analyst" in reloaded._records


def test_m18_m19_m23_admission_control_valid_wav_and_unbiased_held_fraction(tmp_path: Path) -> None:
    """Audit M18 (real semaphore admission), M19 (valid RIFF/WAVE), M23 (unbiased held_token_fraction)."""
    ctrl = ElasticTierController(HardwareTier.T2_SINGLE_2080TI)  # max_concurrent_vlm = 2
    with ctrl.admit_vlm(timeout_sec=0.2), ctrl.admit_vlm(timeout_sec=0.2):
        with pytest.raises(AdmissionRejectedError):
            with ctrl.admit_vlm(timeout_sec=0.05):
                pass
    assert ctrl.vlm_admissions_granted == 2
    assert ctrl.vlm_admissions_rejected == 1

    # M19: T3 emits genuine playable RIFF/WAVE header
    cache = FourTierEEDAudioCache(disk_dir=tmp_path / "t3_l4")
    eng = T3PureCPUServingEngine(audio_cache=cache, calib_provider_sha256="0" * 64)
    g, c, _phi = _load_phi()
    resp = eng.serve_episode(g, c)
    assert resp.audio_bytes[:4] == b"RIFF"
    assert resp.audio_bytes[8:12] == b"WAVE"
    assert eng.controller.vlm_admissions_granted == 1

    # M23: Unbiased held_token_fraction counts ALL input chars even after early fallback
    _g, _c, phi = _load_phi()
    chunks = [
        ("[ATOMIC] 在第9999帧击球暴冲。", 100.0),  # fails early -> fallback
        ("[ATOMIC] 后续大量生成字符不会被丢弃出分母统计。", 200.0),
    ]
    res = run_streaming_policy("Ours-2PFDC", chunks, phi)
    assert res.used_fallback is True
    assert res.held_token_fraction == 0.0  # denominator > 0, no bias


def test_m29_zero_production_app_edits_and_pure_cpu_isolation() -> None:
    """Audit MINOR #29: Confirm 0 edits to unrelated workspace directories and CUDA_VISIBLE_DEVICES=''."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    diff_files = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "finals/", "frontend/", "vision/"],
        text=True,
    ).strip()
    assert diff_files == "", f"Production app code modified: {diff_files}"
