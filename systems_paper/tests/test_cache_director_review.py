"""M0 Unit & Invariant Tests: 4-Tier EED Audio Cache, Director Gate, & Crash-Safe ReviewStore."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from epistemic_commit.audio_cache import BaselineAudioCache, FourTierEEDAudioCache, make_audio_cache_key
from epistemic_commit.director_gate import EpochDirectorVoiceGate, NaiveFIFODirector, WatchdogConfig
from epistemic_commit.review_store import EpistemicReviewStore, ReviewConflictError


def test_four_tier_audio_cache_isolation_dedup_corruption_and_enospc(tmp_path: Path) -> None:
    cache = FourTierEEDAudioCache(disk_dir=tmp_path / "l4", l1_max_entries=16, l3_max_entries=32)
    synth_calls = [0]

    def slow_synth(text: str) -> bytes:
        synth_calls[0] += 1
        time.sleep(0.03)
        return f"WAV:{text}:{synth_calls[0]}".encode("utf-8")

    eed1 = "a" * 64
    eed2 = "b" * 64

    # 1. Concurrent in-flight Promise deduplication (10 threads -> only 1 synth call!)
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [
            ex.submit(
                cache.get_or_synthesize,
                eed=eed1,
                segment_scope="full_match",
                persona_id="analyst",
                canonical_text="马龙反手拉球49.94 km/h",
                synth_fn=slow_synth,
            )
            for _ in range(10)
        ]
        results = [f.result() for f in futs]
    assert synth_calls[0] == 1
    assert all(r.served_eed == eed1 and r.served_scope == "full_match" for r in results)

    # 2. L1 hit on repeat
    r_l1 = cache.get_or_synthesize(
        eed=eed1, segment_scope="full_match", persona_id="analyst",
        canonical_text="马龙反手拉球49.94 km/h", synth_fn=slow_synth,
    )
    assert r_l1.hit_tier == "L1"
    assert r_l1.latency_ms < 25.0

    # 3. Cross-scope isolation: highlight_10_50 MUST NOT hit full_match audio!
    r_hl = cache.get_or_synthesize(
        eed=eed1, segment_scope="highlight_10_50", persona_id="analyst",
        canonical_text="马龙反手拉球49.94 km/h", synth_fn=slow_synth,
    )
    assert r_hl.hit_tier == "MISS_SYNTH"
    assert r_hl.served_scope == "highlight_10_50"
    assert synth_calls[0] == 2

    # 4. EED mutation invalidates stale audio cleanly (unlike C1-TextOnlyLRU!)
    r_new = cache.get_or_synthesize(
        eed=eed2, segment_scope="full_match", persona_id="analyst",
        canonical_text="马龙反手拉球49.94 km/h", synth_fn=slow_synth,
    )
    assert r_new.hit_tier == "MISS_SYNTH"
    assert r_new.served_eed == eed2

    # 5. Restart memory tiers -> L4 disk hit; corrupt L4 file -> automatic clean recovery
    cache.clear_memory_tiers()
    r_l4 = cache.get_or_synthesize(
        eed=eed2, segment_scope="full_match", persona_id="analyst",
        canonical_text="马龙反手拉球49.94 km/h", synth_fn=slow_synth,
    )
    assert r_l4.hit_tier == "L4"

    cache.clear_memory_tiers()
    key2 = make_audio_cache_key(eed2, "full_match", "analyst", "马龙反手拉球49.94 km/h")
    (tmp_path / "l4" / f"{key2}.wavbin").write_bytes(b"CORRUPTED_GARBAGE")
    r_rec = cache.get_or_synthesize(
        eed=eed2, segment_scope="full_match", persona_id="analyst",
        canonical_text="马龙反手拉球49.94 km/h", synth_fn=slow_synth,
    )
    assert r_rec.hit_tier == "MISS_SYNTH"
    assert cache.corrupt_disk_recoveries == 1

    # 6. Delayed in-flight promise EED drift fencing
    cur_eed = [eed1]

    def drifting_synth(text: str) -> bytes:
        time.sleep(0.02)
        cur_eed[0] = eed2  # EED mutates while TTS is synthesizing!
        return b"STALE_AUDIO"

    r_fenced = cache.get_or_synthesize(
        eed=eed1, segment_scope="chat_turn", persona_id="analyst",
        canonical_text="新问题测试", synth_fn=drifting_synth,
        current_eed_fn=lambda: cur_eed[0],
    )
    assert r_fenced.fenced_stale_promise is True
    assert r_fenced.audio_bytes == b""

    # 7. ENOSPC graceful fallback
    cache_full = FourTierEEDAudioCache(disk_dir=tmp_path / "l4_full", simulate_enospc=True)
    r_enospc = cache_full.get_or_synthesize(
        eed=eed1, segment_scope="chat_turn", persona_id="analyst",
        canonical_text="磁盘满测试", synth_fn=lambda t: b"OK_WAV",
    )
    assert r_enospc.audio_bytes == b"OK_WAV"
    assert cache_full.enospc_fallbacks == 1


def test_p1_1_audio_cache_l4_write_eed_drift_fences_stale_owner_and_waiter(tmp_path: Path) -> None:
    """Post-write drift injection: EED mutating right after _write_l4_atomic MUST fence stale bytes."""
    eed1 = "a" * 64
    eed2 = "b" * 64
    cur_eed = [eed1]
    l4_entered = threading.Event()
    waiter_started = threading.Event()

    class L4DriftAudioCache(FourTierEEDAudioCache):
        def _write_l4_atomic(self, key: str, audio: bytes, eed: str, scope: str) -> None:
            l4_entered.set()
            waiter_started.wait(timeout=1.0)
            super()._write_l4_atomic(key, audio, eed, scope)
            # Inject EED drift right after L4 atomic write completes!
            cur_eed[0] = eed2

    cache = L4DriftAudioCache(disk_dir=tmp_path / "l4_drift")

    owner_box: list = []
    waiter_box: list = []

    def _run_owner() -> None:
        owner_box.append(
            cache.get_or_synthesize(
                eed=eed1,
                segment_scope="full_match",
                persona_id="analyst",
                canonical_text="L4写盘期间EED漂移测试",
                synth_fn=lambda _t: b"WAV_STALE",
                current_eed_fn=lambda: cur_eed[0],
            )
        )

    def _run_waiter() -> None:
        l4_entered.wait(timeout=2.0)
        waiter_started.set()
        waiter_box.append(
            cache.get_or_synthesize(
                eed=eed1,
                segment_scope="full_match",
                persona_id="analyst",
                canonical_text="L4写盘期间EED漂移测试",
                synth_fn=lambda _t: b"WAV_NEVER_CALLED",
                current_eed_fn=lambda: cur_eed[0],
            )
        )

    t_own = threading.Thread(target=_run_owner)
    t_wait = threading.Thread(target=_run_waiter)
    t_own.start()
    t_wait.start()
    t_own.join(timeout=5.0)
    t_wait.join(timeout=5.0)

    assert len(owner_box) == 1 and len(waiter_box) == 1
    r_own = owner_box[0]
    r_wait = waiter_box[0]
    assert cur_eed[0] == eed2
    assert r_own.fenced_stale_promise is True
    assert r_own.audio_bytes == b""
    assert r_wait.fenced_stale_promise is True
    assert r_wait.audio_bytes == b""
    assert cache.hits_by_tier["MISS_SYNTH"] == 0
    assert cache.fenced_stale_promises >= 2
    # Invariant P2-2: stale L4 index entry AND on-disk WAV file MUST both be evicted on drift!
    key = r_own.cache_key
    l4_still_indexed = key in cache._l4
    assert l4_still_indexed is False
    assert not (tmp_path / "l4_drift" / f"{key}.wavbin").exists()
    assert cache._l4_total_bytes == 0


def test_director_epoch_gate_zero_stale_zero_overlap_and_watchdog_escape() -> None:
    gate = EpochDirectorVoiceGate(WatchdogConfig(max_tts_synth_wait_ms=25_000.0))
    tok1 = gate.activate_clip("clip_1", "eed_1", "analyst")
    tok2 = gate.activate_clip("clip_2", "eed_2", "analyst")

    # Stale token from clip_1 arrives late -> MUST BE FENCED
    assert gate.try_begin_playback(tok1) is False
    assert gate.fenced_stale_audio_count == 1

    # Valid token begins playback; duplicate overlap attempt prevented
    assert gate.try_begin_playback(tok2) is True
    assert gate.try_begin_playback(tok2) is False
    assert gate.overlap_prevented_count == 1

    # Mid-clip EED mutation fences playback immediately
    tok3 = gate.notify_eed_mutation("eed_3")
    assert gate.finish_playback(tok2) is False

    # Watchdog prevents deadlock under stalled TTS
    tok4 = gate.activate_clip("clip_3", "eed_4", "analyst")
    dec_wait = gate.evaluate_advance(
        video_completed_pass=True, voice_enabled=True, commentary_ready=True,
        commentary_error=False, has_commentary_text=True,
        waiting_since_end_ms=5000.0, voice_phase_elapsed_ms=10_000.0, token=tok4,
    )
    assert dec_wait.action == "hold_for_voice"
    dec_escape = gate.evaluate_advance(
        video_completed_pass=True, voice_enabled=True, commentary_ready=True,
        commentary_error=False, has_commentary_text=True,
        waiting_since_end_ms=5000.0, voice_phase_elapsed_ms=26_000.0, token=tok4,
    )
    assert dec_escape.action == "schedule_advance"
    assert dec_escape.watchdog_triggered is True


@pytest.mark.parametrize("backend", ["atomic_json", "sqlite_wal"])
def test_review_store_toctou_50_thread_race(tmp_path: Path, backend: str) -> None:
    store_path = tmp_path / ("review.json" if backend == "atomic_json" else "review.sqlite3")
    store = EpistemicReviewStore(store_path, backend=backend)

    eed_v1 = "a" * 64
    eed_v2 = "b" * 64
    st = store.mark_reviewed("v000001", 0, 125, "analyst", eed_v1, reviewer="op1")
    rat = st["reviewed_at"]

    # Launch 50 concurrent threads: 1 thread mutates EED / revokes while 49 attempt export
    cur_eed = [eed_v1]
    lock = threading.Lock()
    violations = [0]
    exported_ok = [0]
    conflicts = [0]

    def worker(idx: int) -> None:
        if idx == 25:
            with lock:
                cur_eed[0] = eed_v2
            store.revoke_to_draft("v000001", 0, 125, "analyst", eed_v2, reason="graph_updated")
            return
        try:
            with lock:
                snap_eed = cur_eed[0]
            res = store.verify_and_mark_exported(
                "v000001", 0, 125, "analyst",
                current_eed=snap_eed,
                expected_eed=eed_v1,
                expected_reviewed_at=rat,
            )
            # An export MUST NEVER succeed with drifted EED
            if res["eed"] != eed_v1:
                violations[0] += 1
            exported_ok[0] += 1
        except ReviewConflictError:
            conflicts[0] += 1

    with ThreadPoolExecutor(max_workers=50) as ex:
        list(ex.map(worker, range(50)))

    assert violations[0] == 0
    assert exported_ok[0] + conflicts[0] == 49
    # Reload from disk MUST stay valid and consistent (zero corruption)
    rec_ms = store.reload()
    assert rec_ms < 100.0
    final_st = store.get_state("v000001", 0, 125, "analyst", eed_v2)
    assert final_st["status"] == "draft"
    assert final_st["stale_invalidated"] is True


@pytest.mark.parametrize("backend", ["atomic_json", "sqlite_wal"])
@pytest.mark.parametrize("fs_kind", ["ext4", "tmpfs"])
def test_review_store_real_sigkill_crash_recovery(tmp_path: Path, backend: str, fs_kind: str) -> None:
    """Real subprocess SIGKILL at 4 write points on both ext4 and tmpfs (/dev/shm)."""
    if fs_kind == "tmpfs" and Path("/dev/shm").is_dir():
        base_dir = Path("/dev/shm") / f"epistemic_sigkill_test_{os.getpid()}_{backend}"
        base_dir.mkdir(parents=True, exist_ok=True)
    else:
        base_dir = tmp_path / f"{fs_kind}_{backend}"
        base_dir.mkdir(parents=True, exist_ok=True)

    store_path = base_dir / ("state.json" if backend == "atomic_json" else "state.sqlite3")
    try:
        # Commit an initial reviewed seal (v1) cleanly
        store = EpistemicReviewStore(store_path, backend=backend)
        eed1 = "1" * 64
        eed2 = "2" * 64
        store.mark_reviewed("v000001", 0, 125, "analyst", eed1, reviewer="op_init")

        # Kill child process mid-write at all 4 crash points while writing v2
        for stage in ("pre_write", "mid_write", "post_fsync_pre_replace", "post_replace_pre_dir_fsync"):
            code = (
                f"import os, signal, sys; sys.path.insert(0, {str(SRC_DIR)!r}); "
                f"from epistemic_commit.review_store import EpistemicReviewStore; "
                f"hook = lambda st: os.kill(os.getpid(), signal.SIGKILL) if st == {stage!r} else None; "
                f"s = EpistemicReviewStore({str(store_path)!r}, backend={backend!r}, crash_hook=hook); "
                f"s.mark_reviewed('v000001', 0, 125, 'analyst', {eed2!r}, reviewer='op_new')"
            )
            proc = subprocess.run([sys.executable, "-c", code], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            assert proc.returncode == -signal.SIGKILL

            # Recover in fresh process instance: MUST be either intact v1 OR intact v2 (ZERO torn writes!)
            recovered = EpistemicReviewStore(store_path, backend=backend)
            assert recovered.last_recovery_ms < 100.0
            rec = recovered._records.get("v000001::0::125::analyst")
            assert rec is not None
            assert rec["eed"] in (eed1, eed2)
            assert rec["status"] == "reviewed"
    finally:
        if fs_kind == "tmpfs" and base_dir.exists():
            for f in base_dir.glob("*"):
                f.unlink(missing_ok=True)
            base_dir.rmdir()
