"""Layer 1: Four-Tier Fact-Bound Audio Cache (L1-L4) with In-Flight Promise Dedup.

CacheKey = SHA256(len_frame(EED, segment_scope, persona_id, canonical_text_sha256))
where segment_scope in {"full_match", "highlight_<sf>_<ef>", "chat_turn"}.

Tiers:
- L1: Frontend Map LRU + In-Flight Future/Promise Deduplication with EED-drift fencing.
- L2: Static Verified MP3 store (read-only precomputed verified audio bound to EED+scope).
- L3: Gateway in-memory LRU (bounded entry cap).
- L4: Persistent atomic disk WAV LRU (`mkstemp + write + fsync + os.replace`, disk byte cap,
      corrupt-file / ENOSPC graceful fallback).

Also implements comparison baselines:
- `C0-NoCache`
- `C1-TextOnlyLRU` (ignores EED -> exposes stale audio after calibration/graph updates!)
- `C2-UnscopedHash` (binds EED+text but ignores segment_scope -> exposes cross-scope leaks!)
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .eed import len_frame, sha256_hex


def make_audio_cache_key(
    eed: str,
    segment_scope: str,
    persona_id: str,
    canonical_text: str,
) -> str:
    text_sha = sha256_hex(canonical_text.strip().encode("utf-8"))
    return sha256_hex(
        len_frame(
            str(eed).strip(),
            str(segment_scope).strip(),
            str(persona_id).strip(),
            text_sha,
        )
    )


@dataclass(frozen=True)
class AudioLookupResult:
    audio_bytes: bytes
    hit_tier: str  # "L1" | "L1_INFLIGHT" | "L2" | "L3" | "L4" | "MISS_SYNTH"
    latency_ms: float
    served_eed: str
    served_scope: str
    cache_key: str
    fenced_stale_promise: bool = False


@dataclass
class _DiskEntry:
    path: Path
    size_bytes: int
    eed: str
    scope: str


class FourTierEEDAudioCache:
    """4-Tier EED+Scope bound audio cache with atomic disk writes and stale-promise fencing."""

    def __init__(
        self,
        disk_dir: str | Path,
        l1_max_entries: int = 64,
        l3_max_entries: int = 256,
        l4_max_bytes: int = 64 * 1024 * 1024,
        simulate_enospc: bool = False,
    ) -> None:
        self.disk_dir = Path(disk_dir)
        self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.l1_max_entries = int(l1_max_entries)
        self.l3_max_entries = int(l3_max_entries)
        self.l4_max_bytes = int(l4_max_bytes)
        self.simulate_enospc = bool(simulate_enospc)

        self._lock = threading.Lock()
        self._l1: OrderedDict[str, tuple[bytes, str, str]] = OrderedDict()
        self._l2_static: dict[str, tuple[bytes, str, str]] = {}
        self._l3: OrderedDict[str, tuple[bytes, str, str]] = OrderedDict()
        self._l4: OrderedDict[str, _DiskEntry] = OrderedDict()
        self._l4_total_bytes = 0
        self._inflight: dict[str, Future[tuple[bytes, str, str]]] = {}
        self._tls = threading.local()

        self.hits_by_tier: dict[str, int] = {
            "L1": 0,
            "L1_INFLIGHT": 0,
            "L2": 0,
            "L3": 0,
            "L4": 0,
            "MISS_SYNTH": 0,
        }
        self.corrupt_disk_recoveries = 0
        self.enospc_fallbacks = 0
        self.fenced_stale_promises = 0
        self.waiter_timeouts = 0

    def register_l2_static(
        self,
        eed: str,
        segment_scope: str,
        persona_id: str,
        canonical_text: str,
        mp3_bytes: bytes,
    ) -> str:
        key = make_audio_cache_key(eed, segment_scope, persona_id, canonical_text)
        with self._lock:
            self._l2_static[key] = (bytes(mp3_bytes), eed, segment_scope)
        return key

    def _put_l1_locked(self, key: str, audio: bytes, eed: str, scope: str) -> None:
        self._l1[key] = (audio, eed, scope)
        self._l1.move_to_end(key)
        while len(self._l1) > self.l1_max_entries:
            self._l1.popitem(last=False)

    def _put_l3_locked(self, key: str, audio: bytes, eed: str, scope: str) -> None:
        self._l3[key] = (audio, eed, scope)
        self._l3.move_to_end(key)
        while len(self._l3) > self.l3_max_entries:
            self._l3.popitem(last=False)

    def _write_l4_atomic(self, key: str, audio: bytes, eed: str, scope: str) -> None:
        if self.simulate_enospc:
            with self._lock:
                self.enospc_fallbacks += 1
            return
        # Frame with SHA-256 checksum header (32 bytes) so truncated/corrupt files are detected immediately
        checksum = hashlib.sha256(audio).digest()
        payload = checksum + audio
        target = self.disk_dir / f"{key}.wavbin"
        try:
            fd, tmp_name = tempfile.mkstemp(prefix=".tts_", suffix=".tmp", dir=str(self.disk_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, target)
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
        except OSError:
            with self._lock:
                self.enospc_fallbacks += 1
            return

        with self._lock:
            old = self._l4.pop(key, None)
            if old is not None:
                self._l4_total_bytes -= old.size_bytes
            self._l4[key] = _DiskEntry(path=target, size_bytes=len(payload), eed=eed, scope=scope)
            self._l4_total_bytes += len(payload)
            while self._l4_total_bytes > self.l4_max_bytes and self._l4:
                _, evicted = self._l4.popitem(last=False)
                self._l4_total_bytes -= evicted.size_bytes
                try:
                    evicted.path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _read_l4_verified(self, entry: _DiskEntry) -> Optional[bytes]:
        try:
            raw = entry.path.read_bytes()
        except OSError:
            return None
        if len(raw) < 32:
            return None
        expected_hash = raw[:32]
        body = raw[32:]
        if hashlib.sha256(body).digest() != expected_hash:
            return None
        return body

    def get_or_synthesize(
        self,
        *,
        eed: str,
        segment_scope: str,
        persona_id: str,
        canonical_text: str,
        synth_fn: Callable[[str], bytes],
        current_eed_fn: Optional[Callable[[], str]] = None,
        wait_timeout_sec: float = 5.0,
    ) -> AudioLookupResult:
        """Fetch audio bound strictly to (EED, segment_scope, persona, text) across L1-L4.

        Fences EVERY tier (L1/L2/L3/L4/L1_INFLIGHT/MISS_SYNTH) against `current_eed_fn`
        atomically before returning or publishing, with bounded waiter timeout & recursion guard.
        """
        t0 = time.perf_counter()
        key = make_audio_cache_key(eed, segment_scope, persona_id, canonical_text)

        def _is_eed_stale() -> bool:
            return current_eed_fn is not None and current_eed_fn() != eed

        def _fenced_result(tier: str) -> AudioLookupResult:
            return AudioLookupResult(
                audio_bytes=b"",
                hit_tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                served_eed=eed,
                served_scope=segment_scope,
                cache_key=key,
                fenced_stale_promise=True,
            )

        is_owner = False
        fut: Optional[Future[tuple[bytes, str, str]]] = None

        with self._lock:
            if _is_eed_stale():
                self.fenced_stale_promises += 1
                return _fenced_result("L1")
            if key in self._l1:
                audio, s_eed, s_scope = self._l1[key]
                self._l1.move_to_end(key)
                self.hits_by_tier["L1"] += 1
                return AudioLookupResult(
                    audio_bytes=audio,
                    hit_tier="L1",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    served_eed=s_eed,
                    served_scope=s_scope,
                    cache_key=key,
                )
            if key in self._l2_static:
                audio, s_eed, s_scope = self._l2_static[key]
                self._put_l1_locked(key, audio, s_eed, s_scope)
                self.hits_by_tier["L2"] += 1
                return AudioLookupResult(
                    audio_bytes=audio,
                    hit_tier="L2",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    served_eed=s_eed,
                    served_scope=s_scope,
                    cache_key=key,
                )
            if key in self._l3:
                audio, s_eed, s_scope = self._l3[key]
                self._l3.move_to_end(key)
                self._put_l1_locked(key, audio, s_eed, s_scope)
                self.hits_by_tier["L3"] += 1
                return AudioLookupResult(
                    audio_bytes=audio,
                    hit_tier="L3",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    served_eed=s_eed,
                    served_scope=s_scope,
                    cache_key=key,
                )
            l4_entry = self._l4.get(key)

        if l4_entry is not None:
            body = self._read_l4_verified(l4_entry)
            if body is not None:
                with self._lock:
                    if _is_eed_stale():
                        self.fenced_stale_promises += 1
                        return _fenced_result("L4")
                    self._l4.move_to_end(key)
                    self._put_l3_locked(key, body, l4_entry.eed, l4_entry.scope)
                    self._put_l1_locked(key, body, l4_entry.eed, l4_entry.scope)
                    self.hits_by_tier["L4"] += 1
                return AudioLookupResult(
                    audio_bytes=body,
                    hit_tier="L4",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    served_eed=l4_entry.eed,
                    served_scope=l4_entry.scope,
                    cache_key=key,
                )
            with self._lock:
                self.corrupt_disk_recoveries += 1
                ev = self._l4.pop(key, None)
                if ev is not None:
                    self._l4_total_bytes -= ev.size_bytes
                    ev.path.unlink(missing_ok=True)

        # Re-entrancy guard (prevents recursive same-key self-deadlock, M15 fix)
        active_keys: set[str] = getattr(self._tls, "active_keys", set())
        if key in active_keys:
            raise RuntimeError(f"Recursive audio cache synthesis detected for key={key[:12]}")

        # In-flight Promise / Future deduplication
        with self._lock:
            if _is_eed_stale():
                self.fenced_stale_promises += 1
                return _fenced_result("MISS_SYNTH")
            existing_fut = self._inflight.get(key)
            if existing_fut is not None:
                fut = existing_fut
                is_owner = False
            else:
                fut = Future()
                self._inflight[key] = fut
                is_owner = True

        if is_owner:
            active_keys.add(key)
            self._tls.active_keys = active_keys
            try:
                audio = synth_fn(canonical_text)
                # Fast pre-disk EED check to avoid unnecessary disk write if already stale
                with self._lock:
                    if _is_eed_stale():
                        self.fenced_stale_promises += 1
                        fut.set_result((b"", eed, segment_scope))
                        return _fenced_result("MISS_SYNTH")
                # Perform atomic L4 disk persistence outside the lock
                self._write_l4_atomic(key, audio, eed, segment_scope)
                # Re-verify current EED atomically AFTER L4 disk write and BEFORE publishing L1/L3,
                # resolving the in-flight future, or returning audio bytes (post-write EED drift fencing fix).
                with self._lock:
                    if _is_eed_stale():
                        self._l1.pop(key, None)
                        self._l3.pop(key, None)
                        evicted_l4 = self._l4.pop(key, None)
                        if evicted_l4 is not None:
                            self._l4_total_bytes = max(0, self._l4_total_bytes - evicted_l4.size_bytes)
                            try:
                                evicted_l4.path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        else:
                            try:
                                (self.disk_dir / f"{key}.wavbin").unlink(missing_ok=True)
                            except OSError:
                                pass
                        self.fenced_stale_promises += 1
                        fut.set_result((b"", eed, segment_scope))
                        return _fenced_result("MISS_SYNTH")
                    self._put_l3_locked(key, audio, eed, segment_scope)
                    self._put_l1_locked(key, audio, eed, segment_scope)
                    self.hits_by_tier["MISS_SYNTH"] += 1
                    fut.set_result((audio, eed, segment_scope))
                return AudioLookupResult(
                    audio_bytes=audio,
                    hit_tier="MISS_SYNTH",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    served_eed=eed,
                    served_scope=segment_scope,
                    cache_key=key,
                )
            except Exception as exc:
                if not fut.done():
                    fut.set_exception(exc)
                raise
            finally:
                active_keys.discard(key)
                with self._lock:
                    self._inflight.pop(key, None)
        else:
            try:
                audio, s_eed, s_scope = fut.result(timeout=wait_timeout_sec)
            except TimeoutError:
                with self._lock:
                    self.waiter_timeouts += 1
                return _fenced_result("L1_INFLIGHT")
            with self._lock:
                if _is_eed_stale() or not audio:
                    self.fenced_stale_promises += 1
                    return _fenced_result("L1_INFLIGHT")
                self.hits_by_tier["L1_INFLIGHT"] += 1
            return AudioLookupResult(
                audio_bytes=audio,
                hit_tier="L1_INFLIGHT",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                served_eed=s_eed,
                served_scope=s_scope,
                cache_key=key,
            )

    def clear_memory_tiers(self) -> None:
        """Simulate gateway/frontend restart keeping persistent L4 disk intact."""
        with self._lock:
            self._l1.clear()
            self._l3.clear()


# ---------------------------------------------------------------------------
# Comparison Cache Baselines (C0-NoCache, C1-TextOnlyLRU, C2-UnscopedHash)
# ---------------------------------------------------------------------------
class BaselineAudioCache:
    """Implements C0-NoCache, C1-TextOnlyLRU, and C2-UnscopedHash for fair Axis-2 comparison."""

    def __init__(self, mode: str, max_entries: int = 256) -> None:
        if mode not in ("C0-NoCache", "C1-TextOnlyLRU", "C2-UnscopedHash"):
            raise ValueError(f"Unknown baseline cache mode: {mode}")
        self.mode = mode
        self.max_entries = int(max_entries)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[bytes, str, str]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _make_key(self, eed: str, segment_scope: str, persona_id: str, canonical_text: str) -> str:
        t_sha = sha256_hex(canonical_text.strip().encode("utf-8"))
        if self.mode == "C1-TextOnlyLRU":
            # Ignores EED and segment_scope!
            return sha256_hex(len_frame(persona_id, t_sha))
        if self.mode == "C2-UnscopedHash":
            # Binds EED + persona + text, but omits segment_scope!
            return sha256_hex(len_frame(eed, persona_id, t_sha))
        return sha256_hex(len_frame(eed, segment_scope, persona_id, t_sha))

    def get_or_synthesize(
        self,
        *,
        eed: str,
        segment_scope: str,
        persona_id: str,
        canonical_text: str,
        synth_fn: Callable[[str], bytes],
    ) -> AudioLookupResult:
        t0 = time.perf_counter()
        key = self._make_key(eed, segment_scope, persona_id, canonical_text)
        if self.mode == "C0-NoCache":
            audio = synth_fn(canonical_text)
            with self._lock:
                self.misses += 1
            return AudioLookupResult(
                audio_bytes=audio,
                hit_tier="MISS_SYNTH",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                served_eed=eed,
                served_scope=segment_scope,
                cache_key=key,
            )

        with self._lock:
            if key in self._store:
                audio, s_eed, s_scope = self._store[key]
                self._store.move_to_end(key)
                self.hits += 1
                return AudioLookupResult(
                    audio_bytes=audio,
                    hit_tier="L3",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    served_eed=s_eed,
                    served_scope=s_scope,
                    cache_key=key,
                )

        audio = synth_fn(canonical_text)
        with self._lock:
            self.misses += 1
            self._store[key] = (audio, eed, segment_scope)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        return AudioLookupResult(
            audio_bytes=audio,
            hit_tier="MISS_SYNTH",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            served_eed=eed,
            served_scope=segment_scope,
            cache_key=key,
        )
