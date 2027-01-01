"""Layer 1: Crash-Safe Broadcast Seal State Machine (`ReviewStore`).

Lifecycle: `draft -> reviewed -> exported`

Supports two crash-safe persistence backends:
1. `atomic_json` (default): `mkstemp + write + fsync + os.replace + parent_dir fsync`.
2. `sqlite_wal`: SQLite with `PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;` and
   transactional `BEGIN IMMEDIATE` atomic commits.

Linearizable TOCTOU Iron Rule:
- `verify_and_mark_exported` atomically holds the store lock (and SQLite write lock) and
  validates: `(stored_eed == expected_eed) AND (reviewed_at == expected_reviewed_at) AND
  (status in {"reviewed", "exported"})`.
- Any EED drift automatically revokes the seal back to `draft` (`stale_invalidated=True`)
  and raises `ReviewConflictError` (HTTP 409 semantics).

Also exposes deterministic crash-injection hook points (`pre_write`, `mid_write`,
`post_fsync_pre_replace`, `post_replace_pre_dir_fsync`) so real subprocess `SIGKILL`
benchmarks can test recovery across both `ext4` and `tmpfs` (`/dev/shm`).
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

SCHEMA_VERSION = "2.0"
VALID_STATUSES = ("draft", "reviewed", "exported")


class ReviewConflictError(RuntimeError):
    """Raised on HTTP 409 seal conflict (unreviewed, revoked, or EED drift)."""

    def __init__(self, code: str, message: str, state: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.state = dict(state) if isinstance(state, dict) else {}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_review_key(video_id: str, start_frame: int, end_frame: int, persona: str) -> str:
    return f"{str(video_id).strip()}::{int(start_frame)}::{int(end_frame)}::{str(persona).strip()}"


def _fsync_directory(dir_path: Path) -> tuple[bool, Optional[str]]:
    """Fsync parent directory so rename metadata is durable on ext4; returns (ok, err)."""
    try:
        dir_fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        return True, None
    except OSError as exc:
        return False, str(exc)


class EpistemicReviewStore:
    """Thread-safe & multi-process-safe crash-safe `draft -> reviewed -> exported` broadcast seal store."""

    def __init__(
        self,
        store_path: str | Path,
        backend: str = "atomic_json",
        crash_hook: Optional[Callable[[str], None]] = None,
    ) -> None:
        if backend not in ("atomic_json", "sqlite_wal"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.store_path = Path(store_path)
        self.backend = backend
        self.crash_hook = crash_hook
        self._lock = threading.Lock()
        self._lockfile_path = self.store_path.parent / f".{self.store_path.name}.flock"
        self._records: dict[str, dict[str, Any]] = {}
        self.last_recovery_ms: float = 0.0
        self.last_dir_fsync_ok: bool = True
        self.last_dir_fsync_error: Optional[str] = None
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "sqlite_wal":
            self._init_sqlite()
        self.reload()

    @contextmanager
    def _interprocess_lock(self) -> Iterator[None]:
        if self.backend != "atomic_json":
            yield
            return
        fd = os.open(str(self._lockfile_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.store_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_sqlite(self) -> None:
        conn = self._connect_sqlite()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS review_seals (
                    review_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
        finally:
            conn.close()

    def reload(self) -> float:
        """Reload persisted state from disk and return recovery time in ms."""
        t0 = time.perf_counter()
        with self._lock:
            if self.backend == "atomic_json":
                with self._interprocess_lock():
                    self._load_atomic_json_locked(cleanup_orphans=True)
            else:
                self._load_sqlite_locked()
            self.last_recovery_ms = (time.perf_counter() - t0) * 1000.0
            return self.last_recovery_ms

    def _load_atomic_json_locked(self, cleanup_orphans: bool = False) -> None:
        # Only prune orphaned temp files while holding exclusive interprocess flock (prevents cross-process unlink race!)
        if cleanup_orphans:
            for orphan in self.store_path.parent.glob(f".{self.store_path.name}.*.tmp"):
                try:
                    orphan.unlink(missing_ok=True)
                except OSError:
                    pass
        if not self.store_path.is_file():
            self._records = {}
            return
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        recs = raw.get("records") if isinstance(raw, dict) else {}
        self._records = {str(k): dict(v) for k, v in (recs or {}).items() if isinstance(v, dict)}

    def _load_sqlite_locked(self) -> None:
        conn = self._connect_sqlite()
        try:
            cur = conn.execute("SELECT review_key, payload_json FROM review_seals")
            loaded: dict[str, dict[str, Any]] = {}
            for k, pjson in cur.fetchall():
                loaded[str(k)] = json.loads(pjson)
            self._records = loaded
        finally:
            conn.close()

    def _trigger_hook(self, stage: str) -> None:
        if self.crash_hook is not None:
            self.crash_hook(stage)

    def _persist_locked(self, candidate: dict[str, dict[str, Any]], changed_key: str) -> None:
        if self.backend == "atomic_json":
            payload = {
                "schema_version": SCHEMA_VERSION,
                "updated_at": _utc_now_iso(),
                "records": candidate,
            }
            data = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
            self._trigger_hook("pre_write")
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{self.store_path.name}.",
                suffix=".tmp",
                dir=str(self.store_path.parent),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    half = max(1, len(data) // 2)
                    fh.write(data[:half])
                    fh.flush()
                    self._trigger_hook("mid_write")
                    fh.write(data[half:])
                    fh.flush()
                    os.fsync(fh.fileno())
                self._trigger_hook("post_fsync_pre_replace")
                os.replace(tmp_path, self.store_path)
                self._trigger_hook("post_replace_pre_dir_fsync")
                ok, err = _fsync_directory(self.store_path.parent)
                self.last_dir_fsync_ok = ok
                self.last_dir_fsync_error = err
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
        else:
            self._trigger_hook("pre_write")
            rec_json = json.dumps(candidate[changed_key], ensure_ascii=False, sort_keys=True)
            conn = self._connect_sqlite()
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._trigger_hook("mid_write")
                conn.execute(
                    """
                    INSERT INTO review_seals (review_key, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(review_key) DO UPDATE SET
                        payload_json=excluded.payload_json,
                        updated_at=excluded.updated_at
                    """,
                    (changed_key, rec_json, _utc_now_iso()),
                )
                self._trigger_hook("post_fsync_pre_replace")
                conn.execute("COMMIT")
                self._trigger_hook("post_replace_pre_dir_fsync")
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def _commit_locked(self, key: str, rec: dict[str, Any]) -> None:
        with self._interprocess_lock():
            if self.backend == "atomic_json":
                # Reload-before-commit prevents cross-process lost updates (M17 fix)
                self._load_atomic_json_locked()
            candidate = dict(self._records)
            candidate[key] = rec
            self._persist_locked(candidate, key)
            self._records = candidate

    @staticmethod
    def _default_record(video_id: str, sf: int, ef: int, persona: str, current_eed: str) -> dict[str, Any]:
        return {
            "key": make_review_key(video_id, sf, ef, persona),
            "video_id": str(video_id).strip(),
            "start_frame": int(sf),
            "end_frame": int(ef),
            "persona": str(persona).strip(),
            "status": "draft",
            "eed": str(current_eed).strip(),
            "reviewer": None,
            "reviewed_at": None,
            "note": "",
            "exported_at": None,
            "stale_invalidated": False,
            "previous_eed": None,
            "updated_at": None,
        }

    def _validate_locked(
        self,
        video_id: str,
        start_frame: int,
        end_frame: int,
        persona: str,
        current_eed: str,
    ) -> dict[str, Any]:
        key = make_review_key(video_id, start_frame, end_frame, persona)
        cur_eed = str(current_eed).strip()
        existing = self._records.get(key)
        if existing is None:
            return self._default_record(video_id, start_frame, end_frame, persona, cur_eed)

        status = str(existing.get("status") or "draft")
        stored_eed = str(existing.get("eed") or "").strip()
        if status in ("reviewed", "exported") and stored_eed != cur_eed:
            downgraded = {
                **existing,
                "status": "draft",
                "eed": cur_eed,
                "reviewer": None,
                "reviewed_at": None,
                "exported_at": None,
                "stale_invalidated": True,
                "previous_eed": stored_eed,
                "updated_at": _utc_now_iso(),
            }
            self._commit_locked(key, downgraded)
            return dict(downgraded)
        return dict(existing)

    def get_state(
        self,
        video_id: str,
        start_frame: int,
        end_frame: int,
        persona: str,
        current_eed: str,
    ) -> dict[str, Any]:
        with self._lock:
            return self._validate_locked(video_id, start_frame, end_frame, persona, current_eed)

    def mark_reviewed(
        self,
        video_id: str,
        start_frame: int,
        end_frame: int,
        persona: str,
        current_eed: str,
        reviewer: str,
        note: str = "",
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        key = make_review_key(video_id, start_frame, end_frame, persona)
        cur_eed = str(current_eed).strip()
        with self._lock:
            existing = self._records.get(key)
            # Enforce strict lifecycle (M16 fix): exported seals at SAME EED cannot reopen without revoke
            if (
                existing is not None
                and existing.get("status") == "exported"
                and str(existing.get("eed") or "").strip() == cur_eed
            ):
                raise ReviewConflictError(
                    "HTTP_409_ALREADY_EXPORTED",
                    "Cannot reopen an already exported seal without explicit revoke_to_draft or EED drift.",
                    existing,
                )
            rec = {
                "key": key,
                "video_id": str(video_id).strip(),
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "persona": str(persona).strip(),
                "status": "reviewed",
                "eed": cur_eed,
                "reviewer": str(reviewer).strip(),
                "reviewed_at": now,
                "note": str(note),
                "exported_at": None,
                "stale_invalidated": False,
                "previous_eed": None,
                "updated_at": now,
            }
            self._commit_locked(key, rec)
            return dict(rec)

    def revoke_to_draft(
        self,
        video_id: str,
        start_frame: int,
        end_frame: int,
        persona: str,
        current_eed: str,
        reason: str = "operator_revoked",
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        key = make_review_key(video_id, start_frame, end_frame, persona)
        with self._lock:
            prev = self._records.get(key)
            rec = {
                "key": key,
                "video_id": str(video_id).strip(),
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "persona": str(persona).strip(),
                "status": "draft",
                "eed": str(current_eed).strip(),
                "reviewer": None,
                "reviewed_at": None,
                "note": reason,
                "exported_at": None,
                "stale_invalidated": True,
                "previous_eed": prev.get("eed") if prev else None,
                "updated_at": now,
            }
            self._commit_locked(key, rec)
            return dict(rec)

    def verify_and_mark_exported(
        self,
        video_id: str,
        start_frame: int,
        end_frame: int,
        persona: str,
        *,
        current_eed: str,
        expected_eed: str,
        expected_reviewed_at: str,
    ) -> dict[str, Any]:
        """Atomically verify seal invariants under lock and transition to `exported` (or HTTP 409)."""
        cur_eed = str(current_eed).strip()
        exp_eed = str(expected_eed).strip()
        exp_rat = str(expected_reviewed_at or "").strip()
        key = make_review_key(video_id, start_frame, end_frame, persona)

        with self._lock:
            state = self._validate_locked(video_id, start_frame, end_frame, persona, cur_eed)
            if cur_eed != exp_eed:
                raise ReviewConflictError(
                    "HTTP_409_EED_DRIFT",
                    f"EED drifted before export: expected {exp_eed[:12]}, current {cur_eed[:12]}",
                    state,
                )
            if state.get("status") not in ("reviewed", "exported"):
                raise ReviewConflictError(
                    "HTTP_409_NOT_REVIEWED",
                    f"Seal status is {state.get('status')!r}, export blocked.",
                    state,
                )
            if str(state.get("eed") or "") != exp_eed:
                raise ReviewConflictError(
                    "HTTP_409_SEAL_EED_MISMATCH",
                    "Stored seal EED does not match expected EED.",
                    state,
                )
            if not exp_rat or str(state.get("reviewed_at") or "") != exp_rat:
                raise ReviewConflictError(
                    "HTTP_409_REVIEWED_AT_MISMATCH",
                    "Review timestamp changed concurrently (TOCTOU prevented).",
                    state,
                )
            now = _utc_now_iso()
            exported = {
                **state,
                "status": "exported",
                "exported_at": now,
                "updated_at": now,
            }
            self._commit_locked(key, exported)
            return dict(exported)
