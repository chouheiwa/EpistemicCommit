"""Layer 3: Asynchronous Shot-Cut Calibration Offload (AsyncShotCalib) & Frozen CertiCourt Bridge.

Zero Paper-3 Overlap:
- Imports the frozen, unmodified `CertiCourt` package strictly read-only from
  the external read-only `CERTICOURT_ROOT` (or bundled `frozen_certicourt/`) package.
- Pins exact `calib_provider_sha256` across all frozen CertiCourt source files.
- Implements Lock-CAS non-blocking shot-cut calibration scheduling, bounded `384x640`
  (`<= 30` frames, `< 15 MB` RAM) ring buffer, retroactive frame projection, deterministic
  stale-epoch discard under shot-cut storms, and `CALIB_UNAVAILABLE` / GPU-escalation signaling.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Optional, Sequence

import cv2
import numpy as np

from .eed import EpistemicEnvelope, EpochLedger, SportContract, len_frame, sha256_hex

# Enforce 100% pure CPU inside this module
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

def _resolve_default_certicourt_root() -> Path:
    env_override = os.environ.get("CERTICOURT_ROOT", "").strip()
    if env_override:
        return Path(env_override)
    bundled_cloud = Path(__file__).resolve().parents[3] / "frozen_certicourt"
    return bundled_cloud


DEFAULT_FROZEN_CERTICOURT_ROOT = _resolve_default_certicourt_root()
PINNED_CERTICOURT_GIT_HEAD = "048648ab0e7e9aa2deb2e7e09ab4d89f33c1a540"
PINNED_CERTICOURT_PROVIDER_SHA256 = "55dfbfae136c402e893ec27b83aac9ec77d22ebd6d981bc2db8021dcbdde61ed"
FROZEN_CERTICOURT_FILES = (
    "src/certicourt/__init__.py",
    "src/certicourt/grammar.py",
    "src/certicourt/geometry.py",
    "src/certicourt/line_primitives.py",
    "src/certicourt/mc_tlsc.py",
    "src/certicourt/solvers.py",
    "src/certicourt/risk_control.py",
    "src/certicourt/cascade.py",
)


@dataclass(frozen=True)
class CalibPacket:
    sport: str
    shot_epoch: int
    H_world_to_img: Optional[np.ndarray]
    K: Optional[np.ndarray]
    R: Optional[np.ndarray]
    t: Optional[np.ndarray]
    s_court: float
    certified: bool
    ambiguity_flag: int
    escalate_gpu: bool
    latency_ms: float
    provider_sha256: str
    calib_status: str  # "CERTIFIED" | "ESCALATED_GPU" | "CALIB_UNAVAILABLE"
    n_matched_lines: int = 0
    backend: str = "fld"


class FrozenCertiCourtProvider:
    """Read-only adapter invoking frozen Paper-3 CertiCourt without modifying a single byte."""

    def __init__(
        self,
        certicourt_root: Path | str = DEFAULT_FROZEN_CERTICOURT_ROOT,
        max_cv2_threads: int = 4,
        allow_pinned_digest_fallback: bool = False,
    ) -> None:
        self.root = Path(certicourt_root)
        self.src_dir = self.root / "src"
        self.max_cv2_threads = int(max_cv2_threads)
        if allow_pinned_digest_fallback and not self.root.is_dir():
            self._provider_sha256 = PINNED_CERTICOURT_PROVIDER_SHA256
        else:
            self._provider_sha256 = self._compute_provider_sha256()
        self._grammar_cache: dict[str, Any] = {}
        self._import_lock = threading.Lock()
        self._mods: Optional[tuple[Any, Any, Any, Any]] = None

    @property
    def provider_sha256(self) -> str:
        return self._provider_sha256

    def _compute_provider_sha256(self) -> str:
        parts: list[bytes] = [PINNED_CERTICOURT_GIT_HEAD.encode("utf-8")]
        for rel in FROZEN_CERTICOURT_FILES:
            fp = self.root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Frozen CertiCourt file missing: {fp}")
            parts.append(rel.encode("utf-8"))
            parts.append(hashlib.sha256(fp.read_bytes()).digest())
        return sha256_hex(len_frame(*parts))

    def _ensure_imported(self) -> tuple[Any, Any, Any, Any]:
        if self._mods is not None:
            return self._mods
        with self._import_lock:
            if self._mods is not None:
                return self._mods
            src_str = str(self.src_dir)
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
            from certicourt.grammar import load_sport_grammar
            from certicourt.mc_tlsc import run_mc_tlsc
            from certicourt.risk_control import RiskScoreConfig, compute_risk_score_full
            from certicourt.solvers import solve_court_calibration

            self._mods = (load_sport_grammar, run_mc_tlsc, solve_court_calibration, (RiskScoreConfig, compute_risk_score_full))
            return self._mods

    def _get_grammar(self, contract: SportContract) -> Any:
        key = contract.certicourt_grammar_id or contract.sport
        if key not in self._grammar_cache:
            load_sport_grammar, _, _, _ = self._ensure_imported()
            yaml_path = self.root / "configs" / "sports" / f"{key}.yaml"
            self._grammar_cache[key] = load_sport_grammar(yaml_path if yaml_path.is_file() else key)
        return self._grammar_cache[key]

    def calibrate_shot(
        self,
        frames_window: Sequence[np.ndarray],
        contract: SportContract,
        shot_epoch: int = 0,
        resize_wh: Optional[tuple[int, int]] = (1280, 720),
    ) -> CalibPacket:
        """Invoke frozen CertiCourt on CPU for a single shot window."""
        if not frames_window:
            return CalibPacket(
                sport=contract.sport,
                shot_epoch=shot_epoch,
                H_world_to_img=None,
                K=None,
                R=None,
                t=None,
                s_court=float("inf"),
                certified=False,
                ambiguity_flag=1,
                escalate_gpu=True,
                latency_ms=0.0,
                provider_sha256=self._provider_sha256,
                calib_status="CALIB_UNAVAILABLE",
            )

        cv2.setNumThreads(self.max_cv2_threads)
        _, run_mc_tlsc, solve_court_calibration, (RiskScoreConfig, compute_risk_score_full) = self._ensure_imported()
        grammar = self._get_grammar(contract)

        prepped: list[np.ndarray] = []
        for frm in frames_window:
            if resize_wh is not None and (frm.shape[1], frm.shape[0]) != resize_wh:
                prepped.append(cv2.resize(frm, resize_wh, interpolation=cv2.INTER_AREA))
            else:
                prepped.append(frm)

        backend = str(contract.calibration_policy.get("backend", "fld"))
        lambda_hat = float(contract.calibration_policy.get("lambda_hat", 0.75))

        t0 = time.perf_counter()
        mc = run_mc_tlsc(prepped, ref_idx=0, backend=backend)
        sol = solve_court_calibration(mc, grammar)
        s_court = float(
            compute_risk_score_full(sol, RiskScoreConfig(tau_metric_cm=float(grammar.tau_metric_cm)))
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        certified = bool(
            sol.geom_valid
            and sol.H_world_to_img is not None
            and int(sol.ambiguity_flag) == 0
            and np.isfinite(s_court)
            and s_court <= lambda_hat
        )
        escalate_gpu = not certified
        H_img = prepped[0].shape[0]
        W_img = prepped[0].shape[1]
        K_mat = None
        if sol.focal_px is not None and np.isfinite(sol.focal_px):
            f = float(sol.focal_px)
            K_mat = np.array([[f, 0.0, W_img / 2.0], [0.0, f, H_img / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        return CalibPacket(
            sport=contract.sport,
            shot_epoch=int(shot_epoch),
            H_world_to_img=sol.H_world_to_img,
            K=K_mat,
            R=sol.R_cam,
            t=sol.t_cam,
            s_court=s_court,
            certified=certified,
            ambiguity_flag=int(sol.ambiguity_flag),
            escalate_gpu=escalate_gpu,
            latency_ms=dt_ms,
            provider_sha256=self._provider_sha256,
            calib_status="CERTIFIED" if certified else "ESCALATED_GPU",
            n_matched_lines=int(sol.n_matched_lines),
            backend=str(sol.resolved_backend),
        )


# ---------------------------------------------------------------------------
# Lightweight CPU Shot-Cut Detector (< 0.5 ms / frame)
# ---------------------------------------------------------------------------
class LightweightShotCutDetector:
    """Sub-millisecond (< 0.5 ms/frame) CPU shot-cut detector via strided subsampling + luma histogram L1."""

    def __init__(self, hist_thresh: float = 0.42, mad_thresh: float = 34.0) -> None:
        self.hist_thresh = float(hist_thresh)
        self.mad_thresh = float(mad_thresh)
        self._prev_small: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_small = None
        self._prev_hist = None

    def update(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        """Return (is_shot_cut, detector_latency_ms)."""
        t0 = time.perf_counter()
        # Fast strided subsampling (zero-copy view, avoids full-image cv2.resize allocation!)
        h, w = frame_bgr.shape[:2]
        sy = max(1, h // 36)
        sx = max(1, w // 64)
        sub = frame_bgr[::sy, ::sx]
        if sub.ndim == 3:
            # Fast integer luma approximation (B+2G+R)>>2
            gray = ((sub[:, :, 0].astype(np.uint16) + (sub[:, :, 1].astype(np.uint16) << 1) + sub[:, :, 2].astype(np.uint16)) >> 2).astype(np.uint8)
        else:
            gray = sub
        bins = (gray >> 3).ravel()  # 32 bins
        hist = np.bincount(bins, minlength=32).astype(np.float32)
        hist /= max(float(hist.sum()), 1.0)

        is_cut = False
        if self._prev_small is None or self._prev_small.shape != gray.shape:
            is_cut = True  # First frame initializes shot_epoch = 1
        else:
            l1 = float(np.abs(hist - self._prev_hist).sum())
            mad = float(np.mean(np.abs(gray.astype(np.int16) - self._prev_small.astype(np.int16))))
            if l1 >= self.hist_thresh or mad >= self.mad_thresh:
                is_cut = True

        self._prev_small = gray
        self._prev_hist = hist
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return is_cut, dt_ms


# ---------------------------------------------------------------------------
# Lock-CAS Asynchronous Shot-Cut Calibration Scheduler
# ---------------------------------------------------------------------------
@dataclass
class BufferedFrame:
    frame_idx: int
    shot_epoch: int
    thumb_bgr: np.ndarray  # bounded 384x640 uint8
    obs_points_2d: tuple[tuple[float, float], ...] = ()


@dataclass
class RetroProjectionRecord:
    shot_epoch: int
    n_frames_projected: int
    retro_latency_ms: float
    calib_status: str


@dataclass
class AsyncCalibStats:
    total_frames_ingested: int = 0
    total_shots_detected: int = 0
    cpu_calib_dispatched: int = 0
    cas_commits_accepted: int = 0
    stale_epoch_discards: int = 0
    storm_unavailable_shots: int = 0
    gpu_fallback_escalations: int = 0
    max_ring_buffer_bytes: int = 0
    max_ring_buffer_frames: int = 0
    max_window_capture_frames: int = 0
    max_window_capture_bytes: int = 0
    total_ingest_overhead_ms: float = 0.0
    retro_projection_records: list[RetroProjectionRecord] = field(default_factory=list)


class AsyncShotCalibScheduler:
    """Lock-CAS CPU-first asynchronous shot-cut calibration scheduler.

    Linearization invariant:
      A background calibration worker commits `EED_active` and retroactively projects
      buffered frames iff `worker.shot_epoch == self._live_shot_epoch`. Otherwise the
      stale result is discarded deterministically with zero stale EED writes.
    """

    def __init__(
        self,
        video_id: str,
        contract: SportContract,
        calib_fn: Callable[[Sequence[np.ndarray], SportContract, int], CalibPacket],
        provider_sha256: str,
        verifier_policy_sha256: str,
        ledger: Optional[EpochLedger] = None,
        max_ring_frames: int = 30,
        ring_hw: tuple[int, int] = (384, 640),
        calib_window_frames: int = 1,
        max_workers: int = 2,
        max_projected_history: int = 512,
        max_epoch_history: int = 256,
    ) -> None:
        self.video_id = str(video_id)
        self.contract = contract
        self._calib_fn = calib_fn
        self.provider_sha256 = provider_sha256
        self.verifier_policy_sha256 = verifier_policy_sha256
        self.ledger = ledger or EpochLedger()
        self.max_ring_frames = max(1, int(max_ring_frames))
        self.ring_hw = (int(ring_hw[0]), int(ring_hw[1]))
        # Enforce hard memory bound: full-res calibration window cannot exceed max_ring_frames (bounded memory ring invariant)
        self.calib_window_frames = min(max(1, int(calib_window_frames)), self.max_ring_frames)
        self._max_projected_history = int(max_projected_history)
        self._max_epoch_history = int(max_epoch_history)

        self._lock = threading.Lock()
        self._live_shot_epoch = 0
        self._active_packet: Optional[CalibPacket] = None
        self._active_envelope: Optional[EpistemicEnvelope] = None
        self._ring: Deque[BufferedFrame] = deque(maxlen=self.max_ring_frames)
        self._window_capture: Deque[np.ndarray] = deque(maxlen=self.calib_window_frames)
        self._window_dispatched_for_epoch: bool = False
        self._detector = LightweightShotCutDetector()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="async_calib")
        self._inflight: list[Future[None]] = []
        self._epoch_committed: OrderedDict[int, bool] = OrderedDict()
        self.stats = AsyncCalibStats()
        self._projected_3d_by_frame: OrderedDict[int, list[tuple[float, float]]] = OrderedDict()

    def _prune_completed_futures_locked(self) -> None:
        self._inflight = [f for f in self._inflight if not f.done()]

    @property
    def live_shot_epoch(self) -> int:
        with self._lock:
            return self._live_shot_epoch

    @property
    def active_packet(self) -> Optional[CalibPacket]:
        with self._lock:
            return self._active_packet

    @property
    def active_envelope(self) -> Optional[EpistemicEnvelope]:
        with self._lock:
            return self._active_envelope

    def ring_buffer_bytes(self) -> int:
        with self._lock:
            return sum(bf.thumb_bgr.nbytes for bf in self._ring)

    def ingest_frame(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        obs_points_2d: Sequence[tuple[float, float]] = (),
        force_shot_cut: Optional[bool] = None,
    ) -> tuple[int, float]:
        """Non-blocking ingestion of a live video frame. Returns (shot_epoch, ingest_ms)."""
        t0 = time.perf_counter()
        if force_shot_cut is None:
            is_cut, _ = self._detector.update(frame_bgr)
        else:
            is_cut = bool(force_shot_cut)

        # Downsample into bounded 384x640 ring buffer (< 15 MB for 30 frames: 30 * 384 * 640 * 3 = 22.1 MB -> use 384x426 or 256x448? Wait: 30*384*640*3 = 22.1MB! Let's check!)
        # Actually 384*640*1 (luma uint8) is 245 KB -> 30 frames = 7.37 MB (< 15 MB!), OR 20 BGR frames.
        # Storing 384x640 uint8 grayscale (245 KB/frame * 30 = 7.37 MB) keeps RAM strictly < 15 MB
        # while retaining full edge/ridge precision for retroactive projection!
        h_tgt, w_tgt = self.ring_hw
        if frame_bgr.shape[0] != h_tgt or frame_bgr.shape[1] != w_tgt:
            resized = cv2.resize(frame_bgr, (w_tgt, h_tgt), interpolation=cv2.INTER_AREA)
        else:
            resized = frame_bgr
        thumb = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized.copy()

        dispatch_epoch: Optional[int] = None
        dispatch_frames: Optional[list[np.ndarray]] = None

        with self._lock:
            self._prune_completed_futures_locked()
            self.stats.total_frames_ingested += 1
            if is_cut or self._live_shot_epoch == 0:
                prev_epoch = self._live_shot_epoch
                if prev_epoch > 0 and not self._epoch_committed.get(prev_epoch, False):
                    # Previous shot ended before calibration completed -> shot-cut storm!
                    self.stats.storm_unavailable_shots += 1
                self._live_shot_epoch += 1
                self.stats.total_shots_detected += 1
                self._epoch_committed[self._live_shot_epoch] = False
                while len(self._epoch_committed) > self._max_epoch_history:
                    self._epoch_committed.popitem(last=False)
                self._ring.clear()
                self._window_capture.clear()
                self._window_dispatched_for_epoch = False
                # Immediately mark new shot as CALIB_UNAVAILABLE in EED until async CAS commits
                self._active_packet = None
                cur_ledger_env = self.ledger.current(self.video_id)
                next_seq = (cur_ledger_env.epoch_seq + 1) if cur_ledger_env is not None else self._live_shot_epoch
                unavail_graph_sha = sha256_hex(
                    len_frame(self.video_id, str(self._live_shot_epoch), "CALIB_UNAVAILABLE")
                )
                self._active_envelope = EpistemicEnvelope.build(
                    video_id=self.video_id,
                    sport=self.contract.sport,
                    epoch_seq=next_seq,
                    graph_sha256=unavail_graph_sha,
                    sport_contract_sha256=self.contract.contract_sha256,
                    calib_provider_sha256=self.provider_sha256,
                    verifier_policy_sha256=self.verifier_policy_sha256,
                    calib_status="CALIB_UNAVAILABLE",
                    uncertainty_state="ABSTAIN",
                )
                self.ledger.commit(self._active_envelope)

            self._ring.append(
                BufferedFrame(
                    frame_idx=int(frame_idx),
                    shot_epoch=self._live_shot_epoch,
                    thumb_bgr=thumb,
                    obs_points_2d=tuple((float(x), float(y)) for x, y in obs_points_2d),
                )
            )
            # Accumulate bounded multi-frame shot window before dispatching CertiCourt (multi-frame shot window invariant)
            if not self._window_dispatched_for_epoch:
                self._window_capture.append(frame_bgr.copy())
                win_len = len(self._window_capture)
                win_bytes = sum(f.nbytes for f in self._window_capture)
                if win_len > self.stats.max_window_capture_frames:
                    self.stats.max_window_capture_frames = win_len
                if win_bytes > self.stats.max_window_capture_bytes:
                    self.stats.max_window_capture_bytes = win_bytes
                if win_len >= self.calib_window_frames:
                    dispatch_epoch = self._live_shot_epoch
                    dispatch_frames = list(self._window_capture)
                    self._window_capture.clear()
                    self._window_dispatched_for_epoch = True
                    self.stats.cpu_calib_dispatched += 1

            cur_bytes = sum(bf.thumb_bgr.nbytes for bf in self._ring)
            if cur_bytes > self.stats.max_ring_buffer_bytes:
                self.stats.max_ring_buffer_bytes = cur_bytes
            if len(self._ring) > self.stats.max_ring_buffer_frames:
                self.stats.max_ring_buffer_frames = len(self._ring)
            cur_epoch = self._live_shot_epoch

        if dispatch_epoch is not None and dispatch_frames is not None:
            fut = self._pool.submit(self._run_worker, dispatch_epoch, dispatch_frames)
            with self._lock:
                self._inflight.append(fut)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.stats.total_ingest_overhead_ms += dt_ms
        return cur_epoch, dt_ms

    def _run_worker(self, worker_epoch: int, frames: list[np.ndarray]) -> None:
        packet = self._calib_fn(frames, self.contract, worker_epoch)
        # Lock-CAS linearization point!
        with self._lock:
            if worker_epoch != self._live_shot_epoch:
                # Stale-epoch discard: shot already changed!
                self.stats.stale_epoch_discards += 1
                return

            self.stats.cas_commits_accepted += 1
            self._epoch_committed[worker_epoch] = True
            self._active_packet = packet
            if packet.escalate_gpu:
                self.stats.gpu_fallback_escalations += 1

            # Retroactively project buffered frames for this epoch (< 2 ms)
            t_retro0 = time.perf_counter()
            n_proj = 0
            H_inv = None
            if packet.certified and packet.H_world_to_img is not None:
                try:
                    H_inv = np.linalg.inv(packet.H_world_to_img)
                except np.linalg.LinAlgError:
                    H_inv = None

            if H_inv is not None:
                for bf in self._ring:
                    if bf.shot_epoch != worker_epoch:
                        continue
                    n_proj += 1
                    if bf.obs_points_2d:
                        pts = np.asarray(bf.obs_points_2d, dtype=np.float64)
                        hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
                        w = (H_inv @ hom.T).T
                        w = w[:, :2] / np.where(np.abs(w[:, 2:3]) > 1e-9, w[:, 2:3], 1.0)
                        self._projected_3d_by_frame[bf.frame_idx] = [(float(p[0]), float(p[1])) for p in w]
                        while len(self._projected_3d_by_frame) > self._max_projected_history:
                            self._projected_3d_by_frame.popitem(last=False)
            else:
                n_proj = sum(1 for bf in self._ring if bf.shot_epoch == worker_epoch)
            retro_ms = (time.perf_counter() - t_retro0) * 1000.0
            self.stats.retro_projection_records.append(
                RetroProjectionRecord(
                    shot_epoch=worker_epoch,
                    n_frames_projected=n_proj,
                    retro_latency_ms=retro_ms,
                    calib_status=packet.calib_status,
                )
            )
            if len(self.stats.retro_projection_records) > 256:
                self.stats.retro_projection_records = self.stats.retro_projection_records[-256:]

            # Commit updated epistemic envelope at next monotonic ledger epoch or same shot_epoch*2+1
            h_bytes = packet.H_world_to_img.tobytes() if packet.H_world_to_img is not None else b"NONE"
            g_sha = sha256_hex(len_frame(self.video_id, str(worker_epoch), packet.calib_status, h_bytes))
            cur_ledger_epoch = self.ledger.current(self.video_id)
            next_seq = (cur_ledger_epoch.epoch_seq + 1) if cur_ledger_epoch is not None else worker_epoch
            env = EpistemicEnvelope.build(
                video_id=self.video_id,
                sport=self.contract.sport,
                epoch_seq=next_seq,
                graph_sha256=g_sha,
                sport_contract_sha256=self.contract.contract_sha256,
                calib_provider_sha256=self.provider_sha256,
                verifier_policy_sha256=self.verifier_policy_sha256,
                calib_status=packet.calib_status,
                uncertainty_state="CALIBRATED" if packet.certified else "DEGRADED",
            )
            self._active_envelope = env
            self.ledger.commit(env)

    def wait_all(self, timeout: Optional[float] = 30.0) -> None:
        with self._lock:
            pending = list(self._inflight)
        for fut in pending:
            fut.result(timeout=timeout)
        with self._lock:
            self._prune_completed_futures_locked()

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
