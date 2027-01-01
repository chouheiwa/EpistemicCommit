"""Multi-Hardware Execution Harness for M3 & M4 Benchmarks.

Provides:
- Declarative hardware profile loader & physical-GPU isolation guard (`HardwareProfileSpec`,
  `HardwareIsolationError`, `load_hardware_profiles`, `resolve_hardware_profile`).
- Crash-safe, shard-aware atomic JSONL checkpointer (`AtomicJSONLCheckpointer`) with
  per-line SHA-256 integrity verification, torn-line auto-recovery on `--resume`, and
  `fsync` durability for Colab Google Drive / Kaggle `/kaggle/working` / local ext4.
- Keepalive & graceful preemption monitor (`HeartbeatMonitor`) supporting `<=12 min`
  cloud session heartbeats, wall-clock session cutoffs (`--max-wall-minutes`), `SIGINT`/`SIGTERM`,
  and zero-conflict yield flag files (`--yield-flag-file`).
- Millisecond-level NVML Power/Energy/VRAM sampler (`NVMLPowerEnergySampler`) with strict
  physical GPU index pinning (never touches forbidden GPU 0!) + Trapezoidal Rule Joule
  integrator + deterministic pure-CPU `MockNVMLBackend` for `--dry-run` testing.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import yaml

from .eed import canonical_json_bytes, sha256_hex


class HardwareIsolationError(RuntimeError):
    """Raised when an endpoint, GPU index, or environment violates hardware redlines."""


@dataclass(frozen=True)
class VRAMSubmodeSpec:
    name: str
    vram_cap_mb: int
    per_process_memory_fraction: float
    pytorch_cuda_alloc_conf: str
    initial_tier: str
    description: str


@dataclass(frozen=True)
class HardwareProfileSpec:
    profile_id: str
    display_name: str
    platform: str
    account_hint: str
    gpu_arch: str
    num_gpus: int
    vram_per_gpu_mb: int
    total_vram_mb: int
    cuda_visible_devices: str
    nvml_physical_gpu_indices: tuple[int, ...]
    forbidden_physical_gpus: tuple[int, ...]
    bf16_supported: bool
    max_cpu_threads: int
    max_host_rss_mb: int
    llm: dict[str, Any]
    tts: dict[str, Any]
    vram_submodes: dict[str, VRAMSubmodeSpec]
    grammar_engine_preference: tuple[str, ...]
    resilience: dict[str, Any]
    estimated_gpu_hours: dict[str, float]
    banned_endpoints: tuple[str, ...]

    @property
    def effective_torch_dtype(self) -> str:
        """Auto-downgrade bfloat16 to float16 on Turing (T4 / 2080 Ti) where BF16 is unsupported."""
        requested = str(self.tts.get("dtype", "float16")).lower()
        if not self.bf16_supported and requested in ("bfloat16", "bf16"):
            return "float16"
        return requested

    @property
    def effective_mmproj_file(self) -> str:
        """Auto-downgrade mmproj-BF16.gguf to mmproj-F16.gguf when BF16 is unsupported."""
        mm = str(self.llm.get("mmproj_file", "mmproj-F16.gguf"))
        if not self.bf16_supported and "bf16" in mm.lower():
            return "mmproj-F16.gguf"
        return mm

    def validate_endpoint_url(self, url: str) -> None:
        raw = str(url or "").strip().lower()
        for banned in self.banned_endpoints:
            if banned.lower() in raw:
                raise HardwareIsolationError(
                    f"Endpoint {url!r} matches permanently banned/retired GPU host {banned!r}!"
                )


def _default_profiles_yaml_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "hardware_profiles.yaml"


def load_hardware_profiles(yaml_path: Optional[str | Path] = None) -> dict[str, HardwareProfileSpec]:
    path = Path(yaml_path) if yaml_path is not None else _default_profiles_yaml_path()
    if not path.is_file():
        raise FileNotFoundError(f"Hardware profiles YAML not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "profiles" not in raw:
        raise ValueError(f"Malformed hardware_profiles.yaml: {path}")

    banned = tuple(str(x) for x in (raw.get("banned_endpoints") or []))
    out: dict[str, HardwareProfileSpec] = {}
    for pid, pdata in (raw.get("profiles") or {}).items():
        submodes_raw = pdata.get("vram_submodes") or {}
        submodes: dict[str, VRAMSubmodeSpec] = {}
        for sname, sdict in submodes_raw.items():
            submodes[str(sname)] = VRAMSubmodeSpec(
                name=str(sname),
                vram_cap_mb=int(sdict["vram_cap_mb"]),
                per_process_memory_fraction=float(sdict["per_process_memory_fraction"]),
                pytorch_cuda_alloc_conf=str(sdict.get("pytorch_cuda_alloc_conf", "")),
                initial_tier=str(sdict.get("initial_tier", "T1")),
                description=str(sdict.get("description", "")),
            )
        llm_cfg = dict(pdata.get("llm") or {})
        tts_cfg = dict(pdata.get("tts") or {})
        bf16_ok = bool(pdata.get("bf16_supported", False))
        # Ensure Turing/FP16 profiles never accidentally carry un-downgraded BF16 defaults
        if not bf16_ok:
            if str(tts_cfg.get("dtype", "")).lower() in ("bfloat16", "bf16"):
                tts_cfg["dtype"] = "float16"
            if "bf16" in str(llm_cfg.get("mmproj_file", "")).lower():
                llm_cfg["mmproj_file"] = "mmproj-F16.gguf"

        spec = HardwareProfileSpec(
            profile_id=str(pid),
            display_name=str(pdata.get("display_name") or pid),
            platform=str(pdata.get("platform") or "unknown"),
            account_hint=str(pdata.get("account_hint") or ""),
            gpu_arch=str(pdata.get("gpu_arch") or "unknown"),
            num_gpus=int(pdata.get("num_gpus", 0)),
            vram_per_gpu_mb=int(pdata.get("vram_per_gpu_mb", 0)),
            total_vram_mb=int(pdata.get("total_vram_mb", 0)),
            cuda_visible_devices=str(pdata.get("cuda_visible_devices", "")),
            nvml_physical_gpu_indices=tuple(int(i) for i in (pdata.get("nvml_physical_gpu_indices") or [])),
            forbidden_physical_gpus=tuple(int(i) for i in (pdata.get("forbidden_physical_gpus") or [])),
            bf16_supported=bf16_ok,
            max_cpu_threads=int(pdata.get("max_cpu_threads", 4)),
            max_host_rss_mb=int(pdata.get("max_host_rss_mb", 16384)),
            llm=llm_cfg,
            tts=tts_cfg,
            vram_submodes=submodes,
            grammar_engine_preference=tuple(str(g) for g in (pdata.get("grammar_engine_preference") or ["gbnf"])),
            resilience=dict(pdata.get("resilience") or {}),
            estimated_gpu_hours={str(k): float(v) for k, v in (pdata.get("estimated_gpu_hours") or {}).items()},
            banned_endpoints=banned,
        )
        # Self-consistency check: profile itself must not expose a forbidden physical GPU
        exposed = _parse_gpu_index_list(spec.cuda_visible_devices)
        overlap = set(exposed) & set(spec.forbidden_physical_gpus)
        if overlap:
            raise HardwareIsolationError(
                f"Profile {pid} exposes forbidden physical GPUs {sorted(overlap)} in cuda_visible_devices!"
            )
        nvml_overlap = set(spec.nvml_physical_gpu_indices) & set(spec.forbidden_physical_gpus)
        if nvml_overlap:
            raise HardwareIsolationError(
                f"Profile {pid} samples forbidden physical GPUs {sorted(nvml_overlap)} in NVML!"
            )
        out[str(pid)] = spec
    return out


def resolve_hardware_profile(
    profile_id: str,
    yaml_path: Optional[str | Path] = None,
) -> HardwareProfileSpec:
    profiles = load_hardware_profiles(yaml_path)
    if profile_id not in profiles:
        raise KeyError(f"Unknown hardware profile {profile_id!r}. Available: {sorted(profiles.keys())}")
    return profiles[profile_id]


def _parse_gpu_index_list(cuda_vis: str) -> list[int]:
    s = str(cuda_vis or "").strip()
    if not s or s == "-1":
        return []
    indices: list[int] = []
    for part in s.split(","):
        p = part.strip()
        if not p:
            continue
        if p.isdigit():
            indices.append(int(p))
    return indices


def apply_hardware_isolation(
    profile: HardwareProfileSpec,
    *,
    dry_run: bool = True,
    vram_submode: Optional[str] = None,
    enforce_env_match: bool = True,
) -> dict[str, Any]:
    """Enforce CPU thread limits, CUDA_VISIBLE_DEVICES isolation, and VRAM allocator caps.

    In `dry_run=True` mode, ALWAYS forces `CUDA_VISIBLE_DEVICES=""` so zero GPUs can be
    touched even if invoked on a multi-GPU host.
    """
    n_threads = max(1, int(profile.max_cpu_threads))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n_threads)

    try:
        import cv2

        cv2.setNumThreads(n_threads)
    except Exception:
        pass

    applied_submode: Optional[VRAMSubmodeSpec] = None
    if vram_submode is not None:
        if vram_submode not in profile.vram_submodes:
            raise KeyError(
                f"VRAM submode {vram_submode!r} not defined in profile {profile.profile_id!r} "
                f"(available: {sorted(profile.vram_submodes.keys())})"
            )
        applied_submode = profile.vram_submodes[vram_submode]

    if dry_run or profile.num_gpus == 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        effective_cuda_vis = ""
    else:
        existing_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        if existing_vis is not None and enforce_env_match and existing_vis.strip() != profile.cuda_visible_devices:
            # Check if existing env exposes any forbidden GPU
            exp = set(_parse_gpu_index_list(existing_vis))
            forb = exp & set(profile.forbidden_physical_gpus)
            if forb:
                raise HardwareIsolationError(
                    f"Environment CUDA_VISIBLE_DEVICES={existing_vis!r} exposes forbidden physical GPU(s) "
                    f"{sorted(forb)} for profile {profile.profile_id!r}!"
                )
        os.environ["CUDA_VISIBLE_DEVICES"] = profile.cuda_visible_devices
        effective_cuda_vis = os.environ["CUDA_VISIBLE_DEVICES"]

        # Double-verify forbidden physical GPUs are absent
        exposed = set(_parse_gpu_index_list(effective_cuda_vis))
        forb = exposed & set(profile.forbidden_physical_gpus)
        if forb:
            raise HardwareIsolationError(
                f"Refusing to run: CUDA_VISIBLE_DEVICES={effective_cuda_vis!r} overlaps forbidden {sorted(forb)}"
            )

        if applied_submode is not None and applied_submode.pytorch_cuda_alloc_conf:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = applied_submode.pytorch_cuda_alloc_conf

    return {
        "profile_id": profile.profile_id,
        "dry_run": bool(dry_run),
        "cuda_visible_devices": effective_cuda_vis,
        "nvml_physical_gpu_indices": list(profile.nvml_physical_gpu_indices) if not dry_run else [],
        "forbidden_physical_gpus": list(profile.forbidden_physical_gpus),
        "max_cpu_threads": n_threads,
        "bf16_supported": profile.bf16_supported,
        "effective_torch_dtype": profile.effective_torch_dtype,
        "effective_mmproj_file": profile.effective_mmproj_file,
        "vram_submode": applied_submode.name if applied_submode else None,
        "vram_cap_mb": applied_submode.vram_cap_mb if applied_submode else profile.total_vram_mb,
        "per_process_memory_fraction": (
            applied_submode.per_process_memory_fraction if applied_submode else 1.0
        ),
    }


# ---------------------------------------------------------------------------
# Atomic Shard-Aware JSONL Checkpointer (`--resume`, Torn-Line Safe, `fsync`)
# ---------------------------------------------------------------------------
class AtomicJSONLCheckpointer:
    """Crash-safe per-episode/per-trial JSONL checkpoint manager with SHA-256 line integrity.

    Each appended JSONL line carries `_record_key` and `_record_sha256` over its canonical
    payload. If a Colab/Kaggle session dies mid-write or receives `SIGKILL`, `load_completed()`
    automatically discards any truncated/corrupt tail line while preserving 100% of completed
    records without duplication.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        experiment_name: str,
        shard_index: int = 0,
        num_shards: int = 1,
        fsync_every_write: bool = True,
    ) -> None:
        if num_shards < 1 or not (0 <= shard_index < num_shards):
            raise ValueError(f"Invalid shard configuration: shard_index={shard_index}, num_shards={num_shards}")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = str(experiment_name)
        self.shard_index = int(shard_index)
        self.num_shards = int(num_shards)
        self.fsync_every_write = bool(fsync_every_write)
        self._lock = threading.Lock()

        shard_tag = f"shard_{self.shard_index:03d}_of_{self.num_shards:03d}"
        self.jsonl_path = self.checkpoint_dir / f"{self.experiment_name}.{shard_tag}.jsonl"
        self.state_path = self.checkpoint_dir / f"{self.experiment_name}.{shard_tag}.state.json"
        self.corrupt_lines_recovered = 0

    @staticmethod
    def _compute_record_hash(key: str, payload: Mapping[str, Any]) -> str:
        clean = {k: v for k, v in payload.items() if not str(k).startswith("_record_")}
        return sha256_hex(canonical_json_bytes({"key": key, "payload": clean}))

    def load_completed(self) -> dict[str, dict[str, Any]]:
        """Load all verified completed records keyed by `_record_key`, healing any torn tail."""
        completed: dict[str, dict[str, Any]] = {}
        if not self.jsonl_path.is_file():
            return completed

        valid_lines: list[str] = []
        had_corruption = False
        raw_bytes = self.jsonl_path.read_bytes()
        for raw_line in raw_bytes.splitlines():
            s = raw_line.decode("utf-8", errors="replace").strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    had_corruption = True
                    self.corrupt_lines_recovered += 1
                    continue
                key = str(obj.get("_record_key") or "")
                expected_sha = str(obj.get("_record_sha256") or "")
                if not key or not expected_sha:
                    had_corruption = True
                    self.corrupt_lines_recovered += 1
                    continue
                actual_sha = self._compute_record_hash(key, obj)
                if actual_sha != expected_sha:
                    had_corruption = True
                    self.corrupt_lines_recovered += 1
                    continue
                clean = {k: v for k, v in obj.items() if not str(k).startswith("_record_")}
                completed[key] = clean
                valid_lines.append(s)
            except (json.JSONDecodeError, TypeError, ValueError):
                had_corruption = True
                self.corrupt_lines_recovered += 1

        if had_corruption:
            # Rewrite clean compacted file atomically so subsequent appends align on newline boundary
            self._atomic_rewrite_lines(valid_lines)
        return completed

    def _atomic_rewrite_lines(self, lines: Sequence[str]) -> None:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.jsonl_path.name}.",
            suffix=".compact.tmp",
            dir=str(self.checkpoint_dir),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                blob = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.jsonl_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def append(self, record_key: str, payload: Mapping[str, Any]) -> None:
        """Atomically append a single verified JSONL record and fsync to persistent storage."""
        clean = {k: v for k, v in payload.items() if not str(k).startswith("_record_")}
        rec_sha = self._compute_record_hash(record_key, clean)
        envelope = {
            "_record_key": str(record_key),
            "_record_sha256": rec_sha,
            **clean,
        }
        line_bytes = (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            fd = os.open(str(self.jsonl_path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
            try:
                os.write(fd, line_bytes)
                if self.fsync_every_write:
                    os.fsync(fd)
            finally:
                os.close(fd)

    def write_state(
        self,
        *,
        status: str,
        completed_count: int,
        total_target: int,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Atomically persist shard summary state (`completed` / `running` / `preempted`)."""
        state = {
            "experiment_name": self.experiment_name,
            "shard_index": self.shard_index,
            "num_shards": self.num_shards,
            "status": str(status),
            "completed_count": int(completed_count),
            "total_target": int(total_target),
            "corrupt_lines_recovered": int(self.corrupt_lines_recovered),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            **(dict(extra) if extra else {}),
        }
        data = json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8")
        with self._lock:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{self.state_path.name}.",
                suffix=".tmp",
                dir=str(self.checkpoint_dir),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                    fh.flush()
                    if self.fsync_every_write:
                        os.fsync(fh.fileno())
                os.replace(tmp_path, self.state_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

    @classmethod
    def load_all_shards(
        cls,
        checkpoint_dir: str | Path,
        experiment_name: str,
    ) -> dict[str, dict[str, Any]]:
        """Merge all `shard_*_of_*.jsonl` files in `checkpoint_dir` for final aggregation."""
        cdir = Path(checkpoint_dir)
        merged: dict[str, dict[str, Any]] = {}
        for p in sorted(cdir.glob(f"{experiment_name}.shard_*_of_*.jsonl")):
            # Parse shard index and total from filename
            parts = p.name.split(".")
            shard_part = next((x for x in parts if x.startswith("shard_")), "shard_000_of_001")
            toks = shard_part.split("_")
            s_idx = int(toks[1]) if len(toks) >= 4 and toks[1].isdigit() else 0
            n_sh = int(toks[3]) if len(toks) >= 4 and toks[3].isdigit() else 1
            ck = cls(cdir, experiment_name, shard_index=s_idx, num_shards=n_sh)
            merged.update(ck.load_completed())
        return merged


# ---------------------------------------------------------------------------
# Colab <=12min Heartbeat + Wall-Clock Cutoff + Yield-Flag Preemption Monitor
# ---------------------------------------------------------------------------
class HeartbeatMonitor:
    """Periodic heartbeat emitter (`<=12 min` Colab rule) and graceful stop controller."""

    def __init__(
        self,
        *,
        label: str,
        heartbeat_interval_sec: float = 180.0,
        max_wall_minutes: Optional[float] = None,
        yield_flag_file: Optional[str | Path] = None,
        install_signal_handlers: bool = True,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.label = str(label)
        # Hard clamp heartbeat interval <= 660s (11 min) to respect <=12 min cloud session keepalive rule
        self.heartbeat_interval_sec = min(660.0, max(0.05, float(heartbeat_interval_sec)))
        self.max_wall_minutes = float(max_wall_minutes) if max_wall_minutes is not None else None
        self.yield_flag_path = Path(yield_flag_file) if yield_flag_file else None
        self._log_fn = log_fn or (lambda msg: print(msg, flush=True))

        self._t0 = time.monotonic()
        self._last_beat = self._t0
        self._stop_event = threading.Event()
        self._stop_reason: Optional[str] = None
        self._progress: dict[str, Any] = {"completed": 0, "total": 0}
        self._lock = threading.Lock()
        self._bg_thread: Optional[threading.Thread] = None
        self.heartbeat_count = 0
        self._prev_sigint = None
        self._prev_sigterm = None
        self._signals_installed = False

        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, self._on_signal)
            signal.signal(signal.SIGTERM, self._on_signal)
            self._signals_installed = True

    def _on_signal(self, signum: int, _frame: Any) -> None:
        sig_name = "SIGINT" if signum == signal.SIGINT else f"SIG{signum}"
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = f"signal:{sig_name}"
        self._stop_event.set()
        self._emit_heartbeat(force_note=f"graceful_preempt_requested({sig_name})")

    def start(self) -> None:
        if self._bg_thread is not None:
            return
        self._bg_thread = threading.Thread(target=self._run_loop, name="epistemic_heartbeat", daemon=True)
        self._bg_thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.heartbeat_interval_sec):
            self.check_should_stop()
            self._emit_heartbeat()

    def _emit_heartbeat(self, force_note: str = "") -> None:
        now = time.monotonic()
        elapsed_min = (now - self._t0) / 60.0
        with self._lock:
            self.heartbeat_count += 1
            comp = self._progress.get("completed", 0)
            tot = self._progress.get("total", 0)
            extra = {k: v for k, v in self._progress.items() if k not in ("completed", "total")}
            self._last_beat = now
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pct = (100.0 * comp / tot) if tot else 0.0
        note_str = f" | note={force_note}" if force_note else ""
        extra_str = f" | {json.dumps(extra, ensure_ascii=False)}" if extra else ""
        self._log_fn(
            f"[HEARTBEAT #{self.heartbeat_count}][{ts}][{self.label}] "
            f"progress={comp}/{tot} ({pct:.1f}%) | elapsed={elapsed_min:.2f}m{note_str}{extra_str}"
        )

    def update_progress(self, completed: int, total: int, **extra: Any) -> None:
        now = time.monotonic()
        should_emit = False
        with self._lock:
            self._progress = {"completed": int(completed), "total": int(total), **extra}
            if (now - self._last_beat) >= self.heartbeat_interval_sec:
                should_emit = True
        if should_emit:
            self._emit_heartbeat()

    def check_should_stop(self) -> tuple[bool, Optional[str]]:
        """Check whether graceful checkpoint-and-exit was triggered by signal, wall limit, or yield flag."""
        if self._stop_event.is_set():
            return True, self._stop_reason or "stopped"
        if self.yield_flag_path is not None and self.yield_flag_path.exists():
            with self._lock:
                self._stop_reason = f"yield_flag:{self.yield_flag_path}"
            self._stop_event.set()
            return True, self._stop_reason
        if self.max_wall_minutes is not None:
            elapsed_min = (time.monotonic() - self._t0) / 60.0
            if elapsed_min >= self.max_wall_minutes:
                with self._lock:
                    self._stop_reason = f"max_wall_minutes_reached:{elapsed_min:.2f}>={self.max_wall_minutes:.2f}"
                self._stop_event.set()
                return True, self._stop_reason
        return False, None

    @property
    def stop_reason(self) -> Optional[str]:
        with self._lock:
            return self._stop_reason

    def close(self) -> None:
        self._stop_event.set()
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=2.0)
            self._bg_thread = None
        if self._signals_installed:
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._signals_installed = False


# ---------------------------------------------------------------------------
# Millisecond-Level NVML Power / Energy / VRAM Sampler (Physical-GPU Pinned)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPUSamplePoint:
    t_mono_s: float
    physical_gpu_index: int
    power_watts: float
    vram_used_mib: float
    vram_total_mib: float
    gpu_util_pct: float
    mem_util_pct: float
    temp_c: float


@dataclass(frozen=True)
class EnergyWindowSummary:
    physical_gpu_index: int
    backend: str
    n_samples: int
    duration_sec: float
    total_energy_joules: float
    dynamic_energy_joules: float
    idle_power_watts: float
    mean_power_watts: float
    p95_power_watts: float
    peak_power_watts: float
    peak_vram_used_mib: float
    vram_total_mib: float
    mean_gpu_util_pct: float
    peak_gpu_util_pct: float


class MockNVMLBackend:
    """Deterministic pure-CPU mock GPU telemetry generator (zero GPU / zero driver calls).

    Allows `--dry-run` and `pytest` to exercise millisecond sampling, trapezoidal energy
    integration, and 22 GB vs 11 GB VRAM pressure curves with 100% analytical precision.
    """

    def __init__(
        self,
        physical_gpu_index: int = 1,
        vram_total_mib: float = 22528.0,
        idle_power_watts: float = 28.0,
    ) -> None:
        self.physical_gpu_index = int(physical_gpu_index)
        self.vram_total_mib = float(vram_total_mib)
        self.idle_power_watts = float(idle_power_watts)
        self._lock = threading.Lock()
        self._active_power_watts = float(idle_power_watts)
        self._vram_used_mib = 320.0
        self._gpu_util_pct = 0.0
        self._mem_util_pct = 1.5
        self._temp_c = 39.0
        self._power_fn: Optional[Callable[[float], float]] = None
        self._t_ref = time.monotonic()

    def set_synthetic_load(
        self,
        *,
        power_watts: float,
        vram_used_mib: float,
        gpu_util_pct: float,
        mem_util_pct: float = 35.0,
        temp_c: float = 62.0,
    ) -> None:
        with self._lock:
            self._active_power_watts = float(power_watts)
            self._vram_used_mib = float(vram_used_mib)
            self._gpu_util_pct = float(gpu_util_pct)
            self._mem_util_pct = float(mem_util_pct)
            self._temp_c = float(temp_c)

    def set_analytical_power_curve(self, fn: Optional[Callable[[float], float]], t_ref: Optional[float] = None) -> None:
        with self._lock:
            self._power_fn = fn
            if t_ref is not None:
                self._t_ref = float(t_ref)

    def read_sample(self, now_mono: Optional[float] = None) -> GPUSamplePoint:
        t_s = float(now_mono if now_mono is not None else time.monotonic())
        with self._lock:
            pwr = self._power_fn(t_s - self._t_ref) if self._power_fn is not None else self._active_power_watts
            return GPUSamplePoint(
                t_mono_s=t_s,
                physical_gpu_index=self.physical_gpu_index,
                power_watts=max(0.0, float(pwr)),
                vram_used_mib=self._vram_used_mib,
                vram_total_mib=self.vram_total_mib,
                gpu_util_pct=self._gpu_util_pct,
                mem_util_pct=self._mem_util_pct,
                temp_c=self._temp_c,
            )


class _RealPyNVMLBackend:
    """Real NVML backend strictly pinned to a single physical GPU index (`nvmlDeviceGetHandleByIndex`)."""

    def __init__(self, physical_gpu_index: int) -> None:
        import pynvml

        self._nvml = pynvml
        self._nvml.nvmlInit()
        self.physical_gpu_index = int(physical_gpu_index)
        # ONLY acquire handle for the permitted physical GPU index — never touch forbidden indices!
        self._handle = self._nvml.nvmlDeviceGetHandleByIndex(self.physical_gpu_index)

    def read_sample(self, now_mono: Optional[float] = None) -> GPUSamplePoint:
        t_s = float(now_mono if now_mono is not None else time.monotonic())
        pwr_mw = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle))
        mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
        try:
            temp = float(self._nvml.nvmlDeviceGetTemperature(self._handle, self._nvml.NVML_TEMPERATURE_GPU))
        except Exception:
            temp = 0.0
        return GPUSamplePoint(
            t_mono_s=t_s,
            physical_gpu_index=self.physical_gpu_index,
            power_watts=pwr_mw / 1000.0,
            vram_used_mib=float(mem.used) / (1024.0 * 1024.0),
            vram_total_mib=float(mem.total) / (1024.0 * 1024.0),
            gpu_util_pct=float(util.gpu),
            mem_util_pct=float(util.memory),
            temp_c=temp,
        )

    def close(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass


class _NvidiaSmiFallbackBackend:
    """Subprocess `nvidia-smi --id=<physical_gpu_index>` fallback when `pynvml` is absent."""

    def __init__(self, physical_gpu_index: int) -> None:
        self.physical_gpu_index = int(physical_gpu_index)

    def read_sample(self, now_mono: Optional[float] = None) -> GPUSamplePoint:
        t_s = float(now_mono if now_mono is not None else time.monotonic())
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={self.physical_gpu_index}",
                "--query-gpu=power.draw,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]

        def _f(s: str) -> float:
            try:
                return float(s)
            except ValueError:
                return 0.0

        return GPUSamplePoint(
            t_mono_s=t_s,
            physical_gpu_index=self.physical_gpu_index,
            power_watts=_f(parts[0]),
            vram_used_mib=_f(parts[1]),
            vram_total_mib=_f(parts[2]),
            gpu_util_pct=_f(parts[3]),
            mem_util_pct=_f(parts[4]),
            temp_c=_f(parts[5]) if len(parts) > 5 else 0.0,
        )


def integrate_trapezoidal_joules(
    samples: Sequence[GPUSamplePoint],
    idle_power_watts: float = 0.0,
) -> tuple[float, float, float]:
    """Integrate `P(t) dt` over ordered `(t_mono_s, power_watts)` samples via Trapezoidal Rule.

    Returns `(total_joules, dynamic_joules_above_idle, duration_sec)`.
    """
    if len(samples) < 2:
        return 0.0, 0.0, 0.0
    ordered = sorted(samples, key=lambda s: s.t_mono_s)
    total_j = 0.0
    dyn_j = 0.0
    idle_w = max(0.0, float(idle_power_watts))
    for a, b in zip(ordered[:-1], ordered[1:]):
        dt = max(0.0, b.t_mono_s - a.t_mono_s)
        total_j += 0.5 * (a.power_watts + b.power_watts) * dt
        da = max(0.0, a.power_watts - idle_w)
        db = max(0.0, b.power_watts - idle_w)
        dyn_j += 0.5 * (da + db) * dt
    dur = max(0.0, ordered[-1].t_mono_s - ordered[0].t_mono_s)
    return total_j, dyn_j, dur


class NVMLPowerEnergySampler:
    """Thread-safe millisecond GPU power/energy/VRAM sampler with strict physical GPU fencing."""

    def __init__(
        self,
        *,
        physical_gpu_index: int = 1,
        forbidden_physical_gpus: Sequence[int] = (0,),
        sample_interval_ms: float = 20.0,
        dry_run: bool = True,
        mock_backend: Optional[MockNVMLBackend] = None,
        vram_total_mib_hint: float = 22528.0,
    ) -> None:
        self.physical_gpu_index = int(physical_gpu_index)
        self.forbidden_physical_gpus = tuple(int(x) for x in forbidden_physical_gpus)
        if self.physical_gpu_index in self.forbidden_physical_gpus:
            raise HardwareIsolationError(
                f"NVML sampler refused: physical_gpu_index={self.physical_gpu_index} "
                f"is in forbidden_physical_gpus={self.forbidden_physical_gpus}!"
            )
        self.sample_interval_sec = max(0.005, float(sample_interval_ms) / 1000.0)
        self.dry_run = bool(dry_run)
        self._samples: list[GPUSamplePoint] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.idle_power_watts: float = 28.0

        if self.dry_run:
            self.backend_name = "mock_cpu"
            self._backend: Any = mock_backend or MockNVMLBackend(
                physical_gpu_index=self.physical_gpu_index,
                vram_total_mib=vram_total_mib_hint,
            )
            self.idle_power_watts = float(self._backend.idle_power_watts)
        else:
            try:
                self._backend = _RealPyNVMLBackend(self.physical_gpu_index)
                self.backend_name = "pynvml"
            except Exception:
                self._backend = _NvidiaSmiFallbackBackend(self.physical_gpu_index)
                self.backend_name = "nvidia_smi_fallback"

    @property
    def mock_backend(self) -> Optional[MockNVMLBackend]:
        return self._backend if isinstance(self._backend, MockNVMLBackend) else None

    def calibrate_idle_power(self, n_reads: int = 5, sleep_sec: float = 0.02) -> float:
        vals: list[float] = []
        for _ in range(max(1, n_reads)):
            pt = self._backend.read_sample()
            vals.append(pt.power_watts)
            if not self.dry_run and sleep_sec > 0:
                time.sleep(sleep_sec)
        self.idle_power_watts = sum(vals) / len(vals)
        return self.idle_power_watts

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self.record_instant_sample()
        self._thread = threading.Thread(target=self._poll_loop, name=f"nvml_gpu{self.physical_gpu_index}", daemon=True)
        self._thread.start()

    def record_instant_sample(self, now_mono: Optional[float] = None) -> GPUSamplePoint:
        pt = self._backend.read_sample(now_mono=now_mono)
        with self._lock:
            self._samples.append(pt)
            # Cap history to ~200k points (~66 min @ 50Hz) to bound RSS
            if len(self._samples) > 200_000:
                self._samples = self._samples[-150_000:]
        return pt

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.sample_interval_sec):
            try:
                self.record_instant_sample()
            except Exception:
                pass

    def mark_time(self) -> float:
        pt = self.record_instant_sample()
        return pt.t_mono_s

    def summarize_window(self, t_start: float, t_end: Optional[float] = None) -> EnergyWindowSummary:
        if t_end is None:
            t_end = self.mark_time()
        with self._lock:
            win = [s for s in self._samples if t_start - 1e-6 <= s.t_mono_s <= t_end + 1e-6]
        if len(win) < 2:
            pt = self._backend.read_sample(now_mono=t_end)
            if not win:
                pt0 = GPUSamplePoint(
                    t_mono_s=t_start,
                    physical_gpu_index=pt.physical_gpu_index,
                    power_watts=pt.power_watts,
                    vram_used_mib=pt.vram_used_mib,
                    vram_total_mib=pt.vram_total_mib,
                    gpu_util_pct=pt.gpu_util_pct,
                    mem_util_pct=pt.mem_util_pct,
                    temp_c=pt.temp_c,
                )
                win = [pt0, pt]
            else:
                win = [win[0], pt]

        total_j, dyn_j, dur_s = integrate_trapezoidal_joules(win, idle_power_watts=self.idle_power_watts)
        pwrs = sorted(s.power_watts for s in win)
        p95_idx = min(len(pwrs) - 1, int(math.floor(0.95 * (len(pwrs) - 1))))
        return EnergyWindowSummary(
            physical_gpu_index=self.physical_gpu_index,
            backend=self.backend_name,
            n_samples=len(win),
            duration_sec=dur_s,
            total_energy_joules=total_j,
            dynamic_energy_joules=dyn_j,
            idle_power_watts=self.idle_power_watts,
            mean_power_watts=sum(pwrs) / len(pwrs),
            p95_power_watts=pwrs[p95_idx],
            peak_power_watts=max(pwrs),
            peak_vram_used_mib=max(s.vram_used_mib for s in win),
            vram_total_mib=max(s.vram_total_mib for s in win),
            mean_gpu_util_pct=sum(s.gpu_util_pct for s in win) / len(win),
            peak_gpu_util_pct=max(s.gpu_util_pct for s in win),
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if hasattr(self._backend, "close"):
            self._backend.close()
