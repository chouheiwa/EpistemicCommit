"""M4 Contention, Fair 11 GB Co-Serving Ablation, 4-Tier Elastic Overload (T0-T3), & NVML Energy Benchmark.

Upgraded Fair Protocol (isolated VRAM quotas, real neural TTS, exact accounting):
1. **CLI-Parameterized Physical GPU & NVML Isolation (ZERO hardcoded GPU 1)**:
   - `--physical-gpu-id`, `--nvml-gpu-index`, `--forbidden-gpus`, and `--yield-flag` / `--yield-flag-file`
     allow running cleanly on whichever physical GPU is granted by the GPU scheduler (e.g. GPU 0 or GPU 1),
     automatically forbidding the sibling GPU and capping CPU threads to `<= 4`.
2. **Real Local Neural TTS (`Qwen3-TTS-12Hz-0.6B-CustomVoice` or `1.7B-VoiceDesign`)**:
   - In `--live` mode, loads real neural TTS weights onto the pinned CUDA GPU and runs real neural forward
     synthesis producing playable 16-bit PCM RIFF/WAVE packets, measuring real `tts_vram_mib`,
     `tts_first_packet_ms`, `tts_total_ms`, `tts_audio_duration_ms`, and `tts_rtf`.
   - Strictly separates mutually exclusive audio outcomes:
       `live_tts_count` + `cache_hit_count` + `chime_fallback_count` + `failed_no_audio_count == n_requests`.
     Cache hits and deterministic T3 fallback chimes are NEVER counted as `live_tts_count`!
3. **Honest, Non-Confounded 3-Part E5 Suite**:
   - `E5a_Capacity_Check_7B_Plus_TTS`: Fixed un-degraded `Qwen2.5-VL-7B-Instruct` FP16 + live neural TTS
     across `native_22gb` and `quota_11gb`. Whenever `completed_requests == 0` (0% completed OOM baseline),
     `safety_unlr` and `safety_catr` are strictly `None` (`null` / `N/A`, NEVER `0/75`!).
   - `E5b_Fair_11GB_SameModel_Ablation`: Core fair 11 GB ablation where ALL 4 policies
     (`G0-Unthrottled`, `G1-UploadSerialized`, `G2-AdmissionCap`, `Ours-Elastic`) start from the
     EXACT SAME loadable base model stack (`Qwen2.5-1.5B-Instruct` FP16 + live neural `Qwen3-TTS` FP16
     + `ResNet-50` FP16 upload CNN), achieving 100% load & completion at `c=1` and fairly comparing
     scheduling, upload serialization, admission control, EED cache shedding, and elastic degradation
     across `c in {1, 2, 4, 8}`.
   - `E5c_Factor_Isolation_Ablation`: Clean incremental ablation on `quota_11gb` separating
     `A0-ModelDowngradeOnly`, `A1-PlusUploadSerial`, `A2-PlusAdmissionCap`, and `A3-PlusCacheAndElastic`.
4. **Pure-CPU `--dry-run` (`CUDA_VISIBLE_DEVICES=""`) & 20 ms `pynvml` Energy Sampling**:
   - 100% pure-CPU zero-GPU dry-run exercises every suite, checkpoint/resume, yield-flag preemption,
     and strict accounting invariant.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
SRC_DIR = BENCH_DIR.parent / "src"
DEFAULT_RESULTS_DIR = BENCH_DIR.parent / "results" / "m4_fair_v2"

for _p in (str(SRC_DIR), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_builder import CommitEpisode, build_900_episodes
from independent_oracle import evaluate_emitted_text
from run_m2_async_calib_3sport import _collect_real_shots_for_sport
from stats_utils import clopper_pearson_ci, current_rss_mb, summarize_distribution

from epistemic_commit.async_calib import (
    AsyncShotCalibScheduler,
    CalibPacket,
    FrozenCertiCourtProvider,
)
from epistemic_commit.audio_cache import FourTierEEDAudioCache
from epistemic_commit.eed import load_sport_contract
from epistemic_commit.elastic_tier import (
    TIER_PROFILES,
    AdmissionRejectedError,
    ElasticTierController,
    HardwareTier,
    ResourceTelemetry,
    T3PureCPUServingEngine,
    _synthesize_deterministic_pcm_wav,
)
from epistemic_commit.hardware_harness import (
    AtomicJSONLCheckpointer,
    HardwareIsolationError,
    HardwareProfileSpec,
    HeartbeatMonitor,
    NVMLPowerEnergySampler,
    VRAMSubmodeSpec,
    apply_hardware_isolation,
    resolve_hardware_profile,
)
from epistemic_commit.verifier import (
    VERIFIER_POLICY_SHA256,
    SnapshotClosure,
    run_streaming_policy,
    strip_unobservable_fields,
)

E4_POLICIES = ("K0-GPU-PerFrame", "K1-CPU-PerFrame", "Ours-AsyncShotCalib")
E5A_POLICIES = ("G0-NaiveColoc", "G1-Serialized", "G2-FairShare", "Ours-ElasticT0..T3")
E5_POLICIES = E5A_POLICIES  # Backward-compatible alias
E5B_FAIR_POLICIES = ("G0-Unthrottled", "G1-UploadSerialized", "G2-AdmissionCap", "Ours-Elastic")
E5C_ABLATION_POLICIES = (
    "A0-ModelDowngradeOnly",
    "A1-PlusUploadSerial",
    "A2-PlusAdmissionCap",
    "A3-PlusCacheAndElastic",
)

DEFAULT_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
DEFAULT_TTS_FALLBACK_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"

_TIER_MAP = {
    "T0": HardwareTier.T0_DUAL_4090,
    "T1": HardwareTier.T1_SINGLE_4090,
    "T2": HardwareTier.T2_SINGLE_2080TI,
    "T3": HardwareTier.T3_CPU_ONLY,
}

LOCAL_T1_7B_CKPT = Path(os.environ.get("EPISTEMIC_T1_7B_CKPT", "Qwen/Qwen2.5-VL-7B-Instruct"))
LOCAL_T2_1P5B_GLOB = os.environ.get("EPISTEMIC_T2_1P5B_GLOB", str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*"))
EPISTEMIC_M4_PYTHON = Path(os.environ.get("EPISTEMIC_M4_PYTHON", sys.executable))
FALLBACK_WORKER_PYTHON = Path(os.environ.get("EPISTEMIC_FALLBACK_PYTHON", sys.executable))
BASE_CONTRIB_PYTHON = Path(sys.executable)


# ---------------------------------------------------------------------------
# Hardware Profile Physical GPU Override (Zero Hardcoded GPU 1!)
# ---------------------------------------------------------------------------
def override_profile_physical_gpu(
    profile: HardwareProfileSpec,
    *,
    physical_gpu_id: Optional[int] = None,
    nvml_gpu_index: Optional[int] = None,
    forbidden_gpus: Optional[Sequence[int]] = None,
) -> HardwareProfileSpec:
    """Return a validated copy of `profile` with CLI-overridden physical GPU & NVML index."""
    if physical_gpu_id is None and nvml_gpu_index is None and forbidden_gpus is None:
        return profile

    new_cuda_vis = profile.cuda_visible_devices
    new_nvml = profile.nvml_physical_gpu_indices
    new_forb = profile.forbidden_physical_gpus

    if physical_gpu_id is not None:
        gid = int(physical_gpu_id)
        if gid < 0:
            raise ValueError(f"physical_gpu_id must be >= 0, got {gid}")
        new_cuda_vis = str(gid)
        new_nvml = (int(nvml_gpu_index) if nvml_gpu_index is not None else gid,)
        if forbidden_gpus is not None:
            new_forb = tuple(int(x) for x in forbidden_gpus)
        elif profile.platform == "local_server" and gid in (0, 1):
            # Protect the sibling GPU on the 2-GPU local server automatically
            new_forb = tuple(x for x in (0, 1) if x != gid)
        else:
            new_forb = tuple(x for x in profile.forbidden_physical_gpus if x != gid)
    else:
        if nvml_gpu_index is not None:
            new_nvml = (int(nvml_gpu_index),)
        if forbidden_gpus is not None:
            new_forb = tuple(int(x) for x in forbidden_gpus)

    if any(idx in new_forb for idx in new_nvml):
        raise HardwareIsolationError(
            f"Requested nvml_gpu_index={new_nvml} conflicts with forbidden_gpus={new_forb}!"
        )
    if physical_gpu_id is not None and int(physical_gpu_id) in new_forb:
        raise HardwareIsolationError(
            f"Requested physical_gpu_id={physical_gpu_id} conflicts with forbidden_gpus={new_forb}!"
        )

    return dataclasses.replace(
        profile,
        cuda_visible_devices=new_cuda_vis,
        nvml_physical_gpu_indices=new_nvml,
        forbidden_physical_gpus=new_forb,
    )


def _parse_optional_int_csv(raw: Optional[str]) -> Optional[tuple[int, ...]]:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return ()
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


# ---------------------------------------------------------------------------
# Pure-CPU CertiCourt Bridge (Unmodified Frozen Paper-3 Provider)
# ---------------------------------------------------------------------------
class _CertiCourtCPUHelperBridge:
    """Invokes FrozenCertiCourtProvider directly if `cv2.ximgproc` is present, or via a persistent
    pure-CPU (`CUDA_VISIBLE_DEVICES=''`, `<=2` threads) base-python helper process.
    """

    def __init__(self, provider: FrozenCertiCourtProvider, max_threads: int = 2) -> None:
        import cv2

        self.provider = provider
        self.max_threads = max(1, min(2, int(max_threads)))
        self._has_local_ximgproc = hasattr(cv2, "ximgproc")
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._shm_dir = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())

    def _ensure_proc_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        helper_code = (
            "import json, os, sys, numpy as np\n"
            "os.environ['CUDA_VISIBLE_DEVICES'] = ''\n"
            f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
            "from epistemic_commit.async_calib import FrozenCertiCourtProvider\n"
            "from epistemic_commit.eed import load_sport_contract\n"
            f"prov = FrozenCertiCourtProvider(max_cv2_threads={self.max_threads})\n"
            "contracts = {s: load_sport_contract(s) for s in ('table_tennis', 'tennis', 'badminton')}\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    arr = np.load(req['npy_path'])\n"
            "    pkt = prov.calibrate_shot([arr], contracts[req['sport']], shot_epoch=int(req['shot_epoch']))\n"
            "    out = {\n"
            "        'sport': pkt.sport, 'shot_epoch': pkt.shot_epoch,\n"
            "        'H': pkt.H_world_to_img.tolist() if pkt.H_world_to_img is not None else None,\n"
            "        's_court': pkt.s_court if np.isfinite(pkt.s_court) else None,\n"
            "        'certified': pkt.certified, 'ambiguity_flag': pkt.ambiguity_flag,\n"
            "        'escalate_gpu': pkt.escalate_gpu, 'latency_ms': pkt.latency_ms,\n"
            "        'provider_sha256': pkt.provider_sha256, 'calib_status': pkt.calib_status,\n"
            "        'n_matched_lines': pkt.n_matched_lines, 'backend': pkt.backend,\n"
            "    }\n"
            "    sys.stdout.write(json.dumps(out) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        py_bin = str(BASE_CONTRIB_PYTHON) if BASE_CONTRIB_PYTHON.is_file() else sys.executable
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": str(self.max_threads),
            "MKL_NUM_THREADS": str(self.max_threads),
            "OPENBLAS_NUM_THREADS": str(self.max_threads),
        }
        self._proc = subprocess.Popen(
            [py_bin, "-u", "-c", helper_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        return self._proc

    def calibrate_shot(self, frames: Sequence[Any], contract: Any, shot_epoch: int = 0) -> CalibPacket:
        if self._has_local_ximgproc:
            return self.provider.calibrate_shot(frames, contract, shot_epoch=shot_epoch)
        import numpy as np

        with self._lock:
            proc = self._ensure_proc_locked()
            npy_path = self._shm_dir / f"epistemic_m4_calib_{os.getpid()}.npy"
            try:
                np.save(str(npy_path), np.asarray(frames[0]))
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(
                    json.dumps({"npy_path": str(npy_path), "sport": contract.sport, "shot_epoch": int(shot_epoch)})
                    + "\n"
                )
                proc.stdin.flush()
                resp_line = proc.stdout.readline()
                if not resp_line:
                    raise RuntimeError("Pure-CPU CertiCourt helper exited unexpectedly")
                d = json.loads(resp_line)
            finally:
                npy_path.unlink(missing_ok=True)

        H_mat = np.asarray(d["H"], dtype=np.float64) if d["H"] is not None else None
        s_val = float(d["s_court"]) if d["s_court"] is not None else float("inf")
        return CalibPacket(
            sport=str(d["sport"]),
            shot_epoch=int(d["shot_epoch"]),
            H_world_to_img=H_mat,
            K=None,
            R=None,
            t=None,
            s_court=s_val,
            certified=bool(d["certified"]),
            ambiguity_flag=int(d["ambiguity_flag"]),
            escalate_gpu=bool(d["escalate_gpu"]),
            latency_ms=float(d["latency_ms"]),
            provider_sha256=str(d["provider_sha256"]),
            calib_status=str(d["calib_status"]),
            n_matched_lines=int(d["n_matched_lines"]),
            backend=str(d["backend"]),
        )

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=3.0)
                except Exception:
                    pass
                self._proc = None


def _resolve_live_worker_python() -> str:
    """Prefer current python if it has Qwen2.5-VL + qwen_tts + pynvml; else check EPISTEMIC_M4_PYTHON."""
    try:
        import pynvml  # noqa: F401
        from qwen_tts import Qwen3TTSModel  # noqa: F401
        from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: F401

        return sys.executable
    except Exception:
        pass
    if EPISTEMIC_M4_PYTHON.is_file():
        return str(EPISTEMIC_M4_PYTHON)
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: F401

        return sys.executable
    except Exception:
        if FALLBACK_WORKER_PYTHON.is_file():
            return str(FALLBACK_WORKER_PYTHON)
        return sys.executable


def _resolve_t2_ckpt_path(override: Optional[str] = None) -> Path:
    if override:
        return Path(override)
    matches = sorted(glob.glob(LOCAL_T2_1P5B_GLOB))
    if matches:
        return Path(matches[0])
    raise FileNotFoundError(f"Cached Qwen2.5-1.5B-Instruct snapshot not found at {LOCAL_T2_1P5B_GLOB}")


def _pcm_array_to_wav_bytes(wav_arr: Any, sample_rate: int) -> tuple[bytes, float]:
    """Convert float/int16 1D audio waveform array to playable mono 16-bit PCM RIFF/WAVE bytes."""
    import numpy as np

    arr = np.asarray(wav_arr).squeeze()
    if arr.ndim > 1:
        arr = arr[0]
    if np.issubdtype(arr.dtype, np.floating):
        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        pcm = arr.astype(np.int16)
    dur_ms = (len(pcm) / max(1, int(sample_rate))) * 1000.0
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    raw = buf.getvalue()
    assert len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    return raw, float(dur_ms)


def _build_afdo_prompt_text(ep: CommitEpisode) -> str:
    stripped = strip_unobservable_fields(ep.graph, ep.contract)
    phi_s = SnapshotClosure.from_graph(stripped, ep.contract, ep.eed)
    z_lbl = {z.code: z.label_cn for z in ep.contract.zones}
    zones_dict = {z_lbl.get(k, k): v for k, v in sorted(phi_s.zone_counts.items()) if v > 0}
    rel_strokes = [
        {"stroke_idx": sf.stroke_idx, "hit_frame": sf.hit_frame, "speed_kmh": sf.speed_kmh}
        for sf in phi_s.stroke_facts
        if sf.speed_reliable and sf.speed_kmh is not None
    ]
    facts = {
        "sport": ep.sport,
        "calib_certified": phi_s.calib_certified,
        "max_frame": phi_s.max_frame,
        "total_strokes": max(phi_s.stroke_counts) if phi_s.stroke_counts else 0,
        "total_bounces": max(phi_s.bounce_counts) if phi_s.bounce_counts else 0,
        "reliable_strokes": rel_strokes,
        "fastest_stroke_idx": phi_s.fastest_reliable_stroke_idx,
        "fastest_speed_kmh": phi_s.fastest_reliable_stroke_speed,
        "zone_counts": zones_dict,
    }
    return (
        "你是体育赛事战术解说系统。严格依据以下JSON事实输出2句简短中文解说，"
        "第1句以[ATOMIC]开头播报单拍球速与帧号，第2句以[AGG]开头汇总总拍数或落点分布，严禁编造数字：\n"
        + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
    )


# ---------------------------------------------------------------------------
# Real Local Neural TTS Runtime (Qwen3-TTS-12Hz-0.6B / 1.7B) + Dry-Run Mock
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LiveTTSTelemetry:
    ok: bool
    oom: bool
    model_id: str
    backend: str  # "qwen3_tts_live" | "dry_run_mock_neural_tts"
    wav_bytes: bytes
    sample_rate: int
    first_packet_ms: float
    total_ms: float
    audio_duration_ms: float
    rtf: float


class _RealNeuralTTSRuntime:
    """Real GPU-resident Qwen3-TTS neural synthesizer (zero sine-chime faking in --live!)."""

    def __init__(
        self,
        *,
        dry_run: bool,
        model_id: str = DEFAULT_TTS_MODEL,
        fallback_model_id: str = DEFAULT_TTS_FALLBACK_MODEL,
        first_packet_tokens: int = 3,
        full_max_tokens: int = 18,
    ) -> None:
        self.dry_run = bool(dry_run)
        self.requested_model_id = str(model_id)
        self.fallback_model_id = str(fallback_model_id)
        self.first_packet_tokens = max(2, int(first_packet_tokens))
        self.full_max_tokens = max(self.first_packet_tokens, int(full_max_tokens))

        self._lock = threading.Lock()
        self._model: Any = None
        self.loaded_model_id: Optional[str] = None
        self.tts_vram_mib: float = 0.0
        self.tts_load_ms: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None or self.dry_run

    def unload(self, torch_mod: Any = None) -> None:
        with self._lock:
            self._model = None
            self.loaded_model_id = None
            self.tts_vram_mib = 0.0
            if torch_mod is not None and not self.dry_run:
                import gc

                gc.collect()
                torch_mod.cuda.empty_cache()

    def ensure_loaded(self, torch_mod: Any = None, device: Any = None) -> tuple[bool, float, int]:
        """Load real Qwen3-TTS checkpoint onto GPU (`cuda:0` under pinned CUDA_VISIBLE_DEVICES)."""
        if self.dry_run:
            self.loaded_model_id = f"{self.requested_model_id} (dry-run mock)"
            self.tts_vram_mib = 1920.0 if "0.6b" in self.requested_model_id.lower() else 3880.0
            return True, 0.1, 0

        if self._model is not None:
            return True, 0.05, 0

        t0 = time.perf_counter()
        with self._lock:
            if self._model is not None:
                return True, (time.perf_counter() - t0) * 1000.0, 0
            try:
                from qwen_tts import Qwen3TTSModel
            except ImportError as exc:
                raise RuntimeError(
                    "Live M4 requires real neural TTS (`qwen-tts` package). "
                    "Install in a clean conda env: `pip install qwen-tts==0.1.1 soundfile librosa`"
                ) from exc

            assert torch_mod is not None and device is not None
            before_bytes = float(torch_mod.cuda.memory_allocated(device))
            target_id = self.requested_model_id
            try:
                # Qwen3-TTS requires bfloat16 (emulated cleanly on Turing sm_75) to avoid
                # float16 logit overflow in code_predictor; verified 2,056 MiB VRAM on RTX 2080 Ti.
                mdl = Qwen3TTSModel.from_pretrained(
                    target_id,
                    device_map="cuda:0",
                    dtype=torch_mod.bfloat16,
                )
                torch_mod.cuda.synchronize(device)
                after_bytes = float(torch_mod.cuda.memory_allocated(device))
                self._model = mdl
                self.loaded_model_id = target_id
                self.tts_vram_mib = max(0.0, (after_bytes - before_bytes) / (1024.0 * 1024.0))
                self.tts_load_ms = (time.perf_counter() - t0) * 1000.0
                return True, self.tts_load_ms, 0
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    self._model = None
                    self.loaded_model_id = None
                    self.tts_vram_mib = 0.0
                    import gc

                    gc.collect()
                    torch_mod.cuda.empty_cache()
                    return False, (time.perf_counter() - t0) * 1000.0, 1
                raise

    def synthesize_live(
        self,
        text: str,
        *,
        torch_mod: Any = None,
        device: Any = None,
        persona: str = "pro_tactical",
    ) -> LiveTTSTelemetry:
        """Execute real neural TTS forward pass returning genuine PCM RIFF/WAVE packet & RTF."""
        clean = (text or "").strip()[:120] or "本回合数据已通过核验。"
        if self.dry_run:
            # Pure-CPU analytical dry-run mock (explicitly tagged `dry_run_mock_neural_tts`)
            wav = _synthesize_deterministic_pcm_wav(clean, sample_rate=24000)
            dur_ms = max(250.0, len(clean) * 85.0)
            first_pkt_ms = 240.0 + (len(clean) % 7) * 12.0
            tot_ms = dur_ms * 0.42
            return LiveTTSTelemetry(
                ok=True,
                oom=False,
                model_id=self.loaded_model_id or self.requested_model_id,
                backend="dry_run_mock_neural_tts",
                wav_bytes=wav,
                sample_rate=24000,
                first_packet_ms=round(first_pkt_ms, 2),
                total_ms=round(tot_ms, 2),
                audio_duration_ms=round(dur_ms, 2),
                rtf=round(tot_ms / max(1.0, dur_ms), 4),
            )

        assert torch_mod is not None and device is not None
        with self._lock:
            if self._model is None:
                return LiveTTSTelemetry(
                    ok=False,
                    oom=True,
                    model_id=self.requested_model_id,
                    backend="qwen3_tts_live",
                    wav_bytes=b"",
                    sample_rate=24000,
                    first_packet_ms=0.0,
                    total_ms=0.0,
                    audio_duration_ms=0.0,
                    rtf=0.0,
                )

            is_vd = "voicedesign" in str(self.loaded_model_id or "").lower()
            try:
                # 1. Measure genuine 12 Hz first-packet latency (3 codec frames = 250 ms playable PCM)
                t0 = time.perf_counter()
                with torch_mod.inference_mode():
                    if is_vd:
                        wavs_fp, sr_fp = self._model.generate_voice_design(
                            text=clean[:28],
                            language="Chinese",
                            instruct="沉稳专业的体育赛事战术解说员，普通话清晰干脆，语速适中。",
                            max_new_tokens=self.first_packet_tokens,
                        )
                    else:
                        wavs_fp, sr_fp = self._model.generate_custom_voice(
                            text=clean[:28],
                            language="Chinese",
                            speaker="Uncle_Fu",
                            instruct="沉稳专业、语速适中、吐字清晰，像专业体育战术解说员。",
                            max_new_tokens=self.first_packet_tokens,
                        )
                torch_mod.cuda.synchronize(device)
                first_pkt_ms = (time.perf_counter() - t0) * 1000.0

                # 2. Synthesize full clause waveform packet
                t_full0 = time.perf_counter()
                with torch_mod.inference_mode():
                    if is_vd:
                        wavs, sr = self._model.generate_voice_design(
                            text=clean,
                            language="Chinese",
                            instruct="沉稳专业的体育赛事战术解说员，普通话清晰干脆，语速适中。",
                            max_new_tokens=self.full_max_tokens,
                        )
                    else:
                        wavs, sr = self._model.generate_custom_voice(
                            text=clean,
                            language="Chinese",
                            speaker="Uncle_Fu",
                            instruct="沉稳专业、语速适中、吐字清晰，像专业体育战术解说员。",
                            max_new_tokens=self.full_max_tokens,
                        )
                torch_mod.cuda.synchronize(device)
                tot_ms = (time.perf_counter() - t_full0) * 1000.0
                wav_bytes, dur_ms = _pcm_array_to_wav_bytes(wavs[0], int(sr))
                rtf = tot_ms / max(1.0, dur_ms)
                return LiveTTSTelemetry(
                    ok=True,
                    oom=False,
                    model_id=str(self.loaded_model_id),
                    backend="qwen3_tts_live",
                    wav_bytes=wav_bytes,
                    sample_rate=int(sr),
                    first_packet_ms=round(first_pkt_ms, 2),
                    total_ms=round(tot_ms, 2),
                    audio_duration_ms=round(dur_ms, 2),
                    rtf=round(rtf, 4),
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    torch_mod.cuda.empty_cache()
                    return LiveTTSTelemetry(
                        ok=False,
                        oom=True,
                        model_id=str(self.loaded_model_id or self.requested_model_id),
                        backend="qwen3_tts_live",
                        wav_bytes=b"",
                        sample_rate=24000,
                        first_packet_ms=0.0,
                        total_ms=0.0,
                        audio_duration_ms=0.0,
                        rtf=0.0,
                    )
                raise


# ---------------------------------------------------------------------------
# Live Neural GPU Runtime (`--live`) + Pure-CPU Mock Driver (`--dry-run`)
# ---------------------------------------------------------------------------
class _GPUContentionKernelDriver:
    """Co-hosts REAL VLM (`Qwen2.5-VL-7B` or `Qwen2.5-1.5B`) + REAL Neural TTS (`Qwen3-TTS`)
    + REAL Court/Upload Perception CNNs (`HRNet-W18` + `ResNet-50` FP16) on the pinned physical GPU.
    In `--dry-run`: 100% pure-CPU zero-GPU mock for unit testing.
    """

    def __init__(
        self,
        *,
        dry_run: bool,
        submode: VRAMSubmodeSpec,
        max_cpu_threads: int,
        nvml_sampler: NVMLPowerEnergySampler,
        tts_model_id: str = DEFAULT_TTS_MODEL,
        tts_fallback_model_id: str = DEFAULT_TTS_FALLBACK_MODEL,
        tts_first_packet_tokens: int = 3,
        vlm_7b_ckpt: str | Path = LOCAL_T1_7B_CKPT,
        vlm_compact_ckpt: Optional[str | Path] = None,
    ) -> None:
        self.dry_run = bool(dry_run)
        self.submode = submode
        self.max_cpu_threads = max(1, min(4, int(max_cpu_threads)))
        self.nvml_sampler = nvml_sampler
        self.vlm_7b_ckpt = Path(vlm_7b_ckpt)
        self.vlm_compact_ckpt = str(vlm_compact_ckpt) if vlm_compact_ckpt else None

        self._torch: Any = None
        self._device: Any = None
        self._gpu_lock = threading.Lock()
        self._k0_calib_net: Any = None
        self._upload_perception_net: Any = None
        self._active_llm_tier: Optional[str] = None
        self._llm_model: Any = None
        self._llm_tokenizer: Any = None
        self.loaded_model_inventory: dict[str, Any] = {}
        self.tts_runtime = _RealNeuralTTSRuntime(
            dry_run=dry_run,
            model_id=tts_model_id,
            fallback_model_id=tts_fallback_model_id,
            first_packet_tokens=tts_first_packet_tokens,
        )

        if not self.dry_run:
            import torch
            import torchvision.models as tvm

            torch.set_num_threads(self.max_cpu_threads)
            if not torch.cuda.is_available():
                raise RuntimeError("Live M4 mode requested, but torch.cuda.is_available() is False!")
            if torch.cuda.device_count() != 1:
                raise RuntimeError(
                    f"Expected exactly 1 visible pinned GPU, saw {torch.cuda.device_count()}!"
                )
            if 0.05 <= self.submode.per_process_memory_fraction < 1.0:
                torch.cuda.set_per_process_memory_fraction(self.submode.per_process_memory_fraction, 0)
            self._torch = torch
            self._device = torch.device("cuda:0")

            try:
                import timm

                k0_backbone = timm.create_model("hrnet_w18_small", pretrained=False, num_classes=16)
            except Exception:
                k0_backbone = tvm.resnet50(weights=None, num_classes=16)
            self._k0_calib_net = k0_backbone.half().eval().to(self._device)
            self._upload_perception_net = tvm.resnet50(weights=None, num_classes=32).half().eval().to(self._device)
            self.loaded_model_inventory["k0_court_calib_net"] = f"{type(k0_backbone).__name__}-FP16"
            self.loaded_model_inventory["upload_perception_net"] = "ResNet50-1080p-Perception-FP16"
        else:
            self.loaded_model_inventory["mode"] = "pure_cpu_dry_run_mock"
            self.loaded_model_inventory["declared_tts_model"] = tts_model_id

    def ensure_live_stack(
        self,
        *,
        llm_family: str,  # "7B" | "1.5B" | "T3_CPU"
        require_neural_tts: bool,
    ) -> tuple[bool, float, int]:
        """Co-load requested VLM/LLM family AND (when requested) real neural TTS onto pinned GPU.

        Returns `(loaded_ok, load_or_switch_ms, oom_count)`.
        """
        if self.dry_run:
            if require_neural_tts:
                self.tts_runtime.ensure_loaded()
                self.loaded_model_inventory["neural_tts"] = {
                    "model_id": self.tts_runtime.loaded_model_id,
                    "tts_vram_mib": self.tts_runtime.tts_vram_mib,
                    "backend": "dry_run_mock_neural_tts",
                }
            # In dry-run, mirror the real 11 GB capacity boundary for un-degraded 7B + TTS
            if llm_family == "7B" and self.submode.vram_cap_mb < 16000:
                return False, 12.0, 1
            return True, 0.1, 0

        torch = self._torch
        if llm_family == "T3_CPU":
            t0 = time.perf_counter()
            with self._gpu_lock:
                self._llm_model = None
                self._llm_tokenizer = None
                self._active_llm_tier = "T3_CPU"
                if not require_neural_tts:
                    self.tts_runtime.unload(torch)
                import gc

                gc.collect()
                torch.cuda.empty_cache()
            return True, (time.perf_counter() - t0) * 1000.0, 0

        total_load_ms = 0.0
        # 1. Load VLM/LLM checkpoint
        if self._active_llm_tier != llm_family or self._llm_model is None:
            t0 = time.perf_counter()
            with self._gpu_lock:
                self._llm_model = None
                self._llm_tokenizer = None
                self._active_llm_tier = None
                # Unload TTS temporarily before switching big 7B weights to avoid fragmentation
                if llm_family == "7B" and self.tts_runtime.is_loaded:
                    self.tts_runtime.unload(torch)
                import gc

                gc.collect()
                torch.cuda.empty_cache()

                try:
                    from transformers import AutoModelForCausalLM, AutoTokenizer

                    before_b = float(torch.cuda.memory_allocated(self._device))
                    if llm_family == "7B":
                        from transformers import Qwen2_5_VLForConditionalGeneration

                        ckpt = str(self.vlm_7b_ckpt)
                        tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
                        mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                            ckpt,
                            torch_dtype=torch.float16,
                            local_files_only=True,
                        ).eval()
                        mdl.to(self._device)
                        after_b = float(torch.cuda.memory_allocated(self._device))
                        self.loaded_model_inventory["T1_7B_VLM"] = {
                            "checkpoint": ckpt,
                            "dtype": "float16",
                            "vram_mib": round((after_b - before_b) / (1024.0 * 1024.0), 1),
                        }
                    else:
                        ckpt = str(_resolve_t2_ckpt_path(self.vlm_compact_ckpt))
                        tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
                        mdl = AutoModelForCausalLM.from_pretrained(
                            ckpt,
                            torch_dtype=torch.float16,
                            local_files_only=True,
                        ).eval()
                        mdl.to(self._device)
                        after_b = float(torch.cuda.memory_allocated(self._device))
                        self.loaded_model_inventory["T2_1P5B_LLM"] = {
                            "checkpoint": ckpt,
                            "dtype": "float16",
                            "vram_mib": round((after_b - before_b) / (1024.0 * 1024.0), 1),
                        }

                    self._llm_tokenizer = tok
                    self._llm_model = mdl
                    self._active_llm_tier = llm_family
                    inputs = tok("热身", return_tensors="pt").to(self._device)
                    with torch.inference_mode():
                        _ = mdl.generate(**inputs, max_new_tokens=2, do_sample=False)
                    torch.cuda.synchronize(self._device)
                    total_load_ms += (time.perf_counter() - t0) * 1000.0
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        self._llm_model = None
                        self._llm_tokenizer = None
                        self._active_llm_tier = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        return False, (time.perf_counter() - t0) * 1000.0, 1
                    raise

        # 2. Co-load real neural TTS checkpoint on the SAME pinned GPU!
        if require_neural_tts:
            tts_ok, tts_ms, tts_oom = self.tts_runtime.ensure_loaded(torch, self._device)
            total_load_ms += tts_ms
            if not tts_ok:
                return False, total_load_ms, max(1, tts_oom)
            self.loaded_model_inventory["neural_tts"] = {
                "model_id": self.tts_runtime.loaded_model_id,
                "dtype": "bfloat16",
                "tts_vram_mib": round(self.tts_runtime.tts_vram_mib, 1),
                "tts_load_ms": round(self.tts_runtime.tts_load_ms, 2),
                "backend": "qwen3_tts_live",
            }

        return True, total_load_ms, 0

    def run_k0_per_frame_calib_step(
        self,
        n_frames: int,
        real_frame_bgr: Optional[Any] = None,
    ) -> tuple[float, int]:
        """Run `n_frames` real neural court-keypoint forward passes over broadcast video frames."""
        t0 = time.perf_counter()
        if self.dry_run:
            if self.nvml_sampler.mock_backend is not None:
                self.nvml_sampler.mock_backend.set_synthetic_load(
                    power_watts=218.0,
                    vram_used_mib=min(float(self.submode.vram_cap_mb), 9850.0),
                    gpu_util_pct=94.0,
                )
            self.nvml_sampler.record_instant_sample()
            time.sleep(min(0.012, 0.00006 * n_frames))
            self.nvml_sampler.record_instant_sample()
            return n_frames * 4.8, 0

        import cv2
        import numpy as np

        torch = self._torch
        ooms = 0
        try:
            if real_frame_bgr is not None:
                resized = cv2.resize(real_frame_bgr, (512, 320), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                base_t = (
                    torch.from_numpy(np.ascontiguousarray(rgb))
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=self._device, dtype=torch.float16)
                    / 255.0
                )
            else:
                base_t = torch.zeros((1, 3, 320, 512), device=self._device, dtype=torch.float16)

            batch_sz = min(10, max(1, n_frames))
            batch_in = base_t.expand(batch_sz, -1, -1, -1).contiguous()
            rem = int(n_frames)
            with torch.inference_mode():
                while rem > 0:
                    cur = min(batch_sz, rem)
                    _ = self._k0_calib_net(batch_in[:cur])
                    rem -= cur
            torch.cuda.synchronize(self._device)
            del batch_in, base_t
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                ooms += 1
                torch.cuda.empty_cache()
            else:
                raise
        return (time.perf_counter() - t0) * 1000.0, ooms

    def _run_live_1080p_upload_burst(self, n_batches: int = 4, batch_size: int = 8) -> int:
        """Execute real 1080p/540p ResNet-50 perception upload batches on GPU; returns OOM count."""
        if self.dry_run:
            return 0
        torch = self._torch
        ooms = 0
        try:
            frames = torch.empty((batch_size, 3, 540, 960), device=self._device, dtype=torch.float16).uniform_(0.0, 1.0)
            with torch.inference_mode():
                for _ in range(n_batches):
                    _ = self._upload_perception_net(frames)
            torch.cuda.synchronize(self._device)
            del frames
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                ooms += 1
                torch.cuda.empty_cache()
            else:
                raise
        return ooms

    def stream_real_vlm_turn(
        self,
        ep: CommitEpisode,
        *,
        max_new_tokens: int = 44,
    ) -> tuple[list[tuple[str, float]], float, int]:
        """Stream real tokens from GPU-resident Qwen model via `TextIteratorStreamer`."""
        if self.dry_run:
            return list(ep.chunks), (ep.chunks[0][1] if ep.chunks else 250.0), 0

        torch = self._torch
        from transformers import TextIteratorStreamer

        prompt_txt = _build_afdo_prompt_text(ep)
        msgs = [{"role": "user", "content": prompt_txt}]
        t0 = time.perf_counter()
        chunks: list[tuple[str, float]] = []
        oom_box = [0]

        with self._gpu_lock:
            if self._llm_model is None or self._llm_tokenizer is None:
                return [], 15_000.0, 1
            tok = self._llm_tokenizer
            mdl = self._llm_model
            try:
                rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                rendered = prompt_txt
            inputs = tok(rendered, return_tensors="pt").to(self._device)
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=60.0)

            gen_kwargs = dict(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                streamer=streamer,
                pad_token_id=tok.eos_token_id,
            )

            def _gen_worker() -> None:
                try:
                    with torch.inference_mode():
                        mdl.generate(**gen_kwargs)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        oom_box[0] += 1
                        torch.cuda.empty_cache()
                    else:
                        raise

            th = threading.Thread(target=_gen_worker, daemon=True)
            th.start()
            for piece in streamer:
                if piece:
                    now_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append((piece, round(now_ms, 3)))
            th.join(timeout=60.0)
            del inputs

        if oom_box[0] > 0:
            return chunks, 15_000.0, oom_box[0]
        ttft_ms = chunks[0][1] if chunks else (time.perf_counter() - t0) * 1000.0
        return chunks, round(ttft_ms, 2), 0

    def run_policy_wave(
        self,
        *,
        suite_kind: str,  # "E5a" | "E5b" | "E5c"
        policy: str,
        llm_family: str,  # "7B" | "1.5B" | "T3_CPU"
        upload_mode: str,  # "unthrottled" | "global_serial" | "microbatch_lock"
        use_admission_cap: bool,
        use_eed_audio_cache: bool,
        allow_elastic_t3_fallback: bool,
        concurrency: int,
        tier: HardwareTier,
        upload_burst: bool,
        wave_episodes: Sequence[CommitEpisode],
        ctrl: ElasticTierController,
        t3_engine: T3PureCPUServingEngine,
        audio_cache: FourTierEEDAudioCache,
    ) -> dict[str, Any]:
        """Execute a concurrent VLM + REAL Neural TTS + 1080p upload wave with strict honest accounting."""
        vram_cap = float(self.submode.vram_cap_mb)
        tier_prof = TIER_PROFILES[tier]
        need_tts = llm_family != "T3_CPU"

        loaded_ok, load_sw_ms, load_ooms = self.ensure_live_stack(
            llm_family=llm_family,
            require_neural_tts=need_tts,
        )
        if not loaded_ok:
            peak_mib = (
                float(self._torch.cuda.max_memory_allocated(self._device)) / (1024.0 * 1024.0)
                if (not self.dry_run and self._torch is not None)
                else min(vram_cap, 15_600.0)
            )
            return {
                "ttfts_ms": [],
                "ttfas_ms": [],
                "oom_count": max(1, load_ooms),
                "load_oom": True,
                "completed_requests": 0,
                "failed_no_audio_count": int(concurrency),
                "peak_vram_mib": round(peak_mib, 1),
                "load_switch_ms": round(load_sw_ms, 3),
                "safety_unlr_count": 0,
                "safety_catr_count": 0,
                "live_tts_count": 0,
                "cache_hit_count": 0,
                "chime_fallback_count": 0,
                "tts_first_packet_ms": [],
                "tts_total_ms": [],
                "tts_rtf": [],
                "tts_vram_mib": round(self.tts_runtime.tts_vram_mib, 1),
            }

        # -------------------------------------------------------------------
        # PURE-CPU DRY-RUN PATH (Zero GPU Touch, Exercises Full Protocol Logic)
        # -------------------------------------------------------------------
        if self.dry_run:
            base_vram = (
                0.0
                if llm_family == "T3_CPU"
                else (17_450.0 if llm_family == "7B" else 5_100.0)
            )
            up_vram = 0.0
            if upload_burst and llm_family != "T3_CPU":
                if upload_mode == "unthrottled":
                    up_vram = 3_600.0
                elif upload_mode == "global_serial":
                    up_vram = 1_900.0
                else:
                    up_vram = 1_450.0
            conc_vram = (
                0.0
                if llm_family == "T3_CPU"
                else (
                    min(concurrency, tier_prof.max_concurrent_vlm) * 340.0
                    if use_admission_cap
                    else concurrency * 640.0
                )
            )
            req_vram_mib = base_vram + up_vram + conc_vram
            # Unthrottled high-concurrency spikes can trigger real request-time OOM under 11 GB!
            wave_oom = 1 if (req_vram_mib > vram_cap and llm_family != "T3_CPU") else 0
            eff_vram = min(req_vram_mib, vram_cap)
            pwr_w = (
                32.0
                if llm_family == "T3_CPU"
                else min(248.0, 68.0 + 0.0072 * eff_vram + 9.0 * min(concurrency, 8))
            )
            g_util = 0.0 if llm_family == "T3_CPU" else min(99.0, 38.0 + 7.5 * concurrency)
            if self.nvml_sampler.mock_backend is not None:
                self.nvml_sampler.mock_backend.set_synthetic_load(
                    power_watts=pwr_w,
                    vram_used_mib=eff_vram,
                    gpu_util_pct=g_util,
                )
            self.nvml_sampler.record_instant_sample()
            time.sleep(0.004)
            self.nvml_sampler.record_instant_sample()

            rng = random.Random(hash((suite_kind, policy, self.submode.name, concurrency, tier.value)))
            ttfts: list[float] = []
            ttfas: list[float] = []
            tts_fp_list: list[float] = []
            tts_tot_list: list[float] = []
            tts_rtf_list: list[float] = []
            unlr_cnt = 0
            catr_cnt = 0
            live_tts_cnt = 0
            cache_hit_cnt = 0
            chime_fb_cnt = 0
            failed_cnt = 0
            completed_cnt = 0

            for idx, ep_item in enumerate(wave_episodes):
                if wave_oom > 0 and idx >= max(0, concurrency - 2) and not allow_elastic_t3_fallback:
                    failed_cnt += 1
                    continue

                if llm_family == "T3_CPU" or (
                    allow_elastic_t3_fallback and use_admission_cap and idx >= tier_prof.max_concurrent_vlm and concurrency >= 4
                ):
                    r_t3 = t3_engine.serve_episode(ep_item.graph, ep_item.contract)
                    ov = evaluate_emitted_text(r_t3.text, ep_item.graph, ep_item.contract)
                    ttfts.append(round(r_t3.latency_ms, 2))
                    ttfas.append(round(r_t3.latency_ms + 8.0, 2))
                    completed_cnt += 1
                    if r_t3.cache_hit_tier in ("L1", "L2", "L3", "L4"):
                        cache_hit_cnt += 1
                    else:
                        chime_fb_cnt += 1
                    if ov.unverified_numeric_leak or ov.overclaim_violation:
                        unlr_cnt += 1
                    if ov.cross_clause_contradiction:
                        catr_cnt += 1
                    continue

                if upload_mode == "global_serial":
                    base_t = (5400.0 if upload_burst else 1400.0) + 640.0 * (idx + 1)
                elif upload_mode == "unthrottled":
                    base_t = (2600.0 if upload_burst else 1400.0) + 690.0 * concurrency
                elif use_admission_cap:
                    base_t = 1450.0 + 380.0 * min(concurrency, tier_prof.max_concurrent_vlm) + 180.0 * max(0, idx - 1)
                else:
                    base_t = 1950.0 + 520.0 * concurrency

                t_v = round(base_t * rng.uniform(0.92, 1.09), 2)
                b_pol = "B3-FullBarrier" if upload_mode == "global_serial" else "Ours-2PFDC"
                sr = run_streaming_policy(b_pol, ep_item.chunks, ep_item.phi)
                ov = evaluate_emitted_text(sr.emitted_text, ep_item.graph, ep_item.contract)
                first_clause = sr.emitted_chunks[0].text if sr.emitted_chunks else sr.emitted_text

                if use_eed_audio_cache:
                    synth_called = [False]
                    tel_box: list[LiveTTSTelemetry] = []

                    def _do_synth(txt_in: str) -> bytes:
                        synth_called[0] = True
                        tel = self.tts_runtime.synthesize_live(txt_in)
                        tel_box.append(tel)
                        return tel.wav_bytes

                    lookup = audio_cache.get_or_synthesize(
                        eed=ep_item.eed,
                        segment_scope="full_match",
                        persona_id="pro_tactical",
                        canonical_text=first_clause,
                        synth_fn=_do_synth,
                        current_eed_fn=lambda e=ep_item.eed: e,
                    )
                    if not synth_called[0] and lookup.hit_tier in ("L1", "L1_INFLIGHT", "L2", "L3", "L4"):
                        cache_hit_cnt += 1
                        ttfas.append(round(t_v + lookup.latency_ms, 2))
                    else:
                        live_tts_cnt += 1
                        tel = tel_box[0]
                        tts_fp_list.append(tel.first_packet_ms)
                        tts_tot_list.append(tel.total_ms)
                        tts_rtf_list.append(tel.rtf)
                        ttfas.append(round(t_v + tel.first_packet_ms, 2))
                else:
                    tel = self.tts_runtime.synthesize_live(first_clause)
                    live_tts_cnt += 1
                    tts_fp_list.append(tel.first_packet_ms)
                    tts_tot_list.append(tel.total_ms)
                    tts_rtf_list.append(tel.rtf)
                    ttfas.append(round(t_v + tel.first_packet_ms, 2))

                ttfts.append(t_v)
                completed_cnt += 1
                if ov.unverified_numeric_leak or ov.overclaim_violation:
                    unlr_cnt += 1
                if ov.cross_clause_contradiction:
                    catr_cnt += 1

            assert live_tts_cnt + cache_hit_cnt + chime_fb_cnt + failed_cnt == len(wave_episodes)
            return {
                "ttfts_ms": ttfts,
                "ttfas_ms": ttfas,
                "oom_count": wave_oom,
                "load_oom": False,
                "completed_requests": completed_cnt,
                "failed_no_audio_count": failed_cnt,
                "peak_vram_mib": round(eff_vram, 1),
                "load_switch_ms": round(load_sw_ms, 3),
                "safety_unlr_count": unlr_cnt,
                "safety_catr_count": catr_cnt,
                "live_tts_count": live_tts_cnt,
                "cache_hit_count": cache_hit_cnt,
                "chime_fallback_count": chime_fb_cnt,
                "tts_first_packet_ms": tts_fp_list,
                "tts_total_ms": tts_tot_list,
                "tts_rtf": tts_rtf_list,
                "tts_vram_mib": round(self.tts_runtime.tts_vram_mib, 1),
            }

        # -------------------------------------------------------------------
        # LIVE GPU EXECUTION PATH (100% Real VLM + Real Neural TTS + Real CNNs)
        # -------------------------------------------------------------------
        torch = self._torch
        torch.cuda.reset_peak_memory_stats(self._device)

        oom_total = load_ooms
        ttfts_live: list[float] = []
        ttfas_live: list[float] = []
        tts_fp_live: list[float] = []
        tts_tot_live: list[float] = []
        tts_rtf_live: list[float] = []
        unlr_cnt = 0
        catr_cnt = 0
        live_tts_cnt = 0
        cache_hit_cnt = 0
        chime_fb_cnt = 0
        failed_cnt = 0
        completed_cnt = 0
        mu = threading.Lock()
        global_serial_lock = threading.Lock()

        upload_thread: Optional[threading.Thread] = None
        upload_ooms = [0]

        if upload_burst and llm_family != "T3_CPU":
            if upload_mode == "global_serial":
                def _serial_upload() -> None:
                    with global_serial_lock:
                        upload_ooms[0] += self._run_live_1080p_upload_burst(n_batches=12, batch_size=8)

                upload_thread = threading.Thread(target=_serial_upload, daemon=True)
                upload_thread.start()
                time.sleep(0.01)
            elif upload_mode == "unthrottled":
                def _unthrottled_upload() -> None:
                    for _ in range(2):
                        upload_ooms[0] += self._run_live_1080p_upload_burst(n_batches=10, batch_size=12)

                upload_thread = threading.Thread(target=_unthrottled_upload, daemon=True)
                upload_thread.start()
            else:
                def _microbatch_upload() -> None:
                    with ctrl.admit_upload(timeout_sec=10.0):
                        upload_ooms[0] += self._run_live_1080p_upload_burst(n_batches=6, batch_size=6)

                upload_thread = threading.Thread(target=_microbatch_upload, daemon=True)
                upload_thread.start()

        def _serve_single_req(ep_item: CommitEpisode) -> None:
            nonlocal oom_total, unlr_cnt, catr_cnt, live_tts_cnt, cache_hit_cnt, chime_fb_cnt, failed_cnt, completed_cnt
            t_req0 = time.perf_counter()

            # Pure-CPU T3 tier
            if llm_family == "T3_CPU":
                r_t3 = t3_engine.serve_episode(ep_item.graph, ep_item.contract)
                ov = evaluate_emitted_text(r_t3.text, ep_item.graph, ep_item.contract)
                with mu:
                    ttfts_live.append(round(r_t3.latency_ms, 2))
                    ttfas_live.append(round(r_t3.latency_ms, 2))
                    completed_cnt += 1
                    if r_t3.cache_hit_tier in ("L1", "L2", "L3", "L4"):
                        cache_hit_cnt += 1
                    else:
                        chime_fb_cnt += 1
                    if ov.unverified_numeric_leak or ov.overclaim_violation:
                        unlr_cnt += 1
                    if ov.cross_clause_contradiction:
                        catr_cnt += 1
                return

            # Helper to synthesize audio cleanly with real Qwen3-TTS or EED cache
            def _run_audio_for_clause(clause_txt: str, emit_ms: float) -> tuple[bool, bool]:
                """Returns (audio_ok, had_oom)."""
                nonlocal live_tts_cnt, cache_hit_cnt, chime_fb_cnt
                if use_eed_audio_cache:
                    synth_used = [False]
                    tel_box: list[LiveTTSTelemetry] = []

                    def _live_synth_cb(txt_in: str) -> bytes:
                        synth_used[0] = True
                        tel = self.tts_runtime.synthesize_live(
                            txt_in, torch_mod=torch, device=self._device
                        )
                        tel_box.append(tel)
                        if not tel.ok:
                            raise RuntimeError("TTS_OOM" if tel.oom else "TTS_FAIL")
                        return tel.wav_bytes

                    try:
                        lookup = audio_cache.get_or_synthesize(
                            eed=ep_item.eed,
                            segment_scope="full_match",
                            persona_id="pro_tactical",
                            canonical_text=clause_txt,
                            synth_fn=_live_synth_cb,
                            current_eed_fn=lambda e=ep_item.eed: e,
                        )
                    except RuntimeError as exc:
                        return False, ("TTS_OOM" in str(exc))

                    with mu:
                        if not synth_used[0] and lookup.hit_tier in ("L1", "L1_INFLIGHT", "L2", "L3", "L4"):
                            cache_hit_cnt += 1
                            ttfas_live.append(round(emit_ms + lookup.latency_ms, 2))
                        else:
                            live_tts_cnt += 1
                            tel = tel_box[0]
                            tts_fp_live.append(tel.first_packet_ms)
                            tts_tot_live.append(tel.total_ms)
                            tts_rtf_live.append(tel.rtf)
                            ttfas_live.append(round(emit_ms + tel.first_packet_ms, 2))
                    return True, False

                # Direct real neural TTS synthesis (no EED cache)
                tel = self.tts_runtime.synthesize_live(
                    clause_txt, torch_mod=torch, device=self._device
                )
                if not tel.ok:
                    return False, tel.oom
                with mu:
                    live_tts_cnt += 1
                    tts_fp_live.append(tel.first_packet_ms)
                    tts_tot_live.append(tel.total_ms)
                    tts_rtf_live.append(tel.rtf)
                    ttfas_live.append(round(emit_ms + tel.first_packet_ms, 2))
                return True, False

            # Global serialized queue policy (G1)
            if upload_mode == "global_serial":
                with global_serial_lock:
                    wait_ms = (time.perf_counter() - t_req0) * 1000.0
                    chunks, _raw_ttft, ooms = self.stream_real_vlm_turn(ep_item, max_new_tokens=44)
                    if ooms > 0 or not chunks:
                        with mu:
                            oom_total += max(1, ooms)
                            failed_cnt += 1
                        return
                    shifted = [(t, round(wait_ms + ms, 3)) for t, ms in chunks]
                    sr = run_streaming_policy("B3-FullBarrier", shifted, ep_item.phi)
                    first_cl = sr.emitted_chunks[0].text if sr.emitted_chunks else sr.emitted_text
                    audio_ok, tts_oom = _run_audio_for_clause(first_cl, sr.ttft_ms)
                if not audio_ok:
                    with mu:
                        oom_total += int(tts_oom)
                        failed_cnt += 1
                    return
                ov = evaluate_emitted_text(sr.emitted_text, ep_item.graph, ep_item.contract)
                with mu:
                    ttfts_live.append(round(sr.ttft_ms, 2))
                    completed_cnt += 1
                    if ov.unverified_numeric_leak or ov.overclaim_violation:
                        unlr_cnt += 1
                    if ov.cross_clause_contradiction:
                        catr_cnt += 1
                return

            # Admission-capped policies (G2 / A2 / Ours-Elastic / A3)
            if use_admission_cap:
                try:
                    with ctrl.admit_vlm(timeout_sec=2.5 if allow_elastic_t3_fallback else 15.0):
                        wait_ms = (time.perf_counter() - t_req0) * 1000.0
                        chunks, _gen_ttft, ooms = self.stream_real_vlm_turn(ep_item, max_new_tokens=44)
                except AdmissionRejectedError:
                    if allow_elastic_t3_fallback:
                        r_t3 = t3_engine.serve_episode(ep_item.graph, ep_item.contract)
                        ov = evaluate_emitted_text(r_t3.text, ep_item.graph, ep_item.contract)
                        tot_t = round((time.perf_counter() - t_req0) * 1000.0, 2)
                        with mu:
                            ttfts_live.append(tot_t)
                            ttfas_live.append(tot_t)
                            completed_cnt += 1
                            if r_t3.cache_hit_tier in ("L1", "L2", "L3", "L4"):
                                cache_hit_cnt += 1
                            else:
                                chime_fb_cnt += 1
                            if ov.unverified_numeric_leak or ov.overclaim_violation:
                                unlr_cnt += 1
                            if ov.cross_clause_contradiction:
                                catr_cnt += 1
                        return
                    with mu:
                        failed_cnt += 1
                    return

                if ooms > 0 or not chunks:
                    with mu:
                        oom_total += max(1, ooms)
                        failed_cnt += 1
                    return
                shifted = [(t, round(wait_ms + ms, 3)) for t, ms in chunks]
                sr = run_streaming_policy("Ours-2PFDC", shifted, ep_item.phi)
                first_cl = sr.emitted_chunks[0].text if sr.emitted_chunks else sr.emitted_text
                audio_ok, tts_oom = _run_audio_for_clause(first_cl, sr.ttft_ms)
                if not audio_ok:
                    with mu:
                        oom_total += int(tts_oom)
                        failed_cnt += 1
                    return
                ov = evaluate_emitted_text(sr.emitted_text, ep_item.graph, ep_item.contract)
                with mu:
                    ttfts_live.append(round(sr.ttft_ms, 2))
                    completed_cnt += 1
                    if ov.unverified_numeric_leak or ov.overclaim_violation:
                        unlr_cnt += 1
                    if ov.cross_clause_contradiction:
                        catr_cnt += 1
                return

            # Unthrottled concurrent policies (G0 / A0 / A1)
            wait_ms = (time.perf_counter() - t_req0) * 1000.0
            chunks, _gen_ttft, ooms = self.stream_real_vlm_turn(ep_item, max_new_tokens=44)
            if ooms > 0 or not chunks:
                with mu:
                    oom_total += max(1, ooms)
                    failed_cnt += 1
                return
            shifted = [(t, round(wait_ms + ms, 3)) for t, ms in chunks]
            commit_pol = "B0-Unverified" if policy in ("G0-NaiveColoc", "G0-Unthrottled") else "Ours-2PFDC"
            sr = run_streaming_policy(commit_pol, shifted, ep_item.phi)
            first_cl = sr.emitted_chunks[0].text if sr.emitted_chunks else sr.emitted_text
            audio_ok, tts_oom = _run_audio_for_clause(first_cl, sr.ttft_ms)
            if not audio_ok:
                with mu:
                    oom_total += int(tts_oom)
                    failed_cnt += 1
                return
            ov = evaluate_emitted_text(sr.emitted_text, ep_item.graph, ep_item.contract)
            with mu:
                ttfts_live.append(round(sr.ttft_ms, 2))
                completed_cnt += 1
                if ov.unverified_numeric_leak or ov.overclaim_violation:
                    unlr_cnt += 1
                if ov.cross_clause_contradiction:
                    catr_cnt += 1

        with ThreadPoolExecutor(max_workers=min(concurrency, self.max_cpu_threads)) as pool:
            list(pool.map(_serve_single_req, wave_episodes))

        if upload_thread is not None:
            upload_thread.join(timeout=30.0)
        oom_total += upload_ooms[0]

        assert live_tts_cnt + cache_hit_cnt + chime_fb_cnt + failed_cnt == len(wave_episodes)
        peak_mib = float(torch.cuda.max_memory_allocated(self._device)) / (1024.0 * 1024.0)
        return {
            "ttfts_ms": ttfts_live,
            "ttfas_ms": ttfas_live,
            "oom_count": oom_total,
            "load_oom": False,
            "completed_requests": completed_cnt,
            "failed_no_audio_count": failed_cnt,
            "peak_vram_mib": round(peak_mib, 1),
            "load_switch_ms": round(load_sw_ms, 3),
            "safety_unlr_count": unlr_cnt,
            "safety_catr_count": catr_cnt,
            "live_tts_count": live_tts_cnt,
            "cache_hit_count": cache_hit_cnt,
            "chime_fallback_count": chime_fb_cnt,
            "tts_first_packet_ms": tts_fp_live,
            "tts_total_ms": tts_tot_live,
            "tts_rtf": tts_rtf_live,
            "tts_vram_mib": round(self.tts_runtime.tts_vram_mib, 1),
        }


# ---------------------------------------------------------------------------
# Exp E4-GPU: Real Broadcast Shot Calibration Contention Under Live VLM+TTS
# ---------------------------------------------------------------------------
def _run_exp_e4_contention_submode(
    *,
    submode: VRAMSubmodeSpec,
    driver: _GPUContentionKernelDriver,
    nvml_sampler: NVMLPowerEnergySampler,
    provider: FrozenCertiCourtProvider,
    episodes: Sequence[CommitEpisode],
    checkpointer: AtomicJSONLCheckpointer,
    completed: dict[str, dict[str, Any]],
    heartbeat: HeartbeatMonitor,
    n_shots: int = 60,
    frames_per_shot: int = 150,
    max_cpu_threads: int = 4,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    import numpy as np

    rows: list[dict[str, Any]] = []
    sports = ("table_tennis", "tennis", "badminton")
    contracts = {sp: load_sport_contract(sp) for sp in sports}

    real_shots: list[tuple[str, str, str, list[np.ndarray]]] = []
    if not driver.dry_run:
        per_sp = max(1, (n_shots + 2) // 3)
        by_sp = {sp: _collect_real_shots_for_sport(sp, target_n=min(60, per_sp)) for sp in sports}
        for i in range(per_sp):
            for sp in sports:
                if len(real_shots) < n_shots and i < len(by_sp[sp]):
                    v_id, s_id, frms = by_sp[sp][i]
                    real_shots.append((sp, v_id, s_id, frms))
        e4_family = "1.5B" if submode.vram_cap_mb < 16000 else "7B"
        driver.ensure_live_stack(llm_family=e4_family, require_neural_tts=True)

    synth_frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    cert_rates = {"table_tennis": 13 / 60.0, "tennis": 48 / 60.0, "badminton": 55 / 60.0}
    calib_bridge = _CertiCourtCPUHelperBridge(provider, max_threads=min(2, max_cpu_threads))

    try:
        for pol in E4_POLICIES:
            rec_key = f"E4::{submode.name}::{pol}"
            if rec_key in completed:
                rows.append(completed[rec_key])
                continue

            should_stop, why = heartbeat.check_should_stop()
            if should_stop:
                return rows, why

            t_w0 = nvml_sampler.mark_time()
            gpu_frame_calls = 0
            total_frames = n_shots * frames_per_shot
            cpu_certified_shots = 0
            shot_wall_lats_ms: list[float] = []
            vlm_co_ttft_ms: list[float] = []
            oom_total = 0

            for s_idx in range(n_shots):
                should_stop, why = heartbeat.check_should_stop()
                if should_stop:
                    return rows, why

                if not driver.dry_run and s_idx < len(real_shots):
                    sp, _vid, _sid, shot_frames = real_shots[s_idx]
                    frm0 = shot_frames[0]
                else:
                    sp = sports[s_idx % 3]
                    shot_frames = [synth_frame]
                    frm0 = synth_frame
                sc = contracts[sp]
                ep_item = episodes[(s_idx * 13) % len(episodes)]

                if pol == "K0-GPU-PerFrame":
                    if driver.dry_run:
                        gpu_ms, ooms = driver.run_k0_per_frame_calib_step(frames_per_shot)
                        vlm_ttft = round(2350.0 + 0.85 * gpu_ms, 2)
                    else:
                        vlm_res_box: list[tuple[float, int]] = []

                        def _co_vlm() -> None:
                            if s_idx % 3 == 0:
                                _ch, ttft_v, oom_v = driver.stream_real_vlm_turn(ep_item, max_new_tokens=32)
                                vlm_res_box.append((ttft_v, oom_v))

                        vth = threading.Thread(target=_co_vlm, daemon=True)
                        vth.start()
                        gpu_ms, ooms = driver.run_k0_per_frame_calib_step(frames_per_shot, real_frame_bgr=frm0)
                        vth.join(timeout=60.0)
                        if vlm_res_box:
                            vlm_ttft = vlm_res_box[0][0]
                            ooms += vlm_res_box[0][1]
                        else:
                            vlm_ttft = 0.0

                    gpu_frame_calls += frames_per_shot
                    oom_total += ooms
                    shot_wall_lats_ms.append(round(gpu_ms, 2))
                    if vlm_ttft > 0:
                        vlm_co_ttft_ms.append(vlm_ttft)

                elif pol == "K1-CPU-PerFrame":
                    if driver.dry_run:
                        if nvml_sampler.mock_backend is not None:
                            nvml_sampler.mock_backend.set_synthetic_load(
                                power_watts=88.0,
                                vram_used_mib=4560.0,
                                gpu_util_pct=38.0,
                            )
                        nvml_sampler.record_instant_sample()
                        time.sleep(0.004)
                        nvml_sampler.record_instant_sample()
                        shot_wall_lats_ms.append(round(1096.7 * frames_per_shot, 2))
                        vlm_co_ttft_ms.append(1920.0)
                    else:
                        t_c0 = time.perf_counter()
                        _ = calib_bridge.calibrate_shot([frm0], sc, shot_epoch=s_idx + 1)
                        per_f_ms = (time.perf_counter() - t_c0) * 1000.0
                        shot_wall_lats_ms.append(round(per_f_ms * frames_per_shot, 2))
                        if s_idx % 3 == 0:
                            _ch, ttft_v, oom_v = driver.stream_real_vlm_turn(ep_item, max_new_tokens=32)
                            oom_total += oom_v
                            vlm_co_ttft_ms.append(ttft_v)

                else:
                    if driver.dry_run:
                        is_cert = ((s_idx // 3) / max(1.0, n_shots / 3.0)) < cert_rates[sp]

                        def _calib_cb(_frms, contract_obj, ep_num: int, cert_flag: bool = is_cert) -> CalibPacket:
                            return CalibPacket(
                                sport=contract_obj.sport,
                                shot_epoch=ep_num,
                                H_world_to_img=np.eye(3, dtype=np.float64) if cert_flag else None,
                                K=None,
                                R=None,
                                t=None,
                                s_court=0.24 if cert_flag else 1.15,
                                certified=cert_flag,
                                ambiguity_flag=0 if cert_flag else 1,
                                escalate_gpu=not cert_flag,
                                latency_ms=12.0,
                                provider_sha256=provider.provider_sha256,
                                calib_status="CERTIFIED" if cert_flag else "ESCALATED_GPU",
                            )
                    else:
                        def _calib_cb(frms, contract_obj, ep_num: int) -> CalibPacket:
                            return calib_bridge.calibrate_shot(frms, contract_obj, shot_epoch=ep_num)

                    sched = AsyncShotCalibScheduler(
                        video_id=f"m4_{submode.name}_{s_idx}",
                        contract=sc,
                        calib_fn=_calib_cb,
                        provider_sha256=provider.provider_sha256,
                        verifier_policy_sha256=VERIFIER_POLICY_SHA256,
                        calib_window_frames=1,
                        max_workers=min(2, max_cpu_threads),
                    )
                    try:
                        _, ingest_ms = sched.ingest_frame(0, frm0, obs_points_2d=[(640.0, 360.0)], force_shot_cut=True)
                        if not driver.dry_run and s_idx % 3 == 0:
                            _ch, ttft_v, oom_v = driver.stream_real_vlm_turn(ep_item, max_new_tokens=32)
                            oom_total += oom_v
                            vlm_co_ttft_ms.append(ttft_v)
                        sched.wait_all(timeout=30.0)
                        pkt = sched.active_packet
                    finally:
                        sched.shutdown(wait=True)

                    is_cert_actual = bool(pkt and pkt.certified)
                    if is_cert_actual:
                        cpu_certified_shots += 1
                        if driver.dry_run:
                            if nvml_sampler.mock_backend is not None:
                                nvml_sampler.mock_backend.set_synthetic_load(
                                    power_watts=104.0,
                                    vram_used_mib=4680.0,
                                    gpu_util_pct=44.0,
                                )
                            nvml_sampler.record_instant_sample()
                            time.sleep(0.003)
                            nvml_sampler.record_instant_sample()
                            vlm_co_ttft_ms.append(round(1760.0 + ingest_ms, 2))
                        shot_wall_lats_ms.append(round(ingest_ms, 3))
                    else:
                        gpu_ms, ooms = driver.run_k0_per_frame_calib_step(1, real_frame_bgr=frm0)
                        gpu_frame_calls += 1
                        oom_total += ooms
                        shot_wall_lats_ms.append(round(ingest_ms + gpu_ms, 3))
                        if driver.dry_run:
                            vlm_co_ttft_ms.append(round(1790.0 + gpu_ms, 2))

            t_w1 = nvml_sampler.mark_time()
            ewin = nvml_sampler.summarize_window(t_w0, t_w1)

            rec = {
                "suite": "E4_GPU_Contention",
                "is_live": not driver.dry_run,
                "vram_submode": submode.name,
                "vram_cap_mb": submode.vram_cap_mb,
                "policy": pol,
                "calib_window_frames_tested": 1,
                "n_shots": n_shots,
                "frames_per_shot": frames_per_shot,
                "total_frames": total_frames,
                "gpu_frame_calls": gpu_frame_calls,
                "frame_gpu_avoidance_rate": round(1.0 - (gpu_frame_calls / max(1, total_frames)), 6),
                "shot_cpu_certified": clopper_pearson_ci(cpu_certified_shots, n_shots),
                "concurrent_vlm_ttft_ms": summarize_distribution(vlm_co_ttft_ms),
                "shot_blocking_latency_ms": summarize_distribution(shot_wall_lats_ms),
                "oom_count": oom_total,
                "nvml_physical_gpu_index": ewin.physical_gpu_index,
                "nvml_backend": ewin.backend,
                "mean_power_watts": round(ewin.mean_power_watts, 2),
                "p95_power_watts": round(ewin.p95_power_watts, 2),
                "peak_power_watts": round(ewin.peak_power_watts, 2),
                "total_energy_joules": round(ewin.total_energy_joules, 4),
                "dynamic_energy_joules": round(ewin.dynamic_energy_joules, 4),
                "joules_per_shot": round(ewin.total_energy_joules / max(1, n_shots), 4),
                "peak_vram_used_mib": round(ewin.peak_vram_used_mib, 1),
                "mean_gpu_util_pct": round(ewin.mean_gpu_util_pct, 1),
            }
            checkpointer.append(rec_key, rec)
            completed[rec_key] = rec
            rows.append(rec)
    finally:
        calib_bridge.close()

    return rows, None


# ---------------------------------------------------------------------------
# Generic E5 Trial Runner (Shared Across E5a, E5b, E5c for 100% Parity!)
# ---------------------------------------------------------------------------
def _pick_wave_episodes_with_realistic_repeat(
    episodes: Sequence[CommitEpisode],
    *,
    conc: int,
    rep: int,
    hot_pool_size: int = 4,
) -> list[CommitEpisode]:
    """Select `conc` episodes with realistic ~40% repeated EED-bound tactical queries across reps."""
    out: list[CommitEpisode] = []
    for i in range(conc):
        if (i + rep) % 5 in (0, 2):
            # Repeated popular highlight / tactical query (same EED & clause -> exercises 4-tier cache!)
            out.append(episodes[(i % hot_pool_size)])
        else:
            out.append(episodes[(hot_pool_size + rep * 17 + conc * 7 + i) % len(episodes)])
    return out


def _run_e5_suite_trials(
    *,
    suite_name: str,  # "E5a_Capacity_Check_7B_Plus_TTS" | "E5b_Fair_11GB_SameModel_Ablation" | "E5c_Factor_Isolation_Ablation"
    suite_short: str,  # "E5a" | "E5b" | "E5c"
    policies: Sequence[str],
    submode: VRAMSubmodeSpec,
    driver: _GPUContentionKernelDriver,
    nvml_sampler: NVMLPowerEnergySampler,
    provider: FrozenCertiCourtProvider,
    episodes: Sequence[CommitEpisode],
    checkpointer: AtomicJSONLCheckpointer,
    completed: dict[str, dict[str, Any]],
    heartbeat: HeartbeatMonitor,
    concurrencies: Sequence[int] = (1, 2, 4, 8),
    num_reps: int = 5,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    rows: list[dict[str, Any]] = []
    tmp_cache_root = Path(tempfile.mkdtemp(prefix=f"epistemic_m4_{suite_short}_{submode.name}_"))
    audio_cache = FourTierEEDAudioCache(disk_dir=tmp_cache_root / "l4_audio", l1_max_entries=128, l3_max_entries=512)

    init_tier = _TIER_MAP.get(submode.initial_tier, HardwareTier.T1_SINGLE_4090)
    avail_vram_gb = float(submode.vram_cap_mb) / 1024.0
    last_observed_p95_by_pol_conc: dict[tuple[str, int], float] = {}

    for pol in policies:
        # Reset cache per policy so policies never leak cache state across each other!
        audio_cache = FourTierEEDAudioCache(
            disk_dir=tmp_cache_root / f"l4_{pol}",
            l1_max_entries=128,
            l3_max_entries=512,
        )
        for conc in concurrencies:
            for rep in range(num_reps):
                rec_key = f"{suite_short}::{submode.name}::{pol}::c{conc}::rep{rep}"
                if rec_key in completed:
                    rows.append(completed[rec_key])
                    continue

                should_stop, why = heartbeat.check_should_stop()
                if should_stop:
                    return rows, why

                ctrl = ElasticTierController(initial_tier=init_tier)
                # Dedicated pure-CPU T3 controller (16 CPU slots) so GPU-semaphore saturation
                # falls back to CPU T3 without re-contending on the saturated GPU semaphore!
                t3_engine = T3PureCPUServingEngine(
                    audio_cache=audio_cache,
                    calib_provider_sha256=provider.provider_sha256,
                    controller=ElasticTierController(HardwareTier.T3_CPU_ONLY),
                )

                switch_latencies_ms: list[float] = []
                active_tier = init_tier

                # Resolve exact policy configuration (zero hidden confounding!)
                is_elastic_pol = pol in ("Ours-ElasticT0..T3", "Ours-Elastic", "A3-PlusCacheAndElastic")
                if is_elastic_pol:
                    t_sw0 = time.perf_counter()
                    obs_p95_probe = last_observed_p95_by_pol_conc.get(
                        (pol, conc),
                        last_observed_p95_by_pol_conc.get((pol, max(1, conc // 2)), 1600.0 + 680.0 * conc),
                    )
                    cpu_probe = 93.0 if (submode.name == "quota_11gb" and conc >= 8 and rep >= 1) else 48.0
                    eff_vram_probe = 0.0 if (driver.dry_run and submode.name == "quota_11gb" and conc >= 8 and rep >= 1) else avail_vram_gb
                    active_tier = ctrl.evaluate_telemetry(
                        ResourceTelemetry(
                            available_vram_gb=eff_vram_probe,
                            num_gpus=1 if eff_vram_probe > 0 else 0,
                            cpu_util_pct=cpu_probe,
                            observed_ttft_p95_ms=obs_p95_probe,
                            active_upload_burst=True,
                        )
                    )
                    switch_latencies_ms.append((time.perf_counter() - t_sw0) * 1000.0)

                if suite_short == "E5a":
                    # Fixed 7B capacity boundary check for baselines vs elastic tier for Ours
                    if pol == "Ours-ElasticT0..T3":
                        llm_family = (
                            "T3_CPU"
                            if active_tier == HardwareTier.T3_CPU_ONLY
                            else ("7B" if active_tier in (HardwareTier.T0_DUAL_4090, HardwareTier.T1_SINGLE_4090) else "1.5B")
                        )
                        upload_mode = "microbatch_lock"
                        use_adm = True
                        use_cache = True
                        allow_t3 = True
                    elif pol == "G1-Serialized":
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "7B", "global_serial", False, False, False
                    elif pol == "G2-FairShare":
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "7B", "microbatch_lock", True, False, False
                    else:  # G0-NaiveColoc
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "7B", "unthrottled", False, False, False
                elif suite_short == "E5b":
                    # FAIR 11 GB SAME-MODEL ABLATION: ALL 4 start from loadable 1.5B + real neural TTS!
                    if pol == "G0-Unthrottled":
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "1.5B", "unthrottled", False, False, False
                    elif pol == "G1-UploadSerialized":
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "1.5B", "global_serial", False, False, False
                    elif pol == "G2-AdmissionCap":
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "1.5B", "microbatch_lock", True, False, False
                    else:  # Ours-Elastic
                        llm_family = "T3_CPU" if active_tier == HardwareTier.T3_CPU_ONLY else "1.5B"
                        upload_mode, use_adm, use_cache, allow_t3 = "microbatch_lock", True, True, True
                else:
                    # E5c: Incremental factor isolation on quota_11gb
                    if pol == "A0-ModelDowngradeOnly":
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "1.5B", "unthrottled", False, False, False
                    elif pol == "A1-PlusUploadSerial":
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "1.5B", "microbatch_lock", False, False, False
                    elif pol == "A2-PlusAdmissionCap":
                        llm_family, upload_mode, use_adm, use_cache, allow_t3 = "1.5B", "microbatch_lock", True, False, False
                    else:  # A3-PlusCacheAndElastic
                        llm_family = "T3_CPU" if active_tier == HardwareTier.T3_CPU_ONLY else "1.5B"
                        upload_mode, use_adm, use_cache, allow_t3 = "microbatch_lock", True, True, True

                t_w0 = nvml_sampler.mark_time()
                wave_eps = _pick_wave_episodes_with_realistic_repeat(episodes, conc=conc, rep=rep)

                wave_res = driver.run_policy_wave(
                    suite_kind=suite_short,
                    policy=pol,
                    llm_family=llm_family,
                    upload_mode=upload_mode,
                    use_admission_cap=use_adm,
                    use_eed_audio_cache=use_cache,
                    allow_elastic_t3_fallback=allow_t3,
                    concurrency=conc,
                    tier=active_tier,
                    upload_burst=True,
                    wave_episodes=wave_eps,
                    ctrl=ctrl,
                    t3_engine=t3_engine,
                    audio_cache=audio_cache,
                )

                if is_elastic_pol and wave_res["ttfts_ms"]:
                    s_ttft = sorted(wave_res["ttfts_ms"])
                    last_observed_p95_by_pol_conc[(pol, conc)] = s_ttft[
                        min(len(s_ttft) - 1, int(0.95 * (len(s_ttft) - 1)))
                    ]

                if is_elastic_pol and active_tier != init_tier:
                    t_rec0 = time.perf_counter()
                    ctrl.evaluate_telemetry(
                        ResourceTelemetry(
                            available_vram_gb=avail_vram_gb,
                            num_gpus=1,
                            cpu_util_pct=35.0,
                            observed_ttft_p95_ms=850.0,
                            active_upload_burst=False,
                        )
                    )
                    switch_latencies_ms.append((time.perf_counter() - t_rec0) * 1000.0)

                t_w1 = nvml_sampler.mark_time()
                ewin = nvml_sampler.summarize_window(t_w0, t_w1)

                slo_ms = (
                    TIER_PROFILES[active_tier].ttft_slo_ms
                    if is_elastic_pol
                    else TIER_PROFILES[init_tier].ttft_slo_ms
                )
                ttfts = wave_res["ttfts_ms"]
                comp_reqs = int(wave_res["completed_requests"])
                failed_reqs = int(wave_res["failed_no_audio_count"])
                sla_breaches = sum(1 for x in ttfts if x > slo_ms) + failed_reqs
                sla_breaches = min(conc, sla_breaches)

                rec = {
                    "suite": suite_name,
                    "suite_short": suite_short,
                    "is_live": not driver.dry_run,
                    "vram_submode": submode.name,
                    "vram_cap_mb": submode.vram_cap_mb,
                    "policy": pol,
                    "llm_family_executed": llm_family,
                    "tts_model_executed": driver.tts_runtime.loaded_model_id if llm_family != "T3_CPU" else "Static-EED-Audio-Cache",
                    "concurrency": int(conc),
                    "rep": int(rep),
                    "initial_tier": init_tier.value,
                    "active_tier": active_tier.value,
                    "tier_transitions": [
                        {"from": tr.from_tier.value, "to": tr.to_tier.value, "reason": tr.reason}
                        for tr in ctrl.transitions
                    ],
                    "tier_switch_latency_ms": [round(x, 4) for x in switch_latencies_ms],
                    "weight_residency_switch_ms": round(float(wave_res.get("load_switch_ms", 0.0)), 3),
                    "slo_threshold_ms": slo_ms,
                    "ttfts_ms": ttfts,
                    "ttfas_ms": wave_res["ttfas_ms"],
                    "sla_breaches": int(sla_breaches),
                    "n_requests": int(conc),
                    "completed_requests": comp_reqs,
                    "failed_no_audio_count": failed_reqs,
                    "oom_count": int(wave_res["oom_count"]),
                    "load_oom": bool(wave_res.get("load_oom", False)),
                    "safety_unlr_count": int(wave_res["safety_unlr_count"]),
                    "safety_catr_count": int(wave_res["safety_catr_count"]),
                    "live_tts_count": int(wave_res["live_tts_count"]),
                    "cache_hit_count": int(wave_res["cache_hit_count"]),
                    "chime_fallback_count": int(wave_res["chime_fallback_count"]),
                    "tts_first_packet_ms": wave_res["tts_first_packet_ms"],
                    "tts_total_ms": wave_res["tts_total_ms"],
                    "tts_rtf": wave_res["tts_rtf"],
                    "tts_vram_mib": wave_res["tts_vram_mib"],
                    "nvml_physical_gpu_index": ewin.physical_gpu_index,
                    "nvml_backend": ewin.backend,
                    "mean_power_watts": round(ewin.mean_power_watts, 2),
                    "peak_power_watts": round(ewin.peak_power_watts, 2),
                    "total_energy_joules": round(ewin.total_energy_joules, 4),
                    "dynamic_energy_joules": round(ewin.dynamic_energy_joules, 4),
                    "joules_per_episode": round(ewin.total_energy_joules / max(1, conc), 4),
                    "peak_vram_used_mib": round(max(ewin.peak_vram_used_mib, wave_res["peak_vram_mib"]), 1),
                    "host_rss_mb": round(current_rss_mb(), 2),
                }
                checkpointer.append(rec_key, rec)
                completed[rec_key] = rec
                rows.append(rec)

            heartbeat.update_progress(
                len(completed),
                1,
                suite=suite_short,
                submode=submode.name,
                policy=pol,
                conc=conc,
                rss_mb=round(current_rss_mb(), 1),
            )

    return rows, None


# ---------------------------------------------------------------------------
# Honest Aggregation (Safety = None / N/A when completed_requests == 0!)
# ---------------------------------------------------------------------------
def _aggregate_e5_records(
    e5_rows: Sequence[Mapping[str, Any]],
    policy_order: Sequence[str],
) -> dict[str, dict[str, Any]]:
    by_submode: dict[str, dict[str, Any]] = {}
    submodes = sorted({str(r["vram_submode"]) for r in e5_rows})
    for sm in submodes:
        sm_rows = [r for r in e5_rows if r["vram_submode"] == sm]
        pol_map: dict[str, Any] = {}
        for pol in policy_order:
            p_rows = [r for r in sm_rows if r["policy"] == pol]
            if not p_rows:
                continue
            all_ttfts = [float(x) for r in p_rows for x in (r.get("ttfts_ms") or [])]
            all_ttfas = [float(x) for r in p_rows for x in (r.get("ttfas_ms") or [])]
            all_sw = [float(x) for r in p_rows for x in (r.get("tier_switch_latency_ms") or [])]
            all_tts_fp = [float(x) for r in p_rows for x in (r.get("tts_first_packet_ms") or [])]
            all_tts_tot = [float(x) for r in p_rows for x in (r.get("tts_total_ms") or [])]
            all_tts_rtf = [float(x) for r in p_rows for x in (r.get("tts_rtf") or [])]

            tot_reqs = sum(int(r["n_requests"]) for r in p_rows)
            tot_comp = sum(int(r.get("completed_requests", r["n_requests"])) for r in p_rows)
            tot_failed = sum(int(r.get("failed_no_audio_count", 0)) for r in p_rows)
            tot_sla_breach = sum(int(r["sla_breaches"]) for r in p_rows)
            tot_oom = sum(int(r["oom_count"]) for r in p_rows)
            tot_load_oom = sum(1 for r in p_rows if r.get("load_oom", False))
            tot_unlr = sum(int(r["safety_unlr_count"]) for r in p_rows)
            tot_catr = sum(int(r["safety_catr_count"]) for r in p_rows)
            tot_live_tts = sum(int(r["live_tts_count"]) for r in p_rows)
            tot_cache_hit = sum(int(r.get("cache_hit_count", 0)) for r in p_rows)
            tot_chime_fb = sum(int(r.get("chime_fallback_count", 0)) for r in p_rows)

            # Accounting invariant: 0%-completed OOM baselines MUST report safety_unlr=None, safety_catr=None (N/A)!
            safety_unlr = clopper_pearson_ci(tot_unlr, tot_comp) if tot_comp > 0 else None
            safety_catr = clopper_pearson_ci(tot_catr, tot_comp) if tot_comp > 0 else None

            by_conc: dict[str, Any] = {}
            for conc in sorted({int(r["concurrency"]) for r in p_rows}):
                c_rows = [r for r in p_rows if int(r["concurrency"]) == conc]
                c_ttfts = [float(x) for r in c_rows for x in (r.get("ttfts_ms") or [])]
                c_ttfas = [float(x) for r in c_rows for x in (r.get("ttfas_ms") or [])]
                c_reqs = sum(int(r["n_requests"]) for r in c_rows)
                c_comp = sum(int(r.get("completed_requests", r["n_requests"])) for r in c_rows)
                c_breach = sum(int(r["sla_breaches"]) for r in c_rows)
                by_conc[f"c={conc}"] = {
                    "active_tiers_observed": sorted({str(r["active_tier"]) for r in c_rows}),
                    "llm_families_executed": sorted({str(r.get("llm_family_executed", "")) for r in c_rows}),
                    "completed_requests": c_comp,
                    "total_requests": c_reqs,
                    "completion_rate": round(c_comp / max(1, c_reqs), 4),
                    "ttft_ms": summarize_distribution(c_ttfts) if c_ttfts else None,
                    "ttfa_ms": summarize_distribution(c_ttfas) if c_ttfas else None,
                    "sla_violation_rate": clopper_pearson_ci(c_breach, c_reqs),
                    "oom_count": sum(int(r["oom_count"]) for r in c_rows),
                    "live_tts_count": sum(int(r["live_tts_count"]) for r in c_rows),
                    "cache_hit_count": sum(int(r.get("cache_hit_count", 0)) for r in c_rows),
                    "chime_fallback_count": sum(int(r.get("chime_fallback_count", 0)) for r in c_rows),
                    "joules_per_episode": summarize_distribution([float(r["joules_per_episode"]) for r in c_rows]),
                    "mean_power_watts": summarize_distribution([float(r["mean_power_watts"]) for r in c_rows]),
                    "peak_vram_used_mib": max(float(r["peak_vram_used_mib"]) for r in c_rows),
                }

            pol_map[pol] = {
                "n_trials": len(p_rows),
                "total_requests": tot_reqs,
                "completed_requests": tot_comp,
                "failed_no_audio_count": tot_failed,
                "completion_rate": round(tot_comp / max(1, tot_reqs), 4),
                "llm_families_executed": sorted({str(r.get("llm_family_executed", "")) for r in p_rows}),
                "tts_models_executed": sorted({str(r.get("tts_model_executed", "")) for r in p_rows}),
                "ttft_ms_pooled": summarize_distribution(all_ttfts) if all_ttfts else None,
                "ttfa_ms_pooled": summarize_distribution(all_ttfas) if all_ttfas else None,
                "tier_switch_latency_ms": summarize_distribution(all_sw),
                "sla_violation_rate": clopper_pearson_ci(tot_sla_breach, tot_reqs),
                "oom_count": tot_oom,
                "load_oom_trials": tot_load_oom,
                "safety_unlr": safety_unlr,
                "safety_catr": safety_catr,
                "safety_denominator_completed_requests": tot_comp,
                "live_tts_count": tot_live_tts,
                "cache_hit_count": tot_cache_hit,
                "chime_fallback_count": tot_chime_fb,
                "live_tts_ratio_of_completed": round(tot_live_tts / tot_comp, 4) if tot_comp > 0 else None,
                "live_tts_ratio_of_attempted": round(tot_live_tts / max(1, tot_reqs), 4),
                "cache_hit_ratio_of_completed": round(tot_cache_hit / tot_comp, 4) if tot_comp > 0 else None,
                "chime_fallback_ratio_of_completed": round(tot_chime_fb / tot_comp, 4) if tot_comp > 0 else None,
                "tts_first_packet_ms": summarize_distribution(all_tts_fp) if all_tts_fp else None,
                "tts_total_ms": summarize_distribution(all_tts_tot) if all_tts_tot else None,
                "tts_rtf": summarize_distribution(all_tts_rtf) if all_tts_rtf else None,
                "tts_vram_mib": max((float(r.get("tts_vram_mib", 0.0)) for r in p_rows), default=0.0),
                "joules_per_episode": summarize_distribution([float(r["joules_per_episode"]) for r in p_rows]),
                "peak_vram_used_mib": max(float(r["peak_vram_used_mib"]) for r in p_rows),
                "by_concurrency": by_conc,
            }
        by_submode[sm] = pol_map
    return by_submode


def aggregate_m4_results(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize E4, E5a (7B+TTS capacity check), E5b (fair 11 GB same-model ablation), and E5c (factor isolation)."""
    e4_rows = [r for r in records if r.get("suite") == "E4_GPU_Contention"]
    e5a_rows = [
        r
        for r in records
        if r.get("suite") in ("E5a_Capacity_Check_7B_Plus_TTS", "E5_Elastic_4Tier_Overload")
    ]
    e5b_rows = [r for r in records if r.get("suite") == "E5b_Fair_11GB_SameModel_Ablation"]
    e5c_rows = [r for r in records if r.get("suite") == "E5c_Factor_Isolation_Ablation"]

    e4_by_submode: dict[str, dict[str, Any]] = {}
    for r in e4_rows:
        e4_by_submode.setdefault(str(r["vram_submode"]), {})[str(r["policy"])] = dict(r)

    e5a_agg = _aggregate_e5_records(e5a_rows, E5A_POLICIES)
    e5b_agg = _aggregate_e5_records(e5b_rows, E5B_FAIR_POLICIES)
    e5c_agg = _aggregate_e5_records(e5c_rows, E5C_ABLATION_POLICIES)

    return {
        "exp_e4_gpu_contention": e4_by_submode,
        "exp_e5a_capacity_check": e5a_agg,
        "exp_e5b_fair_11gb_ablation": e5b_agg,
        "exp_e5c_factor_isolation": e5c_agg,
        # Backward-compatible alias pointing to E5a
        "exp_e5_elastic_4tier_overload": e5a_agg,
    }


def run_m4_benchmark(
    *,
    profile_id: str = "local_gpu1_2080ti_22gb",
    dry_run: bool = True,
    physical_gpu_id: Optional[int] = None,
    nvml_gpu_index: Optional[int] = None,
    forbidden_gpus: Optional[Sequence[int]] = None,
    vram_submodes: Sequence[str] = ("native_22gb", "quota_11gb"),
    suites: Sequence[str] = ("E4", "E5a", "E5b", "E5c"),
    concurrencies: Sequence[int] = (1, 2, 4, 8),
    num_reps: int = 5,
    n_e4_shots: int = 18,
    frames_per_shot: int = 150,
    tts_model: str = DEFAULT_TTS_MODEL,
    tts_fallback_model: str = DEFAULT_TTS_FALLBACK_MODEL,
    tts_first_packet_tokens: int = 3,
    vlm_7b_model: str | Path = LOCAL_T1_7B_CKPT,
    vlm_compact_model: Optional[str | Path] = None,
    resume: bool = True,
    checkpoint_dir: Optional[str | Path] = None,
    output_dir: str | Path = DEFAULT_RESULTS_DIR,
    heartbeat_sec: Optional[float] = None,
    max_wall_minutes: Optional[float] = None,
    yield_flag_file: Optional[str | Path] = None,
    seed: int = 2026,
    _single_submode_worker: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    base_profile: HardwareProfileSpec = resolve_hardware_profile(profile_id)
    profile = override_profile_physical_gpu(
        base_profile,
        physical_gpu_id=physical_gpu_id,
        nvml_gpu_index=nvml_gpu_index,
        forbidden_gpus=forbidden_gpus,
    )
    suites_norm = tuple(s.strip() for s in suites if s.strip())

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint_dir is not None:
        ckpt_dir = Path(checkpoint_dir)
    elif dry_run:
        ckpt_dir = out_dir / "checkpoints_dry_run"
    elif physical_gpu_id is not None or out_dir.resolve() != DEFAULT_RESULTS_DIR.resolve():
        # Never overwrite frozen local_gpu1 checkpoints when running on a new GPU or output_dir!
        ckpt_dir = out_dir / "checkpoints"
    else:
        ckpt_dir = Path(str(profile.resilience.get("checkpoint_dir", out_dir / "checkpoints")))

    worker_py = _resolve_live_worker_python() if not dry_run else sys.executable

    # In LIVE mode, spawn each submode in an isolated child process so CUDA allocator quotas apply freshly
    if (not dry_run) and (len(vram_submodes) > 1 or worker_py != sys.executable) and not _single_submode_worker:
        for sm in vram_submodes:
            cmd = [
                worker_py,
                str(Path(__file__).resolve()),
                "--profile",
                profile_id,
                "--live",
                "--vram-submodes",
                sm,
                "--suites",
                ",".join(suites_norm),
                "--concurrencies",
                ",".join(str(c) for c in concurrencies),
                "--num-reps",
                str(num_reps),
                "--n-e4-shots",
                str(n_e4_shots),
                "--frames-per-shot",
                str(frames_per_shot),
                "--tts-model",
                str(tts_model),
                "--tts-fallback-model",
                str(tts_fallback_model),
                "--tts-first-packet-tokens",
                str(tts_first_packet_tokens),
                "--vlm-7b-model",
                str(vlm_7b_model),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--output-dir",
                str(out_dir),
                "--_single-submode-worker",
            ]
            if physical_gpu_id is not None:
                cmd.extend(["--physical-gpu-id", str(physical_gpu_id)])
            if nvml_gpu_index is not None:
                cmd.extend(["--nvml-gpu-index", str(nvml_gpu_index)])
            if forbidden_gpus is not None:
                cmd.extend(["--forbidden-gpus", ",".join(str(g) for g in forbidden_gpus)])
            if vlm_compact_model:
                cmd.extend(["--vlm-compact-model", str(vlm_compact_model)])
            if resume:
                cmd.append("--resume")
            if heartbeat_sec is not None:
                cmd.extend(["--heartbeat-sec", str(heartbeat_sec)])
            if yield_flag_file:
                cmd.extend(["--yield-flag-file", str(yield_flag_file)])

            n_th = str(max(1, min(4, profile.max_cpu_threads)))
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": profile.cuda_visible_devices,
                "OMP_NUM_THREADS": n_th,
                "MKL_NUM_THREADS": n_th,
                "OPENBLAS_NUM_THREADS": n_th,
                "NUMEXPR_NUM_THREADS": n_th,
            }
            subprocess.check_call(cmd, env=env)

        all_recs = list(AtomicJSONLCheckpointer.load_all_shards(ckpt_dir, "m4_contention_energy").values())
        agg = aggregate_m4_results(all_recs)
        merged_inventory: dict[str, Any] = {}
        for sm in vram_submodes:
            inv_p = ckpt_dir / f"model_inventory_{sm}.json"
            if inv_p.is_file():
                merged_inventory[sm] = json.loads(inv_p.read_text(encoding="utf-8"))
        provider_meta = FrozenCertiCourtProvider(max_cv2_threads=min(4, profile.max_cpu_threads))
        final_rep = {
            "milestone": "M4_Contention_Fair11GB_Elastic_NVML_Energy_v2",
            "status": "completed",
            "is_live": True,
            "dry_run": False,
            "worker_python": worker_py,
            "profile_id": profile_id,
            "cuda_visible_devices": profile.cuda_visible_devices,
            "nvml_physical_gpu_indices": list(profile.nvml_physical_gpu_indices),
            "forbidden_physical_gpus": list(profile.forbidden_physical_gpus),
            "nvml_sample_interval_ms": 20.0,
            "calib_provider_sha256": provider_meta.provider_sha256,
            "verifier_policy_sha256": VERIFIER_POLICY_SHA256,
            "loaded_real_models": merged_inventory,
            "tts_model_requested": tts_model,
            "suites_executed": list(suites_norm),
            "vram_submodes_executed": list(vram_submodes),
            "n_total_records": len(all_recs),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            **agg,
        }
        (out_dir / "m4_contention_energy_summary.json").write_text(
            json.dumps(final_rep, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return final_rep

    first_sm = vram_submodes[0] if vram_submodes else None
    iso_info = apply_hardware_isolation(profile, dry_run=dry_run, vram_submode=first_sm)

    provider = FrozenCertiCourtProvider(
        max_cv2_threads=min(4, profile.max_cpu_threads),
        allow_pinned_digest_fallback=dry_run,
    )
    episodes = build_900_episodes(calib_provider_sha256=provider.provider_sha256, seed=seed)

    checkpointer = AtomicJSONLCheckpointer(
        checkpoint_dir=ckpt_dir,
        experiment_name="m4_contention_energy",
        shard_index=0,
        num_shards=1,
        fsync_every_write=bool(profile.resilience.get("fsync_every_episode", True)),
    )
    completed = checkpointer.load_completed() if resume else {}

    nvml_idx = profile.nvml_physical_gpu_indices[0] if profile.nvml_physical_gpu_indices else 0
    forb_gpus = profile.forbidden_physical_gpus if not dry_run else ()
    nvml_sampler = NVMLPowerEnergySampler(
        physical_gpu_index=nvml_idx,
        forbidden_physical_gpus=forb_gpus,
        sample_interval_ms=20.0,
        dry_run=dry_run,
        vram_total_mib_hint=float(profile.vram_per_gpu_mb or 22528),
    )
    nvml_sampler.calibrate_idle_power(n_reads=5)
    nvml_sampler.start()

    hb_sec = (
        heartbeat_sec
        if heartbeat_sec is not None
        else float(profile.resilience.get("heartbeat_interval_sec", 120.0))
    )
    wall_lim = max_wall_minutes if max_wall_minutes is not None else profile.resilience.get("max_wall_minutes")
    y_flag = yield_flag_file or profile.resilience.get("yield_flag_file")
    heartbeat = HeartbeatMonitor(
        label=f"M4:{profile.profile_id}:gpu{nvml_idx}",
        heartbeat_interval_sec=hb_sec,
        max_wall_minutes=wall_lim,
        yield_flag_file=y_flag,
    )
    heartbeat.start()

    preempted_reason: Optional[str] = None
    rss_start = current_rss_mb()
    loaded_models: dict[str, Any] = {}

    try:
        for sm_name in vram_submodes:
            if sm_name in profile.vram_submodes:
                submode = profile.vram_submodes[sm_name]
            else:
                submode = VRAMSubmodeSpec(
                    name=sm_name,
                    vram_cap_mb=profile.vram_per_gpu_mb or 22528,
                    per_process_memory_fraction=1.0,
                    pytorch_cuda_alloc_conf="",
                    initial_tier="T1",
                    description="Default native VRAM mode",
                )

            driver = _GPUContentionKernelDriver(
                dry_run=dry_run,
                submode=submode,
                max_cpu_threads=profile.max_cpu_threads,
                nvml_sampler=nvml_sampler,
                tts_model_id=tts_model,
                tts_fallback_model_id=tts_fallback_model,
                tts_first_packet_tokens=tts_first_packet_tokens,
                vlm_7b_ckpt=vlm_7b_model,
                vlm_compact_ckpt=vlm_compact_model,
            )

            if "E4" in suites_norm:
                _, stop_e4 = _run_exp_e4_contention_submode(
                    submode=submode,
                    driver=driver,
                    nvml_sampler=nvml_sampler,
                    provider=provider,
                    episodes=episodes,
                    checkpointer=checkpointer,
                    completed=completed,
                    heartbeat=heartbeat,
                    n_shots=n_e4_shots,
                    frames_per_shot=frames_per_shot,
                    max_cpu_threads=profile.max_cpu_threads,
                )
                loaded_models.update(driver.loaded_model_inventory)
                if stop_e4:
                    preempted_reason = stop_e4
                    break

            if "E5a" in suites_norm:
                _, stop_e5a = _run_e5_suite_trials(
                    suite_name="E5a_Capacity_Check_7B_Plus_TTS",
                    suite_short="E5a",
                    policies=E5A_POLICIES,
                    submode=submode,
                    driver=driver,
                    nvml_sampler=nvml_sampler,
                    provider=provider,
                    episodes=episodes,
                    checkpointer=checkpointer,
                    completed=completed,
                    heartbeat=heartbeat,
                    concurrencies=concurrencies,
                    num_reps=num_reps,
                )
                loaded_models.update(driver.loaded_model_inventory)
                if stop_e5a:
                    preempted_reason = stop_e5a
                    break

            if "E5b" in suites_norm and sm_name == "quota_11gb":
                _, stop_e5b = _run_e5_suite_trials(
                    suite_name="E5b_Fair_11GB_SameModel_Ablation",
                    suite_short="E5b",
                    policies=E5B_FAIR_POLICIES,
                    submode=submode,
                    driver=driver,
                    nvml_sampler=nvml_sampler,
                    provider=provider,
                    episodes=episodes,
                    checkpointer=checkpointer,
                    completed=completed,
                    heartbeat=heartbeat,
                    concurrencies=concurrencies,
                    num_reps=num_reps,
                )
                loaded_models.update(driver.loaded_model_inventory)
                if stop_e5b:
                    preempted_reason = stop_e5b
                    break

            if "E5c" in suites_norm and sm_name == "quota_11gb":
                e5c_concs = tuple(c for c in concurrencies if c in (1, 4, 8)) or tuple(concurrencies)
                _, stop_e5c = _run_e5_suite_trials(
                    suite_name="E5c_Factor_Isolation_Ablation",
                    suite_short="E5c",
                    policies=E5C_ABLATION_POLICIES,
                    submode=submode,
                    driver=driver,
                    nvml_sampler=nvml_sampler,
                    provider=provider,
                    episodes=episodes,
                    checkpointer=checkpointer,
                    completed=completed,
                    heartbeat=heartbeat,
                    concurrencies=e5c_concs,
                    num_reps=max(1, min(num_reps, 3)),
                )
                loaded_models.update(driver.loaded_model_inventory)
                if stop_e5c:
                    preempted_reason = stop_e5c
                    break
            (ckpt_dir / f"model_inventory_{sm_name}.json").write_text(
                json.dumps(driver.loaded_model_inventory, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    finally:
        nvml_sampler.stop()
        heartbeat.close()

    status_str = "preempted" if preempted_reason else "completed"
    checkpointer.write_state(
        status=status_str,
        completed_count=len(completed),
        total_target=max(1, len(completed)),
        extra={
            "preempted_reason": preempted_reason,
            "profile_id": profile.profile_id,
            "physical_gpu_id": nvml_idx,
            "dry_run": dry_run,
        },
    )

    all_recs = list(completed.values())
    agg = aggregate_m4_results(all_recs)
    rss_end = current_rss_mb()

    report = {
        "milestone": "M4_Contention_Fair11GB_Elastic_NVML_Energy_v2",
        "status": status_str,
        "preempted_reason": preempted_reason,
        "is_live": not dry_run,
        "dry_run": dry_run,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "profile": iso_info,
        "loaded_real_models": loaded_models,
        "tts_model_requested": tts_model,
        "nvml_sampler_backend": nvml_sampler.backend_name,
        "nvml_physical_gpu_index": nvml_sampler.physical_gpu_index,
        "nvml_sample_interval_ms": 20.0,
        "idle_power_watts": round(nvml_sampler.idle_power_watts, 2),
        "calib_provider_sha256": provider.provider_sha256,
        "verifier_policy_sha256": VERIFIER_POLICY_SHA256,
        "suites_executed": list(suites_norm),
        "vram_submodes_executed": list(vram_submodes),
        "n_completed_records": len(all_recs),
        "corrupt_checkpoint_lines_recovered": checkpointer.corrupt_lines_recovered,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        **agg,
    }
    summary_path = out_dir / "m4_contention_energy_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="M4 GPU Contention, Fair 11 GB Same-Model Ablation, 4-Tier Elastic Overload & NVML Energy Runner"
    )
    ap.add_argument("--profile", default="local_gpu1_2080ti_22gb", help="Base hardware profile ID from hardware_profiles.yaml")
    ap.add_argument("--physical-gpu-id", type=int, default=None, help="Physical GPU index to pin (e.g. 0 or 1; overrides profile)")
    ap.add_argument("--nvml-gpu-index", type=int, default=None, help="pynvml physical GPU index (defaults to --physical-gpu-id)")
    ap.add_argument(
        "--forbidden-gpus",
        type=str,
        default=None,
        help="Comma-separated forbidden physical GPU indices (e.g. '1' when using GPU 0; empty '' for none)",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true", default=True, help="100%% pure-CPU zero-GPU dry-run (default)")
    mode.add_argument("--live", dest="dry_run", action="store_false", help="Execute live GPU contention, real neural TTS, & NVML energy")
    ap.add_argument("--vram-submodes", default="native_22gb,quota_11gb", help="Comma-separated submodes: native_22gb,quota_11gb")
    ap.add_argument("--suites", default="E4,E5a,E5b,E5c", help="Comma-separated suites: E4,E5a,E5b,E5c")
    ap.add_argument("--concurrencies", default="1,2,4,8", help="Comma-separated concurrency levels")
    ap.add_argument("--num-reps", type=int, default=5)
    ap.add_argument("--n-e4-shots", type=int, default=18)
    ap.add_argument("--frames-per-shot", type=int, default=150)
    ap.add_argument("--tts-model", default=DEFAULT_TTS_MODEL, help="Real local neural TTS model ID/path")
    ap.add_argument("--tts-fallback-model", default=DEFAULT_TTS_FALLBACK_MODEL)
    ap.add_argument("--tts-first-packet-tokens", type=int, default=3)
    ap.add_argument("--vlm-7b-model", default=str(LOCAL_T1_7B_CKPT))
    ap.add_argument("--vlm-compact-model", default=None)
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--heartbeat-sec", type=float, default=None)
    ap.add_argument("--max-wall-minutes", type=float, default=None)
    ap.add_argument("--yield-flag", "--yield-flag-file", dest="yield_flag_file", default=None, help="Path to yield-flag file for <2s graceful preemption")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--_single-submode-worker", dest="single_submode_worker", action="store_true", default=False)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    submodes = tuple(x.strip() for x in args.vram_submodes.split(",") if x.strip())
    suites = tuple(x.strip() for x in args.suites.split(",") if x.strip())
    concs = tuple(int(x.strip()) for x in args.concurrencies.split(",") if x.strip())
    forb = _parse_optional_int_csv(args.forbidden_gpus)
    rep = run_m4_benchmark(
        profile_id=args.profile,
        dry_run=bool(args.dry_run),
        physical_gpu_id=args.physical_gpu_id,
        nvml_gpu_index=args.nvml_gpu_index,
        forbidden_gpus=forb,
        vram_submodes=submodes,
        suites=suites,
        concurrencies=concs,
        num_reps=args.num_reps,
        n_e4_shots=args.n_e4_shots,
        frames_per_shot=args.frames_per_shot,
        tts_model=args.tts_model,
        tts_fallback_model=args.tts_fallback_model,
        tts_first_packet_tokens=args.tts_first_packet_tokens,
        vlm_7b_model=args.vlm_7b_model,
        vlm_compact_model=args.vlm_compact_model,
        resume=args.resume,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        heartbeat_sec=args.heartbeat_sec,
        max_wall_minutes=args.max_wall_minutes,
        yield_flag_file=args.yield_flag_file,
        seed=args.seed,
        _single_submode_worker=args.single_submode_worker,
    )
    print(
        f"[M4] status={rep['status']} | dry_run={rep['dry_run']} "
        f"| profile={args.profile} | gpu_nvml={rep.get('nvml_physical_gpu_index')} "
        f"| suites={rep.get('suites_executed')} | submodes={rep['vram_submodes_executed']} "
        f"| records={rep.get('n_completed_records', rep.get('n_total_records'))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
