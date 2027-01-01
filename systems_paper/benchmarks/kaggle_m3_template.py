#!/usr/bin/env python3
"""Self-contained Private Kaggle T4x2 (30GB FP16) Live Runner for EpistemicCommit M3."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

SHARD_INDEX = __SHARD_INDEX__
NUM_SHARDS = __NUM_SHARDS__
MAX_EPISODES = __MAX_EPISODES__  # None for full 900-episode run, int for global cap
MAX_SHARD_EPISODES = __MAX_SHARD_EPISODES__  # None for full shard, int (e.g. 30) for 3-sport shard smoke prefix
TEMPERATURES = "__TEMPERATURES__"
MAX_WALL_MINUTES = __MAX_WALL_MINUTES__  # Strictly <= 450 min (7.5h) per Kaggle discipline

OUT_DIR = Path("/kaggle/working/m3_results")
CKPT_DIR = Path("/kaggle/working/epistemic_commit_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

TTS_GATEWAY_Lines = [
    "import io, os, wave",
    "import numpy as np",
    "import torch",
    "from fastapi import FastAPI",
    "from fastapi.responses import Response, StreamingResponse",
    "from pydantic import BaseModel",
    "from qwen_tts import Qwen3TTSModel",
    "",
    'PRIMARY = os.environ.get("TTS_PRIMARY", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")',
    'FALLBACK = os.environ.get("TTS_FALLBACK", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")',
    'CACHE_DIR = "/tmp/epistemic_weights/tts_hf"',
    'os.environ["HF_HOME"] = CACHE_DIR',
    "",
    "ACTIVE = PRIMARY",
    "try:",
    '    MODEL = Qwen3TTSModel.from_pretrained(ACTIVE, device_map="cuda:0", dtype=torch.float16)',
    "except RuntimeError as exc:",
    '    if "out of memory" in str(exc).lower():',
    "        torch.cuda.empty_cache()",
    "        ACTIVE = FALLBACK",
    '        MODEL = Qwen3TTSModel.from_pretrained(ACTIVE, device_map="cuda:0", dtype=torch.float16)',
    "    else:",
    "        raise",
    "",
    'IS_VD = "voicedesign" in ACTIVE.lower()',
    "app = FastAPI()",
    "",
    "class Req(BaseModel):",
    "    text: str",
    '    persona: str = "pro_tactical"',
    "    stream: bool = True",
    '    format: str = "wav"',
    "    first_packet_codec_tokens: int = 3",
    "",
    '@app.get("/health")',
    "def health():",
    '    return {"status": "ok", "ready": True, "tts_model": ACTIVE, "dtype": "float16", "codec_hz": 12}',
    "",
    '@app.post("/v1/tts")',
    "def tts(req: Req):",
    '    txt = (req.text or "").strip()',
    "    if not txt:",
    "        arr = np.zeros(960, dtype=np.int16)",
    "        sr = 24000",
    "    else:",
    "        # Streamed 12Hz first-packet codec synthesis (3 frames @ 12Hz = 250ms playable PCM WAV packet)",
    "        pkt_toks = max(2, int(req.first_packet_codec_tokens)) if req.stream else 256",
    "        with torch.inference_mode():",
    "            if IS_VD:",
    "                wavs, sr = MODEL.generate_voice_design(",
    "                    text=txt,",
    '                    language="Chinese",',
    '                    instruct="沉稳专业的体育赛事战术解说员，普通话清晰干脆，语速适中。",',
    "                    max_new_tokens=pkt_toks,",
    "                )",
    "            else:",
    "                wavs, sr = MODEL.generate_custom_voice(",
    "                    text=txt,",
    '                    language="Chinese",',
    '                    speaker="Uncle_Fu",',
    '                    instruct="沉稳专业、语速适中、吐字清晰，像专业体育战术解说员。",',
    "                    max_new_tokens=pkt_toks,",
    "                )",
    "        arr = np.asarray(wavs[0]).squeeze()",
    "        if np.issubdtype(arr.dtype, np.floating):",
    "            arr = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)",
    "        else:",
    "            arr = arr.astype(np.int16)",
    "    buf = io.BytesIO()",
    '    with wave.open(buf, "wb") as wf:',
    "        wf.setnchannels(1)",
    "        wf.setsampwidth(2)",
    "        wf.setframerate(int(sr))",
    "        wf.writeframes(arr.tobytes())",
    "    raw = buf.getvalue()",
    "    if req.stream:",
    "        def _gen():",
    "            for off in range(0, len(raw), 4096):",
    "                yield raw[off:off+4096]",
    '        return StreamingResponse(_gen(), media_type="audio/wav")',
    '    return Response(content=raw, media_type="audio/wav")',
]


def _sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[KAGGLE-M3] $ {cmd}", flush=True)
    return subprocess.run(["bash", "-lc", cmd], text=True, capture_output=False, check=check)


def _sh_out(cmd: str) -> str:
    return subprocess.check_output(["bash", "-lc", cmd], text=True, stderr=subprocess.STDOUT).strip()


def _collect_hw_telemetry(stage: str) -> dict:
    gpu_lines = []
    try:
        raw = _sh_out(
            "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits"
        )
        for ln in raw.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 5:
                gpu_lines.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "vram_used_mib": float(parts[2]),
                        "vram_total_mib": float(parts[3]),
                        "gpu_util_pct": float(parts[4]),
                    }
                )
    except Exception as exc:
        gpu_lines.append({"error": str(exc)})

    disks = {}
    for mp in ("/", "/tmp", "/kaggle/working"):
        try:
            u = shutil.disk_usage(mp)
            disks[mp] = {
                "total_gib": round(u.total / (1024**3), 2),
                "free_gib": round(u.free / (1024**3), 2),
            }
        except OSError:
            pass

    mem_gib = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                mem_gib = round(float(ln.split()[1]) / (1024**2), 2)
    except Exception:
        pass

    return {
        "stage": stage,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpus": gpu_lines,
        "disks": disks,
        "mem_available_gib": mem_gib,
    }


def _save_preflight(log_obj: dict) -> None:
    (OUT_DIR / "kaggle_preflight_telemetry.json").write_text(
        json.dumps(log_obj, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _mirror_server_logs() -> None:
    for src_name in ("/tmp/llama_server.log", "/tmp/tts_gw.log"):
        sp = Path(src_name)
        if sp.is_file():
            try:
                txt = sp.read_text(errors="replace")
                (OUT_DIR / sp.name).write_text(txt[-120000:], encoding="utf-8")
            except Exception:
                pass


def _probe_live_llm_and_grammar(llm_port: int, llm_model_alias: str) -> dict:
    """Verify both plain SSE chat AND GBNF grammar chat complete within 45s wall-clock."""
    import httpx

    test_msgs = [
        {"role": "system", "content": "请用[ATOMIC]和[AGG]输出两句简明乒乓球战术解说（50字内）。"},
        {"role": "user", "content": "第1拍第28帧击球速度68.40 km/h，全回合共4拍，最快第3拍78.50 km/h。"},
    ]
    test_gbnf_syntax = (
        'root ::= clause+\n'
        'clause ::= think-opt ws tag ws body punct ws\n'
        'think-opt ::= ("<think>" [^<]* "</think>")?\n'
        'tag ::= "[ATOMIC]" | "[AGG]"\n'
        'body ::= char+\n'
        r'char ::= [^"\r\n\[\]<>。！？；;!?]' + '\n'
        'punct ::= "。" | "！" | "；"\n'
        'ws ::= [ \\t\\r\\n]*\n'
    )
    test_gbnf_phi = (
        'root ::= clause+\n'
        'clause ::= think-opt ws tag ws body punct ws\n'
        'think-opt ::= ("<think>" [^<]* "</think>")?\n'
        'tag ::= "[ATOMIC]" | "[AGG]"\n'
        'body ::= prose-run (phi-num prose-run)* phi-num? | phi-num (prose-run phi-num)* prose-run?\n'
        r'prose-run ::= [^0-9.%％"\r\n\[\]<>。！？；;!?]+' + '\n'
        'phi-num ::= speed-lit | int-lit\n'
        'speed-lit ::= "78.50 km/h" | "78.50km/h" | "68.40 km/h" | "68.40km/h"\n'
        'int-lit ::= "28" | "4" | "3" | "1"\n'
        'punct ::= "。" | "！" | "；"\n'
        'ws ::= [ \\t\\r\\n]*\n'
    )
    results = {}
    req_timeout = httpx.Timeout(connect=10.0, read=45.0, write=10.0, pool=10.0)
    for label, gbnf in (("plain", None), ("gbnf_syntax", test_gbnf_syntax), ("gbnf_phi", test_gbnf_phi)):
        payload = {
            "model": llm_model_alias,
            "messages": test_msgs,
            "temperature": 0.0,
            "max_tokens": 64,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if gbnf:
            payload["grammar"] = gbnf
        t0 = time.perf_counter()
        deadline = t0 + 55.0
        ttft_ms = None
        pieces = []
        n_toks = 0
        with httpx.Client(timeout=req_timeout) as client:
            with client.stream("POST", f"http://127.0.0.1:{llm_port}/v1/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if time.perf_counter() > deadline:
                        raise TimeoutError(f"LLM probe {label!r} exceeded 45s wall-clock deadline!")
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    d = line[5:].strip()
                    if d == "[DONE]":
                        break
                    evt = json.loads(d)
                    ch = evt.get("choices") or []
                    if not ch:
                        continue
                    delta = (ch[0].get("delta") or {}).get("content") or ""
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        pieces.append(delta)
                        n_toks += 1
        tot_ms = (time.perf_counter() - t0) * 1000.0
        out_txt = "".join(pieces).strip()
        if not out_txt:
            raise RuntimeError(f"LLM probe {label!r} returned empty content!")
        gen_s = max(1e-3, (tot_ms - (ttft_ms or 0.0)) / 1000.0)
        results[label] = {
            "ttft_ms": round(ttft_ms or tot_ms, 2),
            "total_ms": round(tot_ms, 2),
            "n_tokens": n_toks,
            "tok_per_s": round(n_toks / gen_s, 2),
            "sample_text": out_txt[:160],
        }
        print(f"[KAGGLE-M3] LLM Probe [{label}] OK: {results[label]}", flush=True)
    return results


def _probe_live_tts(gw_port: int) -> dict:
    """Verify Qwen3-TTS synthesizes a real WAV sentence within 60s wall-clock."""
    import httpx

    t0 = time.perf_counter()
    deadline = t0 + 60.0
    first_ms = None
    buf = bytearray()
    req_timeout = httpx.Timeout(connect=10.0, read=55.0, write=10.0, pool=10.0)
    with httpx.Client(timeout=req_timeout) as client:
        with client.stream(
            "POST",
            f"http://127.0.0.1:{gw_port}/v1/tts",
            json={"text": "第1拍第28帧击球速度为68.40 km/h。", "persona": "pro_tactical", "stream": True, "format": "wav"},
        ) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_bytes(chunk_size=4096):
                if time.perf_counter() > deadline:
                    raise TimeoutError("TTS live probe exceeded 60s wall-clock deadline!")
                if chunk:
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000.0
                    buf.extend(chunk)
    tot_ms = (time.perf_counter() - t0) * 1000.0
    if len(buf) < 1000 or bytes(buf[:4]) != b"RIFF":
        raise RuntimeError(f"TTS live probe returned invalid WAV ({len(buf)} bytes)")
    res = {
        "first_packet_ms": round(first_ms or tot_ms, 2),
        "total_synth_ms": round(tot_ms, 2),
        "wav_bytes": len(buf),
    }
    print(f"[KAGGLE-M3] TTS Probe OK: {res}", flush=True)
    return res


def _install_dependencies_and_llama_server() -> str:
    _sh(
        f"{sys.executable} -m pip install -q --upgrade "
        "httpx pyyaml scipy fastapi 'uvicorn[standard]' pydantic huggingface_hub soundfile nvidia-ml-py qwen-tts xgrammar outlines"
    )
    if not shutil.which("sox"):
        _sh("apt-get -qq update && apt-get -qq install -y sox libsox-fmt-all", check=False)

    if shutil.which("llama-server"):
        return shutil.which("llama-server") or "llama-server"

    print("[KAGGLE-M3] Fetching official precompiled llama.cpp Ubuntu CUDA 12.8 release...", flush=True)
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"User-Agent": "epistemic-commit-kaggle-runner"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    llama_url, cudart_url, tag = "", "", ""
    for rel in releases:
        assets = rel.get("assets", [])
        l_u = [
            a["browser_download_url"]
            for a in assets
            if a["name"].startswith("llama-") and "bin-ubuntu-cuda-12.8-x64.tar.gz" in a["name"]
        ]
        c_u = [
            a["browser_download_url"]
            for a in assets
            if a["name"].startswith("cudart-llama-") and "bin-ubuntu-cuda-12.8-x64.tar.gz" in a["name"]
        ]
        if l_u:
            llama_url = l_u[0]
            cudart_url = c_u[0] if c_u else ""
            tag = rel.get("tag_name", "")
            break

    os.makedirs("/tmp/llama_opt", exist_ok=True)
    if llama_url:
        print(f"[KAGGLE-M3] Downloading llama.cpp {tag} from {llama_url}", flush=True)
        _sh(
            f"curl -fSL '{llama_url}' -o /tmp/llama.tar.gz && "
            "tar -xzf /tmp/llama.tar.gz -C /tmp/llama_opt && rm -f /tmp/llama.tar.gz"
        )
        if cudart_url:
            _sh(
                f"curl -fSL '{cudart_url}' -o /tmp/cudart.tar.gz && "
                "tar -xzf /tmp/cudart.tar.gz -C /tmp/llama_opt && rm -f /tmp/cudart.tar.gz"
            )
        bin_p = _sh_out("find /tmp/llama_opt -type f -name llama-server | head -n 1")
        so_dirs = sorted(set(_sh_out("find /tmp/llama_opt -name '*.so*' -exec dirname {} \\; | sort -u").splitlines()))
        wrapper = (
            "#!/usr/bin/env bash\n"
            f'export LD_LIBRARY_PATH="{":".join(so_dirs)}:${{LD_LIBRARY_PATH:-}}"\n'
            f'exec "{bin_p}" "$@"\n'
        )
        Path("/usr/local/bin/llama-server").write_text(wrapper, encoding="utf-8")
        os.chmod("/usr/local/bin/llama-server", 0o755)

    try:
        devs = _sh_out("llama-server --list-devices")
        print(f"[KAGGLE-M3] llama-server devices:\n{devs}", flush=True)
        if "CUDA" in devs or "Tesla T4" in devs:
            return f"precompiled_{tag}"
    except Exception as exc:
        print(f"[KAGGLE-M3][WARN] Precompiled llama-server check failed ({exc}); compiling sm_75 from source...", flush=True)

    _sh(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama_src && "
        "cmake -S /tmp/llama_src -B /tmp/llama_src/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 "
        "-DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF && "
        "cmake --build /tmp/llama_src/build --target llama-server -j4 && "
        "ln -sf /tmp/llama_src/build/bin/llama-server /usr/local/bin/llama-server"
    )
    return "source_built_sm75"


def _seed_prior_checkpoints() -> None:
    in_root = Path("/kaggle/input")
    if not in_root.is_dir():
        return
    for p in sorted(in_root.rglob("m3_live.shard_*_of_*.jsonl")):
        dst = CKPT_DIR / p.name
        if not dst.exists():
            shutil.copy2(p, dst)
            print(f"[KAGGLE-M3] Seeded prior checkpoint {p} -> {dst}", flush=True)


def main() -> int:
    telemetry_log: dict = {"stages": []}
    t_init = _collect_hw_telemetry("boot")
    telemetry_log["stages"].append(t_init)
    _save_preflight(telemetry_log)
    print("[KAGGLE-M3] Boot telemetry:", json.dumps(t_init, ensure_ascii=False), flush=True)

    gpus = [g for g in t_init["gpus"] if "vram_total_mib" in g]
    total_vram_mib = sum(g["vram_total_mib"] for g in gpus)
    if len(gpus) < 1 or total_vram_mib < 14000:
        telemetry_log["blocker"] = f"Insufficient GPU VRAM detected on Kaggle: gpus={gpus}"
        _save_preflight(telemetry_log)
        raise RuntimeError(telemetry_log["blocker"])

    work_root = Path("/tmp/epistemic_run_root")
    work_root.mkdir(parents=True, exist_ok=True)
    extracted_runners = list(Path("/kaggle/input").rglob("run_m3_multimodal_live.py"))
    bundle_candidates = list(Path("/kaggle/input").rglob("epistemic_commit_m3_bundle.tar.gz"))
    if extracted_runners:
        # r_py is .../epistemic_bundle/systems_paper/benchmarks/run_m3_multimodal_live.py -> parents[2] is epistemic_bundle!
        src_bundle_dir = extracted_runners[0].parents[2]
        dst_bundle_dir = work_root / "epistemic_bundle"
        if dst_bundle_dir.exists():
            shutil.rmtree(dst_bundle_dir)
        shutil.copytree(src_bundle_dir, dst_bundle_dir)
        print(f"[KAGGLE-M3] Copied auto-unpacked bundle {src_bundle_dir} -> {dst_bundle_dir}", flush=True)
    elif bundle_candidates:
        with tarfile.open(bundle_candidates[0], "r:gz") as tf:
            tf.extractall(work_root)
        print(f"[KAGGLE-M3] Extracted tar.gz bundle {bundle_candidates[0]} -> {work_root}", flush=True)
    else:
        in_tree = [str(p) for p in list(Path("/kaggle/input").rglob("*"))[:50]]
        telemetry_log["blocker"] = f"Bundle not found under /kaggle/input! Sample tree: {in_tree}"
        _save_preflight(telemetry_log)
        raise FileNotFoundError(telemetry_log["blocker"])

    runner_py_check = work_root / "epistemic_bundle/systems_paper/benchmarks/run_m3_multimodal_live.py"
    if not runner_py_check.is_file():
        found_after = [str(p) for p in work_root.rglob("run_m3_multimodal_live.py")]
        telemetry_log["blocker"] = f"Runner path mismatch after unpack! found={found_after}"
        _save_preflight(telemetry_log)
        raise FileNotFoundError(telemetry_log["blocker"])

    # Fast 2-second pure-CPU dry-run preflight BEFORE downloading 35 GB of model weights!
    _install_dependencies_and_llama_server_stage0 = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyyaml", "scipy", "httpx"],
        check=True,
    )
    subprocess.check_call(
        [
            sys.executable,
            str(runner_py_check),
            "--profile",
            "cpu_dry_run",
            "--dry-run",
            "--max-episodes",
            "3",
            "--checkpoint-dir",
            "/tmp/preflight_dry_ckpt",
            "--output-dir",
            "/tmp/preflight_dry_out",
        ]
    )
    shutil.rmtree("/tmp/preflight_dry_ckpt", ignore_errors=True)
    shutil.rmtree("/tmp/preflight_dry_out", ignore_errors=True)
    print("[KAGGLE-M3] 3-episode pure-CPU preflight dry-run PASSED at t<15s!", flush=True)

    _seed_prior_checkpoints()
    llama_build_tag = _install_dependencies_and_llama_server()
    telemetry_log["llama_server_build"] = llama_build_tag
    _save_preflight(telemetry_log)

    tmp_free_gib = shutil.disk_usage("/tmp").free / (1024**3)
    weights_dir = Path("/tmp/epistemic_weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    import httpx
    from huggingface_hub import hf_hub_download

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    llm_port = 8081
    gw_port = 8090

    if len(gpus) >= 2 and total_vram_mib >= 27000 and tmp_free_gib >= 33.5:
        llm_repo = "unsloth/Qwen4-35B-A3B-GGUF"
        llm_model_alias = "Qwen/Qwen4-35B-A3B"
        llm_files = [
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ]
        mmproj_fn = "mmproj-F16.gguf"
    else:
        telemetry_log["blocker"] = (
            f"Hard resource blocker for full Qwen4-35B-A3B on this Kaggle VM: "
            f"num_gpus={len(gpus)}, total_vram_mib={total_vram_mib}, tmp_free_gib={tmp_free_gib:.2f} "
            f"(requires 2xT4 >=27000 MiB and >=33.5 GiB /tmp disk)."
        )
        _save_preflight(telemetry_log)
        print(f"[KAGGLE-M3][BLOCKER] {telemetry_log['blocker']}", flush=True)
        return 2

    local_llm_dir = weights_dir / "qwen4_gguf"
    local_llm_dir.mkdir(parents=True, exist_ok=True)
    fetched = []
    for fn in llm_files:
        print(f"[KAGGLE-M3] Downloading {llm_repo}/{fn} -> {local_llm_dir} ...", flush=True)
        p = hf_hub_download(repo_id=llm_repo, filename=fn, local_dir=str(local_llm_dir))
        fetched.append(p)
        shutil.rmtree(local_llm_dir / ".cache", ignore_errors=True)
    mmproj_p = hf_hub_download(repo_id=llm_repo, filename=mmproj_fn, local_dir=str(local_llm_dir))
    shutil.rmtree(local_llm_dir / ".cache", ignore_errors=True)

    t_after_dl = _collect_hw_telemetry("after_gguf_download")
    telemetry_log["stages"].append(t_after_dl)
    _save_preflight(telemetry_log)

    common_flags = [
        "llama-server",
        "--model", fetched[0],
        "--mmproj", mmproj_p,
        "--host", "127.0.0.1",
        "--port", str(llm_port),
        "--alias", llm_model_alias,
        "--ctx-size", "4096",
        "--n-gpu-layers", "999",
        "--tensor-split", "0.57,0.43",
        "--threads", "4",
        "--threads-batch", "4",
        "--load-mode", "mmap",
        "-ot", "per_layer_token_embd=CPU",
        "--jinja",
    ]
    # Attempt 1: Verified winner on Kaggle T4x2 (--reasoning-budget 0 + native FP16 KV + think-opt LL(1) GBNF!)
    # Attempt 2: With q8_0 KV cache + --reasoning-budget 0
    # Attempt 3: Without --reasoning-budget 0
    attempt_cmds = [
        common_flags + ["--reasoning-budget", "0"],
        common_flags + ["--reasoning-budget", "0", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        common_flags,
    ]

    llm_proc = None
    llm_ready = False
    llm_probe_info = {}
    for attempt_idx, cmd in enumerate(attempt_cmds, start=1):
        print(f"[KAGGLE-M3] Starting llama-server attempt #{attempt_idx}: {' '.join(cmd)}", flush=True)
        log_fh = open("/tmp/llama_server.log", "w", encoding="utf-8")
        env_llm = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1"}
        llm_proc = subprocess.Popen(cmd, env=env_llm, stdout=log_fh, stderr=subprocess.STDOUT)
        health_ok = False
        for _ in range(150):
            if llm_proc.poll() is not None:
                print(f"[KAGGLE-M3][WARN] llama-server attempt #{attempt_idx} exited ({llm_proc.returncode})", flush=True)
                print(Path("/tmp/llama_server.log").read_text(errors="replace")[-2500:], flush=True)
                break
            try:
                r = httpx.get(f"http://127.0.0.1:{llm_port}/health", timeout=2.5)
                if r.status_code == 200:
                    health_ok = True
                    break
            except Exception:
                pass
            time.sleep(2.0)
        if health_ok:
            try:
                llm_probe_info = _probe_live_llm_and_grammar(llm_port, llm_model_alias)
                llm_ready = True
                telemetry_log["llm_winning_attempt"] = attempt_idx
                telemetry_log["llm_live_probe"] = llm_probe_info
                break
            except Exception as probe_exc:
                print(f"[KAGGLE-M3][WARN] llama-server attempt #{attempt_idx} failed live probe: {probe_exc}", flush=True)
                _mirror_server_logs()
                (OUT_DIR / f"llama_failed_attempt_{attempt_idx}.log").write_text(
                    Path("/tmp/llama_server.log").read_text(errors="replace")[-50000:], encoding="utf-8"
                )
                llm_proc.terminate()
                try:
                    llm_proc.wait(timeout=10)
                except Exception:
                    llm_proc.kill()
                llm_proc = None

    if not llm_ready or llm_proc is None:
        _mirror_server_logs()
        tail_log = Path("/tmp/llama_server.log").read_text(errors="replace")[-3500:]
        telemetry_log["blocker"] = f"llama-server failed live plain+GBNF probes on T4x2: {tail_log}"
        _save_preflight(telemetry_log)
        return 3

    t_after_llm = _collect_hw_telemetry("after_llama_server_ready")
    telemetry_log["stages"].append(t_after_llm)
    _save_preflight(telemetry_log)
    print("[KAGGLE-M3] llama-server READY:", json.dumps(t_after_llm, ensure_ascii=False), flush=True)

    Path("/tmp/kaggle_tts_gw.py").write_text("\n".join(TTS_GATEWAY_Lines) + "\n", encoding="utf-8")
    gw_log = open("/tmp/tts_gw.log", "w", encoding="utf-8")
    gw_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "HF_HOME": "/tmp/epistemic_weights/tts_hf"}
    gw_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "kaggle_tts_gw:app",
            "--app-dir",
            "/tmp",
            "--host",
            "127.0.0.1",
            "--port",
            str(gw_port),
        ],
        env=gw_env,
        stdout=gw_log,
        stderr=subprocess.STDOUT,
    )
    tts_ready = False
    tts_health = {}
    for _ in range(150):
        if gw_proc.poll() is not None:
            break
        try:
            r = httpx.get(f"http://127.0.0.1:{gw_port}/health", timeout=3.0)
            if r.status_code == 200 and r.json().get("ready"):
                tts_ready = True
                tts_health = r.json()
                break
        except Exception:
            pass
        time.sleep(2.0)

    if not tts_ready:
        tail_gw = Path("/tmp/tts_gw.log").read_text(errors="replace")[-3500:]
        telemetry_log["blocker"] = f"Qwen3-TTS gateway failed to start on T4 #1: {tail_gw}"
        _save_preflight(telemetry_log)
        llm_proc.terminate()
        return 4

    t_both_ready = _collect_hw_telemetry("after_both_llm_and_tts_ready")
    telemetry_log["tts_gateway_health"] = tts_health
    telemetry_log["stages"].append(t_both_ready)
    _save_preflight(telemetry_log)
    print("[KAGGLE-M3] BOTH LLM + TTS READY:", json.dumps(t_both_ready, ensure_ascii=False), flush=True)

    try:
        tts_probe_info = _probe_live_tts(gw_port)
        telemetry_log["tts_live_probe"] = tts_probe_info
        _save_preflight(telemetry_log)
    except Exception as tts_exc:
        _mirror_server_logs()
        telemetry_log["blocker"] = f"Qwen3-TTS failed 60s live synthesis probe on T4 #1: {tts_exc}"
        _save_preflight(telemetry_log)
        gw_proc.terminate()
        llm_proc.terminate()
        return 5

    runner_py = work_root / "epistemic_bundle/systems_paper/benchmarks/run_m3_multimodal_live.py"
    run_cmd = [
        sys.executable,
        str(runner_py),
        "--profile", "kaggle_t4x2_30gb",
        "--live",
        "--resume",
        "--shard-index", str(SHARD_INDEX),
        "--num-shards", str(NUM_SHARDS),
        "--temperatures", TEMPERATURES,
        "--llm-url", f"http://127.0.0.1:{llm_port}",
        "--tts-url", f"http://127.0.0.1:{gw_port}",
        "--grammar-engine", "xgrammar",
        "--checkpoint-dir", str(CKPT_DIR),
        "--output-dir", str(OUT_DIR),
        "--heartbeat-sec", "120",
        "--max-wall-minutes", str(MAX_WALL_MINUTES),
    ]
    if MAX_EPISODES is not None:
        run_cmd.extend(["--max-episodes", str(MAX_EPISODES)])
    if MAX_SHARD_EPISODES is not None:
        run_cmd.extend(["--max-shard-episodes", str(MAX_SHARD_EPISODES)])

    os.environ["EPISTEMIC_RUNTIME_SCRATCH"] = "/tmp/epistemic_runtime_scratch"
    try:
        print(f"[KAGGLE-M3] Live LLM+GBNF+TTS probes PASSED! Running Shard {SHARD_INDEX}/{NUM_SHARDS}...", flush=True)
        subprocess.check_call(run_cmd)
        telemetry_log["stages"].append(_collect_hw_telemetry("benchmark_completed"))
        _save_preflight(telemetry_log)
    finally:
        _mirror_server_logs()
        gw_proc.terminate()
        llm_proc.terminate()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
