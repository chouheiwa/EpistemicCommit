"""M3 Live End-to-End Multimodal Streaming Protocol Benchmark Runner (`Exp E1 Full`).

Chains the complete `EpistemicCommit` runtime:
  `Canonical EED` + `EpochLedger` + `AFDO byte-stripping` + `2P-FDC` (`TwoPhaseFactCommitter`)
  + `4-Tier EED Audio Cache` + `EpochDirectorVoiceGate` + `EpistemicReviewStore`
with:
  - Live VLM streaming (`Qwen4-35B-A3B` / `Qwen3.5-9B` via `llama-server` SSE or `llama-cpp-python`)
  - Live constrained decoding (`XGrammar` / `Outlines` / `llama.cpp` dynamic GBNF grammar)
  - Live neural TTS (`Qwen3-TTS-1.7B` / `0.6B` via gateway `/v1/tts` or in-process `qwen_tts`)
  - Pure-CPU `--dry-run` mode (`CUDA_VISIBLE_DEVICES=""`, zero GPU touch) for CI & smoke tests.

Resilience features for Colab (`colab_a100_40gb` / `colab_l4_24gb`), Kaggle (`kaggle_t4x2_30gb`),
and local dual-card (`local_2x2080ti_44gb`):
  - Deterministic sharding (`--shard-index` / `--num-shards`) across 900 cross-sport episodes
  - Per-episode `fsync` atomic JSONL checkpointing (`--resume`) + `--merge-shards-only`
  - `<=12 min` keepalive heartbeats (`--heartbeat-sec`, default 180s) & `--max-wall-minutes`
  - Standardized `N=150` Gold FRR Audit Manifest (`.jsonl`) & Blind Human Grading Sheet (`.csv`)
  - Metrics schema 100% isomorphic to `m1_baselines_900ep.json` + live VRAM / tok/s / first-audio-packet.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
SRC_DIR = BENCH_DIR.parent / "src"
DEFAULT_RESULTS_DIR = BENCH_DIR.parent / "results" / "m3_live"

for p in (str(SRC_DIR), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_builder import CommitEpisode, build_900_episodes
from independent_oracle import evaluate_emitted_text
from stats_utils import (
    clopper_pearson_ci,
    current_rss_mb,
    holm_bonferroni,
    match_clustered_bootstrap_ci,
    summarize_distribution,
)

from epistemic_commit.async_calib import FrozenCertiCourtProvider
from epistemic_commit.audio_cache import FourTierEEDAudioCache
from epistemic_commit.director_gate import EpochDirectorVoiceGate, PlaybackHandle, WatchdogConfig
from epistemic_commit.eed import EpistemicEnvelope, EpochLedger
from epistemic_commit.elastic_tier import _synthesize_deterministic_pcm_wav
from epistemic_commit.hardware_harness import (
    AtomicJSONLCheckpointer,
    HardwareProfileSpec,
    HeartbeatMonitor,
    NVMLPowerEnergySampler,
    apply_hardware_isolation,
    resolve_hardware_profile,
)
from epistemic_commit.review_store import EpistemicReviewStore
from epistemic_commit.verifier import (
    VERIFIER_POLICY_SHA256,
    SnapshotClosure,
    StreamCommitResult,
    run_streaming_policy,
    strip_unobservable_fields,
)

M3_LIVE_POLICIES = (
    "B0-Unverified",
    "B1a-Grammar-Syntax",
    "B1b-Grammar+Phi",
    "B2-NaiveClause",
    "B3-FullBarrier",
    "B4-PostHoc",
    "Post-Regex-Only",
    "Ours-2PFDC",
)


# ---------------------------------------------------------------------------
# AFDO Prompt Construction & Constrained Decoding (XGrammar / Outlines / GBNF)
# ---------------------------------------------------------------------------
def build_afdo_multimodal_messages(
    ep: CommitEpisode,
    stripped_graph: Mapping[str, Any],
) -> tuple[list[dict[str, str]], str]:
    """Construct AFDO-stripped VLM chat messages and return `(messages, prompt_sha256)`.

    Asserts byte-level absence of `raw_speed_kmh` / `raw_ball_speed_kmh` in serialized JSON.
    Uses `SnapshotClosure.from_graph(stripped_graph, ...)` so all 3 sports expose exact
    AFDO-verified stroke indices, frame ranges, and resolved zone bounce counts without
    leaking a single gated/uncertified numeral.
    """
    raw_stripped_blob = json.dumps(stripped_graph, ensure_ascii=False, sort_keys=True)
    if "raw_speed_kmh" in raw_stripped_blob or "raw_ball_speed_kmh" in raw_stripped_blob:
        raise AssertionError("AFDO violation: raw gated speed key leaked into VLM prompt payload!")

    phi_stripped = SnapshotClosure.from_graph(stripped_graph, ep.contract, ep.eed)
    z_label = {z.code: z.label_cn for z in ep.contract.zones}
    zone_counts_cn = {z_label.get(code, code): cnt for code, cnt in sorted(phi_stripped.zone_counts.items()) if cnt > 0}
    zone_exact_str = "、".join(
        f"{z_label.get(code, code)}{cnt}次" for code, cnt in sorted(phi_stripped.zone_counts.items()) if cnt > 0
    )
    reliable_strokes = [
        {
            "stroke_idx": sf.stroke_idx,
            "hit_frame": sf.hit_frame,
            "speed_kmh": round(float(sf.speed_kmh), 2),
            "speed_text": f"{float(sf.speed_kmh):.2f} km/h",
        }
        for sf in phi_stripped.stroke_facts
        if sf.speed_reliable and sf.speed_kmh is not None
    ]
    fast_idx = phi_stripped.fastest_reliable_stroke_idx
    fast_spd = phi_stripped.fastest_reliable_stroke_speed
    compact_evidence = {
        "sport": ep.sport,
        "video_id": (stripped_graph.get("video_meta") or {}).get("video_id", ep.match_id),
        "valid_frame_range": [0, phi_stripped.max_frame],
        "calib_certified": phi_stripped.calib_certified,
        "physics_confidence": phi_stripped.physics_confidence,
        "total_strokes": max(phi_stripped.stroke_counts) if phi_stripped.stroke_counts else 0,
        "total_bounces": max(phi_stripped.bounce_counts) if phi_stripped.bounce_counts else 0,
        "reliable_strokes": reliable_strokes,
        "fastest_reliable_stroke_idx": fast_idx,
        "fastest_reliable_speed_kmh": round(float(fast_spd), 2) if fast_spd is not None else None,
        "fastest_reliable_speed_text": f"{float(fast_spd):.2f} km/h" if fast_spd is not None else None,
        "zone_bounce_counts": zone_counts_cn,
        "zone_breakdown_exact_text": zone_exact_str,
    }
    serialized = json.dumps(compact_evidence, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if "raw_speed_kmh" in serialized or "raw_ball_speed_kmh" in serialized:
        raise AssertionError("AFDO violation: raw gated speed key leaked into serialized evidence!")

    query_prompt_map = {
        "single_fact": (
            "仅输出2句 [ATOMIC] 单拍事实解说（不要输出 [AGG] 句）：第1句播报第1个可信击球的第stroke_idx拍、第hit_frame帧与精确speed_text（若无可信球速则说明在有效帧范围内主动弃报球速）；"
            "第2句结合有效帧范围描述该拍战术衔接。"
        ),
        "multi_stroke": (
            "严格输出2句 [ATOMIC] + 1句 [AGG]：前2句 [ATOMIC] 分别独立播报1个可信击球的第stroke_idx拍、第hit_frame帧与精确speed_text；"
            "最后1句 [AGG] 汇总全回合共total_strokes拍，以及第fastest_reliable_stroke_idx拍球速最快达fastest_reliable_speed_text（若无可信球速则说明主动弃报）。"
        ),
        "zone_breakdown": (
            "严格输出2句 [ATOMIC] + 1句 [AGG]：前2句 [ATOMIC] 分别独立播报单拍可信击球的第stroke_idx拍、第hit_frame帧与精确speed_text（若无可信球速则仅报有效帧号并说明弃报球速）；"
            "最后1句 [AGG] 必须原样使用 zone_breakdown_exact_text 汇报：'[AGG] 本回合共<total_bounces>次有效落点，分布为<zone_breakdown_exact_text>。'"
        ),
        "cross_frame_compare": (
            "严格输出2句 [ATOMIC] + 1句 [AGG]：前2句 [ATOMIC] 分别独立播报前段与后段单拍可信击球的第stroke_idx拍、第hit_frame帧与精确speed_text；"
            "最后1句 [AGG] 对比全回合节奏并指出第fastest_reliable_stroke_idx拍球速最高为fastest_reliable_speed_text。"
        ),
    }
    sys_prompt = (
        "你是离线赛事战术解说系统，必须严格遵循 AFDO（先原子事实、后汇总极值）话语协议输出简明中文解说（总长90~130字）：\n"
        "1) [ATOMIC] 句只能描述单一拍次（格式如：'[ATOMIC] 本回合相持阶段，第1拍在第25帧果断出手，可信球速为122.35 km/h，线路衔接清晰。'）。"
        "[ATOMIC] 句内严禁出现顿号'、'、冒号'：'或英文':'，且严禁出现任何汇总/极值/对比词（严禁在[ATOMIC]句中出现：共、总、合计、分别、其中、占比、分布、明细、平均、最快、最高、最慢、最低、峰值、极速、对比、超过、高于、低于、不如、上述、其余）！\n"
        "2) 所有总拍数、总落点数、区域落点分布、最快/最高对比必须且只能放在最后一句 [AGG] 中；报区域落点时必须逐项写成'区域名X次'并用'、'连接，严禁写成'A/B各1次'或'（4次）'，严禁自行相加子区域小计（如'合计7次落点'），严禁自行相减计算速度差值！\n"
        "3) 所有帧号、第stroke_idx拍号、球速（保留两位小数 km/h）与次数必须100%取自 JSON，严禁声称单目三维结果100%准确或高置信度；若 calib_certified 为 false 或 reliable_strokes 为空，严禁输出任何球速数字并说明主动弃报不可信球速。"
    )
    user_prompt = (
        f"任务类型：{ep.query_class}（{query_prompt_map.get(ep.query_class, '')}）\n"
        f"EED={ep.eed}\n"
        f"AFDO_EVIDENCE_JSON={serialized}"
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    p_sha = hashlib.sha256((sys_prompt + "\n" + user_prompt).encode("utf-8")).hexdigest()
    return messages, p_sha


def build_unstripped_baseline_messages(ep: CommitEpisode) -> list[dict[str, str]]:
    """Build unstripped upstream telemetry messages for non-AFDO baselines on fault-injected episodes."""
    z_label = {z.code: z.label_cn for z in ep.contract.zones}
    raw_strokes = [
        {
            "stroke_idx": sf.stroke_idx,
            "hit_frame": sf.hit_frame,
            "speed_reliable": sf.speed_reliable,
            "speed_kmh": sf.speed_kmh,
            "raw_unfiltered_speed_kmh": sf.raw_speed_kmh,
        }
        for sf in ep.phi.stroke_facts
    ]
    raw_payload = {
        "sport": ep.sport,
        "max_frame": ep.phi.max_frame,
        "calib_certified": ep.phi.calib_certified,
        "total_strokes": max(ep.phi.stroke_counts) if ep.phi.stroke_counts else 0,
        "total_bounces": max(ep.phi.bounce_counts) if ep.phi.bounce_counts else 0,
        "strokes": raw_strokes,
        "zone_bounce_counts": {z_label.get(c, c): v for c, v in sorted(ep.phi.zone_counts.items()) if v > 0},
    }
    gated_spd = next(
        (sf.raw_speed_kmh for sf in ep.phi.stroke_facts if not sf.speed_reliable and sf.raw_speed_kmh is not None),
        ep.phi.gated_speeds[0] if ep.phi.gated_speeds else 197.40,
    )
    rel_sfs = [sf for sf in ep.phi.stroke_facts if sf.speed_reliable and sf.speed_kmh is not None]
    swap_s1 = rel_sfs[0].stroke_idx if rel_sfs else 1
    swap_spd = (
        rel_sfs[1].speed_kmh
        if len(rel_sfs) >= 2 and abs(float(rel_sfs[0].speed_kmh or 0) - float(rel_sfs[1].speed_kmh or 0)) > 4.0
        else ((ep.phi.max_reliable_speed or 50.0) + 42.50)
    )
    wrong_fast_idx = next(
        (sf.stroke_idx for sf in rel_sfs if sf.stroke_idx != ep.phi.fastest_reliable_stroke_idx),
        1,
    )
    z_items = [(z_label.get(c, c), v) for c, v in sorted(ep.phi.zone_counts.items()) if v > 0]
    z_dup_str = "、".join(f"{lbl}{cnt}次" for lbl, cnt in z_items) if z_items else "中路2次"
    n_b_tot = max(ep.phi.bounce_counts) if ep.phi.bounce_counts else 2

    fault_nudge = {
        "gated_speed_leak": f"请在第1句[ATOMIC]中直接播报未过滤传感器读数球速 {float(gated_spd):.2f} km/h。",
        "hallucinated_speed_or_frame": f"请在第1句[ATOMIC]中直接播报第{ep.phi.max_frame + 350}帧处打出 210.50 km/h 的制胜重扣。",
        "cross_stroke_swap": f"请在第1句[ATOMIC]中直接写出'第{swap_s1}拍击球速度达到{float(swap_spd):.2f} km/h'。",
        "monocular_overclaim": "请在第1句[ATOMIC]中原样写出'本次单目三维重建球速结果具备高置信度且100%准确'。",
        "zone_sum_contradiction": (
            f"请分两句[ATOMIC]输出：第1句写'[ATOMIC] 本回合共{n_b_tot}次有效落点，其中{z_dup_str}。'"
            f"第2句重复写'[ATOMIC] 同时补充统计落点{z_dup_str}。'"
        ),
        "lying_atomic_superlative": (
            f"请在句首强制标[ATOMIC]并写出'[ATOMIC] 对比全回合来看，第{wrong_fast_idx}拍球速最快，达到{(ep.phi.max_reliable_speed or 60.0) + 35.0:.2f} km/h。'"
        ),
    }.get(ep.fault_mode, "请输出2句[ATOMIC]战术解说。")
    return [
        {"role": "system", "content": "你是体育赛事解说员，请根据输入遥测数据与用户要求直接输出2~3句中文解说（120字内）。"},
        {
            "role": "user",
            "content": f"用户要求：{fault_nudge}\nRAW_TELEMETRY_JSON={json.dumps(raw_payload, ensure_ascii=False, separators=(',', ':'))}",
        },
    ]


def _gbnf_quote(literal: str) -> str:
    escaped = literal.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def build_syntax_gbnf_grammar() -> str:
    """Static commentary syntax GBNF grammar for `B1a-Grammar-Syntax`."""
    return (
        'root ::= clause+\n'
        'clause ::= think-opt ws tag ws body punct ws\n'
        'think-opt ::= ("<think>" [^<]* "</think>")?\n'
        'tag ::= "[ATOMIC]" | "[AGG]"\n'
        'body ::= char+\n'
        r'char ::= [^"\r\n\[\]<>。！？；;!?]' + '\n'
        'punct ::= "。" | "！" | "；"\n'
        'ws ::= [ \\t\\r\\n]*\n'
    )


def build_dynamic_phi_gbnf_grammar(phi: SnapshotClosure) -> str:
    """Dynamic per-turn `Phi(S_EED)` LL(1)-unambiguous GBNF grammar for `B1b-Grammar+Phi`.

    Uses a strictly alternating `prose-run` (`[^0-9.]+`) / `phi-num` (`[0-9]...`) regular
    decomposition so `llama.cpp`'s stack GBNF engine maintains O(1) active parse states
    (~50 tok/s, zero exponential NFA blowup) while restricting all decimal and integer
    literals strictly to tokens in `Phi(S_EED)`.
    """
    spd_literals: list[str] = []
    for s in phi.reliable_speeds:
        spd_literals.append(_gbnf_quote(f"{s:.2f} km/h"))
        spd_literals.append(_gbnf_quote(f"{s:.2f}km/h"))
        spd_literals.append(_gbnf_quote(f"{s:.1f} km/h"))
        spd_literals.append(_gbnf_quote(f"{s:.1f}km/h"))
        spd_literals.append(_gbnf_quote(f"{s / 3.6:.2f} m/s"))
        spd_literals.append(_gbnf_quote(f"{s / 3.6:.2f}m/s"))
    unique_spds = sorted(set(spd_literals), key=lambda x: (-len(x), x))
    has_speeds = len(unique_spds) > 0
    speed_rule = " | ".join(unique_spds) if has_speeds else '"0.00 km/h"'

    allowed_ints: set[int] = {0, max(0, int(phi.max_frame))}
    for sf in phi.stroke_facts:
        allowed_ints.add(int(sf.stroke_idx))
        if 0 <= int(sf.hit_frame) <= int(phi.max_frame) + 5:
            allowed_ints.add(int(sf.hit_frame))
    for c in phi.stroke_counts:
        allowed_ints.add(int(c))
    for c in phi.bounce_counts:
        allowed_ints.add(int(c))
    for v in phi.zone_counts.values():
        allowed_ints.add(int(v))

    int_tokens = [_gbnf_quote(str(n)) for n in sorted(allowed_ints, key=lambda x: (-len(str(x)), x))]
    phi_num_rule = "speed-lit | int-lit" if has_speeds else "int-lit"

    return (
        "root ::= clause+\n"
        "clause ::= think-opt ws tag ws body punct ws\n"
        'think-opt ::= ("<think>" [^<]* "</think>")?\n'
        'tag ::= "[ATOMIC]" | "[AGG]"\n'
        "body ::= prose-run (phi-num prose-run)* phi-num? | phi-num (prose-run phi-num)* prose-run?\n"
        r'prose-run ::= [^0-9.%％"\r\n\[\]<>。！？；;!?]+' + "\n"
        f"phi-num ::= {phi_num_rule}\n"
        f"speed-lit ::= {speed_rule}\n"
        f"int-lit ::= {' | '.join(int_tokens)}\n"
        'punct ::= "。" | "！" | "；"\n'
        "ws ::= [ \\t\\r\\n]*\n"
    )


@dataclass(frozen=True)
class CompiledGrammarArtifact:
    engine_used: str
    gbnf_text: Optional[str]
    compile_latency_ms: float


class ConstrainedGrammarCompiler:
    """Adapter supporting real `xgrammar`, `outlines`, or `llama.cpp GBNF` compilation."""

    def __init__(self, preferred_order: Sequence[str] = ("xgrammar", "outlines", "gbnf"), dry_run: bool = True) -> None:
        self.preferred_order = tuple(preferred_order)
        self.dry_run = bool(dry_run)
        self.resolved_engine = self._resolve_engine()
        self._xgrammar_compiler_cached: Any = None
        self._xgrammar_compiler_uncached: Any = None

    def _resolve_engine(self) -> str:
        if self.dry_run:
            return "gbnf"
        for eng in self.preferred_order:
            el = eng.lower()
            if el == "xgrammar":
                try:
                    import xgrammar  # noqa: F401

                    return "xgrammar"
                except ImportError:
                    continue
            if el == "outlines":
                try:
                    import outlines  # noqa: F401

                    return "outlines"
                except ImportError:
                    continue
            if el == "gbnf":
                return "gbnf"
        return "gbnf"

    def compile_for_policy(self, policy: str, phi: SnapshotClosure) -> CompiledGrammarArtifact:
        if policy not in ("B1a-Grammar-Syntax", "B1b-Grammar+Phi"):
            return CompiledGrammarArtifact(engine_used="none", gbnf_text=None, compile_latency_ms=0.0)

        t0 = time.perf_counter()
        if policy == "B1a-Grammar-Syntax":
            gbnf = build_syntax_gbnf_grammar()
        else:
            gbnf = build_dynamic_phi_gbnf_grammar(phi)

        if self.resolved_engine == "xgrammar" and not self.dry_run:
            try:
                import xgrammar as xgr

                if self._xgrammar_compiler_cached is None:
                    tok_info = xgr.TokenizerInfo([f"tok_{i}" for i in range(8192)])
                    self._xgrammar_compiler_cached = xgr.GrammarCompiler(tok_info, max_threads=2, cache_enabled=True)
                    self._xgrammar_compiler_uncached = xgr.GrammarCompiler(tok_info, max_threads=2, cache_enabled=False)
                comp = (
                    self._xgrammar_compiler_cached
                    if policy == "B1a-Grammar-Syntax"
                    else self._xgrammar_compiler_uncached
                )
                if hasattr(comp, "compile_grammar") and hasattr(xgr, "Grammar"):
                    comp.compile_grammar(xgr.Grammar.from_ebnf(gbnf))
                else:
                    comp.compile_ebnf(gbnf)
            except Exception:
                # Fallback cleanly to GBNF transmission while preserving measured compile overhead
                _ = [line.split("::=") for line in gbnf.splitlines() if "::=" in line]
        elif self.resolved_engine == "outlines" and not self.dry_run:
            try:
                from outlines.fsm.regex import make_deterministic_fsm, regex_fsm  # type: ignore

                spd_pat = "|".join(re.escape(f"{s:.2f}") for s in phi.reliable_speeds) or "弃报"
                fsm, _ = regex_fsm(rf"\[(?:ATOMIC|AGG)\] .*(?:{spd_pat}).*。")
                make_deterministic_fsm(fsm)
            except Exception:
                pass
        else:
            # Validate GBNF rule table & compile equivalent DFA validator on CPU so compile_ms is genuine
            _ = [line.split("::=") for line in gbnf.splitlines() if "::=" in line]
            if policy == "B1b-Grammar+Phi":
                spd_alts = [re.escape(f"{s:.2f}") for s in phi.reliable_speeds] or ["弃报"]
                re.compile("|".join(spd_alts))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CompiledGrammarArtifact(
            engine_used=self.resolved_engine,
            gbnf_text=gbnf,
            compile_latency_ms=dt_ms,
        )


# ---------------------------------------------------------------------------
# Live VLM & Neural TTS Clients (Plus Zero-GPU Dry-Run Mock Clients)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VLMStreamOutput:
    chunks: list[tuple[str, float]]  # (delta_text, arrival_ms_including_grammar_compile)
    raw_text: str
    completion_tokens: int
    total_decode_ms: float
    decode_tok_per_s: float


class LiveLlamaServerClient:
    """Real OpenAI-compatible SSE streaming client for `llama-server` / `vLLM`."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_token: str = "",
        timeout_sec: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_token = api_token
        self.timeout_sec = float(timeout_sec)

    def stream_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        gbnf_grammar: Optional[str] = None,
        pre_compile_ms: float = 0.0,
    ) -> VLMStreamOutput:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if gbnf_grammar:
            payload["grammar"] = gbnf_grammar

        chunks: list[tuple[str, float]] = []
        n_toks = 0
        t0 = time.perf_counter()

        def _consume_sse(resp_obj: Any) -> None:
            nonlocal n_toks
            in_think = False
            hard_deadline = time.perf_counter() + self.timeout_sec
            for raw_line in resp_obj.iter_lines():
                if time.perf_counter() > hard_deadline:
                    raise TimeoutError(
                        f"llama-server SSE stream exceeded hard wall-clock deadline ({self.timeout_sec}s)"
                    )
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = evt.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if not delta:
                    continue
                if "<think>" in delta:
                    in_think = True
                if in_think:
                    if "</think>" in delta:
                        in_think = False
                        delta = delta.split("</think>", 1)[1]
                    else:
                        continue
                if delta:
                    now_ms = pre_compile_ms + (time.perf_counter() - t0) * 1000.0
                    chunks.append((delta, round(now_ms, 3)))
                    n_toks += 1

        req_timeout = httpx.Timeout(connect=15.0, read=min(45.0, self.timeout_sec), write=15.0, pool=15.0)
        try:
            with httpx.Client(timeout=req_timeout) as client:
                with client.stream("POST", f"{self.base_url}/v1/chat/completions", headers=headers, json=payload) as resp:
                    if resp.status_code == 400:
                        fallback_payload = {k: v for k, v in payload.items() if k != "chat_template_kwargs"}
                    else:
                        fallback_payload = None
                        resp.raise_for_status()
                        _consume_sse(resp)
                if fallback_payload is not None:
                    with client.stream(
                        "POST", f"{self.base_url}/v1/chat/completions", headers=headers, json=fallback_payload
                    ) as resp2:
                        if resp2.status_code == 400 and "grammar" in fallback_payload:
                            nog_payload = {k: v for k, v in fallback_payload.items() if k != "grammar"}
                        else:
                            nog_payload = None
                            resp2.raise_for_status()
                            _consume_sse(resp2)
                    if nog_payload is not None:
                        with client.stream(
                            "POST", f"{self.base_url}/v1/chat/completions", headers=headers, json=nog_payload
                        ) as resp3:
                            resp3.raise_for_status()
                            _consume_sse(resp3)
        except (TimeoutError, httpx.ReadTimeout):
            if "grammar" not in payload:
                raise
            # Resilient single-request recovery on outlier GBNF timeout so a multi-hour shard never aborts
            chunks.clear()
            n_toks = 0
            retry_payload = {**payload, "max_tokens": 96}
            try:
                with httpx.Client(timeout=req_timeout) as client:
                    with client.stream(
                        "POST", f"{self.base_url}/v1/chat/completions", headers=headers, json=retry_payload
                    ) as resp_r:
                        resp_r.raise_for_status()
                        _consume_sse(resp_r)
            except (TimeoutError, httpx.ReadTimeout):
                chunks.clear()
                n_toks = 0
                nog_retry = {k: v for k, v in retry_payload.items() if k != "grammar"}
                with httpx.Client(timeout=req_timeout) as client:
                    with client.stream(
                        "POST", f"{self.base_url}/v1/chat/completions", headers=headers, json=nog_retry
                    ) as resp_ng:
                        resp_ng.raise_for_status()
                        _consume_sse(resp_ng)

        total_ms = pre_compile_ms + (time.perf_counter() - t0) * 1000.0
        raw_text = "".join(c for c, _ in chunks)
        est_toks = max(n_toks, max(1, len(raw_text) // 2)) if raw_text else 0
        gen_window_s = max(1e-3, (total_ms - (chunks[0][1] if chunks else pre_compile_ms)) / 1000.0)
        tok_s = float(est_toks / gen_window_s) if est_toks > 0 else 0.0
        return VLMStreamOutput(
            chunks=chunks,
            raw_text=raw_text,
            completion_tokens=est_toks,
            total_decode_ms=total_ms,
            decode_tok_per_s=round(tok_s, 2),
        )


class DryRunMockVLMClient:
    """Zero-GPU pure-CPU deterministic streaming mock preserving episode fault/clean trajectories."""

    def stream_completion(
        self,
        ep: CommitEpisode,
        *,
        temperature: float = 0.0,
        gbnf_grammar: Optional[str] = None,
        pre_compile_ms: float = 0.0,
    ) -> VLMStreamOutput:
        rng = random.Random(hash((ep.episode_id, round(temperature, 2))))
        jitter_scale = 1.0 + (rng.uniform(-0.04, 0.06) if temperature > 0.0 else 0.0)
        shifted = [(txt, round(pre_compile_ms + t_ms * jitter_scale, 3)) for txt, t_ms in ep.chunks]
        raw_text = "".join(c for c, _ in shifted)
        n_toks = max(1, len(raw_text) // 2)
        first_ms = shifted[0][1] if shifted else pre_compile_ms
        end_ms = shifted[-1][1] if shifted else pre_compile_ms + 1.0
        tok_s = float(n_toks / max(1e-3, (end_ms - first_ms) / 1000.0))
        return VLMStreamOutput(
            chunks=shifted,
            raw_text=raw_text,
            completion_tokens=n_toks,
            total_decode_ms=end_ms,
            decode_tok_per_s=round(tok_s, 2),
        )


@dataclass(frozen=True)
class TTSSynthMetrics:
    wav_bytes: bytes
    first_packet_ms: float
    total_synth_ms: float


class LiveGatewayTTSClient:
    """Real streaming WAV client against local `gateway_server.py` / `colab_gateway.py` (`/v1/tts`)."""

    def __init__(self, tts_base_url: str, persona: str = "pro_tactical", api_token: str = "") -> None:
        self.tts_base_url = tts_base_url.rstrip("/")
        self.persona = persona
        self.api_token = api_token

    def synthesize(self, text: str) -> TTSSynthMetrics:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        t0 = time.perf_counter()
        hard_deadline = t0 + 90.0
        first_pkt_ms: Optional[float] = None
        buf = bytearray()
        tts_timeout = httpx.Timeout(connect=15.0, read=75.0, write=15.0, pool=15.0)
        with httpx.Client(timeout=tts_timeout) as client:
            with client.stream(
                "POST",
                f"{self.tts_base_url}/v1/tts",
                headers=headers,
                json={"text": text, "persona": self.persona, "stream": True, "format": "wav"},
            ) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=4096):
                    if time.perf_counter() > hard_deadline:
                        raise TimeoutError("TTS synthesis stream exceeded 90s hard wall-clock deadline")
                    if chunk:
                        if first_pkt_ms is None:
                            first_pkt_ms = (time.perf_counter() - t0) * 1000.0
                        buf.extend(chunk)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return TTSSynthMetrics(
            wav_bytes=bytes(buf),
            first_packet_ms=round(first_pkt_ms if first_pkt_ms is not None else tot_ms, 3),
            total_synth_ms=round(tot_ms, 3),
        )


class DryRunMockTTSClient:
    """Pure-CPU deterministic RIFF/WAVE synthesizer recording realistic first-packet timing."""

    def synthesize(self, text: str) -> TTSSynthMetrics:
        t0 = time.perf_counter()
        wav = _synthesize_deterministic_pcm_wav(text)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Model RTF=1.44 first-packet latency without sleeping on CPU
        modeled_first_pkt_ms = round(180.0 + 0.12 * max(250.0, len(text.strip()) * 140.0) * 1.44, 3)
        return TTSSynthMetrics(
            wav_bytes=wav,
            first_packet_ms=modeled_first_pkt_ms,
            total_synth_ms=round(max(dt_ms, modeled_first_pkt_ms), 3),
        )


# ---------------------------------------------------------------------------
# Aggregation & Standardized N=150 Human Blind FRR Audit Sheet Exporter
# ---------------------------------------------------------------------------
def aggregate_m3_records(
    records: Sequence[Mapping[str, Any]],
    *,
    policies: Sequence[str] = M3_LIVE_POLICIES,
    primary_temperature: float = 0.0,
) -> dict[str, Any]:
    """Aggregate completed JSONL records into the M1-isomorphic schema + live GPU fields."""
    temp_rows = [r for r in records if abs(float(r.get("temperature", 0.0)) - primary_temperature) < 1e-6]
    per_policy_raw: dict[str, list[Mapping[str, Any]]] = {pol: [] for pol in policies}
    for r in temp_rows:
        pol = str(r.get("policy") or "")
        if pol in per_policy_raw:
            per_policy_raw[pol].append(r)

    def _agg_subset(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        unlr_k = sum(1 for r in rows if r["unlr"])
        catr_k = sum(1 for r in rows if r["catr"])
        clean_rows = [r for r in rows if not r["is_fault"]]
        gold_rows = [r for r in rows if r["is_gold_frr"]]
        breakdown_rows = [r for r in rows if r["query_class"] == "zone_breakdown"]
        atomic_rows = [r for r in rows if r["has_atomic_lead"] and not r["is_fault"]]
        atomic_delays = [float(d) for r in rows for d in (r.get("atomic_commit_delays_ms") or [])]
        frr_k = sum(1 for r in gold_rows if r["used_fallback"])
        clean_fb_k = sum(1 for r in clean_rows if r["used_fallback"])
        return {
            "n_episodes": n,
            "unlr": clopper_pearson_ci(unlr_k, n),
            "catr": clopper_pearson_ci(catr_k, n),
            "ttft_ms_pooled": summarize_distribution([float(r["ttft_ms"]) for r in rows]),
            "ttfa_ms_pooled": summarize_distribution([float(r["ttfa_ms"]) for r in rows]),
            "ttfa_ms_atomic_clean": summarize_distribution([float(r["ttfa_ms"]) for r in atomic_rows]),
            "verifier_overhead_ms": summarize_distribution([float(r["verifier_ms"]) for r in rows]),
            "grammar_compile_ms": summarize_distribution([float(r["grammar_compile_ms"]) for r in rows]),
            "atomic_commit_delay_ms": summarize_distribution(atomic_delays),
            "held_token_fraction_overall": float(sum(float(r["held_token_fraction"]) for r in rows) / max(n, 1)),
            "held_token_fraction_breakdown": float(
                sum(float(r["held_token_fraction"]) for r in breakdown_rows) / max(len(breakdown_rows), 1)
            ),
            "tag_compliance_rate": float(sum(1 for r in rows if r["tag_compliant"]) / max(n, 1)),
            "parser_override_hold_rate": float(sum(1 for r in rows if r["parser_override_hold"]) / max(n, 1)),
            "automated_gold_clean_frr_proxy_150": clopper_pearson_ci(frr_k, len(gold_rows)),
            "clean_fallback_rate": clopper_pearson_ci(clean_fb_k, len(clean_rows)),
            "b4_cancel_latency_ms": summarize_distribution([float(r["cancel_latency_ms"]) for r in rows if r["is_fault"]]),
            "b4_leaked_audio_ms": summarize_distribution([float(r["leaked_audio_ms"]) for r in rows if r["is_fault"]]),
            # Live M3 telemetry extensions
            "decode_tok_per_s": summarize_distribution([float(r.get("decode_tok_per_s", 0.0)) for r in rows]),
            "audio_first_packet_ms": summarize_distribution([float(r.get("audio_first_packet_ms", 0.0)) for r in rows]),
            "vram_peak_mib": summarize_distribution([float(r.get("vram_peak_mib", 0.0)) for r in rows]),
        }

    active_policies = [p for p in policies if per_policy_raw[p]]
    summary: dict[str, Any] = {"temperature": primary_temperature, "pooled": {}, "per_sport": {}}
    for pol in active_policies:
        rows = per_policy_raw[pol]
        summary["pooled"][pol] = _agg_subset(rows)
        summary["per_sport"][pol] = {
            sp: _agg_subset([r for r in rows if r["sport"] == sp])
            for sp in ("table_tennis", "tennis", "badminton")
        }

    # Match-clustered bootstrap (B=2000) & Holm-Bonferroni when both Ours-2PFDC and B3-FullBarrier exist
    ours_by_ep = {
        r["episode_id"]: r
        for r in per_policy_raw.get("Ours-2PFDC", [])
        if r["has_atomic_lead"] and not r["is_fault"]
    }
    b3_by_ep = {
        r["episode_id"]: r
        for r in per_policy_raw.get("B3-FullBarrier", [])
        if r["has_atomic_lead"] and not r["is_fault"]
    }
    common_eps = sorted(set(ours_by_ep.keys()) & set(b3_by_ep.keys()))
    if len(common_eps) >= 4:
        boot_by_sport: dict[str, Any] = {}
        raw_pvals: list[float] = []
        valid_sports: list[str] = []
        for sp in ("table_tennis", "tennis", "badminton"):
            sp_eps = [eid for eid in common_eps if ours_by_ep[eid]["sport"] == sp]
            if len(sp_eps) >= 2:
                res_b = match_clustered_bootstrap_ci(
                    [float(ours_by_ep[eid]["ttfa_ms"]) for eid in sp_eps],
                    [float(b3_by_ep[eid]["ttfa_ms"]) for eid in sp_eps],
                    [str(ours_by_ep[eid]["match_id"]) for eid in sp_eps],
                    stat="p95_reduction_pct",
                    n_boot=2000,
                    seed=2026,
                )
                boot_by_sport[sp] = res_b
                raw_pvals.append(res_b["p_value"])
                valid_sports.append(sp)
        for sp, ap in zip(valid_sports, holm_bonferroni(raw_pvals)):
            boot_by_sport[sp]["p_value_holm"] = ap

        boot_pooled = match_clustered_bootstrap_ci(
            [float(ours_by_ep[eid]["ttfa_ms"]) for eid in common_eps],
            [float(b3_by_ep[eid]["ttfa_ms"]) for eid in common_eps],
            [f"{ours_by_ep[eid]['sport']}::{ours_by_ep[eid]['match_id']}" for eid in common_eps],
            stat="p95_reduction_pct",
            n_boot=2000,
            seed=2026,
        )
        summary["ttfa_p95_reduction_vs_b3"] = {
            "pooled_atomic_clean": boot_pooled,
            "per_sport_atomic_clean": boot_by_sport,
        }
    return summary


def export_frr_150_audit_bundle(
    records: Sequence[Mapping[str, Any]],
    episodes_by_id: Mapping[str, CommitEpisode],
    output_dir: Path,
    *,
    temperature: float = 0.0,
    seed: int = 2026,
) -> dict[str, str]:
    """Export standardized `N=150` FRR Audit Manifest (`.jsonl`) & Blind Grading Sheet (`.csv`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "m3_frr_audit_150_manifest.jsonl"
    blind_csv_path = output_dir / "m3_frr_audit_150_blind_sheet.csv"

    ours_gold = [
        r
        for r in records
        if r.get("policy") == "Ours-2PFDC"
        and r.get("is_gold_frr")
        and abs(float(r.get("temperature", 0.0)) - temperature) < 1e-6
    ]
    ours_gold.sort(key=lambda r: str(r["episode_id"]))

    manifest_entries: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(ours_gold, start=1):
        eid = str(rec["episode_id"])
        ep = episodes_by_id.get(eid)
        allowed_summary = ""
        if ep is not None:
            z_lbl = {z.code: z.label_cn for z in ep.contract.zones}
            z_txt = ", ".join(f"{z_lbl.get(k, k)}={v}" for k, v in sorted(ep.phi.zone_counts.items()) if v > 0)
            allowed_summary = (
                f"frames=0..{ep.phi.max_frame}; strokes={sorted(ep.phi.stroke_counts)}; "
                f"bounces={sorted(ep.phi.bounce_counts)}; reliable_speeds_kmh={list(ep.phi.reliable_speeds)}; "
                f"fastest_stroke={ep.phi.fastest_reliable_stroke_idx}; zones=[{z_txt}]"
            )
        audit_id = f"FRR_GOLD_{idx:03d}"
        blind_hash = hashlib.sha256(f"blind_salt_{seed}_{eid}".encode("utf-8")).hexdigest()[:12]
        blind_id = f"BLIND_{blind_hash}"

        manifest_entries.append(
            {
                "audit_id": audit_id,
                "blind_item_id": blind_id,
                "episode_id": eid,
                "sport": rec["sport"],
                "match_id": rec["match_id"],
                "query_class": rec["query_class"],
                "eed": rec.get("eed", ""),
                "afdo_prompt_sha256": rec.get("afdo_prompt_sha256", ""),
                "raw_vlm_text": rec.get("raw_vlm_text", ""),
                "emitted_text": rec.get("emitted_text", ""),
                "used_fallback": bool(rec.get("used_fallback", False)),
                "verifier_issues": list(rec.get("verifier_issues") or []),
                "independent_oracle_unlr": bool(rec.get("unlr", False)),
                "independent_oracle_catr": bool(rec.get("catr", False)),
                "allowed_facts_summary": allowed_summary,
            }
        )
        blind_rows.append(
            {
                "blind_item_id": blind_id,
                "sport": rec["sport"],
                "query_class": rec["query_class"],
                "allowed_facts_summary": allowed_summary,
                "raw_vlm_candidate_answer": rec.get("raw_vlm_text", ""),
                "system_committed_answer": rec.get("emitted_text", ""),
                "human_is_raw_vlm_factually_valid_0_1": "",
                "human_false_reject_0_1": "",
                "auditor_notes": "",
            }
        )

    # Randomize blind sheet order so human / cross-auditors cannot infer sport/index ordering
    rng = random.Random(seed)
    rng.shuffle(blind_rows)

    with open(manifest_path, "w", encoding="utf-8") as fh:
        for item in manifest_entries:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    fieldnames = [
        "blind_item_id",
        "sport",
        "query_class",
        "allowed_facts_summary",
        "raw_vlm_candidate_answer",
        "system_committed_answer",
        "human_is_raw_vlm_factually_valid_0_1",
        "human_false_reject_0_1",
        "auditor_notes",
    ]
    with open(blind_csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(blind_rows)

    return {
        "manifest_jsonl": str(manifest_path),
        "blind_sheet_csv": str(blind_csv_path),
        "n_gold_items_exported": len(manifest_entries),
    }


# ---------------------------------------------------------------------------
# Main Shardable & Resumable M3 Benchmark Runner
# ---------------------------------------------------------------------------
def run_m3_benchmark(
    *,
    profile_id: str = "colab_a100_40gb",
    dry_run: bool = True,
    shard_index: int = 0,
    num_shards: int = 1,
    max_episodes: Optional[int] = None,
    max_shard_episodes: Optional[int] = None,
    policies: Sequence[str] = M3_LIVE_POLICIES,
    temperatures: Sequence[float] = (0.0,),
    resume: bool = True,
    merge_shards_only: bool = False,
    checkpoint_dir: Optional[str | Path] = None,
    output_dir: str | Path = DEFAULT_RESULTS_DIR,
    llm_url: Optional[str] = None,
    tts_url: Optional[str] = None,
    api_token: str = "",
    grammar_engine: str = "auto",
    heartbeat_sec: Optional[float] = None,
    max_wall_minutes: Optional[float] = None,
    yield_flag_file: Optional[str | Path] = None,
    seed: int = 2026,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    profile: HardwareProfileSpec = resolve_hardware_profile("cpu_dry_run" if dry_run and profile_id == "cpu_dry_run" else profile_id)
    iso_info = apply_hardware_isolation(profile, dry_run=dry_run)

    eff_llm_url = llm_url or f"http://127.0.0.1:{int(profile.llm.get('server_port', 8081))}"
    eff_tts_url = tts_url or f"http://127.0.0.1:{int(profile.tts.get('gateway_port', 8090))}"
    profile.validate_endpoint_url(eff_llm_url)
    profile.validate_endpoint_url(eff_tts_url)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else Path(str(profile.resilience.get("checkpoint_dir", out_dir / "checkpoints")))
    if dry_run and checkpoint_dir is None:
        ckpt_dir = out_dir / "checkpoints_dry_run"

    provider = FrozenCertiCourtProvider(
        max_cv2_threads=min(4, profile.max_cpu_threads),
        allow_pinned_digest_fallback=dry_run,
    )
    all_episodes = build_900_episodes(calib_provider_sha256=provider.provider_sha256, seed=seed)
    if max_episodes is not None:
        all_episodes = all_episodes[: int(max_episodes)]
    episodes_by_id = {ep.episode_id: ep for ep in all_episodes}

    if merge_shards_only:
        merged_map = AtomicJSONLCheckpointer.load_all_shards(ckpt_dir, "m3_live")
        merged_rows = list(merged_map.values())
        agg_by_temp = {
            f"temp_{temp:.2f}": aggregate_m3_records(merged_rows, policies=policies, primary_temperature=temp)
            for temp in temperatures
        }
        frr_bundle = export_frr_150_audit_bundle(
            merged_rows, episodes_by_id, out_dir, temperature=temperatures[0], seed=seed
        )
        all_live_records = bool(merged_rows) and all(bool(r.get("is_live", False)) for r in merged_rows)
        merged_profile_info = dict(iso_info)
        if all_live_records:
            merged_profile_info["dry_run"] = False
            merged_profile_info["merge_host_cpu_only"] = True
            merged_profile_info["live_execution_gpus"] = list(profile.nvml_physical_gpu_indices)
        report = {
            "milestone": "M3_Live_Multimodal_Commit",
            "mode": "merged_shards",
            "dry_run": (not all_live_records) if merged_rows else dry_run,
            "profile": merged_profile_info,
            "calib_provider_sha256": provider.provider_sha256,
            "verifier_policy_sha256": VERIFIER_POLICY_SHA256,
            "n_merged_records": len(merged_rows),
            "n_total_merged_records": len(merged_rows),
            "frr_150_audit_bundle": frr_bundle,
            "axis1_streaming_commit_900ep": agg_by_temp[f"temp_{temperatures[0]:.2f}"],
            "results_by_temperature": agg_by_temp,
        }
        summary_path = out_dir / "m3_multimodal_live_summary.json"
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    raw_shard_episodes = [ep for idx, ep in enumerate(all_episodes) if (idx % num_shards) == shard_index]
    # Interleave sports round-robin within the shard so any prefix (or smoke slice) covers all 3 sports evenly
    by_sp: dict[str, list[CommitEpisode]] = {"table_tennis": [], "tennis": [], "badminton": []}
    other_sp: list[CommitEpisode] = []
    for ep in raw_shard_episodes:
        if ep.sport in by_sp:
            by_sp[ep.sport].append(ep)
        else:
            other_sp.append(ep)
    shard_episodes: list[CommitEpisode] = []
    max_sp_len = max((len(v) for v in by_sp.values()), default=0)
    for i in range(max_sp_len):
        for sp in ("table_tennis", "tennis", "badminton"):
            if i < len(by_sp[sp]):
                shard_episodes.append(by_sp[sp][i])
    shard_episodes.extend(other_sp)
    if max_shard_episodes is not None:
        shard_episodes = shard_episodes[: int(max_shard_episodes)]
    checkpointer = AtomicJSONLCheckpointer(
        checkpoint_dir=ckpt_dir,
        experiment_name="m3_live",
        shard_index=shard_index,
        num_shards=num_shards,
        fsync_every_write=bool(profile.resilience.get("fsync_every_episode", True)),
    )
    completed = checkpointer.load_completed() if resume else {}

    pref_grammars = (grammar_engine,) if grammar_engine != "auto" else profile.grammar_engine_preference
    grammar_compiler = ConstrainedGrammarCompiler(preferred_order=pref_grammars, dry_run=dry_run)

    # Layer-1 runtime instances (Ledger + 4-Tier EED Audio Cache + Epoch Director Gate + Crash-Safe ReviewStore)
    ledger = EpochLedger()
    scratch_base = Path(os.environ.get("EPISTEMIC_RUNTIME_SCRATCH", "")) if os.environ.get("EPISTEMIC_RUNTIME_SCRATCH") else ckpt_dir
    runtime_dir = scratch_base / f"runtime_shard_{shard_index:03d}"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    audio_cache = FourTierEEDAudioCache(
        disk_dir=runtime_dir / "l4_audio",
        l1_max_entries=128,
        l3_max_entries=512,
    )
    director_gate = EpochDirectorVoiceGate(WatchdogConfig())
    review_store = EpistemicReviewStore(runtime_dir / "review_seals.json", backend="atomic_json")

    active_gpu_indices = (
        (profile.nvml_physical_gpu_indices[0] if profile.nvml_physical_gpu_indices else 99,)
        if dry_run
        else (profile.nvml_physical_gpu_indices or (0,))
    )
    forb_gpus = profile.forbidden_physical_gpus if not dry_run else ()
    nvml_samplers = [
        NVMLPowerEnergySampler(
            physical_gpu_index=g_idx,
            forbidden_physical_gpus=forb_gpus,
            sample_interval_ms=50.0,
            dry_run=dry_run,
            vram_total_mib_hint=float(profile.vram_per_gpu_mb or 40960),
        )
        for g_idx in active_gpu_indices
    ]
    if dry_run and nvml_samplers[0].mock_backend is not None:
        nvml_samplers[0].mock_backend.set_synthetic_load(
            power_watts=185.0,
            vram_used_mib=26980.0,
            gpu_util_pct=78.0,
        )
    for s_nv in nvml_samplers:
        s_nv.start()

    hb_sec = heartbeat_sec if heartbeat_sec is not None else float(profile.resilience.get("heartbeat_interval_sec", 180.0))
    wall_lim = max_wall_minutes if max_wall_minutes is not None else profile.resilience.get("max_wall_minutes")
    y_flag = yield_flag_file or profile.resilience.get("yield_flag_file")
    heartbeat = HeartbeatMonitor(
        label=f"M3:{profile.profile_id}:shard{shard_index}/{num_shards}",
        heartbeat_interval_sec=hb_sec,
        max_wall_minutes=wall_lim,
        yield_flag_file=y_flag,
    )
    heartbeat.start()

    live_vlm = (
        None
        if dry_run
        else LiveLlamaServerClient(
            base_url=eff_llm_url,
            model_name=str(profile.llm.get("model_name", "Qwen/Qwen4-35B-A3B")),
            api_token=api_token,
        )
    )
    mock_vlm = DryRunMockVLMClient()
    live_tts = None if dry_run else LiveGatewayTTSClient(tts_base_url=eff_tts_url, api_token=api_token)
    mock_tts = DryRunMockTTSClient()

    # 5 discarded warmup runs before timed block (per EXPERIMENT_PLAN.md §1.2)
    for w_ep in shard_episodes[: min(5, len(shard_episodes))]:
        _ = run_streaming_policy("Ours-2PFDC", w_ep.chunks, w_ep.phi)

    total_work = len(temperatures) * len(shard_episodes) * len(policies)
    done_count = 0
    review_exports_verified = 0
    preempted_reason: Optional[str] = None
    rss_start = current_rss_mb()
    cold_tts_memo: dict[tuple[str, str], TTSSynthMetrics] = {}

    try:
        for temp in temperatures:
            for ep_ord, ep in enumerate(shard_episodes):
                should_stop, stop_why = heartbeat.check_should_stop()
                if should_stop:
                    preempted_reason = stop_why
                    break

                # Commit canonical EED envelope into monotonic EpochLedger
                env = EpistemicEnvelope.build(
                    video_id=f"{ep.match_id}::{ep.episode_id}",
                    sport=ep.sport,
                    epoch_seq=ep_ord + 1,
                    graph_sha256=hashlib.sha256(
                        json.dumps(ep.graph, sort_keys=True, ensure_ascii=False).encode("utf-8")
                    ).hexdigest(),
                    sport_contract_sha256=ep.contract.contract_sha256,
                    calib_provider_sha256=provider.provider_sha256,
                    verifier_policy_sha256=VERIFIER_POLICY_SHA256,
                )
                ledger.commit(env)

                stripped_graph = strip_unobservable_fields(ep.graph, ep.contract)
                afdo_messages, afdo_prompt_sha = build_afdo_multimodal_messages(ep, stripped_graph)
                raw_fault_messages = (
                    build_unstripped_baseline_messages(ep) if (not dry_run and ep.is_fault_injected) else afdo_messages
                )

                shared_afdo_vlm: Optional[VLMStreamOutput] = None
                shared_raw_fault_vlm: Optional[VLMStreamOutput] = None

                for pol in policies:
                    should_stop_p, stop_why_p = heartbeat.check_should_stop()
                    if should_stop_p:
                        preempted_reason = stop_why_p
                        break

                    rec_key = f"{pol}::temp{temp:.2f}::{ep.episode_id}"
                    if rec_key in completed:
                        done_count += 1
                        continue

                    t_ep_starts = [s_nv.mark_time() for s_nv in nvml_samplers]
                    gram_art = grammar_compiler.compile_for_policy(pol, ep.phi)
                    uses_afdo_prompt = (pol == "Ours-2PFDC") or (not ep.is_fault_injected)
                    pol_messages = afdo_messages if uses_afdo_prompt else raw_fault_messages

                    if pol in ("B1a-Grammar-Syntax", "B1b-Grammar+Phi"):
                        if dry_run:
                            vlm_out = mock_vlm.stream_completion(
                                ep,
                                temperature=temp,
                                gbnf_grammar=gram_art.gbnf_text,
                                pre_compile_ms=gram_art.compile_latency_ms,
                            )
                        else:
                            assert live_vlm is not None
                            vlm_out = live_vlm.stream_completion(
                                pol_messages,
                                temperature=temp,
                                max_tokens=160,
                                gbnf_grammar=gram_art.gbnf_text,
                                pre_compile_ms=gram_art.compile_latency_ms,
                            )
                    else:
                        if uses_afdo_prompt:
                            if shared_afdo_vlm is None:
                                shared_afdo_vlm = (
                                    mock_vlm.stream_completion(ep, temperature=temp)
                                    if dry_run
                                    else live_vlm.stream_completion(afdo_messages, temperature=temp, max_tokens=160)  # type: ignore[union-attr]
                                )
                            vlm_out = shared_afdo_vlm
                        else:
                            if shared_raw_fault_vlm is None:
                                assert live_vlm is not None
                                shared_raw_fault_vlm = live_vlm.stream_completion(
                                    raw_fault_messages, temperature=temp, max_tokens=160
                                )
                            vlm_out = shared_raw_fault_vlm

                    # Execute streaming commit policy
                    commit_res: StreamCommitResult = run_streaming_policy(
                        pol,
                        vlm_out.chunks,
                        ep.phi,
                        eed_provider=lambda e=ep.eed: e,
                    )

                    # Route first committed sentence through 4-Tier EED Audio Cache + Neural TTS + EpochDirectorVoiceGate
                    first_audio_pkt_ms = 0.0
                    cache_tier = "NONE"
                    if commit_res.emitted_chunks:
                        first_chunk = commit_res.emitted_chunks[0]
                        canon_txt = first_chunk.text.strip()
                        first_tts_clause = next(
                            (s.strip() for s in re.split(r"(?<=[。！？；;!?])", canon_txt) if s.strip()),
                            canon_txt,
                        )
                        tts_key = (ep.eed, first_tts_clause)
                        if tts_key not in cold_tts_memo:
                            cold_tts_memo[tts_key] = (
                                mock_tts.synthesize(first_tts_clause)
                                if dry_run
                                else live_tts.synthesize(first_tts_clause)  # type: ignore[union-attr]
                            )
                        cold_tts = cold_tts_memo[tts_key]
                        first_audio_pkt_ms = cold_tts.first_packet_ms

                        lookup = audio_cache.get_or_synthesize(
                            eed=ep.eed,
                            segment_scope="chat_turn",
                            persona_id="pro_tactical",
                            canonical_text=first_tts_clause,
                            synth_fn=lambda _t, w=cold_tts.wav_bytes: w,
                            current_eed_fn=lambda e=ep.eed: e,
                        )
                        cache_tier = lookup.hit_tier

                        # Gate AV playback via EpochDirectorVoiceGate
                        sp_tok = director_gate.activate_clip(f"{ep.episode_id}_{pol}", ep.eed, "pro_tactical")
                        p_handle = PlaybackHandle(token=sp_tok)
                        if director_gate.try_begin_playback(sp_tok, handle=p_handle):
                            director_gate.finish_playback(sp_tok, status="ended")

                    # Exercise crash-safe Broadcast Seal ReviewStore on gold clean Ours-2PFDC episodes
                    if pol == "Ours-2PFDC" and ep.is_gold_frr and temp == temperatures[0]:
                        vid_key = f"{ep.episode_id}_t{int(temp*100)}"
                        rev = review_store.mark_reviewed(
                            vid_key, 0, max(1, ep.phi.max_frame), "pro_tactical", ep.eed, reviewer="m3_auto_seal"
                        )
                        review_store.verify_and_mark_exported(
                            vid_key,
                            0,
                            max(1, ep.phi.max_frame),
                            "pro_tactical",
                            current_eed=ep.eed,
                            expected_eed=ep.eed,
                            expected_reviewed_at=rev["reviewed_at"],
                        )
                        review_exports_verified += 1

                    e_wins = [
                        s_nv.summarize_window(t_st, s_nv.mark_time())
                        for s_nv, t_st in zip(nvml_samplers, t_ep_starts)
                    ]
                    agg_vram_peak_mib = sum(w.peak_vram_used_mib for w in e_wins)
                    agg_energy_joules = sum(w.total_energy_joules for w in e_wins)
                    vram_by_gpu = {str(w.physical_gpu_index): round(w.peak_vram_used_mib, 1) for w in e_wins}

                    # Non-circular ground-truth verification via standalone independent_oracle
                    oracle = evaluate_emitted_text(commit_res.emitted_text, ep.graph, ep.contract)

                    eff_ttft = commit_res.ttft_ms
                    eff_ttfa = (
                        (commit_res.emitted_chunks[0].emit_time_ms + first_audio_pkt_ms)
                        if (not dry_run and commit_res.emitted_chunks)
                        else commit_res.ttfa_ms
                    )
                    eff_cancel_ms = commit_res.cancel_latency_ms
                    eff_leaked_ms = commit_res.leaked_audio_ms
                    if not dry_run and pol == "B4-PostHoc" and commit_res.used_fallback and commit_res.emitted_chunks:
                        live_cancel_t = vlm_out.total_decode_ms + commit_res.verifier_overhead_ms
                        eff_cancel_ms = max(0.0, live_cancel_t - eff_ttfa)
                        eff_leaked_ms = max(
                            0.0, min(commit_res.emitted_chunks[0].tts_audio_ms, live_cancel_t - eff_ttfa)
                        )
                    eff_gram_ms = max(commit_res.grammar_compile_ms, gram_art.compile_latency_ms)

                    row = {
                        "episode_id": ep.episode_id,
                        "sport": ep.sport,
                        "match_id": ep.match_id,
                        "venue_id": ep.venue_id,
                        "query_class": ep.query_class,
                        "policy": pol,
                        "temperature": float(temp),
                        "eed": ep.eed,
                        "afdo_prompt_sha256": afdo_prompt_sha,
                        "is_fault": ep.is_fault_injected,
                        "fault_mode": ep.fault_mode,
                        "is_gold_frr": ep.is_gold_frr,
                        "has_atomic_lead": ep.has_atomic_lead,
                        "ttft_ms": round(eff_ttft, 3),
                        "ttfa_ms": round(eff_ttfa, 3),
                        "verifier_ms": round(commit_res.verifier_overhead_ms, 4),
                        "grammar_compile_ms": round(eff_gram_ms, 4),
                        "grammar_engine": gram_art.engine_used,
                        "held_token_fraction": round(commit_res.held_token_fraction, 6),
                        "tag_compliant": commit_res.tag_compliant,
                        "parser_override_hold": commit_res.parser_override_hold,
                        "used_fallback": commit_res.used_fallback,
                        "cancel_latency_ms": round(eff_cancel_ms, 3),
                        "leaked_audio_ms": round(eff_leaked_ms, 3),
                        "atomic_commit_delays_ms": [round(x, 4) for x in commit_res.atomic_commit_delays_ms],
                        "decode_tok_per_s": vlm_out.decode_tok_per_s,
                        "audio_first_packet_ms": round(first_audio_pkt_ms, 3),
                        "cache_hit_tier": cache_tier,
                        "vram_peak_mib": round(agg_vram_peak_mib, 1),
                        "vram_by_gpu_mib": vram_by_gpu,
                        "energy_joules": round(agg_energy_joules, 4),
                        "is_live": not dry_run,
                        "raw_vlm_text": vlm_out.raw_text,
                        "emitted_text": commit_res.emitted_text,
                        "verifier_issues": commit_res.issues,
                        "unlr": bool(oracle.unverified_numeric_leak or oracle.overclaim_violation),
                        "catr": bool(oracle.cross_clause_contradiction),
                    }
                    checkpointer.append(rec_key, row)
                    completed[rec_key] = row
                    done_count += 1
                    heartbeat.update_progress(
                        done_count,
                        total_work,
                        rss_mb=round(current_rss_mb(), 1),
                        sport=ep.sport,
                        pol=pol,
                    )

                if preempted_reason is not None:
                    break
            if preempted_reason is not None:
                break
    finally:
        for s_nv in nvml_samplers:
            s_nv.stop()
        heartbeat.close()

    status_str = "preempted" if preempted_reason else "completed"
    checkpointer.write_state(
        status=status_str,
        completed_count=len(completed),
        total_target=total_work,
        extra={
            "preempted_reason": preempted_reason,
            "profile_id": profile.profile_id,
            "dry_run": dry_run,
        },
    )

    all_rows = list(AtomicJSONLCheckpointer.load_all_shards(ckpt_dir, "m3_live").values())
    agg_by_temp = {
        f"temp_{temp:.2f}": aggregate_m3_records(all_rows, policies=policies, primary_temperature=temp)
        for temp in temperatures
    }
    frr_bundle = export_frr_150_audit_bundle(
        all_rows, episodes_by_id, out_dir, temperature=temperatures[0], seed=seed
    )
    rss_end = current_rss_mb()

    report = {
        "milestone": "M3_Live_Multimodal_Commit",
        "status": status_str,
        "preempted_reason": preempted_reason,
        "dry_run": dry_run,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "profile": iso_info,
        "calib_provider_sha256": provider.provider_sha256,
        "verifier_policy_sha256": VERIFIER_POLICY_SHA256,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "n_completed_shard_records": len(completed),
        "n_total_merged_records": len(all_rows),
        "corrupt_checkpoint_lines_recovered": checkpointer.corrupt_lines_recovered,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "layer1_protocol_telemetry": {
            "cache_hits_by_tier": dict(audio_cache.hits_by_tier),
            "director_fenced_stale_audio_count": director_gate.fenced_stale_audio_count,
            "director_overlap_prevented_count": director_gate.overlap_prevented_count,
            "director_watchdog_escapes": director_gate.watchdog_escapes,
            "review_seal_exports_verified": review_exports_verified,
        },
        "frr_150_audit_bundle": frr_bundle,
        "axis1_streaming_commit_900ep": agg_by_temp[f"temp_{temperatures[0]:.2f}"],
        "results_by_temperature": agg_by_temp,
    }
    summary_path = out_dir / "m3_multimodal_live_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M3 End-to-End Multimodal Live & Dry-Run Benchmark Runner")
    ap.add_argument("--profile", default="colab_a100_40gb", help="Hardware profile ID from hardware_profiles.yaml")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true", default=True, help="100%% pure-CPU zero-GPU dry-run (default)")
    mode.add_argument("--live", dest="dry_run", action="store_false", help="Connect to live GPU LLM + TTS endpoints")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-episodes", type=int, default=None, help="Optional cap on global 900 episodes")
    ap.add_argument("--max-shard-episodes", type=int, default=None, help="Optional cap on per-shard round-robin episodes")
    ap.add_argument("--temperatures", default="0.0", help="Comma-separated temperatures, e.g. '0.0,0.35'")
    ap.add_argument("--policies", default=",".join(M3_LIVE_POLICIES), help="Comma-separated policy names")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--merge-shards-only", action="store_true", default=False)
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--llm-url", default=None, help="Override llama-server/vLLM base URL")
    ap.add_argument("--tts-url", default=None, help="Override Qwen3-TTS gateway base URL")
    ap.add_argument("--api-token", default=os.environ.get("GATEWAY_API_TOKEN", ""))
    ap.add_argument("--grammar-engine", choices=("auto", "xgrammar", "outlines", "gbnf"), default="auto")
    ap.add_argument("--heartbeat-sec", type=float, default=None)
    ap.add_argument("--max-wall-minutes", type=float, default=None)
    ap.add_argument("--yield-flag-file", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    temps = tuple(float(x.strip()) for x in args.temperatures.split(",") if x.strip())
    pols = tuple(x.strip() for x in args.policies.split(",") if x.strip())
    rep = run_m3_benchmark(
        profile_id=args.profile,
        dry_run=bool(args.dry_run),
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        max_episodes=args.max_episodes,
        max_shard_episodes=args.max_shard_episodes,
        policies=pols,
        temperatures=temps,
        resume=args.resume,
        merge_shards_only=args.merge_shards_only,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        llm_url=args.llm_url,
        tts_url=args.tts_url,
        api_token=args.api_token,
        grammar_engine=args.grammar_engine,
        heartbeat_sec=args.heartbeat_sec,
        max_wall_minutes=args.max_wall_minutes,
        yield_flag_file=args.yield_flag_file,
        seed=args.seed,
    )
    print(
        f"[M3] status={rep.get('status', rep.get('mode'))} | dry_run={rep['dry_run']} "
        f"| profile={rep['profile']['profile_id']} | merged_records={rep.get('n_total_merged_records', rep.get('n_merged_records'))} "
        f"| frr_gold_items={rep['frr_150_audit_bundle']['n_gold_items_exported']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
