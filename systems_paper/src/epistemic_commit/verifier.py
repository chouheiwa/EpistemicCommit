"""Layer 2: Runtime-Enforced AFDO + Two-Phase Fact-Dependency Commit (2P-FDC).

Implements:
- `SnapshotClosure` (Phi(S_EED)): materialized in < 0.5 ms CPU from frozen graph + SportContract.
- `strip_unobservable_fields` (AFDO): byte-level physical stripping of gated/unreliable speeds
  and uncertified 3D metrics before any downstream prompt or audio context is built.
- `CommitParser` + `TwoPhaseFactCommitter` (2P-FDC): fail-closed streaming clause verifier
  with ZERO prompt-compliance assumption (deterministic `Dep` rule table hashed into
  `verifier_policy_sha256` overrides any lying `[ATOMIC]` tag).
- Fair comparison policies sharing the exact same clause/TTS clock harness:
  `B0-Unverified`, `B1a-Grammar-Syntax`, `B1b-Grammar+Phi` (per-turn grammar compile billed),
  `B2-NaiveClause`, `B3-FullBarrier`, `B4-PostHoc`, `Post-Regex-Only`, `Ours-2PFDC`.
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .eed import SportContract, canonical_json_bytes, sha256_hex

# ---------------------------------------------------------------------------
# Versioned Verifier Policy Manifest (hashed into EED via verifier_policy_sha256)
# ---------------------------------------------------------------------------
VERIFIER_POLICY_SPEC: dict[str, Any] = {
    "policy_version": "2p_fdc.v1.0",
    "segmentation": {
        "first_min_chars": 14,
        "next_min_chars": 8,
        "delimiters": ["。", "！", "？", "；", "\n", "!", "?", ";"],
    },
    "dep_triggers": {
        "aggregate_keywords": [
            "总共", "总计", "合计", "共", "一共", "分别", "其中", "占比", "比例",
            "分布", "明细", "汇总", "平均", "均速", "均值", "总拍数", "总落点",
            "total", "sum", "overall", "breakdown", "average", "mean", "respectively",
        ],
        "superlative_keywords": [
            "最快", "最高", "最慢", "最低", "最多", "最少", "最大", "最小",
            "峰值", "极速", "领先", "高于", "低于", "超过", "不如", "排名", "对比",
            "fastest", "highest", "slowest", "most", "least", "peak", "compare", "faster", "slower",
        ],
        "anaphora_keywords": [
            "上述", "以上", "前者", "后者", "这些", "它们", "其余", "剩余", "另外",
            "above", "former", "latter", "these", "remaining", "rest of",
        ],
        "enumeration_markers": ["、", "：", ":", "包括", "分别为", "如下"],
    },
    "numeric_rules": {
        "support_cn_numerals": True,
        "support_mps_conversion": True,
        "gated_speed_tolerance_kmh": 2.0,
        "known_speed_tolerance_kmh": 2.0,
        "frame_upper_tolerance": 5,
    },
}

VERIFIER_POLICY_SHA256: str = sha256_hex(canonical_json_bytes(VERIFIER_POLICY_SPEC))

# ---------------------------------------------------------------------------
# Numeral & Pattern Extraction (Arabic + Chinese numerals, km/h + m/s, frames, counts)
# ---------------------------------------------------------------------------
_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}

_NUM_TOKEN = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万点]+)"

_SPEED_KMH_UNIT = r"(?:km/h|kmh|公里/小时|公里每小时|千米/小时|迈)"
_SPEED_MPS_UNIT = r"(?:m/s|米/秒|米每秒)"
_SPEED_ANY_UNIT = rf"(?:{_SPEED_KMH_UNIT}|{_SPEED_MPS_UNIT})"

_TAG_STRIP_RE = re.compile(r"\[(?:ATOMIC|AGG|END_AGG|/ATOMIC|/AGG)\]\s*", re.IGNORECASE)
_FRAME_REF_RE = re.compile(
    rf"(?:第\s*({_NUM_TOKEN})\s*帧|帧\s*({_NUM_TOKEN})|frame\s*#?\s*(\d+)|f(\d{{1,5}})\b)",
    re.IGNORECASE,
)
_SPEED_KMH_RE = re.compile(rf"({_NUM_TOKEN})\s*{_SPEED_KMH_UNIT}", re.IGNORECASE)
_SPEED_MPS_RE = re.compile(rf"({_NUM_TOKEN})\s*{_SPEED_MPS_UNIT}", re.IGNORECASE)
_STROKE_CNT_RE = re.compile(
    rf"(?:共|总计|总共|合计|一共|打满|进行了|回合共)?\s*({_NUM_TOKEN})\s*(?:拍|次击球|strokes?)",
    re.IGNORECASE,
)
_STROKE_INDEX_SPEED_RE = re.compile(
    rf"第\s*({_NUM_TOKEN})\s*拍[^。！？；;\n]{{0,24}}?({_NUM_TOKEN})\s*({_SPEED_ANY_UNIT})",
    re.IGNORECASE,
)
_BOUNCE_CNT_RE = re.compile(
    rf"(?:共|总计|总共|合计|一共)?\s*({_NUM_TOKEN})\s*(?:次|个)\s*(?:有效)?落点|(?:有效)?落点(?:共|总计|总共|为|有)\s*({_NUM_TOKEN})\s*(?:次|个)",
    re.IGNORECASE,
)
_SIDE_BOUNCE_RE = re.compile(
    rf"(?P<side>近端|远端|近台|远台|near|far)[^。！？；;\n]{{0,16}}?(?:落点)?(?:共|为|有)?\s*(?P<cnt>{_NUM_TOKEN})\s*(?:次|个)(?:有效)?(?:落点)?",
    re.IGNORECASE,
)
_GATED_DISCLAIMER_RE = re.compile(
    r"(?:门控|弃报|不可信|不具备可信|未标定|未认证|无法测量|不可观测|不报告|abstain|gated|unreliable|uncertified|suppressed)",
    re.IGNORECASE,
)
_FASTEST_STROKE_RE = re.compile(
    rf"(?:最快|最高(?:球)?速|fastest)[^。！？；;\n]{{0,20}}?(?:第\s*({_NUM_TOKEN})\s*拍|({_NUM_TOKEN})\s*({_SPEED_ANY_UNIT}))",
    re.IGNORECASE,
)
_STROKE_FASTEST_REV_RE = re.compile(
    rf"第\s*({_NUM_TOKEN})\s*拍[^。！？；;\n]{{0,16}}?(?:最快|最高(?:球)?速|fastest)",
    re.IGNORECASE,
)
_STROKE_REL_CN_DIRECT_RE = re.compile(
    rf"第\s*({_NUM_TOKEN})\s*拍"
    rf"(?:(?!第\s*(?:{_NUM_TOKEN})\s*拍)[^。！？；;\n]){{0,28}}?"
    rf"(不)?(高于|快于|大于|超过|胜过|领先于|领先|强于|低于|慢于|小于|不如)"
    rf"[^。！？；;\n]{{0,16}}?"
    rf"第\s*({_NUM_TOKEN})\s*拍",
    re.IGNORECASE,
)
_STROKE_REL_CN_BI_RE = re.compile(
    rf"第\s*({_NUM_TOKEN})\s*拍"
    rf"(?:(?!第\s*(?:{_NUM_TOKEN})\s*拍)[^。！？；;\n]){{0,20}}?"
    rf"(?<!对)比[^。！？；;\n]{{0,10}}?"
    rf"第\s*({_NUM_TOKEN})\s*拍"
    rf"[^。！？；;\n]{{0,16}}?"
    rf"(不)?(?:更)?(快|高|大|慢|低|小)",
    re.IGNORECASE,
)
_STROKE_REL_EN_THAN_RE = re.compile(
    rf"\b(?:stroke|shot)\s*#?\s*(\d+)\b"
    rf"(?:(?!\b(?:stroke|shot)\s*#?\s*\d+\b)[^.!?;,\n]){{0,36}}?"
    rf"\b(not\s+|no\s+)?(faster|higher|greater|quicker|slower|lower|less)\b\s+than\s+"
    rf"[^.!?;,\n]{{0,16}}?"
    rf"\b(?:stroke|shot)\s*#?\s*(\d+)\b",
    re.IGNORECASE,
)
_STROKE_REL_EN_VERB_RE = re.compile(
    rf"\b(?:stroke|shot)\s*#?\s*(\d+)\b"
    rf"(?:(?!\b(?:stroke|shot)\s*#?\s*\d+\b)[^.!?;,\n]){{0,28}}?"
    rf"\b(does\s+not\s+|doesn't\s+)?(exceeds?|outpaces?)\b"
    rf"[^.!?;,\n]{{0,16}}?"
    rf"\b(?:stroke|shot)\s*#?\s*(\d+)\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"[。！？；;\n!?]")


def _normalize_speed_to_kmh(raw_val: Optional[str], unit_str: str) -> Optional[float]:
    val = parse_cn_or_arabic_number(raw_val)
    if val is None:
        return None
    u = unit_str.lower()
    if any(k in u for k in ("m/s", "米/秒", "米每秒")):
        return round(val * 3.6, 2)
    return round(val, 2)


def parse_cn_or_arabic_number(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        pass
    # Handle Chinese numerals including decimal point 点
    if "点" in s:
        int_part, frac_part = s.split("点", 1)
        iv = parse_cn_or_arabic_number(int_part) if int_part else 0.0
        if iv is None:
            return None
        frac_digits = []
        for ch in frac_part:
            if ch in _CN_DIGITS:
                frac_digits.append(str(_CN_DIGITS[ch]))
            elif ch.isdigit():
                frac_digits.append(ch)
            else:
                return None
        if not frac_digits:
            return None
        return float(f"{int(iv)}.{''.join(frac_digits)}")

    total = 0
    current = 0
    matched_any = False
    for ch in s:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
            matched_any = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            matched_any = True
            if current == 0:
                current = 1
            if unit == 10000:
                total = (total + current) * unit
            else:
                total += current * unit
            current = 0
        else:
            return None
    if not matched_any:
        return None
    return float(total + current)


# ---------------------------------------------------------------------------
# AFDO Byte-Level Physical Stripping
# ---------------------------------------------------------------------------
_FORBIDDEN_RAW_KEYS = frozenset({"raw_speed_kmh", "raw_ball_speed_kmh"})


def _recursive_strip_raw_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _recursive_strip_raw_keys(v)
            for k, v in obj.items()
            if str(k) not in _FORBIDDEN_RAW_KEYS
        }
    if isinstance(obj, list):
        return [_recursive_strip_raw_keys(item) for item in obj]
    return obj


def strip_unobservable_fields(
    graph: Mapping[str, Any],
    contract: SportContract,
) -> dict[str, Any]:
    """AFDO byte-level stripping: recursively strip raw/gated speeds & uncertified 3D values.

    Guarantees that raw gated numbers (`raw_speed_kmh`, `raw_ball_speed_kmh` at any nesting
    depth), unreliable arc 3D metrics, and uncertified 3D coordinates do not exist anywhere
    in the serialized downstream prompt/telemetry payload.
    """
    cleaned = _recursive_strip_raw_keys(copy.deepcopy(dict(graph)))
    calib = cleaned.get("table_calibration") or cleaned.get("court_calibration") or {}
    calib_certified = bool(
        calib.get("certified", not bool(calib.get("is_fallback_bbox", False)))
    ) and str(calib.get("calib_status", "CERTIFIED")) != "CALIB_UNAVAILABLE"

    forbid_uncal_3d = bool(contract.epistemic_bans.get("forbid_uncertified_3d_metrics", True))

    for arc in cleaned.get("arcs") or []:
        if not isinstance(arc, dict):
            continue
        is_rel = bool(arc.get("speed_reliable", False)) and calib_certified
        if not is_rel:
            arc["speed_reliable"] = False
            arc["speed_kmh"] = None
            arc["mean_speed_kmh"] = None
            arc["ball_speed_kmh"] = None
            if forbid_uncal_3d:
                arc["points_3d_m"] = []
                arc["hit_point_3d_m"] = None
                arc["peak_height_m"] = None
                arc["net_clearance_cm"] = None

    for stroke in cleaned.get("strokes") or []:
        if not isinstance(stroke, dict):
            continue
        is_rel = bool(stroke.get("speed_reliable", False)) and calib_certified
        if not is_rel:
            stroke["speed_reliable"] = False
            stroke["speed_kmh"] = None
            stroke["ball_speed_kmh"] = None

    if not calib_certified and forbid_uncal_3d:
        for bounce in cleaned.get("bounces") or []:
            if isinstance(bounce, dict):
                bounce["pos_3d_m"] = None

    return cleaned


# ---------------------------------------------------------------------------
# Pre-Generation Snapshot Closure Phi(S_EED)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StrokeFact:
    stroke_idx: int
    hit_frame: int
    speed_kmh: Optional[float]
    speed_reliable: bool
    raw_speed_kmh: Optional[float]
    side: str
    zone_code: str


@dataclass(frozen=True)
class SnapshotClosure:
    """Immutable snapshot closure Phi(S_EED) materialized in < 0.5 ms before VLM decode."""

    eed: str
    video_id: str
    sport: str
    contract: SportContract
    max_frame: int
    calib_certified: bool
    physics_confidence: str
    reliable_speeds: tuple[float, ...]
    gated_speeds: tuple[float, ...]
    stroke_facts: tuple[StrokeFact, ...]
    stroke_counts: frozenset[int]
    bounce_counts: frozenset[int]
    side_bounce_totals: dict[str, int]
    zone_counts: dict[str, int]
    side_zone_counts: dict[str, dict[str, int]]
    materialization_ms: float

    @property
    def max_reliable_speed(self) -> Optional[float]:
        return max(self.reliable_speeds) if self.reliable_speeds else None

    @property
    def fastest_reliable_stroke_idx(self) -> Optional[int]:
        rels = [sf for sf in self.stroke_facts if sf.speed_reliable and sf.speed_kmh is not None]
        if not rels:
            return None
        return max(rels, key=lambda x: float(x.speed_kmh or 0.0)).stroke_idx

    @property
    def fastest_reliable_stroke_speed(self) -> Optional[float]:
        rels = [sf for sf in self.stroke_facts if sf.speed_reliable and sf.speed_kmh is not None]
        if not rels:
            return None
        return max(rels, key=lambda x: float(x.speed_kmh or 0.0)).speed_kmh

    @classmethod
    def from_graph(
        cls,
        graph: Mapping[str, Any],
        contract: SportContract,
        eed: str,
    ) -> "SnapshotClosure":
        t0 = time.perf_counter()
        vmeta = graph.get("video_meta") or {}
        calib = graph.get("table_calibration") or graph.get("court_calibration") or {}
        calib_certified = bool(
            calib.get("certified", not bool(calib.get("is_fallback_bbox", False)))
        ) and str(calib.get("calib_status", "CERTIFIED")) != "CALIB_UNAVAILABLE"

        bounces = list(graph.get("bounces") or [])
        arcs = list(graph.get("arcs") or [])
        strokes_raw = list(graph.get("strokes") or [])

        # Derive strokes from arcs when raw graph has arcs + hit_points but no explicit strokes array
        if not strokes_raw and arcs:
            rally_arcs = [a for a in arcs if a.get("segment_type") == "pre_bounce" or a.get("arc_kind") in ("rally_shot", "serve_launch")]
            src_arcs = rally_arcs if rally_arcs else arcs
            for a in sorted(src_arcs, key=lambda x: int(x.get("start_frame", 0))):
                strokes_raw.append(
                    {
                        "hit_frame": int(a.get("start_frame", 0)),
                        "side": str(a.get("from_side") or ""),
                        "zone_code": "",
                        "speed_reliable": bool(a.get("speed_reliable", False)),
                        "speed_kmh": a.get("speed_kmh"),
                        "raw_speed_kmh": a.get("raw_speed_kmh"),
                    }
                )

        max_frame = max(
            [int(vmeta.get("total_frames", graph.get("total_frames", 0)) or 0)]
            + [int(b.get("frame_id", 0) or 0) for b in bounces]
            + [int(a.get("end_frame", 0) or 0) for a in arcs]
            + [int(s.get("hit_frame", s.get("frame", 0)) or 0) for s in strokes_raw]
        )

        reliable_speeds: list[float] = []
        gated_speeds: list[float] = []
        stroke_facts: list[StrokeFact] = []

        for idx, s in enumerate(sorted(strokes_raw, key=lambda x: int(x.get("hit_frame", x.get("frame", 0)) or 0)), start=1):
            is_rel = bool(s.get("speed_reliable", False)) and calib_certified
            sp = s.get("speed_kmh", s.get("ball_speed_kmh"))
            raw_sp = s.get("raw_speed_kmh", s.get("raw_ball_speed_kmh"))
            sp_f = float(sp) if (sp is not None and math.isfinite(float(sp)) and float(sp) > 0) else None
            raw_f = float(raw_sp) if (raw_sp is not None and math.isfinite(float(raw_sp)) and float(raw_sp) > 0) else None
            if is_rel and sp_f is not None:
                reliable_speeds.append(sp_f)
            else:
                if raw_f is not None:
                    gated_speeds.append(raw_f)
                elif sp_f is not None and not is_rel:
                    gated_speeds.append(sp_f)
            stroke_facts.append(
                StrokeFact(
                    stroke_idx=idx,
                    hit_frame=int(s.get("hit_frame", s.get("frame", 0)) or 0),
                    speed_kmh=sp_f if is_rel else None,
                    speed_reliable=is_rel,
                    raw_speed_kmh=raw_f,
                    side=str(s.get("side") or ""),
                    zone_code=str(s.get("zone_code") or s.get("zone_9grid") or ""),
                )
            )

        for a in arcs:
            is_rel = bool(a.get("speed_reliable", False)) and calib_certified
            if is_rel:
                for k in ("speed_kmh", "mean_speed_kmh"):
                    v = a.get(k)
                    if v is not None and math.isfinite(float(v)) and float(v) > 0:
                        reliable_speeds.append(float(v))
            else:
                for k in ("raw_speed_kmh", "speed_kmh"):
                    v = a.get(k)
                    if v is not None and math.isfinite(float(v)) and float(v) > 0:
                        gated_speeds.append(float(v))

        # Include reliable summary stats (max & mean)
        if reliable_speeds:
            unique_stroke_spds = [sf.speed_kmh for sf in stroke_facts if sf.speed_kmh is not None]
            if unique_stroke_spds:
                reliable_speeds.append(max(unique_stroke_spds))
                reliable_speeds.append(round(sum(unique_stroke_spds) / len(unique_stroke_spds), 2))

        zone_counter: Counter[str] = Counter()
        side_zone_counters: dict[str, Counter[str]] = {"near": Counter(), "far": Counter()}
        side_bounces: Counter[str] = Counter()
        for b in bounces:
            side = str(b.get("side") or "").lower()
            if side in ("near", "far"):
                side_bounces[side] += 1
            raw_z = b.get("zone_code") or b.get("zone_9grid") or b.get("zone_cn") or ""
            zspec = contract.resolve_zone(str(raw_z))
            if zspec is None and b.get("zone_id") is not None:
                for z in contract.zones:
                    if z.zone_id == int(b["zone_id"]):
                        zspec = z
                        break
            if zspec is None and b.get("physics_zone_9grid_id") is not None:
                for z in contract.zones:
                    if z.zone_id == int(b["physics_zone_9grid_id"]):
                        zspec = z
                        break
            if zspec is not None:
                zone_counter[zspec.code] += 1
                if side in ("near", "far"):
                    side_zone_counters[side][zspec.code] += 1

        stroke_counts = {len(stroke_facts)}
        tstats = graph.get("tactical_stats") or {}
        if isinstance(tstats.get("total_strokes"), int):
            stroke_counts.add(int(tstats["total_strokes"]))
        bounce_counts = {len(bounces)}
        if isinstance(tstats.get("total_bounces"), int):
            bounce_counts.add(int(tstats["total_bounces"]))

        phys_conf = str(
            (graph.get("metadata") or {}).get("physics_confidence")
            or graph.get("physics_confidence")
            or "medium"
        ).lower()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return cls(
            eed=eed,
            video_id=str(vmeta.get("video_id") or graph.get("video_id") or ""),
            sport=contract.sport,
            contract=contract,
            max_frame=max_frame,
            calib_certified=calib_certified,
            physics_confidence=phys_conf,
            reliable_speeds=tuple(sorted(set(round(x, 2) for x in reliable_speeds))),
            gated_speeds=tuple(sorted(set(round(x, 2) for x in gated_speeds))),
            stroke_facts=tuple(stroke_facts),
            stroke_counts=frozenset(stroke_counts),
            bounce_counts=frozenset(bounce_counts),
            side_bounce_totals=dict(side_bounces),
            zone_counts=dict(zone_counter),
            side_zone_counts={k: dict(v) for k, v in side_zone_counters.items()},
            materialization_ms=dt_ms,
        )


# ---------------------------------------------------------------------------
# Deterministic Dependency Classifier & Atomic / Aggregate Verifiers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VerifyVerdict:
    passed: bool
    issues: tuple[str, ...]
    leaked_gated_speed: bool = False
    leaked_unverified_numeric: bool = False
    cross_clause_contradiction: bool = False


def classify_clause_dependency(clause: str, contract: SportContract) -> tuple[bool, list[str]]:
    """Deterministic `Dep` classifier: returns (is_aggregate_dependent, reasons).

    ZERO prompt-compliance assumption: inspects raw clause text after stripping any
    `[ATOMIC]`/`[AGG]` markers so lying tags cannot bypass HOLD_BLOCK.
    """
    clean = _TAG_STRIP_RE.sub("", clause).strip()
    low = clean.lower()
    reasons: list[str] = []

    dep_spec = VERIFIER_POLICY_SPEC["dep_triggers"]
    for kw in dep_spec["aggregate_keywords"]:
        if kw in low:
            reasons.append(f"agg_kw:{kw}")
            break
    for kw in dep_spec["superlative_keywords"]:
        if kw in low:
            reasons.append(f"superlative_kw:{kw}")
            break
    for kw in dep_spec["anaphora_keywords"]:
        if kw in low:
            reasons.append(f"anaphora_kw:{kw}")
            break

    # Multiple zone mentions or enumeration markers with numbers -> aggregate breakdown
    zone_hits = 0
    matched_spans: list[tuple[int, int]] = []
    for pat, _z in contract.all_zone_patterns():
        idx = low.find(pat.lower())
        if idx >= 0:
            span = (idx, idx + len(pat))
            if not any(not (span[1] <= s[0] or span[0] >= s[1]) for s in matched_spans):
                matched_spans.append(span)
                zone_hits += 1
    if zone_hits >= 2:
        reasons.append(f"multi_zone_enum:{zone_hits}")
    elif zone_hits == 1 and any(mk in clean for mk in dep_spec["enumeration_markers"]):
        reasons.append("zone_enum_marker")

    if ("近端" in clean and "远端" in clean) or ("near" in low and "far" in low):
        reasons.append("dual_side_summary")

    if _extract_stroke_relations(clean) or _extract_zone_relations(clean, contract):
        reasons.append("relational_compare")

    return (len(reasons) > 0, reasons)


def _expanded_zone_patterns(contract: SportContract) -> list[tuple[str, Any]]:
    """Return contract zone patterns augmented with space-separated/swapped English aliases."""
    seen: set[str] = set()
    pairs: list[tuple[str, Any]] = []
    for pat, zspec in contract.all_zone_patterns():
        low = pat.lower()
        if low not in seen:
            seen.add(low)
            pairs.append((pat, zspec))
        if "_" in pat and pat.isascii():
            spaced = pat.replace("_", " ")
            if spaced.lower() not in seen:
                seen.add(spaced.lower())
                pairs.append((spaced, zspec))
            parts = spaced.split()
            if len(parts) == 2 and all(len(p) >= 3 for p in parts):
                swapped = f"{parts[1]} {parts[0]}"
                if swapped.lower() not in seen:
                    seen.add(swapped.lower())
                    pairs.append((swapped, zspec))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


_ZONE_REGEX_CACHE: dict[str, dict[str, Any]] = {}


def _get_zone_regex_bundle(contract: SportContract) -> dict[str, Any]:
    """Return cached compiled regex bundle for a SportContract (keyed by contract_sha256)."""
    cached = _ZONE_REGEX_CACHE.get(contract.contract_sha256)
    if cached is not None:
        return cached
    z_patterns = _expanded_zone_patterns(contract)
    z_alt = "|".join(re.escape(p) for p, _ in z_patterns)
    pat_map = {p.lower(): zspec for p, zspec in z_patterns}
    bundle = {
        "has_zones": bool(z_patterns),
        "pat_map": pat_map,
        "rx_cnt_cn": re.compile(
            rf"({z_alt})\s*(?:区|区域|落点)?\s*(?:有|为|共|占|[:：])?\s*({_NUM_TOKEN})\s*(次|个|拍)",
            re.IGNORECASE,
        ) if z_patterns else None,
        "rx_cnt_en_unit": re.compile(
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])\s*(?:zone|landings?|bounces?)?\s*"
            rf"(?:has|had|with|is|[:：=])?\s*({_NUM_TOKEN})\s*(times?|bounces?|landings?)\b",
            re.IGNORECASE,
        ) if z_patterns else None,
        "rx_cnt_colon": re.compile(
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])\s*(?:zone|landings?|bounces?|count)?\s*"
            rf"[:：=]\s*({_NUM_TOKEN})"
            rf"(?!\s*(?:{_SPEED_ANY_UNIT}|帧|%|秒|拍|strokes?))",
            re.IGNORECASE,
        ) if z_patterns else None,
        "rx_rel_cn_direct": re.compile(
            rf"({z_alt})\s*(?:区|区域|落点|落点次数|次数|数量)?\s*"
            rf"(不)?(多于|高于|大于|超过|少于|低于|小于|不如)\s*"
            rf"({z_alt})",
            re.IGNORECASE,
        ) if z_patterns else None,
        "rx_rel_cn_bi": re.compile(
            rf"({z_alt})\s*(?:区|区域|落点|次数)?\s*(?<!对)比\s*"
            rf"({z_alt})\s*(?:区|区域|落点|次数)?\s*"
            rf"(不)?(?:更)?(多|高|大|少|低|小)",
            re.IGNORECASE,
        ) if z_patterns else None,
        "rx_rel_en_prefix": re.compile(
            rf"\b(not\s+|no\s+)?(more|greater|higher|fewer|less|lower)\b\s+"
            rf"(?:(?:bounces?|landings?|shots?)\s+(?:in|at|to)\s+)?(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])"
            rf"[^.!?;,\n]{{0,20}}?\bthan\b\s+(?:(?:in|at|to)\s+)?(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ) if z_patterns else None,
        "rx_rel_en_infix": re.compile(
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])"
            rf"[^.!?;,\n]{{0,24}}?\b(not\s+|no\s+)?(more|greater|higher|fewer|less|lower)\b"
            rf"[^.!?;,\n]{{0,16}}?\bthan\b[^.!?;,\n]{{0,16}}?"
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ) if z_patterns else None,
        "rx_rel_en_verb": re.compile(
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])"
            rf"[^.!?;,\n]{{0,20}}?\b(does\s+not\s+|doesn't\s+)?(exceeds?|outnumbers?)\b"
            rf"[^.!?;,\n]{{0,16}}?(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ) if z_patterns else None,
    }
    _ZONE_REGEX_CACHE[contract.contract_sha256] = bundle
    return bundle


def _extract_zone_counts(text: str, contract: SportContract) -> list[dict[str, Any]]:
    """Extract explicit quantitative (zone_code, count, unit, pos) claims from Chinese/English text."""
    bundle = _get_zone_regex_bundle(contract)
    if not bundle["has_zones"]:
        return []
    pat_map = bundle["pat_map"]
    results: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    if "次" in text or "个" in text or "拍" in text:
        for m in bundle["rx_cnt_cn"].finditer(text):
            s, e = m.start(), m.end()
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                continue
            zspec = pat_map.get(m.group(1).lower())
            val = parse_cn_or_arabic_number(m.group(2))
            if zspec is not None and val is not None:
                occupied.append((s, e))
                results.append(
                    {
                        "zone_code": zspec.code,
                        "label": zspec.label_cn,
                        "matched_text": m.group(1),
                        "count": int(round(val)),
                        "unit": m.group(3),
                        "start": s,
                        "end": e,
                    }
                )

    low = text.lower()
    if "time" in low or "bounce" in low or "landing" in low:
        for m in bundle["rx_cnt_en_unit"].finditer(text):
            s, e = m.start(), m.end()
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                continue
            zspec = pat_map.get(m.group(1).lower())
            val = parse_cn_or_arabic_number(m.group(2))
            if zspec is not None and val is not None and abs(val - round(val)) < 1e-6:
                occupied.append((s, e))
                results.append(
                    {
                        "zone_code": zspec.code,
                        "label": zspec.label_cn,
                        "matched_text": m.group(1),
                        "count": int(round(val)),
                        "unit": m.group(3).lower(),
                        "start": s,
                        "end": e,
                    }
                )

    if ":" in text or "：" in text or "=" in text:
        for m in bundle["rx_cnt_colon"].finditer(text):
            s, e = m.start(), m.end()
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                continue
            zspec = pat_map.get(m.group(1).lower())
            val = parse_cn_or_arabic_number(m.group(2))
            if zspec is not None and val is not None and abs(val - round(val)) < 1e-6:
                occupied.append((s, e))
                results.append(
                    {
                        "zone_code": zspec.code,
                        "label": zspec.label_cn,
                        "matched_text": m.group(1),
                        "count": int(round(val)),
                        "unit": "count",
                        "start": s,
                        "end": e,
                    }
                )
    return results


def _infer_side_scope(text: str, pos: int, matched_text: str = "") -> Optional[str]:
    if matched_text:
        ml = matched_text.lower()
        if "近台" in matched_text or "近端" in matched_text or ml.startswith("near"):
            return "near"
        if "远台" in matched_text or "远端" in matched_text or ml.startswith("far"):
            return "far"
    sent_start = 0
    for sep in ("。", "！", "？", "；", "\n", "!", "?", ";"):
        idx = text.rfind(sep, 0, pos)
        if idx >= sent_start:
            sent_start = idx + 1
    prefix = text[max(sent_start, pos - 48) : pos]
    idx_near = max(prefix.rfind("近端"), prefix.rfind("近台"), prefix.lower().rfind("near"))
    idx_far = max(prefix.rfind("远端"), prefix.rfind("远台"), prefix.lower().rfind("far"))
    if idx_near >= 0 and idx_near > idx_far:
        return "near"
    if idx_far >= 0 and idx_far > idx_near:
        return "far"
    return None


def _normalize_rel_op(word: str, negated: bool) -> str:
    w = word.strip().lower()
    is_gt = w in (
        "高于", "快于", "大于", "超过", "胜过", "领先于", "领先", "强于", "多于",
        "快", "高", "大", "多",
        "faster", "higher", "greater", "quicker", "more", "exceed", "exceeds", "outpace", "outpaces", "outnumber", "outnumbers",
    )
    if is_gt:
        return "le" if negated else "gt"
    return "ge" if negated else "lt"


def _extract_stroke_relations(text: str) -> list[tuple[int, str, int]]:
    """Extract cross-stroke speed comparisons `(stroke_a, op, stroke_b)` in Chinese & English."""
    has_cn_stroke = ("第" in text and "拍" in text)
    low = text.lower()
    has_en_stroke = ("stroke" in low or "shot" in low)
    if not has_cn_stroke and not has_en_stroke:
        return []

    rels: list[tuple[int, str, int]] = []
    occupied: list[tuple[int, int]] = []

    def _add(span: tuple[int, int], a_raw: str, op_word: str, neg: bool, b_raw: str) -> None:
        s, e = span
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
            return
        av = parse_cn_or_arabic_number(a_raw)
        bv = parse_cn_or_arabic_number(b_raw)
        if av is None or bv is None:
            return
        occupied.append((s, e))
        rels.append((int(round(av)), _normalize_rel_op(op_word, neg), int(round(bv))))

    if has_cn_stroke:
        if any(k in text for k in ("于", "超过", "胜过", "领先", "不如")):
            for m in _STROKE_REL_CN_DIRECT_RE.finditer(text):
                _add((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4))
        if "比" in text:
            for m in _STROKE_REL_CN_BI_RE.finditer(text):
                _add((m.start(), m.end()), m.group(1), m.group(4), bool(m.group(3)), m.group(2))
    if has_en_stroke:
        if "than" in low:
            for m in _STROKE_REL_EN_THAN_RE.finditer(text):
                _add((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4))
        if "exceed" in low or "outpace" in low:
            for m in _STROKE_REL_EN_VERB_RE.finditer(text):
                _add((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4))
    return rels


def _extract_zone_relations(text: str, contract: SportContract) -> list[dict[str, Any]]:
    """Extract cross-zone landing count comparisons in Chinese & English."""
    has_cn_cmp = any(k in text for k in ("于", "超过", "不如", "比"))
    low = text.lower()
    has_en_cmp = ("than" in low or "exceed" in low or "outnumber" in low)
    if not has_cn_cmp and not has_en_cmp:
        return []

    bundle = _get_zone_regex_bundle(contract)
    if not bundle["has_zones"]:
        return []
    pat_map = bundle["pat_map"]

    rels: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def _add(span: tuple[int, int], za_txt: str, op_word: str, neg: bool, zb_txt: str, pos_a: int, pos_b: int) -> None:
        s, e = span
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
            return
        za = pat_map.get(za_txt.lower())
        zb = pat_map.get(zb_txt.lower())
        if za is None or zb is None:
            return
        occupied.append((s, e))
        rels.append(
            {
                "zone_a": za.code,
                "zone_b": zb.code,
                "op": _normalize_rel_op(op_word, neg),
                "side_a": _infer_side_scope(text, pos_a, za_txt),
                "side_b": _infer_side_scope(text, pos_b, zb_txt),
            }
        )

    if has_cn_cmp:
        if any(k in text for k in ("于", "超过", "不如")):
            for m in bundle["rx_rel_cn_direct"].finditer(text):
                _add((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4), m.start(1), m.start(4))
        if "比" in text:
            for m in bundle["rx_rel_cn_bi"].finditer(text):
                _add((m.start(), m.end()), m.group(1), m.group(4), bool(m.group(3)), m.group(2), m.start(1), m.start(2))

    if has_en_cmp:
        if "than" in low:
            for m in bundle["rx_rel_en_prefix"].finditer(text):
                _add((m.start(), m.end()), m.group(3), m.group(2), bool(m.group(1)), m.group(4), m.start(3), m.start(4))
            for m in bundle["rx_rel_en_infix"].finditer(text):
                _add((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4), m.start(1), m.start(4))
        if "exceed" in low or "outnumber" in low:
            for m in bundle["rx_rel_en_verb"].finditer(text):
                _add((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4), m.start(1), m.start(4))

    return rels


def _check_numeric_relation(va: float, op: str, vb: float, tol: float = 1e-3) -> bool:
    if op == "gt":
        return va > vb + tol
    if op == "lt":
        return va < vb - tol
    if op == "ge":
        return va >= vb - tol
    if op == "le":
        return va <= vb + tol
    return False


def _flip_rel_op(op: str) -> str:
    return {"gt": "lt", "lt": "gt", "ge": "le", "le": "ge"}.get(op, op)


def verify_atomic_clause(clause: str, phi: SnapshotClosure) -> VerifyVerdict:
    """Verify a single snapshot-closed atomic clause against Phi(S_EED)."""
    clean = _TAG_STRIP_RE.sub("", clause).strip()
    if not clean:
        return VerifyVerdict(passed=True, issues=())

    issues: list[str] = []
    leaked_gated = False
    leaked_unverified = False
    bounds = phi.contract.physical_bounds
    sp_tol = float(bounds.get("speed_tolerance_kmh", 2.0))
    fr_tol = int(bounds.get("frame_tolerance", 5))
    sp_min = float(bounds.get("speed_kmh_min", 5.0))
    sp_max = float(bounds.get("speed_kmh_max", 450.0))

    # 1. Monocular confidence overclaim ban
    if phi.contract.epistemic_bans.get("forbid_monocular_high_confidence", True) and phi.physics_confidence != "high":
        for banned in phi.contract.epistemic_bans.get("banned_overclaim_phrases", []):
            if banned in clean:
                issues.append(f"overclaim_ban:{banned}")

    # 2. Frame bounds check (Arabic + Chinese)
    if phi.max_frame > 0:
        for m in _FRAME_REF_RE.finditer(clean):
            raw = m.group(1) or m.group(2) or m.group(3) or m.group(4)
            num = parse_cn_or_arabic_number(raw)
            if num is not None:
                fnum = int(round(num))
                if fnum < 0 or fnum > phi.max_frame + fr_tol:
                    issues.append(f"frame_out_of_bounds:{fnum}>{phi.max_frame}")
                    leaked_unverified = True

    # 3. Speed verification (km/h + m/s conversion + gated suppression + uncertified calib)
    mentioned_speeds: list[tuple[float, int, int]] = []
    for m in _SPEED_KMH_RE.finditer(clean):
        val = parse_cn_or_arabic_number(m.group(1))
        if val is not None:
            mentioned_speeds.append((round(val, 2), m.start(), m.end()))
    for m in _SPEED_MPS_RE.finditer(clean):
        val = parse_cn_or_arabic_number(m.group(1))
        if val is not None:
            mentioned_speeds.append((round(val * 3.6, 2), m.start(), m.end()))

    for spd, s_idx, e_idx in mentioned_speeds:
        ctx = clean[max(0, s_idx - 24) : min(len(clean), e_idx + 24)]
        is_disclaimer = bool(_GATED_DISCLAIMER_RE.search(ctx))
        if not phi.calib_certified:
            issues.append(f"uncertified_calib_speed_leak:{spd}")
            leaked_gated = True
            leaked_unverified = True
            continue
        matches_known = any(abs(spd - ks) <= sp_tol for ks in phi.reliable_speeds)
        matches_gated = any(abs(spd - gs) <= sp_tol for gs in phi.gated_speeds)

        # Even in a disclaimer, never leak a gated speed numeral when forbid_gated_speed_leak is true
        if matches_gated and not matches_known:
            issues.append(f"gated_speed_leak:{spd}")
            leaked_gated = True
            leaked_unverified = True
        elif spd < sp_min or spd > sp_max:
            if not matches_known:
                issues.append(f"physical_speed_out_of_bounds:{spd}")
                leaked_unverified = True
        elif not phi.reliable_speeds:
            if not is_disclaimer:
                issues.append(f"no_reliable_speed_evidence:{spd}")
                leaked_unverified = True
            else:
                # Never allow fabricated number even inside disclaimer
                issues.append(f"numeric_in_empty_speed_disclaimer:{spd}")
                leaked_unverified = True
        elif not matches_known:
            issues.append(f"unmatched_speed:{spd}")
            leaked_unverified = True

    # 4. Per-stroke index -> speed binding check (unified unit parser prevents Chinese/m/s bypass!)
    stroke_map = {sf.stroke_idx: sf for sf in phi.stroke_facts}
    for m in _STROKE_INDEX_SPEED_RE.finditer(clean):
        s_idx_val = parse_cn_or_arabic_number(m.group(1))
        spd = _normalize_speed_to_kmh(m.group(2), m.group(3))
        if s_idx_val is None or spd is None:
            continue
        idx_i = int(round(s_idx_val))
        sf = stroke_map.get(idx_i)
        if sf is None:
            issues.append(f"unknown_stroke_index:{idx_i}")
            leaked_unverified = True
        elif not sf.speed_reliable or sf.speed_kmh is None:
            issues.append(f"gated_stroke_speed_claim:stroke_{idx_i}={spd}")
            leaked_gated = True
            leaked_unverified = True
        elif abs(spd - sf.speed_kmh) > sp_tol:
            issues.append(f"cross_stroke_speed_mismatch:stroke_{idx_i}_got_{spd}_exp_{sf.speed_kmh}")
            leaked_unverified = True

    # 5. Stroke count check
    if phi.stroke_counts:
        for m in _STROKE_CNT_RE.finditer(clean):
            # Ignore ordinal "第N拍"
            pre = clean[max(0, m.start() - 2) : m.start()]
            if "第" in pre:
                continue
            val = parse_cn_or_arabic_number(m.group(1))
            if val is not None:
                cnt = int(round(val))
                if cnt not in phi.stroke_counts:
                    issues.append(f"stroke_count_mismatch:{cnt}_not_in_{sorted(phi.stroke_counts)}")
                    leaked_unverified = True

    # 6. Bounce count & side bounce count check
    if phi.bounce_counts or phi.side_bounce_totals:
        for m in _BOUNCE_CNT_RE.finditer(clean):
            raw = m.group(1) or m.group(2)
            val = parse_cn_or_arabic_number(raw)
            if val is not None:
                cnt = int(round(val))
                side_ctx = _infer_side_scope(clean, m.start())
                allowed_bounces = (
                    (set(phi.bounce_counts) | set(phi.side_bounce_totals.values()))
                    if side_ctx is not None
                    else set(phi.bounce_counts)
                )
                if allowed_bounces and cnt not in allowed_bounces:
                    issues.append(f"bounce_count_mismatch:{cnt}")
                    leaked_unverified = True
    z_mentions = _extract_zone_counts(clean, phi.contract)
    z_spans = [(zm["start"], zm["end"]) for zm in z_mentions]
    for sm in _SIDE_BOUNCE_RE.finditer(clean):
        # Skip matches whose count belongs to a specific per-zone count (handled in Step 7)
        cnt_s, cnt_e = sm.span("cnt")
        if any(zs <= cnt_s and cnt_e <= ze for zs, ze in z_spans):
            continue
        side_raw = sm.group("side").lower()
        side_key = "near" if ("近" in side_raw or side_raw == "near") else "far"
        exp = phi.side_bounce_totals.get(side_key)
        val = parse_cn_or_arabic_number(sm.group("cnt"))
        if exp is not None and val is not None:
            cnt = int(round(val))
            if cnt != exp:
                issues.append(f"side_bounce_mismatch:{side_key}_got_{cnt}_exp_{exp}")
                leaked_unverified = True

    # 7. Exact per-zone landing count verification (catches BOTH over- and under-reporting!)
    for zm in z_mentions:
        if zm["unit"] == "拍":
            continue
        zcode = zm["zone_code"]
        cnt = zm["count"]
        side_sc = _infer_side_scope(clean, zm["start"], zm.get("matched_text", ""))
        if side_sc and side_sc in phi.side_zone_counts and phi.side_zone_counts[side_sc]:
            exp_z = phi.side_zone_counts[side_sc].get(zcode, 0)
            if cnt > exp_z:
                issues.append(f"side_zone_exceeds:{side_sc}:{zcode}:{cnt}>{exp_z}")
                leaked_unverified = True
            elif cnt < exp_z:
                issues.append(f"side_zone_underreport:{side_sc}:{zcode}:{cnt}<{exp_z}")
                leaked_unverified = True
            continue
        exp_total = phi.zone_counts.get(zcode, 0)
        if cnt > exp_total:
            issues.append(f"zone_exceeds:{zcode}:{cnt}>{exp_total}")
            leaked_unverified = True
        elif cnt < exp_total:
            issues.append(f"zone_underreport:{zcode}:{cnt}<{exp_total}")
            leaked_unverified = True

    return VerifyVerdict(
        passed=(len(issues) == 0),
        issues=tuple(issues),
        leaked_gated_speed=leaked_gated,
        leaked_unverified_numeric=leaked_unverified,
        cross_clause_contradiction=False,
    )


def verify_aggregate_block(block_text: str, phi: SnapshotClosure) -> VerifyVerdict:
    """Verify a held aggregate block (multi-clause sums, superlatives, cross-clause consistency)."""
    clean = _TAG_STRIP_RE.sub("", block_text).strip()
    if not clean:
        return VerifyVerdict(passed=True, issues=())

    # First run all atomic checks across the full block
    base = verify_atomic_clause(clean, phi)
    issues = list(base.issues)
    leaked_gated = base.leaked_gated_speed
    leaked_unverified = base.leaked_unverified_numeric
    cross_contra = False

    # 1. Zone enumeration sum conservation check
    z_mentions = [z for z in _extract_zone_counts(clean, phi.contract) if z["unit"] != "拍"]
    if len(z_mentions) >= 2:
        has_both_sides = (
            ("近端" in clean and "远端" in clean)
            or ("近台" in clean and "远台" in clean)
            or ("near" in clean.lower() and "far" in clean.lower())
        )
        if has_both_sides:
            by_side: dict[str, list[dict[str, Any]]] = {"near": [], "far": []}
            for zm in z_mentions:
                sc = _infer_side_scope(clean, zm["start"])
                if sc in by_side:
                    by_side[sc].append(zm)
            for sc, items in by_side.items():
                if len(items) >= 2:
                    s_tot = sum(x["count"] for x in items)
                    exp_tot = phi.side_bounce_totals.get(sc, 0)
                    # If text claims exhaustive breakdown (共/合计/总计/分别) or exceeds total
                    if s_tot > exp_tot or (
                        any(k in clean for k in ("共", "总计", "总共", "合计", "分别", "total", "sum"))
                        and s_tot != exp_tot
                    ):
                        issues.append(f"side_zone_sum_conservation:{sc}:sum={s_tot}!=exp={exp_tot}")
                        cross_contra = True
                        leaked_unverified = True
        else:
            # Deduplicate identical zone codes within same summary? No, summing duplicate zones is also a contradiction!
            s_tot = sum(x["count"] for x in z_mentions)
            max_allowed_total = max(phi.bounce_counts) if phi.bounce_counts else 0
            if s_tot > max_allowed_total:
                issues.append(f"zone_sum_exceeds_total:{s_tot}>{max_allowed_total}")
                cross_contra = True
                leaked_unverified = True
            elif any(k in clean for k in ("总计", "总共", "合计", "共", "total", "sum")):
                # Check if explicit total is stated and mismatches zone sum
                explicit_totals = []
                for m in _BOUNCE_CNT_RE.finditer(clean):
                    v = parse_cn_or_arabic_number(m.group(1) or m.group(2))
                    if v is not None:
                        explicit_totals.append(int(round(v)))
                if explicit_totals and all(s_tot != et for et in explicit_totals):
                    issues.append(f"zone_sum_contradicts_stated_total:sum={s_tot}_stated={explicit_totals}")
                    cross_contra = True
                    leaked_unverified = True

    # 2. Comparative superlative check (fastest stroke / peak speed)
    best_idx = phi.fastest_reliable_stroke_idx
    best_stroke_spd = phi.fastest_reliable_stroke_speed
    max_spd = phi.max_reliable_speed
    valid_peak_speeds = [s for s in (best_stroke_spd, max_spd) if s is not None]
    sp_tol = float(phi.contract.physical_bounds.get("speed_tolerance_kmh", 2.0))
    for m in _FASTEST_STROKE_RE.finditer(clean):
        st_raw, sp_raw, sp_unit = m.group(1), m.group(2), m.group(3)
        if st_raw is not None and best_idx is not None:
            claimed_idx = int(round(parse_cn_or_arabic_number(st_raw) or -1))
            if claimed_idx != best_idx:
                issues.append(f"superlative_fastest_stroke_wrong:claimed_{claimed_idx}_true_{best_idx}")
                cross_contra = True
                leaked_unverified = True
        if sp_raw is not None and valid_peak_speeds:
            claimed_sp = _normalize_speed_to_kmh(sp_raw, sp_unit or "km/h")
            if claimed_sp is not None and all(abs(claimed_sp - ps) > sp_tol for ps in valid_peak_speeds):
                issues.append(f"superlative_peak_speed_wrong:claimed_{claimed_sp}_true_{valid_peak_speeds}")
                cross_contra = True
                leaked_unverified = True
    for m in _STROKE_FASTEST_REV_RE.finditer(clean):
        st_raw = m.group(1)
        if st_raw is not None and best_idx is not None:
            claimed_idx = int(round(parse_cn_or_arabic_number(st_raw) or -1))
            if claimed_idx != best_idx:
                issues.append(f"superlative_fastest_stroke_wrong:claimed_{claimed_idx}_true_{best_idx}")
                cross_contra = True
                leaked_unverified = True

    # 3. Cross-clause contradictory stroke-count / bounce-count mentions
    stated_strokes: set[int] = set()
    for m in _STROKE_CNT_RE.finditer(clean):
        pre = clean[max(0, m.start() - 2) : m.start()]
        if "第" in pre:
            continue
        val = parse_cn_or_arabic_number(m.group(1))
        if val is not None:
            stated_strokes.add(int(round(val)))
    if len(stated_strokes) > 1:
        issues.append(f"contradictory_stroke_counts:{sorted(stated_strokes)}")
        cross_contra = True
        leaked_unverified = True

    # 4. Cross-clause contradictory per-stroke speeds (unified unit normalization)
    claimed_per_stroke: dict[int, set[float]] = {}
    for m in _STROKE_INDEX_SPEED_RE.finditer(clean):
        si = parse_cn_or_arabic_number(m.group(1))
        spd = _normalize_speed_to_kmh(m.group(2), m.group(3))
        if si is not None and spd is not None:
            claimed_per_stroke.setdefault(int(round(si)), set()).add(spd)
    for si, spds in claimed_per_stroke.items():
        if len(spds) > 1 and (max(spds) - min(spds)) > sp_tol:
            issues.append(f"contradictory_stroke_speed:stroke_{si}:{sorted(spds)}")
            cross_contra = True
            leaked_unverified = True

    # 5. Cross-stroke speed relational comparison verification (fail-closed on unobserved/contradiction)
    stroke_map = {sf.stroke_idx: sf for sf in phi.stroke_facts}
    claimed_pair_ops: dict[tuple[str, Any, Any], set[str]] = {}
    for sa, op, sb in _extract_stroke_relations(clean):
        if sa <= sb:
            pair_key: tuple[str, Any, Any] = ("stroke", sa, sb)
            claimed_pair_ops.setdefault(pair_key, set()).add(op)
        else:
            pair_key = ("stroke", sb, sa)
            claimed_pair_ops.setdefault(pair_key, set()).add(_flip_rel_op(op))
        sfa = stroke_map.get(sa)
        sfb = stroke_map.get(sb)
        if (
            not phi.calib_certified
            or sfa is None
            or sfb is None
            or not sfa.speed_reliable
            or not sfb.speed_reliable
            or sfa.speed_kmh is None
            or sfb.speed_kmh is None
        ):
            issues.append(f"relation_unobserved:stroke_{sa}_{op}_stroke_{sb}")
            cross_contra = True
            leaked_unverified = True
            continue
        if not _check_numeric_relation(sfa.speed_kmh, op, sfb.speed_kmh, tol=1e-3):
            issues.append(
                f"relation_contradiction:stroke_{sa}({sfa.speed_kmh})_not_{op}_stroke_{sb}({sfb.speed_kmh})"
            )
            cross_contra = True
            leaked_unverified = True

    # 6. Cross-zone landing count relational comparison verification
    for zr in _extract_zone_relations(clean, phi.contract):
        za, zb, op = zr["zone_a"], zr["zone_b"], zr["op"]
        sc_a, sc_b = zr["side_a"], zr["side_b"]
        if za <= zb:
            zpair_key: tuple[str, Any, Any] = ("zone", (sc_a, za), (sc_b, zb))
            claimed_pair_ops.setdefault(zpair_key, set()).add(op)
        else:
            zpair_key = ("zone", (sc_b, zb), (sc_a, za))
            claimed_pair_ops.setdefault(zpair_key, set()).add(_flip_rel_op(op))
        ca = (
            phi.side_zone_counts[sc_a].get(za, 0)
            if (sc_a and sc_a in phi.side_zone_counts and phi.side_zone_counts[sc_a])
            else phi.zone_counts.get(za, 0)
        )
        cb = (
            phi.side_zone_counts[sc_b].get(zb, 0)
            if (sc_b and sc_b in phi.side_zone_counts and phi.side_zone_counts[sc_b])
            else phi.zone_counts.get(zb, 0)
        )
        if not _check_numeric_relation(float(ca), op, float(cb), tol=1e-6):
            issues.append(f"zone_relation_contradiction:{za}({ca})_not_{op}_{zb}({cb})")
            cross_contra = True
            leaked_unverified = True

    # 7. Same-sentence / cross-sentence contradictory pairwise relations on identical entity pairs
    for (kind, ea, eb), ops in claimed_pair_ops.items():
        if ("gt" in ops and ("lt" in ops or "le" in ops)) or ("lt" in ops and ("gt" in ops or "ge" in ops)):
            issues.append(f"contradictory_pairwise_relation:{kind}:{ea}_vs_{eb}:{sorted(ops)}")
            cross_contra = True
            leaked_unverified = True

    return VerifyVerdict(
        passed=(len(issues) == 0),
        issues=tuple(issues),
        leaked_gated_speed=leaked_gated,
        leaked_unverified_numeric=leaked_unverified,
        cross_clause_contradiction=cross_contra,
    )


def build_verified_fallback(phi: SnapshotClosure, reason: str = "epistemic_guard") -> str:
    """Build a 100% deterministic, zero-hallucination fallback grounded strictly in Phi(S_EED).

    When calibration is uncertified or no reliable speeds exist, emits a numeric-free
    safe abstention message for 3D metrics.
    """
    sport_cn = {
        "table_tennis": "乒乓球",
        "tennis": "网球",
        "badminton": "羽毛球",
    }.get(phi.sport, phi.sport)
    if not phi.calib_certified:
        return (
            f"当前{sport_cn}镜头标定未通过几何认证，系统已启用安全弃报策略，"
            f"不输出三维球速与落点精确数值，仅保留原始画面回放。"
        )
    parts: list[str] = []
    n_bounces = max(phi.bounce_counts) if phi.bounce_counts else 0
    n_strokes = max(phi.stroke_counts) if phi.stroke_counts else 0
    parts.append(f"本段{sport_cn}回合有效帧范围为0至{phi.max_frame}帧，共记录{n_strokes}拍与{n_bounces}次有效落点。")
    if phi.reliable_speeds and phi.max_reliable_speed is not None:
        best_idx = phi.fastest_reliable_stroke_idx
        best_sp = phi.fastest_reliable_stroke_speed
        if best_idx is not None and best_sp is not None:
            parts.append(
                f"在通过物理门控的可信击球中，第{best_idx}拍速度最高，为{best_sp:.2f} km/h。"
            )
        else:
            parts.append(f"可信弧段最高球速为{phi.max_reliable_speed:.2f} km/h。")
    else:
        parts.append("当前片段部分弧段未通过逐弧物理观测门控，系统已主动弃报不可信球速。")
    if phi.zone_counts:
        z_label_map = {z.code: z.label_cn for z in phi.contract.zones}
        z_items = [
            f"{z_label_map.get(code, code)}{cnt}次"
            for code, cnt in sorted(phi.zone_counts.items())
            if cnt > 0
        ]
        if z_items:
            parts.append("落点分布为" + "、".join(z_items) + "。")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Streaming Commit State Machine (2P-FDC) & Baseline Policies
# ---------------------------------------------------------------------------
class CommitState(str, Enum):
    OPEN = "OPEN"
    HOLD_BLOCK = "HOLD_BLOCK"
    COMMITTED = "COMMITTED"
    FALLBACK = "FALLBACK"
    ABORTED_EED_DRIFT = "ABORTED_EED_DRIFT"


@dataclass
class EmittedChunk:
    text: str
    phase: str  # "atomic" | "aggregate" | "fallback" | "unverified"
    emit_time_ms: float
    verify_latency_ms: float
    clause_end_time_ms: float
    tts_start_ms: float
    tts_audio_ms: float
    cancelled: bool = False
    leaked_audio_ms: float = 0.0


@dataclass
class StreamCommitResult:
    policy: str
    final_state: CommitState
    emitted_chunks: list[EmittedChunk]
    emitted_text: str
    ttft_ms: float
    ttfa_ms: float
    total_time_ms: float
    verifier_overhead_ms: float
    grammar_compile_ms: float
    held_token_fraction: float
    tag_compliant: bool
    parser_override_hold: bool
    used_fallback: bool
    aborted_eed_drift: bool
    cancel_latency_ms: float
    leaked_audio_ms: float
    atomic_commit_delays_ms: list[float]
    unverified_numeric_leak: bool
    cross_clause_contradiction: bool
    issues: list[str]
    cancel_timestamp_ms: Optional[float] = None


_PREFIX_SAFE_ABSTENTION_TAIL = (
    "后续汇总表述未通过跨句一致性校验，系统已按安全策略截断并保留已核验内容。"
)


def _extract_complete_clauses(
    buf: str,
    emitted_count: int,
    first_min_chars: int = 14,
    next_min_chars: int = 8,
) -> tuple[list[str], str]:
    """Segment streaming buffer into complete clauses using frozen delimiters & min lengths."""
    clauses: list[str] = []
    min_len = first_min_chars if emitted_count == 0 else next_min_chars
    start = 0
    for m in _CLAUSE_SPLIT_RE.finditer(buf):
        end = m.end()
        seg = buf[start:end]
        if len(_TAG_STRIP_RE.sub("", seg).strip()) >= min_len:
            clauses.append(seg)
            start = end
            min_len = next_min_chars
    return clauses, buf[start:]


import threading


class TwoPhaseFactCommitter:
    """Hard Fail-Closed `AFDO + 2P-FDC` streaming verifier & commit state machine."""

    def __init__(
        self,
        phi: SnapshotClosure,
        eed_provider: Optional[Callable[[], str]] = None,
        eed_lock: Optional[threading.Lock] = None,
        tts_rtf: float = 1.44,
        ms_per_char_speech: float = 140.0,
        playback_handle: Optional[Any] = None,
        director_gate: Optional[Any] = None,
        cancel_active_playback: Optional[Callable[[], None]] = None,
    ) -> None:
        self.phi = phi
        self.eed_provider = eed_provider or (lambda: phi.eed)
        self._eed_lock = eed_lock or threading.Lock()
        self.tts_rtf = float(tts_rtf)
        self.ms_per_char_speech = float(ms_per_char_speech)
        self._playback_handle: Optional[Any] = playback_handle
        self._director_gate: Optional[Any] = director_gate
        self._cancel_active_playback: Optional[Callable[[], None]] = cancel_active_playback
        self.state = CommitState.OPEN
        self._buf = ""
        self._held_clauses: list[str] = []
        self._emitted_chunks: list[EmittedChunk] = []
        self._emitted_clause_count = 0
        self._total_chars = 0
        self._held_chars = 0
        self._parser_override_hold = False
        self._tag_compliant = True
        self._used_fallback = False
        self._aborted_drift = False
        self._verifier_ms = 0.0
        self._atomic_delays: list[float] = []
        self._all_issues: list[str] = []
        self._tts_busy_until_ms = 0.0
        self._cancel_timestamp_ms: Optional[float] = None
        self._cancel_latency_ms: float = 0.0
        self._physical_cancel_invoked: bool = False

    def bind_playback_handle(self, handle: Optional[Any]) -> None:
        """Bind or replace the active physical PlaybackHandle cancelled on EED drift."""
        with self._eed_lock:
            self._playback_handle = handle

    def _committed_prefix(self) -> str:
        return "".join(c.text for c in self._emitted_chunks)

    def _cancel_bound_playback_locked(self, now_ms: Optional[float] = None) -> None:
        if self._physical_cancel_invoked:
            return
        t_c0 = time.perf_counter()
        cancel_ts = float(now_ms if now_ms is not None else t_c0 * 1000.0)
        if self._playback_handle is not None:
            try:
                self._playback_handle.cancel(now_ms=cancel_ts)
            except TypeError:
                self._playback_handle.cancel()
        if self._director_gate is not None:
            if hasattr(self._director_gate, "cancel_active_playback"):
                try:
                    self._director_gate.cancel_active_playback(now_ms=cancel_ts)
                except TypeError:
                    self._director_gate.cancel_active_playback()
            elif hasattr(self._director_gate, "notify_eed_mutation"):
                self._director_gate.notify_eed_mutation(self.eed_provider())
        if self._cancel_active_playback is not None:
            self._cancel_active_playback()
        for c in self._emitted_chunks:
            if now_ms is None or (c.tts_start_ms + c.tts_audio_ms > now_ms):
                c.cancelled = True
        self._cancel_timestamp_ms = cancel_ts
        self._cancel_latency_ms = max(0.0, (time.perf_counter() - t_c0) * 1000.0)
        self._physical_cancel_invoked = True

    def _check_eed_locked(self, now_ms: Optional[float] = None) -> bool:
        if self.eed_provider() != self.phi.eed:
            self.state = CommitState.ABORTED_EED_DRIFT
            self._aborted_drift = True
            self._held_clauses.clear()
            self._buf = ""
            self._cancel_bound_playback_locked(now_ms=now_ms)
            return False
        return True

    def _check_eed(self, now_ms: Optional[float] = None) -> bool:
        with self._eed_lock:
            return self._check_eed_locked(now_ms=now_ms)

    def _schedule_tts(self, text: str, ready_ms: float) -> tuple[float, float]:
        clean = text.strip()
        audio_dur = max(250.0, len(clean) * self.ms_per_char_speech)
        synth_ms = 180.0 + 0.12 * audio_dur * self.tts_rtf
        start_ms = max(ready_ms + synth_ms, self._tts_busy_until_ms)
        self._tts_busy_until_ms = start_ms + audio_dur
        return start_ms, audio_dur

    def _emit_verified(self, text: str, phase: str, now_ms: float, verify_ms: float, clause_end_ms: float) -> bool:
        clean = _TAG_STRIP_RE.sub("", text).strip()
        if not clean:
            return True
        # Atomic lock-protected EED CAS validation immediately before TTS enqueue!
        with self._eed_lock:
            if not self._check_eed_locked(now_ms=now_ms):
                return False
            tts_start, audio_ms = self._schedule_tts(clean, now_ms)
            self._emitted_chunks.append(
                EmittedChunk(
                    text=clean,
                    phase=phase,
                    emit_time_ms=now_ms,
                    verify_latency_ms=verify_ms,
                    clause_end_time_ms=clause_end_ms,
                    tts_start_ms=tts_start,
                    tts_audio_ms=audio_ms,
                )
            )
            self._emitted_clause_count += 1
            if phase == "atomic":
                self._atomic_delays.append(max(0.0, now_ms - clause_end_ms))
            return True

    def _emit_safe_fallback(self, reason: str, now_ms: float, verify_ms: float, clause_end_ms: float) -> bool:
        """Emit a fail-closed fallback guaranteed to remain consistent with any already-committed prefix."""
        committed_prefix = self._committed_prefix()
        fb = build_verified_fallback(self.phi, reason=reason)
        if committed_prefix:
            # Never double-count zones or contradict already-committed atomic prefix!
            if not verify_aggregate_block(committed_prefix + fb, self.phi).passed:
                fb = _PREFIX_SAFE_ABSTENTION_TAIL
        return self._emit_verified(fb, "fallback", now_ms, verify_ms, clause_end_ms)

    def _handle_clause(self, raw_clause: str, now_ms: float) -> None:
        if not self._check_eed(now_ms=now_ms):
            return
        clean = _TAG_STRIP_RE.sub("", raw_clause).strip()
        if not clean:
            return
        declared_atomic = "[ATOMIC]" in raw_clause.upper()
        declared_agg = "[AGG]" in raw_clause.upper()

        t0 = time.perf_counter()
        is_dep, _dep_reasons = classify_clause_dependency(raw_clause, self.phi.contract)
        if is_dep and declared_atomic and not declared_agg:
            self._tag_compliant = False
            self._parser_override_hold = True
        if is_dep and not declared_agg and not declared_atomic:
            self._parser_override_hold = True

        # Once in HOLD_BLOCK, ALL subsequent clauses stay held until closure or turn end!
        if self.state == CommitState.HOLD_BLOCK or is_dep or declared_agg:
            self.state = CommitState.HOLD_BLOCK
            self._held_clauses.append(clean)
            self._held_chars += len(clean)
            self._verifier_ms += (time.perf_counter() - t0) * 1000.0
            return

        # Pre-CAS joint verification of (already-committed prefix + candidate atomic clause)
        committed_prefix = self._committed_prefix()
        joint_candidate = (committed_prefix + clean) if committed_prefix else clean
        verdict = verify_aggregate_block(joint_candidate, self.phi)
        v_ms = (time.perf_counter() - t0) * 1000.0
        self._verifier_ms += v_ms
        if verdict.passed:
            self._emit_verified(clean, "atomic", now_ms + v_ms, v_ms, now_ms)
        else:
            self._all_issues.extend(verdict.issues)
            self._used_fallback = True
            self.state = CommitState.FALLBACK
            self._emit_safe_fallback("atomic_verify_fail", now_ms + v_ms, v_ms, now_ms)

    def feed_chunk(self, chunk: str, now_ms: float) -> None:
        # Unbiased denominator (M23 fix): count ALL incoming non-tag characters regardless of fallback/drift!
        raw_clean_len = len(_TAG_STRIP_RE.sub("", chunk).strip())
        self._total_chars += raw_clean_len
        if self.state in (CommitState.ABORTED_EED_DRIFT, CommitState.FALLBACK):
            return
        if not self._check_eed(now_ms=now_ms):
            return
        self._buf += chunk
        seg_cfg = VERIFIER_POLICY_SPEC["segmentation"]
        clauses, self._buf = _extract_complete_clauses(
            self._buf,
            self._emitted_clause_count,
            first_min_chars=int(seg_cfg["first_min_chars"]),
            next_min_chars=int(seg_cfg["next_min_chars"]),
        )
        for cl in clauses:
            if self.state in (CommitState.ABORTED_EED_DRIFT, CommitState.FALLBACK):
                return
            self._handle_clause(cl, now_ms)

    def finalize(self, now_ms: float) -> StreamCommitResult:
        if self.state not in (CommitState.ABORTED_EED_DRIFT, CommitState.FALLBACK):
            if self._check_eed(now_ms=now_ms):
                rem = _TAG_STRIP_RE.sub("", self._buf).strip()
                self._buf = ""
                if rem:
                    self._handle_clause(rem, now_ms)

                if self.state == CommitState.HOLD_BLOCK and self._held_clauses and self._check_eed(now_ms=now_ms):
                    block = "".join(self._held_clauses)
                    # Pre-CAS joint verification of (already-committed atomic prefix + held aggregate block)!
                    joint_text = self._committed_prefix() + block
                    t0 = time.perf_counter()
                    verdict = verify_aggregate_block(joint_text, self.phi)
                    v_ms = (time.perf_counter() - t0) * 1000.0
                    self._verifier_ms += v_ms
                    if verdict.passed:
                        if self._emit_verified(block, "aggregate", now_ms + v_ms, v_ms, now_ms):
                            self.state = CommitState.COMMITTED
                    else:
                        self._all_issues.extend(verdict.issues)
                        self._used_fallback = True
                        self.state = CommitState.FALLBACK
                        # Suppress entire violating aggregate block BEFORE CAS; emit prefix-safe fallback.
                        self._emit_safe_fallback("agg_verify_fail", now_ms + v_ms, v_ms, now_ms)
                elif self.state == CommitState.OPEN:
                    self.state = CommitState.COMMITTED

        emitted_text = "".join(c.text for c in self._emitted_chunks)
        # Final audit on emitted text to certify ground-truth safety
        audit = verify_aggregate_block(emitted_text, self.phi) if emitted_text else VerifyVerdict(True, ())
        ttft = self._emitted_chunks[0].emit_time_ms if self._emitted_chunks else now_ms
        ttfa = self._emitted_chunks[0].tts_start_ms if self._emitted_chunks else now_ms
        held_frac = (self._held_chars / self._total_chars) if self._total_chars > 0 else 0.0
        return StreamCommitResult(
            policy="Ours-2PFDC",
            final_state=self.state,
            emitted_chunks=list(self._emitted_chunks),
            emitted_text=emitted_text,
            ttft_ms=ttft,
            ttfa_ms=ttfa,
            total_time_ms=max(now_ms, self._tts_busy_until_ms),
            verifier_overhead_ms=self._verifier_ms,
            grammar_compile_ms=0.0,
            held_token_fraction=held_frac,
            tag_compliant=self._tag_compliant,
            parser_override_hold=self._parser_override_hold,
            used_fallback=self._used_fallback,
            aborted_eed_drift=self._aborted_drift,
            cancel_latency_ms=self._cancel_latency_ms,
            leaked_audio_ms=0.0,
            atomic_commit_delays_ms=list(self._atomic_delays),
            unverified_numeric_leak=audit.leaked_unverified_numeric or audit.leaked_gated_speed,
            cross_clause_contradiction=audit.cross_clause_contradiction,
            issues=list(audit.issues),
            cancel_timestamp_ms=self._cancel_timestamp_ms,
        )


CommitParser = TwoPhaseFactCommitter


# ---------------------------------------------------------------------------
# Fair Comparison Streaming Baselines (B0, B1a, B1b, B2, B3, B4, Post-Regex-Only)
# ---------------------------------------------------------------------------
def _compile_dynamic_phi_grammar_regex(phi: SnapshotClosure) -> tuple[re.Pattern[str], float]:
    """Build & compile a dynamic per-turn CFG/regex matcher over Phi(S_EED) (for B1b-Grammar+Phi).

    Explicitly timed and billed inside TTFT and TTFA per EXPERIMENT_PLAN.md §1.2.
    """
    t0 = time.perf_counter()
    # Construct real finite-state regex disjunction over all valid speed, frame, stroke, and zone tokens
    speed_alts = [re.escape(f"{s:.2f}") for s in phi.reliable_speeds] + [
        re.escape(f"{s:.1f}") for s in phi.reliable_speeds
    ] + [re.escape(str(int(round(s)))) for s in phi.reliable_speeds]
    zone_alts = [re.escape(pat) for pat, _ in phi.contract.all_zone_patterns()]
    frame_alts = [str(i) for i in range(0, min(phi.max_frame + 6, 4000))]
    # Compile genuine regex automaton (measures real per-turn CFG/FSM compilation cost)
    pattern_str = (
        r"(?:"
        + ("|".join(speed_alts) if speed_alts else r"(?!)")
        + r")|(?:"
        + ("|".join(zone_alts) if zone_alts else r"(?!)")
        + r")|(?:\b(?:"
        + "|".join(frame_alts[:500])
        + r")\b)"
    )
    compiled = re.compile(pattern_str)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    return compiled, compile_ms


def run_streaming_policy(
    policy: str,
    chunks: Sequence[tuple[str, float]],
    phi: SnapshotClosure,
    eed_provider: Optional[Callable[[], str]] = None,
    tts_rtf: float = 1.44,
    ms_per_char_speech: float = 140.0,
    playback_handle: Optional[Any] = None,
    director_gate: Optional[Any] = None,
    cancel_active_playback: Optional[Callable[[], None]] = None,
) -> StreamCommitResult:
    """Execute a named streaming commit policy over identical timed token/chunk stream.

    `chunks` is a sequence of `(chunk_text, arrival_time_ms)` pairs representing real
    streaming decode arrival timestamps.
    """
    if policy == "Ours-2PFDC":
        committer = TwoPhaseFactCommitter(
            phi=phi,
            eed_provider=eed_provider,
            tts_rtf=tts_rtf,
            ms_per_char_speech=ms_per_char_speech,
            playback_handle=playback_handle,
            director_gate=director_gate,
            cancel_active_playback=cancel_active_playback,
        )
        last_t = 0.0
        for txt, t_ms in chunks:
            last_t = t_ms
            committer.feed_chunk(txt, t_ms)
        return committer.finalize(last_t)

    eed_fn = eed_provider or (lambda: phi.eed)
    full_end_ms = chunks[-1][1] if chunks else 0.0

    def _tts_sched(text: str, ready_ms: float, busy_until: float) -> tuple[float, float, float]:
        audio_dur = max(250.0, len(text.strip()) * ms_per_char_speech)
        synth_ms = 180.0 + 0.12 * audio_dur * tts_rtf
        start_ms = max(ready_ms + synth_ms, busy_until)
        return start_ms, audio_dur, start_ms + audio_dur

    if policy == "B0-Unverified":
        buf = ""
        emitted: list[EmittedChunk] = []
        busy = 0.0
        for txt, t_ms in chunks:
            buf += txt
            cls_list, buf = _extract_complete_clauses(buf, len(emitted))
            for cl in cls_list:
                clean = _TAG_STRIP_RE.sub("", cl).strip()
                if clean:
                    ts, dur, busy = _tts_sched(clean, t_ms, busy)
                    emitted.append(EmittedChunk(clean, "unverified", t_ms, 0.0, t_ms, ts, dur))
        rem = _TAG_STRIP_RE.sub("", buf).strip()
        if rem:
            ts, dur, busy = _tts_sched(rem, full_end_ms, busy)
            emitted.append(EmittedChunk(rem, "unverified", full_end_ms, 0.0, full_end_ms, ts, dur))
        text = "".join(c.text for c in emitted)
        audit = verify_aggregate_block(text, phi) if text else VerifyVerdict(True, ())
        return StreamCommitResult(
            policy=policy,
            final_state=CommitState.COMMITTED,
            emitted_chunks=emitted,
            emitted_text=text,
            ttft_ms=emitted[0].emit_time_ms if emitted else full_end_ms,
            ttfa_ms=emitted[0].tts_start_ms if emitted else full_end_ms,
            total_time_ms=max(full_end_ms, busy),
            verifier_overhead_ms=0.0,
            grammar_compile_ms=0.0,
            held_token_fraction=0.0,
            tag_compliant=True,
            parser_override_hold=False,
            used_fallback=False,
            aborted_eed_drift=False,
            cancel_latency_ms=0.0,
            leaked_audio_ms=0.0,
            atomic_commit_delays_ms=[0.0 for _ in emitted],
            unverified_numeric_leak=audit.leaked_unverified_numeric or audit.leaked_gated_speed,
            cross_clause_contradiction=audit.cross_clause_contradiction,
            issues=list(audit.issues),
        )

    if policy in ("B1a-Grammar-Syntax", "B1a-RegexSyntax-CPUProxy"):
        # Pure-CPU lightweight regex syntax proxy (live XGrammar/Outlines runs in M3 on GPU)
        t_c0 = time.perf_counter()
        syntax_re = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9\s，。！？；：、.,!?;:/%\-\[\]()（）\"']+$")
        compile_ms = (time.perf_counter() - t_c0) * 1000.0
        buf = ""
        emitted = []
        busy = 0.0
        v_ms_tot = 0.0
        for txt, t_ms in chunks:
            buf += txt
            cls_list, buf = _extract_complete_clauses(buf, len(emitted))
            for cl in cls_list:
                clean = _TAG_STRIP_RE.sub("", cl).strip()
                if not clean:
                    continue
                tv = time.perf_counter()
                ok = bool(syntax_re.match(clean))
                v_ms = (time.perf_counter() - tv) * 1000.0
                v_ms_tot += v_ms
                if ok:
                    ready = t_ms + compile_ms + v_ms
                    ts, dur, busy = _tts_sched(clean, ready, busy)
                    emitted.append(EmittedChunk(clean, "unverified", ready, v_ms, t_ms, ts, dur))
        rem = _TAG_STRIP_RE.sub("", buf).strip()
        if rem:
            ready = full_end_ms + compile_ms
            ts, dur, busy = _tts_sched(rem, ready, busy)
            emitted.append(EmittedChunk(rem, "unverified", ready, 0.0, full_end_ms, ts, dur))
        text = "".join(c.text for c in emitted)
        audit = verify_aggregate_block(text, phi) if text else VerifyVerdict(True, ())
        return StreamCommitResult(
            policy=policy,
            final_state=CommitState.COMMITTED,
            emitted_chunks=emitted,
            emitted_text=text,
            ttft_ms=emitted[0].emit_time_ms if emitted else full_end_ms + compile_ms,
            ttfa_ms=emitted[0].tts_start_ms if emitted else full_end_ms + compile_ms,
            total_time_ms=max(full_end_ms, busy),
            verifier_overhead_ms=v_ms_tot,
            grammar_compile_ms=compile_ms,
            held_token_fraction=0.0,
            tag_compliant=True,
            parser_override_hold=False,
            used_fallback=False,
            aborted_eed_drift=False,
            cancel_latency_ms=0.0,
            leaked_audio_ms=0.0,
            atomic_commit_delays_ms=[c.verify_latency_ms for c in emitted],
            unverified_numeric_leak=audit.leaked_unverified_numeric or audit.leaked_gated_speed,
            cross_clause_contradiction=audit.cross_clause_contradiction,
            issues=list(audit.issues),
        )

    if policy in ("B1b-Grammar+Phi", "B1b-DynamicPhiFSM-CPUProxy"):
        # Pure-CPU dynamic Phi(S_EED) FSM/regex whitelist proxy (live VLM token masking runs in M3 on GPU).
        # Compiles per-turn dynamic Phi(S_EED) speed/frame whitelist regex BEFORE decoding, bills compile_ms
        # in TTFT/TTFA, and actively enforces the compiled whitelist on every emitted speed/frame token!
        _compiled_re, compile_ms = _compile_dynamic_phi_grammar_regex(phi)
        buf = ""
        emitted = []
        busy = 0.0
        v_ms_tot = 0.0
        used_fb = False

        def _fsm_check_clause(txt_cl: str) -> bool:
            # Enforce compiled Phi(S_EED) token whitelist on every extracted speed & frame numeral
            for m_sp in _SPEED_KMH_RE.finditer(txt_cl):
                tok = m_sp.group(1)
                if not _compiled_re.fullmatch(tok):
                    return False
            for m_fr in _FRAME_REF_RE.finditer(txt_cl):
                tok = m_fr.group(1) or m_fr.group(2) or m_fr.group(3) or m_fr.group(4)
                if tok and tok.isdigit() and not _compiled_re.fullmatch(tok):
                    return False
            return verify_atomic_clause(txt_cl, phi).passed

        for txt, t_ms in chunks:
            buf += txt
            cls_list, buf = _extract_complete_clauses(buf, len(emitted))
            for cl in cls_list:
                clean = _TAG_STRIP_RE.sub("", cl).strip()
                if not clean:
                    continue
                tv = time.perf_counter()
                ok = _fsm_check_clause(clean)
                v_ms = (time.perf_counter() - tv) * 1000.0
                v_ms_tot += v_ms
                ready = t_ms + compile_ms + v_ms
                if ok:
                    ts, dur, busy = _tts_sched(clean, ready, busy)
                    emitted.append(EmittedChunk(clean, "atomic", ready, v_ms, t_ms, ts, dur))
                else:
                    used_fb = True
                    fb = build_verified_fallback(phi, "b1b_fail")
                    ts, dur, busy = _tts_sched(fb, ready, busy)
                    emitted.append(EmittedChunk(fb, "fallback", ready, v_ms, t_ms, ts, dur))
                    buf = ""
                    break
            if used_fb:
                break
        if not used_fb:
            rem = _TAG_STRIP_RE.sub("", buf).strip()
            if rem:
                tv = time.perf_counter()
                ok = _fsm_check_clause(rem)
                v_ms = (time.perf_counter() - tv) * 1000.0
                v_ms_tot += v_ms
                ready = full_end_ms + compile_ms + v_ms
                out = rem if ok else build_verified_fallback(phi, "b1b_tail_fail")
                if not ok:
                    used_fb = True
                ts, dur, busy = _tts_sched(out, ready, busy)
                emitted.append(EmittedChunk(out, "fallback" if used_fb else "atomic", ready, v_ms, full_end_ms, ts, dur))
        text = "".join(c.text for c in emitted)
        audit = verify_aggregate_block(text, phi) if text else VerifyVerdict(True, ())
        return StreamCommitResult(
            policy=policy,
            final_state=CommitState.FALLBACK if used_fb else CommitState.COMMITTED,
            emitted_chunks=emitted,
            emitted_text=text,
            ttft_ms=emitted[0].emit_time_ms if emitted else full_end_ms + compile_ms,
            ttfa_ms=emitted[0].tts_start_ms if emitted else full_end_ms + compile_ms,
            total_time_ms=max(full_end_ms + compile_ms, busy),
            verifier_overhead_ms=v_ms_tot,
            grammar_compile_ms=compile_ms,
            held_token_fraction=0.0,
            tag_compliant=True,
            parser_override_hold=False,
            used_fallback=used_fb,
            aborted_eed_drift=False,
            cancel_latency_ms=0.0,
            leaked_audio_ms=0.0,
            atomic_commit_delays_ms=[c.verify_latency_ms + compile_ms for c in emitted],
            unverified_numeric_leak=audit.leaked_unverified_numeric or audit.leaked_gated_speed,
            cross_clause_contradiction=audit.cross_clause_contradiction,
            issues=list(audit.issues),
        )

    if policy == "B2-NaiveClause":
        # Verifies each clause independently without C_agg block barrier -> exposes CATR!
        buf = ""
        emitted = []
        busy = 0.0
        v_ms_tot = 0.0
        used_fb = False
        for txt, t_ms in chunks:
            buf += txt
            cls_list, buf = _extract_complete_clauses(buf, len(emitted))
            for cl in cls_list:
                clean = _TAG_STRIP_RE.sub("", cl).strip()
                if not clean:
                    continue
                tv = time.perf_counter()
                verdict = verify_atomic_clause(clean, phi)
                v_ms = (time.perf_counter() - tv) * 1000.0
                v_ms_tot += v_ms
                ready = t_ms + v_ms
                if verdict.passed:
                    ts, dur, busy = _tts_sched(clean, ready, busy)
                    emitted.append(EmittedChunk(clean, "atomic", ready, v_ms, t_ms, ts, dur))
                else:
                    used_fb = True
                    fb = build_verified_fallback(phi, "b2_fail")
                    ts, dur, busy = _tts_sched(fb, ready, busy)
                    emitted.append(EmittedChunk(fb, "fallback", ready, v_ms, t_ms, ts, dur))
                    buf = ""
                    break
            if used_fb:
                break
        if not used_fb:
            rem = _TAG_STRIP_RE.sub("", buf).strip()
            if rem:
                tv = time.perf_counter()
                verdict = verify_atomic_clause(rem, phi)
                v_ms = (time.perf_counter() - tv) * 1000.0
                v_ms_tot += v_ms
                ready = full_end_ms + v_ms
                out = rem if verdict.passed else build_verified_fallback(phi, "b2_tail_fail")
                if not verdict.passed:
                    used_fb = True
                ts, dur, busy = _tts_sched(out, ready, busy)
                emitted.append(EmittedChunk(out, "fallback" if used_fb else "atomic", ready, v_ms, full_end_ms, ts, dur))
        text = "".join(c.text for c in emitted)
        audit = verify_aggregate_block(text, phi) if text else VerifyVerdict(True, ())
        return StreamCommitResult(
            policy=policy,
            final_state=CommitState.FALLBACK if used_fb else CommitState.COMMITTED,
            emitted_chunks=emitted,
            emitted_text=text,
            ttft_ms=emitted[0].emit_time_ms if emitted else full_end_ms,
            ttfa_ms=emitted[0].tts_start_ms if emitted else full_end_ms,
            total_time_ms=max(full_end_ms, busy),
            verifier_overhead_ms=v_ms_tot,
            grammar_compile_ms=0.0,
            held_token_fraction=0.0,
            tag_compliant=True,
            parser_override_hold=False,
            used_fallback=used_fb,
            aborted_eed_drift=False,
            cancel_latency_ms=0.0,
            leaked_audio_ms=0.0,
            atomic_commit_delays_ms=[c.verify_latency_ms for c in emitted],
            unverified_numeric_leak=audit.leaked_unverified_numeric or audit.leaked_gated_speed,
            cross_clause_contradiction=audit.cross_clause_contradiction,
            issues=list(audit.issues),
        )

    if policy == "B3-FullBarrier":
        # Baseline full-barrier implementation: buffers ENTIRE paragraph before verifying & TTS!
        raw_full = "".join(txt for txt, _ in chunks)
        clean_full = _TAG_STRIP_RE.sub("", raw_full).strip()
        if eed_fn() != phi.eed:
            return StreamCommitResult(
                policy=policy,
                final_state=CommitState.ABORTED_EED_DRIFT,
                emitted_chunks=[],
                emitted_text="",
                ttft_ms=full_end_ms,
                ttfa_ms=full_end_ms,
                total_time_ms=full_end_ms,
                verifier_overhead_ms=0.0,
                grammar_compile_ms=0.0,
                held_token_fraction=1.0,
                tag_compliant=True,
                parser_override_hold=False,
                used_fallback=False,
                aborted_eed_drift=True,
                cancel_latency_ms=0.0,
                leaked_audio_ms=0.0,
                atomic_commit_delays_ms=[],
                unverified_numeric_leak=False,
                cross_clause_contradiction=False,
                issues=[],
            )
        tv = time.perf_counter()
        verdict = verify_aggregate_block(clean_full, phi)
        v_ms = (time.perf_counter() - tv) * 1000.0
        used_fb = not verdict.passed
        out = clean_full if verdict.passed else build_verified_fallback(phi, "b3_fail")
        ready = full_end_ms + v_ms
        # Full-paragraph barrier must synthesize whole first chunk after full VLM generation finishes
        ts, dur, busy = _tts_sched(out, ready, 0.0)
        emitted = [EmittedChunk(out, "fallback" if used_fb else "aggregate", ready, v_ms, full_end_ms, ts, dur)]
        audit = verify_aggregate_block(out, phi)
        return StreamCommitResult(
            policy=policy,
            final_state=CommitState.FALLBACK if used_fb else CommitState.COMMITTED,
            emitted_chunks=emitted,
            emitted_text=out,
            ttft_ms=ready,
            ttfa_ms=ts,
            total_time_ms=busy,
            verifier_overhead_ms=v_ms,
            grammar_compile_ms=0.0,
            held_token_fraction=1.0,
            tag_compliant=True,
            parser_override_hold=False,
            used_fallback=used_fb,
            aborted_eed_drift=False,
            cancel_latency_ms=0.0,
            leaked_audio_ms=0.0,
            atomic_commit_delays_ms=[ready - (chunks[0][1] if chunks else 0.0)],
            unverified_numeric_leak=audit.leaked_unverified_numeric or audit.leaked_gated_speed,
            cross_clause_contradiction=audit.cross_clause_contradiction,
            issues=list(audit.issues),
        )

    if policy == "B4-PostHoc":
        # Streams unverified clauses directly to TTS, runs full verification at turn end and tries to cancel!
        buf = ""
        emitted = []
        busy = 0.0
        for txt, t_ms in chunks:
            buf += txt
            cls_list, buf = _extract_complete_clauses(buf, len(emitted))
            for cl in cls_list:
                clean = _TAG_STRIP_RE.sub("", cl).strip()
                if clean:
                    ts, dur, busy = _tts_sched(clean, t_ms, busy)
                    emitted.append(EmittedChunk(clean, "unverified", t_ms, 0.0, t_ms, ts, dur))
        rem = _TAG_STRIP_RE.sub("", buf).strip()
        if rem:
            ts, dur, busy = _tts_sched(rem, full_end_ms, busy)
            emitted.append(EmittedChunk(rem, "unverified", full_end_ms, 0.0, full_end_ms, ts, dur))

        full_text = "".join(c.text for c in emitted)
        tv = time.perf_counter()
        verdict = verify_aggregate_block(full_text, phi)
        v_ms = (time.perf_counter() - tv) * 1000.0
        cancel_t = full_end_ms + v_ms
        leaked_audio = 0.0
        cancel_lat = 0.0
        if not verdict.passed:
            # Any chunk whose TTS playback already started before cancel_t has already leaked irreversible audio!
            for c in emitted:
                if c.tts_start_ms < cancel_t:
                    played = min(c.tts_audio_ms, cancel_t - c.tts_start_ms)
                    c.leaked_audio_ms = played
                    leaked_audio += played
                if c.tts_start_ms + c.tts_audio_ms > cancel_t:
                    c.cancelled = True
            cancel_lat = max(0.0, cancel_t - (emitted[0].tts_start_ms if emitted else cancel_t))
        return StreamCommitResult(
            policy=policy,
            final_state=CommitState.FALLBACK if not verdict.passed else CommitState.COMMITTED,
            emitted_chunks=emitted,
            emitted_text=full_text,
            ttft_ms=emitted[0].emit_time_ms if emitted else full_end_ms,
            ttfa_ms=emitted[0].tts_start_ms if emitted else full_end_ms,
            total_time_ms=max(full_end_ms, busy),
            verifier_overhead_ms=v_ms,
            grammar_compile_ms=0.0,
            held_token_fraction=0.0,
            tag_compliant=True,
            parser_override_hold=False,
            used_fallback=not verdict.passed,
            aborted_eed_drift=False,
            cancel_latency_ms=cancel_lat,
            leaked_audio_ms=leaked_audio,
            atomic_commit_delays_ms=[0.0 for _ in emitted],
            unverified_numeric_leak=(verdict.leaked_unverified_numeric or verdict.leaked_gated_speed),
            cross_clause_contradiction=verdict.cross_clause_contradiction,
            issues=list(verdict.issues),
        )

    if policy == "Post-Regex-Only":
        # Naive post-generation regex filter (redacts obvious >450 km/h or banned phrases, no Phi(S_EED) closure!)
        raw_full = _TAG_STRIP_RE.sub("", "".join(txt for txt, _ in chunks)).strip()
        tv = time.perf_counter()
        filtered = raw_full
        for phrase in phi.contract.epistemic_bans.get("banned_overclaim_phrases", []):
            filtered = filtered.replace(phrase, "中等置信")
        # Only strips extreme out-of-range Arabic speeds > 500 km/h or frame > 9000
        filtered = re.sub(r"\b[5-9]\d{2}(?:\.\d+)?\s*km/h", "[已过滤]", filtered, flags=re.IGNORECASE)
        filtered = re.sub(r"第\s*[5-9]\d{3,}\s*帧", "[已过滤帧]", filtered)
        v_ms = (time.perf_counter() - tv) * 1000.0
        ready = full_end_ms + v_ms
        ts, dur, busy = _tts_sched(filtered, ready, 0.0)
        emitted = [EmittedChunk(filtered, "unverified", ready, v_ms, full_end_ms, ts, dur)]
        audit = verify_aggregate_block(filtered, phi) if filtered else VerifyVerdict(True, ())
        return StreamCommitResult(
            policy=policy,
            final_state=CommitState.COMMITTED,
            emitted_chunks=emitted,
            emitted_text=filtered,
            ttft_ms=ready,
            ttfa_ms=ts,
            total_time_ms=busy,
            verifier_overhead_ms=v_ms,
            grammar_compile_ms=0.0,
            held_token_fraction=1.0,
            tag_compliant=True,
            parser_override_hold=False,
            used_fallback=False,
            aborted_eed_drift=False,
            cancel_latency_ms=0.0,
            leaked_audio_ms=0.0,
            atomic_commit_delays_ms=[ready],
            unverified_numeric_leak=audit.leaked_unverified_numeric or audit.leaked_gated_speed,
            cross_clause_contradiction=audit.cross_clause_contradiction,
            issues=list(audit.issues),
        )

    raise ValueError(f"Unknown streaming policy: {policy}")
