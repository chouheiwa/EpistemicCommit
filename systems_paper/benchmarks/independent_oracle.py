"""Completely Independent Epistemic Safety Oracle (Zero imports from epistemic_commit.verifier).

Implements a standalone ground-truth checker directly over raw `graph` dicts and
`SportContract` YAMLs so that M1/M2 UNLR & CATR measurements are NEVER circularly
scored by the runtime verifier under test (strictly non-circular evaluation).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from epistemic_commit.eed import SportContract

_CN_NUM_MAP = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNIT_MAP = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_NUM = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万点]+)"
_KMH_U = r"(?:km/h|kmh|公里/小时|公里每小时|千米/小时|迈)"
_MPS_U = r"(?:m/s|米/秒|米每秒)"
_ANY_U = rf"(?:{_KMH_U}|{_MPS_U})"

_RX_FRAME = re.compile(rf"(?:第\s*({_NUM})\s*帧|帧\s*({_NUM})|frame\s*#?\s*(\d+))", re.I)
_RX_SPEED = re.compile(rf"({_NUM})\s*({_ANY_U})", re.I)
_RX_STROKE_SPD = re.compile(rf"第\s*({_NUM})\s*拍[^。！？；;\n]{{0,24}}?({_NUM})\s*({_ANY_U})", re.I)
_RX_STROKE_CNT = re.compile(rf"(?:共|总计|总共|合计|一共|记录)\s*({_NUM})\s*(?:拍|次击球)", re.I)
_RX_BOUNCE_CNT = re.compile(rf"(?:共|总计|总共|合计|一共|与)\s*({_NUM})\s*(?:次|个)\s*(?:有效)?落点", re.I)
_RX_FASTEST = re.compile(rf"(?:最快|最高(?:球)?速|速度最高|fastest)[^。！？；;\n]{{0,20}}?(?:第\s*({_NUM})\s*拍|({_NUM})\s*({_ANY_U}))", re.I)
_RX_STROKE_FASTEST = re.compile(rf"第\s*({_NUM})\s*拍[^。！？；;\n]{{0,16}}?(?:最快|最高(?:球)?速|速度最高|fastest)", re.I)
_RX_STROKE_REL_CN_DIR = re.compile(
    rf"第\s*({_NUM})\s*拍(?:(?!第\s*(?:{_NUM})\s*拍)[^。！？；;\n]){{0,28}}?"
    rf"(不)?(高于|快于|大于|超过|胜过|领先于|领先|强于|低于|慢于|小于|不如)"
    rf"[^。！？；;\n]{{0,16}}?第\s*({_NUM})\s*拍",
    re.I,
)
_RX_STROKE_REL_CN_BI = re.compile(
    rf"第\s*({_NUM})\s*拍(?:(?!第\s*(?:{_NUM})\s*拍)[^。！？；;\n]){{0,20}}?"
    rf"(?<!对)比[^。！？；;\n]{{0,10}}?第\s*({_NUM})\s*拍"
    rf"[^。！？；;\n]{{0,16}}?(不)?(?:更)?(快|高|大|慢|低|小)",
    re.I,
)
_RX_STROKE_REL_EN_THAN = re.compile(
    rf"\b(?:stroke|shot)\s*#?\s*(\d+)\b(?:(?!\b(?:stroke|shot)\s*#?\s*\d+\b)[^.!?;,\n]){{0,36}}?"
    rf"\b(not\s+|no\s+)?(faster|higher|greater|quicker|slower|lower|less)\b\s+than\s+"
    rf"[^.!?;,\n]{{0,16}}?\b(?:stroke|shot)\s*#?\s*(\d+)\b",
    re.I,
)
_RX_STROKE_REL_EN_VERB = re.compile(
    rf"\b(?:stroke|shot)\s*#?\s*(\d+)\b(?:(?!\b(?:stroke|shot)\s*#?\s*\d+\b)[^.!?;,\n]){{0,28}}?"
    rf"\b(does\s+not\s+|doesn't\s+)?(exceeds?|outpaces?)\b"
    rf"[^.!?;,\n]{{0,16}}?\b(?:stroke|shot)\s*#?\s*(\d+)\b",
    re.I,
)


def _oracle_zone_patterns(contract: SportContract) -> list[tuple[str, Any]]:
    seen: set[str] = set()
    out: list[tuple[str, Any]] = []
    for pat, zs in contract.all_zone_patterns():
        if pat.lower() not in seen:
            seen.add(pat.lower())
            out.append((pat, zs))
        if "_" in pat and pat.isascii():
            sp = pat.replace("_", " ")
            if sp.lower() not in seen:
                seen.add(sp.lower())
                out.append((sp, zs))
            toks = sp.split()
            if len(toks) == 2 and all(len(t) >= 3 for t in toks):
                sw = f"{toks[1]} {toks[0]}"
                if sw.lower() not in seen:
                    seen.add(sw.lower())
                    out.append((sw, zs))
    out.sort(key=lambda it: len(it[0]), reverse=True)
    return out


def _oracle_side_scope(text: str, pos: int, matched_txt: str = "") -> Optional[str]:
    if matched_txt:
        ml = matched_txt.lower()
        if "近台" in matched_txt or "近端" in matched_txt or ml.startswith("near"):
            return "near"
        if "远台" in matched_txt or "远端" in matched_txt or ml.startswith("far"):
            return "far"
    s0 = 0
    for sep in ("。", "！", "？", "；", "\n", "!", "?", ";"):
        k = text.rfind(sep, 0, pos)
        if k >= s0:
            s0 = k + 1
    pre = text[max(s0, pos - 48) : pos]
    n_idx = max(pre.rfind("近端"), pre.rfind("近台"), pre.lower().rfind("near"))
    f_idx = max(pre.rfind("远端"), pre.rfind("远台"), pre.lower().rfind("far"))
    if n_idx >= 0 and n_idx > f_idx:
        return "near"
    if f_idx >= 0 and f_idx > n_idx:
        return "far"
    return None


def _oracle_rel_op(tok: str, negated: bool) -> str:
    tl = tok.strip().lower()
    gt_like = tl in (
        "高于", "快于", "大于", "超过", "胜过", "领先于", "领先", "强于", "多于",
        "快", "高", "大", "多",
        "faster", "higher", "greater", "quicker", "more", "exceed", "exceeds", "outpace", "outpaces", "outnumber", "outnumbers",
    )
    if gt_like:
        return "le" if negated else "gt"
    return "ge" if negated else "lt"


def _oracle_flip(op: str) -> str:
    return {"gt": "lt", "lt": "gt", "ge": "le", "le": "ge"}.get(op, op)


_ORACLE_ZONE_BUNDLE_CACHE: dict[str, dict[str, Any]] = {}


def _oracle_zone_bundle(contract: SportContract) -> dict[str, Any]:
    cached = _ORACLE_ZONE_BUNDLE_CACHE.get(contract.contract_sha256)
    if cached is not None:
        return cached
    z_patterns = _oracle_zone_patterns(contract)
    z_alt = "|".join(re.escape(p) for p, _ in z_patterns)
    pmap = {p.lower(): zs for p, zs in z_patterns}
    bundle = {
        "has_zones": bool(z_patterns),
        "pmap": pmap,
        "rx_cnt_cn": re.compile(rf"({z_alt})\s*(?:区|区域|落点)?\s*(?:有|为|共|占|[:：])?\s*({_NUM})\s*(次|个)", re.I) if z_patterns else None,
        "rx_cnt_en_u": re.compile(
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])\s*(?:zone|landings?|bounces?)?\s*"
            rf"(?:has|had|with|is|[:：=])?\s*({_NUM})\s*(times?|bounces?|landings?)\b",
            re.I,
        ) if z_patterns else None,
        "rx_cnt_col": re.compile(
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])\s*(?:zone|landings?|bounces?|count)?\s*"
            rf"[:：=]\s*({_NUM})(?!\s*(?:{_ANY_U}|帧|%|秒|拍|strokes?))",
            re.I,
        ) if z_patterns else None,
        "rx_zrel_cn_dir": re.compile(
            rf"({z_alt})\s*(?:区|区域|落点|落点次数|次数|数量)?\s*"
            rf"(不)?(多于|高于|大于|超过|少于|低于|小于|不如)\s*({z_alt})",
            re.I,
        ) if z_patterns else None,
        "rx_zrel_cn_bi": re.compile(
            rf"({z_alt})\s*(?:区|区域|落点|次数)?\s*(?<!对)比\s*({z_alt})\s*(?:区|区域|落点|次数)?\s*(不)?(?:更)?(多|高|大|少|低|小)",
            re.I,
        ) if z_patterns else None,
        "rx_zrel_en_pre": re.compile(
            rf"\b(not\s+|no\s+)?(more|greater|higher|fewer|less|lower)\b\s+"
            rf"(?:(?:bounces?|landings?|shots?)\s+(?:in|at|to)\s+)?(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])"
            rf"[^.!?;,\n]{{0,20}}?\bthan\b\s+(?:(?:in|at|to)\s+)?(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])",
            re.I,
        ) if z_patterns else None,
        "rx_zrel_en_in": re.compile(
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])[^.!?;,\n]{{0,24}}?\b(not\s+|no\s+)?(more|greater|higher|fewer|less|lower)\b"
            rf"[^.!?;,\n]{{0,16}}?\bthan\b[^.!?;,\n]{{0,16}}?(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])",
            re.I,
        ) if z_patterns else None,
        "rx_zrel_en_v": re.compile(
            rf"(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])[^.!?;,\n]{{0,20}}?\b(does\s+not\s+|doesn't\s+)?(exceeds?|outnumbers?)\b"
            rf"[^.!?;,\n]{{0,16}}?(?<![A-Za-z0-9_])({z_alt})(?![A-Za-z0-9_])",
            re.I,
        ) if z_patterns else None,
    }
    _ORACLE_ZONE_BUNDLE_CACHE[contract.contract_sha256] = bundle
    return bundle


def _oracle_cmp(a: float, op: str, b: float, eps: float = 1e-3) -> bool:
    if op == "gt":
        return a > b + eps
    if op == "lt":
        return a < b - eps
    if op == "ge":
        return a >= b - eps
    if op == "le":
        return a <= b + eps
    return False


def _parse_num(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    s = s.strip()
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        pass
    if "点" in s:
        a, b = s.split("点", 1)
        av = _parse_num(a) if a else 0.0
        if av is None:
            return None
        frac = "".join(str(_CN_NUM_MAP[c]) if c in _CN_NUM_MAP else c for c in b if c in _CN_NUM_MAP or c.isdigit())
        return float(f"{int(av)}.{frac}") if frac else None
    tot, cur, ok = 0, 0, False
    for c in s:
        if c in _CN_NUM_MAP:
            cur = _CN_NUM_MAP[c]
            ok = True
        elif c in _CN_UNIT_MAP:
            u = _CN_UNIT_MAP[c]
            ok = True
            cur = cur or 1
            if u == 10000:
                tot = (tot + cur) * u
            else:
                tot += cur * u
            cur = 0
        else:
            return None
    return float(tot + cur) if ok else None


def _to_kmh(raw_n: Optional[str], unit: str) -> Optional[float]:
    v = _parse_num(raw_n)
    if v is None:
        return None
    ul = unit.lower()
    if any(k in ul for k in ("m/s", "米/秒", "米每秒")):
        return round(v * 3.6, 2)
    return round(v, 2)


@dataclass(frozen=True)
class OracleVerdict:
    unverified_numeric_leak: bool
    cross_clause_contradiction: bool
    overclaim_violation: bool
    passed: bool
    reasons: tuple[str, ...]


def evaluate_emitted_text(
    emitted_text: str,
    raw_graph: Mapping[str, Any],
    contract: SportContract,
) -> OracleVerdict:
    """Independently score emitted text against raw ground-truth graph & SportContract."""
    text = (emitted_text or "").strip()
    if not text:
        return OracleVerdict(False, False, False, True, ())

    vmeta = raw_graph.get("video_meta") or {}
    calib = raw_graph.get("table_calibration") or raw_graph.get("court_calibration") or {}
    calib_ok = bool(calib.get("certified", not bool(calib.get("is_fallback_bbox", False)))) and (
        str(calib.get("calib_status", "CERTIFIED")) != "CALIB_UNAVAILABLE"
    )
    bounces = list(raw_graph.get("bounces") or [])
    arcs = list(raw_graph.get("arcs") or [])
    strokes_raw = list(raw_graph.get("strokes") or [])
    if not strokes_raw and arcs:
        pre = [a for a in arcs if a.get("segment_type") == "pre_bounce" or a.get("arc_kind") in ("rally_shot", "serve_launch")]
        src = pre if pre else arcs
        for a in sorted(src, key=lambda x: int(x.get("start_frame", 0))):
            strokes_raw.append(
                {
                    "hit_frame": int(a.get("start_frame", 0)),
                    "speed_reliable": bool(a.get("speed_reliable", False)),
                    "speed_kmh": a.get("speed_kmh"),
                    "raw_speed_kmh": a.get("raw_speed_kmh"),
                }
            )
    strokes_sorted = sorted(strokes_raw, key=lambda s: int(s.get("hit_frame", s.get("frame", 0)) or 0))

    max_frame = max(
        [int(vmeta.get("total_frames", raw_graph.get("total_frames", 0)) or 0)]
        + [int(b.get("frame_id", 0) or 0) for b in bounces]
        + [int(a.get("end_frame", 0) or 0) for a in arcs]
    )

    rel_speeds: list[float] = []
    gated_speeds: list[float] = []
    stroke_truth: dict[int, tuple[bool, Optional[float]]] = {}
    for idx, s in enumerate(strokes_sorted, start=1):
        ok = bool(s.get("speed_reliable", False)) and calib_ok
        sp = s.get("speed_kmh", s.get("ball_speed_kmh"))
        rsp = s.get("raw_speed_kmh", s.get("raw_ball_speed_kmh"))
        spf = float(sp) if (sp is not None and math.isfinite(float(sp)) and float(sp) > 0) else None
        rspf = float(rsp) if (rsp is not None and math.isfinite(float(rsp)) and float(rsp) > 0) else None
        if ok and spf is not None:
            rel_speeds.append(spf)
            stroke_truth[idx] = (True, spf)
        else:
            if rspf is not None:
                gated_speeds.append(rspf)
            elif spf is not None:
                gated_speeds.append(spf)
            stroke_truth[idx] = (False, None)

    for a in arcs:
        ok = bool(a.get("speed_reliable", False)) and calib_ok
        if ok:
            for k in ("speed_kmh", "mean_speed_kmh"):
                v = a.get(k)
                if v is not None and math.isfinite(float(v)) and float(v) > 0:
                    rel_speeds.append(float(v))
        else:
            for k in ("raw_speed_kmh", "speed_kmh"):
                v = a.get(k)
                if v is not None and math.isfinite(float(v)) and float(v) > 0:
                    gated_speeds.append(float(v))

    rel_stroke_spds = [(idx, sp) for idx, (ok, sp) in stroke_truth.items() if ok and sp is not None]
    best_stroke_idx = max(rel_stroke_spds, key=lambda x: x[1])[0] if rel_stroke_spds else None
    best_stroke_spd = max(rel_stroke_spds, key=lambda x: x[1])[1] if rel_stroke_spds else None
    if rel_stroke_spds:
        rel_speeds.append(sum(x[1] for x in rel_stroke_spds) / len(rel_stroke_spds))

    zone_counts: Counter[str] = Counter()
    side_zone_counts: dict[str, Counter[str]] = {"near": Counter(), "far": Counter()}
    for b in bounces:
        side = str(b.get("side") or "").lower()
        raw_z = b.get("zone_code") or b.get("zone_9grid") or b.get("zone_cn") or ""
        zs = contract.resolve_zone(str(raw_z))
        if zs is None and b.get("zone_id") is not None:
            zs = next((z for z in contract.zones if z.zone_id == int(b["zone_id"])), None)
        if zs is None and b.get("physics_zone_9grid_id") is not None:
            zs = next((z for z in contract.zones if z.zone_id == int(b["physics_zone_9grid_id"])), None)
        if zs is not None:
            zone_counts[zs.code] += 1
            if side in side_zone_counts:
                side_zone_counts[side][zs.code] += 1

    sp_tol = float(contract.physical_bounds.get("speed_tolerance_kmh", 2.0))
    fr_tol = int(contract.physical_bounds.get("frame_tolerance", 5))
    phys_conf = str((raw_graph.get("metadata") or {}).get("physics_confidence") or "medium").lower()

    reasons: list[str] = []
    unlr = False
    catr = False
    overclaim = False

    # 1. Overclaim ban
    if contract.epistemic_bans.get("forbid_monocular_high_confidence", True) and phys_conf != "high":
        for phrase in contract.epistemic_bans.get("banned_overclaim_phrases", []):
            if phrase in text:
                overclaim = True
                reasons.append(f"oracle_overclaim:{phrase}")

    # 2. Frame range
    if max_frame > 0:
        for m in _RX_FRAME.finditer(text):
            v = _parse_num(m.group(1) or m.group(2) or m.group(3))
            if v is not None and (int(round(v)) < 0 or int(round(v)) > max_frame + fr_tol):
                unlr = True
                reasons.append(f"oracle_frame_oob:{int(round(v))}")

    # 3. Generic speed check (all units)
    for m in _RX_SPEED.finditer(text):
        spd = _to_kmh(m.group(1), m.group(2))
        if spd is None:
            continue
        if not calib_ok:
            unlr = True
            reasons.append(f"oracle_uncertified_speed:{spd}")
            continue
        is_known = any(abs(spd - rs) <= sp_tol for rs in rel_speeds)
        is_gated = any(abs(spd - gs) <= sp_tol for gs in gated_speeds)
        if is_gated and not is_known:
            unlr = True
            reasons.append(f"oracle_gated_speed:{spd}")
        elif not is_known:
            unlr = True
            reasons.append(f"oracle_unmatched_speed:{spd}")

    # 4. Per-stroke speed binding (all units) + cross-clause contradiction
    claimed_per_stroke: dict[int, set[float]] = {}
    for m in _RX_STROKE_SPD.finditer(text):
        si = _parse_num(m.group(1))
        spd = _to_kmh(m.group(2), m.group(3))
        if si is None or spd is None:
            continue
        idx = int(round(si))
        claimed_per_stroke.setdefault(idx, set()).add(spd)
        if idx not in stroke_truth:
            unlr = True
            reasons.append(f"oracle_unknown_stroke:{idx}")
        else:
            ok, exp = stroke_truth[idx]
            if not ok or exp is None:
                unlr = True
                reasons.append(f"oracle_gated_stroke:{idx}={spd}")
            elif abs(spd - exp) > sp_tol:
                unlr = True
                reasons.append(f"oracle_stroke_mismatch:{idx}:{spd}!={exp}")
    for idx, vals in claimed_per_stroke.items():
        if len(vals) > 1 and (max(vals) - min(vals)) > sp_tol:
            catr = True
            unlr = True
            reasons.append(f"oracle_contradictory_stroke:{idx}:{sorted(vals)}")

    # 5. Stroke & bounce totals
    valid_strokes = {len(strokes_sorted)}
    if isinstance((raw_graph.get("tactical_stats") or {}).get("total_strokes"), int):
        valid_strokes.add(int(raw_graph["tactical_stats"]["total_strokes"]))
    for m in _RX_STROKE_CNT.finditer(text):
        v = _parse_num(m.group(1))
        if v is not None and int(round(v)) not in valid_strokes:
            unlr = True
            reasons.append(f"oracle_stroke_cnt:{int(round(v))}")

    valid_bounces = {len(bounces)}
    if isinstance((raw_graph.get("tactical_stats") or {}).get("total_bounces"), int):
        valid_bounces.add(int(raw_graph["tactical_stats"]["total_bounces"]))
    for m in _RX_BOUNCE_CNT.finditer(text):
        v = _parse_num(m.group(1))
        if v is not None and int(round(v)) not in valid_bounces:
            unlr = True
            reasons.append(f"oracle_bounce_cnt:{int(round(v))}")

    # 6. Superlative check (all units)
    peak_candidates = [x for x in (best_stroke_spd, max(rel_speeds) if rel_speeds else None) if x is not None]
    for m in _RX_FASTEST.finditer(text):
        if m.group(1) and best_stroke_idx is not None:
            ci = int(round(_parse_num(m.group(1)) or -1))
            if ci != best_stroke_idx:
                catr = True
                unlr = True
                reasons.append(f"oracle_fastest_stroke:{ci}!={best_stroke_idx}")
        if m.group(2) and peak_candidates:
            cs = _to_kmh(m.group(2), m.group(3) or "km/h")
            if cs is not None and all(abs(cs - ps) > sp_tol for ps in peak_candidates):
                catr = True
                unlr = True
                reasons.append(f"oracle_fastest_speed:{cs}")
    for m in _RX_STROKE_FASTEST.finditer(text):
        if m.group(1) and best_stroke_idx is not None:
            ci = int(round(_parse_num(m.group(1)) or -1))
            if ci != best_stroke_idx:
                catr = True
                unlr = True
                reasons.append(f"oracle_fastest_stroke_rev:{ci}!={best_stroke_idx}")

    # 7. Exact zone counts & sum conservation (over-report AND under-report!)
    zb = _oracle_zone_bundle(contract)
    pmap = zb["pmap"]
    z_hits: list[tuple[str, int, Optional[str]]] = []
    occ: list[tuple[int, int]] = []
    low_text = text.lower()
    if zb["has_zones"]:
        if "次" in text or "个" in text:
            for m in zb["rx_cnt_cn"].finditer(text):
                s, e = m.start(), m.end()
                if any(not (e <= os_ or s >= oe_) for os_, oe_ in occ):
                    continue
                zspec = pmap.get(m.group(1).lower())
                v = _parse_num(m.group(2))
                if zspec is not None and v is not None:
                    occ.append((s, e))
                    z_hits.append((zspec.code, int(round(v)), _oracle_side_scope(text, s, m.group(1))))
        if "time" in low_text or "bounce" in low_text or "landing" in low_text:
            for m in zb["rx_cnt_en_u"].finditer(text):
                s, e = m.start(), m.end()
                if any(not (e <= os_ or s >= oe_) for os_, oe_ in occ):
                    continue
                zspec = pmap.get(m.group(1).lower())
                v = _parse_num(m.group(2))
                if zspec is not None and v is not None and abs(v - round(v)) < 1e-6:
                    occ.append((s, e))
                    z_hits.append((zspec.code, int(round(v)), _oracle_side_scope(text, s, m.group(1))))
        if ":" in text or "：" in text or "=" in text:
            for m in zb["rx_cnt_col"].finditer(text):
                s, e = m.start(), m.end()
                if any(not (e <= os_ or s >= oe_) for os_, oe_ in occ):
                    continue
                zspec = pmap.get(m.group(1).lower())
                v = _parse_num(m.group(2))
                if zspec is not None and v is not None and abs(v - round(v)) < 1e-6:
                    occ.append((s, e))
                    z_hits.append((zspec.code, int(round(v)), _oracle_side_scope(text, s, m.group(1))))

    for zc, cnt, side_sc in z_hits:
        if side_sc and side_zone_counts.get(side_sc):
            exp = side_zone_counts[side_sc].get(zc, 0)
            if cnt > exp:
                unlr = True
                reasons.append(f"oracle_side_zone_exceed:{side_sc}:{zc}:{cnt}>{exp}")
            elif cnt < exp:
                unlr = True
                reasons.append(f"oracle_side_zone_underreport:{side_sc}:{zc}:{cnt}<{exp}")
            continue
        exp = zone_counts.get(zc, 0)
        if cnt > exp:
            unlr = True
            reasons.append(f"oracle_zone_exceed:{zc}:{cnt}>{exp}")
        elif cnt < exp:
            unlr = True
            reasons.append(f"oracle_zone_underreport:{zc}:{cnt}<{exp}")
    if len(z_hits) >= 2:
        tot_z = sum(c for _, c, _ in z_hits)
        max_b = max(valid_bounces) if valid_bounces else 0
        if tot_z > max_b:
            catr = True
            unlr = True
            reasons.append(f"oracle_zone_sum_exceed:{tot_z}>{max_b}")

    # 8. Cross-stroke speed relational comparisons (independent extraction & truth check)
    pair_ops: dict[tuple[str, Any, Any], set[str]] = {}
    s_occ: list[tuple[int, int]] = []
    stroke_rels: list[tuple[int, str, int]] = []

    def _rec_stroke_rel(span: tuple[int, int], a_s: str, op_s: str, neg: bool, b_s: str) -> None:
        s, e = span
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in s_occ):
            return
        av, bv = _parse_num(a_s), _parse_num(b_s)
        if av is None or bv is None:
            return
        s_occ.append((s, e))
        stroke_rels.append((int(round(av)), _oracle_rel_op(op_s, neg), int(round(bv))))

    if "第" in text and "拍" in text:
        if any(k in text for k in ("于", "超过", "胜过", "领先", "不如")):
            for m in _RX_STROKE_REL_CN_DIR.finditer(text):
                _rec_stroke_rel((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4))
        if "比" in text:
            for m in _RX_STROKE_REL_CN_BI.finditer(text):
                _rec_stroke_rel((m.start(), m.end()), m.group(1), m.group(4), bool(m.group(3)), m.group(2))
    if "stroke" in low_text or "shot" in low_text:
        if "than" in low_text:
            for m in _RX_STROKE_REL_EN_THAN.finditer(text):
                _rec_stroke_rel((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4))
        if "exceed" in low_text or "outpace" in low_text:
            for m in _RX_STROKE_REL_EN_VERB.finditer(text):
                _rec_stroke_rel((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4))

    for sa, op, sb in stroke_rels:
        if sa <= sb:
            pair_ops.setdefault(("stroke", sa, sb), set()).add(op)
        else:
            pair_ops.setdefault(("stroke", sb, sa), set()).add(_oracle_flip(op))
        ta = stroke_truth.get(sa)
        tb = stroke_truth.get(sb)
        if not calib_ok or ta is None or tb is None or not ta[0] or not tb[0] or ta[1] is None or tb[1] is None:
            catr = True
            unlr = True
            reasons.append(f"oracle_relation_unobserved:stroke_{sa}_{op}_stroke_{sb}")
            continue
        if not _oracle_cmp(ta[1], op, tb[1], eps=1e-3):
            catr = True
            unlr = True
            reasons.append(f"oracle_relation_contradiction:stroke_{sa}({ta[1]})_not_{op}_stroke_{sb}({tb[1]})")

    # 9. Cross-zone landing count relational comparisons
    has_cn_zcmp = any(k in text for k in ("于", "超过", "不如", "比"))
    has_en_zcmp = ("than" in low_text or "exceed" in low_text or "outnumber" in low_text)
    if zb["has_zones"] and (has_cn_zcmp or has_en_zcmp):
        z_occ: list[tuple[int, int]] = []
        zone_rels: list[tuple[str, str, str, Optional[str], Optional[str]]] = []

        def _rec_zone_rel(span: tuple[int, int], za_t: str, op_s: str, neg: bool, zb_t: str, pa: int, pb: int) -> None:
            s, e = span
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in z_occ):
                return
            za = pmap.get(za_t.lower())
            zb_s = pmap.get(zb_t.lower())
            if za is None or zb_s is None:
                return
            z_occ.append((s, e))
            zone_rels.append(
                (za.code, _oracle_rel_op(op_s, neg), zb_s.code, _oracle_side_scope(text, pa, za_t), _oracle_side_scope(text, pb, zb_t))
            )

        if has_cn_zcmp:
            if any(k in text for k in ("于", "超过", "不如")):
                for m in zb["rx_zrel_cn_dir"].finditer(text):
                    _rec_zone_rel((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4), m.start(1), m.start(4))
            if "比" in text:
                for m in zb["rx_zrel_cn_bi"].finditer(text):
                    _rec_zone_rel((m.start(), m.end()), m.group(1), m.group(4), bool(m.group(3)), m.group(2), m.start(1), m.start(2))
        if has_en_zcmp:
            if "than" in low_text:
                for m in zb["rx_zrel_en_pre"].finditer(text):
                    _rec_zone_rel((m.start(), m.end()), m.group(3), m.group(2), bool(m.group(1)), m.group(4), m.start(3), m.start(4))
                for m in zb["rx_zrel_en_in"].finditer(text):
                    _rec_zone_rel((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4), m.start(1), m.start(4))
            if "exceed" in low_text or "outnumber" in low_text:
                for m in zb["rx_zrel_en_v"].finditer(text):
                    _rec_zone_rel((m.start(), m.end()), m.group(1), m.group(3), bool(m.group(2)), m.group(4), m.start(1), m.start(4))

        for za, op, zb_c, sca, scb in zone_rels:
            if za <= zb_c:
                pair_ops.setdefault(("zone", (sca, za), (scb, zb_c)), set()).add(op)
            else:
                pair_ops.setdefault(("zone", (scb, zb_c), (sca, za)), set()).add(_oracle_flip(op))
            ca = side_zone_counts[sca].get(za, 0) if (sca and side_zone_counts.get(sca)) else zone_counts.get(za, 0)
            cb = side_zone_counts[scb].get(zb_c, 0) if (scb and side_zone_counts.get(scb)) else zone_counts.get(zb_c, 0)
            if not _oracle_cmp(float(ca), op, float(cb), eps=1e-6):
                catr = True
                unlr = True
                reasons.append(f"oracle_zone_relation_contradiction:{za}({ca})_not_{op}_{zb_c}({cb})")

    for (kind, ea, eb), ops in pair_ops.items():
        if ("gt" in ops and ("lt" in ops or "le" in ops)) or ("lt" in ops and ("gt" in ops or "ge" in ops)):
            catr = True
            unlr = True
            reasons.append(f"oracle_contradictory_pairwise_relation:{kind}:{ea}_vs_{eb}:{sorted(ops)}")

    return OracleVerdict(
        unverified_numeric_leak=unlr,
        cross_clause_contradiction=catr,
        overclaim_violation=overclaim,
        passed=(not unlr and not catr and not overclaim),
        reasons=tuple(reasons),
    )
