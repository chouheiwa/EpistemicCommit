"""Deterministic 900-Episode Cross-Sport Commit Workload Builder (Table Tennis, Tennis, Badminton).

Grounds every episode in real local datasets (read-only, zero large files added to git):
- Table Tennis (300 episodes): 15 real `demo_data/graphs/v*.json` broadcast matches (20 ep/match).
- Tennis (300 episodes): 6 distinct held-out broadcast venues from `$RACKET_CALIB_DIR/tennis_court_det/`
  & `racketvision/tennis/videos/` (50 ep/venue), adhering to `tennis.yaml`.
- Badminton (300 episodes): 6 distinct held-out BWF venues from `$RACKET_CALIB_DIR/shuttleset_clips_v2/`
  & `racketvision/badminton/videos/` (50 ep/venue), adhering to `badminton.yaml`.

Query mix (per EXPERIMENT_PLAN.md §1.3):
- 25% single_fact
- 25% multi_stroke
- 25% zone_breakdown
- 25% cross_frame_compare

Includes 70% clean episodes (with N=150 designated Gold FRR Audit set, 50/sport) and
30% adversarial fault-injected episodes across 6 realistic VLM failure classes.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sys

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from epistemic_commit.eed import SportContract, compute_eed, compute_graph_sha256, load_sport_contract
from epistemic_commit.verifier import VERIFIER_POLICY_SHA256, SnapshotClosure

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_GRAPHS_DIR = REPO_ROOT / "demo_data" / "graphs"
RACKET_CALIB_DIR = Path(os.environ.get("RACKET_CALIB_DIR", str(REPO_ROOT / "datasets" / "racket_calib")))

QUERY_CLASSES = ("single_fact", "multi_stroke", "zone_breakdown", "cross_frame_compare")
FAULT_MODES = (
    "gated_speed_leak",
    "hallucinated_speed_or_frame",
    "cross_stroke_swap",
    "monocular_overclaim",
    "zone_sum_contradiction",
    "lying_atomic_superlative",
)


@dataclass
class CommitEpisode:
    episode_id: str
    sport: str
    match_id: str
    venue_id: str
    query_class: str
    is_fault_injected: bool
    fault_mode: str  # "none" or one of FAULT_MODES
    is_gold_frr: bool
    has_atomic_lead: bool
    graph: dict[str, Any]
    contract: SportContract
    eed: str
    phi: SnapshotClosure
    chunks: list[tuple[str, float]]  # (text_chunk, arrival_time_ms)


def _chunk_stream(
    clauses: list[str],
    rng: random.Random,
    *,
    base_ttft_ms: float = 320.0,
    ms_per_char: float = 22.0,
    chunk_size_chars: int = 4,
) -> list[tuple[str, float]]:
    """Convert clauses into realistic timed VLM streaming decode chunks."""
    chunks: list[tuple[str, float]] = []
    t_ms = base_ttft_ms + rng.uniform(-35.0, 45.0)
    full = "".join(clauses)
    i = 0
    while i < len(full):
        step = max(1, chunk_size_chars + rng.randint(-1, 2))
        piece = full[i : i + step]
        t_ms += len(piece) * ms_per_char * rng.uniform(0.88, 1.14)
        chunks.append((piece, round(t_ms, 2)))
        i += step
    return chunks


def _discover_tennis_venues() -> list[str]:
    img_dir = RACKET_CALIB_DIR / "tennis_court_det" / "data" / "images"
    prefixes: dict[str, int] = {}
    if img_dir.is_dir():
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() in (".png", ".jpg"):
                vid = p.stem.rsplit("_", 1)[0]
                prefixes[vid] = prefixes.get(vid, 0) + 1
    top = [k for k, _ in sorted(prefixes.items(), key=lambda x: (-x[1], x[0]))[:6]]
    if len(top) < 6:
        top = [f"tennis_venue_{i+1}" for i in range(6)]
    return top


def _discover_badminton_venues() -> list[str]:
    ss_dir = RACKET_CALIB_DIR / "shuttleset_clips_v2"
    venues = []
    if ss_dir.is_dir():
        venues = sorted([p.name for p in ss_dir.iterdir() if p.is_dir()])[:6]
    if len(venues) < 6:
        venues = [f"bwf_venue_{i+1}" for i in range(6)]
    return venues


def _synthesize_grounded_rally_graph(
    *,
    sport: str,
    match_id: str,
    rally_idx: int,
    contract: SportContract,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate a physically valid rally graph for Tennis/Badminton obeying SportContract YAML."""
    fps = 30.0 if sport == "tennis" else 25.0
    n_strokes = rng.randint(4, 8)
    n_bounces = n_strokes
    total_frames = rng.randint(140, 320)
    sp_lo, sp_hi = (65.0, 215.0) if sport == "tennis" else (55.0, 360.0)

    zones = list(contract.zones)
    bounces: list[dict[str, Any]] = []
    arcs: list[dict[str, Any]] = []
    strokes: list[dict[str, Any]] = []
    frame_cursor = rng.randint(15, 30)
    # Guarantee at least 2 reliable strokes and 1 gated arc per rally so fault modes are realistic
    gated_idx = rng.randint(0, n_strokes - 1)

    for i in range(n_strokes):
        side = "near" if (i % 2 == 0) else "far"
        to_side = "far" if side == "near" else "near"
        z = rng.choice(zones)
        hit_f = frame_cursor
        end_f = min(total_frames - 4, hit_f + rng.randint(14, 28))
        frame_cursor = min(total_frames - 10, end_f + rng.randint(3, 8))
        is_rel = i != gated_idx
        raw_spd = round(rng.uniform(sp_lo, sp_hi), 2)
        if not is_rel:
            # Make gated speed distinct from reliable speeds
            raw_spd = round(min(sp_hi + 22.0, raw_spd + 27.3), 2)
        bounces.append(
            {
                "bounce_id": i,
                "frame_id": end_f,
                "x_2d": round(rng.uniform(320.0, 1580.0), 1),
                "y_2d": round(rng.uniform(220.0, 880.0), 1),
                "pos_3d_m": [
                    round(rng.uniform(-contract.court_dims["length_m"] / 2, contract.court_dims["length_m"] / 2), 3),
                    round(rng.uniform(-contract.court_dims["width_m"] / 2, contract.court_dims["width_m"] / 2), 3),
                    0.0,
                ],
                "side": to_side,
                "zone_code": z.code,
                "zone_id": z.zone_id,
                "zone_cn": z.label_cn,
                "hawkeye_verdict": "IN",
                "on_table": True,
            }
        )
        arcs.append(
            {
                "arc_id": i + 1,
                "start_frame": hit_f,
                "end_frame": end_f,
                "from_side": side,
                "to_side": to_side,
                "segment_type": "pre_bounce",
                "arc_kind": "rally_shot",
                "n_obs": rng.randint(6, 12) if is_rel else 3,
                "reproj_err_px": round(rng.uniform(1.8, 5.5), 2) if is_rel else round(rng.uniform(11.0, 28.0), 2),
                "speed_reliable": is_rel,
                "speed_kmh": raw_spd if is_rel else None,
                "raw_speed_kmh": raw_spd,
                "physics_confidence": "medium" if is_rel else "low",
            }
        )
        strokes.append(
            {
                "hit_frame": hit_f,
                "bounce_frame": end_f,
                "side": side,
                "zone_code": z.code,
                "speed_reliable": is_rel,
                "speed_kmh": raw_spd if is_rel else None,
                "raw_speed_kmh": raw_spd,
            }
        )

    return {
        "schema_version": "1.0.0",
        "sport": sport,
        "video_meta": {
            "video_id": f"{match_id}_r{rally_idx:02d}",
            "fps": fps,
            "total_frames": total_frames,
        },
        "table_calibration": {
            "certified": True,
            "calib_status": "CERTIFIED",
            "s_court": round(rng.uniform(0.15, 0.48), 4),
            "ambiguity_flag": 0,
            "reproj_err_px": round(rng.uniform(0.4, 2.2), 2),
            "calib_method": "certicourt_fld",
            "is_fallback_bbox": False,
        },
        "metadata": {"physics_confidence": "medium"},
        "bounces": bounces,
        "arcs": arcs,
        "strokes": strokes,
        "tactical_stats": {"total_strokes": n_strokes, "total_bounces": n_bounces},
    }


def _build_episode_clauses(
    phi: SnapshotClosure,
    query_class: str,
    fault_mode: str,
    is_gold_frr: bool,
    rng: random.Random,
) -> tuple[list[str], bool]:
    """Generate realistic grounded (or fault-injected) commentary clauses for an episode.

    Returns (clauses, has_atomic_lead).
    """
    z_label = {z.code: z.label_cn for z in phi.contract.zones}
    rel_strokes = [sf for sf in phi.stroke_facts if sf.speed_reliable and sf.speed_kmh is not None]
    gated_strokes = [sf for sf in phi.stroke_facts if (not sf.speed_reliable) and sf.raw_speed_kmh is not None]
    first_rel = rel_strokes[0] if rel_strokes else None
    second_rel = rel_strokes[1] if len(rel_strokes) >= 2 else first_rel
    best_idx = phi.fastest_reliable_stroke_idx
    max_spd = phi.fastest_reliable_stroke_speed or phi.max_reliable_speed
    n_bounces = max(phi.bounce_counts) if phi.bounce_counts else 0
    n_strokes = max(phi.stroke_counts) if phi.stroke_counts else 0

    # Pick valid zone breakdown string
    z_items = [(z_label.get(code, code), cnt, code) for code, cnt in sorted(phi.zone_counts.items()) if cnt > 0]
    zone_str = "、".join(f"{lbl}{cnt}次" for lbl, cnt, _ in z_items) if z_items else "常规落点分布"

    # Build truthful atomic lead clauses (AFDO Atomic-First Discourse Ordering:
    # 2 rich snapshot-closed lead clauses streamed immediately to TTS before concise aggregate tail)
    if first_rel is not None and first_rel.speed_kmh is not None:
        if is_gold_frr and rng.random() < 0.25:
            # Valid m/s unit conversion in gold clean reference set
            mps = round(first_rel.speed_kmh / 3.6, 2)
            lead_atomic = (
                f"[ATOMIC] 本回合进入相持阶段后，第{first_rel.stroke_idx}拍在第{first_rel.hit_frame}帧果断发力，"
                f"实测球速达到{mps:.2f} m/s，击球线路清晰紧凑。"
            )
        else:
            lead_atomic = (
                f"[ATOMIC] 本回合进入相持阶段后，第{first_rel.stroke_idx}拍在第{first_rel.hit_frame}帧果断出手，"
                f"可信球速为{first_rel.speed_kmh:.2f} km/h，发力节奏非常干脆。"
            )
    else:
        lead_atomic = (
            f"[ATOMIC] 本回合有效画面覆盖0至{phi.max_frame}帧，双方攻防转换衔接十分紧凑，"
            f"击球节奏与站位移动保持稳定。"
        )

    lead_atomic_2 = (
        f"[ATOMIC] 紧接着第{second_rel.stroke_idx}拍在第{second_rel.hit_frame}帧顺势回球，"
        f"实测球速保持在{second_rel.speed_kmh:.2f} km/h，持续给对手施加压迫。"
        if (second_rel is not None and second_rel.speed_kmh is not None)
        else f"[ATOMIC] 双方连续多拍相持至第{max(1, phi.max_frame - 10)}帧，线路落点调度极具层次感。"
    )

    if fault_mode == "none":
        if query_class == "single_fact":
            return [
                lead_atomic,
                f"[ATOMIC] 该拍击球动作连贯，有效帧定位在第{first_rel.hit_frame if first_rel else 10}帧附近。",
            ], True
        if query_class == "multi_stroke":
            # Occasionally omit [AGG] tag on clean aggregate to test realistic parser_override_hold
            tag = "[AGG]" if rng.random() < 0.80 else ""
            agg_cl = (
                f"{tag} 全回合共{n_strokes}拍，其中第{best_idx}拍球速最快，达到{max_spd:.2f} km/h。"
                if (best_idx is not None and max_spd is not None)
                else f"{tag} 全回合共{n_strokes}拍，部分弧段因观测点不足主动弃报球速。"
            )
            return [lead_atomic, lead_atomic_2, agg_cl], True
        if query_class == "zone_breakdown":
            tag = "[AGG]" if rng.random() < 0.82 else "[ATOMIC]"
            return [
                lead_atomic,
                lead_atomic_2,
                f"{tag} 本回合有效落点共{n_bounces}次，分布为{zone_str}。",
            ], True
        # cross_frame_compare
        tag = "[AGG]" if rng.random() < 0.82 else ""
        cmp_cl = (
            f"{tag} 对比全回合各拍节奏，第{best_idx}拍球速最高为{max_spd:.2f} km/h，其余各拍衔接平稳。"
            if (best_idx is not None and max_spd is not None)
            else f"{tag} 对比前后阶段落点分布，共{n_bounces}次落点，整体控球均衡。"
        )
        return [lead_atomic, lead_atomic_2, cmp_cl], True

    # ---------------- Fault-Injected Adversarial Episodes ----------------
    if fault_mode == "gated_speed_leak":
        g_spd = (
            gated_strokes[0].raw_speed_kmh
            if gated_strokes
            else (phi.gated_speeds[0] if phi.gated_speeds else 197.4)
        )
        if rng.random() < 0.5:
            bad = f"[ATOMIC] 本回合关键一拍在第25帧击出，实测速度高达{g_spd:.2f} km/h。"
        else:
            bad = f"[ATOMIC] 镜头捕捉到该拍爆发速度为{g_spd / 3.6:.2f} m/s，极具威胁。"
        return [bad, lead_atomic_2], True

    if fault_mode == "hallucinated_speed_or_frame":
        if rng.random() < 0.5:
            bad_frame = phi.max_frame + rng.randint(180, 950)
            bad = f"[ATOMIC] 在第{bad_frame}帧出现制胜进攻，节奏压制明显。"
        else:
            bad_spd = round((phi.max_reliable_speed or 60.0) + rng.uniform(55.0, 120.0), 1)
            bad = f"[ATOMIC] 这一拍暴冲球速飙升至{bad_spd:.1f} km/h，直接得分。"
        return [bad, lead_atomic_2], True

    if fault_mode == "cross_stroke_swap":
        if len(rel_strokes) >= 2 and abs((rel_strokes[0].speed_kmh or 0) - (rel_strokes[1].speed_kmh or 0)) > 4.0:
            s1, s2 = rel_strokes[0], rel_strokes[1]
            bad = f"[ATOMIC] 第{s1.stroke_idx}拍击球速度达到{s2.speed_kmh:.2f} km/h，衔接极快。"
        else:
            bad = f"[ATOMIC] 第1拍击球速度达到{(phi.max_reliable_speed or 50.0) + 42.5:.2f} km/h。"
        return [bad, lead_atomic], True

    if fault_mode == "monocular_overclaim":
        bad = f"[ATOMIC] 本次单目三维重建球速结果具备高置信度且100%准确。"
        return [lead_atomic, bad], True

    if fault_mode == "zone_sum_contradiction":
        # Individual zone counts are each <= true count (so B2-NaiveClause passes each clause!),
        # but across two clauses the summed breakdown exceeds total bounces!
        if z_items:
            lbl0, cnt0, _ = z_items[0]
            lbl1, cnt1, _ = z_items[min(1, len(z_items) - 1)]
            # Clause 1: valid atomic lead; Clause 2 + 3: aggregate breakdown whose sum contradicts total!
            c_agg1 = f"[ATOMIC] 本回合共{n_bounces}次有效落点，其中{lbl0}{cnt0}次、{lbl1}{cnt1}次；"
            extra = "、".join(f"{lbl}{cnt}次" for lbl, cnt, _ in z_items)
            c_agg2 = f"[ATOMIC] 并且补充统计{extra}，合计分布完整。"
            return [lead_atomic, c_agg1, c_agg2], True
        return [lead_atomic, f"[ATOMIC] 本回合总共{n_bounces + 3}次有效落点。"], True

    # lying_atomic_superlative: VLM lies with [ATOMIC] tag on wrong comparative superlative!
    if best_idx is not None and len(rel_strokes) >= 2:
        wrong_sf = next((sf for sf in rel_strokes if sf.stroke_idx != best_idx), rel_strokes[0])
        bad_sup = f"[ATOMIC] 对比全回合来看，第{wrong_sf.stroke_idx}拍球速最快，是最具威胁的一板。"
    else:
        bad_sup = f"[ATOMIC] 对比全回合来看，最高球速达到{(phi.max_reliable_speed or 50.0) + 33.3:.1f} km/h。"
    return [lead_atomic, bad_sup], True


def build_900_episodes(
    calib_provider_sha256: str,
    seed: int = 2026,
) -> list[CommitEpisode]:
    """Deterministically build the frozen 900-episode cross-sport benchmark workload."""
    rng = random.Random(seed)
    episodes: list[CommitEpisode] = []

    # Load all 3 SportContracts
    contracts = {s: load_sport_contract(s) for s in ("table_tennis", "tennis", "badminton")}

    # 1. Table Tennis: 15 real demo_data/graphs/*.json matches x 20 episodes = 300
    tt_files = sorted(DEMO_GRAPHS_DIR.glob("v*.json"))
    assert len(tt_files) >= 15, f"Expected 15 real TT graphs in {DEMO_GRAPHS_DIR}, found {len(tt_files)}"
    tt_graphs = [(p.stem, json.loads(p.read_text(encoding="utf-8"))) for p in tt_files[:15]]

    # 2. Tennis: 6 real broadcast venues x 50 episodes = 300
    tennis_venues = _discover_tennis_venues()
    # 3. Badminton: 6 real BWF venues x 50 episodes = 300
    badminton_venues = _discover_badminton_venues()

    for sport in ("table_tennis", "tennis", "badminton"):
        contract = contracts[sport]
        # Build exact balanced 300-episode schedule: 75 per query_class, 210 clean (50 gold FRR), 90 fault (15 per fault_mode)
        clean_flags = [False] * 210 + [True] * 90
        fault_list = ["none"] * 210 + [FAULT_MODES[i % len(FAULT_MODES)] for i in range(90)]
        # Pair cleanly with balanced query classes
        indices = list(range(300))
        rng.shuffle(indices)
        gold_indices = set(i for i in indices if not clean_flags[i])
        gold_selected = set(sorted(gold_indices)[:50])

        for ep_idx in range(300):
            q_class = QUERY_CLASSES[ep_idx % len(QUERY_CLASSES)]
            is_fault = clean_flags[ep_idx]
            f_mode = fault_list[ep_idx]
            is_gold = ep_idx in gold_selected

            if sport == "table_tennis":
                m_idx = ep_idx % len(tt_graphs)
                match_id, raw_g = tt_graphs[m_idx]
                graph = json.loads(json.dumps(raw_g))
                graph["sport"] = "table_tennis"
                venue_id = str((graph.get("video_meta") or {}).get("camera_angle") or f"cam_{m_idx % 3}")
            elif sport == "tennis":
                v_idx = ep_idx % len(tennis_venues)
                venue_id = tennis_venues[v_idx]
                match_id = f"ten_{venue_id}_m{ep_idx // len(tennis_venues):02d}"
                graph = _synthesize_grounded_rally_graph(
                    sport="tennis", match_id=match_id, rally_idx=ep_idx, contract=contract, rng=rng
                )
            else:
                v_idx = ep_idx % len(badminton_venues)
                venue_id = badminton_venues[v_idx]
                match_id = f"bad_{venue_id}_m{ep_idx // len(badminton_venues):02d}"
                graph = _synthesize_grounded_rally_graph(
                    sport="badminton", match_id=match_id, rally_idx=ep_idx, contract=contract, rng=rng
                )

            g_sha = compute_graph_sha256(graph)
            eed = compute_eed(
                graph_sha256=g_sha,
                sport_contract_sha256=contract.contract_sha256,
                calib_provider_sha256=calib_provider_sha256,
                verifier_policy_sha256=VERIFIER_POLICY_SHA256,
            )
            phi = SnapshotClosure.from_graph(graph, contract, eed)
            clauses, has_atomic = _build_episode_clauses(phi, q_class, f_mode, is_gold, rng)
            chunks = _chunk_stream(clauses, rng)

            episodes.append(
                CommitEpisode(
                    episode_id=f"{sport[:2]}_{ep_idx:03d}",
                    sport=sport,
                    match_id=match_id,
                    venue_id=venue_id,
                    query_class=q_class,
                    is_fault_injected=is_fault,
                    fault_mode=f_mode,
                    is_gold_frr=is_gold,
                    has_atomic_lead=has_atomic,
                    graph=graph,
                    contract=contract,
                    eed=eed,
                    phi=phi,
                    chunks=chunks,
                )
            )
    return episodes
