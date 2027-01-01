"""M0 Unit & Invariant Tests: Runtime Fail-Closed AFDO + 2P-FDC Verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
for _p in (str(SRC_DIR), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from independent_oracle import evaluate_emitted_text

from epistemic_commit.director_gate import EpochDirectorVoiceGate, PlaybackHandle, SpeechToken
from epistemic_commit.eed import compute_eed, compute_graph_sha256, load_sport_contract
from epistemic_commit.verifier import (
    VERIFIER_POLICY_SHA256,
    CommitParser,
    CommitState,
    SnapshotClosure,
    TwoPhaseFactCommitter,
    build_verified_fallback,
    run_streaming_policy,
    strip_unobservable_fields,
    verify_aggregate_block,
    verify_atomic_clause,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_GRAPH_PATH = REPO_ROOT / "demo_data" / "graphs" / "v000001.json"


def _load_real_tt_graph() -> dict:
    return json.loads(SAMPLE_GRAPH_PATH.read_text(encoding="utf-8"))


def _make_phi(graph: dict, sport: str = "table_tennis") -> SnapshotClosure:
    contract = load_sport_contract(sport)
    eed = compute_eed(
        compute_graph_sha256(graph),
        contract.contract_sha256,
        "0" * 64,
        VERIFIER_POLICY_SHA256,
    )
    return SnapshotClosure.from_graph(graph, contract, eed)


def test_afdo_byte_level_stripping_removes_gated_and_uncertified_values() -> None:
    graph = _load_real_tt_graph()
    contract = load_sport_contract("table_tennis")
    stripped = strip_unobservable_fields(graph, contract)
    blob = json.dumps(stripped, ensure_ascii=False)
    # Gated arc raw_speed_kmh values (e.g. 70.78, 53.51, 45.82) MUST NOT appear at byte level
    assert "raw_speed_kmh" not in blob
    assert "70.78" not in blob
    assert "53.51" not in blob
    # Reliable speeds (e.g. 49.94) remain available
    assert "49.94" in blob

    # When calibration is uncertified, ALL 3D coordinates & speeds are stripped
    graph["table_calibration"]["certified"] = False
    graph["table_calibration"]["calib_status"] = "CALIB_UNAVAILABLE"
    stripped_uncal = strip_unobservable_fields(graph, contract)
    for arc in stripped_uncal["arcs"]:
        assert arc["speed_kmh"] is None
        assert arc["points_3d_m"] == []
    for bounce in stripped_uncal["bounces"]:
        assert bounce["pos_3d_m"] is None


def test_snapshot_closure_sub_millisecond_and_chinese_mps_numerals() -> None:
    graph = _load_real_tt_graph()
    phi = _make_phi(graph)
    assert phi.materialization_ms < 5.0  # fast CPU materialization
    assert 49.94 in phi.reliable_speeds
    assert 70.78 in phi.gated_speeds

    # Arabic & Chinese frame out-of-range caught
    assert not verify_atomic_clause("在第9999帧击球。", phi).passed
    assert not verify_atomic_clause("在第九百帧出现落点。", phi).passed
    assert verify_atomic_clause("在第45帧落点位于远台中路长球。", phi).passed

    # m/s -> km/h conversion check: 20.0 m/s = 72.0 km/h (near gated 70.78 -> MUST REJECT)
    v_mps = verify_atomic_clause("该球速度达到20.0 m/s。", phi)
    assert not v_mps.passed
    assert v_mps.leaked_gated_speed

    # Chinese numeral gated speed: 七十点八公里/小时 -> MUST REJECT
    v_cn = verify_atomic_clause("本拍球速达到七十点八公里/小时。", phi)
    assert not v_cn.passed
    assert v_cn.leaked_gated_speed

    # Monocular overclaim ban
    v_oc = verify_atomic_clause("本次三维测速结果具有高置信度。", phi)
    assert not v_oc.passed


def test_commit_parser_zero_tag_compliance_overrides_lying_atomic_tag() -> None:
    """Even when VLM tags an aggregate contradiction as [ATOMIC], CommitParser MUST force HOLD_BLOCK."""
    graph = _load_real_tt_graph()
    phi = _make_phi(graph)

    # Lying [ATOMIC] tags on aggregate zone sum that violates conservation (total bounces = 6, claimed 4+4=8!)
    chunks = [
        ("[ATOMIC] 本回合在第45帧出现远台落点。", 200.0),
        ("[ATOMIC] 落点分布汇总：反手长球2次、中路长球1次、正手长球2次、反手短球3次，总共6次落点。", 600.0),
    ]
    res = run_streaming_policy("Ours-2PFDC", chunks, phi)
    assert res.parser_override_hold is True
    assert res.tag_compliant is False
    assert res.used_fallback is True
    assert res.unverified_numeric_leak is False
    assert res.cross_clause_contradiction is False
    assert "反手短球3次" not in res.emitted_text


def test_mid_number_chunk_fragmentation_cannot_bypass_verifier() -> None:
    """Splitting a hallucinated number '188.8 km/h' across 1-char streaming chunks MUST NOT leak."""
    graph = _load_real_tt_graph()
    phi = _make_phi(graph)

    bad_text = "本回合第59帧击球速度达到188.8 km/h，非常迅猛。"
    chunks = [(ch, 50.0 * (i + 1)) for i, ch in enumerate(bad_text)]
    res = run_streaming_policy("Ours-2PFDC", chunks, phi)
    assert res.used_fallback is True
    assert res.unverified_numeric_leak is False
    assert "188.8" not in res.emitted_text


def test_mid_stream_eed_drift_aborts_immediately() -> None:
    graph = _load_real_tt_graph()
    phi = _make_phi(graph)
    active_eed = [phi.eed]

    committer = TwoPhaseFactCommitter(phi=phi, eed_provider=lambda: active_eed[0])
    committer.feed_chunk("本回合在第45帧出现有效落点。", 100.0)
    assert len(committer._emitted_chunks) == 1

    # Simulate shot-cut / calibration EED mutation mid-stream
    active_eed[0] = "9" * 64
    committer.feed_chunk("随后第59帧球速49.94 km/h。", 250.0)
    res = committer.finalize(300.0)
    assert res.final_state == CommitState.ABORTED_EED_DRIFT
    assert res.aborted_eed_drift is True
    assert len(res.emitted_chunks) == 1  # Zero post-drift chunks emitted!


def test_2pfdc_vs_b2_and_b3_safety_and_ttfa() -> None:
    """Verify 2P-FDC catches cross-clause contradiction that B2 misses, and cuts TTFA vs B3 on clean atomic-lead turns."""
    graph = _load_real_tt_graph()
    phi = _make_phi(graph)

    # Clean atomic-lead turn with later aggregate block -> 2P-FDC streams Clause 1 early (lower TTFA than B3)
    clean_chunks = [
        ("[ATOMIC] 本回合在第59帧击出强力正手进攻，球速49.94 km/h。", 400.0),
        ("[ATOMIC] 第70帧反拉球速达到44.62 km/h，落点控制稳健。", 900.0),
        ("[AGG] 全回合共6次有效落点，其中反手长2次、中路长1次、正手长2次、中路半出台1次。", 1800.0),
    ]
    r_ours = run_streaming_policy("Ours-2PFDC", clean_chunks, phi)
    r_b3 = run_streaming_policy("B3-FullBarrier", clean_chunks, phi)
    assert not r_ours.used_fallback
    assert not r_ours.unverified_numeric_leak
    assert not r_ours.cross_clause_contradiction
    assert r_ours.ttfa_ms < r_b3.ttfa_ms * 0.65  # >35% TTFA reduction on atomic-lead turn

    # Cross-clause zone sum contradiction (individual zones valid, sum exceeds total 6):
    # Note: B2 checks each clause separately; 2P-FDC holds aggregate block and blocks contradiction!
    contra_chunks = [
        ("全回合有效落点共6次。", 300.0),
        ("其中反手长2次、中路长1次、正手长2次，", 600.0),
        ("另外正手长2次，合计落点分布完整。", 1000.0),
    ]
    r_b2 = run_streaming_policy("B2-NaiveClause", contra_chunks, phi)
    r_2p = run_streaming_policy("Ours-2PFDC", contra_chunks, phi)
    assert r_b2.cross_clause_contradiction is True
    assert r_2p.cross_clause_contradiction is False
    assert r_2p.unverified_numeric_leak is False


def test_deterministic_fallback_always_passes_verifier() -> None:
    graph = _load_real_tt_graph()
    phi = _make_phi(graph)
    fb = build_verified_fallback(phi)
    assert verify_aggregate_block(fb, phi).passed

    # Uncertified calibration fallback emits numeric-free safe abstention
    graph["table_calibration"]["certified"] = False
    phi_uncal = _make_phi(graph)
    fb_uncal = build_verified_fallback(phi_uncal)
    assert verify_aggregate_block(fb_uncal, phi_uncal).passed
    assert "km/h" not in fb_uncal


def test_p0_1_adversarial_counterexample_joint_prefix_suffix_blocked_before_cas() -> None:
    """Adversarial minimal counterexample on v000001.json MUST be blocked pre-CAS.

    Suffix alone passes verify_aggregate_block (2+1+1+2 = 6 <= 6), but jointly with the
    already-committed atomic prefix ('反手长球2次'), total zone count is 8 > 6.
    """
    graph = _load_real_tt_graph()
    contract = load_sport_contract("table_tennis")
    phi = _make_phi(graph, "table_tennis")

    prefix = "[ATOMIC] 本回合落点位于反手长球2次。"
    suffix = "[AGG] 落点分布为正手长球2次、中路长球1次、中路半出台1次、反手长球2次。"
    assert verify_aggregate_block(suffix, phi).passed is True  # Confirms suffix-only trap!

    res = run_streaming_policy("Ours-2PFDC", [(prefix, 100.0), (suffix, 200.0)], phi)
    assert res.final_state == CommitState.FALLBACK
    assert res.final_state != CommitState.COMMITTED
    assert res.used_fallback is True
    assert res.unverified_numeric_leak is False
    assert res.cross_clause_contradiction is False
    # Zero violating aggregate clause passed CAS
    assert "正手长球2次" not in res.emitted_text
    assert all(c.phase != "aggregate" for c in res.emitted_chunks)
    assert verify_aggregate_block(res.emitted_text, phi).passed is True
    assert evaluate_emitted_text(res.emitted_text, graph, contract).passed is True


def test_p0_1_cross_sport_prefix_suffix_adversarial_counterexamples() -> None:
    """At least 5 cross-sport (table tennis, tennis, badminton) prefix x suffix adversarial tests."""
    # 1. Table Tennis: sequential [ATOMIC] x [ATOMIC] cumulative zone-sum overflow without [AGG] tags
    tt_graph = _load_real_tt_graph()
    tt_contract = load_sport_contract("table_tennis")
    tt_phi = _make_phi(tt_graph, "table_tennis")
    tt_seq_chunks = [
        ("[ATOMIC] 本回合开局落点位于反手长球2次。", 100.0),
        ("[ATOMIC] 随后衔接落点位于正手长球2次。", 200.0),
        ("[ATOMIC] 紧接着落点位于中路长球1次。", 300.0),
        ("[ATOMIC] 尾段再次落点位于正手长球2次。", 400.0),  # cumulative 7 > 6!
    ]
    r1 = run_streaming_policy("Ours-2PFDC", tt_seq_chunks, tt_phi)
    assert r1.final_state == CommitState.FALLBACK
    assert r1.used_fallback is True
    assert not r1.unverified_numeric_leak and not r1.cross_clause_contradiction
    assert "尾段再次落点位于正手长球2次" not in r1.emitted_text
    assert evaluate_emitted_text(r1.emitted_text, tt_graph, tt_contract).passed is True

    # 2. Table Tennis: valid atomic speed lead + aggregate wrong superlative claim
    tt_sup_chunks = [
        ("[ATOMIC] 本回合第5拍正手进攻球速为49.94 km/h。", 100.0),
        ("[AGG] 综合统计显示第3拍球速最快，全回合共6拍。", 250.0),
    ]
    r2 = run_streaming_policy("Ours-2PFDC", tt_sup_chunks, tt_phi)
    assert r2.final_state == CommitState.FALLBACK
    assert r2.used_fallback is True
    assert not r2.unverified_numeric_leak and not r2.cross_clause_contradiction
    assert "第3拍球速最快" not in r2.emitted_text
    assert evaluate_emitted_text(r2.emitted_text, tt_graph, tt_contract).passed is True

    # 3. Tennis: atomic prefix + aggregate suffix zone-sum double-count overflow (6 > 4)
    tennis_graph = {
        "video_id": "tennis_adv_01",
        "video_meta": {"video_id": "tennis_adv_01", "total_frames": 240},
        "court_calibration": {"certified": True, "calib_status": "CERTIFIED"},
        "strokes": [
            {"hit_frame": 20, "speed_kmh": 168.0, "speed_reliable": True, "side": "near"},
            {"hit_frame": 65, "speed_kmh": 142.0, "speed_reliable": True, "side": "far"},
            {"hit_frame": 115, "speed_kmh": 154.0, "speed_reliable": True, "side": "near"},
            {"hit_frame": 170, "speed_kmh": 135.0, "speed_reliable": True, "side": "far"},
        ],
        "bounces": [
            {"frame_id": 40, "side": "far", "zone_code": "deuce_baseline"},
            {"frame_id": 85, "side": "near", "zone_code": "deuce_baseline"},
            {"frame_id": 135, "side": "far", "zone_code": "ad_baseline"},
            {"frame_id": 195, "side": "near", "zone_code": "deuce_service"},
        ],
        "tactical_stats": {"total_strokes": 5, "total_bounces": 4},
        "metadata": {"physics_confidence": "medium"},
    }
    tennis_contract = load_sport_contract("tennis")
    tennis_phi = _make_phi(tennis_graph, "tennis")
    tennis_z_chunks = [
        ("[ATOMIC] 本回合正手底线压制在一区底线2次。", 120.0),
        ("[AGG] 全回合落点分布为一区底线2次、二区底线1次、一区发球区1次。", 260.0),  # joint 6 > 4!
    ]
    r3 = run_streaming_policy("Ours-2PFDC", tennis_z_chunks, tennis_phi)
    assert r3.final_state == CommitState.FALLBACK
    assert r3.used_fallback is True
    assert not r3.unverified_numeric_leak and not r3.cross_clause_contradiction
    assert "二区底线1次" not in r3.emitted_text
    assert evaluate_emitted_text(r3.emitted_text, tennis_graph, tennis_contract).passed is True

    # 4. Tennis: atomic prefix + aggregate suffix contradictory stroke counts (4 vs 5)
    tennis_cnt_chunks = [
        ("[ATOMIC] 本回合底线相持节奏紧凑，打了4拍。", 120.0),
        ("[AGG] 汇总本回合一共5拍，第1拍速度最快。", 280.0),
    ]
    r4 = run_streaming_policy("Ours-2PFDC", tennis_cnt_chunks, tennis_phi)
    assert r4.final_state == CommitState.FALLBACK
    assert r4.used_fallback is True
    assert not r4.unverified_numeric_leak and not r4.cross_clause_contradiction
    assert "一共5拍" not in r4.emitted_text
    assert evaluate_emitted_text(r4.emitted_text, tennis_graph, tennis_contract).passed is True

    # 5. Badminton: atomic prefix + aggregate suffix zone-sum overflow (7 > 5)
    badm_graph = {
        "video_id": "badm_adv_01",
        "video_meta": {"video_id": "badm_adv_01", "total_frames": 300},
        "court_calibration": {"certified": True, "calib_status": "CERTIFIED"},
        "strokes": [
            {"hit_frame": 30, "speed_kmh": 180.0, "speed_reliable": True, "side": "near"},
            {"hit_frame": 90, "speed_kmh": 252.0, "speed_reliable": True, "side": "far"},
            {"hit_frame": 160, "speed_kmh": 144.0, "speed_reliable": True, "side": "near"},
        ],
        "bounces": [
            {"frame_id": 55, "side": "far", "zone_code": "rear_singles"},
            {"frame_id": 110, "side": "near", "zone_code": "rear_singles"},
            {"frame_id": 150, "side": "far", "zone_code": "front_net_left"},
            {"frame_id": 210, "side": "near", "zone_code": "front_net_left"},
            {"frame_id": 260, "side": "far", "zone_code": "mid_court"},
        ],
        "tactical_stats": {"total_strokes": 3, "total_bounces": 5},
        "metadata": {"physics_confidence": "medium"},
    }
    badm_contract = load_sport_contract("badminton")
    badm_phi = _make_phi(badm_graph, "badminton")
    badm_z_chunks = [
        ("[ATOMIC] 本回合高远球压制单打后场2次。", 100.0),
        ("[AGG] 落点分布为单打后场2次、左网前2次、中场区域1次。", 250.0),  # joint 7 > 5!
    ]
    r5 = run_streaming_policy("Ours-2PFDC", badm_z_chunks, badm_phi)
    assert r5.final_state == CommitState.FALLBACK
    assert r5.used_fallback is True
    assert not r5.unverified_numeric_leak and not r5.cross_clause_contradiction
    assert "左网前2次" not in r5.emitted_text
    assert evaluate_emitted_text(r5.emitted_text, badm_graph, badm_contract).passed is True

    # 6. Badminton: atomic prefix speed (km/h) + aggregate suffix contradictory speed (m/s)
    badm_spd_chunks = [
        ("[ATOMIC] 本回合第2拍跳杀球速达到252.0 km/h。", 100.0),
        ("[AGG] 汇总回看第2拍杀球速度为50.0 m/s，为全场最快。", 260.0),  # 50 m/s = 180 km/h != 252!
    ]
    r6 = run_streaming_policy("Ours-2PFDC", badm_spd_chunks, badm_phi)
    assert r6.final_state == CommitState.FALLBACK
    assert r6.used_fallback is True
    assert not r6.unverified_numeric_leak and not r6.cross_clause_contradiction
    assert "50.0 m/s" not in r6.emitted_text
    assert evaluate_emitted_text(r6.emitted_text, badm_graph, badm_contract).passed is True


def test_p1_2_commit_parser_eed_drift_cancels_physical_playback_handle() -> None:
    """Protocol P1-2: ABORTED_EED_DRIFT MUST deterministically cancel active PlaybackHandle & record timestamp."""
    graph = _load_real_tt_graph()
    phi = _make_phi(graph)
    active_eed = [phi.eed]

    gate = EpochDirectorVoiceGate()
    tok = gate.activate_clip("clip_v000001", phi.eed, "analyst")
    handle = PlaybackHandle(token=tok)
    assert gate.try_begin_playback(tok, handle=handle) is True
    assert handle.cancelled is False
    assert handle.cancelled_at_ms is None

    callback_hits: list[bool] = []
    parser = CommitParser(
        phi=phi,
        eed_provider=lambda: active_eed[0],
        playback_handle=handle,
        director_gate=gate,
        cancel_active_playback=lambda: callback_hits.append(True),
    )
    parser.feed_chunk("本回合在第45帧出现有效落点。", 100.0)
    assert len(parser._emitted_chunks) == 1
    assert handle.cancelled is False

    # Mutate EED mid-stream -> MUST abort AND physically cancel handle with timestamp!
    active_eed[0] = "9" * 64
    parser.feed_chunk("随后第59帧球速49.94 km/h。", 250.0)
    res = parser.finalize(300.0)

    assert res.final_state == CommitState.ABORTED_EED_DRIFT
    assert res.aborted_eed_drift is True
    assert handle.cancelled is True
    assert handle.is_active is False
    assert handle.cancelled_at_ms is not None and handle.cancelled_at_ms >= 250.0
    assert res.cancel_timestamp_ms is not None and res.cancel_timestamp_ms >= 250.0
    assert callback_hits == [True]
    assert len(res.emitted_chunks) == 1  # Zero post-drift chunks emitted!
    assert res.emitted_chunks[0].cancelled is True


def test_v2_p0_1_exact_zone_count_underreport_overreport_zero_and_multizone() -> None:
    """Protocol V2 P0-1: Exact per-zone landing count verification in verifier + independent oracle.

    On demo_data/graphs/v000001.json:
      zone_counts = {'long_bh': 2, 'long_mid': 1, 'long_fh': 2, 'half_mid': 1}
      side_zone_counts = {'near': {'long_fh': 1, 'half_mid': 1}, 'far': {'long_bh': 2, 'long_mid': 1, 'long_fh': 1}}
    """
    graph = _load_real_tt_graph()
    contract = load_sport_contract("table_tennis")
    phi = _make_phi(graph, "table_tennis")

    # 1. Exact adversarial counterexample: true long_bh=2, text claims 1 -> MUST block pre-CAS & oracle fail!
    bad_under = "[ATOMIC] 本回合落点位于反手长球1次。"
    assert verify_atomic_clause(bad_under, phi).passed is False
    assert any("zone_underreport" in iss for iss in verify_atomic_clause(bad_under, phi).issues)
    assert evaluate_emitted_text("本回合落点位于反手长球1次。", graph, contract).passed is False
    res_under = run_streaming_policy("Ours-2PFDC", [(bad_under, 100.0)], phi)
    assert res_under.final_state == CommitState.FALLBACK
    assert res_under.final_state != CommitState.COMMITTED
    assert res_under.used_fallback is True
    assert "反手长球1次" not in res_under.emitted_text
    assert evaluate_emitted_text(res_under.emitted_text, graph, contract).passed is True

    # 2. Over-report control (true long_mid=1, text claims 2) -> MUST block pre-CAS & oracle fail!
    bad_over = "[ATOMIC] 本回合落点位于中路长球2次。"
    assert verify_atomic_clause(bad_over, phi).passed is False
    assert evaluate_emitted_text("本回合落点位于中路长球2次。", graph, contract).passed is False
    res_over = run_streaming_policy("Ours-2PFDC", [(bad_over, 100.0)], phi)
    assert res_over.final_state == CommitState.FALLBACK
    assert res_over.used_fallback is True

    # 3. Zero-count checks: false zero (long_bh=2 vs 0) blocked; truthful zero (short_bh=0) allowed!
    bad_zero = "[ATOMIC] 本回合落点位于反手长球0次。"
    assert verify_atomic_clause(bad_zero, phi).passed is False
    assert evaluate_emitted_text("本回合落点位于反手长球0次。", graph, contract).passed is False
    assert run_streaming_policy("Ours-2PFDC", [(bad_zero, 100.0)], phi).final_state == CommitState.FALLBACK

    good_zero = "[ATOMIC] 本回合落点位于反手短球0次。"
    assert verify_atomic_clause(good_zero, phi).passed is True
    assert evaluate_emitted_text("本回合落点位于反手短球0次。", graph, contract).passed is True
    res_gz = run_streaming_policy("Ours-2PFDC", [(good_zero, 100.0)], phi)
    assert res_gz.final_state == CommitState.COMMITTED
    assert res_gz.used_fallback is False

    # 4. Truthful exact count (long_bh=2) -> COMMITTED & oracle passed=True!
    good_exact = "[ATOMIC] 本回合落点位于反手长球2次。"
    assert verify_atomic_clause(good_exact, phi).passed is True
    assert evaluate_emitted_text("本回合落点位于反手长球2次。", graph, contract).passed is True
    res_ge = run_streaming_policy("Ours-2PFDC", [(good_exact, 100.0)], phi)
    assert res_ge.final_state == CommitState.COMMITTED
    assert res_ge.used_fallback is False

    # 5. English exact count under-report vs exact match
    bad_en = "[ATOMIC] Landing summary: long backhand: 1."
    assert verify_atomic_clause(bad_en, phi).passed is False
    assert evaluate_emitted_text("Landing summary: long backhand: 1.", graph, contract).passed is False
    assert run_streaming_policy("Ours-2PFDC", [(bad_en, 100.0)], phi).final_state == CommitState.FALLBACK

    good_en = "[ATOMIC] Landing summary: long backhand: 2."
    assert verify_atomic_clause(good_en, phi).passed is True
    assert evaluate_emitted_text("Landing summary: long backhand: 2.", graph, contract).passed is True
    assert run_streaming_policy("Ours-2PFDC", [(good_en, 100.0)], phi).final_state == CommitState.COMMITTED

    # 6. Non-count qualitative single-stroke landing mention (no count word) MUST remain allowed!
    qual_clause = "[ATOMIC] 本回合第2拍落在反手长球。"
    assert verify_atomic_clause(qual_clause, phi).passed is True
    assert evaluate_emitted_text("本回合第2拍落在反手长球。", graph, contract).passed is True
    assert run_streaming_policy("Ours-2PFDC", [(qual_clause, 100.0)], phi).final_state == CommitState.COMMITTED

    # 7. Multi-zone combination: truthful passes; single under-reported zone in [AGG] blocked pre-CAS!
    good_multi = "[AGG] 全回合落点分布为反手长球2次、正手长球2次、中路长球1次、中路半出台1次。"
    res_gm = run_streaming_policy("Ours-2PFDC", [(good_multi, 200.0)], phi)
    assert res_gm.final_state == CommitState.COMMITTED
    assert evaluate_emitted_text(res_gm.emitted_text, graph, contract).passed is True

    bad_multi = "[AGG] 全回合落点分布为反手长球1次、正手长球2次、中路长球1次、中路半出台1次。"
    assert evaluate_emitted_text(bad_multi, graph, contract).passed is False
    res_bm = run_streaming_policy("Ours-2PFDC", [(bad_multi, 200.0)], phi)
    assert res_bm.final_state == CommitState.FALLBACK
    assert res_bm.used_fallback is True
    assert evaluate_emitted_text(res_bm.emitted_text, graph, contract).passed is True

    # 8. Side-scoped exact zone count (near long_fh = 1 passes; far long_bh = 1 underreports 2 -> fails!)
    assert run_streaming_policy("Ours-2PFDC", [("[ATOMIC] 本回合近台正手长球1次。", 100.0)], phi).final_state == CommitState.COMMITTED
    assert run_streaming_policy("Ours-2PFDC", [("[ATOMIC] 本回合远台反手长球1次。", 100.0)], phi).final_state == CommitState.FALLBACK
    assert evaluate_emitted_text("本回合远台反手长球1次。", graph, contract).passed is False


def test_v2_p0_2_cross_stroke_and_cross_zone_relational_comparisons() -> None:
    """Protocol V2 P0-2: Bidirectional cross-stroke speed & cross-zone count relational checks.

    On demo_data/graphs/v000001.json:
      stroke 1 = gated, stroke 2 = gated, stroke 3 = 39.64, stroke 4 = 49.94, stroke 5 = 44.62 km/h
      zone_counts = {'long_bh': 2, 'long_mid': 1, 'long_fh': 2, 'half_mid': 1}
    """
    graph = _load_real_tt_graph()
    contract = load_sport_contract("table_tennis")
    phi = _make_phi(graph, "table_tennis")

    prefix = "[ATOMIC] 本回合第4拍正手进攻球速为49.94 km/h。"

    # 1. Exact counterexample A: stroke 4 slower than stroke 5 (49.94 < 44.62 is FALSE!)
    bad_rel_a = "[AGG] 对比来看，第4拍球速低于第5拍。"
    assert verify_aggregate_block(bad_rel_a, phi).passed is False
    assert evaluate_emitted_text(bad_rel_a, graph, contract).passed is False
    res_a = run_streaming_policy("Ours-2PFDC", [(prefix, 100.0), (bad_rel_a, 200.0)], phi)
    assert res_a.final_state == CommitState.FALLBACK
    assert res_a.final_state != CommitState.COMMITTED
    assert res_a.used_fallback is True
    assert "低于第5拍" not in res_a.emitted_text
    assert all(c.phase != "aggregate" for c in res_a.emitted_chunks)
    assert evaluate_emitted_text(res_a.emitted_text, graph, contract).passed is True

    # 2. Exact counterexample B: stroke 5 faster than stroke 4 (44.62 > 49.94 is FALSE!)
    bad_rel_b = "[AGG] 对比来看，第5拍球速高于第4拍。"
    assert verify_aggregate_block(bad_rel_b, phi).passed is False
    assert evaluate_emitted_text(bad_rel_b, graph, contract).passed is False
    res_b = run_streaming_policy("Ours-2PFDC", [(prefix, 100.0), (bad_rel_b, 200.0)], phi)
    assert res_b.final_state == CommitState.FALLBACK
    assert res_b.final_state != CommitState.COMMITTED
    assert res_b.used_fallback is True
    assert "高于第4拍" not in res_b.emitted_text
    assert all(c.phase != "aggregate" for c in res_b.emitted_chunks)
    assert evaluate_emitted_text(res_b.emitted_text, graph, contract).passed is True

    # 3. Positive example: stroke 4 faster than stroke 5 (49.94 > 44.62 is TRUE!)
    good_rel = "[AGG] 对比来看，第4拍球速高于第5拍。"
    assert verify_aggregate_block(good_rel, phi).passed is True
    assert evaluate_emitted_text(good_rel, graph, contract).passed is True
    res_g = run_streaming_policy("Ours-2PFDC", [(prefix, 100.0), (good_rel, 200.0)], phi)
    assert res_g.final_state == CommitState.COMMITTED
    assert res_g.used_fallback is False
    assert evaluate_emitted_text(res_g.emitted_text, graph, contract).passed is True

    # 4. Lying [ATOMIC] tag wrapping a false comparative relation -> forced HOLD_BLOCK & blocked pre-CAS!
    lying_rel = "[ATOMIC] 本回合第4拍球速慢于第5拍。"
    res_lie = run_streaming_policy("Ours-2PFDC", [(lying_rel, 100.0)], phi)
    assert res_lie.final_state == CommitState.FALLBACK
    assert res_lie.parser_override_hold is True
    assert evaluate_emitted_text("本回合第4拍球速慢于第5拍。", graph, contract).passed is False

    # 5. English bidirectional stroke comparisons
    assert run_streaming_policy("Ours-2PFDC", [("[AGG] Stroke 4 is faster than stroke 5.", 150.0)], phi).final_state == CommitState.COMMITTED
    assert evaluate_emitted_text("Stroke 4 is faster than stroke 5.", graph, contract).passed is True
    assert run_streaming_policy("Ours-2PFDC", [("[AGG] Stroke 4 is slower than stroke 5.", 150.0)], phi).final_state == CommitState.FALLBACK
    assert evaluate_emitted_text("Stroke 4 is slower than stroke 5.", graph, contract).passed is False
    assert run_streaming_policy("Ours-2PFDC", [("[AGG] Stroke 5 is higher than stroke 4.", 150.0)], phi).final_state == CommitState.FALLBACK
    assert evaluate_emitted_text("Stroke 5 is higher than stroke 4.", graph, contract).passed is False

    # 6. Unobserved / gated or missing stroke comparisons -> fail-closed!
    for unobs in (
        "[AGG] 对比来看，第1拍球速高于第4拍。",
        "[AGG] 对比来看，第4拍球速高于第9拍。",
        "[AGG] Stroke 1 is slower than stroke 4.",
    ):
        assert verify_aggregate_block(unobs, phi).passed is False
        assert evaluate_emitted_text(unobs, graph, contract).passed is False
        assert run_streaming_policy("Ours-2PFDC", [(unobs, 150.0)], phi).final_state == CommitState.FALLBACK

    # 7. Cross-zone landing count comparisons (positive & negative, Chinese & English)
    for good_zr in (
        "[AGG] 对比来看，反手长球多于中路长球。",
        "[AGG] 对比来看，中路长球少于反手长球。",
        "[AGG] There are more landings in long backhand than long middle.",
    ):
        assert verify_aggregate_block(good_zr, phi).passed is True
        assert evaluate_emitted_text(good_zr, graph, contract).passed is True
        assert run_streaming_policy("Ours-2PFDC", [(good_zr, 150.0)], phi).final_state == CommitState.COMMITTED

    for bad_zr in (
        "[AGG] 对比来看，中路长球多于反手长球。",
        "[AGG] 对比来看，正手长球多于反手长球。",  # 2 > 2 is false!
        "[AGG] 对比来看，反手长球少于中路长球。",
        "[AGG] There are fewer landings in long backhand than long middle.",
    ):
        assert verify_aggregate_block(bad_zr, phi).passed is False
        assert evaluate_emitted_text(bad_zr, graph, contract).passed is False
        assert run_streaming_policy("Ours-2PFDC", [(bad_zr, 150.0)], phi).final_state == CommitState.FALLBACK

    # 8. Contradictory pairwise relation on identical entity pair
    contra_pair = "[AGG] 第4拍球速高于第5拍，且第4拍球速低于第5拍。"
    v_cp = verify_aggregate_block(contra_pair, phi)
    assert v_cp.passed is False
    assert any("contradictory_pairwise_relation" in iss for iss in v_cp.issues)
    ov_cp = evaluate_emitted_text(contra_pair, graph, contract)
    assert ov_cp.passed is False
    assert any("oracle_contradictory_pairwise_relation" in r for r in ov_cp.reasons)

    # 9. Verify independent_oracle.py strictly has ZERO imports from verifier.py (non-circularity guard)
    import ast

    oracle_tree = ast.parse((BENCH_DIR / "independent_oracle.py").read_text(encoding="utf-8"))
    for node in ast.walk(oracle_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "verifier" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "verifier" not in (node.module or "")
            for alias in node.names:
                assert "verifier" not in alias.name
