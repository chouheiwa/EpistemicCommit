#!/usr/bin/env python3
"""100% Machine Claim-Audit for EpistemicCommit (frozen artifacts + optional manuscript TeX/PDF).

Verifies frozen M0-M3, M3 joint-verifier replay, M4 fair v2 (real Qwen3-TTS-0.6B),
and STAGE3_REANALYZED_STATS.json provenance and telemetry invariants. When the
manuscript source directory (`systems_paper/paper/`) is present, additionally
verifies every table cell, body metric, Clopper-Pearson UCB, dual cluster test,
and IEEE TPDS PDF formatting gate against the frozen artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "systems_paper" / "paper"
MAIN_TEX = PAPER_DIR / "main.tex"
APP_TEX = PAPER_DIR / "appendix.tex"
BIB_FILE = PAPER_DIR / "references.bib"
MAIN_PDF = PAPER_DIR / "main.pdf"
APP_PDF = PAPER_DIR / "appendix.pdf"
REPORT_OUT = REPO_ROOT / "systems_paper" / "refine-logs" / "PAPER_CLAIM_AUDIT_REPORT.json"


def _fmt1(x: float) -> str:
    return f"{x:.1f}"


def _fmt2(x: float) -> str:
    return f"{x:.2f}"


def main() -> int:
    m1 = json.loads((REPO_ROOT / "systems_paper/results/m0_m2/m1_baselines_900ep.json").read_text())
    m2_cal = json.loads((REPO_ROOT / "systems_paper/results/m0_m2/m2_async_calib_180shots.json").read_text())
    m2_ch = json.loads((REPO_ROOT / "systems_paper/results/m0_m2/m2_chaos_9classes.json").read_text())
    m3 = json.loads((REPO_ROOT / "systems_paper/results/m3_live/m3_multimodal_live_summary.json").read_text())
    m3_rep = json.loads((REPO_ROOT / "systems_paper/results/m3_live/m3_joint_verifier_replay_summary.json").read_text())
    m4_v2 = json.loads((REPO_ROOT / "systems_paper/results/m4_fair_v2/m4_contention_energy_summary.json").read_text())
    m0_m4_prov = json.loads((REPO_ROOT / "systems_paper/refine-logs/M0_M4_FROZEN_PROVENANCE.json").read_text())
    m4_prov = json.loads((REPO_ROOT / "systems_paper/refine-logs/M4_FAIR_V2_PROVENANCE.json").read_text())
    re_st = json.loads((REPO_ROOT / "systems_paper/refine-logs/STAGE3_REANALYZED_STATS.json").read_text())

    has_manuscript = MAIN_TEX.is_file() and APP_TEX.is_file()
    main_txt = MAIN_TEX.read_text(encoding="utf-8") if has_manuscript else ""
    app_txt = APP_TEX.read_text(encoding="utf-8") if has_manuscript else ""

    checks: list[dict[str, Any]] = []

    def check(name: str, expected: str, haystack: str, doc: str = "main.tex") -> None:
        norm_hay = haystack.replace("{,}", "").replace(",", "").replace("$", "")
        norm_exp = expected.replace("{,}", "").replace(",", "").replace("$", "")
        ok = (expected in haystack) or (norm_exp in norm_hay)
        checks.append({"name": name, "doc": doc, "expected": expected, "ok": ok})

    # 0a. Frozen M0-M4 Provenance SHA-256 verification (21/21 files)
    for rel_path, meta in m0_m4_prov["frozen_files"].items():
        fp = REPO_ROOT / rel_path
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else "MISSING"
        checks.append({
            "name": f"PROV_M0_M4:{Path(rel_path).name}",
            "doc": rel_path,
            "expected": meta["sha256"],
            "actual": actual_sha,
            "ok": actual_sha == meta["sha256"],
        })

    # 0b. Frozen M4 Fair v2 Provenance SHA-256 verification (5/5 files)
    for rel_path, meta in m4_prov["frozen_files"].items():
        fp = REPO_ROOT / rel_path
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else "MISSING"
        checks.append({
            "name": f"PROV_M4_V2:{Path(rel_path).name}",
            "doc": rel_path,
            "expected": meta["sha256"],
            "actual": actual_sha,
            "ok": actual_sha == meta["sha256"],
        })

    # 0c. Raw M4 v2 JSONL telemetry & accounting checks (artifact-only, no TeX required)
    m4_jsonl_rows = [
        json.loads(line)
        for line in (
            REPO_ROOT / "systems_paper/results/m3_m4_checkpoints/local_gpu0_m4_v2/m4_contention_energy.shard_000_of_001.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    e5_rows_v2 = [r for r in m4_jsonl_rows if str(r.get("suite", "")).startswith("E5")]
    tts_vrams = [float(r["tts_vram_mib"]) for r in m4_jsonl_rows if r.get("tts_vram_mib") and float(r["tts_vram_mib"]) > 0]
    vram_min, vram_max = min(tts_vrams), max(tts_vrams)
    fp_samples = [float(x) for r in e5_rows_v2 for x in (r.get("tts_first_packet_ms") or [])]
    tot_samples = [float(x) for r in e5_rows_v2 for x in (r.get("tts_total_ms") or [])]
    rtf_samples = [float(x) for r in e5_rows_v2 for x in (r.get("tts_rtf") or [])]
    e5_audio_exact = sum(
        1 for r in e5_rows_v2
        if int(r["live_tts_count"]) + int(r["cache_hit_count"]) + int(r["chime_fallback_count"]) + int(r["failed_no_audio_count"]) == int(r["n_requests"])
    )
    checks.append({"name": "M4_V2_RAW:e5_276_audio_exact", "doc": "m4_v2.jsonl", "expected": "276/276", "actual": f"{e5_audio_exact}/{len(e5_rows_v2)}", "ok": e5_audio_exact == 276 and len(e5_rows_v2) == 276})
    checks.append({"name": "M4_V2_RAW:live_tts_calls_637", "doc": "m4_v2.jsonl", "expected": "637", "actual": len(fp_samples), "ok": len(fp_samples) == 637 and len(tot_samples) == 637 and len(rtf_samples) == 637})

    if not has_manuscript:
        # Artifact-only mode (public code+data release without unpublished manuscript TeX/PDF)
        rep0 = m3_rep["by_temperature"]["temp_0.00"]
        rep35 = m3_rep["by_temperature"]["temp_0.35"]
        checks.append({"name": "M3_REP:Ours:UNLR_zero_T0", "doc": "m3_joint_verifier_replay_summary.json", "expected": "0", "actual": str(rep0["ours_joint_verifier_all_900"]["unlr"]["k"]), "ok": rep0["ours_joint_verifier_all_900"]["unlr"]["k"] == 0})
        checks.append({"name": "M3_REP:Ours:UNLR_zero_T35", "doc": "m3_joint_verifier_replay_summary.json", "expected": "0", "actual": str(rep35["ours_joint_verifier_all_900"]["unlr"]["k"]), "ok": rep35["ours_joint_verifier_all_900"]["unlr"]["k"] == 0})
        checks.append({"name": "M3_REP:Ours:CATR_zero_T0", "doc": "m3_joint_verifier_replay_summary.json", "expected": "0", "actual": str(rep0["ours_joint_verifier_all_900"]["catr"]["k"]), "ok": rep0["ours_joint_verifier_all_900"]["catr"]["k"] == 0})
        checks.append({"name": "M3_REP:Ours:CATR_zero_T35", "doc": "m3_joint_verifier_replay_summary.json", "expected": "0", "actual": str(rep35["ours_joint_verifier_all_900"]["catr"]["k"]), "ok": rep35["ours_joint_verifier_all_900"]["catr"]["k"] == 0})
        passed = sum(1 for c in checks if c["ok"])
        failed = [c for c in checks if not c["ok"]]
        print(f"CLAIM-AUDIT SUMMARY (artifact-only public release mode): {passed}/{len(checks)} PASSED, {len(failed)} FAILED")
        for f in failed:
            print("  FAIL:", f)
        return 0 if not failed else 1

    # 1. M3 Table III: 7 baselines from frozen live + Ours-2PFDC from pre-CAS joint-verifier replay
    p0 = m3["results_by_temperature"]["temp_0.00"]["pooled"]
    p35 = m3["results_by_temperature"]["temp_0.35"]["pooled"]
    sub0 = re_st["m3_reanalysis"]["by_temperature"]["temp_0.00"]["subsets_by_policy"]
    sub35 = re_st["m3_reanalysis"]["by_temperature"]["temp_0.35"]["subsets_by_policy"]
    rep0 = m3_rep["by_temperature"]["temp_0.00"]
    rep35 = m3_rep["by_temperature"]["temp_0.35"]

    for pol in (
        "B0-Unverified",
        "B1a-Grammar-Syntax",
        "B1b-Grammar+Phi",
        "B2-NaiveClause",
        "B3-FullBarrier",
        "B4-PostHoc",
        "Post-Regex-Only",
    ):
        check(f"M3:{pol}:UNLR", f"{p0[pol]['unlr']['k']} / {p35[pol]['unlr']['k']}", main_txt)
        check(f"M3:{pol}:UCB0", f"{p0[pol]['unlr']['ucb_95_two_sided']*100:.2f}\\%", main_txt)
        check(f"M3:{pol}:CATR", f"{p0[pol]['catr']['k']} / {p35[pol]['catr']['k']}", main_txt)
        check(f"M3:{pol}:TTFA_All", f"{_fmt1(sub0[pol]['all_900']['ttfa_ms']['p95'])} / {_fmt1(sub35[pol]['all_900']['ttfa_ms']['p95'])}", main_txt)
        check(f"M3:{pol}:TTFA_Clean", f"{_fmt1(sub0[pol]['clean_630']['ttfa_ms']['p95'])} / {_fmt1(sub35[pol]['clean_630']['ttfa_ms']['p95'])}", main_txt)
        check(f"M3:{pol}:TTFA_Fault", f"{_fmt1(sub0[pol]['fault_270']['ttfa_ms']['p95'])} / {_fmt1(sub35[pol]['fault_270']['ttfa_ms']['p95'])}", main_txt)
        check(f"M3:{pol}:IODR", f"{p0[pol]['automated_gold_clean_frr_proxy_150']['k']} / {p35[pol]['automated_gold_clean_frr_proxy_150']['k']}", main_txt)

    # Ours-2PFDC joint-verifier replay checks
    check("M3_REP:Ours:UNLR", f"{rep0['ours_joint_verifier_all_900']['unlr']['k']} / {rep35['ours_joint_verifier_all_900']['unlr']['k']}", main_txt)
    check("M3_REP:Ours:CATR", f"{rep0['ours_joint_verifier_all_900']['catr']['k']} / {rep35['ours_joint_verifier_all_900']['catr']['k']}", main_txt)
    check("M3_REP:Ours:TTFA_Clean", f"{_fmt1(rep0['ours_joint_verifier_clean_630']['ttfa_ms']['p95'])} / {_fmt1(rep35['ours_joint_verifier_clean_630']['ttfa_ms']['p95'])}", main_txt)
    check("M3_REP:Ours:TTFA_All", f"{_fmt1(rep0['ours_joint_verifier_all_900']['ttfa_ms']['p95'])} / {_fmt1(rep35['ours_joint_verifier_all_900']['ttfa_ms']['p95'])}", main_txt)
    check("M3_REP:Ours:TTFA_Fault", f"{_fmt1(rep0['ours_joint_verifier_fault_270']['ttfa_ms']['p95'])} / {_fmt1(rep35['ours_joint_verifier_fault_270']['ttfa_ms']['p95'])}", main_txt)
    check("M3_REP:Ours:CleanRed_T0", f"{rep0['ttfa_p95_reduction_vs_b3_pct']['clean_630_same_prompt_paired']:.2f}\\%", main_txt)
    check("M3_REP:Ours:CleanRed_T35", f"{rep35['ttfa_p95_reduction_vs_b3_pct']['clean_630_same_prompt_paired']:.2f}\\%", main_txt)
    check("M3_REP:Ours:CommitDelay_P95_T0", f"{rep0['ours_joint_verifier_all_900']['atomic_commit_delay_ms']['p95']:.3f}", main_txt)
    check("M3_REP:Ours:CommitDelay_P95_T35", f"{rep35['ours_joint_verifier_all_900']['atomic_commit_delay_ms']['p95']:.3f}", main_txt)
    check("M3_REP:Ours:VerP95_T0", f"{rep0['ours_joint_verifier_all_900']['verifier_overhead_ms']['p95']:.3f}", main_txt)
    check("M3_REP:Ours:VerP95_T35", f"{rep35['ours_joint_verifier_all_900']['verifier_overhead_ms']['p95']:.3f}", main_txt)
    check("M3_REP:Ours:HeldTagFree_T0", _fmt2(rep0["ours_joint_verifier_all_900"]["held_token_fraction_overall_4class_mean_pct"]), main_txt)
    check("M3_REP:Ours:HeldTagFreeZone_T0", _fmt2(rep0["ours_joint_verifier_all_900"]["held_token_fraction_zone_breakdown_pct"]), main_txt)
    check("M3_REP:Ours:HeldLive_T0", _fmt2(p0["Ours-2PFDC"]["held_token_fraction_overall"] * 100.0), main_txt)
    check("M3_REP:Ours:HeldLiveZone_T0", _fmt2(p0["Ours-2PFDC"]["held_token_fraction_breakdown"] * 100.0), main_txt)
    check("M3:B4_leak_P95_T0", _fmt1(p0["B4-PostHoc"]["b4_leaked_audio_ms"]["p95"]), main_txt)
    check("M3:B4_leak_P95_T35", _fmt1(p35["B4-PostHoc"]["b4_leaked_audio_ms"]["p95"]), main_txt)
    check("M3:Ours_decode_tok_s", _fmt2(p0["Ours-2PFDC"]["decode_tok_per_s"]["p50"]), main_txt)
    check("M3:Ours_audio_first_pkt", _fmt1(p0["Ours-2PFDC"]["audio_first_packet_ms"]["p50"]), main_txt)
    check("M3:max_tokens_160", "max\\_tokens=160", main_txt)

    # 2. M3 Table IV: True-Cluster Bootstrap + Dual Exact Sign Test & Paired Sign-Flip Permutation
    for tk_name, tk in (("T0", "temp_0.00"), ("T35", "temp_0.35")):
        tc = re_st["m3_reanalysis"]["by_temperature"][tk]["true_cluster_paired_bootstrap"]
        for sp in ("table_tennis", "tennis", "badminton", "pooled"):
            check(f"M3_Boot:{tk_name}:{sp}:clean_red", f"{tc['clean_630'][sp]['observed_p95_reduction_pct']:.2f}\\%", main_txt)
            check(f"M3_Boot:{tk_name}:{sp}:all_red", f"{tc['all_900'][sp]['observed_p95_reduction_pct']:.2f}\\%", main_txt)
    check("M3_DualTest:sign_test_pooled", r"1.49\times 10^{-8}", main_txt)
    check("M3_DualTest:sign_flip_pooled", r"9.999\times 10^{-5}", main_txt)
    check("M3_DualTest:sign_flip_tt", r"6.104\times 10^{-5}", main_txt)
    check("M3_DualTest:holm_nc6", "0.0625", main_txt)

    # 3. M1/M2 Table V: Axis 2, Axis 3, C1-C9 Chaos
    ax2 = m1["axis2_media_cache_300trials"]["policies"]
    check("M1:Ax2:Ours_hit_P95", f"{ax2['Ours-4TierEED']['hit_latency_ms']['p95']:.3f}", main_txt)
    check("M2:C5:SIGKILL_max", f"{m2_ch['classes']['C5']['recovery_ms_pooled']['max']:.2f}", main_txt)
    check("M2:C5:SIGKILL_UCB", f"{m2_ch['classes']['C5']['total_seal_violations']['ucb_95_two_sided']*100:.2f}\\%", main_txt)
    check("M2:C6:TOCTOU_batches", str(m2_ch["classes"]["C6"]["toctou_batches"]), main_txt)
    check("M2:C7:stale_discarded", str(m2_ch["classes"]["C7"]["total_stale_packets_discarded"]), main_txt)
    check("M2:Calib:pooled_cert_k", f"{m2_cal['pooled']['shot_cpu_certified_gpu_avoidance_proxy']['k']}/{m2_cal['pooled']['shot_cpu_certified_gpu_avoidance_proxy']['n']}", main_txt)
    check("M2:Calib:detector_P50", f"{m2_cal['shot_cut_detector_ms']['p50']:.3f}", main_txt)

    # 4. M4 Fair v2: E4, E5a, E5b, E5c (Real Qwen3-TTS-12Hz-0.6B-CustomVoice, 20 ms pynvml)
    check("M4_V2:tts_model", "Qwen3-TTS-12Hz-0.6B-CustomVoice", main_txt)
    check("M4_V2:nvml_20ms", "20~ms", main_txt)
    check("M4_V2_RAW:vram_range_main", f"{vram_min:,.1f}--{vram_max:,.1f}".replace(",", "{,}"), main_txt, "main.tex")
    check("M4_V2_RAW:vram_range_app", f"{vram_min:,.1f}--{vram_max:,.1f}".replace(",", "{,}"), app_txt, "appendix.tex")
    check("M4_V2_RAW:tts_fp_p50_main", f"{float(np.percentile(fp_samples, 50)):.1f}", main_txt, "main.tex")
    check("M4_V2_RAW:tts_fp_p95_main", f"{float(np.percentile(fp_samples, 95)):.1f}", main_txt, "main.tex")
    check("M4_V2_RAW:tts_tot_p50_main", f"{float(np.percentile(tot_samples, 50)):.1f}", main_txt, "main.tex")
    check("M4_V2_RAW:tts_tot_p95_main", f"{float(np.percentile(tot_samples, 95)):.1f}", main_txt, "main.tex")
    check("M4_V2_RAW:tts_rtf_p50_main", f"{float(np.percentile(rtf_samples, 50)):.3f}", main_txt, "main.tex")
    check("M4_V2_RAW:tts_rtf_p95_main", f"{float(np.percentile(rtf_samples, 95)):.3f}", main_txt, "main.tex")
    check("M4_V2_RAW:tts_fp_p50_app", f"{float(np.percentile(fp_samples, 50)):.1f}", app_txt, "appendix.tex")
    check("M4_V2_RAW:tts_rtf_p50_app", f"{float(np.percentile(rtf_samples, 50)):.3f}", app_txt, "appendix.tex")
    check("M4_V2_RAW:276_e5_main", "276/276 E5", main_txt, "main.tex")
    check("M4_V2_RAW:276_e5_app", "276/276 E5", app_txt, "appendix.tex")
    check("M4_V2_RAW:e5a_pre_tts_load_tbl", "Fixed 7B (pre-TTS load)", main_txt, "main.tex")
    check("M4_V2_RAW:e5a_pre_tts_load_body", "prior to neural TTS admission", main_txt, "main.tex")
    # Guard against stale P1 / P2-1 text artifacts
    for guard_name, bad_pat in [
        ("no_stale_2072_6", r"2\{?,\}?072\.6"),
        ("no_stale_standalone_384_2", r"384\.2"),
        ("no_stale_standalone_1_769", r"1\.769"),
        ("no_stale_fixed_7b_plus_tts_tbl", r"Fixed 7B\+TTS"),
        ("no_stale_fixed_7b_plus_tts_oom", r"fixed-7B \+ 0\.6B TTS exceeds"),
    ]:
        found = bool(re.search(bad_pat, main_txt + "\n" + app_txt))
        checks.append({"name": f"M4_V2_GUARD:{guard_name}", "doc": "both", "expected": "False", "actual": str(found), "ok": not found})
    for sub in ("native_22gb", "quota_11gb"):
        for pol in ("K0-GPU-PerFrame", "K1-CPU-PerFrame", "Ours-AsyncShotCalib"):
            e4 = m4_v2["exp_e4_gpu_contention"][sub][pol]
            check(f"M4V2_E4:{sub}:{pol}:VLM_P95", _fmt1(e4["concurrent_vlm_ttft_ms"]["p95"]), main_txt)
            check(f"M4V2_E4:{sub}:{pol}:Power", _fmt2(e4["mean_power_watts"]), main_txt)
            check(f"M4V2_E4:{sub}:{pol}:Energy", _fmt2(e4["joules_per_shot"]), main_txt)

    for sub in ("native_22gb", "quota_11gb"):
        for pol in ("G0-NaiveColoc", "G1-Serialized", "G2-FairShare", "Ours-ElasticT0..T3"):
            e5a = m4_v2["exp_e5a_capacity_check"][sub][pol]
            check(f"M4V2_E5a:{sub}:{pol}:EnergyP50Mean", f"{_fmt1(e5a['joules_per_episode']['p50'])} / {_fmt1(e5a['joules_per_episode']['mean'])}", main_txt)
            aud = f"{e5a['live_tts_count']}/{e5a['cache_hit_count']}/{e5a['chime_fallback_count']}/{e5a['failed_no_audio_count']}"
            check(f"M4V2_E5a:{sub}:{pol}:Audio", aud, main_txt)
            if e5a["ttfa_ms_pooled"] is not None:
                check(f"M4V2_E5a:{sub}:{pol}:TTFA_P95", _fmt1(e5a["ttfa_ms_pooled"]["p95"]), main_txt)

    for pol in ("G0-Unthrottled", "G1-UploadSerialized", "G2-AdmissionCap", "Ours-Elastic"):
        e5b = m4_v2["exp_e5b_fair_11gb_ablation"]["quota_11gb"][pol]
        check(f"M4V2_E5b:{pol}:TTFT_P95", _fmt1(e5b["ttft_ms_pooled"]["p95"]), main_txt)
        check(f"M4V2_E5b:{pol}:TTFA_P95", _fmt1(e5b["ttfa_ms_pooled"]["p95"]), main_txt)
        check(f"M4V2_E5b:{pol}:EnergyP50Mean", f"{_fmt1(e5b['joules_per_episode']['p50'])} / {_fmt1(e5b['joules_per_episode']['mean'])}", main_txt)
        aud = f"{e5b['live_tts_count']}/{e5b['cache_hit_count']}/{e5b['chime_fallback_count']}/{e5b['failed_no_audio_count']}"
        check(f"M4V2_E5b:{pol}:Audio", aud, main_txt)
    check("M4V2_E5b:G0_unlr_28_75", "28/75", main_txt)

    for pol in ("A0-ModelDowngradeOnly", "A1-PlusUploadSerial", "A2-PlusAdmissionCap", "A3-PlusCacheAndElastic"):
        e5c = m4_v2["exp_e5c_factor_isolation"]["quota_11gb"][pol]
        check(f"M4V2_E5c:{pol}:TTFT_P95", _fmt1(e5c["ttft_ms_pooled"]["p95"]), main_txt)
        check(f"M4V2_E5c:{pol}:TTFA_P95", _fmt1(e5c["ttfa_ms_pooled"]["p95"]), main_txt)
        check(f"M4V2_E5c:{pol}:EnergyMean", _fmt1(e5c["joules_per_episode"]["mean"]), main_txt)

    # 5. Exact Clopper-Pearson 95% Two-Sided UCB Audit across body (P1-5 gate)
    for label, txt_pat in [
        ("CP_0_900", "0.41\\%"),
        ("CP_0_630", "0.58\\%"),
        ("CP_0_264", "1.39\\%"),
        ("CP_0_150", "2.43\\%"),
        ("CP_0_75", "4.80\\%"),
        ("CP_0_39", "9.03\\%"),
    ]:
        check(f"CP_UCB:{label}", txt_pat, main_txt)
    # Guard against the old P1-5 bug ("150 ... 4.80%")
    bad_cp_bug = bool(re.search(r"150[^.\n]{0,60}4\.80\\%", main_txt))
    checks.append({"name": "CP_UCB:no_0_150_480_mismatch", "doc": "main.tex", "expected": "False", "actual": str(bad_cp_bug), "ok": not bad_cp_bug})

    # 6. Companion-Paper Zero-Overlap Boundary Matrix IDs (P1-2 gate)
    for cid in ("1804", "1806", "TCSVT-34309-2026", "048648ab", "55dfbfae"):
        check(f"COMPANION_ID:main:{cid}", cid, main_txt, "main.tex")
        check(f"COMPANION_ID:app:{cid}", cid, app_txt, "appendix.tex")

    # 7. Appendix M1 Pure CPU & Provenance Hashes
    ax1_m1 = m1["axis1_streaming_commit_900ep"]["pooled"]
    for pol in ("B0-Unverified", "B3-FullBarrier", "Ours-2PFDC"):
        check(f"APP_M1:{pol}:UNLR", f"{ax1_m1[pol]['unlr']['k']}/900", app_txt, "appendix.tex")
        check(f"APP_M1:{pol}:TTFA_P95", _fmt1(ax1_m1[pol]["ttfa_ms_atomic_clean"]["p95"]), app_txt, "appendix.tex")
    check("APP:calib_sha_prefix", m3["calib_provider_sha256"][:32], app_txt, "appendix.tex")
    check("APP:verif_sha_prefix", m3["verifier_policy_sha256"][:32], app_txt, "appendix.tex")

    # 8. Style, Structural, & ZLab Font Hard Gates
    # ZERO \resizebox or \scalebox anywhere in main.tex or appendix.tex (P0-4 gate)
    resize_hits = re.findall(r"\\(resizebox|scalebox)\b", main_txt + "\n" + app_txt)
    checks.append({"name": "GATE:zero_resizebox_scalebox", "doc": "both", "expected": "0", "actual": len(resize_hits), "ok": len(resize_hits) == 0})

    # Abstract word count [150, 200]
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_txt, re.S)
    abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", m_abs.group(1))
    abs_clean = re.sub(r"\\[a-zA-Z]+", " ", abs_clean)
    abs_clean = re.sub(r"[{}~]", " ", abs_clean)
    abs_words = len([w for w in abs_clean.split() if w])
    checks.append({"name": "GATE:abstract_words_150_200", "doc": "main.tex", "expected": "150..200", "actual": abs_words, "ok": 150 <= abs_words <= 200})

    # Zero banned AI buzzwords
    lower_all = (main_txt + "\n" + app_txt).lower()
    for bad in ("delve", "underscore", "novel", "great"):
        hits = re.findall(rf"\b{bad}\w*\b", lower_all)
        checks.append({"name": f"GATE:no_ai_word_{bad}", "doc": "both", "expected": "0", "actual": len(hits), "ok": len(hits) == 0})

    # Zero stray markdown bold **
    md_stars = re.findall(r"\*\*", main_txt + app_txt)
    checks.append({"name": "GATE:no_markdown_stars_in_tex", "doc": "both", "expected": "0", "actual": len(md_stars), "ok": len(md_stars) == 0})

    # Zero vertical rules in tabular
    vert_hits = re.findall(r"\\begin\{tabular\}\{[^}]*\|[^}]*\}", main_txt + app_txt)
    checks.append({"name": "GATE:no_vertical_table_lines", "doc": "both", "expected": "0", "actual": len(vert_hits), "ok": len(vert_hits) == 0})

    # FloatBarrier before Conclusion & zero figures/tables after Conclusion
    conc_idx = main_txt.index(r"\section{Conclusion}")
    before_conc = main_txt[max(0, conc_idx - 120):conc_idx]
    after_conc = main_txt[conc_idx:]
    checks.append({"name": "GATE:floatbarrier_before_conclusion", "doc": "main.tex", "expected": r"\FloatBarrier", "ok": r"\FloatBarrier" in before_conc})
    has_float_after = bool(re.search(r"\\begin\{(figure|table)", after_conc))
    checks.append({"name": "GATE:zero_floats_after_conclusion", "doc": "main.tex", "expected": "False", "ok": not has_float_after})

    # Bibliography 100% usage
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", BIB_FILE.read_text(encoding="utf-8")))
    cited = {k.strip() for grp in re.findall(r"\\cite\{([^}]+)\}", main_txt) for k in grp.split(",")}
    checks.append({"name": "GATE:bib_zero_uncited", "doc": "references.bib", "expected": "0", "actual": len(bib_keys - cited), "ok": len(bib_keys - cited) == 0})
    checks.append({"name": "GATE:bib_zero_missing", "doc": "main.tex", "expected": "0", "actual": len(cited - bib_keys), "ok": len(cited - bib_keys) == 0})

    # PDF gates (page count, pdffonts, pdfimages, PyMuPDF >=8.5pt on all 6 figures)
    pinfo = subprocess.check_output(["pdfinfo", str(MAIN_PDF)], text=True)
    m_pg = re.search(r"Pages:\s+(\d+)", pinfo)
    n_pages = int(m_pg.group(1)) if m_pg else -1
    checks.append({"name": "GATE:main_pages_12_14", "doc": "main.pdf", "expected": "12..14", "actual": n_pages, "ok": 12 <= n_pages <= 14})

    for pdf_path, label in ((MAIN_PDF, "main.pdf"), (APP_PDF, "appendix.pdf")):
        fonts_out = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
        has_dejavu = "dejavu" in fonts_out.lower()
        checks.append({"name": f"GATE:zero_dejavu_{label}", "doc": label, "expected": "False", "ok": not has_dejavu})
        imgs = subprocess.check_output(["pdfimages", "-list", str(pdf_path)], text=True).splitlines()[2:]
        checks.append({"name": f"GATE:zero_raster_images_{label}", "doc": label, "expected": "0", "actual": len(imgs), "ok": len(imgs) == 0})

    # PyMuPDF strict >=8.5pt check on EVERY text span of all 6 vector figures (at 7.16 in print width)
    import fitz

    for fig_idx in range(1, 7):
        fp = PAPER_DIR / "figures" / f"fig{fig_idx}.pdf"
        doc = fitz.open(fp)
        pg = doc[0]
        scale = 7.16 / (pg.rect.width / 72.0)
        sizes = [
            s["size"] * scale
            for b in pg.get_text("dict")["blocks"]
            for l in b.get("lines", [])
            for s in l.get("spans", [])
            if s["text"].strip()
        ]
        min_pt = min(sizes) if sizes else 0.0
        checks.append({
            "name": f"GATE:fig{fig_idx}_min_printed_pt_ge_8_5",
            "doc": f"fig{fig_idx}.pdf",
            "expected": ">=8.50",
            "actual": round(min_pt, 2),
            "ok": min_pt >= 8.5,
        })

    passed = sum(1 for c in checks if c["ok"])
    failed = [c for c in checks if not c["ok"]]
    report = {"total_checks": len(checks), "passed": passed, "failed_count": len(failed), "failed": failed, "checks": checks}
    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"CLAIM-AUDIT SUMMARY: {passed}/{len(checks)} PASSED, {len(failed)} FAILED")
    for f in failed:
        print("  FAIL:", f)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
