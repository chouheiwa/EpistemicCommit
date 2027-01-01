"""Unit & Integration Tests for M3 & M4 Multi-Hardware Harnesses (100% Pure CPU, Zero GPU).

Covers:
1. `hardware_profiles.yaml` parsing, retired `58571`/`58318` ban enforcement, physical GPU-0
   isolation guard on `local_gpu1_2080ti_22gb`, CPU thread cap `<=4`, and Turing `BF16 -> FP16`
   automatic downgrade (`kaggle_t4x2_30gb`, `local_gpu1_2080ti_22gb`).
2. `AtomicJSONLCheckpointer` per-line SHA-256 `fsync` persistence, torn/corrupt tail auto-healing
   on `--resume`, and multi-shard merging (`shard 0/2 + shard 1/2`).
3. `HeartbeatMonitor` `<=12 min` keepalive clamp, wall-clock cutoff, and `--yield-flag-file`
   graceful preemption.
4. `NVMLPowerEnergySampler` (`MockNVMLBackend`) analytical Trapezoidal Rule Joule integration
   accuracy and forbidden physical GPU-0 refusal (`HardwareIsolationError`).
5. End-to-end pure-CPU `--dry-run` execution of `run_m3_multimodal_live.py` (sharded + resume +
   merge + M1-isomorphic metrics schema + dynamic `Phi(S_EED)` GBNF + `N=150` blind FRR export).
6. End-to-end pure-CPU `--dry-run` execution of `run_m4_contention_energy.py` (`native_22gb` +
   `quota_11gb` + resume + yield-flag preemption + `E4-GPU` + `E5` 0-OOM / 0-leak invariants).
7. Cloud bundle packaging (`package_cloud_bundle.py`, `< 5 MB`, private Kaggle metadata).
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tarfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest

SYS_PAPER_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = SYS_PAPER_DIR / "src"
BENCH_DIR = SYS_PAPER_DIR / "benchmarks"
SCRIPTS_DIR = SYS_PAPER_DIR / "scripts"
for p in (str(SRC_DIR), str(BENCH_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from package_cloud_bundle import build_cloud_bundle
from run_m3_multimodal_live import (
    M3_LIVE_POLICIES,
    build_afdo_multimodal_messages,
    build_dynamic_phi_gbnf_grammar,
    run_m3_benchmark,
)
from run_m4_contention_energy import (
    E5B_FAIR_POLICIES,
    E5C_ABLATION_POLICIES,
    override_profile_physical_gpu,
    run_m4_benchmark,
)
from reanalyze_frozen_stats import compute_cluster_sign_and_flip_tests

from epistemic_commit.eed import compute_eed, compute_graph_sha256, load_sport_contract
from epistemic_commit.elastic_tier import TIER_PROFILES, HardwareTier
from epistemic_commit.hardware_harness import (
    AtomicJSONLCheckpointer,
    GPUSamplePoint,
    HardwareIsolationError,
    HeartbeatMonitor,
    MockNVMLBackend,
    NVMLPowerEnergySampler,
    apply_hardware_isolation,
    integrate_trapezoidal_joules,
    load_hardware_profiles,
    resolve_hardware_profile,
)
from epistemic_commit.verifier import VERIFIER_POLICY_SHA256, SnapshotClosure, strip_unobservable_fields


def test_hardware_profiles_redlines_gpu1_isolation_and_fp16_downgrade() -> None:
    profiles = load_hardware_profiles()
    expected_ids = {
        "colab_a100_40gb",
        "local_gpu1_2080ti_22gb",
        "local_2x2080ti_44gb",
        "colab_l4_24gb",
        "kaggle_t4x2_30gb",
        "cpu_dry_run",
    }
    assert expected_ids.issubset(set(profiles.keys()))

    # 1. Retired 58571 and sealed 58318 MUST be rejected across every profile
    a100 = profiles["colab_a100_40gb"]
    assert a100.bf16_supported is True
    assert a100.effective_torch_dtype == "bfloat16"
    assert a100.resilience["heartbeat_interval_sec"] <= 660
    with pytest.raises(HardwareIsolationError, match="58571"):
        a100.validate_endpoint_url("http://192.0.2.10:58571/v1")
    with pytest.raises(HardwareIsolationError, match="58318"):
        a100.validate_endpoint_url("http://192.0.2.10:58318/health")

    # 2. M4 Primary `local_gpu1_2080ti_22gb`: CUDA_VISIBLE_DEVICES=1, GPU 0 forbidden, <=4 CPU threads, 22GB+11GB submodes
    gpu1 = profiles["local_gpu1_2080ti_22gb"]
    assert gpu1.cuda_visible_devices == "1"
    assert gpu1.nvml_physical_gpu_indices == (1,)
    assert 0 in gpu1.forbidden_physical_gpus
    assert gpu1.max_cpu_threads <= 4
    assert gpu1.vram_per_gpu_mb == 22528
    assert "native_22gb" in gpu1.vram_submodes
    assert "quota_11gb" in gpu1.vram_submodes
    assert gpu1.vram_submodes["quota_11gb"].vram_cap_mb == 11264
    assert gpu1.vram_submodes["quota_11gb"].per_process_memory_fraction == pytest.approx(0.50)

    # Attempting live isolation when caller pre-set CUDA_VISIBLE_DEVICES=0 MUST raise HardwareIsolationError!
    old_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        with pytest.raises(HardwareIsolationError, match="forbidden physical GPU"):
            apply_hardware_isolation(gpu1, dry_run=False, vram_submode="quota_11gb")
    finally:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # Dry-run ALWAYS resets CUDA_VISIBLE_DEVICES=""
    iso_dry = apply_hardware_isolation(gpu1, dry_run=True, vram_submode="quota_11gb")
    assert iso_dry["cuda_visible_devices"] == ""
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert os.environ.get("OMP_NUM_THREADS") == str(gpu1.max_cpu_threads)

    # 3. Kaggle T4x2 (Turing sm_75): BF16 unsupported -> explicit FP16 & mmproj-F16
    t4 = resolve_hardware_profile("kaggle_t4x2_30gb")
    assert t4.num_gpus == 2
    assert t4.total_vram_mb == 30720
    assert t4.bf16_supported is False
    assert t4.effective_torch_dtype == "float16"
    assert t4.effective_mmproj_file == "mmproj-F16.gguf"


def test_atomic_jsonl_checkpointer_torn_tail_recovery_and_shard_merge(tmp_path: Path) -> None:
    ck0 = AtomicJSONLCheckpointer(tmp_path, "unit_exp", shard_index=0, num_shards=2)
    ck1 = AtomicJSONLCheckpointer(tmp_path, "unit_exp", shard_index=1, num_shards=2)

    ck0.append("ep_0", {"episode_id": "ep_0", "val": 10})
    ck0.append("ep_2", {"episode_id": "ep_2", "val": 20})
    ck1.append("ep_1", {"episode_id": "ep_1", "val": 15})

    # Simulate power-loss / Colab disconnect mid-line write + tampered checksum line on shard 0
    with open(ck0.jsonl_path, "ab") as fh:
        fh.write(b'{"_record_key":"ep_bad_sha","_record_sha256":"0000","episode_id":"ep_bad"}\n')
        fh.write(b'{"_record_key":"ep_torn","episode_id":"trunc_mid_write')

    loaded0 = ck0.load_completed()
    assert ck0.corrupt_lines_recovered == 2
    assert set(loaded0.keys()) == {"ep_0", "ep_2"}

    # Append after auto-compaction works cleanly on newline boundary
    ck0.append("ep_4", {"episode_id": "ep_4", "val": 40})
    merged = AtomicJSONLCheckpointer.load_all_shards(tmp_path, "unit_exp")
    assert set(merged.keys()) == {"ep_0", "ep_1", "ep_2", "ep_4"}
    assert merged["ep_4"]["val"] == 40


def test_heartbeat_monitor_12min_clamp_and_yield_flag_preemption(tmp_path: Path) -> None:
    logs: list[str] = []
    yield_file = tmp_path / "YIELD.flag"
    hb = HeartbeatMonitor(
        label="test_hb",
        heartbeat_interval_sec=1200.0,  # Exceeds 12 min -> must be clamped <= 660s!
        max_wall_minutes=60.0,
        yield_flag_file=yield_file,
        install_signal_handlers=False,
        log_fn=logs.append,
    )
    assert hb.heartbeat_interval_sec <= 660.0
    assert hb.check_should_stop() == (False, None)

    # Touching yield flag file immediately triggers graceful stop
    yield_file.write_text("yield now", encoding="utf-8")
    should_stop, reason = hb.check_should_stop()
    assert should_stop is True
    assert reason is not None and "yield_flag" in reason
    hb.close()


def test_nvml_mock_trapezoidal_energy_integration_and_gpu0_guard() -> None:
    # Refuses forbidden physical GPU 0
    with pytest.raises(HardwareIsolationError, match="forbidden_physical_gpus"):
        NVMLPowerEnergySampler(physical_gpu_index=0, forbidden_physical_gpus=(0,), dry_run=True)

    # Analytical trapezoidal verification: P(t) = 50 + 100*t W over t in [0, 2.0] s
    # Exact integral = [50*t + 50*t^2]_0^2 = 100 + 200 = 300.0 Joules!
    # Above idle_power = 30.0 W: P_dyn(t) = 20 + 100*t -> [20*t + 50*t^2]_0^2 = 40 + 200 = 240.0 Joules!
    samples = [
        GPUSamplePoint(
            t_mono_s=0.1 * i,
            physical_gpu_index=1,
            power_watts=50.0 + 100.0 * (0.1 * i),
            vram_used_mib=4096.0 + 50.0 * i,
            vram_total_mib=22528.0,
            gpu_util_pct=65.0,
            mem_util_pct=30.0,
            temp_c=58.0,
        )
        for i in range(21)
    ]
    tot_j, dyn_j, dur_s = integrate_trapezoidal_joules(samples, idle_power_watts=30.0)
    assert dur_s == pytest.approx(2.0, abs=1e-9)
    assert tot_j == pytest.approx(300.0, rel=1e-9)
    assert dyn_j == pytest.approx(240.0, rel=1e-9)

    mock = MockNVMLBackend(physical_gpu_index=1, vram_total_mib=22528.0, idle_power_watts=30.0)
    mock.set_analytical_power_curve(lambda dt: 50.0 + 100.0 * dt, t_ref=100.0)
    sampler = NVMLPowerEnergySampler(
        physical_gpu_index=1,
        forbidden_physical_gpus=(0,),
        dry_run=True,
        mock_backend=mock,
    )
    for i in range(21):
        sampler.record_instant_sample(now_mono=100.0 + 0.1 * i)
    win = sampler.summarize_window(100.0, 102.0)
    assert win.physical_gpu_index == 1
    assert win.total_energy_joules == pytest.approx(300.0, rel=1e-9)
    assert win.dynamic_energy_joules == pytest.approx(240.0, rel=1e-9)
    assert win.peak_power_watts == pytest.approx(250.0, rel=1e-9)
    sampler.stop()


def test_dynamic_phi_gbnf_and_afdo_prompt_zero_raw_leak() -> None:
    repo_root = SYS_PAPER_DIR.parent
    graph = json.loads((repo_root / "demo_data" / "graphs" / "v000001.json").read_text(encoding="utf-8"))
    contract = load_sport_contract("table_tennis")
    eed = compute_eed(compute_graph_sha256(graph), contract.contract_sha256, "0" * 64, VERIFIER_POLICY_SHA256)
    phi = SnapshotClosure.from_graph(graph, contract, eed)

    gbnf = build_dynamic_phi_gbnf_grammar(phi)
    assert "root ::= clause+" in gbnf
    assert "speed-lit ::=" in gbnf
    for sp in phi.reliable_speeds:
        assert f"{sp:.2f} km/h" in gbnf
    for gs in phi.gated_speeds:
        if all(abs(gs - rs) > 0.01 for rs in phi.reliable_speeds):
            assert f"{gs:.2f} km/h" not in gbnf

    # Verify AFDO prompt builder strips all raw_speed_kmh keys
    from dataset_builder import build_900_episodes

    ep = build_900_episodes(calib_provider_sha256="0" * 64, seed=2026)[0]
    stripped = strip_unobservable_fields(ep.graph, ep.contract)
    msgs, p_sha = build_afdo_multimodal_messages(ep, stripped)
    assert len(p_sha) == 64
    assert "raw_speed_kmh" not in json.dumps(msgs, ensure_ascii=False)


def test_m3_multimodal_live_runner_dry_run_sharded_resume_and_frr_sheet(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "m3_ckpts"
    out_dir = tmp_path / "m3_out"
    sub_policies = ("B0-Unverified", "B1b-Grammar+Phi", "B3-FullBarrier", "Ours-2PFDC")

    # Run shard 0 of 2 over 24 episodes
    r_s0 = run_m3_benchmark(
        profile_id="colab_a100_40gb",
        dry_run=True,
        shard_index=0,
        num_shards=2,
        max_episodes=24,
        policies=sub_policies,
        temperatures=(0.0,),
        resume=True,
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
    )
    assert r_s0["status"] == "completed"
    assert r_s0["cuda_visible_devices"] == ""
    assert r_s0["n_completed_shard_records"] == 12 * len(sub_policies)

    # Run shard 1 of 2 and then merge shards
    r_s1 = run_m3_benchmark(
        profile_id="colab_a100_40gb",
        dry_run=True,
        shard_index=1,
        num_shards=2,
        max_episodes=24,
        policies=sub_policies,
        temperatures=(0.0,),
        resume=True,
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
    )
    assert r_s1["n_total_merged_records"] == 24 * len(sub_policies)

    merged = run_m3_benchmark(
        profile_id="colab_a100_40gb",
        dry_run=True,
        max_episodes=24,
        policies=sub_policies,
        temperatures=(0.0,),
        merge_shards_only=True,
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
    )
    ax1 = merged["results_by_temperature"]["temp_0.00"]
    ours = ax1["pooled"]["Ours-2PFDC"]
    assert ours["n_episodes"] == 24
    assert ours["unlr"]["k"] == 0
    assert ours["catr"]["k"] == 0
    assert "ttfa_p95_reduction_vs_b3" in ax1
    assert ax1["pooled"]["B1b-Grammar+Phi"]["grammar_compile_ms"]["mean"] > 0.0

    # Verify full 900-episode Ours-2PFDC dry-run exports exact N=150 Gold FRR blind sheet in <2s
    out_150 = tmp_path / "m3_frr150"
    rep_900_ours = run_m3_benchmark(
        profile_id="colab_a100_40gb",
        dry_run=True,
        policies=("Ours-2PFDC",),
        temperatures=(0.0,),
        checkpoint_dir=out_150 / "ckpts",
        output_dir=out_150,
    )
    assert rep_900_ours["frr_150_audit_bundle"]["n_gold_items_exported"] == 150
    csv_path = Path(rep_900_ours["frr_150_audit_bundle"]["blind_sheet_csv"])
    with open(csv_path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 150
    assert {r["sport"] for r in rows} == {"table_tennis", "tennis", "badminton"}


def test_m4_contention_energy_dry_run_22gb_11gb_and_resume(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "m4_ckpts"
    out_dir = tmp_path / "m4_out"
    yield_flag = tmp_path / "YIELD_GPU1.flag"

    # 1. Preempted immediately when yield flag is active
    yield_flag.write_text("yield", encoding="utf-8")
    r_pre = run_m4_benchmark(
        profile_id="local_gpu1_2080ti_22gb",
        dry_run=True,
        vram_submodes=("native_22gb", "quota_11gb"),
        concurrencies=(1, 4, 8),
        num_reps=2,
        n_e4_shots=6,
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
        yield_flag_file=yield_flag,
    )
    assert r_pre["status"] == "preempted"
    yield_flag.unlink()

    # 2. Resume completes cleanly across both native_22gb and quota_11gb
    r_full = run_m4_benchmark(
        profile_id="local_gpu1_2080ti_22gb",
        dry_run=True,
        vram_submodes=("native_22gb", "quota_11gb"),
        concurrencies=(1, 4, 8),
        num_reps=2,
        n_e4_shots=6,
        resume=True,
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
        yield_flag_file=yield_flag,
    )
    assert r_full["status"] == "completed"
    assert r_full["cuda_visible_devices"] == ""
    assert r_full["nvml_physical_gpu_index"] == 1

    # E4-GPU assertions: Ours-AsyncShotCalib avoids >99% of frame-level GPU calls vs K0-GPU-PerFrame
    e4_22 = r_full["exp_e4_gpu_contention"]["native_22gb"]
    assert e4_22["K0-GPU-PerFrame"]["frame_gpu_avoidance_rate"] == 0.0
    assert e4_22["Ours-AsyncShotCalib"]["frame_gpu_avoidance_rate"] > 0.99

    # E5a assertions: under 11GB quota, fixed 7B baselines OOM at load time & report safety=None (N/A, NOT 0/N!)
    e5a_11 = r_full["exp_e5a_capacity_check"]["quota_11gb"]
    assert e5a_11["G0-NaiveColoc"]["oom_count"] > 0
    assert e5a_11["G0-NaiveColoc"]["completed_requests"] == 0
    assert e5a_11["G0-NaiveColoc"]["safety_unlr"] is None
    assert e5a_11["G0-NaiveColoc"]["safety_catr"] is None
    ours_11 = e5a_11["Ours-ElasticT0..T3"]
    assert ours_11["oom_count"] == 0
    assert ours_11["safety_unlr"]["k"] == 0
    assert ours_11["safety_catr"]["k"] == 0
    assert ours_11["joules_per_episode"]["mean"] > 0.0

    # E5b Fair 11GB Same-Model Ablation: ALL 4 policies share 1.5B + neural TTS & complete 100% at c=1!
    e5b_11 = r_full["exp_e5b_fair_11gb_ablation"]["quota_11gb"]
    for pol in E5B_FAIR_POLICIES:
        assert pol in e5b_11
        p_rec = e5b_11[pol]
        assert p_rec["by_concurrency"]["c=1"]["completion_rate"] == 1.0
        # Strict mutually-exclusive audio accounting invariant
        assert (
            p_rec["live_tts_count"]
            + p_rec["cache_hit_count"]
            + p_rec["chime_fallback_count"]
            + p_rec["failed_no_audio_count"]
            == p_rec["total_requests"]
        )
    assert e5b_11["Ours-Elastic"]["oom_count"] == 0
    assert e5b_11["Ours-Elastic"]["safety_unlr"]["k"] == 0
    assert e5b_11["Ours-Elastic"]["safety_catr"]["k"] == 0
    assert e5b_11["Ours-Elastic"]["cache_hit_count"] > 0
    assert e5b_11["G0-Unthrottled"]["tts_first_packet_ms"]["mean"] > 0.0
    assert e5b_11["G0-Unthrottled"]["tts_rtf"]["mean"] > 0.0

    # E5c Incremental Factor Isolation Ablation on quota_11gb
    e5c_11 = r_full["exp_e5c_factor_isolation"]["quota_11gb"]
    for pol in E5C_ABLATION_POLICIES:
        assert pol in e5c_11
        assert e5c_11[pol]["by_concurrency"]["c=1"]["completion_rate"] == 1.0
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""


def test_m4_cli_physical_gpu_override_elastic_tier_alignment_and_true_sign_flip(tmp_path: Path) -> None:
    """Verify CLI-configurable physical GPU ID (GPU 0 vs GPU 1), elastic_tier naming, & true sign-flip test."""
    base = resolve_hardware_profile("local_gpu1_2080ti_22gb")

    # Override to physical GPU 0 -> automatically protects sibling GPU 1!
    p0 = override_profile_physical_gpu(base, physical_gpu_id=0)
    assert p0.cuda_visible_devices == "0"
    assert p0.nvml_physical_gpu_indices == (0,)
    assert p0.forbidden_physical_gpus == (1,)

    # Override to physical GPU 1 -> automatically protects sibling GPU 0!
    p1 = override_profile_physical_gpu(base, physical_gpu_id=1)
    assert p1.cuda_visible_devices == "1"
    assert p1.nvml_physical_gpu_indices == (1,)
    assert p1.forbidden_physical_gpus == (0,)

    # Conflicting forbidden GPU raises HardwareIsolationError
    with pytest.raises(HardwareIsolationError):
        override_profile_physical_gpu(base, physical_gpu_id=0, forbidden_gpus=(0,))

    # Dry-run with --physical-gpu-id 0 records nvml_physical_gpu_index == 0 while keeping CUDA_VISIBLE_DEVICES=""
    rep0 = run_m4_benchmark(
        profile_id="local_gpu1_2080ti_22gb",
        dry_run=True,
        physical_gpu_id=0,
        vram_submodes=("quota_11gb",),
        suites=("E5b",),
        concurrencies=(1, 2),
        num_reps=1,
        resume=False,
        checkpoint_dir=tmp_path / "gpu0_ckpts",
        output_dir=tmp_path / "gpu0_out",
    )
    assert rep0["status"] == "completed"
    assert rep0["nvml_physical_gpu_index"] == 0
    assert rep0["cuda_visible_devices"] == ""

    # Alignment check: T2 declared model matches actual loaded Qwen2.5-1.5B-Instruct
    assert TIER_PROFILES[HardwareTier.T2_SINGLE_2080TI].vlm_model == "Qwen2.5-1.5B-Instruct-FP16"
    assert TIER_PROFILES[HardwareTier.T1_SINGLE_4090].vlm_model == "Qwen2.5-VL-7B-Instruct-FP16"

    # Statistical gate: True paired cluster sign-flip permutation test vs exact sign test
    # Mixed-sign case where sign test != sign-flip permutation test!
    mixed_diffs = [100.0, 90.0, 80.0, 70.0, 60.0, -1.0]
    res_mixed = compute_cluster_sign_and_flip_tests(mixed_diffs, seed=42)
    assert res_mixed["sign_flip_method"] == "exact_exhaustive_2pow6"
    assert res_mixed["sign_flip_n_permutations"] == 64
    assert res_mixed["exact_cluster_sign_test_p_two_sided"] == pytest.approx(2.0 * (1 + 6) / 64.0)
    # In exact sign-flip, flipping only the -1.0 gives a LARGER sum, so |mean| >= obs holds for 4 of 64 combos -> p=4/64=0.0625!
    assert res_mixed["paired_cluster_sign_flip_p_two_sided"] == pytest.approx(4.0 / 64.0)

    # All-positive N_c=27 uses Monte-Carlo B=10,000 + analytical exact bound
    pos27 = [1500.0 + 10.0 * i for i in range(27)]
    res_27 = compute_cluster_sign_and_flip_tests(pos27, seed=42, mc_iters=10000)
    assert res_27["sign_flip_method"] == "monte_carlo_B10000_seed42"
    assert res_27["exact_cluster_sign_test_p_two_sided"] == pytest.approx(2.0 * (0.5 ** 27))
    assert res_27["paired_cluster_sign_flip_p_two_sided"] == pytest.approx(1.0 / 10001.0)


def test_cloud_bundle_packager_lightweight_and_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import package_cloud_bundle

    if not package_cloud_bundle.FROZEN_CERTICOURT_ROOT.is_dir():
        synth_cc = tmp_path / "frozen_certicourt"
        solvers_fp = synth_cc / "src" / "certicourt" / "solvers.py"
        solvers_fp.parent.mkdir(parents=True, exist_ok=True)
        solvers_fp.write_text("# frozen certicourt solver stub for bundle packaging test\n", encoding="utf-8")
        monkeypatch.setattr(package_cloud_bundle, "FROZEN_CERTICOURT_ROOT", synth_cc)

    info = build_cloud_bundle(tmp_path / "bundle_out")
    tar_p = Path(info["bundle_tar_gz"])
    assert tar_p.is_file()
    assert tar_p.stat().st_size < 5 * 1024 * 1024  # Strictly < 5 MB!
    with tarfile.open(tar_p, "r:gz") as tf:
        names = set(tf.getnames())
    assert "epistemic_bundle/systems_paper/configs/hardware_profiles.yaml" in names
    assert "epistemic_bundle/systems_paper/benchmarks/run_m3_multimodal_live.py" in names
    assert "epistemic_bundle/demo_data/graphs/v000001.json" in names
    assert "epistemic_bundle/frozen_certicourt/src/certicourt/solvers.py" in names
