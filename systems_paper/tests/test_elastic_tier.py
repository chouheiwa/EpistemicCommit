"""M0 Unit & Invariant Tests: SLO-Preserving 4-Tier Elastic Controller (T0-T3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from epistemic_commit.audio_cache import FourTierEEDAudioCache
from epistemic_commit.eed import load_sport_contract
from epistemic_commit.elastic_tier import (
    ElasticTierController,
    HardwareTier,
    ResourceTelemetry,
    T3PureCPUServingEngine,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_elastic_tier_state_machine_vram_slo_cpu_spike_and_recovery() -> None:
    ctrl = ElasticTierController(HardwareTier.T0_DUAL_4090)
    assert ctrl.current_tier == HardwareTier.T0_DUAL_4090

    # Latency SLO breach steps down T0 -> T1
    t1 = ctrl.evaluate_telemetry(
        ResourceTelemetry(available_vram_gb=48.0, num_gpus=2, cpu_util_pct=50.0, observed_ttft_p95_ms=4200.0)
    )
    assert t1 == HardwareTier.T1_SINGLE_4090

    # CPU spike steps down T1 -> T2
    t2 = ctrl.evaluate_telemetry(
        ResourceTelemetry(available_vram_gb=48.0, num_gpus=2, cpu_util_pct=96.0, observed_ttft_p95_ms=2000.0)
    )
    assert t2 == HardwareTier.T2_SINGLE_2080TI

    # VRAM ceiling (0 GPU) forces immediate T3 (0 OOM guarantee)
    t3 = ctrl.evaluate_telemetry(
        ResourceTelemetry(available_vram_gb=0.0, num_gpus=0, cpu_util_pct=40.0, observed_ttft_p95_ms=100.0)
    )
    assert t3 == HardwareTier.T3_CPU_ONLY

    # Headroom recovery steps back up gracefully when 2x4090 returns
    rec1 = ctrl.evaluate_telemetry(
        ResourceTelemetry(available_vram_gb=48.0, num_gpus=2, cpu_util_pct=30.0, observed_ttft_p95_ms=200.0)
    )
    assert rec1 == HardwareTier.T2_SINGLE_2080TI


def test_t3_pure_cpu_engine_end_to_end_safety_invariant(tmp_path: Path) -> None:
    cache = FourTierEEDAudioCache(disk_dir=tmp_path / "l4_t3")
    engine = T3PureCPUServingEngine(audio_cache=cache, calib_provider_sha256="a" * 64)
    graph = json.loads((REPO_ROOT / "demo_data" / "graphs" / "v000001.json").read_text(encoding="utf-8"))
    contract = load_sport_contract("table_tennis")

    r1 = engine.serve_episode(graph, contract)
    assert r1.tier == "T3"
    assert r1.verified_clean is True
    assert r1.unverified_numeric_leak is False
    assert r1.cross_clause_contradiction is False
    assert r1.latency_ms < 500.0

    # Second call hits L1 cache with identical EED
    r2 = engine.serve_episode(graph, contract)
    assert r2.cache_hit_tier == "L1"
    assert r2.eed == r1.eed
    assert r2.verified_clean is True
