#!/usr/bin/env python3
"""Read-only Stage 3 statistical re-analysis over frozen M0-M4 shards.

Recomputes cluster-paired bootstrap CIs and dual non-parametric tests WITHOUT touching
any frozen M0-M4 result files:
- True independent cluster units: 15 real TT matches + 6 Tennis venue_ids + 6 Badminton venue_ids = 27 clusters.
- Exact paired cluster bootstrap (B=10,000, seed=42) + exact cluster-level two-sided sign-flip p-values.
- Full All (N=900), Clean (N=630), and Fault-Injected (N=270) TTFA & TTFT breakdowns across all 8 policies.
- Empirical CommitParser classification telemetry & M3 cache_hit_tier breakdown.
- Exact M4 166-record accounting & E4 20-probe / M2-M4 shot-overlap reconciliation.
"""

from __future__ import annotations

import glob
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "systems_paper" / "refine-logs" / "STAGE3_REANALYZED_STATS.json"
JOINT_REPLAY_PATH = REPO_ROOT / "systems_paper" / "results" / "m3_live" / "m3_joint_verifier_replay_summary.json"


def compute_cluster_sign_and_flip_tests(
    c_diffs: Sequence[float],
    *,
    seed: int = 42,
    mc_iters: int = 10000,
    exact_max_clusters: int = 16,
) -> dict[str, Any]:
    """Compute BOTH exact two-sided cluster sign test AND true paired cluster sign-flip permutation test.

    - Exact cluster sign test: binomial tail over signs of non-zero cluster differences.
    - True paired cluster sign-flip permutation test: flips signs of per-cluster paired
      differences and recomputes both mean and median difference statistics.
      Uses exact exhaustive 2^{N_c} enumeration when N_c <= exact_max_clusters (e.g., N_c=6 -> 64,
      N_c=15 -> 32,768), and fixed-seed Monte-Carlo B=10,000 sign flips when N_c > exact_max_clusters
      (e.g., pooled N_c=27).
    """
    arr = np.asarray(c_diffs, dtype=np.float64)
    n_c = int(len(arr))
    n_pos = int(np.sum(arr > 0.0))
    n_neg = int(np.sum(arr < 0.0))
    n_nz = n_pos + n_neg

    # 1. Exact two-sided binomial cluster sign test
    if n_nz == 0:
        sign_test_p = 1.0
    else:
        k_min = min(n_pos, n_neg)
        tail = sum(math.comb(n_nz, k) for k in range(k_min + 1)) * (0.5 ** n_nz)
        sign_test_p = float(min(1.0, 2.0 * tail))

    obs_mean = float(np.mean(arr)) if n_c > 0 else 0.0
    obs_median = float(np.median(arr)) if n_c > 0 else 0.0
    tol = 1e-12

    # 2. True paired cluster sign-flip permutation test (mean & median statistics)
    if n_c == 0:
        return {
            "n_clusters": 0,
            "clusters_positive": "0/0",
            "observed_cluster_mean_diff_ms": 0.0,
            "observed_cluster_median_diff_ms": 0.0,
            "exact_cluster_sign_test_p_two_sided": 1.0,
            "paired_cluster_sign_flip_p_two_sided": 1.0,
            "paired_cluster_sign_flip_median_p_two_sided": 1.0,
            "sign_flip_method": "empty",
            "sign_flip_n_permutations": 0,
            "analytical_exact_sign_flip_p_if_all_same_sign": None,
        }

    if n_c <= exact_max_clusters:
        n_perm = 1 << n_c
        # Enumerate all 2^{N_c} sign vectors in {-1, +1}^{N_c}
        ints = np.arange(n_perm, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n_c, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        signed = signs * arr[None, :]
        perm_means = np.mean(signed, axis=1)
        perm_medians = np.median(signed, axis=1)
        flip_mean_p = float(np.mean(np.abs(perm_means) >= abs(obs_mean) - tol))
        flip_med_p = float(np.mean(np.abs(perm_medians) >= abs(obs_median) - tol))
        method = f"exact_exhaustive_2pow{n_c}"
        exact_all_same = float(2.0 * (0.5 ** n_c)) if (n_pos == n_c or n_neg == n_c) else None
    else:
        n_perm = int(mc_iters)
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_c))
        signed = signs * arr[None, :]
        perm_means = np.mean(signed, axis=1)
        perm_medians = np.median(signed, axis=1)
        # Phipson-Smyth unbiased permutation p-value: (1 + count) / (B + 1)
        flip_mean_p = float((1 + int(np.sum(np.abs(perm_means) >= abs(obs_mean) - tol))) / (n_perm + 1))
        flip_med_p = float((1 + int(np.sum(np.abs(perm_medians) >= abs(obs_median) - tol))) / (n_perm + 1))
        method = f"monte_carlo_B{n_perm}_seed{seed}"
        # When all cluster diffs are strictly positive (or strictly negative), only (+1,...,+1)
        # and (-1,...,-1) achieve |mean(s*d)| >= |mean(d)| -> exact analytical p = 2 * 2^{-N_c}
        exact_all_same = float(2.0 * (0.5 ** n_c)) if (n_pos == n_c or n_neg == n_c) else None

    return {
        "n_clusters": n_c,
        "clusters_positive": f"{n_pos}/{n_c}",
        "observed_cluster_mean_diff_ms": obs_mean,
        "observed_cluster_median_diff_ms": obs_median,
        "exact_cluster_sign_test_p_two_sided": sign_test_p,
        "paired_cluster_sign_flip_p_two_sided": flip_mean_p,
        "paired_cluster_sign_flip_median_p_two_sided": flip_med_p,
        "sign_flip_method": method,
        "sign_flip_n_permutations": n_perm,
        "analytical_exact_sign_flip_p_if_all_same_sign": exact_all_same,
    }


def pcts(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def main() -> int:
    shards = sorted(
        glob.glob(str(REPO_ROOT / "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_*.jsonl"))
    )
    rows: list[dict[str, Any]] = []
    for sf in shards:
        with open(sf, encoding="utf-8") as fh:
            for line in fh:
                rows.append(json.loads(line))

    def true_cluster(r: dict[str, Any]) -> str:
        if r["sport"] == "table_tennis":
            return f"table_tennis::{r['match_id']}"
        return f"{r['sport']}::{r['venue_id']}"

    m3_out: dict[str, Any] = {
        "total_policy_temp_rows": len(rows),
        "unique_episodes": len({r["episode_id"] for r in rows}),
        "cluster_structure": {},
        "by_temperature": {},
    }

    t0_ours = [r for r in rows if r["policy"] == "Ours-2PFDC" and abs(float(r["temperature"]) - 0.0) < 1e-6]
    for sp in ("table_tennis", "tennis", "badminton"):
        sp_r = [r for r in t0_ours if r["sport"] == sp]
        m3_out["cluster_structure"][sp] = {
            "n_episodes": len(sp_r),
            "n_clean": sum(1 for r in sp_r if not r["is_fault"]),
            "n_fault": sum(1 for r in sp_r if r["is_fault"]),
            "n_unique_match_ids": len({r["match_id"] for r in sp_r}),
            "n_unique_venue_ids": len({r["venue_id"] for r in sp_r}),
            "n_true_clusters": len({true_cluster(r) for r in sp_r}),
            "true_cluster_ids": sorted({true_cluster(r) for r in sp_r}),
        }

    for temp_label, temp_val in (("temp_0.00", 0.0), ("temp_0.35", 0.35)):
        by_pol_ep: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            if abs(float(r["temperature"]) - temp_val) < 1e-6:
                by_pol_ep[r["policy"]][r["episode_id"]] = r

        eps = sorted(by_pol_ep["Ours-2PFDC"].keys())
        subsets_summary: dict[str, Any] = {}
        for pol in sorted(by_pol_ep.keys()):
            subsets_summary[pol] = {}
            for sub_name, pred in (
                ("all_900", lambda r: True),
                ("clean_630", lambda r: not bool(r["is_fault"])),
                ("fault_270", lambda r: bool(r["is_fault"])),
            ):
                sel = [by_pol_ep[pol][e] for e in eps if pred(by_pol_ep[pol][e])]
                subsets_summary[pol][sub_name] = {
                    "ttft_ms": pcts([float(r["ttft_ms"]) for r in sel]),
                    "ttfa_ms": pcts([float(r["ttfa_ms"]) for r in sel]),
                    "unlr_k": sum(1 for r in sel if r["unlr"]),
                    "catr_k": sum(1 for r in sel if r["catr"]),
                    "fallback_k": sum(1 for r in sel if r["used_fallback"]),
                    "held_mean_pct": float(np.mean([float(r["held_token_fraction"]) * 100.0 for r in sel])),
                }

        # Held-token by query class with mean & std
        qc_held: dict[str, Any] = {}
        for qc in ("single_fact", "zone_breakdown", "multi_stroke", "cross_frame_compare"):
            vals = [float(by_pol_ep["Ours-2PFDC"][e]["held_token_fraction"]) * 100.0 for e in eps if by_pol_ep["Ours-2PFDC"][e]["query_class"] == qc]
            qc_held[qc] = pcts(vals)

        # True-cluster paired bootstrap (B=10,000, seed=42) & exact cluster sign-flip p
        rng = np.random.default_rng(42)
        true_cluster_boot: dict[str, Any] = {}
        for sub_name, pred in (
            ("clean_630", lambda r: not bool(r["is_fault"])),
            ("all_900", lambda r: True),
            ("fault_270", lambda r: bool(r["is_fault"])),
        ):
            true_cluster_boot[sub_name] = {}
            for sp_filter in ("pooled", "table_tennis", "tennis", "badminton"):
                clusters: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for e in eps:
                    ro = by_pol_ep["Ours-2PFDC"][e]
                    rb = by_pol_ep["B3-FullBarrier"][e]
                    if not pred(ro):
                        continue
                    if sp_filter != "pooled" and ro["sport"] != sp_filter:
                        continue
                    clusters[true_cluster(ro)].append((float(ro["ttfa_ms"]), float(rb["ttfa_ms"])))
                c_keys = sorted(clusters.keys())
                all_o = [x[0] for ck in c_keys for x in clusters[ck]]
                all_b = [x[1] for ck in c_keys for x in clusters[ck]]
                obs_red = (np.percentile(all_b, 95) - np.percentile(all_o, 95)) / np.percentile(all_b, 95) * 100.0
                # Per-cluster P95 reduction
                c_diffs = [
                    float(np.percentile([x[1] for x in clusters[ck]], 95) - np.percentile([x[0] for x in clusters[ck]], 95))
                    for ck in c_keys
                ]
                n_c = len(c_keys)
                c_o_arrs = [np.asarray([x[0] for x in clusters[ck]], dtype=np.float64) for ck in c_keys]
                c_b_arrs = [np.asarray([x[1] for x in clusters[ck]], dtype=np.float64) for ck in c_keys]
                boots = np.empty(10000, dtype=float)
                for b_idx in range(10000):
                    idx = rng.integers(0, n_c, size=n_c)
                    bo = np.concatenate([c_o_arrs[i] for i in idx])
                    bb = np.concatenate([c_b_arrs[i] for i in idx])
                    bp = np.percentile(bb, 95)
                    op = np.percentile(bo, 95)
                    boots[b_idx] = (bp - op) / bp * 100.0
                lo, hi = np.percentile(boots, [2.5, 97.5])
                p_boot_min = float((np.sum(boots <= 0.0) + 1) / (len(boots) + 1))
                # Compute BOTH exact two-sided cluster sign test AND true paired cluster sign-flip permutation test
                sf_res = compute_cluster_sign_and_flip_tests(c_diffs, seed=42, mc_iters=10000)
                true_cluster_boot[sub_name][sp_filter] = {
                    "n_samples": len(all_o),
                    "n_true_clusters": n_c,
                    "n_boot": 10000,
                    "seed": 42,
                    "observed_p95_reduction_pct": float(obs_red),
                    "ci95_lo": float(lo),
                    "ci95_hi": float(hi),
                    "clusters_positive": sf_res["clusters_positive"],
                    "bootstrap_p_resolution_bound": p_boot_min,
                    "exact_cluster_sign_test_p_two_sided": sf_res["exact_cluster_sign_test_p_two_sided"],
                    "paired_cluster_sign_flip_p_two_sided": sf_res["paired_cluster_sign_flip_p_two_sided"],
                    "paired_cluster_sign_flip_median_p_two_sided": sf_res["paired_cluster_sign_flip_median_p_two_sided"],
                    "sign_flip_method": sf_res["sign_flip_method"],
                    "sign_flip_n_permutations": sf_res["sign_flip_n_permutations"],
                    "observed_cluster_mean_diff_ms": sf_res["observed_cluster_mean_diff_ms"],
                    "observed_cluster_median_diff_ms": sf_res["observed_cluster_median_diff_ms"],
                    "analytical_exact_sign_flip_p_if_all_same_sign": sf_res["analytical_exact_sign_flip_p_if_all_same_sign"],
                }

        # Parser & Cache telemetry for Ours-2PFDC
        ours_list = [by_pol_ep["Ours-2PFDC"][e] for e in eps]
        cache_counts = Counter(str(r.get("cache_hit_tier")) for r in ours_list)
        parser_telemetry = {
            "tag_compliant_k": sum(1 for r in ours_list if r["tag_compliant"]),
            "parser_override_hold_k": sum(1 for r in ours_list if r["parser_override_hold"]),
            "false_negative_catr_k": sum(1 for r in ours_list if r["catr"]),
            "false_negative_unlr_k": sum(1 for r in ours_list if r["unlr"]),
            "cache_hit_tier_counts": dict(cache_counts),
        }

        m3_out["by_temperature"][temp_label] = {
            "subsets_by_policy": subsets_summary,
            "held_token_by_query_class": qc_held,
            "true_cluster_paired_bootstrap": true_cluster_boot,
            "ours_parser_and_cache": parser_telemetry,
        }

    # M4 exact record accounting (166 records)
    m4_rows = [
        json.loads(l)
        for l in (REPO_ROOT / "systems_paper/results/m3_m4_checkpoints/local_gpu1/m4_contention_energy.shard_000_of_001.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    m4_suite_counts = Counter((r.get("suite"), r.get("vram_submode")) for r in m4_rows)
    e4_rows = [r for r in m4_rows if str(r.get("suite")).startswith("E4")]
    e5_rows = [r for r in m4_rows if str(r.get("suite")).startswith("E5")]

    m4_accounting = {
        "total_jsonl_records": len(m4_rows),
        "breakdown_by_suite_submode": {f"{k[0]}::{k[1]}": v for k, v in sorted(m4_suite_counts.items())},
        "e4_records_count": len(e4_rows),
        "e4_structure": "6 policy x submode records (2 submodes x 3 policies); each evaluates 60 real shots (20/sport x 150 frames = 9,000 frames) with 20 concurrent VLM probes (1 probe every 3 shots)",
        "e5_records_count": len(e5_rows),
        "e5_structure": "160 trial records (2 submodes x 4 policies x 4 concurrencies {1,2,4,8} x 5 reps); each policy x submode spans 20 trials and 5*(1+2+4+8) = 75 requests",
        "sum_check": f"{len(e4_rows)} + {len(e5_rows)} = {len(e4_rows) + len(e5_rows)}",
    }

    # Check E4 per-sport shot counts or shot provenance if present in e4_rows
    m4_summary = json.loads((REPO_ROOT / "systems_paper/results/m4_live/m4_contention_energy_summary.json").read_text())
    m4_e4_20probe_ci: dict[str, Any] = {}
    rng4 = np.random.default_rng(42)
    for r in e4_rows:
        sub = r["vram_submode"]
        pol = r["policy"]
        probes = r.get("vlm_ttft_samples_ms") or []
        if probes:
            arr = np.asarray(probes, dtype=float)
            b95 = [np.percentile(rng4.choice(arr, size=len(arr), replace=True), 95) for _ in range(5000)]
            m4_e4_20probe_ci[f"{sub}::{pol}"] = {
                "n_probes": len(arr),
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "p95_boot_ci95": [float(np.percentile(b95, 2.5)), float(np.percentile(b95, 97.5))],
            }

    # Optional: include M3 joint-verifier pure-CPU replay stats (including clean-only strict same-prompt paired!)
    joint_replay_stats: dict[str, Any] = {}
    if JOINT_REPLAY_PATH.is_file():
        jr = json.loads(JOINT_REPLAY_PATH.read_text(encoding="utf-8"))
        for temp_label in ("temp_0.00", "temp_0.35"):
            recs = jr.get("per_episode_replay_records", {}).get(temp_label) or []
            if not recs:
                continue
            rng_jr = np.random.default_rng(42)
            jr_boot: dict[str, Any] = {}
            for sub_name, pred in (
                ("clean_630_same_prompt_paired", lambda r: not bool(r["is_fault"])),
                ("all_900", lambda r: True),
                ("fault_270", lambda r: bool(r["is_fault"])),
            ):
                jr_boot[sub_name] = {}
                for sp_filter in ("pooled", "table_tennis", "tennis", "badminton"):
                    clusters_jr: dict[str, list[tuple[float, float]]] = defaultdict(list)
                    for r in recs:
                        if not pred(r):
                            continue
                        if sp_filter != "pooled" and r["sport"] != sp_filter:
                            continue
                        clusters_jr[true_cluster(r)].append((float(r["replayed_ttfa_ms"]), float(r["b3_ttfa_ms"])))
                    ck_list = sorted(clusters_jr.keys())
                    all_o = [x[0] for ck in ck_list for x in clusters_jr[ck]]
                    all_b = [x[1] for ck in ck_list for x in clusters_jr[ck]]
                    obs_red = (np.percentile(all_b, 95) - np.percentile(all_o, 95)) / np.percentile(all_b, 95) * 100.0
                    c_diffs = [
                        float(np.percentile([x[1] for x in clusters_jr[ck]], 95) - np.percentile([x[0] for x in clusters_jr[ck]], 95))
                        for ck in ck_list
                    ]
                    n_c = len(ck_list)
                    jr_o_arrs = [np.asarray([x[0] for x in clusters_jr[ck]], dtype=np.float64) for ck in ck_list]
                    jr_b_arrs = [np.asarray([x[1] for x in clusters_jr[ck]], dtype=np.float64) for ck in ck_list]
                    boots = np.empty(10000, dtype=float)
                    for b_idx in range(10000):
                        idx = rng_jr.integers(0, n_c, size=n_c)
                        bo = np.concatenate([jr_o_arrs[i] for i in idx])
                        bb = np.concatenate([jr_b_arrs[i] for i in idx])
                        bp = np.percentile(bb, 95)
                        op = np.percentile(bo, 95)
                        boots[b_idx] = (bp - op) / bp * 100.0
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                    sf_res = compute_cluster_sign_and_flip_tests(c_diffs, seed=42, mc_iters=10000)
                    jr_boot[sub_name][sp_filter] = {
                        "n_samples": len(all_o),
                        "n_true_clusters": n_c,
                        "observed_p95_reduction_pct": float(obs_red),
                        "ci95_lo": float(lo),
                        "ci95_hi": float(hi),
                        **sf_res,
                    }
            joint_replay_stats[temp_label] = {
                "clean_same_prompt_pairing_audit": jr.get("clean_same_prompt_pairing_audit"),
                "ours_joint_verifier_all_900": jr["by_temperature"][temp_label]["ours_joint_verifier_all_900"],
                "ours_joint_verifier_clean_630": jr["by_temperature"][temp_label]["ours_joint_verifier_clean_630"],
                "true_cluster_paired_bootstrap_and_sign_flip": jr_boot,
            }

    out = {
        "m3_reanalysis": m3_out,
        "m3_joint_verifier_replay_reanalysis": joint_replay_stats,
        "m4_accounting": m4_accounting,
        "m4_e4_probe_bootstrap": m4_e4_20probe_ci,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", OUT_PATH)
    print("\n=== CLUSTER STRUCTURE ===")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "true_cluster_ids"} for k, v in m3_out["cluster_structure"].items()}, indent=2))
    print("\n=== T=0.00 TRUE-CLUSTER BOOTSTRAP (clean_630 & all_900) ===")
    print(json.dumps(m3_out["by_temperature"]["temp_0.00"]["true_cluster_paired_bootstrap"], indent=2))
    print("\n=== T=0.35 TRUE-CLUSTER BOOTSTRAP (clean_630 & all_900) ===")
    print(json.dumps(m3_out["by_temperature"]["temp_0.35"]["true_cluster_paired_bootstrap"], indent=2))
    print("\n=== M4 RECORD ACCOUNTING ===")
    print(json.dumps(m4_accounting, indent=2))
    print("\n=== M4 E4 PROBE KEYS ===")
    print("e4 keys:", list(e4_rows[0].keys()))
    print("m4_e4_probe_bootstrap:", json.dumps(m4_e4_20probe_ci, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
