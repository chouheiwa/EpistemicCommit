#!/usr/bin/env python3
"""Read-only M5 Provenance Freeze & Integrity Verifier for EpistemicCommit (M0-M4).

Usage:
  python3 systems_paper/scripts/verify_frozen_provenance.py --generate
  python3 systems_paper/scripts/verify_frozen_provenance.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "systems_paper" / "results"
MANIFEST_PATH = REPO_ROOT / "systems_paper" / "refine-logs" / "M0_M4_FROZEN_PROVENANCE.json"
M4_V2_MANIFEST_PATH = REPO_ROOT / "systems_paper" / "refine-logs" / "M4_FAIR_V2_PROVENANCE.json"

FROZEN_FILES = [
    "systems_paper/results/m0_m2/m1_baselines_900ep.json",
    "systems_paper/results/m0_m2/m2_async_calib_180shots.json",
    "systems_paper/results/m0_m2/m2_chaos_9classes.json",
    "systems_paper/results/m3_live/m3_multimodal_live_summary.json",
    "systems_paper/results/m3_live/m3_frr_audit_150_manifest.jsonl",
    "systems_paper/results/m3_live/m3_frr_audit_150_blind_sheet.csv",
    "systems_paper/results/m4_live/m4_contention_energy_summary.json",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/kaggle_preflight_s0.json",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/kaggle_preflight_s1.json",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/kaggle_preflight_s2.json",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/kaggle_preflight_s3.json",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_000_of_004.jsonl",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_000_of_004.state.json",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_001_of_004.jsonl",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_001_of_004.state.json",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_002_of_004.jsonl",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_002_of_004.state.json",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_003_of_004.jsonl",
    "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_003_of_004.state.json",
    "systems_paper/results/m3_m4_checkpoints/local_gpu1/m4_contention_energy.shard_000_of_001.jsonl",
    "systems_paper/results/m3_m4_checkpoints/local_gpu1/m4_contention_energy.shard_000_of_001.state.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def line_count(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def build_manifest() -> dict[str, Any]:
    m1 = json.loads((REPO_ROOT / "systems_paper/results/m0_m2/m1_baselines_900ep.json").read_text())
    m2_cal = json.loads((REPO_ROOT / "systems_paper/results/m0_m2/m2_async_calib_180shots.json").read_text())
    m3 = json.loads((REPO_ROOT / "systems_paper/results/m3_live/m3_multimodal_live_summary.json").read_text())
    m4 = json.loads((REPO_ROOT / "systems_paper/results/m4_live/m4_contention_energy_summary.json").read_text())

    files_meta: dict[str, dict[str, Any]] = {}
    for rel in FROZEN_FILES:
        fp = REPO_ROOT / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing frozen result artifact: {rel}")
        files_meta[rel] = {
            "sha256": sha256_file(fp),
            "size_bytes": fp.stat().st_size,
            "lines": line_count(fp),
        }

    return {
        "schema_version": "epistemic_commit.m5_provenance.v1",
        "branch": "main",
        "baseline_commit": "c6a2031",
        "pinned_cryptographic_ids": {
            "calib_provider_sha256": m3["calib_provider_sha256"],
            "m1_calib_provider_sha256": m1["calib_provider_sha256"],
            "m2_calib_provider_sha256": m2_cal["calib_provider_sha256"],
            "verifier_policy_sha256": m3["verifier_policy_sha256"],
            "frozen_certicourt_git_head": "048648ab0e7e9aa2deb2e7e09ab4d89f33c1a540",
        },
        "hardware_metadata": {
            "m0_m2_pure_cpu": {
                "cuda_visible_devices": m1["cuda_visible_devices"],
                "cpu_host": "AMD EPYC 7K62 (96 logical cores, 125 GiB RAM)",
                "gpu_hours": 0.0,
            },
            "m3_live_multimodal": {
                "profile_id": m3["profile"]["profile_id"],
                "gpus": "2 x NVIDIA Tesla T4 (2 x 15,360 MiB = 30,720 MiB VRAM, Turing SM 7.5, FP16)",
                "vlm": "Qwen3.5-35B-A3B-UD-IQ4_XS + mmproj-F16.gguf + CPU mmap Engram (llama-server b13838/b13842)",
                "tts": "Qwen3-TTS-12Hz-1.7B-VoiceDesign (float16, 12 Hz first-packet streaming)",
                "grammar_engine": "xgrammar 0.2.2 + llama-server LL(1) Phi(S_EED) GBNF",
                "n_total_merged_records": m3["n_total_merged_records"],
                "temperatures": [0.0, 0.35],
            },
            "m4_live_contention_energy": {
                "profile_id": m4["profile_id"],
                "cuda_visible_devices": m4["cuda_visible_devices"],
                "nvml_physical_gpu_indices": m4["nvml_physical_gpu_indices"],
                "gpu": "1 x NVIDIA GeForce RTX 2080 Ti (22,528 MiB physical VRAM, Turing SM 7.5)",
                "vram_submodes": m4["vram_submodes_executed"],
                "quota_11gb_mechanism": "torch.cuda.set_per_process_memory_fraction(0.50) -> 11,264 MiB cap",
                "vlm": "Qwen2.5-VL-7B-Instruct (float16)",
                "tts": "Qwen3-TTS-12Hz-1.7B-VoiceDesign (float16)",
                "n_total_records": m4["n_total_records"],
                "elapsed_sec": m4["elapsed_sec"],
            },
        },
        "frozen_files": files_meta,
    }


def verify_manifest(manifest_path: Path = MANIFEST_PATH) -> tuple[bool, list[str]]:
    if not manifest_path.is_file():
        return False, [f"Manifest not found: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, expected in manifest["frozen_files"].items():
        fp = REPO_ROOT / rel
        if not fp.is_file():
            errors.append(f"MISSING: {rel}")
            continue
        actual_sha = sha256_file(fp)
        actual_size = fp.stat().st_size
        if actual_sha != expected["sha256"]:
            errors.append(f"SHA256 MISMATCH: {rel} expected={expected['sha256']} actual={actual_sha}")
        if actual_size != expected["size_bytes"]:
            errors.append(f"SIZE MISMATCH: {rel} expected={expected['size_bytes']} actual={actual_size}")
    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify M0-M4 frozen provenance manifest.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate", action="store_true", help="Write M0_M4_FROZEN_PROVENANCE.json")
    group.add_argument("--verify", action="store_true", help="Verify all frozen files against manifest")
    args = parser.parse_args()

    if args.generate:
        manifest = build_manifest()
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Generated {MANIFEST_PATH} with {len(manifest['frozen_files'])} frozen artifacts.")
        return 0

    ok, errors = verify_manifest(MANIFEST_PATH)
    ok_v2, errors_v2 = verify_manifest(M4_V2_MANIFEST_PATH)
    errors.extend(errors_v2)
    if ok and ok_v2:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest_v2 = json.loads(M4_V2_MANIFEST_PATH.read_text(encoding="utf-8"))
        print(
            f"OK: {len(manifest['frozen_files'])}/21 frozen M0-M4 artifacts + "
            f"{len(manifest_v2['frozen_files'])}/5 frozen M4 Fair v2 artifacts verified bit-identical."
        )
        return 0
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
