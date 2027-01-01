# EpistemicCommit

**Epistemic-Epoch-Fenced Two-Phase Streaming Commit for Verifiably Grounded Live Multimodal Sports Commentary**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Reproducibility: CPU-Verifiable](https://img.shields.io/badge/Artifacts-CPU%20Verifiable-brightgreen.svg)](#one-command-pure-cpu-reproduction)

This repository provides the official open-source protocol implementation, frozen multi-hardware experimental logs (M0–M4 and M4 Fair v2), real broadcast rally graph fixtures, statistical analysis scripts, and pure-CPU regression test suite for **EpistemicCommit**.

---

## Architecture Overview

EpistemicCommit decouples real-time multimodal commentary safety from end-of-utterance synchronization barriers via four composable protocol layers:

1. **Layer 1 — Epistemic Epoch Digest (`EED`) & Declarative `SportContract` (`systems_paper/src/epistemic_commit/eed.py`, `systems_paper/configs/sports/`)**
   - Binds every rally state, calibration snapshot, sport-specific kinematic contract (`table_tennis`, `tennis`, `badminton`), and verifier policy into a canonical SHA-256 `EED`.
   - Enforces monotonic epoch progression via `EpochLedger` and prevents stale or tampered telemetry from reaching downstream generation.

2. **Layer 2 — Two-Phase Streaming Fact-Commit (`2PFDC`) (`systems_paper/src/epistemic_commit/verifier.py`, `systems_paper/benchmarks/independent_oracle.py`)**
   - Projects `S_EED` into LL(1) constrained grammar rules ($\Phi(S_{\text{EED}})$) and partitions streaming commentary into incremental `[ATOMIC]` clauses.
   - Verifies each candidate clause against the full committed prefix + suffix via a non-circular verifier before Compare-And-Swap (`CAS`) audio admission, eliminating unverified numeric leaks (`UNLR = 0`) and cross-epoch audio-text races (`CATR = 0`) while cutting clean-episode TTFA P95 relative to full-barrier buffering.

3. **Layer 3 — Asynchronous Shot-Cut Calibration Offload (`AsyncShotCalib`) (`systems_paper/src/epistemic_commit/async_calib.py`)**
   - Offloads camera calibration to asynchronous CPU workers triggered on shot-cut boundaries with a bounded frame ring buffer (`<= 30` frames, `< 15 MB` RAM) and deterministic Lock-CAS stale-epoch discard.

4. **Layer 4 — EED-Fenced 4-Tier Audio Cache, Elastic Serving Tiers (`T0`–`T3`) & Crash-Safe Review Store (`audio_cache.py`, `elastic_tier.py`, `director_gate.py`, `review_store.py`)**
   - Keys L1–L4 audio caches by `(EED, clause_hash, persona)` with post-write drift fencing and atomic disk eviction.
   - Provides semaphore-backed admission control across hardware tiers (`T0` dual-GPU down to `T3` pure-CPU fallback) and crash-safe review persistence under `SIGKILL` and `ENOSPC`.

---

## Repository Structure

```text
EpistemicCommit/
├── demo_data/
│   └── graphs/                        # 15 real table-tennis broadcast rally graphs (v*.json)
├── systems_paper/
│   ├── src/epistemic_commit/          # Core 4-layer protocol implementation
│   ├── configs/
│   │   ├── sports/                    # SportContract YAMLs (table_tennis, tennis, badminton)
│   │   └── hardware_profiles.yaml     # Multi-hardware execution & VRAM-quota profiles
│   ├── benchmarks/                    # M1–M4 benchmark harnesses & independent evaluation oracle
│   ├── results/
│   │   ├── m0_m2/                     # Frozen pure-CPU M1/M2 JSON logs (900 ep, 180 shots, 9 chaos classes)
│   │   ├── m3_live/                   # Frozen M3 live multimodal summary, FRR audit & joint-verifier replay
│   │   ├── m4_live/                   # Frozen M4 contention & energy summary
│   │   ├── m4_fair_v2/                # Frozen M4 Fair v2 (real Qwen3-TTS-12Hz-0.6B, 20 ms NVML) summary
│   │   └── m3_m4_checkpoints/         # Raw JSONL per-episode shards & model inventories
│   ├── refine-logs/                   # Frozen SHA-256 provenance manifests & reanalyzed statistics JSONs
│   ├── figures/src/                   # HTML/CSS vector figure sources
│   ├── scripts/                       # Provenance verifier, joint-verifier replay, stats reanalysis & figure scripts
│   └── tests/                         # 56 pure-CPU unit, adversarial, concurrency & chaos regression tests
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All verification, replay, statistical reanalysis, and regression tests run on **pure CPU** (`CUDA_VISIBLE_DEVICES=""`) without requiring any GPU or external model weights.

---

## One-Command Pure-CPU Reproduction

```bash
export CUDA_VISIBLE_DEVICES=""

# 1. Verify SHA-256 integrity of all 21 frozen M0-M4 + 5 frozen M4 Fair v2 artifacts
python3 systems_paper/scripts/verify_frozen_provenance.py --verify

# 2. Replay the pre-CAS joint verifier over all 14,400 frozen M3 live shards
python3 systems_paper/scripts/replay_m3_joint_verifier.py

# 3. Recompute cluster-paired bootstrap CIs and dual non-parametric tests (exact sign + sign-flip)
python3 systems_paper/scripts/reanalyze_frozen_stats.py

# 4. Run the full 56-test pure-CPU regression, adversarial & chaos test suite
python3 -m pytest -p no:cacheprovider systems_paper/tests -q
```

Expected outputs:
- `verify_frozen_provenance.py --verify`: `OK: 21/21 frozen M0-M4 artifacts + 5/5 frozen M4 Fair v2 artifacts verified bit-identical.`
- `pytest`: `56 passed` (0 failed, 0 skipped).

---

## Citation

If you find this protocol, benchmark suite, or frozen dataset useful in your research, please cite:

```bibtex
@article{epistemiccommit2026tpds,
  title   = {EpistemicCommit: Epistemic-Epoch-Fenced Two-Phase Streaming Commit for Verifiably Grounded Live Multimodal Sports Commentary},
  journal = {IEEE Transactions on Parallel and Distributed Systems (TPDS)},
  year    = {2026},
  note    = {Submitted / Under Review. Code and frozen artifacts: https://github.com/chouheiwa/EpistemicCommit}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
