"""Layer 1: Canonical Epistemic Epoch Digest (EED), SportContract, & Monotonic Epoch Ledger.

Implements:
- RFC-8785-style sorted-key compact UTF-8 JSON canonicalization.
- Frozen IEEE-754 half-to-even `round_finite(val, ndigits)` field precision table
  (`-0.0 -> 0.0`, `NaN/Inf -> None`).
- Length-prefixed byte framing `uint32_be(len(b_i)) || b_i` for collision-free SHA-256 EED.
- Declarative `SportContract` YAML loading & hashing (`sport_contract_sha256`).
- Monotonic `(video_id, epoch_seq)` `EpochLedger` with tamper verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import threading
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import yaml

SCHEMA_VERSION = "epistemic_commit.v1"

# Frozen field-precision table (FINAL_PROPOSAL.md §2 Layer 1)
FIELD_PRECISION_TABLE: dict[str, int] = {
    "x_2d": 1,
    "y_2d": 1,
    "pos_3d_m": 3,
    "speed_kmh": 2,
    "raw_speed_kmh": 2,
    "mean_speed_kmh": 2,
    "reproj_err_px": 2,
    "fps": 2,
    "s_court": 4,
    "t_sec": 3,
    "confidence": 3,
}

# Non-epistemic wall-clock/logging fields excluded from canonical EED hash for idempotency
NON_EPISTEMIC_KEYS: frozenset[str] = frozenset(
    {
        "wall_clock_ts",
        "created_at",
        "updated_at",
        "request_id",
        "latency_ms",
        "host",
        "trace_id",
    }
)


class EpochViolationError(RuntimeError):
    """Raised on non-monotonic epoch transition or tampered EED."""


def round_finite(val: Any, ndigits: int) -> Optional[float]:
    """IEEE-754 half-to-even rounding with `-0.0 -> 0.0` and `NaN/Inf -> None`."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if f == 0.0:
        return 0.0
    q = Decimal(10) ** (-int(ndigits))
    # Convert from exact binary float via Decimal.from_float for deterministic half-to-even
    rounded = float(Decimal.from_float(f).quantize(q, rounding=ROUND_HALF_EVEN))
    return 0.0 if rounded == 0.0 else rounded


def _canonicalize_value(val: Any, field_name: Optional[str] = None) -> Any:
    """Recursively normalize floats, strip non-epistemic wall-clock keys, sort dict keys."""
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        nd = FIELD_PRECISION_TABLE.get(field_name or "", 4)
        return round_finite(val, nd)
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(item, field_name=field_name) for item in val]
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k in sorted(val.keys(), key=lambda x: str(x)):
            ks = str(k)
            if ks in NON_EPISTEMIC_KEYS:
                continue
            out[ks] = _canonicalize_value(val[k], field_name=ks)
        return out
    # Fallback for numpy scalars / Path / custom objects
    if hasattr(val, "item") and callable(val.item):
        return _canonicalize_value(val.item(), field_name=field_name)
    return str(val)


def canonical_json_bytes(obj: Any) -> bytes:
    """RFC-8785-style sorted-key compact UTF-8 JSON bytes."""
    normalized = _canonicalize_value(obj)
    text = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def len_frame(*parts: bytes | str) -> bytes:
    """Length-prefixed byte framing: concat(uint32_be(len(b_i)) || b_i).

    Prevents boundary-ambiguity collisions such as ('ab', 'c') vs ('a', 'bc').
    """
    chunks: list[bytes] = []
    for p in parts:
        b = p.encode("utf-8") if isinstance(p, str) else bytes(p)
        chunks.append(struct.pack(">I", len(b)))
        chunks.append(b)
    return b"".join(chunks)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonicalize_graph(graph: Mapping[str, Any]) -> dict[str, Any]:
    """Extract & canonicalize all epistemic fields of a MatchAnalysisGraph.

    Excludes wall-clock timestamps and transient UI metadata while retaining every
    calibration, bounce, arc, hit, stroke, and tactical summary fact.
    """
    video_meta = graph.get("video_meta") or {}
    calib = graph.get("table_calibration") or graph.get("court_calibration") or {}
    bounces = sorted(
        list(graph.get("bounces") or []),
        key=lambda b: (int(b.get("frame_id", 0)), int(b.get("bounce_id", 0))),
    )
    arcs = sorted(
        list(graph.get("arcs") or []),
        key=lambda a: (int(a.get("start_frame", 0)), int(a.get("arc_id", 0))),
    )
    strokes = sorted(
        list(graph.get("strokes") or []),
        key=lambda s: int(s.get("hit_frame", s.get("frame", 0)) or 0),
    )

    epistemic_payload = {
        "schema_version": str(graph.get("schema_version") or "1.0.0"),
        "sport": str(graph.get("sport") or "table_tennis"),
        "video_id": str(video_meta.get("video_id") or graph.get("video_id") or ""),
        "fps": video_meta.get("fps", graph.get("fps", 25.0)),
        "total_frames": int(video_meta.get("total_frames", graph.get("total_frames", 0)) or 0),
        "calibration": {
            "certified": bool(calib.get("certified", not bool(calib.get("is_fallback_bbox", False)))),
            "calib_status": str(calib.get("calib_status") or ("CERTIFIED" if not calib.get("is_fallback_bbox") else "CALIB_UNAVAILABLE")),
            "s_court": calib.get("s_court"),
            "ambiguity_flag": int(calib.get("ambiguity_flag", 0) or 0),
            "reproj_err_px": calib.get("reproj_err_px"),
            "calib_method": str(calib.get("calib_method") or ""),
            "homography": calib.get("homography"),
            "shot_epoch": int(calib.get("shot_epoch", 0) or 0),
        },
        "physics_confidence": str(
            (graph.get("metadata") or {}).get("physics_confidence")
            or graph.get("physics_confidence")
            or "medium"
        ).lower(),
        "bounces": [
            {
                "bounce_id": int(b.get("bounce_id", idx)),
                "frame_id": int(b.get("frame_id", 0)),
                "x_2d": b.get("x_2d"),
                "y_2d": b.get("y_2d"),
                "pos_3d_m": b.get("pos_3d_m"),
                "side": str(b.get("side") or ""),
                "zone_code": str(b.get("zone_code") or b.get("zone_9grid") or ""),
                "zone_cn": str(b.get("zone_cn") or ""),
                "zone_id": b.get("zone_id", b.get("physics_zone_9grid_id")),
                "hawkeye_verdict": str(b.get("hawkeye_verdict") or "UNKNOWN"),
                "on_table": bool(b.get("on_table", True)),
            }
            for idx, b in enumerate(bounces)
        ],
        "arcs": [
            {
                "arc_id": int(a.get("arc_id", idx + 1)),
                "start_frame": int(a.get("start_frame", 0)),
                "end_frame": int(a.get("end_frame", 0)),
                "from_side": str(a.get("from_side") or ""),
                "to_side": str(a.get("to_side") or ""),
                "segment_type": str(a.get("segment_type") or ""),
                "arc_kind": str(a.get("arc_kind") or ""),
                "n_obs": int(a.get("n_obs", 0) or 0),
                "reproj_err_px": a.get("reproj_err_px"),
                "speed_reliable": bool(a.get("speed_reliable", False)),
                "speed_kmh": a.get("speed_kmh") if a.get("speed_reliable", False) else None,
                "mean_speed_kmh": a.get("mean_speed_kmh") if a.get("speed_reliable", False) else None,
                "ball_speed_kmh": a.get("ball_speed_kmh") if a.get("speed_reliable", False) else None,
                "raw_speed_kmh": a.get("raw_speed_kmh"),
                "raw_ball_speed_kmh": a.get("raw_ball_speed_kmh"),
                "physics_confidence": str(a.get("physics_confidence") or "low").lower(),
            }
            for idx, a in enumerate(arcs)
        ],
        "strokes": [
            {
                "hit_frame": int(s.get("hit_frame", s.get("frame", 0)) or 0),
                "bounce_frame": s.get("bounce_frame"),
                "side": str(s.get("side") or ""),
                "zone_code": str(s.get("zone_code") or s.get("zone_9grid") or ""),
                "speed_reliable": bool(s.get("speed_reliable", False)),
                "speed_kmh": s.get("speed_kmh", s.get("ball_speed_kmh")) if s.get("speed_reliable", False) else None,
                "raw_speed_kmh": s.get("raw_speed_kmh", s.get("raw_ball_speed_kmh")),
            }
            for s in strokes
        ],
        "tactical_stats": graph.get("tactical_stats") or {},
    }
    return _canonicalize_value(epistemic_payload)


def compute_graph_sha256(graph: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over all epistemic facts of a match graph."""
    return sha256_hex(canonical_json_bytes(canonicalize_graph(graph)))


@dataclass(frozen=True)
class ZoneSpec:
    zone_id: int
    code: str
    label_cn: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class SportContract:
    contract_version: str
    sport: str
    display_name: str
    regime: int
    certicourt_grammar_id: str
    court_dims: dict[str, float]
    calibration_policy: dict[str, Any]
    physical_bounds: dict[str, float]
    epistemic_bans: dict[str, Any]
    zones: tuple[ZoneSpec, ...]
    contract_sha256: str

    def resolve_zone(self, raw_label: str) -> Optional[ZoneSpec]:
        key = str(raw_label or "").strip().lower()
        if not key:
            return None
        for z in self.zones:
            if key == z.code.lower() or key == z.label_cn.lower():
                return z
            for alias in z.aliases:
                if key == alias.lower():
                    return z
        return None

    def all_zone_patterns(self) -> list[tuple[str, ZoneSpec]]:
        pairs: list[tuple[str, ZoneSpec]] = []
        for z in self.zones:
            pairs.append((z.label_cn, z))
            pairs.append((z.code, z))
            for a in z.aliases:
                pairs.append((a, z))
        # Longest first to prevent partial prefix matching
        pairs.sort(key=lambda item: len(item[0]), reverse=True)
        return pairs


def load_sport_contract(sport_or_path: str | Path) -> SportContract:
    p = Path(sport_or_path)
    if not p.exists():
        # Resolve relative to systems_paper/configs/sports/
        repo_root = Path(__file__).resolve().parents[2]
        p = repo_root / "configs" / "sports" / f"{sport_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"SportContract YAML not found: {sport_or_path} (tried {p})")

    with open(p, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed SportContract YAML (not a mapping): {p}")
    for req in ("sport", "regime", "court_dims", "physical_bounds", "zones"):
        if req not in raw:
            raise ValueError(f"Malformed SportContract YAML missing required field '{req}': {p}")

    zones = tuple(
        ZoneSpec(
            zone_id=int(z["id"]),
            code=str(z["code"]),
            label_cn=str(z["label_cn"]),
            aliases=tuple(str(a) for a in (z.get("aliases") or [])),
        )
        for z in raw["zones"]
    )
    if not zones:
        raise ValueError(f"SportContract YAML must define at least one zone: {p}")

    # Exclude any machine-local path keys from canonical contract digest
    hashable_raw = {k: v for k, v in raw.items() if k != "certicourt_grammar_yaml"}
    contract_sha = sha256_hex(canonical_json_bytes(hashable_raw))
    grammar_id = str(raw.get("certicourt_grammar_id") or raw["sport"]).strip()
    return SportContract(
        contract_version=str(raw.get("contract_version") or "1.0.0"),
        sport=str(raw["sport"]),
        display_name=str(raw.get("display_name") or raw["sport"]),
        regime=int(raw["regime"]),
        certicourt_grammar_id=grammar_id,
        court_dims={k: float(v) for k, v in raw["court_dims"].items()},
        calibration_policy=dict(raw.get("calibration_policy") or {}),
        physical_bounds={k: float(v) for k, v in raw["physical_bounds"].items()},
        epistemic_bans=dict(raw.get("epistemic_bans") or {}),
        zones=zones,
        contract_sha256=contract_sha,
    )


def compute_eed(
    graph_sha256: str,
    sport_contract_sha256: str,
    calib_provider_sha256: str,
    verifier_policy_sha256: str,
    schema_ver: str = SCHEMA_VERSION,
) -> str:
    """Compute canonical length-framed Epistemic Epoch Digest (EED)."""
    framed = len_frame(
        str(graph_sha256).strip(),
        str(sport_contract_sha256).strip(),
        str(calib_provider_sha256).strip(),
        str(verifier_policy_sha256).strip(),
        str(schema_ver).strip(),
    )
    return sha256_hex(framed)


@dataclass(frozen=True)
class EpistemicEnvelope:
    """Immutable epistemic provenance envelope binding all downstream side effects."""

    video_id: str
    sport: str
    epoch_seq: int
    graph_sha256: str
    sport_contract_sha256: str
    calib_provider_sha256: str
    verifier_policy_sha256: str
    schema_ver: str
    eed: str
    calib_status: str = "CERTIFIED"  # CERTIFIED | CALIB_UNAVAILABLE | ESCALATED_GPU
    uncertainty_state: str = "CALIBRATED"  # CALIBRATED | DEGRADED | ABSTAIN

    @classmethod
    def build(
        cls,
        *,
        video_id: str,
        sport: str,
        epoch_seq: int,
        graph_sha256: str,
        sport_contract_sha256: str,
        calib_provider_sha256: str,
        verifier_policy_sha256: str,
        schema_ver: str = SCHEMA_VERSION,
        calib_status: str = "CERTIFIED",
        uncertainty_state: str = "CALIBRATED",
    ) -> "EpistemicEnvelope":
        if epoch_seq < 0:
            raise EpochViolationError(f"epoch_seq must be >= 0, got {epoch_seq}")
        eed = compute_eed(
            graph_sha256=graph_sha256,
            sport_contract_sha256=sport_contract_sha256,
            calib_provider_sha256=calib_provider_sha256,
            verifier_policy_sha256=verifier_policy_sha256,
            schema_ver=schema_ver,
        )
        return cls(
            video_id=str(video_id),
            sport=str(sport),
            epoch_seq=int(epoch_seq),
            graph_sha256=str(graph_sha256),
            sport_contract_sha256=str(sport_contract_sha256),
            calib_provider_sha256=str(calib_provider_sha256),
            verifier_policy_sha256=str(verifier_policy_sha256),
            schema_ver=str(schema_ver),
            eed=eed,
            calib_status=str(calib_status),
            uncertainty_state=str(uncertainty_state),
        )

    def verify_integrity(self) -> bool:
        expected = compute_eed(
            graph_sha256=self.graph_sha256,
            sport_contract_sha256=self.sport_contract_sha256,
            calib_provider_sha256=self.calib_provider_sha256,
            verifier_policy_sha256=self.verifier_policy_sha256,
            schema_ver=self.schema_ver,
        )
        return expected == self.eed


class EpochLedger:
    """Thread-safe monotonic epoch ledger per video_id enforcing tamper-free EED transitions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, EpistemicEnvelope] = {}
        self._history: dict[str, list[EpistemicEnvelope]] = {}

    def commit(self, env: EpistemicEnvelope) -> EpistemicEnvelope:
        if not env.verify_integrity():
            raise EpochViolationError(f"Tampered EED detected for video_id={env.video_id}")
        with self._lock:
            cur = self._active.get(env.video_id)
            if cur is not None:
                if env.epoch_seq < cur.epoch_seq:
                    raise EpochViolationError(
                        f"Non-monotonic epoch regression for {env.video_id}: {env.epoch_seq} < {cur.epoch_seq}"
                    )
                if env.epoch_seq == cur.epoch_seq and env.eed != cur.eed:
                    raise EpochViolationError(
                        f"Conflicting EED at identical epoch {env.epoch_seq} for {env.video_id}"
                    )
                if env.epoch_seq == cur.epoch_seq and env.eed == cur.eed:
                    return cur
            self._active[env.video_id] = env
            self._history.setdefault(env.video_id, []).append(env)
            return env

    def current(self, video_id: str) -> Optional[EpistemicEnvelope]:
        with self._lock:
            return self._active.get(video_id)

    def history(self, video_id: str) -> list[EpistemicEnvelope]:
        with self._lock:
            return list(self._history.get(video_id, []))
