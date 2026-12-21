"""Externalized configuration settings grid loader with runtime clamping and cell digests."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GridCell:
    schema_id: str
    generation: int
    values: dict[str, Any]
    digest: str


def clamp_axis_value(name: str, spec: dict[str, Any], raw_value: Any) -> Any:
    kind = spec["kind"]
    if kind == "integer_range":
        val = int(raw_value)
        return max(int(spec["low"]), min(int(spec["high"]), val))
    if kind == "float_range":
        val = float(raw_value)
        return max(float(spec["low"]), min(float(spec["high"]), val))
    if kind == "boolean":
        return bool(raw_value)
    if kind == "choice":
        if raw_value not in spec["choices"]:
            raise ValueError(f"Unsupported choice for axis {name}: {raw_value!r}")
        return raw_value
    raise ValueError(f"Unsupported axis kind for {name}: {kind!r}")


def resolve_grid_cell(grid_path: Path, overrides: dict[str, Any] | None = None) -> GridCell:
    payload = json.loads(grid_path.read_text(encoding="utf-8"))
    axes = payload["axes"]
    supplied = overrides or {}
    resolved: dict[str, Any] = {}
    for axis_name, spec in axes.items():
        candidate = supplied.get(axis_name, spec["default"])
        resolved[axis_name] = clamp_axis_value(axis_name, spec, candidate)

    if "top_k_experts" in resolved and "expert_pool_size" in resolved:
        if resolved["top_k_experts"] > resolved["expert_pool_size"]:
            resolved["top_k_experts"] = resolved["expert_pool_size"]
    if "local_memory_slots" in resolved and "global_memory_slots" in resolved:
        if resolved["local_memory_slots"] > resolved["global_memory_slots"]:
            resolved["local_memory_slots"] = resolved["global_memory_slots"]
    for lower_key, upper_key in (
        ("r0_max_passes", "r1_max_passes"),
        ("r1_max_passes", "r2_max_passes"),
        ("r2_max_passes", "r3_max_passes"),
        ("conflict_mid_threshold", "conflict_high_threshold"),
        ("delta_halt_threshold", "delta_nonconvergent_threshold"),
        ("missing_capability_verify_threshold", "missing_capability_reconcile_threshold"),
    ):
        if lower_key in resolved and upper_key in resolved:
            if resolved[lower_key] > resolved[upper_key]:
                resolved[lower_key] = resolved[upper_key]

    canonical = json.dumps(
        {
            "schema_id": payload["schema_id"],
            "generation": payload["generation"],
            "values": resolved,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return GridCell(
        schema_id=payload["schema_id"],
        generation=int(payload["generation"]),
        values=resolved,
        digest=hashlib.sha256(canonical).hexdigest(),
    )
