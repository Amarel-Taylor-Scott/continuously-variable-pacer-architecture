"""Dual-PACER simulator: In-Model Prelude-Gated Recurrence + In-Harness 4-Regime Cost/Confidence Router."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from .grid_policy import GridCell, resolve_grid_cell


@dataclass(frozen=True)
class DualPacerWorkload:
    """Domain-agnostic workload profile shared across In-Model and In-Harness PACER layers."""

    workload_id: str
    pinned_brief: str
    prelude_state: tuple[float, ...]
    recurrent_pass_deltas: tuple[tuple[float, ...], ...]
    easy_token_score: float
    router_entropy: float
    evidence_conflict_score: float
    ood_helmholtz_energy: float
    missing_capability_score: float
    syndicated_revisit_ratio: float


@dataclass(frozen=True)
class InModelRecurrenceTrace:
    """Telemetry from Prelude-Gated Recurrence across R0..R3."""

    selected_regime: str
    executed_passes: int
    physical_slice_ratio: float
    host_memory_prefetched: bool
    pass_divergences: tuple[float, ...]
    pass_norms: tuple[float, ...]
    final_divergence: float
    in_model_cost_units: float
    structured_audit_trace: dict[str, Any] | None


@dataclass(frozen=True)
class DualPacerEpisodeReceipt:
    """Unified Dual-PACER execution receipt with continuous 0-100 analog calibration."""

    workload_id: str
    routing_couple_mode: str
    cell_digest: str
    in_model_regime: str
    in_harness_regime: str
    executed_passes: int
    total_compute_cost_units: float
    confidence_0_100: float
    contention_0_100: float
    usable_confidence_floor_0_100: float
    confidence_margin_vs_floor: float
    meets_usable_confidence_floor: bool
    calibration_band: str
    accepted_verified: bool
    pinned_brief_reanchored: bool
    structured_audit_trace: dict[str, Any] | None
    receipt_sha256: str


@dataclass(frozen=True)
class ParetoCandidateEvaluation:
    """Aggregated cost, analog confidence, and Pareto dominance record for one GridCell."""

    label: str
    routing_couple_mode: str
    cell_digest: str
    workloads_evaluated: int
    accepted_verified_count: int
    acceptance_ratio: float
    total_compute_cost_units: float
    mean_compute_cost_units: float
    cost_per_accepted_task: float | None
    mean_confidence_0_100: float
    mean_contention_0_100: float
    pareto_optimal: bool = False


@dataclass
class DualPacerGridLedger:
    """Tracks GridCell lifecycle stages and detects saturated axis boundaries for +1 auto-expansion."""

    lifecycle_stages: tuple[str, ...]
    records: dict[str, list[str]] = field(default_factory=dict)

    def advance(self, cell: GridCell, target_stage: str) -> tuple[str, ...]:
        if target_stage not in self.lifecycle_stages:
            raise ValueError(f"Unknown lifecycle stage: {target_stage!r}")
        history = self.records.setdefault(cell.digest, [self.lifecycle_stages[0]])
        current_idx = self.lifecycle_stages.index(history[-1])
        target_idx = self.lifecycle_stages.index(target_stage)
        if target_idx > current_idx + 1:
            raise ValueError(
                f"Cannot skip lifecycle stages from {history[-1]!r} to {target_stage!r}; "
                f"expected {self.lifecycle_stages[current_idx + 1]!r}."
            )
        if target_idx == current_idx + 1:
            history.append(target_stage)
        return tuple(history)

    def is_promoted(self, cell: GridCell) -> bool:
        history = self.records.get(cell.digest, [])
        return bool(history and history[-1] == self.lifecycle_stages[-1])


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _clamp_analog(value: float, scale_max: float) -> float:
    return max(0.0, min(scale_max, float(value)))


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in vec))


def _l2_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    length = min(len(vec_a), len(vec_b))
    sq = sum((float(vec_a[i]) - float(vec_b[i])) * (float(vec_a[i]) - float(vec_b[i])) for i in range(length))
    return math.sqrt(sq)


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def select_in_model_target_regime(workload: DualPacerWorkload, cell: GridCell) -> str:
    """Resolve initial In-Model regime (R0..R3) from grid-governed thresholds and coupling mode."""
    cfg = cell.values
    mode = str(cfg["routing_couple_mode"])
    if mode in ("static_single_pass", "in_harness_only"):
        return "R0_STATIC_FULL"
    if mode == "uniform_recurrent":
        return "R2_UNIFORM_RECURRENT"

    easy = _clamp_unit(workload.easy_token_score)
    entropy = max(0.0, float(workload.router_entropy))
    conflict = _clamp_unit(workload.evidence_conflict_score)
    ood = _clamp_unit(workload.ood_helmholtz_energy)

    if conflict >= float(cfg["conflict_high_threshold"]) or ood > float(cfg["ood_energy_threshold"]):
        return "R3"
    if (
        easy >= float(cfg["r0_easy_score_threshold"])
        and entropy <= float(cfg["r0_entropy_ceiling"])
        and conflict < float(cfg["conflict_mid_threshold"])
    ):
        return "R0"
    if conflict >= float(cfg["conflict_mid_threshold"]) or entropy > float(cfg["r0_entropy_ceiling"]):
        return "R2"
    return "R1"


def simulate_prelude_gated_recurrence(
    workload: DualPacerWorkload,
    cell: GridCell,
) -> InModelRecurrenceTrace:
    """Execute Prelude-Gated Recurrence with physical slice accounting and bridge norm clamping."""
    cfg = cell.values
    eps = float(cfg["numerical_epsilon"])
    anchor_w = _clamp_unit(float(cfg["bridge_prelude_anchor_weight"]))
    growth_cap = float(cfg["norm_growth_cap"])
    digits = int(cfg["round_digits"])

    initial_regime = select_in_model_target_regime(workload, cell)

    if initial_regime == "R0_STATIC_FULL":
        target_passes = 1
        slice_ratio = 1.0
        null_discount = 0.0
    elif initial_regime == "R2_UNIFORM_RECURRENT":
        target_passes = int(cfg["r2_max_passes"])
        slice_ratio = 1.0
        null_discount = 0.0
    elif initial_regime == "R0":
        target_passes = int(cfg["r0_max_passes"])
        slice_ratio = float(cfg["r0_physical_slice_ratio"])
        null_discount = float(cfg["r0_null_expert_discount"])
    elif initial_regime == "R1":
        target_passes = int(cfg["r1_max_passes"])
        slice_ratio = 1.0
        null_discount = 0.0
    elif initial_regime == "R2":
        target_passes = int(cfg["r2_max_passes"])
        slice_ratio = 1.0
        null_discount = 0.0
    else:
        target_passes = int(cfg["r3_max_passes"])
        slice_ratio = 1.0
        null_discount = 0.0

    prelude = tuple(float(x) for x in workload.prelude_state)
    prev_state = prelude
    divergences: list[float] = []
    norms: list[float] = []
    active_regime = initial_regime
    executed = 0

    deltas = workload.recurrent_pass_deltas
    for pass_idx in range(target_passes):
        executed += 1
        delta_vec = deltas[pass_idx % len(deltas)] if deltas else tuple(0.0 for _ in prelude)
        raw_core = tuple(
            prev_state[i] + float(delta_vec[i % len(delta_vec)]) * slice_ratio
            for i in range(len(prelude))
        )
        bridged = tuple(
            (1.0 - anchor_w) * raw_core[i] + anchor_w * prelude[i]
            for i in range(len(prelude))
        )
        prev_norm = _l2_norm(prev_state)
        cand_norm = _l2_norm(bridged)
        clamp_scale = min(1.0, (growth_cap * max(prev_norm, eps)) / (cand_norm + eps))
        clamped = tuple(val * clamp_scale for val in bridged)

        div = _l2_distance(clamped, prev_state) / (max(prev_norm, eps))
        divergences.append(round(div, digits))
        norms.append(round(_l2_norm(clamped), digits))
        prev_state = clamped

        if active_regime in ("R1", "R2") and pass_idx + 1 >= int(cfg["r1_max_passes"]):
            if (
                div < float(cfg["delta_halt_threshold"])
                and _clamp_unit(workload.evidence_conflict_score) < float(cfg["conflict_mid_threshold"])
            ):
                break

    final_div = divergences[-1] if divergences else 0.0
    if (
        active_regime in ("R1", "R2")
        and final_div >= float(cfg["delta_nonconvergent_threshold"])
    ):
        active_regime = "R3"

    prefetch = active_regime in ("R2", "R3")
    base_cost = float(cfg["prelude_coda_base_cost_units"])
    per_pass_cost = float(cfg["core_pass_full_cost_units"]) * slice_ratio * (1.0 - null_discount)
    prefetch_cost = float(cfg["host_memory_prefetch_cost_units"]) if prefetch else 0.0
    in_model_cost = round(base_cost + float(executed) * per_pass_cost + prefetch_cost, digits)

    audit_trace: dict[str, Any] | None = None
    if active_regime == "R3":
        audit_trace = {
            "workload_id": workload.workload_id,
            "pinned_brief_digest": hashlib.sha256(workload.pinned_brief.encode("utf-8")).hexdigest(),
            "regime": active_regime,
            "executed_passes": executed,
            "conflict_flagged": bool(
                _clamp_unit(workload.evidence_conflict_score) >= float(cfg["conflict_high_threshold"])
            ),
            "ood_flagged": bool(
                _clamp_unit(workload.ood_helmholtz_energy) > float(cfg["ood_energy_threshold"])
            ),
            "nonconvergent_flagged": bool(final_div >= float(cfg["delta_nonconvergent_threshold"])),
            "pass_divergences": list(divergences),
        }

    return InModelRecurrenceTrace(
        selected_regime=active_regime,
        executed_passes=executed,
        physical_slice_ratio=slice_ratio,
        host_memory_prefetched=prefetch,
        pass_divergences=tuple(divergences),
        pass_norms=tuple(norms),
        final_divergence=final_div,
        in_model_cost_units=in_model_cost,
        structured_audit_trace=audit_trace,
    )


def select_in_harness_regime(
    workload: DualPacerWorkload,
    in_model_trace: InModelRecurrenceTrace,
    remaining_budget: float,
    cell: GridCell,
) -> tuple[str, float]:
    """Select In-Harness regime (H-R0..H-R3) under shared task profile and remaining budget."""
    cfg = cell.values
    mode = str(cfg["routing_couple_mode"])
    r0_cost = float(cfg["harness_r0_cost_units"])
    if mode in ("static_single_pass", "uniform_recurrent", "in_model_only"):
        return "H-R0", r0_cost

    conflict = _clamp_unit(workload.evidence_conflict_score)
    ood = _clamp_unit(workload.ood_helmholtz_energy)
    missing = _clamp_unit(workload.missing_capability_score)

    r1_cost = float(cfg["harness_r1_cost_units"])
    r2_cost = float(cfg["harness_r2_cost_units"])
    r3_cost = float(cfg["harness_r3_cost_units"])

    if ood > float(cfg["ood_energy_threshold"]):
        return "H-R3", min(r3_cost, max(0.0, remaining_budget))

    if (
        conflict >= float(cfg["conflict_mid_threshold"])
        or missing >= float(cfg["missing_capability_reconcile_threshold"])
        or in_model_trace.selected_regime == "R3"
    ):
        if remaining_budget >= r2_cost and conflict < float(cfg["conflict_high_threshold"]):
            return "H-R2", r2_cost
        if remaining_budget >= r2_cost and in_model_trace.structured_audit_trace is not None:
            return "H-R2", r2_cost
        return "H-R3", min(r3_cost, max(0.0, remaining_budget))

    if missing >= float(cfg["missing_capability_verify_threshold"]):
        if remaining_budget >= r1_cost:
            return "H-R1", r1_cost
        return "H-R3", min(r3_cost, max(0.0, remaining_budget))

    return "H-R0", min(r0_cost, max(0.0, remaining_budget))


def run_dual_pacer_episode(
    workload: DualPacerWorkload,
    cell: GridCell,
) -> DualPacerEpisodeReceipt:
    """Run coupled In-Model + In-Harness Dual-PACER episode with 0-100 analog calibration."""
    cfg = cell.values
    scale_max = float(cfg["analog_scale_max"])
    usable_floor = float(cfg["usable_confidence_floor_0_100"])
    digits = int(cfg["round_digits"])
    budget = float(cfg["total_compute_budget_units"])

    model_trace = simulate_prelude_gated_recurrence(workload, cell)
    rem_budget = max(0.0, budget - model_trace.in_model_cost_units)
    harness_regime, harness_cost = select_in_harness_regime(workload, model_trace, rem_budget, cell)
    total_cost = round(model_trace.in_model_cost_units + harness_cost, digits)

    conflict = _clamp_unit(workload.evidence_conflict_score)
    ood = _clamp_unit(workload.ood_helmholtz_energy)
    missing = _clamp_unit(workload.missing_capability_score)
    revisit = _clamp_unit(workload.syndicated_revisit_ratio)
    easy = _clamp_unit(workload.easy_token_score)

    base_signal = scale_max * (
        easy * (1.0 - missing * float(cfg["conflict_contention_penalty_weight"]))
    )
    extra_passes = max(0, model_trace.executed_passes - 1)
    model_gain = float(extra_passes) * float(cfg["in_model_pass_confidence_gain_0_100"])
    if model_trace.host_memory_prefetched:
        model_gain = model_gain + float(cfg["in_model_pass_confidence_gain_0_100"])

    if harness_regime == "H-R1":
        harness_gain = float(cfg["harness_verify_confidence_gain_0_100"])
    elif harness_regime == "H-R2":
        harness_gain = float(cfg["harness_reconcile_confidence_gain_0_100"])
    else:
        harness_gain = 0.0

    lineage_discount = (
        1.0
        if harness_regime in ("H-R1", "H-R2")
        else (1.0 - revisit * float(cfg["lineage_revisit_penalty_weight"]))
    )

    raw_contention = scale_max * max(conflict, ood)
    if harness_regime == "H-R2" and ood <= float(cfg["ood_energy_threshold"]):
        residual_contention = raw_contention * (1.0 - float(cfg["conflict_contention_penalty_weight"]))
    else:
        residual_contention = raw_contention

    unreconciled_pen = (
        float(cfg["unreconciled_conflict_penalty_0_100"])
        if (conflict >= float(cfg["conflict_mid_threshold"]) and harness_regime not in ("H-R2", "H-R3"))
        else 0.0
    )

    raw_conf = (base_signal + model_gain + harness_gain) * lineage_discount - (
        residual_contention * float(cfg["conflict_contention_penalty_weight"])
    ) - unreconciled_pen

    conf_0_100 = round(_clamp_analog(raw_conf, scale_max), digits)
    cont_0_100 = round(_clamp_analog(residual_contention, scale_max), digits)
    margin = round(conf_0_100 - usable_floor, digits)
    within_budget = total_cost <= budget
    meets_floor = bool(
        within_budget
        and harness_regime != "H-R3"
        and ood <= float(cfg["ood_energy_threshold"])
        and conf_0_100 >= usable_floor
    )

    if harness_regime == "H-R3" or ood > float(cfg["ood_energy_threshold"]):
        band = "calibrated_abstention_escalated"
    elif meets_floor:
        band = "usable_above_floor"
    else:
        band = "below_usable_floor_retained"

    reanchored = harness_regime in ("H-R2", "H-R3") or model_trace.selected_regime == "R3"

    body = {
        "workload_id": workload.workload_id,
        "routing_couple_mode": str(cfg["routing_couple_mode"]),
        "cell_digest": cell.digest,
        "in_model_regime": model_trace.selected_regime,
        "in_harness_regime": harness_regime,
        "executed_passes": model_trace.executed_passes,
        "total_compute_cost_units": total_cost,
        "confidence_0_100": conf_0_100,
        "contention_0_100": cont_0_100,
        "usable_confidence_floor_0_100": round(usable_floor, digits),
        "confidence_margin_vs_floor": margin,
        "meets_usable_confidence_floor": meets_floor,
        "calibration_band": band,
        "accepted_verified": meets_floor,
        "pinned_brief_reanchored": reanchored,
    }
    return DualPacerEpisodeReceipt(
        **body,
        structured_audit_trace=model_trace.structured_audit_trace,
        receipt_sha256=_canonical_sha256(body),
    )


def evaluate_pareto_frontier(
    workloads: Sequence[DualPacerWorkload],
    candidates: Sequence[tuple[str, GridCell]],
) -> list[ParetoCandidateEvaluation]:
    """Evaluate candidate GridCells on Cost per Accepted Task and identify the Pareto frontier."""
    if not candidates:
        return []

    raw_rows: list[ParetoCandidateEvaluation] = []
    for label, cell in candidates:
        digits = int(cell.values["round_digits"])
        receipts = [run_dual_pacer_episode(w, cell) for w in workloads]
        count = len(receipts)
        accepted = sum(1 for r in receipts if r.accepted_verified)
        total_cost = round(sum(r.total_compute_cost_units for r in receipts), digits)
        mean_cost = round(total_cost / float(max(count, 1)), digits)
        acc_ratio = round(float(accepted) / float(max(count, 1)), digits)
        cpat = round(total_cost / float(accepted), digits) if accepted > 0 else None
        mean_conf = round(
            sum(r.confidence_0_100 for r in receipts) / float(max(count, 1)),
            digits,
        )
        mean_cont = round(
            sum(r.contention_0_100 for r in receipts) / float(max(count, 1)),
            digits,
        )
        raw_rows.append(
            ParetoCandidateEvaluation(
                label=label,
                routing_couple_mode=str(cell.values["routing_couple_mode"]),
                cell_digest=cell.digest,
                workloads_evaluated=count,
                accepted_verified_count=accepted,
                acceptance_ratio=acc_ratio,
                total_compute_cost_units=total_cost,
                mean_compute_cost_units=mean_cost,
                cost_per_accepted_task=cpat,
                mean_confidence_0_100=mean_conf,
                mean_contention_0_100=mean_cont,
                pareto_optimal=False,
            )
        )

    evaluated: list[ParetoCandidateEvaluation] = []
    for idx, cand in enumerate(raw_rows):
        dominated = False
        for other_idx, other in enumerate(raw_rows):
            if idx == other_idx:
                continue
            no_worse = (
                other.acceptance_ratio >= cand.acceptance_ratio
                and other.mean_confidence_0_100 >= cand.mean_confidence_0_100
                and other.total_compute_cost_units <= cand.total_compute_cost_units
            )
            strictly_better = (
                other.acceptance_ratio > cand.acceptance_ratio
                or other.mean_confidence_0_100 > cand.mean_confidence_0_100
                or other.total_compute_cost_units < cand.total_compute_cost_units
            )
            if no_worse and strictly_better:
                dominated = True
                break
        evaluated.append(
            ParetoCandidateEvaluation(
                label=cand.label,
                routing_couple_mode=cand.routing_couple_mode,
                cell_digest=cand.cell_digest,
                workloads_evaluated=cand.workloads_evaluated,
                accepted_verified_count=cand.accepted_verified_count,
                acceptance_ratio=cand.acceptance_ratio,
                total_compute_cost_units=cand.total_compute_cost_units,
                mean_compute_cost_units=cand.mean_compute_cost_units,
                cost_per_accepted_task=cand.cost_per_accepted_task,
                mean_confidence_0_100=cand.mean_confidence_0_100,
                mean_contention_0_100=cand.mean_contention_0_100,
                pareto_optimal=not dominated,
            )
        )
    return evaluated


def detect_saturated_grid_axes(grid_path: Path, cell: GridCell) -> tuple[str, ...]:
    """Identify integer_range or float_range axes sitting at their upper grid ceiling."""
    payload = json.loads(grid_path.read_text(encoding="utf-8"))
    saturated: list[str] = []
    for axis_name, spec in payload["axes"].items():
        kind = spec["kind"]
        if kind in ("integer_range", "float_range"):
            high = float(spec["high"])
            low = float(spec["low"])
            if high > low and float(cell.values[axis_name]) >= high:
                saturated.append(axis_name)
    return tuple(sorted(saturated))


def auto_expand_grid_payload(grid_path: Path, saturated_axes: Sequence[str]) -> dict[str, Any]:
    """Produce a next-generation NodeGrid payload expanding saturated upper bounds."""
    payload = json.loads(grid_path.read_text(encoding="utf-8"))
    base_cell = resolve_grid_cell(grid_path)
    step_inc = int(base_cell.values["expansion_step_increment"])
    payload["generation"] = int(payload["generation"]) + 1
    for axis_name in saturated_axes:
        spec = payload["axes"].get(axis_name)
        if not spec:
            continue
        if spec["kind"] == "integer_range":
            spec["high"] = int(spec["high"]) + step_inc
        elif spec["kind"] == "float_range":
            span = max(float(spec["high"]) - float(spec["low"]), 1.0)
            spec["high"] = float(spec["high"]) + span
    return payload
