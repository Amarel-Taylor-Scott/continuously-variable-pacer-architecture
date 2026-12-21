"""Unit tests for Dual-PACER Prelude-Gated Recurrence, 4-Regime Harness Router, and Pareto Frontier."""
from __future__ import annotations

from pathlib import Path
import pytest

from adaptive_loop import (
    DualPacerGridLedger,
    DualPacerWorkload,
    auto_expand_grid_payload,
    detect_saturated_grid_axes,
    evaluate_pareto_frontier,
    resolve_grid_cell,
    run_dual_pacer_episode,
    simulate_prelude_gated_recurrence,
)

ROOT = Path(__file__).resolve().parents[1]
DUAL_GRID = ROOT / "config/dual_pacer_recursive_grid.json"


def _make_suite() -> list[DualPacerWorkload]:
    return [
        DualPacerWorkload(
            workload_id="W-EASY-01",
            pinned_brief="Routine deterministic record summary.",
            prelude_state=(0.7, 0.5, 0.4, 0.6),
            recurrent_pass_deltas=((0.02, 0.01, -0.01, 0.01),),
            easy_token_score=0.90,
            router_entropy=0.12,
            evidence_conflict_score=0.05,
            ood_helmholtz_energy=0.15,
            missing_capability_score=0.05,
            syndicated_revisit_ratio=0.0,
        ),
        DualPacerWorkload(
            workload_id="W-EASY-02",
            pinned_brief="Low-entropy single-pass lookup.",
            prelude_state=(0.6, 0.6, 0.5, 0.5),
            recurrent_pass_deltas=((0.01, -0.01, 0.01, 0.0),),
            easy_token_score=0.86,
            router_entropy=0.18,
            evidence_conflict_score=0.08,
            ood_helmholtz_energy=0.18,
            missing_capability_score=0.10,
            syndicated_revisit_ratio=0.10,
        ),
        DualPacerWorkload(
            workload_id="W-VERIFY-03",
            pinned_brief="Single-hop external specification verification.",
            prelude_state=(0.5, 0.4, 0.5, 0.4),
            recurrent_pass_deltas=((0.04, 0.03, -0.02, 0.02), (0.01, 0.0, 0.01, 0.0)),
            easy_token_score=0.74,
            router_entropy=0.28,
            evidence_conflict_score=0.14,
            ood_helmholtz_energy=0.22,
            missing_capability_score=0.35,
            syndicated_revisit_ratio=0.40,
        ),
        DualPacerWorkload(
            workload_id="W-MULTIHOP-04",
            pinned_brief="Multi-hop cross-document discrepancy reconciliation.",
            prelude_state=(0.55, 0.45, 0.35, 0.50),
            recurrent_pass_deltas=(
                (0.12, -0.08, 0.10, 0.06),
                (0.05, 0.03, -0.04, 0.02),
                (0.02, 0.01, 0.01, -0.01),
            ),
            easy_token_score=0.72,
            router_entropy=0.42,
            evidence_conflict_score=0.44,
            ood_helmholtz_energy=0.28,
            missing_capability_score=0.64,
            syndicated_revisit_ratio=0.55,
        ),
        DualPacerWorkload(
            workload_id="W-OOD-05",
            pinned_brief="Out-of-distribution corrupted telemetry packet.",
            prelude_state=(0.3, 0.2, 0.25, 0.15),
            recurrent_pass_deltas=(
                (0.45, -0.40, 0.38, -0.35),
                (-0.42, 0.39, -0.36, 0.31),
                (0.40, -0.37, 0.35, -0.30),
                (-0.38, 0.36, -0.34, 0.29),
            ),
            easy_token_score=0.32,
            router_entropy=0.76,
            evidence_conflict_score=0.78,
            ood_helmholtz_energy=0.89,
            missing_capability_score=0.80,
            syndicated_revisit_ratio=0.20,
        ),
    ]


def test_r0_fast_exit_physical_slice_reduces_cost_and_meets_70_floor():
    cell = resolve_grid_cell(DUAL_GRID)
    easy_workload = _make_suite()[0]
    trace = simulate_prelude_gated_recurrence(easy_workload, cell)
    assert trace.selected_regime == "R0"
    assert trace.executed_passes == 1
    assert trace.physical_slice_ratio == 0.5
    assert trace.host_memory_prefetched is False
    assert trace.structured_audit_trace is None

    receipt = run_dual_pacer_episode(easy_workload, cell)
    assert receipt.in_model_regime == "R0"
    assert receipt.in_harness_regime == "H-R0"
    assert receipt.usable_confidence_floor_0_100 == 70.0
    assert receipt.confidence_0_100 >= 70.0
    assert receipt.meets_usable_confidence_floor is True
    assert receipt.calibration_band == "usable_above_floor"
    assert len(receipt.receipt_sha256) == 64


def test_r2_and_hr2_reconcile_multihop_conflict_with_prefetch_and_reanchoring():
    cell = resolve_grid_cell(DUAL_GRID)
    multihop_workload = _make_suite()[3]
    receipt = run_dual_pacer_episode(multihop_workload, cell)
    assert receipt.in_model_regime == "R2"
    assert receipt.in_harness_regime == "H-R2"
    assert receipt.executed_passes == 3
    assert receipt.pinned_brief_reanchored is True
    assert receipt.confidence_0_100 >= 70.0
    assert receipt.accepted_verified is True


def test_r3_and_hr3_emit_structured_audit_trace_and_calibrated_abstention_on_ood():
    cell = resolve_grid_cell(DUAL_GRID)
    ood_workload = _make_suite()[4]
    receipt = run_dual_pacer_episode(ood_workload, cell)
    assert receipt.in_model_regime == "R3"
    assert receipt.in_harness_regime == "H-R3"
    assert receipt.structured_audit_trace is not None
    assert receipt.structured_audit_trace["ood_flagged"] is True
    assert receipt.structured_audit_trace["conflict_flagged"] is True
    assert receipt.accepted_verified is False
    assert receipt.calibration_band == "calibrated_abstention_escalated"


def test_norm_growth_clamp_bounds_explosive_recurrent_deltas():
    cell = resolve_grid_cell(DUAL_GRID, {"norm_growth_cap": 1.25})
    explosive = DualPacerWorkload(
        workload_id="W-NORM",
        pinned_brief="Check norm clamp invariant.",
        prelude_state=(1.0, 0.0, 0.0, 0.0),
        recurrent_pass_deltas=((50.0, 50.0, 50.0, 50.0),) * 4,
        easy_token_score=0.4,
        router_entropy=0.6,
        evidence_conflict_score=0.7,
        ood_helmholtz_energy=0.3,
        missing_capability_score=0.4,
        syndicated_revisit_ratio=0.0,
    )
    trace = simulate_prelude_gated_recurrence(explosive, cell)
    assert trace.pass_norms[0] <= 1.251
    for idx in range(1, len(trace.pass_norms)):
        assert trace.pass_norms[idx] <= trace.pass_norms[idx - 1] * 1.251 + 0.001


def test_pareto_frontier_dual_pacer_beats_uniform_recurrent_on_cpat():
    suite = _make_suite()
    candidates = [
        ("H0_static", resolve_grid_cell(DUAL_GRID, {"routing_couple_mode": "static_single_pass"})),
        ("H1_uniform_k3", resolve_grid_cell(DUAL_GRID, {"routing_couple_mode": "uniform_recurrent"})),
        ("H2_in_model", resolve_grid_cell(DUAL_GRID, {"routing_couple_mode": "in_model_only"})),
        ("H3_in_harness", resolve_grid_cell(DUAL_GRID, {"routing_couple_mode": "in_harness_only"})),
        ("H4_dual_pacer", resolve_grid_cell(DUAL_GRID, {"routing_couple_mode": "dual_pacer"})),
    ]
    results = {row.label: row for row in evaluate_pareto_frontier(suite, candidates)}
    dual = results["H4_dual_pacer"]
    uniform = results["H1_uniform_k3"]

    assert dual.pareto_optimal is True
    assert dual.accepted_verified_count >= uniform.accepted_verified_count
    assert dual.mean_confidence_0_100 > uniform.mean_confidence_0_100
    assert dual.cost_per_accepted_task is not None
    assert uniform.cost_per_accepted_task is not None
    assert dual.cost_per_accepted_task < uniform.cost_per_accepted_task


def test_grid_ledger_lifecycle_and_boundary_auto_expansion():
    stages = (
        "represented",
        "applicable",
        "proposed",
        "dispatched",
        "evaluated",
        "verified",
        "promoted",
    )
    cell = resolve_grid_cell(DUAL_GRID, {"r3_max_passes": 8})
    ledger = DualPacerGridLedger(lifecycle_stages=stages)

    with pytest.raises(ValueError):
        ledger.advance(cell, "promoted")

    for stage in stages[1:]:
        ledger.advance(cell, stage)
    assert ledger.is_promoted(cell) is True

    saturated = detect_saturated_grid_axes(DUAL_GRID, cell)
    assert "r3_max_passes" in saturated
    expanded = auto_expand_grid_payload(DUAL_GRID, saturated)
    assert expanded["generation"] == 2
    assert expanded["axes"]["r3_max_passes"]["high"] == 10
