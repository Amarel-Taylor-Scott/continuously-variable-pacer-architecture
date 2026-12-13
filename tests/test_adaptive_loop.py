"""Unit tests for continuously variable PACER controllers, scoring contract, and kaggle-benchmarks adapter."""
from pathlib import Path
from dataclasses import dataclass

from adaptive_loop import (
    AttemptScore,
    EvaluationEnvelope,
    TaskProfile,
    aggregate_equal_weight,
    evaluate_order_sweep,
    generate_matched_draws,
    make_kbench_task,
    resolve_grid_cell,
    run_adaptive_loop,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY_GRID = ROOT / "config/adaptive_policy_grid.json"
EVAL_GRID = ROOT / "config/evaluation_contract_grid.json"


@dataclass
class StubExpert:
    expert_id: str
    unit_cost: float
    base_conf: float
    drift: float

    def execute(self, profile: TaskProfile, pass_index: int, memory: list[str]) -> tuple[float, float, str]:
        conf = min(1.0, self.base_conf + (pass_index - 1) * 0.1)
        return conf, self.drift, f"{self.expert_id}:pass-{pass_index}"


class OrderSensitiveStubModel:
    def prompt(self, text: str) -> str:
        first_record = text.splitlines()[2]
        return "early-stop" if "[R1]" in first_record else "revised-verified"


def test_grid_clamping_and_constraints():
    cell = resolve_grid_cell(
        POLICY_GRID,
        {"max_passes": 999, "expert_pool_size": 2, "top_k_experts": 4, "adaptation_mode": "hybrid"},
    )
    assert cell.values["max_passes"] == 12
    assert cell.values["top_k_experts"] == 2
    assert len(cell.digest) == 64


def test_adaptive_loop_drift_reset_and_verified_stop():
    cell = resolve_grid_cell(POLICY_GRID, {"adaptation_mode": "hybrid", "max_passes": 4})
    profile = TaskProfile(
        task_id="T-01",
        pinned_brief="Pinned brief",
        signal_vector=(0.5, 0.5),
        distractor_risk=0.2,
        step_cost=0.5,
    )
    experts = [
        StubExpert("cheap-fast", 1.0, 0.7, 0.1),
        StubExpert("verifier-deep", 2.0, 0.88, 0.1),
        StubExpert("checker-alt", 2.5, 0.9, 0.1),
    ]
    receipt = run_adaptive_loop(profile, cell, experts, lambda _p, _m: True)
    assert receipt.stopped_reason == "verified_stop_head"
    assert receipt.accepted_for_plus_one is True
    assert len(receipt.traces) == 1
    assert receipt.traces[0].selected_experts == ("checker-alt", "verifier-deep")


def test_adaptive_loop_blocks_plus_one_when_checker_fails():
    cell = resolve_grid_cell(POLICY_GRID, {"adaptation_mode": "harness", "max_passes": 2})
    profile = TaskProfile(
        task_id="T-02",
        pinned_brief="Pinned brief",
        signal_vector=(0.3,),
        distractor_risk=0.0,
        step_cost=0.5,
    )
    experts = [StubExpert("e1", 1.0, 0.95, 0.1), StubExpert("e2", 1.5, 0.95, 0.1)]
    receipt = run_adaptive_loop(profile, cell, experts, lambda _p, _m: False)
    assert receipt.accepted_for_plus_one is False
    assert receipt.stopped_reason == "pass_limit_reached"


def test_equal_weight_group_aggregation_and_critical_failure_tracking():
    cell = resolve_grid_cell(EVAL_GRID)
    attempts = [
        AttemptScore("G1", "T1", {"investigative_process": 2.0, "evidentiary_judgment": 2.0, "decision_support": 2.0}, False),
        AttemptScore("G1", "T1", {"investigative_process": 2.0, "evidentiary_judgment": 2.0, "decision_support": 2.0}, False),
        AttemptScore("G2", "T2", {"investigative_process": 1.0, "evidentiary_judgment": 0.0, "decision_support": 0.0}, True, "unsafe_action"),
    ]
    summary = aggregate_equal_weight(attempts, cell)
    assert summary.distinct_groups == 2
    assert summary.distinct_tasks == 2
    assert summary.equal_weight_axis_means["decision_support"] == 1.0
    assert summary.critical_failures == (("G2", "T2", "unsafe_action"),)


def test_matched_draws_reproducibility():
    cell = resolve_grid_cell(EVAL_GRID, {"draw_count": 5, "items_per_draw": 4})
    pool = [f"item-{i}" for i in range(20)]
    draws_a = generate_matched_draws(pool, cell)
    draws_b = generate_matched_draws(pool, cell)
    assert draws_a == draws_b
    assert len(draws_a) == 5
    assert all(len(d) == 4 for d in draws_a)


def test_kaggle_benchmarks_adapter_order_sweep():
    cell = resolve_grid_cell(EVAL_GRID)
    envelope = EvaluationEnvelope(
        group_id="G-ORDER",
        task_id="T-ORDER",
        question="Which record supersedes the earlier statement?",
        records=(("R1", "Early statement"), ("R2", "Dated correction"), ("R3", "Independent receipt")),
    )

    def grader(reply: str, _order):
        score = 2.0 if reply == "revised-verified" else 0.0
        return AttemptScore(
            "G-ORDER",
            "T-ORDER",
            {"investigative_process": score, "evidentiary_judgment": score, "decision_support": score},
            critical_failure=(score == 0.0),
            failure_label=("premature_stop" if score == 0.0 else ""),
        )

    task = make_kbench_task("order_sweep_contract_test", grader, cell)
    res = task(OrderSensitiveStubModel(), envelope)
    assert res["orders_tested"] == 6
    assert res["order_sensitive"] is True
    assert res["order_spread"] == 2.0
    assert res["critical_failure_count"] == 2
