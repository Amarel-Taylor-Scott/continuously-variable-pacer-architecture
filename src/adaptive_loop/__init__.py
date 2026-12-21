"""Continuously variable PACER reference architecture, Dual-PACER router, and multi-axis scoring contract."""
from .adaptive_controller import AdaptiveRunReceipt, PassTrace, TaskProfile, run_adaptive_loop
from .dual_pacer_recursive_router import (
    DualPacerEpisodeReceipt,
    DualPacerGridLedger,
    DualPacerWorkload,
    InModelRecurrenceTrace,
    ParetoCandidateEvaluation,
    auto_expand_grid_payload,
    detect_saturated_grid_axes,
    evaluate_pareto_frontier,
    run_dual_pacer_episode,
    select_in_harness_regime,
    select_in_model_target_regime,
    simulate_prelude_gated_recurrence,
)
from .grid_policy import GridCell, resolve_grid_cell
from .kaggle_benchmarks_adapter import EvaluationEnvelope, evaluate_order_sweep, make_kbench_task
from .scoring_contract import (
    AttemptScore,
    EvaluationSummary,
    aggregate_equal_weight,
    generate_matched_draws,
    generate_order_permutations,
    measure_order_sensitivity,
)

__all__ = [
    "AdaptiveRunReceipt",
    "AttemptScore",
    "DualPacerEpisodeReceipt",
    "DualPacerGridLedger",
    "DualPacerWorkload",
    "EvaluationEnvelope",
    "EvaluationSummary",
    "GridCell",
    "InModelRecurrenceTrace",
    "ParetoCandidateEvaluation",
    "PassTrace",
    "TaskProfile",
    "aggregate_equal_weight",
    "auto_expand_grid_payload",
    "detect_saturated_grid_axes",
    "evaluate_order_sweep",
    "evaluate_pareto_frontier",
    "generate_matched_draws",
    "generate_order_permutations",
    "make_kbench_task",
    "measure_order_sensitivity",
    "resolve_grid_cell",
    "run_adaptive_loop",
    "run_dual_pacer_episode",
    "select_in_harness_regime",
    "select_in_model_target_regime",
    "simulate_prelude_gated_recurrence",
]
