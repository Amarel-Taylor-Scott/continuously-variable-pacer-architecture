"""Continuously variable PACER reference architecture and multi-axis scoring contract."""
from .adaptive_controller import AdaptiveRunReceipt, PassTrace, TaskProfile, run_adaptive_loop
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
    "EvaluationEnvelope",
    "EvaluationSummary",
    "GridCell",
    "PassTrace",
    "TaskProfile",
    "aggregate_equal_weight",
    "evaluate_order_sweep",
    "generate_matched_draws",
    "generate_order_permutations",
    "make_kbench_task",
    "measure_order_sensitivity",
    "resolve_grid_cell",
    "run_adaptive_loop",
]
