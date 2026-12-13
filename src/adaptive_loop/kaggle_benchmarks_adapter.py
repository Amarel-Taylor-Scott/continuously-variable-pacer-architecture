"""Adapter bridging the multi-axis investigative scoring contract to the open-source kaggle-benchmarks SDK."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

from .grid_policy import GridCell
from .scoring_contract import AttemptScore, generate_order_permutations, measure_order_sensitivity

try:
    import kaggle_benchmarks as kbench  # type: ignore
except ImportError:  # pragma: no cover - optional runtime SDK
    kbench = None


class ModelClient(Protocol):
    def prompt(self, text: str) -> str:
        """Issue a prompt to an evaluated model."""


@dataclass(frozen=True)
class EvaluationEnvelope:
    group_id: str
    task_id: str
    question: str
    records: tuple[tuple[str, str], ...]


def render_ordered_prompt(envelope: EvaluationEnvelope, order: Sequence[str]) -> str:
    by_id = dict(envelope.records)
    lines = [f"Question: {envelope.question}", "Records:"]
    for rec_id in order:
        lines.append(f"[{rec_id}] {by_id[rec_id]}")
    return "\n".join(lines)


def evaluate_order_sweep(
    llm: ModelClient,
    envelope: EvaluationEnvelope,
    grader: Callable[[str, Sequence[str]], AttemptScore],
    cell: GridCell,
) -> dict[str, Any]:
    record_ids = [rec_id for rec_id, _ in envelope.records]
    orders = generate_order_permutations(record_ids, cell)
    attempts: list[AttemptScore] = []
    scalar_scores: list[float] = []
    axes = tuple(cell.values["scoring_axes"])

    for order in orders:
        reply = llm.prompt(render_ordered_prompt(envelope, order))
        scored = grader(reply, order)
        attempts.append(scored)
        axis_mean = sum(scored.axis_scores.get(ax, 0.0) for ax in axes) / max(len(axes), 1)
        scalar_scores.append(axis_mean)

    spread, sensitive = measure_order_sensitivity(scalar_scores, cell)
    return {
        "group_id": envelope.group_id,
        "task_id": envelope.task_id,
        "orders_tested": len(orders),
        "attempts": attempts,
        "order_spread": spread,
        "order_sensitive": sensitive,
        "critical_failure_count": sum(1 for a in attempts if a.critical_failure),
        "kbench_sdk_loaded": kbench is not None,
    }


def make_kbench_task(
    name: str,
    grader: Callable[[str, Sequence[str]], AttemptScore],
    cell: GridCell,
) -> Callable[..., dict[str, Any]]:
    """Return a @kbench.task-decorated callable when kaggle-benchmarks is installed, else a direct callable."""

    def task_fn(llm: ModelClient, envelope: EvaluationEnvelope) -> dict[str, Any]:
        return evaluate_order_sweep(llm, envelope, grader, cell)

    if kbench is not None:
        return kbench.task(name=name)(task_fn)
    return task_fn
