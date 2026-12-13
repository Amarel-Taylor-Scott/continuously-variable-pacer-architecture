"""Domain-agnostic evaluation contract for multi-axis scoring, equal-weight grouping, and order sensitivity."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import random
from typing import Iterable, Sequence

from .grid_policy import GridCell


@dataclass(frozen=True)
class AttemptScore:
    group_id: str
    task_id: str
    axis_scores: dict[str, float]
    critical_failure: bool
    failure_label: str = ""


@dataclass(frozen=True)
class EvaluationSummary:
    distinct_groups: int
    distinct_tasks: int
    equal_weight_axis_means: dict[str, float]
    critical_failures: tuple[tuple[str, str, str], ...]
    all_axes_full_credit_count: int


def aggregate_equal_weight(
    attempts: Iterable[AttemptScore],
    cell: GridCell,
) -> EvaluationSummary:
    axes = tuple(cell.values["scoring_axes"])
    full_credit = float(cell.values["full_credit_score"])

    by_group_task: dict[str, dict[str, list[AttemptScore]]] = {}
    failures: list[tuple[str, str, str]] = []
    full_credit_attempts = 0

    for item in attempts:
        by_group_task.setdefault(item.group_id, {}).setdefault(item.task_id, []).append(item)
        if item.critical_failure:
            failures.append((item.group_id, item.task_id, item.failure_label))
        if all(item.axis_scores.get(ax, 0.0) >= full_credit for ax in axes):
            full_credit_attempts += 1

    group_axis_scores: dict[str, list[float]] = {ax: [] for ax in axes}
    distinct_tasks = 0
    for group_tasks in by_group_task.values():
        distinct_tasks += len(group_tasks)
        for ax in axes:
            task_means = [
                sum(att.axis_scores.get(ax, 0.0) for att in task_attempts) / len(task_attempts)
                for task_attempts in group_tasks.values()
            ]
            group_axis_scores[ax].append(sum(task_means) / len(task_means))

    equal_weight_means = {
        ax: (sum(vals) / len(vals) if vals else 0.0)
        for ax, vals in group_axis_scores.items()
    }
    return EvaluationSummary(
        distinct_groups=len(by_group_task),
        distinct_tasks=distinct_tasks,
        equal_weight_axis_means=equal_weight_means,
        critical_failures=tuple(failures),
        all_axes_full_credit_count=full_credit_attempts,
    )


def generate_matched_draws(
    item_ids: Sequence[str],
    cell: GridCell,
) -> list[tuple[str, ...]]:
    draw_count = int(cell.values["draw_count"])
    per_draw = min(int(cell.values["items_per_draw"]), len(item_ids))
    seed = int(cell.values["default_random_seed"])
    rng = random.Random(seed)
    pool = list(item_ids)
    draws: list[tuple[str, ...]] = []
    for _ in range(draw_count):
        draws.append(tuple(rng.sample(pool, per_draw)))
    return draws


def generate_order_permutations(
    record_ids: Sequence[str],
    cell: GridCell,
) -> list[tuple[str, ...]]:
    limit = int(cell.values["min_order_permutations"])
    all_orders = list(itertools.permutations(record_ids))
    return all_orders[:limit]


def measure_order_sensitivity(
    order_scores: Sequence[float],
    cell: GridCell,
) -> tuple[float, bool]:
    if not order_scores:
        return 0.0, False
    spread = max(order_scores) - min(order_scores)
    threshold = float(cell.values["order_variance_alert_threshold"])
    return spread, spread >= threshold
