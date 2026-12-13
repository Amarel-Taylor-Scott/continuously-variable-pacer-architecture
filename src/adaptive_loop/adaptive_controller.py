"""Domain-agnostic reference controllers for continuously variable PACER (model, harness, hybrid)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from .grid_policy import GridCell


@dataclass(frozen=True)
class TaskProfile:
    task_id: str
    pinned_brief: str
    signal_vector: tuple[float, ...]
    distractor_risk: float
    step_cost: float


@dataclass(frozen=True)
class PassTrace:
    pass_index: int
    mode: str
    selected_experts: tuple[str, ...]
    confidence: float
    drift_score: float
    reset_triggered: bool
    checker_verified: bool
    cumulative_cost: float


@dataclass
class AdaptiveRunReceipt:
    task_id: str
    mode: str
    cell_digest: str
    traces: list[PassTrace] = field(default_factory=list)
    stopped_reason: str = ""
    accepted_for_plus_one: bool = False


class ExpertHandler(Protocol):
    expert_id: str
    unit_cost: float

    def execute(self, profile: TaskProfile, pass_index: int, memory: list[str]) -> tuple[float, float, str]:
        """Return (confidence, drift_score, note)."""


def select_top_experts(
    experts: list[ExpertHandler],
    profile: TaskProfile,
    top_k: int,
) -> tuple[ExpertHandler, ...]:
    ordered = sorted(
        experts,
        key=lambda item: (item.unit_cost, item.expert_id),
    )
    if profile.distractor_risk > 0.0:
        ordered = list(reversed(ordered))
    return tuple(ordered[:top_k])


def run_adaptive_loop(
    profile: TaskProfile,
    cell: GridCell,
    experts: list[ExpertHandler],
    independent_checker: Callable[[TaskProfile, list[str]], bool],
) -> AdaptiveRunReceipt:
    cfg = cell.values
    max_passes = int(cfg["max_passes"])
    top_k = int(cfg["top_k_experts"])
    stop_threshold = float(cfg["stop_confidence_threshold"])
    drift_threshold = float(cfg["drift_reset_threshold"])
    local_cap = int(cfg["local_memory_slots"])
    global_cap = int(cfg["global_memory_slots"])
    budget_limit = float(cfg["compute_budget_units"])
    require_checker = bool(cfg["require_independent_checker"])
    mode = str(cfg["adaptation_mode"])

    local_memory: list[str] = []
    global_memory: list[str] = [profile.pinned_brief]
    spent = 0.0
    receipt = AdaptiveRunReceipt(
        task_id=profile.task_id,
        mode=mode,
        cell_digest=cell.digest,
    )

    for step in range(1, max_passes + 1):
        chosen = select_top_experts(experts, profile, top_k)
        step_spend = profile.step_cost + sum(e.unit_cost for e in chosen)
        if spent + step_spend > budget_limit:
            receipt.stopped_reason = "budget_exhausted"
            break
        spent += step_spend

        confidences: list[float] = []
        drifts: list[float] = []
        for expert in chosen:
            conf, drift, note = expert.execute(profile, step, list(local_memory))
            confidences.append(conf)
            drifts.append(drift)
            local_memory.append(note)
            if len(local_memory) > local_cap:
                local_memory = local_memory[-local_cap:]
            global_memory.append(note)
            if len(global_memory) > global_cap:
                global_memory = [profile.pinned_brief] + global_memory[-(global_cap - 1):]

        mean_conf = sum(confidences) / max(len(confidences), 1)
        max_drift = max(drifts) if drifts else 0.0
        reset_triggered = max_drift > drift_threshold
        if reset_triggered:
            local_memory = [profile.pinned_brief]

        checker_ok = independent_checker(profile, list(global_memory)) if require_checker else True
        receipt.traces.append(
            PassTrace(
                pass_index=step,
                mode=mode,
                selected_experts=tuple(e.expert_id for e in chosen),
                confidence=mean_conf,
                drift_score=max_drift,
                reset_triggered=reset_triggered,
                checker_verified=checker_ok,
                cumulative_cost=spent,
            )
        )

        if mean_conf >= stop_threshold and checker_ok and not reset_triggered:
            receipt.stopped_reason = "verified_stop_head"
            receipt.accepted_for_plus_one = True
            break
    else:
        receipt.stopped_reason = "pass_limit_reached"

    return receipt
