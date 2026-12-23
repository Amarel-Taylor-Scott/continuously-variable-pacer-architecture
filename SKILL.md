---
name: continuously-variable-pacer-architecture
description: Pure-stdlib Dual-PACER simulator, grid-governed adaptive controllers, Prelude-Gated Recurrence (R0..R3), In-Harness 4-Regime Cost/Confidence Router (H-R0..H-R3), 0-100 analog confidence calibration (70.0 floor), and Pareto frontier evaluation.
---

# continuously-variable-pacer-architecture

Use this skill when simulating, auditing, or extending continuously variable **PACER** (**Profile, Adapt, Compute, Evaluate, Re-profile, +1**) controllers and **Dual-PACER** recursive routing (`In-Model Prelude-Gated Recurrence` + `In-Harness 4-Regime Cost/Confidence Router`) under externalized JSON configuration grids.

## Core Guarantees

- Pure Python 3.10+ standard library only (`dataclasses`, `hashlib`, `itertools`, `json`, `math`, `pathlib`, `random`): zero third-party runtime dependencies and zero local model daemons.
- Zero hardcoded magic numbers outside `{0, 1, -1, 0.0, 1.0}` across `src/`, mechanically enforced by `tests/test_conformance_gates.py`.
- A hand-set `0-100` score for confidence and contention, not checked against outcomes, centered on `usable_confidence_floor_0_100 = 70.0`, retaining sub-floor episodes and explicit `R3` structured audit traces rather than collapsing trajectories into opaque binary switches.

## Quickstart

```python
from pathlib import Path
from adaptive_loop import (
    DualPacerWorkload,
    evaluate_pareto_frontier,
    resolve_grid_cell,
    run_dual_pacer_episode,
)

grid_path = Path("config/dual_pacer_recursive_grid.json")
dual_cell = resolve_grid_cell(grid_path, {"routing_couple_mode": "dual_pacer"})
uniform_cell = resolve_grid_cell(grid_path, {"routing_couple_mode": "uniform_recurrent"})

workload = DualPacerWorkload(
    workload_id="W-01",
    pinned_brief="Reconcile multi-hop records under compute budget.",
    prelude_state=(0.6, 0.4, 0.5, 0.3),
    recurrent_pass_deltas=((0.08, -0.04, 0.05, 0.02), (0.01, 0.01, -0.01, 0.0)),
    easy_token_score=0.84,
    router_entropy=0.18,
    evidence_conflict_score=0.12,
    ood_helmholtz_energy=0.20,
    missing_capability_score=0.10,
    syndicated_revisit_ratio=0.15,
)

receipt = run_dual_pacer_episode(workload, dual_cell)
frontier = evaluate_pareto_frontier([workload], [("dual", dual_cell), ("uniform", uniform_cell)])
```

## Verification

```bash
PYTHONPATH=src python3 -m pytest -q
```

## Companion Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): MIT pure-stdlib Multi-Silo Org Brain workspace generator with `0-100` analog confidence calibration.
- [multihop-contradiction-verifier](https://github.com/Amarel-Taylor-Scott/multihop-contradiction-verifier): Deterministic cross-silo claim graph contradiction verifier with RFC 8785 JCS SHA-256 audit receipts.
- [0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader): Live `0-100` analog confidence and contention evaluation surface.
- Repository index: [README.md](README.md), [llms.txt](llms.txt), [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md).
