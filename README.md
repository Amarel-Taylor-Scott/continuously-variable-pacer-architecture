# Continuously Variable PACER: Architecture, Dual-PACER Recursive Router & Evaluation Contract

**Taylor Amarel / Teleion Labs Incorporated**  
[Web Overview](https://benchmarks.teleionlabs.com/pacer/) · [2-Page PDF Brief](docs/Continuously_Variable_PACER_MoE_Architecture_and_Verification_2026.pdf) · [Meta Global AI Developer Hackathon Showcase](https://cerebralvalley.ai/e/meta-ai-developer-hackathon/hackathon/gallery/4607) · [PIU-Bench Research Plan](https://benchmarks.teleionlabs.com/investigation/)

---

## 1. What Continuously Variable PACER Is

Continuously variable **PACER** (**Profile, Adapt, Compute, Evaluate, Re-profile, +1**) is a design for one adaptive control loop at three levels of an AI system. This repository holds a small Python version of the loop with tests. It contains no trained model. The `model`, `harness` and `hybrid` settings of the loop run the same code and change only a label in the receipt. The design has three levels:

1. **Model-level (in-model recurrent MoE):** A compact shared-weight block iterates for a variable number of passes. Before each pass, a task-state profile steers expert selection, paired short-local and long-global memory preserve context across long horizons, and a learned stop head decides when extra passes stop adding value.
2. **Harness-level (in-harness adaptive MoE):** Tools, skills, deterministic solvers, checkers, and smaller models serve as routed experts. In the design, each step profiles what is missing and picks a suitable expert. The code here sorts experts by cost from a fixed profile, so every pass uses the same ones, and it has no estimate of reliability. It puts the brief back into memory after drift and calls a checker that the user supplies.
3. **Hybrid / Dual-PACER (shared model + harness routing):** Both model-level Prelude-Gated Recurrence (`R0..R3`) and harness-level 4-regime routing (`H-R0..H-R3`) are simulated from one task profile and one compute budget. A hand-set formula gives each run a `0-100` score with a floor of `70.0`. The score has not been checked against real outcomes.

## 2. Dual-PACER Recursive Router (`v0.2.0`)

`src/adaptive_loop/dual_pacer_recursive_router.py` and `config/dual_pacer_recursive_grid.json` provide a pure-stdlib, grid-governed simulator for **Dual-PACER**:

- **In-Model Prelude-Gated Recurrence (`R0..R3`):**
  - `R0` (*Fast Exit Physical Slice*): `K=1` pass with contiguous physical channel slicing (`0.5` default width) and null-expert absorption on predictable workloads.
  - `R1` (*Standard Recurrence*): full expert width with early halting when inter-pass state divergence settles below `delta_halt_threshold`.
  - `R2` (*Deep Recursive Ponder*): multi-pass gated inter-pass message bridge anchored to the Prelude state (`norm_growth_cap = 1.25`) plus host-memory embedding prefetch.
  - `R3` (*Audit & Abstain Trace*): triggered on elevated conflict, non-convergent inter-pass divergence, or Helmholtz out-of-distribution (OOD) energy, emitting a schema-locked `structured_audit_trace` to close the silent latent reasoning monitorability gap.
- **In-Harness 4-Regime Cost/Confidence Router (`H-R0..H-R3`):** Couples `H-R0` direct execution, `H-R1` bounded single-hop verification, `H-R2` multi-hop contradiction reconciliation (with syndicated lineage revisit discounting and pinned-brief re-anchoring), and `H-R3` calibrated abstention/escalation.
- **Simulated `0-100` score and cost comparison:** Each run gets `confidence_0_100` from a hand-set formula. A run counts as accepted when its own score reaches `70.0`. No answer is checked. The formula adds points for extra passes and for harness routes, so the comparison of `static_single_pass`, `uniform_recurrent`, `in_model_only`, `in_harness_only` and `dual_pacer` favors `dual_pacer` by design. Use it to test the software. It is no evidence that Dual-PACER works better. `DualPacerGridLedger` records lifecycle stages (`represented -> promoted`). A helper can widen a range at its edge.

## 3. Applied Systems & Prior Engineering

- **Teleion Fabric & Eranos for Good:** A flexible fabric of self-reconfiguring OmniNodes showcased at the Meta Global AI Developer Hackathon that adapts execution strategy per task, stores verified artifacts for reuse, recovers crashed long runs, and pairs worker agents with independent checker agents.
- **PLE multi-step engineering harnesses:** Applied PACER's continuously variable harness routing, pinned-brief re-reading, deterministic container checks, and maker-checker auditing to complex multi-step engineering evaluation workflows. All private competition items, prompts, and unreleased scores remain strictly excluded from this public repository.
- **Loop Engine, Baltor, and TAEDRI ([Baltor](https://baltor.ai/) · [TAEDRI Report](https://papers.tayloramarel.com/With_and_Without_Baltor_Ollama_Cloud_Evaluations_and_TAEDRI_2026.pdf)):** Companion Teleion Fabric engine providers supplying durable loop programming, managed atomic work queues, reactive fenced scheduling, content-addressed stores, immutable task capsules, typed graph composition, and 8-dimension anti-benchmaxing evaluation.
- **Harbor container hygiene ([Harbor Audit Shield](https://github.com/Amarel-Taylor-Scott/harbor-audit-shield)):** Static pre-flight task-package auditing built for Harbor evaluation containers.
- **Executed Kaggle audit notebook ([PACER & PIU-Bench Verification Audit](https://www.kaggle.com/code/taylorsamarel/pacer-and-piu-bench-verification-harness-audit)):** Charts the published distractor, abstention, and DueCare figures, which are typed into the notebook, and runs offline unit checks of the scoring code. It does not recompute the figures.

## 4. Published Empirical Findings & Honest Scope

In one small published test, every model failed when distractors were added:

| Architecture (Colab T4, 10 seeds, synthetic tasks) | Clean split | With distractors |
|:--|--:|--:|
| One-pass multilayer perceptron | 91.67% | 20.00% |
| One-pass transformer | 99.19% | 33.28% |
| Recursive PACER without rereading | 99.62% | 25.66% |
| Full recursive PACER with routing | 99.00% | 21.90% |

The test has five equally common classes, so one fixed answer scores 20%. All four models got every clear case in the distractor set wrong. The models differ in size, from 25,733 to 56,074 parameters. The full version with routing did not lead on either split. The training script for this run is not public yet.

*Source:* [TR 2026-02](https://github.com/Amarel-Taylor-Scott/ai-safety-papers-and-monographs-2026/blob/main/Recursive_PACER_MoE_Deterministic_Verification_2026.pdf) and [EXPERIMENTS.md](https://github.com/Amarel-Taylor-Scott/duecare-research/blob/9767f87157b8586bd404a3e7cdd892bba2e3cbf6/docs/EXPERIMENTS.md). In a separate Teleion Labs catalog-selection experiment, improving correct abstention on no-match requests (`50.98%` to `83.66%`) simultaneously reduced top-five recall on valid matches (`97.14%` to `89.14%`). Treat the catalog figures as development results, because evaluation data was reused to choose the configuration.

> **Honest status on long-run adaptive-models campaigns:** Teleion Labs enforces strict evidence floors (`1,000,000` updates across `3` seeds and `1,000` compute-hours) paired with independent cross-family maker-checker audits from raw stored artifacts. No PACER arm has yet beaten an equal-size, equal-compute baseline at the full floors; early model, harness, and hybrid readings remain explicitly *inconclusive at current scope*. Independent audits also caught subtle measurement faults before citation, including shared-GPU embedding-gradient non-determinism across batched processes.

## 5. Repository Artifacts

Every operational parameter lives in externalized configuration grids (`config/`) enforced by mechanical AST and naming conformance gates (`tests/test_conformance_gates.py`):

- [config/dual_pacer_recursive_grid.json](config/dual_pacer_recursive_grid.json) and [src/adaptive_loop/dual_pacer_recursive_router.py](src/adaptive_loop/dual_pacer_recursive_router.py): Dual-PACER Prelude-Gated Recurrence (`R0..R3`), In-Harness 4-Regime Cost/Confidence Router (`H-R0..H-R3`), a hand-set `0-100` score (`70.0` default floor), a cost comparison, and `DualPacerGridLedger`.
- [config/adaptive_policy_grid.json](config/adaptive_policy_grid.json) and [src/adaptive_loop/adaptive_controller.py](src/adaptive_loop/adaptive_controller.py): a small loop with drift resets, a compute budget and a checker supplied by the caller. A passed check sets a flag. No learning step follows it here.
- [config/evaluation_contract_grid.json](config/evaluation_contract_grid.json) and [src/adaptive_loop/scoring_contract.py](src/adaptive_loop/scoring_contract.py): domain-agnostic 3-axis separated scoring (`investigative_process`, `evidentiary_judgment`, `decision_support`), equal-weight group aggregation, reproducible matched random draws, and record-order sensitivity variance alerts.
- [src/adaptive_loop/kaggle_benchmarks_adapter.py](src/adaptive_loop/kaggle_benchmarks_adapter.py): turnkey adapter exposing the order-sweep multi-axis evaluation contract as a `@kbench.task` callable for the open-source `kaggle-benchmarks` SDK.
- [SKILL.md](SKILL.md), [llms.txt](llms.txt), and [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md): agent skill guide, machine-readable index, and clean-room prior-art citations.
- [docs/Continuously_Variable_PACER_MoE_Architecture_and_Verification_2026.pdf](docs/Continuously_Variable_PACER_MoE_Architecture_and_Verification_2026.pdf): 2-page print-ready brief.

**Scope note:** This repository contains reusable architecture, verification software, and synthetic unit-test fixtures only. It contains zero private cases, zero personal data, and zero sealed benchmark tasks.

## 6. Run Tests Locally

```bash
PYTHONPATH=src python3 -m pytest -q
```

## License

MIT License. See [LICENSE](LICENSE).
