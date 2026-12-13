# Continuously Variable PACER: Architecture, Reference Controllers & Evaluation Contract

**Taylor Amarel / Teleion Labs Incorporated**  
[Web Overview](https://benchmarks.teleionlabs.com/pacer/) · [2-Page PDF Brief](docs/Continuously_Variable_PACER_MoE_Architecture_and_Verification_2026.pdf) · [Meta Global AI Developer Hackathon Showcase](https://cerebralvalley.ai/e/meta-ai-developer-hackathon/hackathon/gallery/4607) · [PIU-Bench Research Plan](https://benchmarks.teleionlabs.com/investigation/)

---

## 1. What Continuously Variable PACER Is

Continuously variable **PACER** (**Profile, Adapt, Compute, Evaluate, Re-profile, +1**) implements one continuously adaptable recurrent Mixture-of-Experts (MoE) control loop across three levels of an AI system:

1. **Model-level (in-model recurrent MoE):** A compact shared-weight block iterates for a variable number of passes. Before each pass, a task-state profile steers expert selection, paired short-local and long-global memory preserve context across long horizons, and a learned stop head decides when extra passes stop adding value.
2. **Harness-level (in-harness adaptive MoE):** Tools, skills, deterministic solvers, checkers, and smaller models serve as routed experts. At each step, the harness profiles what is missing, dispatches the cheapest reliable expert, re-reads pinned task briefs, verifies results with an independent checker, and resets on drift.
3. **Hybrid (shared model + harness routing):** Both model-level and harness-level routers share one unified task profile and compute budget, feeding independently verified runs into a slower `+1` adaptation loop.

## 2. Applied Systems & Prior Engineering

- **Teleion Fabric & Eranos for Good ([Meta Global AI Developer Hackathon showcase](https://cerebralvalley.ai/e/meta-ai-developer-hackathon/hackathon/gallery/4607)):** A flexible fabric of self-reconfiguring OmniNodes that adapts execution strategy per task, stores verified artifacts for reuse, recovers crashed long runs, and pairs worker agents with independent checker agents.
- **PLE multi-step engineering harnesses:** Applied PACER's continuously variable harness routing, pinned-brief re-reading, deterministic container checks, and maker-checker auditing to complex multi-step engineering evaluation workflows. All private competition items, prompts, and unreleased scores remain strictly excluded from this public repository.
- **Loop Engine, Baltor, and TAEDRI ([Baltor](https://baltor.ai/) · [TAEDRI Report](https://papers.tayloramarel.com/With_and_Without_Baltor_Ollama_Cloud_Evaluations_and_TAEDRI_2026.pdf)):** Companion Teleion Fabric engine providers supplying durable loop programming, managed atomic work queues, reactive fenced scheduling, content-addressed stores, immutable task capsules, typed graph composition, and 8-dimension anti-benchmaxing evaluation. Archival harness studies and component tests stay separate from PIU-Bench's brand-new benchmark tasks.
- **Harbor container hygiene ([Harbor Audit Shield](https://github.com/Amarel-Taylor-Scott/harbor-audit-shield)):** Static pre-flight task-package auditing built for Harbor evaluation containers.
- **Executed Kaggle audit notebook ([PACER & PIU-Bench Verification Audit](https://www.kaggle.com/code/taylorsamarel/pacer-and-piu-bench-verification-harness-audit)):** Reproduces published distractor, abstention, and DueCare findings alongside offline scoring-contract unit checks.

## 3. Published Empirical Findings & Honest Scope

Published ablations show why adaptive compute requires distraction-aware and paired-metric evaluation:

| Architecture (Colab T4, 10 seeds, synthetic tasks) | Clean split | With distractors |
|:--|--:|--:|
| One-pass multilayer perceptron | 91.67% | 20.00% |
| One-pass transformer | 99.19% | 33.28% |
| Recursive PACER without rereading | 99.62% | 25.66% |
| Full recursive PACER with routing | 99.00% | 21.90% |

*Source:* [TR 2026-02](https://benchmarks.teleionlabs.com/papers/Recursive_PACER_MoE_Deterministic_Verification_2026.pdf) and [EXPERIMENTS.md](https://github.com/Amarel-Taylor-Scott/duecare-research/blob/main/docs/EXPERIMENTS.md). In a separate Teleion Labs catalog-selection experiment, improving correct abstention on no-match requests (`50.98%` to `83.66%`) simultaneously reduced top-five recall on valid matches (`97.14%` to `89.14%`).

> **Honest status on long-run adaptive-models campaigns:** Teleion Labs enforces strict evidence floors (`1,000,000` updates across `3` seeds and `1,000` compute-hours) paired with independent cross-family maker-checker audits from raw stored artifacts. No PACER arm has yet beaten an equal-size, equal-compute baseline at the full floors; early model, harness, and hybrid readings remain explicitly *inconclusive at current scope*. Independent audits also caught subtle measurement faults before citation, including shared-GPU embedding-gradient non-determinism across batched processes.

## 4. What This Repository Provides

Every operational parameter lives in externalized configuration grids (`config/`) enforced by mechanical AST and naming conformance gates (`tests/test_conformance_gates.py`):

- `config/adaptive_policy_grid.json` and `src/adaptive_loop/adaptive_controller.py`: grid-governed model, harness, and hybrid PACER loop with pinned-brief drift resets, compute-budget enforcement, and independent checker gating for `+1` acceptance.
- `config/evaluation_contract_grid.json` and `src/adaptive_loop/scoring_contract.py`: domain-agnostic 3-axis separated scoring (`investigative_process`, `evidentiary_judgment`, `decision_support`), equal-weight group aggregation, reproducible matched random draws, and record-order sensitivity variance alerts.
- `src/adaptive_loop/kaggle_benchmarks_adapter.py`: turnkey adapter exposing the order-sweep multi-axis evaluation contract as a `@kbench.task` callable for the open-source `kaggle-benchmarks` SDK (with deterministic offline fallback for CI unit tests).
- `docs/Continuously_Variable_PACER_MoE_Architecture_and_Verification_2026.pdf`: 2-page print-ready brief.

**Scope note:** This repository contains reusable architecture, verification software, and unit-test fixtures only. It contains zero private cases, zero personal data, and zero PIU-Bench benchmark tasks.

## 5. Run Tests Locally

```bash
python3 -m pytest -v
```
