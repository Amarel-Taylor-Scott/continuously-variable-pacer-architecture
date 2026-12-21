# Attribution, Prior Art, and Originality Notice

This repository contains **original, clean-room Python 3.10+ standard library implementations** authored by Taylor Amarel / Teleion Labs Incorporated under the MIT License ([LICENSE](LICENSE)). Zero third-party source code or sealed benchmark items are copied or vendored into `src/`, `config/`, or `tests/`.

Foundational public research and architectural literature motivating adaptive compute, depth recurrence, physical subnetwork slicing, and multi-objective Pareto evaluation are credited below:

| Architectural Concept | Foundational Author(s) / Literature | Reference | Clean-Room Implementation Scope |
| :--- | :--- | :--- | :--- |
| Adaptive Computation Time & Ponder Depth | A. Graves (2016); M. Dehghani et al. (2019) | *Adaptive Computation Time for Recurrent Neural Networks*; *Universal Transformers* (ICLR 2019) | Modeled via grid-governed Prelude-Gated Recurrence (`R0..R3`) with bounded norm growth and explicit `R3` structured audit traces. |
| Prelude / Weight-Shared Core / Coda Depth Recurrence | J. Geiping et al. (2025); Late-2026 open depth-recurrent MoE architectures | *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | Pure-Python simulator (`dual_pacer_recursive_router.py`) evaluating adaptive `R0..R3` halting and conflict-triggered trace externalization against uniform looping. |
| Activation-Guided Physical Slicing & Null Experts | M. Sun et al. (2024); Z. Zeng et al. (2024) | *A Simple and Effective Pruning Approach for Large Language Models (Wanda)* (ICLR 2024); *AdaMoE: Token-Adaptive Routing with Null Experts* (EMNLP 2024) | Accounted in `R0` via declarative contiguous slice ratios (`r0_physical_slice_ratio`) and null-expert compute discounts (`r0_null_expert_discount`). |
| Energy-Based Out-of-Distribution Abstention | W. Liu et al. (2020) | *Energy-based Out-of-distribution Detection* (NeurIPS 2020) | Represented via `ood_helmholtz_energy` thresholds triggering `R3` audit traces and `H-R3` calibrated abstention. |
| Multi-Objective Pareto Frontier Dominance | V. Pareto (1896); K. Deb et al. (2002) | Multi-objective non-dominated sorting across cost, acceptance rate, and confidence | Implemented in `evaluate_pareto_frontier` over Cost per Accepted Task (`CPAT`), total compute units, and `0-100` analog confidence. |

## Clean-Room & Benchmark Integrity Policy

1. **Zero sealed benchmark leakage:** All evaluation workloads in `tests/` are synthetic domain-agnostic vectors. Zero tasks, prompts, or ground-truth checks from sealed evaluation suites appear in this repository.
2. **Epistemic transparency:** Simulator outputs and analytical Pareto comparisons are clearly separated from real-checkpoint GPU measurements and long-run `1,000`-compute-hour campaign floors documented in [README.md](README.md).
3. **License preservation:** Downstream redistributions must retain the root [LICENSE](LICENSE) copyright and permission notice.
