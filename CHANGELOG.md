# Changelog

## 0.2.0 - 2026-11-06

- Replace response dispersion (`1 - max(h_i)`) with an explicit pairwise local
  response-disagreement slope on queried prototype support.
- Return `None` for residual variance when a group has fewer than two audits.
  Use the remaining diagnostics to compute its allocation score.
- Record the number of audits supporting a slope estimate.
- Preserve caller-supplied retry/repair metadata by query role and agent.
- Document prototype selection, budget rounding, diagnostic normalization,
  and small-sample handling in the [method guide](docs/METHOD.md).
- Add regression tests for the diagnostics, risk equation, and metadata handling.

## 0.1.0 - 2026-11-06

- Extract the APS method modules from the existing framework working copy.
- Remove baselines, scenario files, experiment launchers, experiment I/O, fixed
  experiment-budget overrides, graph-generation rules and provider configuration.
- Require caller-supplied initial states, graph, events, options and oracle.
- Keep query context assembly separate from application-specific prompt wording.
- Redistribute unused slots when a stratum reaches capacity.
- Expand prototype candidate pools when needed to avoid duplicate selections.
- Use the capacity-aware allocation for predicted-state audit cells as well.
- Reject missing prototype/audit coverage before issuing that round's queries.
- Record audit inclusion probabilities and shadow labels in the returned state.
- Use exact labels or zero-based integer decisions consistently at the API boundary.
- Add deterministic offline tests covering method invariants and edge cases.
- Release the package under the MIT License.
