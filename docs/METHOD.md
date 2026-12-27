# Mapping to the APS Method

| Paper element | Implementation |
|---|---|
| Section 3.1: hard recurrent states and soft response vectors | `RoundRecord` and `APSRunner.run` |
| Section 3.2: core strata, prototype queries and propagation | `MiniBatchKMeansStratifier`, `select_farthest_first`, `propagate_from_prototypes` |
| Eq. (2): local response surface and hard argmax | Inverse-distance normalized interpolation; ties select the first option |
| Eq. (3): scale-dependent prototype rate | `core_prototype_rate`, `nominal_core_budget` |
| Eq. (4): residual-aware allocation | `residual_aware_allocation` with weights proportional to group size times the square root of score plus tau |
| Section 3.3: singleton-tail routing | Median/MAD tail scores and direct queries; tails are excluded from core supports |
| Eq. (5): shadow-audit correction | Soft-ledger mean plus inclusion-probability-weighted residuals |
| Eq. (6): next-round risk | Normalized residual variance, support distance, local disagreement slope, mismatch and rare-state recall |
| Section 3.4: query categories | `CallRecord` counts prototypes, tails and shadow audits separately |

## Round Sequence

`APSRunner.run` initializes the profiles and graph and partitions the population
once. Core strata and singleton-tail membership stay fixed. The runner repeats
the following steps for each event.

1. Build neighborhood summaries from the previous hard states.
2. Allocate the prototype budget and select unique prototypes in each core stratum.
3. Check that the audit budget can cover the nonempty correction strata.
4. Query prototypes and tails using the pre-round context.
5. Interpolate prototype response vectors and take hard argmax decisions.
6. Sample nonprototype core agents and obtain shadow labels using the same
   pre-round context and designated LLM pipeline.
7. Correct the aggregate report, compute diagnostics and update allocation scores.
8. Return records and advance only the hard rollout states to the next round.

## Sampling and Integer Budgets

The allocation first gives one slot to each nonempty stratum when the budget
permits, then assigns remaining slots by the residual-aware weights and largest
remainders. Capacity-capped slots are redistributed until the feasible budget is
used. The engine rejects a core budget smaller than the number of nonempty strata
because propagation would otherwise have no prototype support in some groups.

`max_farthest_candidates` controls the working set for prototype selection.
When the requested prototype count exceeds this limit, the candidate pool
expands to accommodate the request. Selected IDs remain unique even when
multiple agents have identical features.

Uniform audit sampling uses probability `sample_count / frame_size` within each
correction stratum. State-stratified sampling allocates at least one sample per
represented predicted state when possible, then distributes the remaining budget
by state-cell sizes. If that budget is too small to cover state cells, sampling
falls back to uniform sampling within the correction stratum. Inclusion
probabilities are recorded for every sampled agent.

Each nonempty correction stratum needs at least one audit so that its residuals
contribute to the population estimate. If the budget falls short, the runner
raises `ValueError` before querying the LLM for that round.

## Correction and Diagnostics

The unprojected report applies the design-weighted correction to core agents
outside the prototype set. Prototypes and singleton-tail agents contribute
their one-hot responses. The projected report clips negative coordinates and
renormalizes the result, a nonlinear step that can introduce bias.

Residual variance is the sum of category-wise sample variances (`ddof=1`).
Estimating it requires at least two audits in a group. With fewer audits,
`residual_variance` is `None` and the allocation score uses the remaining
diagnostics. A value of `0.0` indicates an estimated variance of zero.

For each audited agent, APS compares every pair of supporting prototypes.
It divides the L1 distance between their response vectors by the Euclidean
distance between their features, using `distance_epsilon` as the minimum
denominator. The largest ratio is the agent's local disagreement slope.
The group diagnostic averages the slopes of agents with at least two supports.
`slope_count` records how many audits contribute to that average. When the
count is zero, the group slope is `None` and its contribution to the allocation
score is zero. This empirical slope measures local disagreement among the
queried prototypes. Global Lipschitz bounds and curvature estimates require
separate analysis.

The other diagnostics are hard-state mismatch with shadow labels, mean weighted
prototype-support distance, and rare-state recall. Rare states are defined by
predicted population frequency at or below `rare_state_threshold`. If the audit
sample has no rare labels, recall is set to one to avoid adding an unsupported
rare-state penalty. Variance, distance and slope are divided by their respective
maximum across groups before Eq. (6) is applied. Monitoring JSD is a separate
diagnostic and uses natural logarithms.

## Selection and Integration

The default partitioner uses MiniBatch K-means. Within each core stratum,
farthest-first selection starts with the agent closest to the centroid of
the candidate pool. Prototype and audit budgets use the same size-and-risk
allocation rule on their respective groups.

You can supply a custom `Stratifier` or `LLMOracle`. The oracle handles
provider access, prompt formatting, and retries. As described in Algorithm 2,
an oracle can attach retry or repair metadata to each response. APS stores it
in `RoundRecord.query_metadata` and counts each successful agent decision once.
