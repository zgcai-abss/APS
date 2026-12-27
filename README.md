# APS Method Framework

[中文说明](README_zh.md) · [Paper](https://arxiv.org/abs/2605.27419)

This package provides a reference implementation of Adaptive Prototype
Simulation (APS), covering the core algorithm and multi-round simulation loop
in Sections 3.1–3.3 of the paper. You supply the population, social graph,
events, decision options, and LLM for your scenario.

In each round, APS queries the LLM for selected prototypes and singleton-tail
agents. It uses nearby prototypes to estimate responses for the remaining
agents. Shadow audits correct the population estimate and guide the next
round's query allocation.

## Installation

Requires Python 3.10 or newer, NumPy and scikit-learn.

```bash
python -m pip install .
```

## Integration

Supply all [`APSConfig` fields](docs/PARAMETERS.md) in `method_parameters`
and wrap your LLM decision function in `CallableOracle`.

```python
from aps_framework import APSConfig, APSRunner, CallableOracle

config = APSConfig(**method_parameters)

# decide_with_your_llm(query) formats the prompt, calls the designated LLM,
# and returns an exact option label or a zero-based integer option index.
oracle = CallableOracle(decide_with_your_llm)

result = APSRunner(config=config, oracle=oracle).run(
    profiles=profiles,
    features=features,
    initial_states=initial_states,
    graph_neighbors=graph_neighbors,
    events=events,
    options=options,
)

hard_states = result.final_hard_states
corrected_distribution = result.final_distribution
call_count = result.total_online_calls
```

For batching, implement `LLMOracle.batch_decide(queries)` and return one
`OracleResponse` per query in the same order. `AgentQuery` carries the profile,
pre-round own state, pre-round neighbor summary, current event, options, round
index, and query role. The role is accounting metadata. Keep the same behavioral
prompt and LLM pipeline across prototype, tail, and audit queries.

To track retries or response repairs, include them in `OracleResponse.metadata`.
APS stores this metadata by agent and query role in each round.

## Inputs

| Input | Contract |
|---|---|
| `profiles` | One caller-defined mapping per agent |
| `features` | Finite N-by-D numeric array, scaled by the caller |
| `initial_states` | N exact option labels or zero-based integer option indices |
| `graph_neighbors` | N adjacency lists of valid agent IDs, including empty lists for isolated agents |
| `events` | Nonempty sequence of caller-defined event strings |
| `options` | Unique, nonempty decision labels |
| `oracle` | Caller-supplied designated LLM pipeline and parser |

Integer decisions are **zero-based**. Numeric strings are accepted only when
they are actual option labels. Convert a provider's one-based answer in your
adapter before passing it to APS.

## Modules

| Module | Responsibility |
|---|---|
| `engine.py` | Multi-round execution and ledger separation |
| `stratification.py` | Tail scoring, core partitioning, prototype selection |
| `schedules.py` | Sublinear schedules and capacity-aware budget allocation |
| `response_surface.py` | Nearest-prototype interpolation and hard-state assignment |
| `audit.py` | Audit sampling, inclusion probabilities, correction and diagnostics |
| `graph.py` | Validation and summaries of the supplied fixed graph |
| `prompting.py` | Query context for the application's prompt formatter |
| `oracle.py` | Provider-independent oracle interface and callable adapter |
| `config.py`, `types.py`, `metrics.py` | Method parameters, records and numeric helpers |

## Returned State and Accounting

Agent profiles, graph connections, core strata, and singleton-tail membership
stay fixed throughout a run. APS updates the hard states each round and uses
them to build the next round's neighborhood summaries.

`APSResult.rounds` keeps one `RoundRecord` per round in memory. Each record
contains per-agent hard states and soft response vectors, the base distribution,
and the corrected distribution before and after projection. It also records
diagnostics, selected IDs, allocation counts, shadow labels, audit inclusion
probabilities, and query metadata. Your application can save these records
for later analysis.

All three query roles use the same pre-round state and neighborhood context.
Shadow audits leave the hard recurrent states unchanged. APS counts successful
agent decisions by role. Track transport retries, cache hits, and API costs
separately in your adapter.

Budget for at least one prototype per nonempty core stratum and one audit per
nonempty correction stratum. If either budget falls short, APS raises a
`ValueError` before issuing that round's LLM queries. A zero audit budget is
valid when every agent is queried directly.

## Tests

After installation, run the tests from the repository root.

```bash
python -m unittest discover -s tests -v
```

The offline tests use deterministic arrays and stub decision functions to check
allocation, selection, propagation, audit correction, context use, and input
validation.

The verified environment is Python 3.11.14, NumPy 2.2.6 and scikit-learn 1.8.0.

## Implementation Notes

Version 0.2.0 computes local disagreement from pairs of queried prototypes.
For groups with fewer than two audits, APS records residual variance as `None`
and uses the remaining diagnostics to allocate queries.

The [method guide](docs/METHOD.md) describes this release's prototype
selection, budget rounding, and diagnostics. See the [changelog](CHANGELOG.md)
for version history.

## License

APS is distributed under the [MIT License](LICENSE). NumPy and scikit-learn
retain their own licenses.

If you use APS in academic work, please cite the [APS paper](https://arxiv.org/abs/2605.27419).
