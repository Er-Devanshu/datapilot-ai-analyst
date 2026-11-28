# Evaluation Package

The `evaluation` package is reserved for evaluation-related functionality in DataPilot.

Its purpose is to provide a dedicated boundary for measuring the quality and reliability of the analytical workflow without placing benchmark logic inside the production agent pipeline.

## Current Status

The package is currently an extension point.

A dedicated evaluation harness, benchmark datasets, scoring implementations, and evaluation reports are not yet implemented.

The existence of this package should not be interpreted as evidence that automated model or analytical benchmarking is available.

## Intended Responsibilities

Future evaluation components may cover:

- SQL-generation quality.
- SQL validation behavior.
- Analytical-plan correctness.
- Deterministic calculation accuracy.
- Evidence completeness.
- Answer factuality.
- Claim-grounding quality.
- Visualization-selection quality.
- End-to-end agent behavior.
- Runtime performance and latency.

These are intended evaluation areas, not currently implemented capabilities.

## Relationship to the Agent

Evaluation should remain separate from the production execution path.

```mermaid
flowchart TD
    A["DataPilot Agent"] --> B["Agent Response"]
    B --> C["Evaluation Harness"]
    C --> D["Expected Results"]
    C --> E["Observed Results"]
    D --> F["Evaluation Metrics"]
    E --> F
    F --> G["Quality Report"]
```

Evaluation should consume recorded inputs and outputs. It should not change the behavior of the production agent merely to obtain a better benchmark score.

## Recommended Evaluation Boundaries

### SQL evaluation

Measure whether generated SQL:

- Uses the intended tables and columns.
- Passes the configured validation policy.
- Produces the expected result.
- Handles invalid queries safely.

### Analytics evaluation

Measure whether:

- Analytical requests map to the intended inputs.
- Aggregation semantics are correct.
- Dependencies are represented correctly.
- Deterministic outputs match expected calculations.

### Evidence evaluation

Measure whether:

- Required facts are present.
- Fact provenance is preserved.
- Request identifiers remain distinguishable.
- Skipped and failed operations are represented correctly.

### Answer and grounding evaluation

Measure whether:

- Numerical claims match the evidence.
- Metric and period context are preserved.
- Unsupported claims are detected.
- Ambiguous claims are identified.
- Grounded claims are correctly associated with evidence facts.

### Runtime evaluation

Measure:

- End-to-end latency.
- Model inference time.
- SQL execution time.
- Analytical execution time.
- Failure rates.
- Repair attempts.

## Design Principles

1. Keep evaluation separate from production execution.
2. Use repeatable inputs and expected outputs.
3. Version benchmark datasets and scoring rules.
4. Distinguish deterministic correctness from subjective answer quality.
5. Evaluate false-positive and false-negative grounding outcomes.
6. Report failures and limitations explicitly.
7. Do not treat a passing unit-test suite as a substitute for an evaluation benchmark.

## Development

When evaluation components are introduced, add focused tests and document the dataset, scoring methodology, and known limitations.

For the current implemented validation layers, see:

- [Analytics](../analytics/README.md)
- [Agent orchestration](../agents/README.md)
- [Root project documentation](../../../../README.md)