# Analytics and Evidence Engineering

The `analytics` package contains the deterministic analytical components of DataPilot.

It is responsible for transforming query results into structured analytical findings, validating analytical plans, executing accepted operations, constructing evidence, and evaluating generated answers against that evidence.

The package separates numerical computation from language generation.

**Analytical calculations and evidence validation are performed by deterministic application components. The language model is used to propose analytical work and compose a natural-language explanation.**

## Responsibilities

The analytics layer owns:

- Query-result summarization.
- Structured analytics planning.
- Analytical plan validation.
- Deterministic analytical execution.
- Trend and period comparison analysis.
- Variance and contribution analysis.
- Segmentation.
- Root-cause contribution reconciliation.
- Evidence construction and serialization.
- Structured evidence fact registration.
- Answer composition.
- Numeric and metric-aware answer validation.
- Claim-context extraction.
- Claim-level evidence grounding.

## Package Structure

```text
analytics/
├── analyzer.py
├── answer.py
├── answer_validation.py
├── claim_context.py
├── claim_grounding.py
├── contribution.py
├── evidence.py
├── executor.py
├── facts.py
├── period.py
├── plan_validator.py
├── planner.py
├── planning.py
├── root_cause.py
├── segmentation.py
├── trend.py
├── variance.py
└── README.md
```

## Component Responsibilities

| Module | Responsibility |
|---|---|
| `analyzer.py` | Produces numeric and categorical summaries of query results |
| `planning.py` | Defines immutable analytics plan, request, mapping, aggregation, and validation contracts |
| `planner.py` | Uses the language model to propose a structured analytical plan |
| `plan_validator.py` | Validates plan structure, mappings, dependencies, and operation compatibility |
| `executor.py` | Executes accepted analytical requests deterministically |
| `trend.py` | Analyzes movement across ordered periods |
| `period.py` | Compares values derived from reference and current periods |
| `variance.py` | Calculates actual-versus-reference variance |
| `contribution.py` | Analyzes category-level contributions to an observed change |
| `segmentation.py` | Produces measure breakdowns by categorical dimensions |
| `root_cause.py` | Reconciles overall variance with contribution results |
| `evidence.py` | Constructs structured evidence from analytical outputs |
| `facts.py` | Represents and registers evidence facts with provenance context |
| `answer.py` | Composes and validates a business-facing answer |
| `answer_validation.py` | Validates generated answer claims against evidence |
| `claim_context.py` | Extracts candidate claims and their analytical context |
| `claim_grounding.py` | Matches claim context against canonical evidence facts |

---

## Analytics Planning

The planner proposes an `AnalyticsPlan` based on the user's question and the query-result context.

The plan is not trusted merely because it is valid JSON or can be represented by the expected data structures.

The deterministic plan validator evaluates whether the proposed operations are compatible with the actual result and trusted application metadata.

### Core contracts

| Contract | Purpose |
|---|---|
| `AnalysisType` | Identifies the requested analytical operation |
| `AggregationType` | Defines supported aggregation behavior |
| `AnalysisInputMapping` | Maps source columns and period labels |
| `AnalysisRequest` | Defines one analytical operation and its dependencies |
| `AnalyticsPlan` | Groups analytical requests for a question |
| `AnalyticsPlanValidation` | Reports accepted requests, skipped requests, and fatal errors |

### Supported analytical operations

| Operation | Description |
|---|---|
| `TREND` | Analyze a measure across periods |
| `PERIOD_COMPARISON` | Compare reference and current period values |
| `VARIANCE` | Calculate actual-versus-reference differences |
| `CONTRIBUTION` | Analyze category-level changes |
| `SEGMENTATION` | Break down a measure by a categorical dimension |
| `ROOT_CAUSE` | Reconcile a variance with a contribution result |

### Aggregation semantics

The supported aggregation types are:

- `SUM`
- `MEAN`
- `MIN`
- `MAX`
- `COUNT`

Period comparison and variance requests require an explicit aggregation.

There is no implicit `SUM` fallback.

`COUNT` counts non-null values in the mapped measure column. The other aggregation types require a numeric measure.

Aggregation metadata is validated against the operation that consumes it. The planner does not get to redefine the execution semantics.

### Plan validation outcomes

The validator distinguishes fatal plan errors from request-level failures.

**Fatal plan errors** include conditions such as:

- Duplicate request identifiers.
- Missing or duplicated dependency references.
- Dependency cycles.
- Invalid plan-level conditions.

A fatal error prevents execution of the plan.

**Skipped requests** represent individual requests that cannot safely execute, for example:

- Missing or unavailable columns.
- Incompatible data types.
- Unavailable period labels.
- Missing required aggregation.
- Invalid operation dependencies.
- Missing trusted contribution metadata.

Independent valid requests may still be accepted.

Accepted requests are ordered deterministically so dependencies execute before dependent operations.

---

## Deterministic Analytics Execution

`AnalyticsExecutor` executes only requests accepted by plan validation.

The executor dispatches each request to its corresponding analytical component.

Successful executions preserve:

- Request identifier.
- Analysis type.
- Input mapping.
- Dependency identifiers.
- Deterministic result.

Execution failures are represented as skipped analytical outcomes rather than being silently reported as successful results.

If a dependency does not execute successfully, dependent requests are skipped.

A fatal plan-validation error prevents analytical execution.

### Root-cause interpretation

Root-cause analysis reconciles a variance result with a contribution result.

It is a mathematical contribution reconciliation. It does not prove that a category or business event caused the overall outcome.

Generated explanations must preserve this distinction.

---

## Evidence Construction

`EvidenceBuilder` converts available analytical outputs into a structured `Evidence` object.

Evidence can include:

- Row count and result columns.
- Numeric summaries.
- Category summaries.
- Trend results.
- Period comparisons.
- Variance results.
- Contribution results.
- Segmentation results.
- Root-cause reconciliation.
- Analytics execution records.
- Visualization metadata.
- Skipped analytical requests.
- Fatal plan-validation errors.

Evidence is the factual input used by answer composition.

Visualization metadata describes a chart configuration. It is not independent numerical evidence.

### Evidence facts

The fact registry in `facts.py` represents individual pieces of analytical evidence with explicit context.

Depending on the fact type, context can include:

- Fact identifier.
- Fact source.
- Fact type.
- Value.
- Metric.
- Dimension.
- Category.
- Period.
- Comparison role.
- Analysis type.
- Request identifier.
- Dependency context.

This prevents a numeric value from being treated as interchangeable with another value that happens to have the same magnitude.

---

## Answer Composition and Validation

`AnswerComposer` generates a business-facing explanation using the supplied evidence.

The answer instructions establish evidence as the source of factual claims.

The composer is instructed not to invent:

- Metrics.
- Numerical values.
- Period labels.
- Categories.
- Currency conversions.
- Missing business context.
- Causal explanations.

### Answer validation

`AnswerValidator` evaluates the generated answer against structured evidence.

The validation layer includes checks for:

- Numeric evidence matching.
- Absolute versus percentage changes.
- Currency notation.
- Directional consistency.
- Metric-aware context.
- Unsupported numerical statements.
- Causal-language constraints.

Validation findings are reported separately. They do not silently rewrite the answer.

---

## Claim Context Extraction

`claim_context.py` identifies candidate analytical claims in the generated answer.

A candidate claim is evaluated with its surrounding analytical context rather than only its numeric value.

Context may include:

| Context field | Purpose |
|---|---|
| Metric | Identifies what is being measured |
| Dimension | Identifies the analytical grouping |
| Category | Identifies a specific category or segment |
| Period | Identifies the relevant time context |
| Comparison role | Distinguishes reference, current, first, or last values |
| Analysis type | Identifies the type of analytical result |
| Request ID | Distinguishes separate analytical operations |
| Fact IDs | Links the claim to candidate evidence facts |
| Source offsets | Preserve the claim's location in the original answer |

The extractor also identifies cases where the context is insufficiently clear for an unambiguous association.

---

## Claim-Level Evidence Grounding

`claim_grounding.py` validates extracted claim context against the canonical evidence fact registry.

The validator produces structured grounding results.

| Status | Interpretation |
|---|---|
| `GROUNDED` | Matching evidence supports the claim |
| `UNSUPPORTED` | No suitable evidence supports the claim |
| `AMBIGUOUS` | The claim cannot be matched to a sufficiently clear evidence context |

The grounding result is distinct from the answer-validation result.

This distinction is intentional:

- Answer validation evaluates supported answer content and numerical consistency.
- Claim grounding evaluates whether individual analytical claims can be associated with the correct evidence context.

A claim-grounding result is a validation outcome, not proof that all possible semantic errors have been detected.

---

## End-to-End Analytics Flow

```mermaid
flowchart TD
    A["Executed Query Result"] --> B["Result Analyzer"]
    B --> C["Analytics Planner"]
    C --> D["Analytics Plan Validator"]

    D -->|Accepted requests| E["Analytics Executor"]
    D -->|Skipped requests| F["Validation Outcomes"]
    D -->|Fatal errors| G["Plan Failure"]

    E --> H["Analytical Results"]
    H --> I["Evidence Builder"]
    F --> I
    G --> I

    I --> J["Evidence Fact Registry"]
    J --> K["Answer Composer"]

    K --> L["Answer Validator"]
    K --> M["Claim Context Extractor"]

    M --> N["Claim Grounding Validator"]
    J --> N

    L --> O["Validation Results"]
    N --> O
```

## Design Principles

1. Deterministic components own analytical calculations.
2. LLM-generated plans are validated before execution.
3. Aggregation semantics are explicit.
4. Dependencies are validated and ordered deterministically.
5. Skipped operations remain distinguishable from successful executions.
6. Evidence preserves the context needed to interpret a finding.
7. Numeric equality alone is not sufficient for claim grounding.
8. Root-cause decomposition is not presented as proof of causality.
9. Answer validation and claim grounding remain separately inspectable.

## Testing

Run analytics-related tests:

```bash
pytest tests/test_analytics_planner.py -q
```

```bash
pytest tests/test_plan_validator.py -q
```

```bash
pytest tests/test_evidence.py -q
```

```bash
pytest tests/test_claim_context.py -q
```

```bash
pytest tests/test_metric_level_answer_validation.py -q
```

Run the complete suite:

```bash
pytest -q
```

For the overall architecture, see the [root README](../../../../README.md).