<div align="center">

# DataPilot

### A Local-First, Agentic AI Data Analyst

**From natural-language questions to validated SQL, deterministic analytics, and evidence-grounded answers.**

DataPilot is a modular AI analytics system that combines local language-model inference, schema-aware SQL generation, deterministic analytical execution, structured evidence, and claim-level answer grounding.

<br/>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?style=flat-square)](https://www.langchain.com/langgraph)
[![DuckDB](https://img.shields.io/badge/Analytics_Database-DuckDB-FFF000?style=flat-square&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Apple MLX](https://img.shields.io/badge/Inference-Apple_MLX-black?style=flat-square&logo=apple)](https://github.com/ml-explore/mlx)
[![SQLGlot](https://img.shields.io/badge/SQL_Parsing-SQLGlot-4479A1?style=flat-square)](https://sqlglot.com/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly-3F4F75?style=flat-square&logo=plotly)](https://plotly.com/)
[![Tests](https://img.shields.io/badge/Tests-540_passing-success?style=flat-square)](#testing)

<br/>

[Architecture](#architecture) ·
[Capabilities](#capabilities) ·
[Quick Start](#quick-start) ·
[Evidence Model](#evidence-and-claim-grounding) ·
[Development](#development)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Engineering Principles](#engineering-principles)
- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Execution Lifecycle](#execution-lifecycle)
- [Evidence and Claim Grounding](#evidence-and-claim-grounding)
- [Technology Stack](#technology-stack)
- [Quick Start](#quick-start)
- [Example Usage](#example-usage)
- [Synthetic Dataset](#synthetic-dataset)
- [Security and Validation](#security-and-validation)
- [Repository Structure](#repository-structure)
- [Testing](#testing)
- [Implementation Status](#implementation-status)
- [Development Direction](#development-direction)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Business users should be able to investigate their data without having to manually discover schemas, write SQL, combine query results, calculate analytical measures, and validate every number in a generated explanation.

However, generating SQL is only one part of building a reliable AI Data Analyst.

A useful analytical system must also determine whether a query is safe, whether a calculation is valid, which evidence supports a finding, and whether the final explanation stays within the limits of that evidence.

**DataPilot is being engineered around that complete analytical lifecycle.**

A user asks a business question. The system discovers the available schema, generates and validates SQL, executes the query, performs deterministic analysis, selects a visualization, constructs structured evidence, and produces an answer that can be checked against the evidence.

### Example questions

```text
Show total sales by region.

Compare revenue between two periods.

Show the monthly trend in sales.

Which categories contributed most to the change?

Break down performance by customer segment.

Explain the difference between actual and reference values.
```

The objective is not to make a language model responsible for every part of the analysis.

The objective is to use the language model where language understanding and interpretation are useful, while keeping execution, calculations, validation, and evidence construction under deterministic application control.

---

## Engineering Principles

DataPilot follows a set of explicit engineering principles.

| Principle | Implementation approach |
|---|---|
| Local-first inference | Run the configured language model locally through MLX-LM |
| Controlled execution | Validate generated SQL before it reaches DuckDB |
| Deterministic analytics | Calculate analytical results using Python components |
| Explicit contracts | Use typed models and structured request/response objects |
| Evidence provenance | Preserve analytical request identifiers and fact-level context |
| Claim-level validation | Associate answer claims with relevant evidence facts |
| Bounded failure handling | Use controlled SQL repair and explicit analytical failure outcomes |
| Modular architecture | Keep orchestration, SQL, analytics, data, LLM, and visualization responsibilities separate |
| Testable behavior | Maintain automated tests around individual components and integration boundaries |

The core design principle is:

> The language model may propose and explain. Deterministic components decide what can execute, calculate what happened, and establish what the evidence supports.

---

## Capabilities

### 1. Schema-aware natural-language SQL

DataPilot inspects the available DuckDB schema and supplies table and column context to the SQL generation layer.

The SQL workflow includes:

- Schema discovery.
- Context construction.
- Natural-language-to-SQL generation.
- SQL parsing.
- Statement validation.
- Table and column authorization.
- Result-size enforcement.
- Controlled SQL repair.
- Query execution.

Generated SQL is treated as untrusted until it passes validation.

### 2. LangGraph agent orchestration

The agent workflow is implemented using LangGraph.

The graph coordinates the execution stages and routes invalid SQL through a bounded repair path rather than allowing it to proceed directly to execution.

The orchestration layer also coordinates analytics planning, analytics execution, visualization, evidence construction, and answer composition.

### 3. Deterministic analytical operations

DataPilot supports structured analytical operations:

| Operation | Purpose |
|---|---|
| Trend | Analyze movement across ordered periods |
| Period comparison | Compare reference and current period values |
| Variance | Calculate actual-versus-reference differences |
| Contribution | Analyze category-level contributions to a change |
| Segmentation | Break down a measure by a categorical dimension |
| Root-cause decomposition | Reconcile an overall variance with contribution results |

The analytics planner may propose a plan, but a deterministic validator checks the proposal before execution.

Root-cause decomposition is a reconciliation of observed contributions. It does not establish causality.

### 4. Structured evidence construction

Analytical outputs are converted into structured evidence.

Evidence can preserve:

- Query-result summaries.
- Numeric and categorical summaries.
- Analytical execution results.
- Request identifiers.
- Input mappings.
- Period context.
- Visualization provenance.
- Skipped analyses.
- Fatal validation errors.
- Evidence fact identifiers.

This gives answer composition a defined factual boundary instead of relying on unstructured model context alone.

### 5. Metric-level and claim-level grounding

DataPilot includes a structured evidence fact registry and a claim-grounding layer.

The grounding workflow extracts candidate claims from a generated answer and evaluates them against the canonical evidence facts.

Claim context can include:

- Metric.
- Dimension.
- Category.
- Period.
- Comparison role.
- Analysis type.
- Request identifier.
- Evidence fact references.
- Dependency context.

The grounding validator classifies claims using explicit outcomes:

| Status | Meaning |
|---|---|
| `GROUNDED` | The claim is supported by matching evidence |
| `UNSUPPORTED` | The available evidence does not support the claim |
| `AMBIGUOUS` | The claim cannot be associated with one sufficiently clear evidence context |

The goal is to avoid treating a matching number as sufficient proof when the metric, period, category, or analytical request may be different.

### 6. Deterministic answer validation

The answer-validation layer checks generated claims against the available evidence.

Validation covers areas including:

- Numeric evidence matching.
- Metric-aware context.
- Absolute versus percentage values.
- Currency notation.
- Directional consistency.
- Period and comparison context.
- Unsupported claims.
- Potentially unsupported causal language.

Claim grounding is exposed separately from the existing answer-validation result so consumers can inspect both validation layers.

### 7. Analytics-aware visualization

DataPilot selects visualizations from structured analytical results when a supported result is available.

The visualization layer supports:

- Bar charts.
- Line charts.
- Scatter plots.
- Histograms.
- Tables.

The visualization specification is separate from the rendering implementation.

Plotly is used by the renderer.

---

## Architecture

DataPilot uses a layered architecture with LangGraph coordinating the main execution workflow.

```mermaid
flowchart TD
    A["Business Question"] --> B["Schema Discovery"]
    B --> C["SQL Generation"]
    C --> D["SQL Validation"]

    D -->|Invalid| E["SQL Repair"]
    E --> D

    D -->|Valid| F["DuckDB Execution"]
    F --> G["Result Analysis"]

    G --> H["Analytics Planning"]
    H --> I["Plan Validation"]
    I --> J["Deterministic Analytics Execution"]

    J --> K["Analytics-aware Visualization Selection"]
    K --> L["Visualization Rendering"]

    L --> M["Evidence Construction"]
    M --> N["Answer Composition"]

    N --> O["Answer Validation"]
    N --> P["Claim Context Extraction"]

    P --> Q["Evidence Fact Matching"]
    Q --> R["Claim Grounding Result"]

    O --> S["Public Agent Response"]
    R --> S
```

### Architectural responsibilities

| Layer | Package | Responsibility |
|---|---|---|
| Agent orchestration | `agents` | Workflow graph, nodes, state, runtime |
| Data access | `data` | DuckDB connectivity, loading, schema inspection |
| Language model | `llm` | Local inference and prompt construction |
| SQL | `sql` | SQL generation, validation, repair, execution |
| Analytics | `analytics` | Planning, calculations, evidence, answer validation and grounding |
| Visualization | `visualization` | Chart selection, specifications, adaptation and rendering |
| Evaluation | `evaluation` | Reserved package for evaluation-related capabilities |

### Important separation of responsibilities

```text
              LANGUAGE MODEL
                    |
       +------------+-------------+
       |            |             |
   SQL proposal  Plan proposal  Answer text
       |            |             |
       v            v             v
  SQL Validator  Plan Validator  Answer Validators
       |            |             |
       v            v             v
  SQL Executor  Analytics       Evidence Fact
                Executor        Grounding
       |            |             |
       +------------+-------------+
                    |
                    v
          STRUCTURED EVIDENCE
                    |
                    v
          PUBLIC AGENT RESPONSE
```

The language model is not the authority for SQL safety, analytical arithmetic, or evidence support.

---

## Execution Lifecycle

A typical DataPilot request follows this sequence.

### 1. Schema discovery

`SchemaInspector` reads the available DuckDB tables and columns.

`SchemaContextBuilder` prepares schema context for downstream SQL generation.

### 2. SQL generation

`SQLGenerator` uses the question, schema context, and configured language model to propose SQL.

### 3. SQL validation

`SQLValidator` parses the query using SQLGlot and checks the statement against the execution policy.

The validator enforces a single read-only query, rejects write or schema-modifying statements, checks authorized tables and columns, and applies a bounded result limit.

### 4. SQL repair

When validation fails, the graph can route the query through `SQLRepairer`.

The repaired query must pass validation before it can execute.

The maximum number of repair attempts is configurable. The default is two.

### 5. SQL execution

`SQLExecutor` executes the validated query through the configured DuckDB data source.

### 6. Result analysis

`ResultAnalyzer` produces deterministic summaries of the query result.

### 7. Analytics planning

`AnalyticsPlanner` generates a structured analytical plan.

`AnalyticsPlanValidator` checks the request definitions, mappings, aggregation requirements, dependencies, and compatibility with the query result and trusted application metadata.

### 8. Analytics execution

`AnalyticsExecutor` executes accepted requests using deterministic analyzers.

Individual execution failures and skipped requests are represented explicitly. Fatal plan errors prevent the plan from being executed.

### 9. Visualization

The analytics-aware selector prefers a supported non-empty analytical result. If none is available, it falls back to the query-result visualization selector.

### 10. Evidence construction

`EvidenceBuilder` assembles the available analytical outputs, summaries, visualization metadata, and execution outcomes.

The evidence fact registry provides structured fact-level provenance.

### 11. Answer composition and validation

`AnswerComposer` generates a business-facing explanation using the supplied evidence.

The answer-validation and claim-grounding layers evaluate the generated response.

### 12. Runtime response

`DataPilotAgent` returns an `AgentResponse` containing the answer, SQL, result, analytics outputs, visualization, evidence, validation result, and claim-grounding result where available.

---

## Evidence and Claim Grounding

Evidence is a first-class part of the DataPilot design.

A number alone is not enough to establish that a claim is correct.

For example, two analyses may both contain a value of `125,000`, while referring to different metrics, categories, or periods.

A reliable validation layer must preserve those distinctions.

### Evidence fact context

A fact can carry contextual information such as:

```text
Fact identifier
Source
Fact type
Value
Metric
Dimension
Category
Period
Comparison role
Analysis type
Request identifier
Dependencies
```

The available fields depend on the evidence fact being represented.

### Claim context

The claim-context extractor identifies candidate analytical claims in the generated answer.

It attempts to associate each claim with the relevant analytical context rather than validating only the numeric token.

### Grounding result

The grounding validator compares candidate claims with the canonical evidence fact registry and reports the outcome.

```text
Generated Answer
       |
       v
Claim Context Extraction
       |
       v
Metric / Dimension / Period / Category Context
       |
       v
Canonical Evidence Fact Registry
       |
       v
Claim Grounding Validation
       |
       +---- GROUNDED
       |
       +---- UNSUPPORTED
       |
       +---- AMBIGUOUS
```

The result is intended to make unsupported or contextually ambiguous claims visible to downstream consumers.

A grounding result is a validation signal. It does not rewrite the generated answer or guarantee that every possible semantic error has been detected.

---

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Agent orchestration | LangGraph |
| Local model runtime | MLX / MLX-LM |
| Default model | `Qwen/Qwen3-8B-MLX-8bit` |
| Analytical database | DuckDB |
| Data processing | Pandas, Polars |
| Columnar data | PyArrow |
| SQL parsing | SQLGlot |
| Data validation | Pydantic and typed Python contracts |
| Visualization | Plotly |
| Testing | Pytest |

### Local inference

The current inference implementation is based on Apple's MLX ecosystem.

The default model configuration is:

```python
LocalLLMConfig(
    model_name="Qwen/Qwen3-8B-MLX-8bit",
    max_tokens=512,
    temperature=0.0,
)
```

The current runtime uses MLX-LM directly and is designed for Apple Silicon.

Alternative inference backends are not currently part of the implemented runtime.

---

## Quick Start

### Prerequisites

- macOS running on Apple Silicon.
- Python 3.12.
- Git.
- Sufficient memory and disk space for the configured model.

The dependency set includes MLX and MLX-LM. A different operating system or processor architecture is not currently a supported inference target.

### 1. Clone the repository

```bash
git clone https://github.com/Er-Devanshu/datapilot-ai-analyst.git

cd datapilot-ai-analyst
```

### 2. Create and activate a virtual environment

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Upgrade pip and install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt

pip install -e .
```

### 4. Generate the synthetic dataset

```bash
python -m datapilot.data.build
```

The generator creates the sample CSV files under:

```text
data/sample/
```

The build process runs dataset-quality validation before saving the generated files.

### 5. Run the test suite

```bash
pytest -q
```

---

## Example Usage

The following example demonstrates the current runtime interface.

```python
from datapilot.agents.runtime import DataPilotAgent
from datapilot.data.duckdb import DuckDBDataSource
from datapilot.data.loader import DuckDBDatasetLoader
from datapilot.data.schema import SchemaInspector
from datapilot.llm.local import LocalLLM, LocalLLMConfig
from datapilot.sql.executor import SQLExecutor


data_source = DuckDBDataSource(
    database_path="data/datapilot.duckdb"
)

data_source.connect()

try:
    loader = DuckDBDatasetLoader(
        data_source=data_source,
        csv_directory="data/sample",
    )
    loader.load()

    inspector = SchemaInspector(data_source)

    llm = LocalLLM(
        LocalLLMConfig(
            model_name="Qwen/Qwen3-8B-MLX-8bit",
            max_tokens=512,
            temperature=0.0,
        )
    )

    sql_executor = SQLExecutor(
        data_source=data_source
    )

    agent = DataPilotAgent(
        llm=llm,
        inspector=inspector,
        executor=sql_executor,
    )

    response = agent.ask(
        "Show total sales by region."
    )

    print("Status:", response.status)
    print("Answer:", response.answer)
    print("SQL:", response.sql)
    print("Rows:", response.row_count)

    if response.answer_validation is not None:
        print(
            "Answer validation:",
            response.answer_validation,
        )

    if response.claim_grounding is not None:
        print(
            "Claim grounding:",
            response.claim_grounding,
        )

finally:
    data_source.close()
```

The first inference call loads the configured model into memory. Model download, memory use, and inference latency depend on the model and the available hardware.

---

## Synthetic Dataset

DataPilot includes a reproducible synthetic enterprise sales dataset for development and testing.

The default generator configuration uses:

| Entity | Default size |
|---|---:|
| Customers | 1,000 |
| Products | 200 |
| Employees | 100 |
| Locations | 12 |
| Orders | 25,000 |
| Date range | 2024-01-01 to 2025-12-31 |
| Random seed | 42 |

The generated dataset contains dimension and fact tables.

### Dimension tables

| Table | Purpose |
|---|---|
| `dim_date` | Calendar attributes |
| `dim_customer` | Customer attributes |
| `dim_product` | Product attributes |
| `dim_employee` | Employee attributes |
| `dim_department` | Department attributes |
| `dim_location` | Geographic attributes |

### Fact tables

| Table | Purpose |
|---|---|
| `fact_orders` | Order-level records |
| `fact_sales` | Sales transactions |
| `fact_returns` | Return transactions |
| `fact_targets` | Business target records |

The generated data is synthetic. It is intended for local development and repeatable testing, not as a representation of actual business performance.

For additional model details, see [`docs/data-model.md`](docs/data-model.md).

---

## Security and Validation

DataPilot applies validation boundaries at multiple stages.

### SQL validation

The SQL validation layer uses SQLGlot to parse generated SQL and enforce application-level execution rules.

The current policy includes:

- One SQL statement per execution.
- Read-only query statements.
- Rejection of write and schema-modifying statements.
- Table authorization.
- Column authorization.
- SQL length limits.
- Bounded query results.

The default maximum result size is 10,000 rows.

### Analytics plan validation

The analytics plan validator checks:

- Request identifiers.
- Input mappings.
- Column availability.
- Data-type compatibility.
- Period availability.
- Aggregation requirements.
- Dependency references.
- Dependency cycles.
- Operation compatibility.
- Trusted metadata requirements for contribution analysis.

Invalid individual requests can be skipped while independent valid requests are preserved. Fatal plan-level errors prevent execution.

### Answer validation

The answer validator checks whether generated numerical and analytical statements are supported by the supplied evidence.

### Claim-level grounding

Claim grounding evaluates the metric and analytical context of candidate claims against structured evidence facts.

It distinguishes grounded, unsupported, and ambiguous claims.

### Security boundary

These controls are application-level safeguards. They should not be interpreted as a complete security certification or a guarantee against every SQL attack, prompt injection, model failure, or operational risk.

A production deployment would require additional security review, access controls, resource limits, monitoring, and operational hardening.

---

## Repository Structure

```text
datapilot-ai-analyst/
│
├── data/
│   └── sample/
│
├── docs/
│   └── data-model.md
│
├── src/
│   └── datapilot/
│       ├── agents/
│       │   ├── graph.py
│       │   ├── nodes.py
│       │   ├── runtime.py
│       │   ├── state.py
│       │   └── README.md
│       │
│       ├── analytics/
│       │   ├── analyzer.py
│       │   ├── answer.py
│       │   ├── answer_validation.py
│       │   ├── claim_context.py
│       │   ├── claim_grounding.py
│       │   ├── contribution.py
│       │   ├── evidence.py
│       │   ├── executor.py
│       │   ├── facts.py
│       │   ├── period.py
│       │   ├── plan_validator.py
│       │   ├── planner.py
│       │   ├── planning.py
│       │   ├── root_cause.py
│       │   ├── segmentation.py
│       │   ├── trend.py
│       │   ├── variance.py
│       │   └── README.md
│       │
│       ├── data/
│       │   ├── build.py
│       │   ├── context.py
│       │   ├── duckdb.py
│       │   ├── generator.py
│       │   ├── loader.py
│       │   ├── quality.py
│       │   ├── schema.py
│       │   └── README.md
│       │
│       ├── evaluation/
│       │   └── README.md
│       │
│       ├── llm/
│       │   ├── local.py
│       │   ├── prompts.py
│       │   └── README.md
│       │
│       ├── sql/
│       │   ├── executor.py
│       │   ├── generator.py
│       │   ├── pipeline.py
│       │   ├── policy.py
│       │   ├── repair.py
│       │   ├── validator.py
│       │   └── README.md
│       │
│       ├── utils/
│       │   └── README.md
│       │
│       ├── visualization/
│       │   ├── analytics_adapter.py
│       │   ├── analytics_selection.py
│       │   ├── models.py
│       │   ├── renderer.py
│       │   ├── selector.py
│       │   └── README.md
│       │
│       └── README.md
│
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```

Each package README documents its own responsibilities and module boundaries.

---

## Testing

DataPilot uses Pytest for unit and integration testing.

The test suite covers the major application boundaries.

| Area | Coverage focus |
|---|---|
| Data | DuckDB access, schema inspection, dataset loading |
| SQL | Generation, validation, repair, execution |
| Analytics | Trends, comparisons, variance, contributions, segmentation |
| Planning | Plan contracts, validation, dependencies |
| Execution | Deterministic analytics execution and failure handling |
| Evidence | Evidence construction, serialization, fact registry |
| Answer validation | Numeric, contextual, and metric-aware validation |
| Claim grounding | Claim extraction, context matching, grounding outcomes |
| Visualization | Selection, adapters, specifications, rendering |
| Agent | Graph workflow and runtime response |

Run the complete suite:

```bash
pytest -q
```

Run a focused test module:

```bash
pytest tests/test_claim_context.py -q
```

Run Python compilation checks:

```bash
python -m compileall -q src/datapilot
```

Check whitespace and patch formatting:

```bash
git diff --check
```

**Latest verified result:** 540 tests passed on the `main` branch on November 28, 2026.

Test results are environment-dependent. Re-run the suite after changing code or dependencies.

---

## Implementation Status

The following table describes the current repository implementation.

| Capability | Status |
|---|---|
| Local MLX-LM inference | Implemented |
| DuckDB data access | Implemented |
| Schema discovery and context construction | Implemented |
| Natural-language SQL generation | Implemented |
| SQL parsing and validation | Implemented |
| SQL repair workflow | Implemented |
| LangGraph orchestration | Implemented |
| Deterministic result analysis | Implemented |
| Structured analytics planning | Implemented |
| Analytics plan validation | Implemented |
| Deterministic analytics execution | Implemented |
| Trend, comparison, variance and contribution analysis | Implemented |
| Segmentation and root-cause reconciliation | Implemented |
| Structured evidence construction | Implemented |
| Evidence fact registry | Implemented |
| Visualization selection and rendering | Implemented |
| Numeric and metric-aware answer validation | Implemented |
| Claim-context extraction | Implemented |
| Claim-level evidence grounding | Implemented |
| Dedicated evaluation framework and benchmark suite | Not yet implemented |
| Alternative inference backends | Not yet implemented |
| User-facing application interface | Not yet implemented |

---

## Development Direction

The next development work should build on the existing reliability foundation.

Areas for continued engineering include:

- Dedicated analytical evaluation datasets.
- Repeatable SQL and analytical accuracy benchmarks.
- Claim-grounding precision and recall evaluation.
- Regression suites for ambiguous and unsupported claims.
- Runtime performance and latency measurement.
- Expanded inference backend support.
- Additional data-source integrations.
- A user-facing application layer.
- Production deployment and operational hardening.

These are development directions, not claims of existing functionality.

---

## Contributing

Contributions, bug reports, technical discussions, and improvement proposals are welcome.

Before submitting a change:

1. Create a focused feature branch.
2. Keep changes within the relevant architectural layer.
3. Add or update tests for changed behavior.
4. Run the complete test suite.
5. Run `python -m compileall -q src/datapilot`.
6. Run `git diff --check`.
7. Document any public interface or architectural changes.

For changes affecting evidence contracts, analytics planning, or claim grounding, include tests that cover both supported and unsupported cases.

For larger architectural changes, discuss the design before implementation.

---

## License

The repository does not currently include a `LICENSE` file.

Public repository visibility does not by itself establish an open-source license or grant permission to reuse, redistribute, or modify the project. A license should be selected and added before the project is presented as formally open source.

---

<div align="center">

**DataPilot**

*Engineering a more reliable path from business questions to analytical evidence.*

[Repository](https://github.com/Er-Devanshu/datapilot-ai-analyst)

</div>