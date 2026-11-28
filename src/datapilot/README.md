# DataPilot Python Package

`datapilot` is the core Python package powering the DataPilot AI Analyst.

It provides the application components required to transform a natural-language business question into a validated query, deterministic analytical results, structured evidence, and a grounded response.

## Package Responsibilities

The package is organized around explicit architectural boundaries.

| Package | Responsibility |
|---|---|
| `agents` | LangGraph orchestration, workflow nodes, state, and public runtime |
| `analytics` | Analytical planning, deterministic execution, evidence, answer validation, and claim grounding |
| `data` | DuckDB access, schema discovery, dataset loading, and synthetic data generation |
| `llm` | Local language-model inference and prompt construction |
| `sql` | SQL generation, validation, repair, and execution |
| `visualization` | Visualization selection, specifications, adaptation, and rendering |
| `evaluation` | Reserved for evaluation-related functionality |
| `utils` | Reserved for shared, cross-cutting utilities |

## Application Flow

```mermaid
flowchart TD
    A["DataPilotAgent"] --> B["LangGraph Workflow"]

    B --> C["Data and Schema"]
    B --> D["LLM"]
    B --> E["SQL"]

    E --> F["DuckDB Execution"]
    F --> G["Analytics"]

    G --> H["Visualization"]
    G --> I["Evidence"]

    I --> J["Answer Composition"]
    J --> K["Answer Validation"]
    J --> L["Claim Grounding"]

    K --> M["AgentResponse"]
    L --> M
```

## Main Runtime Interface

The public runtime is exposed through `DataPilotAgent`.

```python
from datapilot.agents.runtime import DataPilotAgent
```

The runtime coordinates the configured language model, schema inspector, SQL executor, and LangGraph workflow.

A request is submitted using:

```python
response = agent.ask(
    "Show total sales by region."
)
```

The returned `AgentResponse` can contain:

- Original question.
- Execution status.
- Generated SQL.
- Query result DataFrame.
- Row count.
- Deterministic analysis.
- Analytics plan and validation.
- Analytics execution results.
- Visualization specification and rendered output.
- Structured evidence.
- Generated answer.
- Answer-validation result.
- Claim-grounding result.
- Error details when execution fails.

Optional response fields may be unavailable when the corresponding stage did not execute successfully or did not produce an output.

## Package Design Principles

### Explicit ownership

Each package owns a specific technical responsibility. Agent orchestration should not become the home for analytical calculations, and generic utilities should not contain domain-specific business rules.

### Deterministic boundaries

Language-model output is treated as a proposal or generated explanation. SQL, analytical plans, calculations, and answer claims are checked by their respective deterministic components.

### Structured contracts

The implementation uses typed models, dataclasses, and explicit validation results to make component interactions testable.

### Traceability

Analytical request identifiers and evidence fact context are preserved so that findings can be distinguished and evaluated.

## Development

Install the package from the repository root:

```bash
pip install -e .
```

Run the test suite:

```bash
pytest -q
```

Run compilation checks:

```bash
python -m compileall -q src/datapilot
```

For setup, architecture, usage, and project status, see the [root README](../../README.md).