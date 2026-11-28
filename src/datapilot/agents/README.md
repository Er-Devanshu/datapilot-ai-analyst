# Agent Orchestration

The `agents` package owns the execution workflow of DataPilot.

It coordinates schema discovery, SQL generation, SQL validation, controlled repair, query execution, deterministic analytics, visualization, evidence construction, and answer composition.

The workflow is implemented using **LangGraph**.

## Responsibilities

The orchestration layer is responsible for:

1. Initializing and maintaining the agent state.
2. Coordinating the end-to-end analytical workflow.
3. Routing invalid SQL through a bounded repair path.
4. Preventing invalid SQL from reaching the execution stage.
5. Coordinating analytical planning and plan validation.
6. Executing validated analytical requests.
7. Selecting and rendering visualizations.
8. Building structured evidence.
9. Composing and validating the generated answer.
10. Exposing the workflow through the public `DataPilotAgent` runtime.

The package coordinates these operations. Domain-specific SQL, analytics, data, and visualization logic remains in its respective package.

## Package Structure

```text
agents/
├── graph.py
├── nodes.py
├── runtime.py
├── state.py
└── README.md
```

## Main Components

| Module | Responsibility |
|---|---|
| `graph.py` | Defines and compiles the LangGraph workflow, including conditional SQL repair routing |
| `nodes.py` | Implements the individual workflow nodes |
| `state.py` | Defines the shared state contract used by graph nodes |
| `runtime.py` | Exposes `DataPilotAgent`, `AgentResponse`, and the public request interface |

## Workflow

The current graph follows this execution sequence:

```mermaid
flowchart TD
    A["START"] --> B["Schema Discovery"]
    B --> C["SQL Generation"]
    C --> D["SQL Validation"]

    D -->|Valid| E["SQL Execution"]
    D -->|Invalid and attempts remain| F["SQL Repair"]
    F --> D

    D -->|Repair limit reached| X["Failure"]

    E --> G["Result Analysis"]
    G --> H["Analytics Planning"]
    H --> I["Analytics Execution"]
    I --> J["Visualization Selection"]
    J --> K["Visualization Rendering"]
    K --> L["Evidence Construction"]
    L --> M["Answer Composition"]

    M --> N["END"]
    X --> N
```

## SQL Repair Routing

SQL validation controls whether a query can proceed.

- A valid query is routed to SQL execution.
- An invalid query is routed to SQL repair when attempts remain.
- A repaired query returns to SQL validation.
- If the configured repair limit is reached, the graph terminates through the failure path.

The default maximum number of repair attempts is two. The value can be configured when constructing `DataPilotAgent` or building the graph.

## Analytics Workflow

After SQL execution, the graph coordinates the analytical workflow:

1. `ResultAnalyzer` summarizes the query result.
2. `AnalyticsPlanner` generates a structured plan.
3. `AnalyticsPlanValidator` validates the proposed operations.
4. `AnalyticsExecutor` executes accepted requests.
5. The visualization selector chooses an appropriate result.
6. `EvidenceBuilder` constructs structured evidence.
7. `AnswerComposer` generates and validates the response.

Analytical planning and execution are part of the current graph workflow, not merely standalone utilities.

## Public Runtime

The primary public entry point is:

```python
from datapilot.agents.runtime import DataPilotAgent
```

A runtime instance is initialized with:

- A configured `LocalLLM`.
- A `SchemaInspector`.
- A `SQLExecutor`.

Example:

```python
agent = DataPilotAgent(
    llm=llm,
    inspector=inspector,
    executor=sql_executor,
)

response = agent.ask(
    "Show total sales by region."
)
```

## AgentResponse

The runtime returns an `AgentResponse`.

Important fields include:

| Field | Description |
|---|---|
| `question` | Original user question |
| `status` | Workflow status |
| `sql` | Generated SQL when available |
| `result` | Query result DataFrame |
| `row_count` | Number of returned rows |
| `analysis` | Deterministic result analysis |
| `analytics_plan` | Proposed analytical plan |
| `analytics_plan_validation` | Validation outcome |
| `analytics_execution` | Successful, skipped, and failed analytical outcomes |
| `visualization` | Selected visualization specification |
| `rendered_visualization` | Rendered visualization output |
| `evidence` | Structured evidence |
| `answer` | Generated business-facing answer |
| `answer_validation` | Deterministic answer-validation result |
| `claim_grounding` | Claim-level evidence-grounding result |
| `error` | Error information when the request fails |

Some fields are optional because not every workflow stage necessarily produces an output.

## Design Principles

### Orchestration is not business logic

Graph nodes should coordinate package functionality rather than reimplement SQL, analytical, or visualization behavior.

### Explicit state transitions

The graph should make execution order and conditional routing visible.

### Bounded recovery

Repair loops must have explicit limits. An invalid query must not bypass validation.

### Failure transparency

Failed or skipped operations should remain distinguishable from successful analytical results.

### Response compatibility

Optional response fields should be added without unnecessarily breaking existing consumers.

## Testing

Run focused agent tests:

```bash
pytest tests/test_graph.py -q
```

```bash
pytest tests/test_runtime_answer_validation.py -q
```

Run the full suite:

```bash
pytest -q
```

For the complete system architecture, see the [root README](../../../../README.md).