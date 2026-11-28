
<div align="center">

# DataPilot

### The Open-Source AI Data Analyst

**From natural-language questions to validated, evidence-backed business insights.**

An agentic data analytics system that combines local LLM inference, SQL generation and validation, deterministic analytical execution, structured evidence, and automated visualization.

<br/>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?style=for-the-badge)](https://www.langchain.com/langgraph)
[![DuckDB](https://img.shields.io/badge/Database-DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![MLX](https://img.shields.io/badge/Inference-Apple_MLX-black?style=for-the-badge&logo=apple)](https://github.com/ml-explore/mlx)
[![SQLGlot](https://img.shields.io/badge/SQL-SQLGlot-4479A1?style=for-the-badge)](https://sqlglot.com/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly-3F4F75?style=for-the-badge&logo=plotly)](https://plotly.com/)

<br/>

**[Architecture](#-architecture) · [Capabilities](#-core-capabilities) · [Quick Start](#-quick-start) · [Roadmap](#-roadmap) · [Contributing](#-contributing)**

</div>

---

## Table of Contents

- [Introduction](#-introduction)
- [Why DataPilot?](#-why-datapilot)
- [Core Capabilities](#-core-capabilities)
- [Architecture](#-architecture)
- [How It Works](#-how-it-works)
- [Technology Stack](#-technology-stack)
- [Quick Start](#-quick-start)
- [Example Usage](#-example-usage)
- [Sample Dataset](#-sample-dataset)
- [Trust, Validation and Security](#-trust-validation-and-security)
- [Project Structure](#-project-structure)
- [Testing](#-testing)
- [Development Status](#-development-status)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🔎 Introduction

Business intelligence should not require every user to understand SQL, database schemas, joins, measures, or analytical techniques.

A business user should be able to ask:

> Why did revenue decline compared with the previous period?

And receive more than a generated SQL query.

They should receive a structured analytical response supported by calculations, relevant comparisons, visualizations, and traceable evidence.

**DataPilot is an open-source, agentic AI Data Analyst designed to make that interaction possible.**

It brings together:

- Natural-language-to-SQL generation.
- Database schema discovery.
- SQL parsing and security validation.
- Controlled SQL repair and execution.
- Multi-step analytical planning.
- Deterministic statistical and business analysis.
- Structured evidence construction.
- Automated visualization selection and rendering.
- Evidence-grounded answer generation.
- Deterministic answer validation.

The central design principle is simple:

**Let the LLM interpret and orchestrate. Let deterministic components calculate, validate, and establish what the evidence supports.**

---

## 💡 Why DataPilot?

Generating syntactically valid SQL does not automatically produce a correct business answer.

An AI Data Analyst must deal with several independent problems:

| Challenge | What DataPilot does |
|---|---|
| Schema ambiguity | Discovers available tables and columns |
| SQL correctness | Parses and validates generated SQL |
| Unsafe execution | Enforces read-only query policies |
| Query failures | Supports controlled SQL repair and retry |
| Analytical complexity | Plans multiple deterministic analyses |
| Numerical reliability | Calculates results through deterministic components |
| Metric interpretation | Preserves analytical mappings and fact provenance |
| Visualization choice | Selects charts using result and analysis metadata |
| Unsupported claims | Validates generated answers against structured evidence |

DataPilot is not intended to be another thin wrapper around an LLM and a database.

It is being developed as a modular analytical system with explicit contracts between its components.

---

## 🚀 Core Capabilities

### 1. Natural Language Analytics

Users can express business questions in ordinary language.

Examples:

```text
What is the total revenue by region?

Which products have the highest sales?

Compare revenue between two quarters.

Show the monthly revenue trend.

Which categories contributed most to the change?

How does actual performance compare with the reference?
```

The agent uses database schema context to translate the question into SQL.

### 2. Agentic SQL Generation

DataPilot uses a language model to generate SQL using the available database schema.

The SQL pipeline includes:

- Schema-aware prompt construction.
- SQL generation.
- SQL parsing and validation.
- Table and column authorization.
- Read-only query enforcement.
- Bounded result sizes.
- Controlled repair and retry.

### 3. Multi-Step Analytical Planning

A complex business question may require multiple analytical operations.

DataPilot supports structured analytical requests such as:

| Analysis | Purpose |
|---|---|
| Trend | Examine movement across periods |
| Period comparison | Compare two aggregated values |
| Variance | Calculate actual versus reference differences |
| Contribution | Decompose a change across categories |
| Segmentation | Analyze measures across segments |
| Root-cause decomposition | Reconcile overall variance with category contributions |

The LLM can propose an analytical plan. A deterministic validator checks the plan before execution.

Root-cause decomposition represents contribution reconciliation; it is not proof of causation.

### 4. Deterministic Analytics

Numerical calculations are performed by Python-based analytical components rather than delegated to free-form LLM arithmetic.

This separates analytical computation from natural-language explanation.

### 5. Evidence Construction

DataPilot builds structured evidence from analytical results.

Evidence can include:

- Numeric summaries.
- Category summaries.
- Analytical execution results.
- Request identifiers.
- Skipped analyses and fatal errors.
- Visualization metadata.
- Provenance information.

### 6. Answer Validation

Generated answers are checked against structured evidence.

Current validation includes:

- Numeric evidence matching.
- Percentage versus absolute-value distinction.
- Currency notation consistency.
- Directional consistency.
- Causal-language checks when root-cause decomposition is present.

Metric-level fact grounding is being expanded as part of the current development roadmap.

### 7. Automated Visualization

DataPilot selects and renders visualizations using structured specifications.

Supported chart types include:

- Bar charts.
- Line charts.
- Scatter plots.
- Histograms.
- Tables.

Plotly is used for rendering.

---

## 🏗 Architecture

DataPilot uses a modular architecture with LangGraph coordinating the execution workflow.

```mermaid
flowchart TD
    A["Business Question"] --> B["Schema Discovery"]
    B --> C["SQL Generation"]
    C --> D["SQL Validation"]

    D -->|Invalid| E["SQL Repair"]
    E --> D

    D -->|Valid| F["SQL Execution"]
    F --> G["Deterministic Result Analysis"]

    G --> H["Analytics Planning"]
    H --> I["Plan Validation"]
    I --> J["Analytics Execution"]

    J --> K["Visualization Selection"]
    K --> L["Visualization Rendering"]

    L --> M["Evidence Construction"]
    M --> N["Answer Composition"]
    N --> O["Answer Validation"]
    O --> P["Business Insight"]
```

### Architectural Layers

| Layer | Responsibility |
|---|---|
| Agent Orchestration | Coordinates the end-to-end workflow |
| Data | Database access and schema discovery |
| LLM | Local language-model inference and prompts |
| SQL | Generation, validation, repair, and execution |
| Analytics | Planning, deterministic calculations, and evidence |
| Visualization | Chart selection, specifications, and rendering |
| Evaluation | Dedicated space for quality and benchmark capabilities |

### Design Philosophy

DataPilot separates responsibilities to avoid making the LLM the source of truth for every operation.

```text
       LANGUAGE MODEL
              |
       Interpretation
       Planning proposals
       SQL generation
       Answer composition
              |
              v
    DETERMINISTIC COMPONENTS
              |
       SQL validation
       Plan validation
       Analytical calculations
       Evidence construction
       Answer validation
              |
              v
       TRACEABLE OUTPUT
```

---

## ⚙ How It Works

Consider the question:

> Why did revenue decline in the latest period compared with the reference period?

### Step 1 — Understand the data

The schema inspector discovers the available database tables, columns, and data types.

### Step 2 — Generate SQL

The local language model receives the business question and schema context and proposes SQL.

### Step 3 — Validate the query

SQLGlot parses the generated query. DataPilot checks the statement type, allowed tables and columns, and result limits.

### Step 4 — Repair when necessary

Invalid SQL can be sent through a controlled repair loop. The repaired query must pass validation before execution.

### Step 5 — Execute and analyze

The validated query runs against DuckDB.

The result analyzer calculates numeric and categorical summaries.

### Step 6 — Plan additional analyses

The analytics planner proposes structured operations. The plan validator checks column mappings, data types, periods, dependencies, and operation compatibility.

### Step 7 — Execute analytical operations

Validated operations calculate trends, comparisons, variances, contributions, and segment-level results.

### Step 8 — Visualize

The visualization selector chooses an appropriate chart specification and the renderer produces a Plotly figure.

### Step 9 — Build evidence

DataPilot combines the analytical outputs, summaries, and provenance into structured evidence.

### Step 10 — Compose and validate the answer

The LLM produces a business-friendly explanation using the supplied evidence. Deterministic validation checks supported numerical and analytical claims.

---

## 🧰 Technology Stack

| Area | Technology |
|---|---|
| Programming language | Python 3.12 |
| Agent orchestration | LangGraph |
| Local LLM inference | MLX / MLX-LM |
| Default model | Qwen3-8B-MLX-8bit |
| Analytical database | DuckDB |
| Data processing | Pandas, Polars |
| SQL parsing | SQLGlot |
| Data interchange | PyArrow |
| Visualization | Plotly |
| Data models and validation | Pydantic |
| Testing | Pytest |
| Version control | Git and GitHub |

### Local-first inference

The current local inference implementation uses Apple's MLX ecosystem.

The default configuration is:

```python
LocalLLMConfig(
    model_name="Qwen/Qwen3-8B-MLX-8bit",
    max_tokens=512,
    temperature=0.0,
)
```

The model is loaded locally through MLX-LM. The current implementation is designed for Apple Silicon; alternative inference backends are not yet part of the implemented runtime.

---

## 🖥 Quick Start

### Prerequisites

- macOS on Apple Silicon.
- Python 3.12.
- Git.
- Sufficient memory and storage for the selected local model.

### 1. Clone the repository

```bash
git clone https://github.com/Er-Devanshu/datapilot-ai-analyst.git

cd datapilot-ai-analyst
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt

pip install -e .
```

### 4. Generate the sample dataset

```bash
python -m datapilot.data.build
```

The generator creates a reproducible synthetic enterprise dataset and validates it before saving the CSV files under:

```text
data/sample/
```

### 5. Run the automated tests

```bash
pytest -q
```

---

## 💻 Example Usage

The following example demonstrates how to initialize the current runtime using the generated dataset.

```python
from datapilot.agents.runtime import DataPilotAgent
from datapilot.data.duckdb import DuckDBDataSource
from datapilot.data.loader import DuckDBDatasetLoader
from datapilot.data.schema import SchemaInspector
from datapilot.llm.local import LocalLLM, LocalLLMConfig
from datapilot.sql.executor import SQLExecutor


# 1. Initialize DuckDB.
data_source = DuckDBDataSource(
    database_path="data/datapilot.duckdb"
)

data_source.connect()


# 2. Load the generated dataset.
loader = DuckDBDatasetLoader(
    data_source=data_source,
    csv_directory="data/sample",
)

loader.load()


# 3. Discover the database schema.
inspector = SchemaInspector(data_source)


# 4. Configure the local language model.
llm = LocalLLM(
    LocalLLMConfig(
        model_name="Qwen/Qwen3-8B-MLX-8bit",
        max_tokens=512,
        temperature=0.0,
    )
)


# 5. Initialize the SQL execution boundary.
sql_executor = SQLExecutor(
    data_source=data_source
)


# 6. Initialize DataPilot.
agent = DataPilotAgent(
    llm=llm,
    inspector=inspector,
    executor=sql_executor,
)


# 7. Ask a business question.
response = agent.ask(
    "Show total sales by region."
)


# 8. Inspect the response.
print("Status:", response.status)
print("Answer:", response.answer)
print("SQL:", response.sql)
print("Rows:", response.row_count)

if response.answer_validation:
    print(
        "Answer validation:",
        response.answer_validation.valid,
    )

data_source.close()
```

**Note:** The first inference call loads the configured model into memory. Model download and inference requirements depend on the selected model and available hardware.

---

## 📊 Sample Dataset

DataPilot includes a synthetic enterprise sales dataset for development and testing.

The dataset generator creates ten related analytical tables.

### Dimension Tables

| Table | Description |
|---|---|
| `dim_date` | Calendar and time attributes |
| `dim_customer` | Customer attributes and segments |
| `dim_product` | Product information |
| `dim_employee` | Employee information |
| `dim_department` | Department hierarchy |
| `dim_location` | Geographic attributes |

### Fact Tables

| Table | Description |
|---|---|
| `fact_orders` | Order-level information |
| `fact_sales` | Sales transactions |
| `fact_returns` | Return transactions |
| `fact_targets` | Business targets |

The default generator configuration includes:

- 1,000 customers.
- 200 products.
- 100 employees.
- 12 locations.
- 25,000 orders.
- A date range from January 2024 through December 2025.

The generator uses a reproducible random seed and runs data-quality checks before saving the dataset.

The dataset is synthetic and does not require proprietary business information.

---

## 🔐 Trust, Validation and Security

AI-generated SQL and natural-language answers must be treated as untrusted until validated.

DataPilot applies multiple validation boundaries.

### SQL Security

The SQL execution pipeline enforces:

- Single-statement queries.
- Read-only query operations.
- Table authorization.
- Column authorization.
- SQL length constraints.
- Bounded result sizes.

The default maximum SQL result size is 10,000 rows.

SQL is validated before execution, and the executor performs its own validation at the execution boundary.

### Analytical Plan Validation

LLM-generated analytical plans are proposals, not trusted instructions.

The deterministic plan validator checks:

- Request identifiers.
- Required input mappings.
- Column availability.
- Data-type compatibility.
- Period availability.
- Aggregation requirements.
- Dependency ordering.
- Operation compatibility.

Invalid individual analyses can be skipped while independent valid analyses are retained. Fatal plan-level errors are reported explicitly.

### Evidence-grounded Answers

The answer composer is instructed to use structured evidence as its source of factual claims.

The answer validator checks supported numerical and directional claims and flags potential unsupported causal statements.

Validation findings are non-blocking: they do not silently rewrite the generated answer.

### Important Limitation

These controls are application-level safeguards, not a claim of complete protection against every database attack, prompt injection, or model failure. Production deployment requires additional security review and operational controls.

---

## 📁 Project Structure

```text
datapilot-ai-analyst/
│
├── data/
│   └── sample/
│       ├── dim_customer.csv
│       ├── dim_date.csv
│       ├── dim_department.csv
│       ├── dim_employee.csv
│       ├── dim_location.csv
│       ├── dim_product.csv
│       ├── fact_orders.csv
│       ├── fact_returns.csv
│       ├── fact_sales.csv
│       └── fact_targets.csv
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
│       │   └── state.py
│       │
│       ├── analytics/
│       │   ├── analyzer.py
│       │   ├── answer.py
│       │   ├── answer_validation.py
│       │   ├── contribution.py
│       │   ├── evidence.py
│       │   ├── executor.py
│       │   ├── facts.py
│       │   ├── period.py
│       │   ├── planning.py
│       │   ├── planner.py
│       │   ├── root_cause.py
│       │   ├── segmentation.py
│       │   ├── trend.py
│       │   └── variance.py
│       │
│       ├── data/
│       │   ├── build.py
│       │   ├── context.py
│       │   ├── duckdb.py
│       │   ├── generator.py
│       │   ├── loader.py
│       │   ├── quality.py
│       │   └── schema.py
│       │
│       ├── evaluation/
│       │
│       ├── llm/
│       │   ├── local.py
│       │   └── prompts.py
│       │
│       ├── sql/
│       │   ├── executor.py
│       │   ├── generator.py
│       │   ├── pipeline.py
│       │   ├── policy.py
│       │   ├── repair.py
│       │   └── validator.py
│       │
│       ├── utils/
│       │
│       └── visualization/
│           ├── analytics_adapter.py
│           ├── analytics_selection.py
│           ├── models.py
│           ├── renderer.py
│           └── selector.py
│
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🧪 Testing

DataPilot uses Pytest for automated testing.

The test suite covers:

| Area | Testing focus |
|---|---|
| SQL | Parsing, validation, execution and repair |
| Data | Schema inspection and DuckDB access |
| Analytics | Trends, comparisons, variance and contributions |
| Planning | Request validation and dependency handling |
| Evidence | Structured serialization and provenance |
| Answers | Numerical, currency, directional and causal validation |
| Visualization | Selection, specifications and rendering |
| Agent | Graph execution and runtime integration |

Run the complete suite:

```bash
pytest -q
```

Run a focused test module:

```bash
pytest tests/test_analytics_facts.py -q
```

Run whitespace and patch validation:

```bash
git diff --check
```

---

## 🚧 Development Status

DataPilot is under active development.

The following reflects the current implementation rather than a promise of completed product features.

| Capability | Status |
|---|---|
| Local MLX model integration | Implemented |
| DuckDB data access | Implemented |
| Schema discovery | Implemented |
| Natural-language SQL generation | Implemented |
| SQL parsing and validation | Implemented |
| Controlled SQL repair | Implemented |
| Deterministic result analysis | Implemented |
| Structured analytics planning | Implemented |
| Analytics execution | Implemented |
| Evidence construction | Implemented |
| Structured evidence fact registry | Implemented |
| Visualization selection and rendering | Implemented |
| Numeric and directional answer validation | Implemented |
| Metric-level answer validation | In progress |
| Dedicated evaluation benchmarks | Planned |
| User-facing application interface | Planned |

---

## 🗺 Roadmap

The project is being developed incrementally, with an emphasis on correctness, modularity, and measurable quality.

### Foundation

- [x] Local LLM integration.
- [x] DuckDB data platform.
- [x] Schema discovery.
- [x] SQL generation and validation.
- [x] SQL repair workflow.
- [x] LangGraph agent orchestration.

### Analytical Intelligence

- [x] Deterministic result analysis.
- [x] Structured analytics planning.
- [x] Analytics plan validation.
- [x] Multi-operation analytics execution.
- [x] Visualization selection and rendering.
- [x] Structured evidence serialization.
- [x] Deterministic answer validation.
- [x] Structured evidence fact registry.
- [ ] Metric-level answer grounding.
- [ ] Context-aware analytical validation.

### Evaluation and Productization

- [ ] Analytical benchmark datasets.
- [ ] SQL and analytical accuracy evaluation.
- [ ] Answer-groundedness evaluation.
- [ ] Performance and latency measurement.
- [ ] Expanded inference backend support.
- [ ] User-facing application interface.
- [ ] Deployment and operational documentation.

---

## 🤝 Contributing

Contributions, technical discussions, bug reports, and suggestions are welcome.

If you would like to contribute:

1. Fork the repository.
2. Create a focused feature branch.
3. Add or update tests for your changes.
4. Run the full test suite.
5. Ensure `git diff --check` passes.
6. Submit a pull request with a clear description of the change.

For larger architectural changes, open an issue or discussion before implementation.

---

## 📄 License

The repository's license declaration will be added here once the project license is established.

---

<div align="center">

### Built to make data analytics more accessible, reliable, and transparent.

**DataPilot — Ask better questions. Get evidence-backed answers.**

[GitHub Repository](https://github.com/Er-Devanshu/datapilot-ai-analyst)

</div>
