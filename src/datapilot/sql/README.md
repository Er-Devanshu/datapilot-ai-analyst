# SQL Generation, Validation, and Execution

The `sql` package owns the SQL lifecycle in DataPilot.

It translates a natural-language question into a candidate query, validates that query against the configured execution policy, supports controlled repair, and executes only validated SQL against the configured data source.

Generated SQL is treated as untrusted input.

## Responsibilities

The SQL layer is responsible for:

- SQL generation from natural-language questions.
- Schema-aware prompt construction.
- SQL parsing and validation.
- Read-only query enforcement.
- Table and column authorization.
- Query-size and result-size limits.
- Controlled SQL repair.
- Query execution.
- Structured execution results.

## Package Structure

```text
sql/
├── executor.py
├── generator.py
├── pipeline.py
├── policy.py
├── repair.py
├── validator.py
└── README.md
```

## Components

| Module | Responsibility |
|---|---|
| `generator.py` | Generates SQL from a question and schema context |
| `validator.py` | Parses and validates SQL using SQLGlot |
| `policy.py` | Defines allowed tables, columns, and result-size policy |
| `repair.py` | Attempts to repair invalid SQL |
| `executor.py` | Executes validated SQL through the configured data source |
| `pipeline.py` | Coordinates SQL-generation, validation, repair, and execution behavior |

## SQL Generation

`SQLGenerator` receives:

- The user's natural-language question.
- The available schema context.

It uses the configured language model to produce a candidate SQL statement.

The generated statement is not executed directly.

## SQL Validation

`SQLValidator` uses SQLGlot with the DuckDB dialect to parse generated SQL.

The current validation boundary includes:

- Non-empty SQL.
- Maximum SQL length.
- Exactly one statement.
- Read-only query statement requirements.
- Rejection of write and schema-modifying operations.
- Table authorization.
- Column authorization.
- Result-size enforcement.

The validator rejects statements such as:

- `INSERT`
- `UPDATE`
- `DELETE`
- `DROP`
- `ALTER`
- `CREATE`
- `TRUNCATE`
- `MERGE`

SQL command statements are also rejected.

### Default limits

| Setting | Default |
|---|---:|
| Maximum SQL length | 10,000 characters |
| Maximum result rows | 10,000 |

These limits are configurable in the validator and policy.

## SQL Security Policy

`SQLSecurityPolicy` represents the authorized database surface.

It contains:

- Allowed table names.
- Allowed columns for each table.
- Maximum result rows.

A policy can be constructed from the current database schema using `SchemaInspector`.

Example:

```python
from datapilot.data.schema import SchemaInspector
from datapilot.sql.policy import SQLSecurityPolicy

policy = SQLSecurityPolicy.from_schema(
    inspector=inspector,
    max_result_rows=10_000,
)
```

Schema-derived authorization should be reviewed and restricted further when an application requires a narrower data-access boundary.

## SQL Repair

`SQLRepairer` provides the repair component used when generated SQL fails validation or execution-related checks.

The repair path is controlled by the agent graph.

A repaired query must pass SQL validation before it can execute.

The default agent configuration allows two repair attempts.

## SQL Execution

`SQLExecutor` executes SQL through the configured `DuckDBDataSource`.

The execution boundary validates the query before sending it to the database.

Execution returns structured results for downstream analysis.

## SQL Lifecycle

```mermaid
flowchart TD
    A["Natural-language Question"] --> B["SQL Generator"]
    B --> C["Candidate SQL"]
    C --> D["SQL Validator"]

    D -->|Valid| E["SQL Executor"]
    D -->|Invalid| F["SQL Repairer"]

    F --> G["Repaired SQL"]
    G --> D

    E --> H["Query Result"]
    H --> I["Analytics Layer"]
```

The graph controls the repair-attempt limit and failure routing.

## Security Boundary

SQL validation is an application-level safeguard. It should not be treated as a substitute for database permissions, operating-system security, or deployment-level controls.

For production use:

- Use least-privilege database access.
- Restrict accessible tables and columns.
- Review generated SQL and execution policies.
- Apply resource and concurrency limits.
- Monitor query failures and resource consumption.
- Do not expose unrestricted database credentials to the model.

## Testing

Run SQL-related tests:

```bash
pytest tests/test_sql_validator.py -q
```

```bash
pytest tests/test_sql_repair.py -q
```

```bash
pytest tests/test_sql_executor.py -q
```

If a specific test module has a different name in the current checkout, use the corresponding available module.

Run the complete suite:

```bash
pytest -q
```

For the full execution architecture, see the [root README](../../../../README.md).