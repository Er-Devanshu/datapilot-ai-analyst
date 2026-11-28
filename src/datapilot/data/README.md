# Data Access and Schema Layer

The `data` package provides the data-access and schema-discovery functionality used by DataPilot.

It acts as the boundary between the agent workflow and the underlying analytical database.

The current implementation uses DuckDB as its analytical data source.

## Responsibilities

The data layer owns:

- DuckDB connection management.
- Dataset loading from CSV files.
- Database schema inspection.
- Table and column metadata.
- Schema-context preparation.
- Synthetic dataset generation.
- Dataset-quality validation.

It does not own SQL generation, analytical calculations, or agent orchestration.

## Package Structure

```text
data/
├── build.py
├── context.py
├── duckdb.py
├── generator.py
├── loader.py
├── quality.py
├── schema.py
└── README.md
```

## Components

| Module | Responsibility |
|---|---|
| `duckdb.py` | Implements the DuckDB data-source connection and query-access interface |
| `loader.py` | Loads CSV datasets into DuckDB tables |
| `schema.py` | Defines schema metadata models and `SchemaInspector` |
| `context.py` | Builds schema context for downstream agent and SQL components |
| `generator.py` | Generates reproducible synthetic enterprise data |
| `quality.py` | Validates generated datasets using data-quality checks |
| `build.py` | Coordinates dataset generation, validation, and CSV output |

## DuckDB Data Source

`DuckDBDataSource` provides the database connection used by the application.

It supports:

- File-backed DuckDB databases.
- In-memory DuckDB databases.
- Connection lifecycle management.
- SQL execution.
- DataFrame retrieval.
- Context-manager usage.

Example:

```python
from datapilot.data.duckdb import DuckDBDataSource

data_source = DuckDBDataSource(
    database_path="data/datapilot.duckdb"
)

data_source.connect()

try:
    result = data_source.fetch_dataframe(
        "SELECT 1 AS health_check"
    )
finally:
    data_source.close()
```

The default database path is `:memory:`.

## Dataset Loading

`DuckDBDatasetLoader` loads CSV files from a configured directory.

Each CSV file is loaded as a DuckDB table using the file name as the table name.

Example:

```python
from datapilot.data.duckdb import DuckDBDataSource
from datapilot.data.loader import DuckDBDatasetLoader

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

    print(loader.list_loaded_tables())
finally:
    data_source.close()
```

The configured directory must exist and contain CSV files.

## Schema Inspection

`schema.py` defines the schema metadata models:

| Model | Purpose |
|---|---|
| `ColumnInfo` | Describes a database column |
| `TableInfo` | Describes a table and its columns |
| `SchemaInspector` | Inspects the available DuckDB schema |

The inspector uses DuckDB's `information_schema` views.

It supports:

- Listing user-visible tables.
- Describing an individual table.
- Inspecting all available tables.

Example:

```python
from datapilot.data.schema import SchemaInspector

inspector = SchemaInspector(data_source)

tables = inspector.list_tables()
schema = inspector.inspect()
```

The compatibility aliases `ColumnSchema` and `TableSchema` are also exposed.

## Schema Context

`SchemaContextBuilder` uses the inspected database schema to prepare context for downstream components.

This context is supplied to the SQL-generation workflow so that generated queries can use the available table and column information.

Schema context is descriptive input. SQL validation remains a separate execution safeguard.

## Synthetic Dataset

DataPilot provides a synthetic enterprise sales dataset for local development and testing.

The default configuration includes:

| Entity | Count |
|---|---:|
| Customers | 1,000 |
| Products | 200 |
| Employees | 100 |
| Locations | 12 |
| Orders | 25,000 |
| Date range | 2024-01-01 to 2025-12-31 |
| Random seed | 42 |

The dataset contains six dimension tables and four fact tables.

### Generate the dataset

From the repository root:

```bash
python -m datapilot.data.build
```

The build process:

1. Creates the configured synthetic tables.
2. Runs dataset-quality validation.
3. Stops if validation fails.
4. Saves the generated CSV files under `data/sample/`.
5. Prints a summary of the generated tables.

The dataset is reproducible using the configured random seed.

## Data Flow

```mermaid
flowchart TD
    A["Synthetic CSV Files"] --> B["DuckDBDatasetLoader"]
    B --> C["DuckDBDataSource"]
    C --> D["SchemaInspector"]
    D --> E["SchemaContextBuilder"]
    E --> F["Agent and SQL Generation"]
```

## Design Principles

- Database connection ownership remains in the data layer.
- Schema metadata is represented through explicit models.
- Dataset loading is separate from query execution.
- Synthetic data generation is reproducible.
- Generated data is validated before being saved.
- Schema discovery does not replace SQL authorization or validation.

## Testing

Run data-related tests:

```bash
pytest tests/test_duckdb.py -q
```

Run the full test suite:

```bash
pytest -q
```

For the overall architecture, see the [root README](../../../../README.md).