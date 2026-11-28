# Visualization Layer

The `visualization` package converts query and analytical results into structured visualization specifications and rendered outputs.

It separates visualization selection from rendering so that analytical logic does not depend on a particular presentation implementation.

## Responsibilities

The visualization layer owns:

- Visualization specification models.
- Deterministic chart selection.
- Analytics-result adaptation.
- Analytics-aware visualization selection.
- Rendering through Plotly.
- Visualization provenance metadata.

It does not generate SQL or perform the underlying business calculations.

## Package Structure

```text
visualization/
├── analytics_adapter.py
├── analytics_selection.py
├── models.py
├── renderer.py
├── selector.py
└── README.md
```

## Components

| Module | Responsibility |
|---|---|
| `models.py` | Defines the structured visualization specification |
| `selector.py` | Selects a chart based on query-result DataFrame structure |
| `analytics_adapter.py` | Converts supported analytical execution results into visualization-ready data |
| `analytics_selection.py` | Prefers supported analytical outputs and falls back to query-result selection |
| `renderer.py` | Renders visualization specifications using Plotly |

## Visualization Specification

`VisualizationSpec` represents a visualization independently of its rendering.

The specification can contain:

- Chart type.
- X-axis column.
- Y-axis column.
- Color column.
- Title.
- Orientation.
- Sort column.
- Sort direction.
- Result limit.

The currently supported chart types are:

| Chart type | Intended use |
|---|---|
| `bar` | Compare values across categories |
| `line` | Display movement across an ordered or temporal dimension |
| `scatter` | Explore relationships between numeric measures |
| `histogram` | Display the distribution of a numeric measure |
| `table` | Present tabular results or data without a suitable chart structure |

## Deterministic Selection

`VisualizationSelector` examines the structure of a query-result DataFrame.

Its current selection logic considers:

- Numeric columns.
- Datetime columns.
- Categorical columns.
- Recognizable temporal column names.
- Number of unique categories.

Examples of selection behavior:

| Result structure | Selected visualization |
|---|---|
| Temporal dimension and numeric measure | Line chart |
| Two or more numeric measures | Scatter plot |
| Categorical dimension and numeric measure with a manageable category count | Bar chart |
| Numeric measure without a suitable dimension | Histogram |
| No suitable chart structure | Table |

The selector uses a maximum category threshold of 20 for its categorical bar-chart path.

An empty DataFrame produces a table specification with a no-data title.

## Analytics-aware Selection

`AnalyticsAwareVisualizationSelector` prefers supported, non-empty analytical outputs over the raw query result.

The selection process is:

1. Inspect available analytical executions.
2. Adapt a supported result into visualization-ready data.
3. Build a visualization specification.
4. Preserve the analytical request identifier and source.
5. Use the query-result selector as a fallback when no supported non-empty analytical visualization is available.

The selected visualization includes provenance metadata such as:

- Source.
- Request identifier.
- Selection reason.

This helps distinguish a visualization derived from an analytical operation from one derived directly from the original query result.

## Rendering

`VisualizationRenderer` consumes a visualization specification and its associated DataFrame.

Plotly is used for rendering the supported chart types.

The renderer is separate from chart selection so that the specification can be inspected and tested independently.

## Visualization Flow

```mermaid
flowchart TD
    A["Query Result"] --> B["Analytics Execution Results"]

    B --> C["Analytics-aware Selector"]
    C -->|Supported non-empty result| D["Analytics Adapter"]
    C -->|No suitable result| E["Query-result Selector"]

    D --> F["Visualization Specification"]
    E --> F

    F --> G["Plotly Renderer"]
    G --> H["Rendered Visualization"]
```

## Design Principles

1. Visualization selection should be deterministic.
2. Specifications should remain separate from rendering.
3. Analytical outputs should be preferred when they provide a suitable visualization.
4. Query-result visualization should remain available as a fallback.
5. Visualization metadata should preserve source and request provenance.
6. A chart is a representation of results, not independent evidence for a business claim.

## Testing

Run visualization-related tests:

```bash
pytest tests/test_analytics_visualization_selection.py -q
```

```bash
pytest tests/test_analytics_visualization_adapter.py -q
```

Run the complete suite:

```bash
pytest -q
```

For the overall architecture, see the [root README](../../../../README.md).