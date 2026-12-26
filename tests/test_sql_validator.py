from __future__ import annotations

import pytest

from datapilot.sql.validator import SQLValidator


def test_valid_read_only_query() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        SELECT
            d.region,
            SUM(s.net_amount) AS revenue
        FROM fact_sales AS s
        JOIN dim_location AS d
            ON s.location_key = d.location_key
        GROUP BY d.region
        ORDER BY revenue DESC
        """,
        allowed_tables={
            "fact_sales",
            "dim_location",
        },
        allowed_columns={
            "fact_sales": {
                "location_key",
                "net_amount",
            },
            "dim_location": {
                "location_key",
                "region",
            },
        },
    )

    assert result.valid is True
    assert result.errors == ()
    assert "ORDER BY revenue DESC" in result.sql
    assert "LIMIT 10001" in result.sql


def test_write_statement_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        "DROP TABLE fact_sales",
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False


def test_unauthorized_table_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        "SELECT * FROM secret_table",
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False
    assert any(
        "Unauthorized tables" in error
        for error in result.errors
    )


def test_unauthorized_column_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        "SELECT s.password FROM fact_sales AS s",
        allowed_tables={"fact_sales"},
        allowed_columns={
            "fact_sales": {
                "sales_key",
                "net_amount",
            }
        },
    )

    assert result.valid is False
    assert any(
        "columns" in error.lower()
        for error in result.errors
    )


def test_unqualified_unique_column_is_allowed() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        SELECT region
        FROM fact_sales AS s
        JOIN dim_location AS d
            ON s.location_key = d.location_key
        """,
        allowed_tables={
            "fact_sales",
            "dim_location",
        },
        allowed_columns={
            "fact_sales": {
                "location_key",
                "net_amount",
            },
            "dim_location": {
                "location_key",
                "region",
            },
        },
    )

    assert result.valid is True


def test_unqualified_ambiguous_column_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        SELECT customer_id
        FROM fact_sales AS s
        JOIN dim_customer AS c
            ON s.customer_id = c.customer_id
        """,
        allowed_tables={
            "fact_sales",
            "dim_customer",
        },
        allowed_columns={
            "fact_sales": {
                "customer_id",
                "net_amount",
            },
            "dim_customer": {
                "customer_id",
                "customer_name",
            },
        },
    )

    assert result.valid is False
    assert any(
        "Ambiguous columns" in error
        for error in result.errors
    )


def test_qualified_columns_resolve_correctly_in_join() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        SELECT
            s.customer_id,
            c.customer_name
        FROM fact_sales AS s
        JOIN dim_customer AS c
            ON s.customer_id = c.customer_id
        """,
        allowed_tables={
            "fact_sales",
            "dim_customer",
        },
        allowed_columns={
            "fact_sales": {
                "customer_id",
                "net_amount",
            },
            "dim_customer": {
                "customer_id",
                "customer_name",
            },
        },
    )

    assert result.valid is True


def test_schema_qualified_table_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        "SELECT * FROM secret_schema.fact_sales",
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False
    assert any(
        "Unauthorized tables" in error
        for error in result.errors
    )


def test_catalog_qualified_table_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        "SELECT * FROM external_catalog.main.fact_sales",
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False


def test_authorized_cte_is_allowed() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        WITH sales_summary AS (
            SELECT
                region AS area,
                SUM(net_amount) AS revenue
            FROM fact_sales
            GROUP BY region
        )
        SELECT
            sales_summary.area,
            sales_summary.revenue
        FROM sales_summary
        """,
        allowed_tables={"fact_sales"},
        allowed_columns={
            "fact_sales": {
                "region",
                "net_amount",
            }
        },
    )

    assert result.valid is True


def test_unauthorized_table_inside_cte_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        WITH sales_summary AS (
            SELECT *
            FROM secret_table
        )
        SELECT *
        FROM sales_summary
        """,
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False
    assert any(
        "Unauthorized tables" in error
        for error in result.errors
    )


def test_unknown_cte_output_column_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        WITH sales_summary AS (
            SELECT region AS area
            FROM fact_sales
        )
        SELECT sales_summary.password
        FROM sales_summary
        """,
        allowed_tables={"fact_sales"},
        allowed_columns={
            "fact_sales": {
                "region",
                "net_amount",
            }
        },
    )

    assert result.valid is False


def test_derived_table_with_known_columns_is_allowed() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        SELECT derived.area
        FROM (
            SELECT region AS area
            FROM fact_sales
        ) AS derived
        """,
        allowed_tables={"fact_sales"},
        allowed_columns={
            "fact_sales": {
                "region",
                "net_amount",
            }
        },
    )

    assert result.valid is True


def test_duplicate_table_alias_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        SELECT s.net_amount
        FROM fact_sales AS s
        JOIN dim_location AS s
            ON s.location_key = s.location_key
        """,
        allowed_tables={
            "fact_sales",
            "dim_location",
        },
        allowed_columns={
            "fact_sales": {
                "net_amount",
                "location_key",
            },
            "dim_location": {
                "location_key",
                "region",
            },
        },
    )

    assert result.valid is False


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv_auto('data.csv')",
        "SELECT * FROM read_parquet('data.parquet')",
        "SELECT * FROM read_json_auto('data.json')",
    ],
)
def test_external_table_functions_are_rejected(
    sql: str,
) -> None:
    validator = SQLValidator()

    result = validator.validate(
        sql,
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False


def test_external_file_reading_function_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        SELECT read_text('/etc/passwd')
        FROM fact_sales
        """,
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False
    assert any(
        "External-access" in error
        for error in result.errors
    )


def test_result_limit_is_enforced() -> None:
    validator = SQLValidator(
        max_result_rows=10_000
    )

    result = validator.validate(
        "SELECT * FROM fact_sales LIMIT 50000",
        allowed_tables={"fact_sales"},
        allowed_columns={
            "fact_sales": {
                "sales_key",
            }
        },
    )

    assert result.valid is False
    assert any(
        "limit" in error.lower()
        for error in result.errors
    )


def test_unbounded_query_gets_sentinel_limit() -> None:
    validator = SQLValidator(
        max_result_rows=100
    )

    result = validator.validate(
        "SELECT * FROM fact_sales",
        allowed_tables={"fact_sales"},
    )

    assert result.valid is True
    assert "LIMIT 101" in result.sql


def test_automatic_limit_preserves_order_by() -> None:
    validator = SQLValidator(
        max_result_rows=100
    )

    result = validator.validate(
        """
        SELECT region, net_amount
        FROM fact_sales
        ORDER BY net_amount DESC
        """,
        allowed_tables={"fact_sales"},
    )

    assert result.valid is True
    assert "ORDER BY net_amount DESC" in result.sql
    assert result.sql.endswith("LIMIT 101")


def test_explicit_smaller_limit_is_preserved() -> None:
    validator = SQLValidator(
        max_result_rows=100
    )

    result = validator.validate(
        "SELECT * FROM fact_sales LIMIT 25",
        allowed_tables={"fact_sales"},
    )

    assert result.valid is True
    assert result.sql.endswith("LIMIT 25")
    assert "LIMIT 101" not in result.sql


def test_explicit_limit_equal_to_maximum_is_preserved() -> None:
    validator = SQLValidator(
        max_result_rows=100
    )

    result = validator.validate(
        "SELECT * FROM fact_sales LIMIT 100",
        allowed_tables={"fact_sales"},
    )

    assert result.valid is True
    assert result.sql.endswith("LIMIT 100")


def test_dynamic_limit_is_rejected() -> None:
    validator = SQLValidator(
        max_result_rows=100
    )

    result = validator.validate(
        """
        SELECT *
        FROM fact_sales
        LIMIT (SELECT COUNT(*) FROM fact_sales)
        """,
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False
    assert any(
        "Dynamic or unsupported LIMIT" in error
        for error in result.errors
    )


def test_fractional_limit_is_rejected() -> None:
    validator = SQLValidator(
        max_result_rows=100
    )

    result = validator.validate(
        "SELECT * FROM fact_sales LIMIT 10.5",
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False


def test_multiple_statements_are_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(
        """
        SELECT * FROM fact_sales;
        DROP TABLE fact_sales;
        """,
        allowed_tables={"fact_sales"},
    )

    assert result.valid is False


def test_empty_sql_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate("")

    assert result.valid is False


def test_non_string_sql_is_rejected() -> None:
    validator = SQLValidator()

    result = validator.validate(None)

    assert result.valid is False
    assert any(
        "must be a string" in error
        for error in result.errors
    )