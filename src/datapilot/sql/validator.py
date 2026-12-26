from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp


@dataclass(frozen=True)
class SQLValidationResult:
    """Result of SQL security and safety validation."""

    valid: bool
    sql: str
    errors: tuple[str, ...]


class SQLValidator:
    """Validate and bound LLM-generated SQL before database execution."""

    BLOCKED_STATEMENTS = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.Alter,
        exp.Create,
        exp.TruncateTable,
        exp.Merge,
    )

    # Additional protection against DuckDB functions that can access
    # external files, databases, or query sources outside the policy.
    BLOCKED_FUNCTIONS = frozenset(
        {
            "read_csv",
            "read_csv_auto",
            "read_parquet",
            "read_json",
            "read_json_auto",
            "read_ndjson",
            "read_text",
            "read_blob",
            "read_file",
            "glob",
            "parquet_scan",
            "csv_scan",
            "json_scan",
            "sqlite_scan",
            "postgres_scan",
            "mysql_scan",
            "iceberg_scan",
            "delta_scan",
            "query",
            "query_table",
            "query_table_function",
            "write_csv",
            "write_parquet",
            "write_json",
        }
    )

    def __init__(
        self,
        max_sql_length: int = 10_000,
        max_result_rows: int = 10_000,
    ) -> None:
        if max_sql_length <= 0:
            raise ValueError(
                "max_sql_length must be greater than zero."
            )

        if max_result_rows <= 0:
            raise ValueError(
                "max_result_rows must be greater than zero."
            )

        self.max_sql_length = max_sql_length
        self.max_result_rows = max_result_rows

    def validate(
        self,
        sql: str,
        allowed_tables: set[str] | None = None,
        allowed_columns: dict[str, set[str]] | None = None,
    ) -> SQLValidationResult:
        """Validate SQL and enforce a database-level result bound."""

        if not isinstance(sql, str):
            return self._result(
                "",
                ["SQL query must be a string."],
            )

        sql = sql.strip()
        errors: list[str] = []

        if not sql:
            errors.append("SQL query cannot be empty.")
            return self._result(sql, errors)

        if len(sql) > self.max_sql_length:
            errors.append(
                f"SQL query exceeds the maximum "
                f"length of {self.max_sql_length} characters."
            )

        try:
            statements = sqlglot.parse(
                sql,
                dialect="duckdb",
            )
        except Exception as exc:
            errors.append(f"SQL parsing failed: {exc}")
            return self._result(sql, errors)

        if len(statements) != 1 or statements[0] is None:
            errors.append(
                "Exactly one SQL statement is required."
            )
            return self._result(sql, errors)

        statement = statements[0]

        if isinstance(statement, self.BLOCKED_STATEMENTS):
            errors.append(
                "Write or schema-modifying SQL is not allowed."
            )

        if isinstance(statement, exp.Command):
            errors.append(
                "SQL command statements are not allowed."
            )

        if not isinstance(statement, exp.Query):
            errors.append(
                "Only read-only query statements are allowed."
            )
            return self._result(sql, errors)

        cte_columns = self._get_cte_columns(
            statement,
            errors,
        )

        self._validate_functions(
            statement,
            errors,
        )

        self._validate_tables(
            statement=statement,
            allowed_tables=allowed_tables,
            cte_columns=cte_columns,
            errors=errors,
        )

        if allowed_columns is not None:
            self._validate_columns(
                statement=statement,
                allowed_columns=allowed_columns,
                cte_columns=cte_columns,
                errors=errors,
            )

        self._validate_result_limit(
            statement,
            errors,
        )

        if errors:
            return self._result(sql, errors)

        bounded_sql = self._apply_result_limit(statement)

        return self._result(
            bounded_sql,
            errors,
        )

    def _get_cte_columns(
        self,
        statement: exp.Expression,
        errors: list[str],
    ) -> dict[str, frozenset[str] | None]:
        """Resolve output columns for supported top-level CTEs.

        Only simple top-level CTE definitions are supported here.
        Nested CTE definitions are rejected rather than being
        resolved using an unsafe global name lookup.
        """

        cte_columns: dict[
            str,
            frozenset[str] | None,
        ] = {}

        for cte in statement.find_all(exp.CTE):
            owner = cte.find_ancestor(exp.Select)

            if owner is not statement:
                errors.append(
                    "Nested CTE definitions are not supported "
                    "by the SQL authorization layer."
                )
                continue

            name = cte.alias_or_name

            if not name:
                errors.append(
                    "CTE definitions must have an explicit name."
                )
                continue

            normalized_name = name.casefold()

            columns = self._projection_columns(
                cte.this
            )

            alias = cte.args.get("alias")

            if alias is not None:
                declared_columns = alias.args.get("columns")

                if declared_columns:
                    columns = frozenset(
                        column.name.casefold()
                        for column in declared_columns
                    )

            if normalized_name in cte_columns:
                if cte_columns[normalized_name] != columns:
                    errors.append(
                        f"Ambiguous CTE definition: {name}."
                    )

                    cte_columns[normalized_name] = None
                continue

            cte_columns[normalized_name] = columns

        return cte_columns

    @staticmethod
    def _projection_columns(
        query: exp.Expression,
    ) -> frozenset[str] | None:
        """Return known output column names for a simple SELECT."""

        if not isinstance(query, exp.Select):
            return None

        columns: set[str] = set()

        for projection in query.expressions:
            if isinstance(projection, exp.Alias):
                name = projection.alias

            elif isinstance(projection, exp.Column):
                name = projection.name

            else:
                # Expressions without explicit aliases and wildcard
                # projections cannot be safely expanded here.
                return None

            if not name:
                return None

            columns.add(name.casefold())

        return frozenset(columns)

    def _validate_functions(
        self,
        statement: exp.Expression,
        errors: list[str],
    ) -> None:
        """Reject known external-access and file-access functions."""

        blocked: set[str] = set()

        for function in statement.find_all(exp.Func):
            name = (
                getattr(function, "name", "")
                or function.sql_name()
            ).casefold()

            if name in self.BLOCKED_FUNCTIONS:
                blocked.add(name)

        if blocked:
            errors.append(
                "External-access or file-access functions "
                "are not allowed: "
                f"{sorted(blocked)}"
            )

    def _validate_tables(
        self,
        statement: exp.Expression,
        allowed_tables: set[str] | None,
        cte_columns: dict[str, frozenset[str] | None],
        errors: list[str],
    ) -> None:
        """Ensure physical tables are authorized.

        Schema-qualified and catalog-qualified tables are rejected
        because the security policy authorizes unqualified table names.
        """

        normalized_allowed = (
            {
                table.casefold()
                for table in allowed_tables
            }
            if allowed_tables is not None
            else None
        )

        unauthorized: set[str] = set()

        for table in statement.find_all(exp.Table):
            # Table-valued functions are not ordinary physical tables.
            # Reject them instead of treating them as authorized sources.
            if not isinstance(table.this, exp.Identifier):
                errors.append(
                    "Table-valued functions are not allowed."
                )
                continue

            if table.db or table.catalog:
                unauthorized.add(
                    table.sql(dialect="duckdb")
                )
                continue

            table_name = table.name.casefold()

            # A recognized CTE is not a physical table.
            if table_name in cte_columns:
                continue

            if (
                normalized_allowed is not None
                and table_name not in normalized_allowed
            ):
                unauthorized.add(table.name)

        if unauthorized:
            errors.append(
                "Unauthorized tables referenced: "
                f"{sorted(unauthorized)}"
            )

    def _validate_columns(
        self,
        statement: exp.Expression,
        allowed_columns: dict[str, set[str]],
        cte_columns: dict[str, frozenset[str] | None],
        errors: list[str],
    ) -> None:
        """Validate columns against their actual query sources.

        Unqualified columns must resolve to exactly one known source.
        Qualified columns must resolve through an authorized table,
        CTE, or derived-table alias.
        """

        normalized_columns = {
            table.casefold(): {
                column.casefold()
                for column in columns
            }
            for table, columns in allowed_columns.items()
        }

        invalid_columns: set[str] = set()
        ambiguous_columns: set[str] = set()
        unresolved_columns: set[str] = set()

        for select in statement.find_all(exp.Select):
            sources: dict[
                str,
                frozenset[str] | None,
            ] = {}

            # Register physical tables and CTE references belonging
            # directly to this SELECT scope.
            for table in select.find_all(exp.Table):
                if table.find_ancestor(exp.Select) is not select:
                    continue

                if not isinstance(table.this, exp.Identifier):
                    continue

                if table.db or table.catalog:
                    continue

                table_name = table.name.casefold()
                alias = (
                    table.alias
                    or table.name
                ).casefold()

                if table_name in cte_columns:
                    source_columns = cte_columns[table_name]
                else:
                    source_columns = normalized_columns.get(
                        table_name
                    )

                if alias in sources:
                    ambiguous_columns.add(
                        f"Duplicate source alias: {alias}"
                    )
                    continue

                sources[alias] = source_columns

            # Register derived-table aliases.
            for subquery in select.find_all(exp.Subquery):
                if subquery.find_ancestor(exp.Select) is not select:
                    continue

                if not subquery.alias:
                    continue

                alias = subquery.alias.casefold()

                source_columns = self._projection_columns(
                    subquery.this
                )

                if alias in sources:
                    ambiguous_columns.add(
                        f"Duplicate source alias: {alias}"
                    )
                    continue

                sources[alias] = source_columns

            select_aliases = {
                expression.alias.casefold()
                for expression in select.expressions
                if isinstance(expression, exp.Alias)
                and expression.alias
            }

            for column in select.find_all(exp.Column):
                if column.find_ancestor(exp.Select) is not select:
                    continue

                column_name = column.name.casefold()
                qualifier = column.table.casefold()

                # Validate qualified wildcard references too.
                if column_name == "*":
                    if qualifier and qualifier not in sources:
                        invalid_columns.add(
                            f"{qualifier}.*"
                        )
                    continue

                if (
                    not qualifier
                    and column_name in select_aliases
                    and self._is_clause_alias_reference(
                        column,
                        select,
                    )
                ):
                    continue

                if qualifier:
                    source_columns = sources.get(qualifier)

                    if source_columns is None:
                        invalid_columns.add(
                            f"{qualifier}.{column_name}"
                        )
                        continue

                    if column_name not in source_columns:
                        invalid_columns.add(
                            f"{qualifier}.{column_name}"
                        )

                    continue

                # An unqualified column must resolve to one and
                # only one known source in this SELECT.
                unknown_sources = [
                    alias
                    for alias, columns in sources.items()
                    if columns is None
                ]

                if unknown_sources:
                    unresolved_columns.add(
                        column_name
                    )
                    continue

                matching_sources = [
                    alias
                    for alias, columns in sources.items()
                    if columns is not None
                    and column_name in columns
                ]

                if len(matching_sources) == 0:
                    invalid_columns.add(column_name)

                elif len(matching_sources) > 1:
                    ambiguous_columns.add(column_name)

        if invalid_columns:
            errors.append(
                "Unauthorized or unknown columns referenced: "
                f"{sorted(invalid_columns)}"
            )

        if ambiguous_columns:
            errors.append(
                "Ambiguous columns or source aliases referenced: "
                f"{sorted(ambiguous_columns)}"
            )

        if unresolved_columns:
            errors.append(
                "Column authorization could not be established "
                "for sources with unknown output columns: "
                f"{sorted(unresolved_columns)}"
            )

    @staticmethod
    def _is_clause_alias_reference(
        column: exp.Column,
        select: exp.Select,
    ) -> bool:
        """Allow SELECT aliases in ORDER BY, GROUP BY and HAVING."""

        current = column.parent

        while current is not None and current is not select:
            if isinstance(
                current,
                (
                    exp.Order,
                    exp.Group,
                    exp.Having,
                ),
            ):
                return True

            current = current.parent

        return False

    def _validate_result_limit(
        self,
        statement: exp.Expression,
        errors: list[str],
    ) -> None:
        """Validate any explicitly supplied top-level result limit."""

        limit = statement.args.get("limit")

        if limit is None:
            return

        expression = limit.expression

        if (
            not isinstance(expression, exp.Literal)
            or not expression.is_int
        ):
            errors.append(
                "Only a non-negative integer SQL LIMIT is allowed. "
                "Dynamic or unsupported LIMIT expressions are rejected."
            )
            return

        value = int(expression.this)

        if value < 0:
            errors.append(
                "SQL LIMIT cannot be negative."
            )
            return

        if value > self.max_result_rows:
            errors.append(
                f"Query result limit {value:,} "
                f"exceeds the maximum allowed "
                f"limit of {self.max_result_rows:,} rows."
            )

    def _apply_result_limit(
        self,
        statement: exp.Expression,
    ) -> str:
        """Apply a max-plus-one bound when no explicit limit exists."""

        if statement.args.get("limit") is not None:
            return statement.sql(dialect="duckdb")

        bounded_statement = statement.limit(
            self.max_result_rows + 1,
            copy=True,
        )

        return bounded_statement.sql(dialect="duckdb")

    @staticmethod
    def _result(
        sql: str,
        errors: list[str],
    ) -> SQLValidationResult:
        return SQLValidationResult(
            valid=not errors,
            sql=sql,
            errors=tuple(errors),
        )