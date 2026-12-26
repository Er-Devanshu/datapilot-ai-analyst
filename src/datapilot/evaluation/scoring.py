from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Any

from datapilot.evaluation.models import EvaluationMetricScore


def _validate_metric_name(metric_name: str) -> None:
    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ValueError("Metric name must be a non-empty string.")


def _validate_weight(weight: float) -> None:
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not isfinite(weight)
        or weight <= 0
    ):
        raise ValueError(
            "Metric weight must be a finite number greater than zero."
        )


def _to_decimal(value: Any, field_name: str) -> Decimal:
    """Convert a supported numeric value to a finite Decimal."""

    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, Decimal),
    ):
        raise ValueError(
            f"{field_name} must be an integer, float, or Decimal."
        )

    try:
        decimal_value = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(
            f"{field_name} must be a valid finite number."
        ) from None

    if not decimal_value.is_finite():
        raise ValueError(
            f"{field_name} must be a valid finite number."
        )

    return decimal_value


def _strict_equal(expected: Any, observed: Any) -> bool:
    """Compare supported values without Python's bool/integer coercion."""

    if isinstance(expected, bool) or isinstance(observed, bool):
        return (
            isinstance(expected, bool)
            and isinstance(observed, bool)
            and expected == observed
        )

    numeric_types = (int, float, Decimal)

    if isinstance(expected, numeric_types) and isinstance(
        observed,
        numeric_types,
    ):
        return (
            _to_decimal(expected, "Expected value")
            == _to_decimal(observed, "Observed value")
        )

    if isinstance(expected, Mapping) and isinstance(observed, Mapping):
        if expected.keys() != observed.keys():
            return False

        return all(
            _strict_equal(expected[key], observed[key])
            for key in expected
        )

    if (
        isinstance(expected, Sequence)
        and not isinstance(expected, (str, bytes, bytearray))
        and isinstance(observed, Sequence)
        and not isinstance(observed, (str, bytes, bytearray))
    ):
        if len(expected) != len(observed):
            return False

        return all(
            _strict_equal(expected_item, observed_item)
            for expected_item, observed_item in zip(
                expected,
                observed,
            )
        )

    if type(expected) is not type(observed):
        return False

    return expected == observed


class DeterministicScorer:
    """Reusable deterministic comparison and scoring primitives.

    The scorer does not execute the agent, call an LLM, or infer
    expected outcomes. It only compares explicitly supplied values.

    A score with passed=None represents a comparison that could not
    be assessed because expected or observed data was unavailable.
    """

    def score_exact_match(
        self,
        *,
        metric_name: str,
        expected: Any,
        observed: Any,
        weight: float = 1.0,
    ) -> EvaluationMetricScore:
        """Score an exact comparison of values or structured data.

        Numeric values are compared numerically, so 10 and 10.0 match.
        Boolean values remain distinct from numeric values.
        Mappings are compared recursively without depending on key order.
        Sequences are compared recursively and preserve element order.
        """

        _validate_metric_name(metric_name)
        _validate_weight(weight)

        if expected is None or observed is None:
            missing = []

            if expected is None:
                missing.append("expected")

            if observed is None:
                missing.append("observed")

            return EvaluationMetricScore(
                metric_name=metric_name,
                score=0.0,
                passed=None,
                details=(
                    "Not assessed: "
                    + " and ".join(missing)
                    + " value is unavailable."
                ),
                weight=weight,
            )

        passed = _strict_equal(expected, observed)

        return EvaluationMetricScore(
            metric_name=metric_name,
            score=1.0 if passed else 0.0,
            passed=passed,
            details=(
                "Expected and observed values match."
                if passed
                else "Expected and observed values do not match."
            ),
            weight=weight,
        )

    def score_mapping_match(
        self,
        *,
        metric_name: str,
        expected: Mapping[str, Any] | None,
        observed: Mapping[str, Any] | None,
        weight: float = 1.0,
    ) -> EvaluationMetricScore:
        """Score an exact mapping comparison."""

        if expected is not None and not isinstance(expected, Mapping):
            raise ValueError("Expected value must be a mapping or None.")

        if observed is not None and not isinstance(observed, Mapping):
            raise ValueError("Observed value must be a mapping or None.")

        return self.score_exact_match(
            metric_name=metric_name,
            expected=expected,
            observed=observed,
            weight=weight,
        )

    def score_sequence_match(
        self,
        *,
        metric_name: str,
        expected: Sequence[Any] | None,
        observed: Sequence[Any] | None,
        weight: float = 1.0,
    ) -> EvaluationMetricScore:
        """Score an exact, order-sensitive sequence comparison."""

        if expected is not None and (
            not isinstance(expected, Sequence)
            or isinstance(expected, (str, bytes, bytearray))
        ):
            raise ValueError(
                "Expected value must be a sequence or None."
            )

        if observed is not None and (
            not isinstance(observed, Sequence)
            or isinstance(observed, (str, bytes, bytearray))
        ):
            raise ValueError(
                "Observed value must be a sequence or None."
            )

        return self.score_exact_match(
            metric_name=metric_name,
            expected=expected,
            observed=observed,
            weight=weight,
        )

    def score_numeric_match(
        self,
        *,
        metric_name: str,
        expected: int | float | Decimal | None,
        observed: int | float | Decimal | None,
        absolute_tolerance: int | float | Decimal = 0,
        relative_tolerance: int | float | Decimal = 0,
        weight: float = 1.0,
    ) -> EvaluationMetricScore:
        """Score a numeric comparison using explicit tolerances.

        A comparison passes when:

            abs(observed - expected) <= max(
                absolute_tolerance,
                relative_tolerance * abs(expected),
            )

        Both tolerances default to zero, which requires exact numeric
        equality. Boolean values are not accepted as numeric values.
        """

        _validate_metric_name(metric_name)
        _validate_weight(weight)

        absolute_tolerance_decimal = _to_decimal(
            absolute_tolerance,
            "Absolute tolerance",
        )
        relative_tolerance_decimal = _to_decimal(
            relative_tolerance,
            "Relative tolerance",
        )

        if (
            absolute_tolerance_decimal < 0
            or relative_tolerance_decimal < 0
        ):
            raise ValueError("Numeric tolerances cannot be negative.")

        if expected is None or observed is None:
            missing = []

            if expected is None:
                missing.append("expected")

            if observed is None:
                missing.append("observed")

            return EvaluationMetricScore(
                metric_name=metric_name,
                score=0.0,
                passed=None,
                details=(
                    "Not assessed: "
                    + " and ".join(missing)
                    + " numeric value is unavailable."
                ),
                weight=weight,
            )

        expected_decimal = _to_decimal(expected, "Expected value")
        observed_decimal = _to_decimal(observed, "Observed value")

        difference = abs(observed_decimal - expected_decimal)

        allowed_difference = max(
            absolute_tolerance_decimal,
            relative_tolerance_decimal * abs(expected_decimal),
        )

        passed = difference <= allowed_difference

        details = (
            "Numeric values are within the configured tolerance. "
            f"Difference: {difference}; "
            f"allowed difference: {allowed_difference}."
            if passed
            else (
                "Numeric values exceed the configured tolerance. "
                f"Difference: {difference}; "
                f"allowed difference: {allowed_difference}."
            )
        )

        return EvaluationMetricScore(
            metric_name=metric_name,
            score=1.0 if passed else 0.0,
            passed=passed,
            details=details,
            weight=weight,
        )