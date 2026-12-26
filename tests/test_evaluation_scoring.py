from decimal import Decimal

import pytest

from datapilot.evaluation import DeterministicScorer


@pytest.fixture
def scorer():
    return DeterministicScorer()


def test_exact_match_passes_for_equal_values(scorer):
    result = scorer.score_exact_match(
        metric_name="exact_match",
        expected="Revenue increased",
        observed="Revenue increased",
    )

    assert result.score == 1.0
    assert result.passed is True


def test_exact_match_fails_for_different_values(scorer):
    result = scorer.score_exact_match(
        metric_name="exact_match",
        expected="Revenue increased",
        observed="Revenue decreased",
    )

    assert result.score == 0.0
    assert result.passed is False


def test_exact_match_treats_integer_and_float_as_equal(scorer):
    result = scorer.score_exact_match(
        metric_name="numeric_exact_match",
        expected=10,
        observed=10.0,
    )

    assert result.passed is True


def test_exact_match_does_not_treat_boolean_as_integer(scorer):
    result = scorer.score_exact_match(
        metric_name="strict_type_match",
        expected=1,
        observed=True,
    )

    assert result.passed is False


def test_exact_match_compares_nested_mappings(scorer):
    result = scorer.score_exact_match(
        metric_name="mapping_match",
        expected={
            "revenue": 1000,
            "metadata": {"region": "West"},
        },
        observed={
            "metadata": {"region": "West"},
            "revenue": 1000.0,
        },
    )

    assert result.passed is True


def test_exact_match_detects_nested_mapping_difference(scorer):
    result = scorer.score_exact_match(
        metric_name="mapping_match",
        expected={
            "revenue": 1000,
            "metadata": {"region": "West"},
        },
        observed={
            "revenue": 1000,
            "metadata": {"region": "East"},
        },
    )

    assert result.passed is False


def test_exact_match_compares_sequences_in_order(scorer):
    result = scorer.score_exact_match(
        metric_name="sequence_match",
        expected=(1, 2, 3),
        observed=(1, 2, 3),
    )

    assert result.passed is True


def test_exact_match_detects_sequence_order_difference(scorer):
    result = scorer.score_exact_match(
        metric_name="sequence_match",
        expected=(1, 2, 3),
        observed=(3, 2, 1),
    )

    assert result.passed is False


def test_mapping_match_passes_for_equal_mappings(scorer):
    result = scorer.score_mapping_match(
        metric_name="mapping_match",
        expected={"revenue": 1000, "orders": 20},
        observed={"orders": 20, "revenue": 1000},
    )

    assert result.passed is True


def test_mapping_match_rejects_non_mapping_expected(scorer):
    with pytest.raises(ValueError, match="Expected value must be a mapping"):
        scorer.score_mapping_match(
            metric_name="mapping_match",
            expected="invalid",
            observed={"revenue": 1000},
        )


def test_mapping_match_rejects_non_mapping_observed(scorer):
    with pytest.raises(ValueError, match="Observed value must be a mapping"):
        scorer.score_mapping_match(
            metric_name="mapping_match",
            expected={"revenue": 1000},
            observed="invalid",
        )


def test_sequence_match_passes_for_equal_sequences(scorer):
    result = scorer.score_sequence_match(
        metric_name="sequence_match",
        expected=[1, 2, 3],
        observed=[1, 2, 3],
    )

    assert result.passed is True


def test_sequence_match_rejects_strings(scorer):
    with pytest.raises(ValueError, match="Expected value must be a sequence"):
        scorer.score_sequence_match(
            metric_name="sequence_match",
            expected="not-a-sequence",
            observed=[1, 2],
        )


def test_numeric_match_passes_for_exact_values(scorer):
    result = scorer.score_numeric_match(
        metric_name="numeric_match",
        expected=100,
        observed=100,
    )

    assert result.passed is True
    assert result.score == 1.0


def test_numeric_match_passes_with_absolute_tolerance(scorer):
    result = scorer.score_numeric_match(
        metric_name="numeric_match",
        expected=100,
        observed=100.5,
        absolute_tolerance=0.5,
    )

    assert result.passed is True


def test_numeric_match_fails_outside_absolute_tolerance(scorer):
    result = scorer.score_numeric_match(
        metric_name="numeric_match",
        expected=100,
        observed=100.6,
        absolute_tolerance=0.5,
    )

    assert result.passed is False


def test_numeric_match_passes_with_relative_tolerance(scorer):
    result = scorer.score_numeric_match(
        metric_name="numeric_match",
        expected=1000,
        observed=1005,
        relative_tolerance=0.01,
    )

    assert result.passed is True


def test_numeric_match_fails_outside_relative_tolerance(scorer):
    result = scorer.score_numeric_match(
        metric_name="numeric_match",
        expected=1000,
        observed=1011,
        relative_tolerance=0.01,
    )

    assert result.passed is False


def test_numeric_match_uses_larger_configured_tolerance(scorer):
    result = scorer.score_numeric_match(
        metric_name="numeric_match",
        expected=100,
        observed=101,
        absolute_tolerance=0.5,
        relative_tolerance=0.02,
    )

    assert result.passed is True


def test_numeric_match_supports_decimal_values(scorer):
    result = scorer.score_numeric_match(
        metric_name="decimal_match",
        expected=Decimal("100.25"),
        observed=Decimal("100.30"),
        absolute_tolerance=Decimal("0.05"),
    )

    assert result.passed is True


def test_numeric_match_rejects_boolean_values(scorer):
    with pytest.raises(ValueError, match="Expected value must be"):
        scorer.score_numeric_match(
            metric_name="numeric_match",
            expected=True,
            observed=1,
        )


def test_numeric_match_rejects_non_finite_values(scorer):
    with pytest.raises(ValueError, match="finite number"):
        scorer.score_numeric_match(
            metric_name="numeric_match",
            expected=float("inf"),
            observed=100,
        )


@pytest.mark.parametrize(
    "tolerance",
    [-0.1, float("inf"), float("nan"), True],
)
def test_numeric_match_rejects_invalid_absolute_tolerance(
    scorer,
    tolerance,
):
    with pytest.raises(ValueError):
        scorer.score_numeric_match(
            metric_name="numeric_match",
            expected=100,
            observed=100,
            absolute_tolerance=tolerance,
        )


def test_numeric_match_rejects_negative_relative_tolerance(scorer):
    with pytest.raises(ValueError, match="cannot be negative"):
        scorer.score_numeric_match(
            metric_name="numeric_match",
            expected=100,
            observed=100,
            relative_tolerance=-0.01,
        )


def test_numeric_match_uses_zero_relative_tolerance_for_zero_expected(
    scorer,
):
    result = scorer.score_numeric_match(
        metric_name="numeric_match",
        expected=0,
        observed=0.01,
        relative_tolerance=0.1,
    )

    assert result.passed is False


def test_missing_expected_value_is_not_assessed(scorer):
    result = scorer.score_exact_match(
        metric_name="exact_match",
        expected=None,
        observed="Revenue increased",
    )

    assert result.score == 0.0
    assert result.passed is None
    assert "expected value is unavailable" in result.details


def test_missing_observed_value_is_not_assessed(scorer):
    result = scorer.score_exact_match(
        metric_name="exact_match",
        expected="Revenue increased",
        observed=None,
    )

    assert result.passed is None
    assert "observed value is unavailable" in result.details


def test_missing_numeric_value_is_not_assessed(scorer):
    result = scorer.score_numeric_match(
        metric_name="numeric_match",
        expected=100,
        observed=None,
    )

    assert result.passed is None
    assert result.score == 0.0


def test_empty_mappings_match(scorer):
    result = scorer.score_mapping_match(
        metric_name="mapping_match",
        expected={},
        observed={},
    )

    assert result.passed is True


def test_empty_sequences_match(scorer):
    result = scorer.score_sequence_match(
        metric_name="sequence_match",
        expected=(),
        observed=(),
    )

    assert result.passed is True


def test_score_preserves_metric_weight(scorer):
    result = scorer.score_exact_match(
        metric_name="weighted_match",
        expected="A",
        observed="A",
        weight=2.5,
    )

    assert result.weight == 2.5


def test_score_rejects_empty_metric_name(scorer):
    with pytest.raises(ValueError, match="Metric name"):
        scorer.score_exact_match(
            metric_name=" ",
            expected="A",
            observed="A",
        )


def test_score_rejects_invalid_weight(scorer):
    with pytest.raises(ValueError, match="weight"):
        scorer.score_exact_match(
            metric_name="exact_match",
            expected="A",
            observed="A",
            weight=0,
        )