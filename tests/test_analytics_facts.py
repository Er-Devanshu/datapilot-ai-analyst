
from __future__ import annotations

from decimal import Decimal

import pytest

from datapilot.analytics.contribution import (
    Contribution,
    ContributionResult,
)
from datapilot.analytics.executor import AnalysisExecution
from datapilot.analytics.facts import (
    EvidenceFact,
    EvidenceFactRegistry,
    EvidenceFactType,
)
from datapilot.analytics.period import PeriodComparison
from datapilot.analytics.planning import (
    AggregationType,
    AnalysisInputMapping,
    AnalysisType,
)
from datapilot.analytics.root_cause import (
    RootCauseDriver,
    RootCauseResult,
)
from datapilot.analytics.segmentation import (
    SegmentationResult,
    SegmentSummary,
)
from datapilot.analytics.trend import (
    TrendPoint,
    TrendResult,
)
from datapilot.analytics.variance import VarianceResult


def test_variance_facts_preserve_metric_period_and_comparison_role() -> None:
    inputs = AnalysisInputMapping(
        period_column="month",
        value_column="revenue",
        reference_period="June",
        actual_period="July",
        aggregation=AggregationType.SUM,
    )
    result = VarianceResult(
        actual_value=850.0,
        reference_value=1000.0,
        absolute_variance=-150.0,
        percentage_variance=-15.0,
        direction="below_reference",
    )
    execution = AnalysisExecution(
        request_id="revenue_variance",
        analysis_type=AnalysisType.VARIANCE,
        result=result,
        inputs=inputs,
    )

    registry = EvidenceFactRegistry.from_executions((execution,))

    actual = next(
        fact
        for fact in registry.facts
        if fact.fact_type == EvidenceFactType.ACTUAL_VALUE
    )
    reference = next(
        fact
        for fact in registry.facts
        if fact.fact_type == EvidenceFactType.REFERENCE_VALUE
    )
    percentage = next(
        fact
        for fact in registry.facts
        if fact.fact_type == EvidenceFactType.PERCENTAGE_VARIANCE
    )

    assert actual.metric == "revenue"
    assert actual.value == Decimal("850.0")
    assert actual.period == "July"
    assert actual.comparison_role == "actual"
    assert actual.request_id == "revenue_variance"

    assert reference.value == Decimal("1000.0")
    assert reference.period == "June"
    assert reference.comparison_role == "reference"

    assert percentage.value == Decimal("-15.0")
    assert percentage.fact_type == EvidenceFactType.PERCENTAGE_VARIANCE
    assert percentage.currency is None


def test_period_comparison_facts_preserve_reference_and_current_periods() -> None:
    execution = AnalysisExecution(
        request_id="monthly_comparison",
        analysis_type=AnalysisType.PERIOD_COMPARISON,
        result=PeriodComparison(
            value_a=100.0,
            value_b=125.0,
            absolute_change=25.0,
            percentage_change=25.0,
            direction="increased",
        ),
        inputs=AnalysisInputMapping(
            value_column="orders",
            reference_period="Q1",
            current_period="Q2",
        ),
    )

    registry = EvidenceFactRegistry.from_executions((execution,))

    reference = next(
        fact
        for fact in registry.facts
        if fact.fact_type == EvidenceFactType.REFERENCE_VALUE
    )
    current = next(
        fact
        for fact in registry.facts
        if fact.fact_type == EvidenceFactType.CURRENT_VALUE
    )

    assert reference.metric == "orders"
    assert reference.value == Decimal("100.0")
    assert reference.period == "Q1"

    assert current.metric == "orders"
    assert current.value == Decimal("125.0")
    assert current.period == "Q2"


def test_trend_facts_preserve_metric_and_point_periods() -> None:
    execution = AnalysisExecution(
        request_id="revenue_trend",
        analysis_type=AnalysisType.TREND,
        result=TrendResult(
            period_column="month",
            value_column="revenue",
            points=(
                TrendPoint(period="June", value=100.0),
                TrendPoint(period="July", value=120.0),
            ),
            first_value=100.0,
            last_value=120.0,
            absolute_change=20.0,
            percentage_change=20.0,
            direction="increasing",
        ),
        inputs=AnalysisInputMapping(
            period_column="month",
            value_column="revenue",
        ),
    )

    registry = EvidenceFactRegistry.from_executions((execution,))

    points = [
        fact
        for fact in registry.facts
        if fact.fact_type == EvidenceFactType.TREND_POINT
    ]

    assert len(points) == 2
    assert points[0].metric == "revenue"
    assert points[0].value == Decimal("100.0")
    assert points[0].period == "June"
    assert points[1].value == Decimal("120.0")
    assert points[1].period == "July"


def test_contribution_facts_preserve_category_and_dimension() -> None:
    execution = AnalysisExecution(
        request_id="regional_contribution",
        analysis_type=AnalysisType.CONTRIBUTION,
        result=ContributionResult(
            dimension_column="region",
            value_column="revenue_change",
            total_change=-15.0,
            contributions=(
                Contribution(
                    category="North",
                    value=-8.0,
                    contribution_percentage=-53.333333,
                ),
                Contribution(
                    category="South",
                    value=-7.0,
                    contribution_percentage=-46.666667,
                ),
            ),
        ),
        inputs=AnalysisInputMapping(
            dimension_column="region",
            value_column="revenue_change",
        ),
    )

    registry = EvidenceFactRegistry.from_executions((execution,))

    north_value = next(
        fact
        for fact in registry.facts
        if fact.category == "North"
        and fact.fact_type == EvidenceFactType.CONTRIBUTION_VALUE
    )
    north_percentage = next(
        fact
        for fact in registry.facts
        if fact.category == "North"
        and fact.fact_type == EvidenceFactType.CONTRIBUTION_PERCENTAGE
    )

    assert north_value.metric == "revenue_change"
    assert north_value.dimension == "region"
    assert north_value.value == Decimal("-8.0")

    assert north_percentage.value == Decimal("-53.333333")
    assert north_percentage.fact_type == (
        EvidenceFactType.CONTRIBUTION_PERCENTAGE
    )
    assert north_percentage.currency is None


def test_segmentation_facts_distinguish_row_counts_from_measure_values() -> None:
    execution = AnalysisExecution(
        request_id="regional_segmentation",
        analysis_type=AnalysisType.SEGMENTATION,
        result=SegmentationResult(
            dimension_column="region",
            value_column="revenue",
            total_value=300.0,
            segments=(
                SegmentSummary(
                    segment="North",
                    row_count=3,
                    total_value=180.0,
                    average_value=60.0,
                    minimum_value=40.0,
                    maximum_value=80.0,
                ),
            ),
        ),
        inputs=AnalysisInputMapping(
            dimension_column="region",
            value_column="revenue",
        ),
    )

    registry = EvidenceFactRegistry.from_executions((execution,))

    row_count = next(
        fact
        for fact in registry.facts
        if fact.fact_type == EvidenceFactType.ROW_COUNT
    )
    segment_total = next(
        fact
        for fact in registry.facts
        if fact.fact_type == EvidenceFactType.SEGMENT_TOTAL
    )

    assert row_count.value == Decimal("3")
    assert row_count.metric is None
    assert row_count.currency is None
    assert row_count.category == "North"

    assert segment_total.value == Decimal("180.0")
    assert segment_total.metric == "revenue"
    assert segment_total.category == "North"


def test_root_cause_does_not_duplicate_dependency_numeric_facts() -> None:
    variance = AnalysisExecution(
        request_id="variance",
        analysis_type=AnalysisType.VARIANCE,
        result=VarianceResult(
            actual_value=85.0,
            reference_value=100.0,
            absolute_variance=-15.0,
            percentage_variance=-15.0,
            direction="below_reference",
        ),
        inputs=AnalysisInputMapping(
            value_column="revenue",
            reference_period="June",
            actual_period="July",
        ),
    )
    contribution = AnalysisExecution(
        request_id="contribution",
        analysis_type=AnalysisType.CONTRIBUTION,
        result=ContributionResult(
            dimension_column="region",
            value_column="revenue_change",
            total_change=-15.0,
            contributions=(
                Contribution(
                    category="North",
                    value=-15.0,
                    contribution_percentage=-100.0,
                ),
            ),
        ),
        inputs=AnalysisInputMapping(
            dimension_column="region",
            value_column="revenue_change",
        ),
    )
    root = AnalysisExecution(
        request_id="root",
        analysis_type=AnalysisType.ROOT_CAUSE,
        result=RootCauseResult(
            dimension_column="region",
            value_column="revenue_change",
            overall_change=-15.0,
            overall_direction="below_reference",
            drivers=(
                RootCauseDriver(
                    category="North",
                    value=-15.0,
                    contribution_percentage=-100.0,
                    direction="negative",
                ),
            ),
        ),
        inputs=AnalysisInputMapping(),
        depends_on=("variance", "contribution"),
    )

    registry = EvidenceFactRegistry.from_executions(
        (variance, contribution, root)
    )

    assert not any(
        fact.request_id == "root"
        for fact in registry.facts
    )
    assert any(
        fact.request_id == "variance"
        for fact in registry.facts
    )
    assert any(
        fact.request_id == "contribution"
        for fact in registry.facts
    )


def test_fact_ids_are_stable_and_unique_across_requests() -> None:
    first = AnalysisExecution(
        request_id="analysis_a",
        analysis_type=AnalysisType.VARIANCE,
        result=VarianceResult(
            actual_value=20.0,
            reference_value=10.0,
            absolute_variance=10.0,
            percentage_variance=100.0,
            direction="above_reference",
        ),
        inputs=AnalysisInputMapping(value_column="revenue"),
    )
    second = AnalysisExecution(
        request_id="analysis_b",
        analysis_type=AnalysisType.VARIANCE,
        result=VarianceResult(
            actual_value=40.0,
            reference_value=30.0,
            absolute_variance=10.0,
            percentage_variance=33.333333,
            direction="above_reference",
        ),
        inputs=AnalysisInputMapping(value_column="revenue"),
    )

    registry = EvidenceFactRegistry.from_executions((first, second))
    fact_ids = [fact.fact_id for fact in registry.facts]

    assert len(fact_ids) == len(set(fact_ids))
    assert "analysis_a:result.actual_value" in fact_ids
    assert "analysis_b:result.actual_value" in fact_ids


def test_registry_rejects_invalid_execution_collection() -> None:
    with pytest.raises(TypeError, match="tuple"):
        EvidenceFactRegistry.from_executions([])

    with pytest.raises(TypeError, match="AnalysisExecution"):
        EvidenceFactRegistry.from_executions(("not-an-execution",))


def test_evidence_fact_rejects_non_finite_decimal() -> None:
    with pytest.raises(ValueError, match="finite Decimal"):
        EvidenceFact(
            fact_id="invalid",
            metric="revenue",
            value=Decimal("NaN"),
            fact_type=EvidenceFactType.TOTAL,
            currency=None,
            unit=None,
            dimension=None,
            category=None,
            period=None,
            comparison_role=None,
            analysis_type="segmentation",
            request_id="segment",
            source="result.total_value",
        )
