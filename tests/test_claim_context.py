
from __future__ import annotations

import pandas as pd
import pytest

from datapilot.analytics.claim_context import (
    AnalyticalClaimContextExtractor,
    AnalyticalClaimType,
)
from datapilot.analytics.contribution import (
    Contribution,
    ContributionResult,
)
from datapilot.analytics.executor import AnalysisExecution
from datapilot.analytics.facts import EvidenceFactRegistry
from datapilot.analytics.period import PeriodComparison
from datapilot.analytics.planning import (
    AnalysisInputMapping,
    AnalysisType,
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


def _registry() -> EvidenceFactRegistry:
    trend = AnalysisExecution(
        request_id="revenue_trend",
        analysis_type=AnalysisType.TREND,
        result=TrendResult(
            period_column="month",
            value_column="revenue",
            points=(
                TrendPoint("January", 100.0),
                TrendPoint("February", 120.0),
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

    comparison = AnalysisExecution(
        request_id="revenue_comparison",
        analysis_type=AnalysisType.PERIOD_COMPARISON,
        result=PeriodComparison(
            value_a=100.0,
            value_b=120.0,
            absolute_change=20.0,
            percentage_change=20.0,
            direction="increased",
        ),
        inputs=AnalysisInputMapping(
            period_column="month",
            value_column="revenue",
            reference_period="January",
            current_period="February",
        ),
    )

    variance = AnalysisExecution(
        request_id="revenue_variance",
        analysis_type=AnalysisType.VARIANCE,
        result=VarianceResult(
            actual_value=85.0,
            reference_value=100.0,
            absolute_variance=-15.0,
            percentage_variance=-15.0,
            direction="below_reference",
        ),
        inputs=AnalysisInputMapping(
            period_column="month",
            value_column="revenue",
            reference_period="January",
            actual_period="February",
        ),
    )

    contribution = AnalysisExecution(
        request_id="regional_contribution",
        analysis_type=AnalysisType.CONTRIBUTION,
        result=ContributionResult(
            dimension_column="region",
            value_column="revenue_change",
            total_change=-15.0,
            contributions=(
                Contribution(
                    category="North",
                    value=-10.0,
                    contribution_percentage=-66.666667,
                ),
                Contribution(
                    category="South",
                    value=-5.0,
                    contribution_percentage=-33.333333,
                ),
            ),
        ),
        inputs=AnalysisInputMapping(
            dimension_column="region",
            value_column="revenue_change",
        ),
    )

    segmentation = AnalysisExecution(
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
                SegmentSummary(
                    segment="South",
                    row_count=2,
                    total_value=120.0,
                    average_value=60.0,
                    minimum_value=50.0,
                    maximum_value=70.0,
                ),
            ),
        ),
        inputs=AnalysisInputMapping(
            dimension_column="region",
            value_column="revenue",
        ),
    )

    return EvidenceFactRegistry.from_executions(
        (
            trend,
            comparison,
            variance,
            contribution,
            segmentation,
        )
    )


def test_extracts_trend_claim_and_metric_context() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "Revenue increased from January to February.",
        _registry(),
    )

    assert len(claims) == 1
    claim = claims[0]

    assert claim.claim_type == AnalyticalClaimType.TREND
    assert claim.metrics == ("revenue",)
    assert claim.periods == ("January", "February")
    assert claim.request_ids == ("revenue_trend",)
    assert claim.ambiguous is True


def test_extracts_period_comparison_claim() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "Revenue was higher in February compared with January.",
        _registry(),
    )

    assert len(claims) == 1
    claim = claims[0]

    assert claim.claim_type == AnalyticalClaimType.PERIOD_COMPARISON
    assert claim.metrics == ("revenue",)
    assert claim.periods == ("January", "February")
    assert claim.request_ids == ("revenue_comparison",)


def test_extracts_variance_claim() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "Revenue variance was below reference in February.",
        _registry(),
    )

    assert len(claims) == 1
    claim = claims[0]

    assert claim.claim_type == AnalyticalClaimType.VARIANCE
    assert claim.metrics == ("revenue",)
    assert claim.periods == ("January", "February")
    assert claim.request_ids == ("revenue_variance",)


def test_extracts_contribution_claim_with_category_and_dimension() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "North contributed to the revenue change by region.",
        _registry(),
    )

    assert len(claims) == 1
    claim = claims[0]

    assert claim.claim_type == AnalyticalClaimType.CONTRIBUTION
    assert claim.metrics == ("revenue_change",)
    assert claim.dimensions == ("region",)
    assert claim.categories == ("North",)
    assert claim.request_ids == ("regional_contribution",)
    assert claim.ambiguous is False


def test_extracts_segmentation_claim_with_category_context() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "The North segment has the highest revenue.",
        _registry(),
    )

    assert len(claims) == 1
    claim = claims[0]

    assert claim.claim_type == AnalyticalClaimType.SEGMENTATION
    assert claim.metrics == ("revenue",)
    assert claim.dimensions == ("region",)
    assert claim.categories == ("North",)
    assert claim.request_ids == ("regional_segmentation",)


def test_root_cause_claim_is_classified_without_inventing_provenance() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "The North region caused the revenue decline.",
        _registry(),
    )

    assert len(claims) == 1
    claim = claims[0]

    assert claim.claim_type == AnalyticalClaimType.ROOT_CAUSE
    assert claim.metrics == ()
    assert claim.request_ids == ()
    assert claim.fact_ids == ()


def test_multiple_metrics_are_marked_ambiguous() -> None:
    registry = EvidenceFactRegistry.from_executions(
        (
            AnalysisExecution(
                request_id="revenue_trend",
                analysis_type=AnalysisType.TREND,
                result=TrendResult(
                    period_column="month",
                    value_column="revenue",
                    points=(
                        TrendPoint("January", 100.0),
                        TrendPoint("February", 120.0),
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
            ),
            AnalysisExecution(
                request_id="orders_trend",
                analysis_type=AnalysisType.TREND,
                result=TrendResult(
                    period_column="month",
                    value_column="orders",
                    points=(
                        TrendPoint("January", 10.0),
                        TrendPoint("February", 15.0),
                    ),
                    first_value=10.0,
                    last_value=15.0,
                    absolute_change=5.0,
                    percentage_change=50.0,
                    direction="increasing",
                ),
                inputs=AnalysisInputMapping(
                    period_column="month",
                    value_column="orders",
                ),
            ),
        )
    )

    claims = AnalyticalClaimContextExtractor().extract(
        "Revenue and orders increased.",
        registry,
    )

    assert len(claims) == 1
    assert claims[0].metrics == ("revenue", "orders")
    assert claims[0].ambiguous is True


def test_separate_clauses_produce_separate_claim_contexts() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "Revenue increased. North contributed to the revenue change.",
        _registry(),
    )

    assert len(claims) == 2
    assert claims[0].claim_type == AnalyticalClaimType.TREND
    assert claims[0].metrics == ("revenue",)

    assert claims[1].claim_type == AnalyticalClaimType.CONTRIBUTION
    assert claims[1].categories == ("North",)


def test_unclassified_clause_is_ignored() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "The report contains revenue data for February.",
        _registry(),
    )

    assert claims == ()


def test_claim_offsets_match_original_answer_text() -> None:
    answer = "Summary: Revenue increased in February."

    claims = AnalyticalClaimContextExtractor().extract(
        answer,
        _registry(),
    )

    assert len(claims) == 1
    claim = claims[0]

    assert answer[claim.start:claim.end] == claim.text
    assert claim.text == "Revenue increased in February"


def test_decimal_values_do_not_split_claims() -> None:
    claims = AnalyticalClaimContextExtractor().extract(
        "Revenue increased by 12.5%.",
        _registry(),
    )

    assert len(claims) == 1
    assert claims[0].claim_type == AnalyticalClaimType.TREND


def test_extractor_rejects_non_string_answer() -> None:
    with pytest.raises(TypeError, match="Answer"):
        AnalyticalClaimContextExtractor().extract(123, _registry())


def test_extractor_rejects_invalid_registry() -> None:
    with pytest.raises(TypeError, match="Registry"):
        AnalyticalClaimContextExtractor().extract("Revenue increased.", {})
