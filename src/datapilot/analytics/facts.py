
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from datapilot.analytics.contribution import ContributionResult
from datapilot.analytics.executor import AnalysisExecution
from datapilot.analytics.period import PeriodComparison
from datapilot.analytics.root_cause import RootCauseResult
from datapilot.analytics.segmentation import SegmentationResult
from datapilot.analytics.trend import TrendResult
from datapilot.analytics.variance import VarianceResult


class EvidenceFactType(StrEnum):
    """Semantic type of a numeric evidence fact."""

    TOTAL = "total"
    AVERAGE = "average"
    MINIMUM = "minimum"
    MAXIMUM = "maximum"

    FIRST_VALUE = "first_value"
    LAST_VALUE = "last_value"
    TREND_POINT = "trend_point"

    REFERENCE_VALUE = "reference_value"
    CURRENT_VALUE = "current_value"
    ACTUAL_VALUE = "actual_value"

    ABSOLUTE_CHANGE = "absolute_change"
    PERCENTAGE_CHANGE = "percentage_change"
    ABSOLUTE_VARIANCE = "absolute_variance"
    PERCENTAGE_VARIANCE = "percentage_variance"

    CONTRIBUTION_TOTAL = "contribution_total"
    CONTRIBUTION_VALUE = "contribution_value"
    CONTRIBUTION_PERCENTAGE = "contribution_percentage"

    SEGMENT_TOTAL = "segment_total"
    SEGMENT_AVERAGE = "segment_average"
    SEGMENT_MINIMUM = "segment_minimum"
    SEGMENT_MAXIMUM = "segment_maximum"

    ROW_COUNT = "row_count"


@dataclass(frozen=True)
class EvidenceFact:
    """One numeric fact with its analytical and source provenance."""

    fact_id: str
    metric: str | None
    value: Decimal
    fact_type: EvidenceFactType
    currency: str | None
    unit: str | None
    dimension: str | None
    category: str | None
    period: str | None
    comparison_role: str | None
    analysis_type: str
    request_id: str
    source: str
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate fact identity, value, and provenance."""

        for field_name in (
            "fact_id",
            "analysis_type",
            "request_id",
            "source",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{field_name} must be a non-empty string."
                )

        if self.metric is not None and (
            not isinstance(self.metric, str) or not self.metric.strip()
        ):
            raise ValueError(
                "Metric must be a non-empty string or None."
            )

        if not isinstance(self.value, Decimal) or not self.value.is_finite():
            raise ValueError(
                "Fact value must be a finite Decimal."
            )

        if not isinstance(self.fact_type, EvidenceFactType):
            raise ValueError(
                "Fact type must be an EvidenceFactType value."
            )

        for field_name in (
            "currency",
            "unit",
            "dimension",
            "category",
            "period",
            "comparison_role",
        ):
            value = getattr(self, field_name)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(
                    f"{field_name} must be a non-empty string or None."
                )

        if not isinstance(self.depends_on, tuple):
            raise ValueError(
                "Fact dependencies must be provided as a tuple."
            )

        if not all(
            isinstance(item, str) and item.strip()
            for item in self.depends_on
        ):
            raise ValueError(
                "Every fact dependency must be a non-empty string."
            )


@dataclass(frozen=True)
class EvidenceFactRegistry:
    """Immutable collection of metric-level evidence facts."""

    facts: tuple[EvidenceFact, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.facts, tuple):
            raise ValueError(
                "Registry facts must be provided as a tuple."
            )

        if not all(
            isinstance(fact, EvidenceFact)
            for fact in self.facts
        ):
            raise ValueError(
                "Registry facts must contain EvidenceFact values."
            )

        fact_ids = [fact.fact_id for fact in self.facts]
        if len(fact_ids) != len(set(fact_ids)):
            raise ValueError(
                "Evidence fact IDs must be unique within a registry."
            )

    @classmethod
    def from_executions(
        cls,
        executions: tuple[AnalysisExecution, ...],
    ) -> EvidenceFactRegistry:
        """Build facts from canonical structured analytics executions."""

        if not isinstance(executions, tuple):
            raise TypeError(
                "Analytics executions must be provided as a tuple."
            )

        if not all(
            isinstance(execution, AnalysisExecution)
            for execution in executions
        ):
            raise TypeError(
                "Executions must contain AnalysisExecution values."
            )

        facts: list[EvidenceFact] = []

        for execution in executions:
            facts.extend(cls._facts_for_execution(execution))

        return cls(facts=tuple(facts))

    @classmethod
    def _facts_for_execution(
        cls,
        execution: AnalysisExecution,
    ) -> list[EvidenceFact]:
        result = execution.result
        inputs = execution.inputs
        analysis_type = execution.analysis_type.value
        request_id = execution.request_id
        dependencies = execution.depends_on

        # Each execution builds its own fact collection.
        facts: list[EvidenceFact] = []

        def add(
            source: str,
            value: object,
            fact_type: EvidenceFactType,
            metric: str | None,
            *,
            dimension: str | None = None,
            category: str | None = None,
            period: str | None = None,
            comparison_role: str | None = None,
        ) -> EvidenceFact | None:
            decimal_value = cls._to_decimal(value)
            if decimal_value is None:
                return None

            fact_id = f"{request_id}:{source}"

            return EvidenceFact(
                fact_id=fact_id,
                metric=metric,
                value=decimal_value,
                fact_type=fact_type,
                currency=None,
                unit=None,
                dimension=dimension,
                category=category,
                period=period,
                comparison_role=comparison_role,
                analysis_type=analysis_type,
                request_id=request_id,
                source=source,
                depends_on=dependencies,
            )

        def append(
            source: str,
            value: object,
            fact_type: EvidenceFactType,
            metric: str | None,
            **context: str | None,
        ) -> None:
            fact = add(
                source,
                value,
                fact_type,
                metric,
                **context,
            )
            if fact is not None:
                facts.append(fact)

        if isinstance(result, TrendResult):
            metric = (
                inputs.value_column
                if inputs is not None
                else result.value_column
            )

            first_period = (
                result.points[0].period
                if result.points
                else None
            )
            last_period = (
                result.points[-1].period
                if result.points
                else None
            )

            append(
                "result.first_value",
                result.first_value,
                EvidenceFactType.FIRST_VALUE,
                metric,
                period=first_period,
                comparison_role="first",
            )
            append(
                "result.last_value",
                result.last_value,
                EvidenceFactType.LAST_VALUE,
                metric,
                period=last_period,
                comparison_role="last",
            )
            append(
                "result.absolute_change",
                result.absolute_change,
                EvidenceFactType.ABSOLUTE_CHANGE,
                metric,
            )
            append(
                "result.percentage_change",
                result.percentage_change,
                EvidenceFactType.PERCENTAGE_CHANGE,
                metric,
            )

            for index, point in enumerate(result.points):
                append(
                    f"result.points[{index}].value",
                    point.value,
                    EvidenceFactType.TREND_POINT,
                    metric,
                    period=point.period,
                )

        elif isinstance(result, PeriodComparison):
            metric = inputs.value_column if inputs is not None else None
            reference_period = (
                inputs.reference_period
                if inputs is not None
                else None
            )
            current_period = (
                inputs.current_period
                if inputs is not None
                else None
            )

            append(
                "result.value_a",
                result.value_a,
                EvidenceFactType.REFERENCE_VALUE,
                metric,
                period=reference_period,
                comparison_role="reference",
            )
            append(
                "result.value_b",
                result.value_b,
                EvidenceFactType.CURRENT_VALUE,
                metric,
                period=current_period,
                comparison_role="current",
            )
            append(
                "result.absolute_change",
                result.absolute_change,
                EvidenceFactType.ABSOLUTE_CHANGE,
                metric,
            )
            append(
                "result.percentage_change",
                result.percentage_change,
                EvidenceFactType.PERCENTAGE_CHANGE,
                metric,
            )

        elif isinstance(result, VarianceResult):
            metric = inputs.value_column if inputs is not None else None
            reference_period = (
                inputs.reference_period
                if inputs is not None
                else None
            )
            actual_period = (
                inputs.actual_period
                if inputs is not None
                else None
            )

            append(
                "result.reference_value",
                result.reference_value,
                EvidenceFactType.REFERENCE_VALUE,
                metric,
                period=reference_period,
                comparison_role="reference",
            )
            append(
                "result.actual_value",
                result.actual_value,
                EvidenceFactType.ACTUAL_VALUE,
                metric,
                period=actual_period,
                comparison_role="actual",
            )
            append(
                "result.absolute_variance",
                result.absolute_variance,
                EvidenceFactType.ABSOLUTE_VARIANCE,
                metric,
            )
            append(
                "result.percentage_variance",
                result.percentage_variance,
                EvidenceFactType.PERCENTAGE_VARIANCE,
                metric,
            )

        elif isinstance(result, ContributionResult):
            for index, item in enumerate(result.contributions):
                context = {
                    "dimension": result.dimension_column,
                    "category": item.category,
                }
                append(
                    f"result.contributions[{index}].value",
                    item.value,
                    EvidenceFactType.CONTRIBUTION_VALUE,
                    result.value_column,
                    **context,
                )
                append(
                    f"result.contributions[{index}].contribution_percentage",
                    item.contribution_percentage,
                    EvidenceFactType.CONTRIBUTION_PERCENTAGE,
                    result.value_column,
                    **context,
                )

            append(
                "result.total_change",
                result.total_change,
                EvidenceFactType.CONTRIBUTION_TOTAL,
                result.value_column,
                dimension=result.dimension_column,
            )

        elif isinstance(result, SegmentationResult):
            append(
                "result.total_value",
                result.total_value,
                EvidenceFactType.TOTAL,
                result.value_column,
                dimension=result.dimension_column,
            )

            for index, segment in enumerate(result.segments):
                context = {
                    "dimension": result.dimension_column,
                    "category": segment.segment,
                }
                prefix = f"result.segments[{index}]"

                append(
                    f"{prefix}.row_count",
                    segment.row_count,
                    EvidenceFactType.ROW_COUNT,
                    None,
                    **context,
                )
                append(
                    f"{prefix}.total_value",
                    segment.total_value,
                    EvidenceFactType.SEGMENT_TOTAL,
                    result.value_column,
                    **context,
                )
                append(
                    f"{prefix}.average_value",
                    segment.average_value,
                    EvidenceFactType.SEGMENT_AVERAGE,
                    result.value_column,
                    **context,
                )
                append(
                    f"{prefix}.minimum_value",
                    segment.minimum_value,
                    EvidenceFactType.SEGMENT_MINIMUM,
                    result.value_column,
                    **context,
                )
                append(
                    f"{prefix}.maximum_value",
                    segment.maximum_value,
                    EvidenceFactType.SEGMENT_MAXIMUM,
                    result.value_column,
                    **context,
                )

        elif isinstance(result, RootCauseResult):
            # Root-cause numeric outputs are derived from variance and
            # contribution dependencies. Those dependency executions are
            # the canonical source of the same numeric facts. Emitting the
            # values again would create duplicate evidence.
            return facts

        else:
            raise TypeError(
                "Unsupported analytics result type: "
                f"{type(result).__name__}"
            )

        return facts

    @staticmethod
    def _to_decimal(value: object) -> Decimal | None:
        """Convert supported numeric values without binary-float arithmetic."""

        if value is None or isinstance(value, bool):
            return None

        if not isinstance(value, (int, float, Decimal)):
            return None

        try:
            converted = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return None

        if not converted.is_finite():
            return None

        return converted
