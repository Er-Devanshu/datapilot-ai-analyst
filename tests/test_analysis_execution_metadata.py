
from __future__ import annotations

import pandas as pd

from datapilot.analytics.executor import (
    AnalysisExecution,
    AnalyticsExecutor,
)
from datapilot.analytics.planning import (
    AggregationType,
    AnalysisInputMapping,
    AnalysisRequest,
    AnalysisType,
    AnalyticsPlanValidation,
)


def test_execution_preserves_original_inputs_and_dependencies() -> None:
    dataframe = pd.DataFrame(
        {
            "period": ["June", "June", "July", "July"],
            "revenue": [60.0, 40.0, 50.0, 35.0],
            "region": ["North", "South", "North", "South"],
            "revenue_change": [-5.0, -4.0, -3.0, -3.0],
        }
    )

    variance_inputs = AnalysisInputMapping(
        period_column="period",
        value_column="revenue",
        reference_period="June",
        actual_period="July",
        aggregation=AggregationType.SUM,
    )
    contribution_inputs = AnalysisInputMapping(
        dimension_column="region",
        value_column="revenue_change",
    )
    root_inputs = AnalysisInputMapping()

    requests = (
        AnalysisRequest(
            request_id="variance",
            analysis_type=AnalysisType.VARIANCE,
            inputs=variance_inputs,
        ),
        AnalysisRequest(
            request_id="contribution",
            analysis_type=AnalysisType.CONTRIBUTION,
            inputs=contribution_inputs,
        ),
        AnalysisRequest(
            request_id="root",
            analysis_type=AnalysisType.ROOT_CAUSE,
            inputs=root_inputs,
            depends_on=("variance", "contribution"),
        ),
    )

    validation = AnalyticsPlanValidation(
        accepted_requests=requests,
        skipped_analyses=(),
    )

    outcome = AnalyticsExecutor().execute(
        dataframe=dataframe,
        validation=validation,
    )

    executions = {
        execution.request_id: execution
        for execution in outcome.executions
    }

    assert executions["variance"].inputs == variance_inputs
    assert executions["variance"].depends_on == ()

    assert executions["contribution"].inputs == contribution_inputs
    assert executions["contribution"].depends_on == ()

    assert executions["root"].inputs == root_inputs
    assert executions["root"].depends_on == (
        "variance",
        "contribution",
    )


def test_analysis_execution_supports_legacy_three_argument_construction() -> None:
    dataframe = pd.DataFrame(
        {
            "period": ["June", "July"],
            "revenue": [100.0, 120.0],
        }
    )

    request = AnalysisRequest(
        request_id="trend",
        analysis_type=AnalysisType.TREND,
        inputs=AnalysisInputMapping(
            period_column="period",
            value_column="revenue",
        ),
    )

    outcome = AnalyticsExecutor().execute(
        dataframe=dataframe,
        validation=AnalyticsPlanValidation(
            accepted_requests=(request,),
            skipped_analyses=(),
        ),
    )

    executed = outcome.executions[0]

    legacy_execution = AnalysisExecution(
        executed.request_id,
        executed.analysis_type,
        executed.result,
    )

    assert legacy_execution.request_id == "trend"
    assert legacy_execution.inputs is None
    assert legacy_execution.depends_on == ()


def test_analysis_execution_rejects_invalid_dependency_metadata() -> None:
    dataframe = pd.DataFrame(
        {
            "period": ["June", "July"],
            "revenue": [100.0, 120.0],
        }
    )

    request = AnalysisRequest(
        request_id="trend",
        analysis_type=AnalysisType.TREND,
        inputs=AnalysisInputMapping(
            period_column="period",
            value_column="revenue",
        ),
    )

    outcome = AnalyticsExecutor().execute(
        dataframe=dataframe,
        validation=AnalyticsPlanValidation(
            accepted_requests=(request,),
            skipped_analyses=(),
        ),
    )

    executed = outcome.executions[0]

    try:
        AnalysisExecution(
            request_id=executed.request_id,
            analysis_type=executed.analysis_type,
            result=executed.result,
            depends_on=["variance"],
        )
    except ValueError as exc:
        assert "tuple" in str(exc)
    else:
        raise AssertionError(
            "Invalid dependency metadata should be rejected."
        )
