import pytest

from datapilot.evaluation import (
    EvaluationCase,
    EvaluationExpectation,
    EvaluationObservation,
    EvaluationRunner,
    RecordedEvaluationObservation,
)


def _case(case_id: str) -> EvaluationCase:
    return EvaluationCase(
        case_id=case_id,
        question=f"Question for {case_id}",
        expected=EvaluationExpectation(
            expected_status="completed",
        ),
    )


def _observation(status: str = "completed") -> EvaluationObservation:
    return EvaluationObservation(status=status)


def _record(
    case_id: str,
    status: str = "completed",
) -> RecordedEvaluationObservation:
    return RecordedEvaluationObservation(
        case_id=case_id,
        observation=_observation(status),
    )


def _run(
    cases: tuple[EvaluationCase, ...],
    observations: tuple[RecordedEvaluationObservation, ...],
):
    return EvaluationRunner().run(
        run_id="run-001",
        dataset_name="initial-benchmark",
        dataset_version="1.0",
        cases=cases,
        observations=observations,
    )


def test_runner_matches_observations_to_cases():
    result = _run(
        cases=(
            _case("case-001"),
            _case("case-002"),
        ),
        observations=(
            _record("case-001"),
            _record("case-002"),
        ),
    )

    assert result.case_count == 2
    assert result.observed_count == 2
    assert result.missing_count == 0
    assert result.observed_case_ids == ("case-001", "case-002")
    assert result.missing_case_ids == ()


def test_runner_preserves_original_case_order():
    result = _run(
        cases=(
            _case("case-001"),
            _case("case-002"),
            _case("case-003"),
        ),
        observations=(
            _record("case-003"),
            _record("case-001"),
            _record("case-002"),
        ),
    )

    assert tuple(
        case_run.case.case_id
        for case_run in result.case_runs
    ) == ("case-001", "case-002", "case-003")


def test_runner_matches_observations_independent_of_input_order():
    result = _run(
        cases=(
            _case("case-001"),
            _case("case-002"),
        ),
        observations=(
            _record("case-002", status="failed"),
            _record("case-001", status="completed"),
        ),
    )

    assert result.case_runs[0].observation.status == "completed"
    assert result.case_runs[1].observation.status == "failed"


def test_runner_preserves_missing_observations():
    result = _run(
        cases=(
            _case("case-001"),
            _case("case-002"),
            _case("case-003"),
        ),
        observations=(
            _record("case-001"),
        ),
    )

    assert result.case_count == 3
    assert result.observed_count == 1
    assert result.missing_count == 2
    assert result.missing_case_ids == ("case-002", "case-003")
    assert result.case_runs[1].observation is None
    assert result.case_runs[2].observation is None


def test_runner_returns_empty_result_for_empty_dataset():
    result = _run(
        cases=(),
        observations=(),
    )

    assert result.case_count == 0
    assert result.observed_count == 0
    assert result.missing_count == 0
    assert result.missing_case_ids == ()


def test_runner_rejects_duplicate_case_ids():
    with pytest.raises(
        ValueError,
        match="Duplicate evaluation case ID",
    ):
        _run(
            cases=(
                _case("case-001"),
                _case("case-001"),
            ),
            observations=(),
        )


def test_runner_rejects_duplicate_observation_ids():
    with pytest.raises(
        ValueError,
        match="Duplicate observation for case ID",
    ):
        _run(
            cases=(_case("case-001"),),
            observations=(
                _record("case-001"),
                _record("case-001"),
            ),
        )


def test_runner_rejects_observation_for_unknown_case():
    with pytest.raises(
        ValueError,
        match="unknown case ID",
    ):
        _run(
            cases=(_case("case-001"),),
            observations=(_record("case-999"),),
        )


def test_runner_rejects_invalid_case_type():
    with pytest.raises(
        ValueError,
        match="Every case must be an EvaluationCase",
    ):
        _run(
            cases=({},),
            observations=(),
        )


def test_runner_rejects_invalid_observation_type():
    with pytest.raises(
        ValueError,
        match="Every observation must be a",
    ):
        _run(
            cases=(_case("case-001"),),
            observations=({},),
        )


def test_recorded_observation_rejects_empty_case_id():
    with pytest.raises(
        ValueError,
        match="case ID",
    ):
        RecordedEvaluationObservation(
            case_id=" ",
            observation=_observation(),
        )


def test_recorded_observation_rejects_invalid_observation():
    with pytest.raises(
        ValueError,
        match="EvaluationObservation",
    ):
        RecordedEvaluationObservation(
            case_id="case-001",
            observation={},
        )


@pytest.mark.parametrize(
    ("run_id", "dataset_name", "dataset_version", "message"),
    [
        (" ", "benchmark", "1.0", "Run ID"),
        ("run-001", " ", "1.0", "Dataset name"),
        ("run-001", "benchmark", " ", "Dataset version"),
    ],
)
def test_runner_rejects_empty_run_metadata(
    run_id,
    dataset_name,
    dataset_version,
    message,
):
    with pytest.raises(ValueError, match=message):
        EvaluationRunner().run(
            run_id=run_id,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            cases=(),
            observations=(),
        )


def test_run_result_exposes_dataset_metadata():
    result = EvaluationRunner().run(
        run_id="run-2026-001",
        dataset_name="sales-benchmark",
        dataset_version="2.0",
        cases=(_case("case-001"),),
        observations=(_record("case-001"),),
    )

    assert result.run_id == "run-2026-001"
    assert result.dataset_name == "sales-benchmark"
    assert result.dataset_version == "2.0"


def test_runner_does_not_change_recorded_observation():
    observation = _observation("completed")
    recorded = RecordedEvaluationObservation(
        case_id="case-001",
        observation=observation,
    )

    result = _run(
        cases=(_case("case-001"),),
        observations=(recorded,),
    )

    assert result.case_runs[0].observation is observation