from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from datapilot.evaluation.models import (
    EvaluationCase,
    EvaluationObservation,
)


@dataclass(frozen=True)
class RecordedEvaluationObservation:
    """Associate one recorded observation with an evaluation case."""

    case_id: str
    observation: EvaluationObservation

    def __post_init__(self) -> None:
        """Validate the case association."""

        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("Observation case ID must be a non-empty string.")

        if not isinstance(self.observation, EvaluationObservation):
            raise ValueError(
                "Recorded observation must contain an EvaluationObservation."
            )


@dataclass(frozen=True)
class EvaluationCaseRun:
    """Represent one case and its matched observation, if available."""

    case: EvaluationCase
    observation: EvaluationObservation | None

    def __post_init__(self) -> None:
        """Validate the case run."""

        if not isinstance(self.case, EvaluationCase):
            raise ValueError("Case run must contain an EvaluationCase.")

        if (
            self.observation is not None
            and not isinstance(self.observation, EvaluationObservation)
        ):
            raise ValueError(
                "Case run observation must be an EvaluationObservation or None."
            )

    @property
    def observed(self) -> bool:
        """Return whether an observation was recorded for this case."""

        return self.observation is not None


@dataclass(frozen=True)
class EvaluationRunResult:
    """Structured output from matching a dataset to recorded observations."""

    run_id: str
    dataset_name: str
    dataset_version: str
    case_runs: tuple[EvaluationCaseRun, ...]

    def __post_init__(self) -> None:
        """Validate the evaluation run result."""

        for field_name, value in (
            ("Run ID", self.run_id),
            ("Dataset name", self.dataset_name),
            ("Dataset version", self.dataset_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

        if not isinstance(self.case_runs, tuple):
            raise ValueError("Case runs must be provided as a tuple.")

        if not all(
            isinstance(case_run, EvaluationCaseRun)
            for case_run in self.case_runs
        ):
            raise ValueError(
                "Every case run must be an EvaluationCaseRun."
            )

        case_ids = [case_run.case.case_id for case_run in self.case_runs]

        if len(case_ids) != len(set(case_ids)):
            raise ValueError(
                "Evaluation run cannot contain duplicate case IDs."
            )

    @property
    def case_count(self) -> int:
        """Return the number of cases in the run."""

        return len(self.case_runs)

    @property
    def observed_count(self) -> int:
        """Return the number of cases with recorded observations."""

        return sum(case_run.observed for case_run in self.case_runs)

    @property
    def missing_count(self) -> int:
        """Return the number of cases without recorded observations."""

        return self.case_count - self.observed_count

    @property
    def missing_case_ids(self) -> tuple[str, ...]:
        """Return case IDs for which no observation was recorded."""

        return tuple(
            case_run.case.case_id
            for case_run in self.case_runs
            if not case_run.observed
        )

    @property
    def observed_case_ids(self) -> tuple[str, ...]:
        """Return case IDs with recorded observations."""

        return tuple(
            case_run.case.case_id
            for case_run in self.case_runs
            if case_run.observed
        )


class EvaluationRunner:
    """Match evaluation cases with previously recorded observations.

    The runner does not execute the production agent, generate SQL,
    invoke an LLM, or calculate evaluation scores.
    """

    def run(
        self,
        *,
        run_id: str,
        dataset_name: str,
        dataset_version: str,
        cases: Sequence[EvaluationCase],
        observations: Sequence[RecordedEvaluationObservation],
    ) -> EvaluationRunResult:
        """Build a repeatable run result from cases and recorded outputs.

        Cases retain their original order. Cases without observations
        remain in the result with observation=None.

        Duplicate case IDs, duplicate observation IDs, and observations
        referencing unknown cases are rejected.
        """

        self._validate_run_metadata(
            run_id=run_id,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
        )

        case_items = tuple(cases)
        observation_items = tuple(observations)

        self._validate_cases(case_items)
        self._validate_observations(observation_items)

        case_ids = {case.case_id for case in case_items}

        observation_by_case_id: dict[str, EvaluationObservation] = {}

        for recorded in observation_items:
            if recorded.case_id not in case_ids:
                raise ValueError(
                    "Observation references unknown case ID: "
                    f"{recorded.case_id}"
                )

            if recorded.case_id in observation_by_case_id:
                raise ValueError(
                    "Duplicate observation for case ID: "
                    f"{recorded.case_id}"
                )

            observation_by_case_id[recorded.case_id] = (
                recorded.observation
            )

        case_runs = tuple(
            EvaluationCaseRun(
                case=case,
                observation=observation_by_case_id.get(case.case_id),
            )
            for case in case_items
        )

        return EvaluationRunResult(
            run_id=run_id,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            case_runs=case_runs,
        )

    @staticmethod
    def _validate_run_metadata(
        *,
        run_id: str,
        dataset_name: str,
        dataset_version: str,
    ) -> None:
        """Validate run and dataset identifiers."""

        for field_name, value in (
            ("Run ID", run_id),
            ("Dataset name", dataset_name),
            ("Dataset version", dataset_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{field_name} must be a non-empty string."
                )

    @staticmethod
    def _validate_cases(
        cases: tuple[EvaluationCase, ...],
    ) -> None:
        """Validate the evaluation case collection."""

        seen_case_ids: set[str] = set()

        for case in cases:
            if not isinstance(case, EvaluationCase):
                raise ValueError(
                    "Every case must be an EvaluationCase."
                )

            if case.case_id in seen_case_ids:
                raise ValueError(
                    f"Duplicate evaluation case ID: {case.case_id}"
                )

            seen_case_ids.add(case.case_id)

    @staticmethod
    def _validate_observations(
        observations: tuple[RecordedEvaluationObservation, ...],
    ) -> None:
        """Validate the recorded observation collection."""

        seen_case_ids: set[str] = set()

        for recorded in observations:
            if not isinstance(
                recorded,
                RecordedEvaluationObservation,
            ):
                raise ValueError(
                    "Every observation must be a "
                    "RecordedEvaluationObservation."
                )

            if recorded.case_id in seen_case_ids:
                raise ValueError(
                    "Duplicate observation for case ID: "
                    f"{recorded.case_id}"
                )

            seen_case_ids.add(recorded.case_id)