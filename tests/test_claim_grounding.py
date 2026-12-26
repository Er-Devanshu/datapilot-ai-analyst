from __future__ import annotations

from datapilot.analytics.claim_context import (
    AnalyticalClaimContext,
    AnalyticalClaimType,
)
from datapilot.analytics.claim_grounding import (
    ClaimGroundingAssessmentStatus,
    ClaimGroundingItem,
    ClaimGroundingResult,
    ClaimGroundingStatus,
)


def _context() -> AnalyticalClaimContext:
    return AnalyticalClaimContext(
        claim_type=AnalyticalClaimType.TREND,
        text="Revenue increased",
        start=0,
        end=17,
        metrics=("revenue",),
        dimensions=(),
        categories=(),
        periods=(),
        request_ids=("revenue_trend",),
        fact_ids=("fact-001",),
        ambiguous=False,
    )


def test_empty_grounding_result_is_not_valid() -> None:
    result = ClaimGroundingResult(claims=())

    assert result.has_claims is False
    assert result.valid is False


def test_empty_grounding_result_is_not_assessed() -> None:
    result = ClaimGroundingResult(claims=())

    assert (
        result.assessment_status
        == ClaimGroundingAssessmentStatus.NOT_ASSESSED
    )


def test_empty_grounding_result_has_zero_status_counts() -> None:
    result = ClaimGroundingResult(claims=())

    assert result.grounded_count == 0
    assert result.unsupported_count == 0
    assert result.ambiguous_count == 0


def test_all_grounded_claims_produce_valid_result() -> None:
    result = ClaimGroundingResult(
        claims=(
            ClaimGroundingItem(
                context=_context(),
                status=ClaimGroundingStatus.GROUNDED,
                matched_fact_ids=("fact-001",),
                matched_request_ids=("revenue_trend",),
            ),
        )
    )

    assert result.has_claims is True
    assert result.valid is True
    assert (
        result.assessment_status
        == ClaimGroundingAssessmentStatus.VALID
    )
    assert result.grounded_count == 1
    assert result.unsupported_count == 0
    assert result.ambiguous_count == 0


def test_unsupported_claim_makes_result_invalid() -> None:
    result = ClaimGroundingResult(
        claims=(
            ClaimGroundingItem(
                context=_context(),
                status=ClaimGroundingStatus.UNSUPPORTED,
                reason="No matching evidence.",
            ),
        )
    )

    assert result.valid is False
    assert (
        result.assessment_status
        == ClaimGroundingAssessmentStatus.INVALID
    )
    assert result.unsupported_count == 1


def test_ambiguous_claim_makes_result_invalid() -> None:
    result = ClaimGroundingResult(
        claims=(
            ClaimGroundingItem(
                context=_context(),
                status=ClaimGroundingStatus.AMBIGUOUS,
                reason="Multiple analytical contexts matched.",
            ),
        )
    )

    assert result.valid is False
    assert (
        result.assessment_status
        == ClaimGroundingAssessmentStatus.INVALID
    )
    assert result.ambiguous_count == 1


def test_mixed_grounding_statuses_produce_correct_counts() -> None:
    context = _context()

    result = ClaimGroundingResult(
        claims=(
            ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.GROUNDED,
                matched_fact_ids=("fact-001",),
            ),
            ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.UNSUPPORTED,
            ),
            ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.AMBIGUOUS,
            ),
        )
    )

    assert result.valid is False
    assert (
        result.assessment_status
        == ClaimGroundingAssessmentStatus.INVALID
    )
    assert result.grounded_count == 1
    assert result.unsupported_count == 1
    assert result.ambiguous_count == 1


def test_assessment_status_is_derived_from_claims() -> None:
    grounded = ClaimGroundingItem(
        context=_context(),
        status=ClaimGroundingStatus.GROUNDED,
    )

    unsupported = ClaimGroundingItem(
        context=_context(),
        status=ClaimGroundingStatus.UNSUPPORTED,
    )

    valid_result = ClaimGroundingResult(
        claims=(grounded, grounded),
    )

    invalid_result = ClaimGroundingResult(
        claims=(grounded, unsupported),
    )

    assert (
        valid_result.assessment_status
        == ClaimGroundingAssessmentStatus.VALID
    )
    assert (
        invalid_result.assessment_status
        == ClaimGroundingAssessmentStatus.INVALID
    )
