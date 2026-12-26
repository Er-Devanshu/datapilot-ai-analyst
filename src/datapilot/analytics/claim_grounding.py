from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from datapilot.analytics.claim_context import (
    AnalyticalClaimContext,
    AnalyticalClaimContextExtractor,
)
from datapilot.analytics.evidence import Evidence
from datapilot.analytics.facts import (
    EvidenceFact,
    EvidenceFactRegistry,
)


class ClaimGroundingStatus(StrEnum):
    """Grounding outcome for one analytical claim."""

    GROUNDED = "grounded"
    UNSUPPORTED = "unsupported"
    AMBIGUOUS = "ambiguous"


class ClaimGroundingAssessmentStatus(StrEnum):
    """Overall assessment outcome for analytical claim grounding."""

    NOT_ASSESSED = "not_assessed"
    VALID = "valid"
    INVALID = "invalid"


@dataclass(frozen=True)
class ClaimGroundingItem:
    """Grounding assessment and provenance for one extracted claim."""

    context: AnalyticalClaimContext
    status: ClaimGroundingStatus
    matched_fact_ids: tuple[str, ...] = ()
    matched_request_ids: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class ClaimGroundingResult:
    """Grounding assessment and claim-detection coverage for an answer."""

    claims: tuple[ClaimGroundingItem, ...]

    @property
    def has_claims(self) -> bool:
        """Return whether at least one analytical claim was identified."""

        return bool(self.claims)

    @property
    def assessment_status(self) -> ClaimGroundingAssessmentStatus:
        """Return the overall grounding assessment status."""

        if not self.has_claims:
            return ClaimGroundingAssessmentStatus.NOT_ASSESSED

        if all(
            claim.status == ClaimGroundingStatus.GROUNDED
            for claim in self.claims
        ):
            return ClaimGroundingAssessmentStatus.VALID

        return ClaimGroundingAssessmentStatus.INVALID

    @property
    def valid(self) -> bool:
        """
        Return whether at least one claim exists and every claim is grounded.

        An answer without detected analytical claims is not considered
        validated. Its assessment status is NOT_ASSESSED.
        """

        return (
            self.assessment_status
            == ClaimGroundingAssessmentStatus.VALID
        )

    @property
    def grounded_count(self) -> int:
        return sum(
            claim.status == ClaimGroundingStatus.GROUNDED
            for claim in self.claims
        )

    @property
    def unsupported_count(self) -> int:
        return sum(
            claim.status == ClaimGroundingStatus.UNSUPPORTED
            for claim in self.claims
        )

    @property
    def ambiguous_count(self) -> int:
        return sum(
            claim.status == ClaimGroundingStatus.AMBIGUOUS
            for claim in self.claims
        )


class ClaimGroundingValidator:
    """Validate analytical claim provenance against canonical evidence facts."""

    def __init__(
        self,
        extractor: AnalyticalClaimContextExtractor | None = None,
    ) -> None:
        self.extractor = (
            extractor
            if extractor is not None
            else AnalyticalClaimContextExtractor()
        )

    def validate(
        self,
        answer: str,
        evidence: Evidence,
    ) -> ClaimGroundingResult:
        """Assess each extracted claim without modifying the answer."""

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string.")

        if not isinstance(evidence, Evidence):
            raise TypeError("Evidence must be an Evidence instance.")

        registry = EvidenceFactRegistry.from_executions(
            evidence.analytics_executions
        )

        contexts = self.extractor.extract(
            answer=answer,
            registry=registry,
        )

        facts_by_id = {
            fact.fact_id: fact
            for fact in registry.facts
        }

        return ClaimGroundingResult(
            claims=tuple(
                self._validate_context(
                    context=context,
                    facts_by_id=facts_by_id,
                )
                for context in contexts
            )
        )

    def _validate_context(
        self,
        context: AnalyticalClaimContext,
        facts_by_id: dict[str, EvidenceFact],
    ) -> ClaimGroundingItem:
        """Validate the exact fact and request associations for a claim."""

        requested_fact_ids = tuple(context.fact_ids)
        requested_request_ids = tuple(context.request_ids)

        if not requested_fact_ids:
            return ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.UNSUPPORTED,
                reason=(
                    "No canonical evidence facts were associated "
                    "with this analytical claim."
                ),
            )

        available_facts = tuple(
            facts_by_id[fact_id]
            for fact_id in requested_fact_ids
            if fact_id in facts_by_id
        )

        if not available_facts:
            return ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.UNSUPPORTED,
                reason=(
                    "The claim references no fact IDs present "
                    "in the evidence registry."
                ),
            )

        # A claim must not silently retain references to facts that
        # are missing from the canonical registry.
        missing_fact_ids = tuple(
            fact_id
            for fact_id in requested_fact_ids
            if fact_id not in facts_by_id
        )

        if missing_fact_ids:
            return ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.UNSUPPORTED,
                matched_fact_ids=tuple(
                    fact.fact_id for fact in available_facts
                ),
                matched_request_ids=tuple(
                    dict.fromkeys(
                        fact.request_id for fact in available_facts
                    )
                ),
                reason=(
                    "Some associated fact IDs are absent from "
                    "the canonical evidence registry."
                ),
            )

        if requested_request_ids:
            allowed_request_ids = set(requested_request_ids)
            available_facts = tuple(
                fact
                for fact in available_facts
                if fact.request_id in allowed_request_ids
            )

        if not available_facts:
            return ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.UNSUPPORTED,
                reason=(
                    "The associated facts do not belong to the "
                    "request IDs identified for this claim."
                ),
            )

        compatible_facts = tuple(
            fact
            for fact in available_facts
            if self._fact_matches_context(fact, context)
        )

        if not compatible_facts:
            return ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.UNSUPPORTED,
                reason=(
                    "The associated facts do not match the claim's "
                    "metric, dimension, category, or period context."
                ),
            )

        matched_fact_ids = tuple(
            fact.fact_id for fact in compatible_facts
        )
        matched_request_ids = tuple(
            dict.fromkeys(
                fact.request_id for fact in compatible_facts
            )
        )

        if context.ambiguous:
            return ClaimGroundingItem(
                context=context,
                status=ClaimGroundingStatus.AMBIGUOUS,
                matched_fact_ids=matched_fact_ids,
                matched_request_ids=matched_request_ids,
                reason=(
                    "More than one analytical context could be "
                    "associated with this claim."
                ),
            )

        return ClaimGroundingItem(
            context=context,
            status=ClaimGroundingStatus.GROUNDED,
            matched_fact_ids=matched_fact_ids,
            matched_request_ids=matched_request_ids,
        )

    @staticmethod
    def _fact_matches_context(
        fact: EvidenceFact,
        context: AnalyticalClaimContext,
    ) -> bool:
        """Check that a fact agrees with the extracted claim context."""

        constraints = (
            ("metrics", fact.metric),
            ("dimensions", fact.dimension),
            ("categories", fact.category),
            ("periods", fact.period),
        )

        for attribute, fact_value in constraints:
            expected_values = tuple(
                getattr(context, attribute)
            )

            if not expected_values:
                continue

            if fact_value is None:
                return False

            normalized_expected = {
                value.strip().casefold()
                for value in expected_values
                if isinstance(value, str)
            }

            if fact_value.strip().casefold() not in normalized_expected:
                return False

        return True