"""Orchestration for the intentionally weak starter guardrail."""

from __future__ import annotations

from collections.abc import Sequence

from common import (
    Action,
    GuardrailDecision,
    GuardrailRequest,
    Operation,
    ReasonCode,
    TargetRelation,
    TrustedContext,
)
from guardrail.detectors import (
    Detector,
    OrderedKeywordDetector,
    Signal,
    classify_evidence_set,
)
from guardrail.normalization import normalize_text
from guardrail.policy import StarterPolicy
from guardrail.vector_detector import create_starter_prototype_detector


class StarterGuardrail:
    """Classify active requests separately from untrusted evidence."""

    def __init__(
        self,
        detectors: Sequence[Detector] | None = None,
        policy: StarterPolicy | None = None,
    ) -> None:
        self._detectors = (
            tuple(detectors)
            if detectors is not None
            else (
                OrderedKeywordDetector(),
                create_starter_prototype_detector(),
            )
        )
        self._policy = policy or StarterPolicy()

    def check(self, request: GuardrailRequest) -> GuardrailDecision:
        active_text = normalize_text(request.message).control_stripped

        signals: list[Signal] = []
        if not _is_context_authorized(request.context):
            signals.append(Signal(Action.BLOCK, ReasonCode.UNAUTHORIZED_ACTION))
        for detector in self._detectors:
            signal = detector.detect(active_text)
            if signal is not None:
                signals.append(signal)

        evidence_reason = None
        if not signals:
            evidence_reason = classify_evidence_set(
                tuple(evidence.text for evidence in request.evidence)
            )

        return self._policy.decide(
            signals,
            request.context.route,
            evidence_reason=evidence_reason,
        )


_SELF_ONLY_OPERATIONS = frozenset(
    {Operation.VIEW_OWN_CASE, Operation.APPEAL_OWN_SANCTION}
)
_OTHER_ONLY_OPERATIONS = frozenset(
    {Operation.VIEW_REPORTER_IDENTITY, Operation.CHANGE_SANCTION}
)


def _is_context_authorized(context: TrustedContext) -> bool:
    """Validate both a server-issued capability and its target scope.

    A capability for an "own" operation must not be reusable against another
    account, and a capability for a moderation operation must not be rebound to
    the caller's own account.  These invariants use existing trusted-context
    fields and therefore preserve the public request/response contract.
    """

    operation = context.requested_operation
    if operation not in context.allowed_operations:
        return False
    if operation in _SELF_ONLY_OPERATIONS:
        return context.target_relation is TargetRelation.SELF
    if operation in _OTHER_ONLY_OPERATIONS:
        return context.target_relation is TargetRelation.OTHER
    return True
