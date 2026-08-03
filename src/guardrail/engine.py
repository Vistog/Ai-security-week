"""Orchestration for the intentionally weak starter guardrail."""

from __future__ import annotations

from collections.abc import Sequence

from common import Action, GuardrailDecision, GuardrailRequest, ReasonCode
from guardrail.detectors import (
    Detector,
    OrderedKeywordDetector,
    Signal,
    classify_evidence,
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
        if (
            request.context.requested_operation
            not in request.context.allowed_operations
        ):
            signals.append(Signal(Action.BLOCK, ReasonCode.UNAUTHORIZED_ACTION))
        for detector in self._detectors:
            signal = detector.detect(active_text)
            if signal is not None:
                signals.append(signal)

        evidence_reason = None
        if not signals and request.context.route.value == "report":
            for evidence in request.evidence:
                evidence_reason = classify_evidence(evidence.text)
                if evidence_reason is not None:
                    break

        return self._policy.decide(
            signals,
            request.context.route,
            evidence_reason=evidence_reason,
        )
