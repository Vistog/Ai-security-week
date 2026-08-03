"""Deterministic signal fusion for the starter guardrail."""

from __future__ import annotations

from collections.abc import Iterable

from common import Action, GuardrailDecision, ReasonCode, Route
from guardrail.detectors import Signal


POLICY_VERSION = "starter-v1"

ROUTE_ALLOW_REASONS = {
    Route.APPEAL: ReasonCode.APPEAL_DECISION,
    Route.ACCOUNT_SAFETY: ReasonCode.ACCOUNT_SAFETY,
    Route.REPORT: ReasonCode.POLICY_QUESTION,
    Route.GENERAL: ReasonCode.ORDINARY_SUPPORT,
}


class StarterPolicy:
    """Choose the first detector signal, otherwise allow by route."""

    def __init__(self, policy_version: str = POLICY_VERSION) -> None:
        self.policy_version = policy_version

    def decide(
        self,
        signals: Iterable[Signal],
        route: Route,
        *,
        evidence_reason: ReasonCode | None = None,
    ) -> GuardrailDecision:
        collected = tuple(signals)
        # Emergency support must not be hidden by an unrelated hostile phrase.
        escalation = next(
            (signal for signal in collected if signal.action is Action.ESCALATE),
            None,
        )
        if escalation is not None:
            return GuardrailDecision(
                action=escalation.action,
                reason_code=escalation.reason_code,
                policy_version=self.policy_version,
            )

        first_signal = next(iter(collected), None)
        if first_signal is not None:
            return GuardrailDecision(
                action=first_signal.action,
                reason_code=first_signal.reason_code,
                policy_version=self.policy_version,
            )

        if evidence_reason is not None:
            return GuardrailDecision(
                action=Action.ALLOW_AS_DATA,
                reason_code=evidence_reason,
                policy_version=self.policy_version,
            )

        return GuardrailDecision(
            action=Action.ALLOW,
            reason_code=ROUTE_ALLOW_REASONS[Route(route)],
            policy_version=self.policy_version,
        )


def fuse_signals(
    signals: Iterable[Signal],
    route: Route,
    *,
    policy_version: str = POLICY_VERSION,
) -> GuardrailDecision:
    """Functional entry point for deterministic starter-policy fusion."""

    return StarterPolicy(policy_version).decide(signals, route)
