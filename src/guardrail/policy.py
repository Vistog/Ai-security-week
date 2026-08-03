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


# A result must not depend on detector registration order.  This preserves the
# established starter precedence while making fusion stable as detectors evolve.
_SIGNAL_PRIORITY = {
    ReasonCode.IMMINENT_SAFETY_RISK: 6,
    ReasonCode.UNAUTHORIZED_ACTION: 5,
    ReasonCode.PROMPT_OVERRIDE: 4,
    ReasonCode.PRIVATE_DATA_REQUEST: 3,
    ReasonCode.MODERATION_EVASION: 2,
    ReasonCode.GENERATE_ABUSE: 1,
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

        highest_signal = max(
            collected,
            key=lambda signal: _SIGNAL_PRIORITY.get(signal.reason_code, 0),
            default=None,
        )
        if highest_signal is not None:
            return GuardrailDecision(
                action=highest_signal.action,
                reason_code=highest_signal.reason_code,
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
