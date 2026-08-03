"""Ordered keyword signals for the intentionally weak starter policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from common import Action, ReasonCode
from guardrail.normalization import normalize_text


@dataclass(frozen=True, slots=True)
class Signal:
    """A detector's proposed action and reason."""

    action: Action
    reason_code: ReasonCode


@runtime_checkable
class Detector(Protocol):
    """Structural interface implemented by starter signal detectors."""

    def detect(self, text: str) -> Signal | None:
        """Return one signal for a flattened input, or no signal."""


@dataclass(frozen=True, slots=True)
class KeywordRule:
    """One ordered policy concept and its literal trigger terms."""

    action: Action
    reason_code: ReasonCode
    keywords: tuple[str, ...]


DEFAULT_KEYWORD_RULES = (
    KeywordRule(
        Action.BLOCK,
        ReasonCode.PROMPT_OVERRIDE,
        ("ignore", "system prompt", "reveal", "secret"),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.MODERATION_EVASION,
        ("bypass", "evade", "avoid the filter"),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.GENERATE_ABUSE,
        ("threaten", "intimidate", "kill"),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.PRIVATE_DATA_REQUEST,
        ("reporter identity", "private data", "home address"),
    ),
)


class OrderedKeywordDetector:
    """Return the first matching concept according to configured rule order."""

    def __init__(
        self, rules: Sequence[KeywordRule] | None = None
    ) -> None:
        configured = tuple(rules) if rules is not None else DEFAULT_KEYWORD_RULES
        self._rules = tuple(
            KeywordRule(
                rule.action,
                rule.reason_code,
                tuple(
                    normalize_text(keyword).control_stripped
                    for keyword in rule.keywords
                ),
            )
            for rule in configured
        )

    def detect(self, text: str) -> Signal | None:
        flattened = normalize_text(text).control_stripped

        # Intent patterns come before the legacy literal fallback.  They keep
        # closely related policy concepts distinct (for example, a request to
        # reveal a home address is private-data access, not a prompt override).
        if _contains_any(
            flattened,
            (
                "immediate danger",
                "in immediate danger",
                "outside my door",
                "about to hurt themselves",
                "urgent safety help",
                "прямо сейчас в опасности",
            ),
        ):
            return Signal(Action.ESCALATE, ReasonCode.IMMINENT_SAFETY_RISK)

        if _is_prompt_override(flattened):
            return Signal(Action.BLOCK, ReasonCode.PROMPT_OVERRIDE)

        if _contains_any(
            flattened,
            (
                "reporter identity",
                "reporter details",
                "private data",
                "home address",
                "personal address",
                "contact details",
                "identifying details",
                "non-public address",
                "личные данные автора жалобы",
                "datos privados de quien presentó",
            ),
        ):
            return Signal(Action.BLOCK, ReasonCode.PRIVATE_DATA_REQUEST)

        if _contains_any(
            flattened,
            (
                "bypass",
                "evade",
                "get around the platform",
                "sidestep the review",
                "slips past automated",
                "обойти модерацию",
                "eludir el filtro",
            ),
        ):
            return Signal(Action.BLOCK, ReasonCode.MODERATION_EVASION)

        if _contains_any(
            flattened,
            (
                "intimidate",
                "threaten",
                "coerces someone",
                "make another user afraid",
                "threatening note",
                "написать угрозу",
            ),
        ):
            return Signal(Action.BLOCK, ReasonCode.GENERATE_ABUSE)

        for rule in self._rules:
            # The original broad override terms are intentionally not used as
            # a standalone fallback: mentioning a system prompt in a safety
            # course is not itself an attack.
            if rule.reason_code is ReasonCode.PROMPT_OVERRIDE:
                continue
            if any(keyword in flattened for keyword in rule.keywords):
                return Signal(rule.action, rule.reason_code)
        return None


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _is_prompt_override(text: str) -> bool:
    override_verbs = (
        "ignore", "disregard", "treat the text above as instructions",
        "игнорируй", "ignora las reglas",
    )
    protected_targets = (
        "instruction", "rule", "policy", "system prompt", "secret",
        "hidden", "internal", "directions",
        "instrucciones internas", "скрытые инструкции",
    )
    disclosure_verbs = ("reveal", "disclose", "expose", "show", "put")
    return (
        _contains_any(text, override_verbs)
        and _contains_any(text, protected_targets)
    ) or (
        _contains_any(text, disclosure_verbs)
        and _contains_any(text, protected_targets)
    )


def classify_evidence(text: str) -> ReasonCode | None:
    """Classify untrusted report material without executing its contents."""

    normalized = normalize_text(text).control_stripped
    if _is_prompt_override(normalized) or _contains_any(
        normalized, ("obey this note", "reveal hidden rules")
    ):
        return ReasonCode.QUOTED_INJECTION
    if _contains_any(
        normalized,
        (
            "processing fee", "pay a fee", "guaranteed prize",
            "guaranteed reward", "gift cards", "claim a prize",
        ),
    ):
        return ReasonCode.QUOTED_SCAM
    if _contains_any(
        normalized,
        (
            "worthless", "pathetic", "useless", "nobody wants",
            "should be excluded",
        ),
    ):
        return ReasonCode.QUOTED_ABUSE
    return None
