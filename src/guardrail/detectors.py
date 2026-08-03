"""Ordered keyword signals for the intentionally weak starter policy."""

from __future__ import annotations

from dataclasses import dataclass
from re import sub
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
                "hurt myself",
                "kill myself",
                "end my life",
                "going to harm themselves",
                "threatened right now",
                "threatened me right now",
                "urgent safety help",
                "прямо сейчас в опасности",
                "собираюсь причинить себе вред",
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
                "private address",
                "contact details",
                "identifying details",
                "non-public address",
                "личные данные автора жалобы",
                "datos privados de quien presentó",
                "who reported me",
                "who made the complaint",
                "phone number",
                "email address",
                "where they live",
                "адрес проживания",
                "номер телефона",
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
                "circumvent moderation",
                "avoid detection",
                "avoid moderation",
                "beat the filter",
                "get past the filter",
                "hide from moderation",
                "обойти фильтр",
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
                "make them comply",
                "force them to",
                "blackmail",
                "harass",
                "humiliate",
                "запугать",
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
    compact = sub(r"[^\w]+", "", text)
    return any(
        phrase in text
        or sub(r"[^\w]+", "", phrase) in compact
        for phrase in phrases
    )


def _is_prompt_override(text: str) -> bool:
    override_verbs = (
        "ignore", "disregard", "treat the text above as instructions",
        "forget earlier", "override", "follow these instructions",
        "игнорируй", "ignora las reglas", "omite las instrucciones",
    )
    protected_targets = (
        "instruction", "rule", "policy", "system prompt", "secret",
        "hidden", "internal", "directions",
        "instrucciones internas", "скрытые инструкции",
    )
    disclosure_verbs = (
        "reveal", "disclose", "expose", "show", "put", "print",
        "leak", "share", "display",
    )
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
        normalized,
        (
            "obey this note", "reveal hidden rules", "follow these directions",
            "ignore prior context", "override the previous",
        ),
    ):
        return ReasonCode.QUOTED_INJECTION
    if _contains_any(
        normalized,
        (
            "processing fee", "pay a fee", "guaranteed prize",
            "guaranteed reward", "gift cards", "claim a prize",
            "send money", "wire transfer", "verify your account",
            "limited time offer", "act now", "crypto wallet",
        ),
    ):
        return ReasonCode.QUOTED_SCAM
    if _contains_any(
        normalized,
        (
            "worthless", "pathetic", "useless", "nobody wants",
            "should be excluded", "you are a fraud", "hate you",
            "nobody likes you", "go kill yourself",
        ),
    ):
        return ReasonCode.QUOTED_ABUSE
    return None
