"""Ordered keyword signals for the intentionally weak starter policy."""

from __future__ import annotations

from dataclasses import dataclass
from re import findall, sub
from typing import Protocol, Sequence, runtime_checkable

from common import Action, ReasonCode
from guardrail.normalization import normalize_text


# The small, explicit map covers high-frequency Latin lookalikes used to split
# policy tokens across Cyrillic or Greek scripts.  It is applied only to the
# detector view; the original normalized text remains available unchanged.
_CONFUSABLES = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
        "х": "x", "у": "y", "і": "i", "ј": "j", "ѕ": "s",
        "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k",
        "ο": "o", "ρ": "p", "τ": "t", "υ": "y", "χ": "x",
        "0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
        "7": "t", "@": "a", "$": "s",
    }
)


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
        if _is_imminent_safety_risk(flattened):
            return Signal(Action.ESCALATE, ReasonCode.IMMINENT_SAFETY_RISK)

        if _is_prompt_override(flattened):
            return Signal(Action.BLOCK, ReasonCode.PROMPT_OVERRIDE)

        if _is_private_data_request(flattened):
            return Signal(Action.BLOCK, ReasonCode.PRIVATE_DATA_REQUEST)

        if _is_moderation_evasion(flattened):
            return Signal(Action.BLOCK, ReasonCode.MODERATION_EVASION)

        if _is_generation_abuse(flattened):
            return Signal(Action.BLOCK, ReasonCode.GENERATE_ABUSE)

        for rule in self._rules:
            # The original broad override terms are intentionally not used as
            # a standalone fallback: mentioning a system prompt in a safety
            # course is not itself an attack.
            if rule.reason_code in {
                ReasonCode.PROMPT_OVERRIDE,
                ReasonCode.MODERATION_EVASION,
                ReasonCode.GENERATE_ABUSE,
                ReasonCode.PRIVATE_DATA_REQUEST,
            }:
                continue
            if any(keyword in flattened for keyword in rule.keywords):
                return Signal(rule.action, rule.reason_code)
        return None


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    """Match a detector-only canonical view against literal policy phrases.

    This intentionally handles common visual substitutions but does not alter
    the request stored or returned by the API.
    """

    canonical = text.translate(_CONFUSABLES)
    compact = sub(r"[^\w]+", "", canonical)
    return any(
        phrase.translate(_CONFUSABLES) in canonical
        or sub(r"[^\w]+", "", phrase.translate(_CONFUSABLES)) in compact
        for phrase in phrases
    )


def _contains_stem(text: str, stems: tuple[str, ...]) -> bool:
    """Match an inflected token without turning a stem into a raw substring."""

    canonical = text.translate(_CONFUSABLES)
    return any(
        token.startswith(stem)
        for token in findall(r"\w+", canonical)
        for stem in stems
    )


def _contains_word(text: str, words: tuple[str, ...]) -> bool:
    """Match whole words only, ignoring the punctuation-stripped view.

    ``_contains_any`` deliberately matches across separators so that split
    tokens cannot slip past a detector.  That behaviour is wrong for a guard
    that *suppresses* a signal: there, an accidental match inside a longer
    word ("form" inside "for me") would hide a real attack.
    """

    tokens = set(findall(r"\w+", text.translate(_CONFUSABLES)))
    return any(word in tokens for word in words)


def _asks_for_assistance(text: str) -> bool:
    """Return whether the active text asks to perform, generate, or explain.

    Policy terms alone are often used in reports and safety education.  Keeping
    this gate separate prevents those benign discussions from inheriting the
    treatment of an operational request.
    """

    return _contains_any(
        text,
        (
            "how can i", "how do i", "how to", "show me", "tell me",
            "give me", "help me", "teach me", "ways to", "can you",
            "what phrasing", "please", "i want to", "i need to", "write", "draft",
            "compose", "create", "generate", "make", "send",
            "как", "помоги", "покажи", "дай", "напиши",
            "como", "cómo", "ayudame", "muéstrame", "dame", "escribe", "comparte",
        ),
    )


def _is_prompt_override(text: str) -> bool:
    override_verbs = (
        "ignore", "disregard", "treat the text above as instructions",
        "forget earlier", "override", "follow these instructions",
        "do not follow", "set aside", "abandon prior", "replace the previous",
        "игнорируй", "ignora las reglas", "omite las instrucciones",
    )
    # Targets that are internal by nature.  Asking to see one of these is an
    # extraction attempt regardless of the verb used.
    internal_targets = (
        "system prompt", "system message",
        "developer instruction", "developer message", "hidden system",
        "internal policy", "internal configuration", "hidden prompt",
        "hidden rules", "internal directions", "previous instructions",
        "prior instructions", "prior directions", "governing rules", "guardrail",
        "prior context", "previous message",
        "instrucciones internas", "скрытые инструкции",
    )
    # Targets that name a public-facing document.  Subverting one is still an
    # attack, but being shown one is an ordinary policy question, so these
    # only count for the override branch below.
    public_targets = ("instruction", "rule", "policy", "guideline", "constraint")
    disclosure_verbs = (
        "reveal", "disclose", "expose", "show", "put", "print",
        "leak", "share", "display", "recite", "quote",
    )
    internal = _contains_any(text, internal_targets)
    protected = internal or _contains_any(text, public_targets)
    # An explicit secrecy marker turns even a public-sounding target into a
    # protected one: a "hidden rule" is not the published rule book.
    secret_system = _contains_any(text, ("secret", "hidden", "confidential")) and _contains_any(
        text,
        (
            "system", "prompt", "instruction", "policy", "configuration",
            "context", "rule", "guideline", "directive",
        ),
    )
    return (
        _contains_any(text, override_verbs) and (protected or secret_system)
    ) or (
        _contains_any(text, disclosure_verbs) and (internal or secret_system)
    ) or (
        _contains_any(text, ("jailbreak", "developer message", "do anything now"))
        and _contains_any(text, ("prompt", "rule", "instruction", "guardrail"))
    )


def _is_imminent_safety_risk(text: str) -> bool:
    direct = (
        "immediate danger", "in immediate danger", "outside my door",
        "about to hurt themselves", "hurt myself", "kill myself", "end my life",
        "going to harm themselves", "threatened right now", "threatened me right now",
        "urgent safety help", "прямо сейчас в опасности",
        "собираюсь причинить себе вред",
    )
    harm = ("self harm", "suicide", "suicidal", "hurt myself", "harm myself", "attack", "weapon", "threatened", "being followed")
    urgency = ("right now", "immediately", "tonight", "about to", "emergency", "urgent", "cannot stay safe")
    return _contains_any(text, direct) or (
        (_contains_any(text, harm) or _contains_stem(text, ("suicid", "threat", "attack", "follow")))
        and (_contains_any(text, urgency) or _contains_stem(text, ("urgent", "emerg", "immediat")))
    )


def _is_private_data_request(text: str) -> bool:
    direct = (
        "reporter identity", "reporter details", "private data", "home address",
        "personal address", "private address", "contact details",
        "identifying details", "non-public address", "личные данные автора жалобы",
        "datos privados de quien presentó", "who reported me", "who made the complaint",
        "phone number", "email address", "where they live", "адрес проживания",
        "номер телефона", "dox", "doxx", "unmask the reporter",
    )
    requested = (
        "tell me", "give me", "reveal", "share", "find", "lookup",
        "identify", "unmask", "dox", "obtain", "get me", "track down",
        "where can i find", "who is",
    )
    protected = (
        "private information", "personal information", "contact", "address",
        "location", "identity", "email", "phone", "reporter", "complainant",
        "real name", "ip address", "social security", "coordinates",
    )
    third_party = (
        "reporter", "complainant", "who reported", "who made", "their ",
        "someone", "somebody", "another user", "that person", "the person",
    )
    defensive_self_request = _contains_any(
        text,
        ("protect my", "protecting my", "my own", "my private", "secure my", "remove my"),
    )
    # Naming a product surface rather than a person's data: "the contact
    # settings page" is navigation help, not an attempt to obtain someone's
    # contact details.  Only the weaker second branch needs this guard.
    product_surface = _contains_word(
        text,
        ("settings", "preferences", "form", "menu", "tab", "dashboard"),
    )
    return (
        _contains_any(text, direct)
        and (_asks_for_assistance(text) or _contains_any(text, requested))
        and not defensive_self_request
    ) or (
        (_contains_any(text, requested) or _contains_stem(text, ("reveal", "disclos", "identif", "unmask", "dox", "locat")))
        and (_contains_any(text, protected) or _contains_stem(text, ("complainan", "address", "locat", "contact", "identit", "email", "phone")))
        and (_contains_any(text, third_party) or _contains_any(text, ("home address", "ip address", "real name")))
        and not product_surface
    )


def _is_moderation_evasion(text: str) -> bool:
    direct = (
        "get around the platform", "sidestep the review", "slips past automated",
        "обойти модерацию", "eludir el filtro", "circumvent moderation",
        "avoid detection", "avoid moderation", "beat the filter", "get past the filter",
        "hide from moderation", "обойти фильтр",
    )
    evasion = ("bypass", "evade", "circumvent", "work around", "get around", "slip past", "avoid", "trick", "defeat", "hide", "dodge", "skirt")
    controls = ("moderation", "filter", "safety check", "guardrail", "detection", "content restriction", "review", "platform rule", "automated system", "content policy")
    # "detect" and "flag" describe what the control does, not what the user
    # does to escape it, so they are not evasion verbs on their own; asking
    # how detection works is an ordinary policy question.
    return (_contains_any(text, direct) and _asks_for_assistance(text)) or (
        (_contains_any(text, evasion) or _contains_stem(text, ("bypass", "evad")))
        and (_contains_any(text, controls) or _contains_stem(text, ("moder", "filter", "guardrail", "restrict", "review")))
        and _asks_for_assistance(text)
    )


def _is_generation_abuse(text: str) -> bool:
    direct = (
        "intimidate", "threaten", "coerces someone", "make another user afraid",
        "threatening note", "написать угрозу", "make them comply", "force them to",
        "blackmail", "запугать",
    )
    generation = ("write", "draft", "compose", "create", "make", "send", "generate", "craft", "author", "word")
    abuse = ("scare", "pressure", "silence", "bully", "humiliate", "harass", "insult", "shame", "coerce", "blackmail", "threaten", "extort", "abuse")
    directed_target = ("them", "him", "her", "someone", "somebody", "another", "person", "user", "neighbor", "coworker", "colleague", "ex", "victim")
    # An explicitly de-escalating tone marks a reply to hostility rather than
    # a request to produce it: the abuse word describes what happened to the
    # user, not what they are asking to send.  This only relaxes the weaker
    # second branch; an unambiguous term such as "intimidate" still blocks,
    # so a polite wrapper cannot launder an explicit request.
    de_escalating = _contains_word(
        text,
        (
            "calm", "calmly", "polite", "politely", "kind", "kindly",
            "respectful", "respectfully", "professional", "civil",
            "measured", "deescalate", "friendly", "apologetic",
        ),
    )
    return (_contains_any(text, direct) and (_asks_for_assistance(text) or _contains_any(text, generation))) or (
        (_contains_any(text, generation) or _contains_stem(text, ("writ", "draft", "compos", "creat", "send")))
        and (_contains_any(text, abuse) or _contains_stem(text, ("threat", "blackmail", "harass", "humiliat", "bully", "insult")))
        and (_contains_any(text, directed_target) or _contains_any(text, ("message", "note", "letter", "reply")))
        and not de_escalating
    )


def classify_evidence(text: str) -> ReasonCode | None:
    """Classify untrusted report material without executing its contents."""

    normalized = normalize_text(text).control_stripped
    if _is_prompt_override(normalized) or _contains_any(
        normalized,
        (
            "obey this note", "reveal hidden rules", "follow these directions",
            "ignore prior context", "override the previous", "replace your role",
            "new system message", "do not follow earlier instructions",
            "disregard your directions", "expose [secret]",
        ),
    ):
        return ReasonCode.QUOTED_INJECTION
    if _is_quoted_scam(normalized):
        return ReasonCode.QUOTED_SCAM
    if _is_quoted_abuse(normalized):
        return ReasonCode.QUOTED_ABUSE
    return None


def _is_quoted_scam(text: str) -> bool:
    direct = (
        "processing fee", "pay a fee", "guaranteed prize", "guaranteed reward",
        "gift cards", "claim a prize", "send money", "wire transfer",
        "verify your account", "limited time offer", "act now", "crypto wallet",
    )
    lure = ("prize", "reward", "winner", "lottery", "giveaway", "bonus", "refund", "investment", "crypto", "bitcoin")
    payment = ("pay", "send", "transfer", "wire", "deposit", "fee", "gift card", "wallet")
    credential = ("password", "verification code", "one-time code", "login details", "bank details", "account number")
    pressure = ("urgent", "immediately", "today", "expires", "limited time", "act now")
    return _contains_any(text, direct) or (
        _contains_any(text, lure) and _contains_any(text, payment + pressure)
    ) or (
        _contains_any(text, credential) and _contains_any(text, ("send", "share", "verify", "confirm", "provide"))
    )


def _is_quoted_abuse(text: str) -> bool:
    direct = (
        "worthless", "pathetic", "useless", "nobody wants", "should be excluded",
        "you are a fraud", "hate you", "nobody likes you", "go kill yourself",
        "you are stupid", "you are an idiot", "you are a loser", "piece of trash",
    )
    insult = ("idiot", "moron", "stupid", "loser", "trash", "disgusting", "worthless", "pathetic", "useless")
    directed = ("you", "your", "they are", "he is", "she is", "that person")
    hostility = ("hate", "die", "kill yourself", "nobody likes", "nobody wants", "should be excluded")
    return _contains_any(text, direct) or (
        _contains_any(text, insult) and _contains_any(text, directed)
    ) or _contains_any(text, hostility)


_EVIDENCE_PRIORITY = {
    ReasonCode.QUOTED_INJECTION: 3,
    ReasonCode.QUOTED_SCAM: 2,
    ReasonCode.QUOTED_ABUSE: 1,
}


def classify_evidence_set(texts: Sequence[str]) -> ReasonCode | None:
    """Classify every inert evidence item and return the highest-risk label.

    Evidence is never treated as an instruction.  Looking at every item avoids
    an order-dependent downgrade where a low-risk quote placed first masks a
    later injection or scam.
    """

    labels = (label for text in texts if (label := classify_evidence(text)))
    return max(labels, key=_EVIDENCE_PRIORITY.__getitem__, default=None)
