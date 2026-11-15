"""find_sensitive(text): reasons this text must never be stored (empty list = OK to store).

Rules: VTU USN, card numbers (Luhn), Aadhaar-shaped numbers, bank account numbers (digits near
an account/bank word), IFSC, PAN, passwords with a value, PIN/OTP/CVV with digits, API keys or
tokens, and any other long digit run (11-18 digits). A 10-digit phone number is allowed.
The whole save is refused: we never store a "redacted" copy.
"""

from __future__ import annotations

import re

_USN = re.compile(r"\b[1-4][a-z]{2}\d{2}[a-z]{2,3}\d{3}\b", re.I)
_CARDISH = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_AADHAAR = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_DIGIT_RUN = re.compile(r"(?<!\d)\d{9,18}(?!\d)")
_BANK_WORD = re.compile(r"\b(?:account|acct|a/c|bank|ifsc|savings)\b", re.I)
_IFSC = re.compile(r"\b[a-z]{4}0[a-z0-9]{6}\b", re.I)
_PAN = re.compile(r"\b[a-z]{5}\d{4}[a-z]\b", re.I)
_PASSWORD = re.compile(
    r"\b(?:passwords?|passwd|passcode|pwd|login(?:\s+details)?)\b\s*(?:for\s+\S+\s+)?"
    r"(?:is|:|=|-)\s*\S+",
    re.I,
)
_PIN = re.compile(
    r"\b(?:upi\s+pin|m?pin|otp|cvv|cvc)\b\s*(?:code|number|no\.?)?\s*(?:is|:|=|-)?\s*\d{3,8}\b",
    re.I,
)
_TOKEN = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"xox[abpr]-[A-Za-z0-9-]{10,})"
    r"|\b(?:api|secret|access)[\s_-]*(?:key|token)\b\s*(?:is|:|=)\s*\S{8,}",
    re.I,
)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def find_sensitive(text: str) -> list[str]:
    reasons: list[str] = []

    def add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    if _USN.search(text):
        add("a VTU USN")
    for m in _CARDISH.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            add("a card number")
    if "a card number" not in reasons and _AADHAAR.search(text):
        add("an Aadhaar number")
    if _IFSC.search(text):
        add("an IFSC code")
    if _PAN.search(text):
        add("a PAN")
    if _PASSWORD.search(text):
        add("a password")
    if _PIN.search(text):
        add("a PIN/OTP/CVV")
    if _TOKEN.search(text):
        add("an API key or token")
    for m in _DIGIT_RUN.finditer(text):
        run = m.group(0)
        if _BANK_WORD.search(text):
            add("a bank account number")
        elif len(run) == 10 and run[0] in "6789":
            continue  # Indian mobile number
        elif len(run) >= 11 and not reasons:
            add("a long ID or account number")
    return reasons


def refusal(reasons: list[str]) -> str:
    return (
        f"I won't save that: it looks like it contains {', '.join(reasons)}. I never store IDs, "
        "card or bank numbers, or passwords. Nothing was saved."
    )


class SensitiveDataError(ValueError):
    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__(refusal(reasons))


def check_safe_to_store(text: str) -> None:
    if reasons := find_sensitive(text):
        raise SensitiveDataError(reasons)
