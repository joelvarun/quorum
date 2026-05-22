"""Answer clustering for fuzzy matching in self-consistency voting."""

import re
from collections import defaultdict


class AnswerClusterer:
    """Groups semantically equivalent answers into canonical forms.

    Handles common LLM output variations: extra whitespace, trailing punctuation,
    numeric format differences (42 vs 42.0 vs 42.00), and wrapper phrases
    like "the answer is 42".

    Parameters
    ----------
    numeric_mode : bool
        If True, attempt to parse answers as numbers and cluster by numeric
        equality. Default True.
    strip_wrappers : bool
        If True, strip common wrapper phrases before comparison. Default True.
    """

    WRAPPER_PATTERNS = [
        re.compile(r"^(?:the\s+)?answer\s+is[:\s]+(.+)$", re.IGNORECASE),
        re.compile(r"^(?:therefore|thus|hence|so)[,:\s]+(.+)$", re.IGNORECASE),
        re.compile(r"^(.+?)\s*\.$", re.IGNORECASE),
        re.compile(r"^[\"'](.+?)[\"']$"),
    ]

    def __init__(self, numeric_mode: bool = True, strip_wrappers: bool = True):
        self.numeric_mode = numeric_mode
        self.strip_wrappers = strip_wrappers
        self._canonical_map: dict[str, str] = {}

    def canonicalize(self, answer: str) -> str:
        """Reduce an answer to its canonical form."""
        text = answer.strip()

        if self.strip_wrappers:
            text = self._strip_wrappers(text)

        text = text.strip()

        if self.numeric_mode:
            numeric = self._try_parse_number(text)
            if numeric is not None:
                if numeric == int(numeric):
                    return str(int(numeric))
                return str(numeric)

        return text.lower().strip()

    def cluster(self, answers: list[str]) -> dict[str, int]:
        """Cluster a list of raw answers and return canonical vote counts."""
        counts: dict[str, int] = defaultdict(int)
        for answer in answers:
            canonical = self.canonicalize(answer)
            counts[canonical] += 1
        return dict(counts)

    def _strip_wrappers(self, text: str) -> str:
        for pattern in self.WRAPPER_PATTERNS:
            match = pattern.match(text)
            if match:
                text = match.group(1).strip()
        return text

    def _try_parse_number(self, text: str) -> float | None:
        cleaned = text.replace(",", "").replace("$", "").replace("%", "").strip()
        try:
            return float(cleaned)
        except (ValueError, OverflowError):
            return None
