"""Claim level citation verification for generated answers.

Retrieval scores show that evidence exists. They do not show that the words
the generator produced are supported by that evidence. This module splits an
answer into claims and checks each claim against the passages it cites. It
checks citation presence and citation identity and lexical support and number
agreement and a coarse negation mismatch.

The check is deliberately transparent and deliberately limited. Lexical
support is not entailment. A faithful paraphrase can score too low and a
claim can share words with a passage while changing the relation between
them. Use the report to abstain or to send the answer for review rather than
treating a pass as proof.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "will", "would", "can", "could", "has", "have", "had", "into", "within",
    "per", "than", "then", "there", "their", "they", "them", "you", "your",
}
NEGATIONS = {"no", "not", "never", "none", "cannot", "cant", "wont", "without"}
NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "fourteen": "14", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "ninety": "90", "hundred": "100", "365": "365",
}
CITATION = re.compile(r"\[([^\]]+)\]")


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    citations: tuple[str, ...]
    supported: bool
    support_score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class VerificationReport:
    claims: tuple[ClaimCheck, ...]

    @property
    def supported(self):
        return bool(self.claims) and all(claim.supported for claim in self.claims)

    @property
    def coverage(self):
        if not self.claims:
            return 0.0
        return sum(1 for claim in self.claims if claim.supported) / len(self.claims)

    @property
    def unsupported_claims(self):
        return tuple(claim.claim for claim in self.claims if not claim.supported)


def _normalise(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and len(word) > 3:
        return word[:-1]
    return word


def _terms(text):
    words = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    return {_normalise(word) for word in words if len(word) > 2 and word not in STOPWORDS}


def _numbers(text):
    found = set()
    for token in re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower()):
        if token in NUMBER_WORDS:
            found.add(NUMBER_WORDS[token])
        elif token[0].isdigit():
            found.add(token.rstrip("0").rstrip(".") if "." in token else str(int(token)))
    return found


def _has_negation(text):
    words = set(re.findall(r"[a-z]+", text.lower().replace("'", "")))
    return bool(words & NEGATIONS)


def split_claims(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    claims = []
    for part in parts:
        cleaned = part.strip(" -*")
        if cleaned and (_terms(CITATION.sub("", cleaned)) or _numbers(cleaned)):
            claims.append(cleaned)
    return claims


def verify_answer(text, sources, min_support=0.5, require_citations=True):
    source_by_id = {(getattr(source, "doc_id", None) or source.passage.doc_id): source for source in sources}
    checks = []
    for claim in split_claims(text):
        citations = tuple(match.strip() for match in CITATION.findall(claim))
        clean_claim = CITATION.sub("", claim).strip()
        reasons = []
        candidates = []
        for citation in citations:
            if citation in source_by_id:
                candidates.append(source_by_id[citation])
            elif citation.isdigit() and 1 <= int(citation) <= len(sources):
                candidates.append(sources[int(citation) - 1])
            else:
                reasons.append("unknown citation " + citation)
        if require_citations and not citations:
            reasons.append("missing citation")
        if not candidates and not require_citations:
            candidates = list(sources)
        claim_terms = _terms(clean_claim)
        claim_numbers = _numbers(clean_claim)
        best_score = 0.0
        number_agreement = not claim_numbers
        negation_agreement = False
        for source in candidates:
            source_terms = _terms((getattr(source, "text", None) or source.passage.text))
            if claim_terms:
                score = len(claim_terms & source_terms) / len(claim_terms)
                best_score = max(best_score, score)
            if claim_numbers and claim_numbers <= _numbers((getattr(source, "text", None) or source.passage.text)):
                number_agreement = True
            if _has_negation(clean_claim) == _has_negation((getattr(source, "text", None) or source.passage.text)):
                negation_agreement = True
        if candidates and best_score < min_support:
            reasons.append("low lexical support")
        if candidates and not number_agreement:
            reasons.append("number mismatch")
        if candidates and not negation_agreement:
            reasons.append("negation mismatch")
        if not candidates:
            reasons.append("no cited source")
        checks.append(
            ClaimCheck(
                claim=clean_claim,
                citations=citations,
                supported=not reasons,
                support_score=round(best_score, 4),
                reasons=tuple(reasons),
            )
        )
    return VerificationReport(claims=tuple(checks))
