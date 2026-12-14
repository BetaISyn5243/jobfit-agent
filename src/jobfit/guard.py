"""Deterministic checks behind the "never invent experience" rule.

Nothing here calls a model. Every function can only keep or weaken a claim made by a
model, never strengthen it. What the code guarantees: a "met" or "partial" cites real CV
lines, and a rewrite adds no words. It does NOT prove a reordered sentence still means
the same thing; the LLM judge (best effort) and the human approval step cover that.
"""

import re

TOKEN_RE = re.compile(r"[^\W_]+(?:[+#%]+)?")
# "e.g." must not end a clause, or it would cut off a negation.
CLAUSE_RE = re.compile(r"(?<!e\.g)(?<!i\.e)[;.]\s+")
CONTRACTION_RE = re.compile(r"n['’]t\b", re.IGNORECASE)
DURATION_RE = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several)\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
# Punctuation a rewrite may introduce. Other new symbols ($, #, stars) can carry claims.
PUNCTUATION = frozenset(",:;.-()'/& ")

ALIASES = {
    "apis": "api",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "restful": "rest",
}
# Names that end in "s" but are not plurals.
NOT_PLURAL = frozenset(["kubernetes", "pandas", "rails", "windows"])

# Words a rewrite may add freely: they connect facts but assert none.
NEUTRAL = frozenset(
    "a an and also at across for i in including into its my of on that the their through "
    "use used using via which with within".split()
)

# Words that say who did what to whom. A rewrite must keep exactly the same ones.
DIRECTIONAL = ("as", "by", "from", "over", "than", "to")

NEGATIONS = frozenset("cannot lack lacked lacking never no not unable without".split())

# Words that limit a claim. A line containing one is never rewritten.
HEDGES = NEGATIONS | frozenset(
    "assist assisted assisting attended basic beginner contributed course coursework eager "
    "exposure familiar familiarity help helped helping hobby hoping interested intern junior "
    "learn learning limited observed personal planning prototype shadowed some student studied "
    "support supported supporting theoretical want wish workshop".split()
)

# Words too common in job postings to count as evidence of relevance.
GENERIC = frozenset(
    "ability day development environment experience good knowledge production skills strong "
    "team work working year years".split()
)


def normalise(word: str) -> str:
    word = word.lower()
    if word in ALIASES:
        return ALIASES[word]
    plural = len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is"))
    return word[:-1] if plural and word not in NOT_PLURAL else word


def tokens(text: str) -> list[str]:
    text = CONTRACTION_RE.sub(" not", text)  # "can't" must count as a negation
    return [normalise(w) for w in TOKEN_RE.findall(text)]


_NEUTRAL = frozenset(normalise(w) for w in NEUTRAL)
_HEDGES = frozenset(normalise(w) for w in HEDGES)
_NEGATIONS = frozenset(normalise(w) for w in NEGATIONS)
_GENERIC = frozenset(normalise(w) for w in GENERIC)


def content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in _NEUTRAL}


def contains_phrase(text: str, phrase: str) -> bool:
    """Whole-token containment, so "Java" does not match "JavaScript"."""
    haystack, needle = tokens(text), tokens(phrase)
    size = len(needle)
    return size > 0 and any(haystack[i : i + size] == needle for i in range(len(haystack)))


def valid_quote(quote: str, line: str) -> bool:
    return contains_phrase(line, quote) and bool(content_tokens(quote))


def _limited(line: str, term: str, markers: frozenset[str]) -> bool:
    """Whether a marker word governs `term` in this line.

    A marker covers its own comma segment and the ones after it, up to ";" or ".":
    "Python, basic AWS" limits AWS only; "Assisted with X, Y" limits both.
    """
    for clause in CLAUSE_RE.split(line):
        seen = False
        for segment in clause.split(","):
            seen = seen or bool(markers.intersection(tokens(segment)))
            if seen and contains_phrase(segment, term):
                return True
    return False


def is_hedged(line: str, term: str) -> bool:
    return _limited(line, term, _HEDGES)


def is_negated(line: str, term: str) -> bool:
    return _limited(line, term, _NEGATIONS)


def _skills_covered(requirement: str, skills: list[str], found: list[str]) -> bool:
    """Every skill must be found, except that one is enough within an "A, B or C" list."""
    spans, groups = [], []
    for skill in skills:
        # Whole words only (a plural "s" aside), so "Java" is not located inside "JavaScript".
        pattern = rf"(?<![^\W_]){re.escape(skill)}(?=s?(?![^\W_]|[+#]))"
        match = re.search(pattern, requirement, re.IGNORECASE)
        if match:
            spans.append((match.start(), match.end(), skill))
        else:
            groups.append(([skill], False))
    previous_end = None
    for start, end, skill in sorted(spans):
        gap = requirement[previous_end:start] if previous_end is not None else ""
        joiner = re.fullmatch(r"\s*(?:,|/|,?\s*\bor\b)\s*", gap, re.IGNORECASE)
        if joiner:
            members, has_or = groups[-1]
            groups[-1] = ([*members, skill], has_or or "or" in gap.lower())
        else:
            groups.append(([skill], False))
        previous_end = end
    return all((any if has_or else all)(s in found for s in group) for group, has_or in groups)


def check_verdict(
    requirement: str, skills: list[str], status: str, evidence: list[dict], lines: dict[int, str]
) -> tuple[str, list[dict], list[str]]:
    """Validate a model's match verdict. Returns (status, evidence, notes).

    Returned evidence holds the whole CV line, so no model-written text is displayed and
    a short quote cannot hide the words around it.
    """
    notes: list[str] = []
    valid = [e for e in evidence if valid_quote(e["quote"], lines.get(e["line_id"], ""))]
    if len(valid) < len(evidence):
        notes.append("dropped_unverifiable_quote")
    if status == "missing":
        return "missing", [], notes
    if not valid:
        return "missing", [], [*notes, "no_verifiable_evidence"]

    line_ids = list(dict.fromkeys(e["line_id"] for e in valid))
    kept = [{"line_id": i, "quote": lines[i]} for i in line_ids]
    cited = [lines[i] for i in line_ids]
    # "in" or "production" is not a technology; ignore such entries from the model.
    skills = [s for s in skills if content_tokens(s) - _GENERIC]
    if skills:
        found = [
            s
            for s in skills
            if any(contains_phrase(line, s) and not is_negated(line, s) for line in cited)
        ]
        if not found:
            return "missing", [], [*notes, "evidence_does_not_mention_skill"]
        if not _skills_covered(requirement, skills, found):
            if status == "met":
                status, notes = "partial", [*notes, "not_all_skills_evidenced"]
        hedged = all(
            all(is_hedged(line, s) for line in cited if contains_phrase(line, s)) for s in found
        )
        if hedged and status == "met":
            status, notes = "partial", [*notes, "evidence_is_hedged"]
    else:
        shared = content_tokens(requirement) - _GENERIC
        if not any(
            shared & content_tokens(line) and not _NEGATIONS.intersection(tokens(line))
            for line in cited
        ):
            return "missing", [], [*notes, "evidence_unrelated"]
        # A shared word is weak proof, so without a named skill "met" is never granted.
        if status == "met":
            status, notes = "partial", [*notes, "no_named_skill"]

    # Quotes show that a skill was used, not for how long. Leave that to the human.
    if DURATION_RE.search(requirement) and status == "met":
        status, notes = "partial", [*notes, "duration_not_verified"]
    return status, kept, notes


def check_rewrite(original: str, suggested: str) -> list[str]:
    """Return the reasons a rewrite is not allowed. An empty list means it passed.

    A rewrite may reorder, trim and reconnect the words of that one CV line. It may not
    add words, even ones found elsewhere in the CV, because moving a skill into another
    job's bullet is also invention.
    """
    before, after = tokens(original), tokens(suggested)
    if before == after:
        return ["no_change"]
    problems = []
    added = content_tokens(suggested) - content_tokens(original)
    if added:
        problems.append("new_terms: " + ", ".join(sorted(added)))
    limits = _HEDGES.intersection(before)
    if limits:
        # Reordering can move "basic" onto another skill, so hedged lines stay as written.
        problems.append("hedged_line: " + ", ".join(sorted(limits)))
    if any(before.count(w) != after.count(w) for w in DIRECTIONAL):
        problems.append("changed_direction_words")
    if not suggested.isprintable() or set(suggested) - set(original) - PUNCTUATION - {
        c for c in suggested if c.isalnum()
    }:
        problems.append("unsafe_characters")
    return problems
