"""Final markdown report, built by code.

The only model-written strings in it are requirement texts (escaped) and approved rewrites.
"""

import re

MARKS = {"met": "Met", "partial": "Partial", "missing": "Gap"}


def _escape(text: str) -> str:
    return re.sub(r"([<\[\]`*])", r"\\\1", text)


def render(requirements: list[dict], matches: list[dict], suggestions: list[dict]) -> str:
    by_id = {r["id"]: r for r in requirements}
    out = ["# Job fit report", ""]
    if not requirements:
        out += ["No requirements could be extracted from the posting.", ""]
    for title, statuses in (("Matches", ("met", "partial")), ("Gaps", ("missing",))):
        out += [f"## {title}", ""]
        chosen = [m for m in matches if m["status"] in statuses]
        if not chosen:
            out.append("None.")
        for match in chosen:
            requirement = by_id[match["requirement_id"]]
            out.append(
                f"- **{MARKS[match['status']]}** ({requirement['importance']}): "
                f"{_escape(requirement['text'])}"
                + ("" if requirement["grounded"] else " [reworded by the model]")
            )
            out += [f'  - CV line {e["line_id"]}: "{e["quote"]}"' for e in match["evidence"]]
        out.append("")
    out += ["## Approved wording changes", ""]
    if not suggestions:
        out.append("None.")
    for item in suggestions:
        out += [
            f"- CV line {item['line_id']}",
            f"  - Before: {item['original']}",
            f"  - After: {item['suggested']}",
        ]
    out += ["", "Gaps are listed as gaps on purpose: do not add them to your CV unless true."]
    return "\n".join(out) + "\n"
