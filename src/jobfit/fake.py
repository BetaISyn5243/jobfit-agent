"""A deterministic stand-in model for tests, CI and the offline demo.

It implements the two methods the graph uses: `with_structured_output` and `bind_tools`.
It is keyword matching, not intelligence; do not judge output quality with it.
"""

import json
import re

from langchain_core.messages import AIMessage, ToolMessage

from . import schemas
from .guard import contains_phrase

KNOWN_SKILLS = (
    "Python FastAPI LangChain LangGraph Docker Kubernetes PostgreSQL AWS embeddings".split()
)


class _Runnable:
    def __init__(self, function):
        self.invoke = function


class FakeModel:
    def with_structured_output(self, schema):
        return _Runnable(lambda messages: self.structured(schema, json.loads(messages[1].content)))

    def bind_tools(self, tools):
        return _Runnable(self.tool_turn)

    def structured(self, schema, payload: dict):
        if schema is schemas.Requirements:
            return self.requirements(payload["job_posting"])
        if schema is schemas.Rewrites:
            return self.rewrites(payload["cv_lines"])
        return schemas.Judgement(supported=True)

    def requirements(self, posting: str) -> schemas.Requirements:
        items, importance = [], None
        for line in posting.splitlines():
            heading = line.strip().lower()
            if heading.startswith("requirements"):
                importance = "must"
            elif heading.startswith("nice to have"):
                importance = "nice"
            elif importance and line.startswith("- "):
                text = line[2:].strip()
                skills = [s for s in KNOWN_SKILLS if contains_phrase(text, s)]
                items.append(schemas.Requirement(text=text, importance=importance, skills=skills))
        return schemas.Requirements(items=items)

    def rewrites(self, cv_lines: list[dict]) -> schemas.Rewrites:
        """Move a trailing "with X" / "in X" to the front: reorders words, adds none."""
        items = []
        for line in cv_lines:
            found = re.fullmatch(r"(Built|Packaged) (.+?) (with|in) (\w+)(.*)", line["text"])
            if found:
                verb, what, preposition, tool, rest = found.groups()
                suggested = f"{preposition.title()} {tool}, {verb.lower()} {what}{rest}"
                items.append(schemas.Rewrite(line_id=line["line_id"], suggested=suggested))
        return schemas.Rewrites(items=items)

    def tool_turn(self, messages: list) -> AIMessage:
        payload = json.loads(messages[1].content)
        results = [m for m in messages if isinstance(m, ToolMessage)]
        if not results:
            query = " ".join(payload["skills"]) or payload["requirement"]
            return _call("search_cv", {"query": query})
        evidence = []
        for hit in json.loads(results[-1].content):
            for skill in payload["skills"]:
                if contains_phrase(hit["text"], skill):
                    evidence.append({"line_id": hit["line_id"], "quote": skill})
        status = "met" if evidence else "missing"
        return _call("submit_verdict", {"status": status, "evidence": evidence[:3]})


def _call(name: str, args: dict) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])
