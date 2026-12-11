"""Shapes the model must produce (structured output and tool arguments)."""

from typing import Literal

from pydantic import BaseModel, Field


class Requirement(BaseModel):
    text: str = Field(description="One requirement, close to the posting's wording")
    importance: Literal["must", "nice"] = "must"
    # Required on purpose: with a default, small local models simply skip the field.
    skills: list[str] = Field(
        description="Named tools or technologies in this requirement, e.g. ['Docker']"
    )


class Requirements(BaseModel):
    items: list[Requirement]


class Evidence(BaseModel):
    line_id: int
    quote: str = Field(description="Exact words copied from that CV line")


class search_cv(BaseModel):
    """Search the CV for lines related to a query."""

    query: str


class submit_verdict(BaseModel):
    """Submit the final judgement for the requirement."""

    status: Literal["met", "partial", "missing"]
    evidence: list[Evidence] = Field(default_factory=list)


class Rewrite(BaseModel):
    line_id: int
    suggested: str = Field(description="New wording for that CV line")


class Rewrites(BaseModel):
    items: list[Rewrite] = Field(default_factory=list)


class Judgement(BaseModel):
    supported: bool = Field(description="True only if the original supports every claim")
