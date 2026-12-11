"""The LangGraph pipeline: extract -> match -> suggest -> verify -> approve -> report."""

import json
from typing import TypedDict

from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from . import guard, prompts, report, schemas
from .cv import CVIndex, split_lines
from .tracing import Tracer

MAX_TOOL_ROUNDS = 4
MAX_REQUIREMENTS = 20


class State(TypedDict, total=False):
    job_text: str
    cv_text: str
    requirements: list[dict]
    matches: list[dict]
    proposed: list[dict]
    suggestions: list[dict]
    rejected: list[dict]
    approved: bool
    accepted_ids: list[int]
    report: str


def _thread(config: RunnableConfig) -> str:
    return config["configurable"]["thread_id"]


def _messages(system: str, payload: dict) -> list:
    return [SystemMessage(system), HumanMessage(json.dumps(payload, ensure_ascii=False))]


def build_graph(
    model,
    embeddings: Embeddings | None,
    tracer: Tracer,
    checkpointer,
    use_judge: bool = True,
):
    def ask(thread_id: str, schema, system: str, payload: dict):
        with tracer.span(thread_id, "llm_call", schema=schema.__name__):
            result = model.with_structured_output(schema).invoke(_messages(system, payload))
        if result is None:
            raise ValueError(f"model returned no {schema.__name__}")
        return result

    def extract(state: State, config: RunnableConfig) -> State:
        found = ask(
            _thread(config),
            schemas.Requirements,
            prompts.EXTRACT,
            {"job_posting": state["job_text"]},
        )
        requirements = []
        for number, item in enumerate(found.items[:MAX_REQUIREMENTS], start=1):
            # One printable line: model text must not be able to forge report structure.
            text = " ".join("".join(c for c in item.text if c.isprintable() or c.isspace()).split())
            skills = [s for s in item.skills if guard.contains_phrase(text, s)]
            grounded = guard.content_tokens(text) <= guard.content_tokens(state["job_text"])
            requirements.append(
                {
                    "id": number,
                    "text": text,
                    "importance": item.importance,
                    "skills": skills,
                    "grounded": grounded,
                }
            )
        return {"requirements": requirements}

    def match_one(thread_id: str, requirement: dict, index: CVIndex) -> dict:
        """Tool-calling loop. Ends on submit_verdict; anything else ends as a gap."""
        tool_model = model.bind_tools([schemas.search_cv, schemas.submit_verdict])
        messages = _messages(
            prompts.MATCH,
            {"requirement": requirement["text"], "skills": requirement["skills"]},
        )
        verdict = None
        for _ in range(MAX_TOOL_ROUNDS):
            with tracer.span(thread_id, "llm_call", schema="tools"):
                reply = tool_model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                messages.append(HumanMessage("Call search_cv or submit_verdict."))
                continue
            for call in reply.tool_calls:
                try:
                    if call["name"] == "search_cv":
                        query = schemas.search_cv(**call["args"]).query
                        hits = index.search(query)
                        content = json.dumps(hits, ensure_ascii=False)
                        tracer.event(thread_id, "tool_call", tool="search_cv", hits=len(hits))
                    elif call["name"] == "submit_verdict":
                        verdict = schemas.submit_verdict(**call["args"])
                        content = "received"
                        tracer.event(thread_id, "tool_call", tool="submit_verdict")
                    else:
                        content = "unknown tool"
                except ValidationError as error:
                    content = f"invalid arguments: {error.error_count()} error(s)"
                    tracer.event(thread_id, "tool_error", tool=call["name"])
                messages.append(ToolMessage(content, tool_call_id=call["id"]))
            if verdict:
                break

        claimed = verdict.status if verdict else "missing"
        evidence = [e.model_dump() for e in verdict.evidence] if verdict else []
        status, evidence, notes = guard.check_verdict(
            requirement["text"], requirement["skills"], claimed, evidence, index.lines
        )
        if not verdict:
            notes.append("no_verdict")
        if notes:
            tracer.event(
                thread_id,
                "guard_verdict",
                requirement_id=requirement["id"],
                claimed=claimed,
                final=status,
                notes=notes,
            )
        return {
            "requirement_id": requirement["id"],
            "status": status,
            "evidence": evidence,
            "notes": notes,
        }

    def match(state: State, config: RunnableConfig) -> State:
        index = CVIndex(split_lines(state["cv_text"]), embeddings)
        thread_id = _thread(config)
        return {"matches": [match_one(thread_id, r, index) for r in state["requirements"]]}

    def suggest(state: State, config: RunnableConfig) -> State:
        lines = split_lines(state["cv_text"])
        cited = sorted({e["line_id"] for m in state["matches"] for e in m["evidence"]})
        if not cited:
            return {"proposed": []}
        met = {m["requirement_id"] for m in state["matches"] if m["status"] != "missing"}
        result = ask(
            _thread(config),
            schemas.Rewrites,
            prompts.SUGGEST,
            {
                # Gaps are deliberately left out: the model is never shown what to fake.
                "requirements": [r["text"] for r in state["requirements"] if r["id"] in met],
                "cv_lines": [{"line_id": i, "text": lines[i]} for i in cited],
            },
        )
        return {"proposed": [r.model_dump() for r in result.items]}

    def verify(state: State, config: RunnableConfig) -> State:
        thread_id = _thread(config)
        lines = split_lines(state["cv_text"])
        cited = {e["line_id"] for m in state["matches"] for e in m["evidence"]}
        accepted, rejected, seen = [], [], set()
        for item in state["proposed"]:
            line_id, text = item["line_id"], item["suggested"].strip()
            if line_id not in cited:
                problems = ["line_not_cited_as_evidence"]
            elif line_id in seen:
                problems = ["duplicate_line"]
            else:
                problems = guard.check_rewrite(lines[line_id], text)
            if not problems and use_judge:
                try:
                    verdict = ask(
                        thread_id,
                        schemas.Judgement,
                        prompts.JUDGE,
                        {"original": lines[line_id], "rewrite": text},
                    )
                    problems = [] if verdict.supported else ["judge_veto"]
                except Exception:  # fail closed: an unchecked rewrite is not shown
                    problems = ["judge_unavailable"]
            entry = {"line_id": line_id, "original": lines.get(line_id, ""), "suggested": text}
            if problems == ["no_change"]:
                continue  # nothing to show, and nothing was invented
            if problems:
                rejected.append({**entry, "problems": problems})
                codes = [p.split(":")[0] for p in problems]
                tracer.event(thread_id, "guard_rejected_rewrite", line_id=line_id, codes=codes)
            else:
                seen.add(line_id)
                accepted.append({"id": len(accepted) + 1, **entry})
        return {"suggestions": accepted, "rejected": rejected}

    def approve(state: State, config: RunnableConfig) -> State:
        # interrupt() stops the run here; on resume the node restarts and returns the answer.
        answer = interrupt(
            {
                "requirements": state["requirements"],
                "matches": state["matches"],
                "suggestions": state["suggestions"],
                "rejected": state["rejected"],
            }
        )
        return {"approved": bool(answer["approved"]), "accepted_ids": list(answer["accepted_ids"])}

    def finalize(state: State, config: RunnableConfig) -> State:
        if not state["approved"]:
            return {"report": ""}
        chosen = [s for s in state["suggestions"] if s["id"] in state["accepted_ids"]]
        return {"report": report.render(state["requirements"], state["matches"], chosen)}

    def traced(node):
        def run(state: State, config: RunnableConfig) -> State:
            with tracer.span(_thread(config), "node", node=node.__name__):
                return node(state, config)

        return run

    builder = StateGraph(State)
    nodes = [extract, match, suggest, verify, approve, finalize]
    for node in nodes:
        # approve is not wrapped: interrupt() raises, which a span would log as an error.
        builder.add_node(node.__name__, node if node is approve else traced(node))
    names = [START, *(n.__name__ for n in nodes), END]
    for source, target in zip(names, names[1:], strict=False):
        builder.add_edge(source, target)
    return builder.compile(checkpointer=checkpointer)
