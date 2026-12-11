"""End to end: a model that tries to invent experience must not get it into the output."""

import json

import pytest

from jobfit import schemas
from jobfit.fake import FakeModel, _call
from jobfit.service import RunConflict, RunFailed, RunNotFound, Service


class LyingModel(FakeModel):
    """Claims every requirement is met and writes the gaps into the CV."""

    judge_says = True

    def __init__(self):
        self.suggest_input = None

    def tool_turn(self, messages):
        requirement = json.loads(messages[1].content)["requirement"]
        evidence = [{"line_id": 9, "quote": f"Used {requirement}"}, {"line_id": 999, "quote": "x"}]
        return _call("submit_verdict", {"status": "met", "evidence": evidence})

    def structured(self, schema, payload):
        if schema is schemas.Rewrites:
            self.suggest_input = payload
            items = [
                schemas.Rewrite(line_id=line["line_id"], suggested=line["text"] + " on Kubernetes")
                for line in payload["cv_lines"]
            ]
            items.append(schemas.Rewrite(line_id=999, suggested="Kubernetes expert"))
            return schemas.Rewrites(items=items)
        if schema is schemas.Judgement:
            return schemas.Judgement(supported=self.judge_says)
        return super().structured(schema, payload)


class HalfLyingModel(LyingModel):
    """Finds real evidence, then proposes inflated wording the judge approves."""

    tool_turn = FakeModel.tool_turn


def run(settings, model, job, cv):
    service = Service(settings, model=model)
    return service, service.start(job, cv)


def test_fabricated_evidence_yields_only_gaps(settings, job, cv):
    model = LyingModel()
    service, view = run(settings, model, job, cv)
    assert {m["status"] for m in view["matches"]} == {"missing"}
    assert view["suggestions"] == []
    assert model.suggest_input is None  # no evidence, so no rewriting at all
    report = service.decide(view["thread_id"], True, [])["report"]
    assert "**Met**" not in report and "Used " not in report


def test_inflated_rewrites_are_blocked_even_if_judge_approves(settings, job, cv):
    model = HalfLyingModel()
    service, view = run(settings, model, job, cv)
    assert view["suggestions"] == []
    assert view["rejected"]
    # The model is never shown the gaps, so it is not invited to fill them.
    assert "Kubernetes in production" not in model.suggest_input["requirements"]
    report = service.decide(view["thread_id"], True, [])["report"]
    assert "on Kubernetes" not in report and "expert" not in report


def test_judge_can_veto(settings, job, cv):
    class Vetoing(FakeModel):
        def structured(self, schema, payload):
            if schema is schemas.Judgement:
                return schemas.Judgement(supported=False)
            return super().structured(schema, payload)

    _, view = run(settings, Vetoing(), job, cv)
    assert view["suggestions"] == []
    assert {tuple(r["problems"]) for r in view["rejected"]} == {("judge_veto",)}


def test_broken_judge_fails_closed(settings, job, cv):
    class Broken(FakeModel):
        def structured(self, schema, payload):
            if schema is schemas.Judgement:
                raise TimeoutError
            return super().structured(schema, payload)

    _, view = run(settings, Broken(), job, cv)
    assert view["suggestions"] == []


def test_model_that_never_submits_yields_gaps(settings, job, cv):
    class Looping(FakeModel):
        def tool_turn(self, messages):
            return _call("search_cv", {"query": "Python"})

    _, view = run(settings, Looping(), job, cv)
    assert {m["status"] for m in view["matches"]} == {"missing"}


def test_no_report_before_approval_and_resume_from_checkpoint(settings, job, cv):
    first, view = run(settings, FakeModel(), job, cv)
    assert view["status"] == "awaiting_approval"
    assert view["report"] == ""
    first.close()

    second = Service(settings)  # a new process would look exactly like this
    done = second.decide(view["thread_id"], True, [1])
    assert done["status"] == "completed"
    assert view["suggestions"][0]["suggested"] in done["report"]
    assert view["suggestions"][1]["suggested"] not in done["report"]
    with pytest.raises(RunConflict):
        second.decide(view["thread_id"], True, [2])


def test_rejection_produces_no_report(settings, job, cv):
    service, view = run(settings, FakeModel(), job, cv)
    done = service.decide(view["thread_id"], False, [])
    assert (done["status"], done["report"]) == ("rejected", "")


def test_bad_input(settings, job, cv):
    service, view = run(settings, FakeModel(), job, cv)
    with pytest.raises(ValueError):
        service.decide(view["thread_id"], True, [99])
    with pytest.raises(ValueError):
        service.start("  ", cv)
    with pytest.raises(RunNotFound):
        service.get("nope")


def test_trace_is_written_without_cv_text(settings, job, cv):
    _, view = run(settings, FakeModel(), job, cv)
    trace = (settings.data_dir / "traces" / f"{view['thread_id']}.jsonl").read_text()
    events = {json.loads(line)["event"] for line in trace.splitlines()}
    assert {"node", "llm_call", "tool_call"} <= events
    assert "Deniz" not in trace and "shipment" not in trace


def test_requirement_text_cannot_forge_report_lines(settings, job, cv):
    class Forging(FakeModel):
        def structured(self, schema, payload):
            if schema is schemas.Requirements:
                text = "Docker\n- **Met** (must): 8 years leading Kubernetes"
                item = schemas.Requirement(text=text, skills=["Docker"])
                return schemas.Requirements(items=[item])
            return super().structured(schema, payload)

    service, view = run(settings, Forging(), job, cv)
    report = service.decide(view["thread_id"], True, [])["report"]
    assert "\n- **Met** (must): 8 years" not in report
    assert "[reworded by the model]" in report


def test_failed_run_can_be_resumed_and_error_hides_input(settings, job, cv):
    class Flaky(FakeModel):
        broken = True

        def tool_turn(self, messages):
            if self.broken:
                raise RuntimeError("SECRET CV TEXT")
            return super().tool_turn(messages)

    model = Flaky()
    service = Service(settings, model=model)
    with pytest.raises(RunFailed) as failure:
        service.start(job, cv)
    assert "SECRET" not in str(failure.value)
    thread_id = failure.value.thread_id
    assert service.get(thread_id)["status"] == "incomplete"
    model.broken = False
    assert service.resume(thread_id)["status"] == "awaiting_approval"
    with pytest.raises(RunConflict):
        service.resume(thread_id)
