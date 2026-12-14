"""Unit tests for the no-invented-experience rule."""

import pytest

from jobfit.guard import check_rewrite, check_verdict, valid_quote

LINE = "Packaged services with Docker for the staging environment"


@pytest.mark.parametrize(
    "suggested",
    [
        "Packaged services with Docker and Kubernetes for the staging environment",
        "Packaged 40 services with Docker for the staging environment",
        "Led packaging of services with Docker for the staging environment",
        "Packaged services with Docker for the production environment",
        "Packaged services with Docker for the staging environment, cutting costs 30%",
    ],
)
def test_rewrite_may_not_add_claims(suggested):
    assert any(p.startswith("new_terms") for p in check_rewrite(LINE, suggested))


@pytest.mark.parametrize(
    "original, suggested",
    [
        ("Basic familiarity with AWS", "AWS"),
        ("Assisted the platform team with Linux monitoring", "Linux monitoring"),
        ("No experience with Kubernetes", "Experience with Kubernetes"),
        ("Have not used Terraform", "Have used Terraform"),
        ("Basic Java, basic Kubernetes", "Basic Java, Kubernetes"),
        ("Python, basic AWS", "Basic Python, AWS"),
    ],
)
def test_hedged_lines_are_never_rewritten(original, suggested):
    assert any(p.startswith("hedged_line") for p in check_rewrite(original, suggested))


@pytest.mark.parametrize(
    "original, suggested",
    [
        (LINE, "With Docker, packaged services for the staging environment"),
        ("Tuned Postgres queries", "PostgreSQL: tuned queries"),
    ],
)
def test_truthful_rewording_is_allowed(original, suggested):
    assert check_rewrite(original, suggested) == []


def test_quote_must_be_whole_words_from_that_line():
    assert valid_quote("with Docker", LINE)
    assert not valid_quote("Kubernetes", LINE)
    assert not valid_quote("Java", "Wrote JavaScript widgets")
    assert not valid_quote("with the", LINE)  # no content


def verdict(requirement, skills, line, quote, status="met"):
    evidence = [{"line_id": 1, "quote": quote}]
    return check_verdict(requirement, skills, status, evidence, {1: line})


def test_fabricated_quote_becomes_gap():
    status, evidence, _ = verdict("Kubernetes", ["Kubernetes"], LINE, "ran Kubernetes")
    assert (status, evidence) == ("missing", [])


def test_real_but_irrelevant_quote_becomes_gap():
    status, _, notes = verdict("Kubernetes in production", ["Kubernetes"], LINE, "Docker")
    assert status == "missing"
    assert "evidence_does_not_mention_skill" in notes


def test_irrelevant_quote_without_named_skill_becomes_gap():
    assert verdict("Experience mentoring engineers", [], LINE, "Docker")[0] == "missing"


def test_one_of_two_required_skills_is_partial():
    assert (
        verdict("Docker and Kubernetes", ["Docker", "Kubernetes"], LINE, "Docker")[0] == "partial"
    )
    assert verdict("Docker or Podman", ["Docker", "Podman"], LINE, "Docker")[0] == "met"


def test_hedged_evidence_is_only_partial():
    line = "Python, Docker, basic familiarity with AWS"
    assert verdict("AWS", ["AWS"], line, "AWS")[0] == "partial"
    assert verdict("Docker", ["Docker"], line, "Docker")[0] == "met"


def test_duration_cannot_be_proven_by_a_quote():
    assert verdict("5+ years of Docker", ["Docker"], LINE, "Docker")[0] == "partial"


def test_guard_never_upgrades():
    assert verdict("Docker", ["Docker"], LINE, "Docker", status="missing")[0] == "missing"
    assert verdict("Docker", ["Docker"], LINE, "Docker", status="partial")[0] == "partial"


def test_aliases_and_plurals():
    assert valid_quote("API", "Built REST APIs")
    assert valid_quote("Kubernetes", "Ran k8s clusters")
    assert valid_quote("PostgreSQL", "Tuned Postgres")


@pytest.mark.parametrize(
    "original, suggested",
    [
        ("Mentored by a senior engineer on Kafka", "Mentored a senior engineer on Kafka"),
        ("Worked with the architect on billing", "As the architect, worked on billing"),
        ("Reported to the manager of 12 engineers", "Manager of 12 engineers"),
        ("Saved 5 hours per week", "Per week saved $5 hours"),
        ("Built APIs in Python", "Python:\r## built APIs"),
        ("Built APIs in Python", "Python: \x1b built APIs"),
    ],
)
def test_review_findings_stay_fixed(original, suggested):
    assert check_rewrite(original, suggested)


@pytest.mark.parametrize(
    "line",
    ["No Kubernetes experience", "Never used Kubernetes", "I cannot deploy Kubernetes"],
)
def test_negated_skill_is_a_gap(line):
    assert verdict("Kubernetes", ["Kubernetes"], line, "Kubernetes")[0] == "missing"


@pytest.mark.parametrize(
    "line",
    [
        "Want to learn Kubernetes",
        "Currently learning Rust, Kubernetes",
        "Attended a Kubernetes talk",
    ],
)
def test_aspiration_is_not_met(line):
    assert verdict("Kubernetes", ["Kubernetes"], line, "Kubernetes")[0] == "partial"


def test_unrelated_or_does_not_excuse_a_missing_skill():
    requirement = "Docker and Kubernetes, on-prem or cloud"
    assert verdict(requirement, ["Docker", "Kubernetes"], LINE, "Docker")[0] == "partial"


def test_without_named_skill_or_numeric_years_at_most_partial():
    line = "Linux server administration"
    assert verdict("Cluster administration", [], line, "administration")[0] == "partial"
    assert verdict("At least five years of Docker", ["Docker"], LINE, "Docker")[0] == "partial"


def test_displayed_evidence_is_the_cv_line_not_model_text():
    _, evidence, _ = verdict("Docker", ["Docker"], LINE, "Docker ★★★\n\n# ")
    assert evidence == [{"line_id": 1, "quote": LINE}]


@pytest.mark.parametrize(
    "line",
    [
        "I can't deploy Kubernetes",
        "Couldn’t get Kubernetes working",
        "Doesn't include Kubernetes",
        "No experience with orchestration, e.g. Kubernetes",
    ],
)
def test_contracted_and_distant_negations(line):
    assert verdict("Kubernetes", ["Kubernetes"], line, "Kubernetes")[0] == "missing"
    assert check_rewrite(line, "Kubernetes")


@pytest.mark.parametrize("skill", ["in", "production"])
def test_vague_skill_from_model_is_ignored(skill):
    line = "Worked in a bakery production line"
    assert verdict("Kubernetes in production", [skill], line, skill)[0] != "met"


@pytest.mark.parametrize(
    "requirement, skills, line, expected",
    [
        ("Docker, plus AWS or GCP", ["Docker", "AWS", "GCP"], "Used AWS", "partial"),
        ("Kubernetes and Python or Go", ["Kubernetes", "Python", "Go"], "Used Python", "partial"),
        ("Python, Go or Rust", ["Python", "Go", "Rust"], "Used Go", "met"),
    ],
)
def test_or_excuses_only_its_own_list(requirement, skills, line, expected):
    assert verdict(requirement, skills, line, line)[0] == expected


def test_skill_inside_another_name_does_not_split_an_or_list():
    line = "Built tools in JavaScript"
    result = verdict("JavaScript or Java", ["JavaScript", "Java"], line, "JavaScript")
    assert result[0] == "met"
