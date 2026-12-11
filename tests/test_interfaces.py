from fastapi.testclient import TestClient

from jobfit.api import create_app
from jobfit.cli import main
from jobfit.service import Service


def test_api_flow(settings, job, cv):
    client = TestClient(create_app(Service(settings)))
    assert client.get("/health").json() == {"status": "ok"}
    created = client.post("/runs", json={"job_text": job, "cv_text": cv})
    assert created.status_code == 201
    run_url = f"/runs/{created.json()['thread_id']}"
    assert client.get(run_url).json()["status"] == "awaiting_approval"
    assert client.get("/runs/nope").status_code == 404
    bad = client.post(f"{run_url}/decision", json={"approved": True, "accepted_ids": [42]})
    assert bad.status_code == 422
    done = client.post(f"{run_url}/decision", json={"approved": True, "accepted_ids": [1]})
    assert done.json()["status"] == "completed"
    again = client.post(f"{run_url}/decision", json={"approved": False})
    assert again.status_code == 409
    assert client.post("/runs", json={"job_text": "", "cv_text": cv}).status_code == 422


def test_cli_flow(tmp_path, monkeypatch, capsys):
    samples = __import__("conftest").SAMPLES
    monkeypatch.chdir(tmp_path)  # away from any developer .env
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    job, cv = str(samples / "job_sample.txt"), str(samples / "cv_sample.txt")
    assert main(["run", "--job", job, "--cv", cv, "--no-prompt"]) == 0
    thread_id = capsys.readouterr().out.split("Run ")[1].split()[0]
    out = tmp_path / "report.md"
    assert main(["approve", thread_id, "--accept", "1", "--out", str(out)]) == 0
    assert "# Job fit report" in out.read_text()
    assert main(["show", "nope"]) == 1
