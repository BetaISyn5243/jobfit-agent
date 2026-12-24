# jobfit-agent

A LangGraph agent that compares a CV with a job posting, shows which requirements have evidence and which are gaps, and suggests wording changes **without inventing experience**.

## Problem

Ask an LLM to "tailor my CV to this job" and it tends to add the missing skills. The result reads well and is false. Here the model only proposes; plain code decides what is allowed, and a human approves the result.

Observed in a real run with `qwen3:8b` on the sample data (2026-12-14): the model turned "basic familiarity with AWS" into just "AWS". The guard blocked it.

## Architecture

```mermaid
flowchart LR
    IN[job posting + CV] --> E[extract<br/>structured output]
    E --> M[match<br/>tool-calling loop]
    M <-->|search_cv / submit_verdict| CV[(CV lines<br/>keyword + embeddings)]
    M -->|check_verdict| G{{guard.py<br/>no model}}
    G --> S[suggest rewrites]
    S --> V[verify<br/>check_rewrite + LLM veto]
    V --> A[/human approval<br/>interrupt/]
    A --> F[report built by code]
    E & M & S & V & A -.-> DB[(SQLite checkpoints)]
    E & M & S & V -.-> T[(JSONL traces)]
```

## Quick start

Offline demo, no model and no API key (keyword matching, only shows the flow):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
LLM_PROVIDER=fake jobfit run --job samples/job_sample.txt --cv samples/cv_sample.txt
```

Real run, free and local with [Ollama](https://ollama.com) (the model must support tool calling):

```bash
ollama pull qwen3:8b && ollama pull nomic-embed-text
cp .env.example .env
jobfit run --job samples/job_sample.txt --cv samples/cv_sample.txt --out data/report.md
```

Inputs are plain text files. Hosted models: set `LLM_PROVIDER=anthropic` or `openai` (any compatible endpoint via `OPENAI_BASE_URL`) plus `LLM_MODEL` and the key, and set `EMBEDDING_PROVIDER` to `openai` or `none`. Your CV is then sent to that provider. These two providers are wired but have not been run.

### CLI

```bash
jobfit run --job J --cv C --no-prompt        # stop at the approval step
jobfit show <run-id>
jobfit approve <run-id> --accept 1,3
jobfit reject <run-id>
jobfit resume <run-id>                       # continue after a failed model call
jobfit -v run ...                            # print trace events
```

### API

```bash
docker compose up --build          # or: uvicorn --factory jobfit.api:create_app
```

| Method | Path | Body |
|---|---|---|
| POST | `/runs` | `{"job_text": "...", "cv_text": "..."}` |
| GET | `/runs/{id}` | |
| POST | `/runs/{id}/decision` | `{"approved": true, "accepted_ids": [1]}` |
| POST | `/runs/{id}/resume` | |
| GET | `/health` | |

Interactive docs are at `/docs`. The container reaches Ollama on the host through `host.docker.internal`; set `COMPOSE_OLLAMA_BASE_URL` if yours is elsewhere. On Linux, Ollama must listen on an address the container can reach.

### Tests

```bash
pytest && ruff check . && ruff format --check .
```

Tests use fake models and need no network or key.

## The no-invention rule

| Layer | What it does |
|---|---|
| Evidence check | A verdict needs a quote that exists, as whole words, in the cited CV line. Otherwise it is a gap. |
| Relevance check | A named skill must appear in the cited line. A negated mention ("no Kubernetes experience") does not count. |
| Caps | Hedged evidence, an unproven number of years, or a requirement with no named skill can be at most "partial". |
| Rewrite check | No new words (not even from elsewhere in the CV), same direction words ("by", "to", "from" …), hedged lines never rewritten. |
| LLM judge | Second opinion that can only veto. If it fails, the rewrite is dropped. |
| Blind suggester | The rewriting step is never shown the gaps. |
| Human approval | Nothing is final until approved. The reviewer picks suggestions and cannot type text into them. |
| Report | Built by code. CV text is quoted from the CV, not from the model. Requirement texts are the model's, escaped. |

### What it does not guarantee

- **Same meaning.** A word-level check cannot see that "migrated from Java to Python" became "from Python to Java", or that trimming changed who did the work. Only the judge and you can. Read each suggestion before accepting it.
- **Nothing lost.** A rewrite may trim. In the measured run "Built REST APIs in Python with FastAPI …" became "FastAPI: built REST APIs …", which drops "Python". Nothing false is added, but you may not want it.
- **Complete hedge detection.** Hedges and negations are English word lists. A heading such as "Want to learn:" above a bullet is not applied to the bullet.
- **A steered extraction.** The model chooses each requirement's wording and `skills`. A bad choice (or text injected into a posting) can drop a skill or name a vague one such as "administration", and the checks then test the wrong thing. Compare the requirements with the posting.
- **Ambiguous names.** A skill called "R" or "NET" can match unrelated text.
- **No false gaps.** The checks err toward "missing": a real match worded differently from the posting can be reported as a gap.
- **Requirement extraction.** The model can miss or merge requirements. Items whose words are not in the posting are marked "reworded by the model".
- **English only** in practice.

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Rules in code, prompts as a hint | Testable offline; injected text cannot add words to a rewrite or fake a quote | Rejects some honest rewrites ("built" to "developed") |
| Fixed graph, with a tool loop only inside `match` | Predictable, easy to debug | The agent cannot change its own plan |
| One tool loop per requirement | Small context per decision, suits local models | LLM calls grow with the number of requirements, run one after another |
| In-memory keyword + embedding search | A CV is tiny | Not built for many CVs |
| SQLite checkpointer | Approval can happen later, in another process | Single machine |
| Own JSONL traces without CV text | Works offline, private by default | No trace UI |
| Synchronous API | Small and clear | A request lasts as long as the model calls |

## Measured

Measured on 2026-12-14: one machine (RTX 4070 Ti SUPER, `qwen3:8b` + `nomic-embed-text`), the invented sample, CLI runs up to the approval step.

| What | Result |
|---|---|
| Time, first run (models not yet loaded) | 22.8 s |
| Time, next three runs | 13.9 to 14.9 s |
| LLM calls per run | 22 |
| Verdicts, all four runs | 3 met, 3 partial, 2 gaps |
| Three warm runs | identical output apart from the run id |
| Unrelated invented CV (a baker), one run | 8 of 8 requirements are gaps, no suggestions |

This shows the pipeline works; it is **not** an accuracy evaluation. There is no labelled test set yet.

## Privacy

`data/` holds the full CV and posting text of every run (SQLite, file mode 0600) until you delete it. Traces hold event names, timings and ids only. Do not enable `LANGSMITH_TRACING` with a real CV unless you accept sending it to LangSmith. The API has no authentication and binds to localhost in Compose.

All files in `samples/` are invented sample data.

[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) explains the code.

## License

The code and the sample files are released under the [MIT License](LICENSE).

Models and hosted services are not part of this repository and have their own terms:

| What | Terms |
|---|---|
| `qwen3:8b` (chat model) | Apache-2.0 |
| `nomic-embed-text` (embeddings) | Apache-2.0 |
| Anthropic or OpenAI API (optional) | the provider's own terms |

Python dependencies are installed from PyPI under their own licenses (mostly MIT, BSD and
Apache-2.0; `certifi` is MPL-2.0).

## Dependencies

`pyproject.toml` holds the allowed ranges; `requirements.lock` (runtime) and
`requirements-dev.lock` (runtime and dev tools) pin what Docker and CI install. After changing
dependencies, regenerate both with [uv](https://docs.astral.sh/uv/):

```bash
uv pip compile pyproject.toml --universal --python-version 3.12 -o requirements.lock
uv pip compile pyproject.toml --universal --python-version 3.12 --extra dev -c requirements.lock -o requirements-dev.lock
```
