# Walkthrough

## Reading order

| File | Role |
|---|---|
| `schemas.py` | What the model must return: requirements, tool arguments, rewrites, judgement |
| `graph.py` | The six LangGraph nodes and the tool loop |
| `guard.py` | The no-invention checks. Read this most carefully |
| `cv.py` | CV as numbered lines, and the search behind `search_cv` |
| `service.py` | start / get / decide / resume on top of the checkpointer |
| `cli.py`, `api.py` | Thin layers over `service.py` |
| `providers.py`, `config.py` | Model choice from `.env` |
| `fake.py` | Offline stand-in model |
| `tracing.py`, `report.py`, `prompts.py` | Logs, final markdown, instructions |

## One run, step by step

1. `Service.start` makes a `thread_id` and invokes the graph. LangGraph saves the state to SQLite after every node.
2. **extract**: `with_structured_output(Requirements)` returns typed items. Code assigns ids, flattens the text to one line, and keeps only skills that appear in that text.
3. **match**: for each requirement the model gets two tools. It calls `search_cv` as often as it likes (4 rounds at most), then `submit_verdict`. Bad arguments go back to it as a tool error. No verdict means a gap. `check_verdict` then keeps or lowers the status, and never raises it.
4. **suggest**: the model sees only the CV lines cited as evidence and the requirements that were not gaps.
5. **verify**: `check_rewrite`, then the optional judge. Rejected items are kept with their reasons for inspection (`GET /runs/{id}`) but never reach the report.
6. **approve**: `interrupt()` stops the graph. The process can exit. `Command(resume=answer)` continues it; the node runs again from the top and `interrupt()` now returns the answer. That is why nothing with side effects sits before it.
7. **finalize**: `report.render` writes markdown from verified data only.

The state holds plain dicts, not Pydantic objects, so checkpoints stay simple to load.

## Following a guard decision

Requirement "Kubernetes in production", model answers `met` with quote "Docker" on line 9:

- `valid_quote`: "Docker" is in line 9, kept.
- Skill "Kubernetes" is not in any cited line, so the result is `missing` with note `evidence_does_not_mention_skill`.

Rewrite of "…basic familiarity with AWS" to "… AWS": the line contains hedge words, so `hedged_line`, rejected.

## Try it

```bash
LLM_PROVIDER=fake jobfit -v run --job samples/job_sample.txt --cv samples/cv_sample.txt --no-prompt
cat data/traces/<run-id>.jsonl
pytest -q tests/test_graph.py
```

`tests/test_graph.py` has a `LyingModel` that claims everything and writes the gaps into the CV. Start there to see the rule being tested end to end.

