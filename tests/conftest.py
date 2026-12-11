from pathlib import Path

import pytest

from jobfit.config import Settings

SAMPLES = Path(__file__).parent.parent / "samples"


@pytest.fixture
def settings(tmp_path):
    # _env_file=None: a developer's .env must not point tests at a real model.
    return Settings(
        _env_file=None, llm_provider="fake", embedding_provider="none", data_dir=tmp_path
    )


@pytest.fixture
def job():
    return (SAMPLES / "job_sample.txt").read_text(encoding="utf-8")


@pytest.fixture
def cv():
    return (SAMPLES / "cv_sample.txt").read_text(encoding="utf-8")
