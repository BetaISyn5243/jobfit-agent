FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml requirements.lock README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -c requirements.lock . && useradd -m app && mkdir data && chown app data
COPY samples ./samples
USER app
EXPOSE 8000
CMD ["uvicorn", "--factory", "jobfit.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
