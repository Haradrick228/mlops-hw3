# One image for the agent app, the domain service and the offline tests.
FROM ghcr.io/astral-sh/uv:0.11.21 AS uv
FROM python:3.12.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH FASTEMBED_CACHE=/opt/fastembed
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
# bake the CPU embedding model into the image (pinned model id, no download at runtime)
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', cache_dir='/opt/fastembed')"
COPY src ./src
COPY configs ./configs
COPY data ./data
COPY tests ./tests
RUN uv sync --frozen
RUN useradd -u 10001 -m nimbus && chown -R nimbus /opt/fastembed
USER nimbus
EXPOSE 8080 8081
