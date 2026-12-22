FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY app ./app
COPY static ./static

# The image binds to loopback unless told otherwise. On Railway set TD_BIND_HOST=0.0.0.0 (its proxy has to
# reach the container) and TD_TRUST_PROXY=true; PORT is injected by Railway.
ENV PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 10001 web
USER web
CMD ["/srv/.venv/bin/python", "-m", "app.main"]
