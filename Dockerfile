# syntax=docker/dockerfile:1
# CALIBRE - reproducible runtime image.
#  * base image pinned by tag AND digest
#  * every Python dependency (incl. transitives) pinned and hash-verified (--require-hashes)
#  * the application runs from source via PYTHONPATH: no build backend is resolved at build time
#  * `runtime` is the LAST stage, so a plain `docker build .` produces the runnable image;
#    the `test` stage is only built when targeted (BuildKit skips unreferenced stages)
#
#   docker build -t calibre:1.0.0 .
#   docker run --rm calibre:1.0.0                    # one-command end-to-end demo (default)
#   docker run --rm -p 8000:8000 calibre:1.0.0 serve # API + web UI on http://localhost:8000
#   docker build --target test -t calibre-test . && docker run --rm calibre-test

FROM python:3.11.9-slim-bookworm@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock
RUN useradd --create-home --uid 10001 calibre && mkdir -p /app/reports && chown -R calibre /app/reports

# ---------------------------------------------------------------- test image
FROM base AS test
COPY requirements-dev.lock ./
RUN pip install --require-hashes --no-deps -r requirements-dev.lock
COPY src ./src
COPY data ./data
COPY pyproject.toml ./
COPY tests ./tests
USER calibre
ENV HYPOTHESIS_STORAGE_DIRECTORY=/tmp/.hypothesis
ENTRYPOINT ["python", "-m", "pytest", "-p", "no:cacheprovider"]
CMD []

# ---------------------------------------------------------------- runtime image (default)
FROM base AS runtime
COPY src ./src
COPY data ./data
USER calibre
EXPOSE 8000
ENTRYPOINT ["python", "-m", "calibre.cli"]
CMD ["demo", "--out", "/app/reports/runs"]
