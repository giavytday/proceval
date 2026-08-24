FROM python:3.11-slim

LABEL org.opencontainers.image.title="proceval" \
      org.opencontainers.image.description="Procedural benchmark generation with Z3-verified problem instances." \
      org.opencontainers.image.version="0.1.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# z3-solver ships its native library via the wheel; verify it imports cleanly.
RUN python -c "import z3; z3.Solver(); import src.cli; print('proceval OK')"

# Run as an unprivileged user. Sandbox quotas (RLIMIT_CPU / RLIMIT_AS /
# RLIMIT_FSIZE) are enforced per-execution by src/core/sandbox.py and are
# fully authoritative on Linux; combine with `docker run --memory --cpus`
# for host-level isolation.
RUN useradd --create-home --uid 10001 proceval
USER proceval
WORKDIR /home/proceval

ENTRYPOINT ["proceval"]
CMD ["--help"]
