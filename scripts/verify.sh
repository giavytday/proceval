#!/usr/bin/env bash
# Deterministic verifier for the proceval repository.
#
# Usage: ./scripts/verify.sh [--silent]
#
# Runs, in order:
#   1. ruff check src tests
#   2. mypy src
#   3. pytest -q
#   4. smoke release build (1 problem per domain -> /tmp/smoke_bench)
#
# Exit codes: 0 = all checks passed, 1 = at least one check failed.
# With --silent, per-check output is captured to a log file and only
# PASS/FAIL lines are printed; the failing log tail is dumped on error.

set -euo pipefail

SILENT=0
if [[ "${1:-}" == "--silent" ]]; then
  SILENT=1
elif [[ -n "${1:-}" ]]; then
  echo "usage: $0 [--silent]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Prefer the project virtualenv when present so the script works both in CI
# (global install) and locally (editable venv).
if [[ -x ".venv/bin/python" ]]; then
  export PATH="$REPO_ROOT/.venv/bin:$PATH"
fi

LOG_FILE="${TMPDIR:-/tmp}/proceval_verify_$(date +%Y%m%d-%H%M%S).log"
FAILURES=0

run_check() {
  local label="$1"
  shift
  local ok=0
  if [[ "$SILENT" -eq 1 ]]; then
    if "$@" >>"$LOG_FILE" 2>&1; then
      ok=1
    fi
  else
    echo ""
    echo "==> $label"
    if "$@"; then
      ok=1
    fi
  fi

  if [[ "$ok" -eq 1 ]]; then
    echo "PASS: $label"
  else
    echo "FAIL: $label"
    if [[ "$SILENT" -eq 1 ]]; then
      echo "----- tail of $LOG_FILE -----"
      tail -n 50 "$LOG_FILE" || true
      echo "------------------------------"
    fi
    FAILURES=$((FAILURES + 1))
  fi
  return 0
}

echo "proceval verify -- repo root: $REPO_ROOT"

run_check "ruff check src tests" ruff check src tests
run_check "mypy src" mypy src
run_check "pytest -q" pytest -q
rm -rf /tmp/smoke_bench
run_check "smoke benchmark" python scripts/build_benchmark.py \
  --samples-per-domain 1 --output-dir /tmp/smoke_bench

echo ""
if [[ "$FAILURES" -eq 0 ]]; then
  echo "ALL CHECKS PASSED (log: $LOG_FILE)"
  exit 0
fi

echo "$FAILURES CHECK(S) FAILED (log: $LOG_FILE)"
exit 1
