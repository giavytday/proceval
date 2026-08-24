#!/usr/bin/env bash
# Autonomous agent task loop with circuit breakers and gated commits.
#
# Usage: ./scripts/agent-task.sh "<task description>"
#
# Environment:
#   AGENT_CMD            command invoked as `$AGENT_CMD "<prompt>"`.
#                        Default: "claude --dangerously-skip-permissions -p"
#                        when the claude CLI is on PATH, otherwise unset
#                        (the script then only exercises the verify/commit gate).
#   MAX_ITERATIONS       verify/backfeed iterations (default: 5)
#   DIFF_LINE_LIMIT      abort when added+deleted diff lines exceed this (default: 400)
#   FILE_LIMIT           abort when modified files exceed this (default: 8)
#   TIME_LIMIT_SECONDS   abort when total wall-clock exceeds this (default: 300)
#
# Behavior:
#   * requires a clean work tree and a git repository
#   * checks out a fresh branch agent/<timestamp>
#   * loop: invoke the agent with the task + last verify failures, then run
#     ./scripts/verify.sh; stop when verification passes
#   * circuit breakers: diff > DIFF_LINE_LIMIT lines, > FILE_LIMIT files,
#     or wall clock > TIME_LIMIT_SECONDS abort without committing
#   * commits ONLY if verification passes and the diff is non-empty
#
# The chosen branch is echoed as `AGENT_BRANCH=<name>` on stdout.

set -euo pipefail

TASK="${1:-}"
if [[ -z "$TASK" ]]; then
  echo "usage: $0 \"<task description>\"" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MAX_ITERATIONS="${MAX_ITERATIONS:-5}"
DIFF_LINE_LIMIT="${DIFF_LINE_LIMIT:-400}"
FILE_LIMIT="${FILE_LIMIT:-8}"
TIME_LIMIT_SECONDS="${TIME_LIMIT_SECONDS:-300}"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "error: not inside a git repository" >&2
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "error: working tree is not clean; commit or stash before running the agent loop" >&2
  git status --short >&2
  exit 1
fi

AGENT_CMD="${AGENT_CMD:-}"
if [[ -z "$AGENT_CMD" ]] && command -v claude >/dev/null 2>&1; then
  AGENT_CMD="claude --dangerously-skip-permissions -p"
fi

START_SECONDS=$SECONDS
BRANCH="agent/$(date +%Y%m%d-%H%M%S)"
git checkout -b "$BRANCH"
echo "AGENT_BRANCH=$BRANCH"
echo "agent loop: task='$TASK'"
echo "circuit breakers: iterations=$MAX_ITERATIONS diff_lines<=$DIFF_LINE_LIMIT files<=$FILE_LIMIT time<=${TIME_LIMIT_SECONDS}s"

PROMPT_FILE="$(mktemp)"
VERIFY_LOG="$(mktemp)"
trap 'rm -f "$PROMPT_FILE" "$VERIFY_LOG"' EXIT

circuit_abort() {
  local reason="$1"
  echo ""
  echo "CIRCUIT BREAKER: $reason" >&2
  echo "branch $BRANCH left uncommitted for inspection." >&2
  exit 1
}

check_breakers() {
  local elapsed=$((SECONDS - START_SECONDS))
  if [[ "$elapsed" -gt "$TIME_LIMIT_SECONDS" ]]; then
    circuit_abort "wall-clock limit exceeded (${elapsed}s > ${TIME_LIMIT_SECONDS}s)"
  fi
  git add -A --intent-to-add >/dev/null 2>&1 || true
  local changed_files diff_lines
  changed_files="$(git status --porcelain | wc -l | tr -d ' ')"
  if [[ "$changed_files" -gt "$FILE_LIMIT" ]]; then
    circuit_abort "too many files modified ($changed_files > $FILE_LIMIT)"
  fi
  diff_lines="$(git diff --numstat | awk '{added+=$1; deleted+=$2} END {print added+deleted}')"
  diff_lines="${diff_lines:-0}"
  if [[ "$diff_lines" -gt "$DIFF_LINE_LIMIT" ]]; then
    circuit_abort "diff too large ($diff_lines > $DIFF_LINE_LIMIT lines)"
  fi
}

VERIFIED=0
for iteration in $(seq 1 "$MAX_ITERATIONS"); do
  echo ""
  echo "=== iteration $iteration/$MAX_ITERATIONS ==="
  check_breakers

  if [[ -n "$AGENT_CMD" ]]; then
    {
      echo "TASK: $TASK"
      echo ""
      echo "Repository guidance lives in CLAUDE.md; respect the protected"
      echo "boundaries and invariants documented there."
      if [[ -s "$VERIFY_LOG" ]]; then
        echo ""
        echo "The previous verification run FAILED. Fix these failures first:"
        cat "$VERIFY_LOG"
      fi
    } >"$PROMPT_FILE"
    echo "--> invoking agent: $AGENT_CMD"
    REMAINING=$((TIME_LIMIT_SECONDS - (SECONDS - START_SECONDS)))
    if [[ "$REMAINING" -le 0 ]]; then
      circuit_abort "wall-clock limit reached before agent invocation"
    fi
    if command -v timeout >/dev/null 2>&1; then
      timeout "$REMAINING" $AGENT_CMD "$(cat "$PROMPT_FILE")" || echo "(agent exited non-zero; relying on verification)"
    else
      $AGENT_CMD "$(cat "$PROMPT_FILE")" || echo "(agent exited non-zero; relying on verification)"
    fi
  else
    echo "--> AGENT_CMD not set and no agent CLI found; running verification only"
  fi

  echo "--> verifying"
  if ./scripts/verify.sh --silent >"$VERIFY_LOG" 2>&1; then
    cat "$VERIFY_LOG"
    VERIFIED=1
    break
  fi
  echo "--> verification failed; feeding errors back to the agent"
  tail -n 30 "$VERIFY_LOG" || true
  check_breakers
done

if [[ "$VERIFIED" -ne 1 ]]; then
  echo ""
  echo "verification still failing after $MAX_ITERATIONS iterations; nothing committed." >&2
  echo "branch $BRANCH kept for inspection (last log: $VERIFY_LOG)." >&2
  exit 1
fi

if [[ -z "$(git status --porcelain)" ]]; then
  echo ""
  echo "verification passed but the working tree is unchanged; nothing to commit."
  echo "branch: $BRANCH"
  exit 0
fi

check_breakers
git add -A
COMMIT_MESSAGE="agent: ${TASK}"
if [[ "${#COMMIT_MESSAGE}" -gt 72 ]]; then
  COMMIT_MESSAGE="${COMMIT_MESSAGE:0:69}..."
fi
git commit -m "$COMMIT_MESSAGE" -m "Produced by scripts/agent-task.sh; ./scripts/verify.sh passed before commit."
echo ""
echo "committed on branch $BRANCH"
git log --oneline -1
