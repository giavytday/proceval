# CLAUDE.md — proceval Agent Engineering Guide

Guidance for autonomous agents (and humans) working in this repository. Read
this file fully before making changes; it defines the architecture map, the
non-negotiable invariants, protected boundaries, and the verification loop.

## Project overview

`proceval` is a procedural benchmark generator for algorithmic problems. Every
emitted problem carries formal proof obligations: Z3 proves that the task is
satisfiable and that its answer is **unique** (via model exclusion), and every
reference solution must achieve a **100% AST-mutation kill rate** against its
test suite. Problems are exported as JSONL / Hugging Face Parquet datasets and
can be evaluated against LLMs with flat sampling, best-of-N, or sequential
self-repair strategies.

- Language: Python 3.11+ (strict type annotations, `from __future__ import annotations` everywhere)
- Core deps: pydantic v2, z3-solver, typer, rich, httpx, matplotlib
- Packaging: setuptools, editable install via `pip install -e ".[dev,hf]"`

## Architecture map

| Path | Responsibility |
| ---- | -------------- |
| `src/core/schema.py` | Pydantic v2 models (`StrictModel`, extra=forbid, frozen): `ProblemSpec`, `TestCase`, `VerificationResult`, `VerifiedProblem`, `BenchmarkBatch`, `DifficultyLevel`. |
| `src/core/verifier.py` | `Z3Verifier`: SAT check, uniqueness proof by model exclusion, hard 5 s default timeout. |
| `src/core/sandbox.py` | Async subprocess runner (`python -I`, own process group) with `RLIMIT_CPU/AS/FSIZE` and a SIGKILL watchdog. |
| `src/core/mutator.py` | AST mutation engine (comparison flips, boundary arithmetic, boolean flags) and `MutationReport` / kill scoring. |
| `src/generators/base.py` | `BaseGenerator` ABC + domain registry (`register`, `create_generator`). |
| `src/generators/array_invariants.py` | `arrays` domain: `equilibrium_index`, `monotonic_split`. |
| `src/generators/graph_invariants.py` | `graphs` domain: `dag_reachability`, `dag_shortest_path`, `dag_topological_position`. |
| `src/generators/state_machine.py` | `automata` domain: `dfa_string_acceptance`, `dfa_product_reachability`. |
| `src/eval/client.py` | `OpenAICompatibleClient` (retries, rate limiting, token usage) + deterministic `MockModelClient`. |
| `src/eval/runner.py` | Flat-sampling evaluation loop; prompt building; sandbox execution; error taxonomy. |
| `src/eval/search.py` | Test-time compute strategies: `best-of-n`, `sequential-repair`; token accounting. |
| `src/eval/metrics.py` | Unbiased Pass@k (`1 - C(n-c,k)/C(n,k)`), latency stats, `EvaluationReport` models. |
| `src/demo.py` | Zero-config `proceval demo`: live synthesis, Z3 proof trace, rich.live mutation kill log, mock Pass@k. |
| `src/analytics/plots.py` | Matplotlib (Agg) figures: compute Pareto, failure heatmap, mutation-vs-accuracy. |
| `src/exporters/jsonl.py` | Dataset serialization/deserialization (one verified problem per line). |
| `src/exporters/hf_dataset.py` | Hugging Face records + Parquet export (optional `hf` extra). |
| `src/exporters/hf_publisher.py` | Direct Hub upload via `HfApi` + auto-generated dataset cards (`push-hf`). |
| `src/ui/app.py` | Streamlit dashboard (Problem Explorer, Mutation Inspector, Leaderboard); helpers are pure and unit-tested without Streamlit. |
| `src/cli.py` | Typer CLI: `generate`, `verify`, `audit`, `eval`, `report`, `plot`, `export-hf`, `push-hf`, `ui`. |
| `scripts/build_benchmark.py` | Curated `proceval-v1.0` release builder with validation gates. |
| `scripts/generate_official_v1.py` | Official `proceval_v1` builder (artifacts/ + manifest with hashes & token footprint). |
| `scripts/run_frontier_evals.py` | Multi-model benchmark runner -> `multi_model_results.json`, overlay Pareto, `LEADERBOARD.md`. |
| `scripts/publish_release.py` | Artifact integrity checks + `HF_TOKEN`-gated `push-hf` publishing. |
| `scripts/generate_assets.py` | Renders docs/assets figures from deterministic sample runs. |
| `scripts/verify.sh` | Deterministic verifier: ruff + mypy + pytest + smoke benchmark. |
| `scripts/agent-task.sh` | Autonomous agent loop with circuit breakers and gated commits. |
| `tests/` | pytest suite; the safety net for every invariant below. |

## Critical invariants — MUST hold on any generator or core change

1. **100% Z3 uniqueness.** Every emitted problem must satisfy
   `find_unique_solution(...) == (sat, unique=True)` and the Z3 witness must
   equal the independent brute-force oracle answer. If you touch encodings,
   construction logic, or oracles, `tests/test_generators.py`,
   `tests/test_graph_generators.py`, `tests/test_state_machine.py`, and
   `tests/test_difficulty_tiers.py` must stay green.
2. **100% AST mutation kill rate.** Reference solutions (the `*_REFERENCE`
   constants in each generator) must have every mutant killed. Practical
   rules that keep this true: no `True`/`False` literals in output-critical
   positions, no `± 1` literals that are not output-critical, no semantically
   neutral early-exit flags. `tests/test_mutator.py::TestFullPipelineKillScore`
   and `proceval audit` enforce this — a surviving mutant is a regression.
3. **Determinism.** Same seed ⇒ identical `model_dump` (excluding solver/eval
   timing fields). Never introduce unseeded randomness or wall-clock values
   into spec payloads, IDs, or metadata.
4. **Sandbox containment.** Never weaken `SandboxLimits` defaults, the
   watchdog, or rlimit application inside `src/core/sandbox.py`.
5. **Schema compatibility.** Models are `extra="forbid"` and frozen; only add
   fields *with defaults* so older serialized reports/datasets keep loading.
6. **Verification evidence travels with problems.** Never emit a
   `VerifiedProblem` whose `verification` lacks `status=="sat"` and
   `unique=True`; generation must raise `GenerationError` instead.

## Protected boundaries — automated edits FORBIDDEN

Do not modify the following without explicit human approval in the current
task conversation:

- `Dockerfile`
- `.github/workflows/ci.yml`
- `pyproject.toml` dependency sections (`[project] dependencies` and
  `optional-dependencies`) — version bumps, additions, removals

If a task seems to require touching these, stop and surface the need as a
question or proposed diff instead of editing.

Everything else in `src/`, `tests/`, `scripts/`, `docs/`, and
`.github/workflows/agent-dispatch.yml` is fair game, subject to the invariants
above.

## Command cheatsheet

```bash
# environment
source .venv/bin/activate                 # or: use .venv/bin/<tool> directly

# quality gates (also wrapped by scripts/verify.sh)
ruff check src tests                      # lint
ruff format src tests                     # formatting
mypy src                                  # type check
pytest -v                                 # full test suite

# generation / validation
proceval generate --num-samples 5 --domain arrays --difficulty hard --seed 42 --output out.jsonl
proceval verify out.jsonl                 # re-prove Z3 uniqueness of a dataset
proceval audit out.jsonl                  # mutation audit; exit 1 on any survivor
proceval demo                             # zero-config live walkthrough

# evaluation
proceval eval --dataset out.jsonl --model mock-gpt --output results.json \
              --samples 3 --mock [--strategy best-of-n|sequential-repair] [--max-turns 3]
proceval report results.json              # Rich summary tables
proceval plot --results results.json --output-dir ./figures

# export / release
proceval export-hf out.jsonl --output-dir ./hf_export
proceval push-hf out.jsonl --repo-id user/proceval-v1 [--private]   # needs $HF_TOKEN
python scripts/build_benchmark.py --samples-per-domain 100 --output-dir ./proceval-v1.0 \
       [--publish --repo-id user/proceval-v1-0]
python scripts/generate_official_v1.py [--quick]   # official artifacts/ release
python scripts/generate_assets.py                 # docs/assets figures
python scripts/run_frontier_evals.py --models mock-gpt,gpt-4o-mini   # multi-model leaderboard
python scripts/publish_release.py --repo-id user/proceval-v1         # integrity + publish

# interactive dashboard (requires the ui extra)
proceval ui [--dataset out.jsonl] [--results results.json] [--port 8501]

# harness
./scripts/verify.sh [--silent]            # ruff + mypy + pytest + smoke benchmark
./scripts/agent-task.sh "<task>"          # autonomous loop with circuit breakers
```

## Workflow expectations

- Run `./scripts/verify.sh` before declaring any task complete.
- Add or extend tests in `tests/` for every behavior change; the suite is the
  enforcement mechanism for the invariants above.
- Follow existing style: docstrings over inline comments, strict typing,
  `Sequence`/`Mapping` abstractions in signatures, no print debugging.
- Keep generator statements/templates honest: claims in `statement` text must
  match what Z3 actually proved.
