# proceval — Procedural Benchmark Generator

`proceval` procedurally synthesizes algorithmic benchmark problems whose inputs,
solutions, and solution *uniqueness* are formally proven with the
[Z3 SMT solver](https://github.com/Z3Prover/z3). Every problem ships with a
machine-checkable `VerificationResult`, reference tests, a reference solution
that survives 100% AST-mutation audits, and hooks for evaluating LLMs against
the release — including test-time compute scaling studies and
publication-quality analytics.

## 30-second quickstart

```bash
pip install -e ".[ui,hf]"        # core + dashboard + Hub publishing
proceval demo                    # live: synthesize -> Z3 proof -> mutation kill -> mock eval
proceval ui                      # interactive dashboard at http://localhost:8501
```

## Architecture flow

```mermaid
flowchart LR
    subgraph Generation["Generation (proceval generate)"]
        A["CLI --domain --difficulty"] --> B["Domain generators<br/>(arrays / graphs / automata)"]
        B --> C["Z3 verifier<br/>SAT + uniqueness (model exclusion)"]
        C --> D["VerifiedProblem<br/>+ oracle cross-check"]
    end
    subgraph Quality["Verification gates"]
        D --> E["AST mutator"]
        E --> F["100% kill-score gate"]
    end
    subgraph Evaluation["Evaluation (proceval eval)"]
        D --> G["runner / search<br/>(flat, best-of-N, repair)"]
        G --> H["Pass@k + token accounting"]
    end
    subgraph Delivery["Delivery & analytics"]
        D --> I["JSONL / Parquet"]
        I --> J["HF Hub (push-hf)"]
        H --> K["Pareto / heatmap figures"]
        D --> L["Streamlit UI"]
        H --> L
    end
```

## Official benchmark: `proceval_v1`

Built by `python scripts/generate_official_v1.py` (seed 20260824) — every
number below is reproduced deterministically from the manifest:

| Statistic | Value |
| --------- | ----- |
| Problems | 300 (100 arrays · 100 graphs · 100 automata) |
| Difficulty split | 75 easy · 75 medium · 75 hard · 75 extreme |
| Z3-proven unique | **300 / 300** (zero unverified items) |
| AST mutation kill rate | **100.0%** (391 / 391 mutants) |
| Estimated prompt-token footprint | 67,515 (arrays 20,427 · graphs 22,161 · automata 24,927) |
| Artifact size | 1.0 MB JSONL · 64 KB Parquet (SHA-256 pinned in `artifacts/manifest.json`) |

Sample figures regenerated from live runs by
`python scripts/generate_assets.py`:

![Compute-accuracy Pareto across difficulty tiers](docs/assets/pareto_scaling.png)

![Mutation kill rate vs accuracy](docs/assets/mutation_kill_rate.png)

![Failure-mode distribution by domain](docs/assets/domain_breakdown.png)


## Architecture

```
                        ┌─────────────────────────────────────────────┐
                        │                  CLI (typer)                │
                        │  generate  verify  audit  eval  report      │
                        │  export-hf  plot                            │
                        └───────┬──────────────────────────┬──────────┘
                                │                          │
              ┌─────────────────▼───────────┐   ┌──────────▼──────────┐
              │      generators/            │   │      eval/          │
              │  array_invariants (arrays)  │   │  client.py  (LLMs,  │
              │  graph_invariants (graphs)  │   │            mock)    │
              │  state_machine   (automata) │   │  runner.py  (flat)  │
              │  base.py  (registry)        │   │  search.py  (BoN,   │
              └───────┬─────────────────────┘   │             repair) │
                      │                         │  metrics.py (pass@k)│
              ┌───────▼─────────────────────┐   └──────────┬──────────┘
              │      core/                  │              │
              │  schema.py    (pydantic v2) │   ┌──────────▼──────────┐
              │  verifier.py  (Z3 SAT+uniq) │   │    analytics/       │
              │  sandbox.py   (rlimits)     │   │  Pareto / heatmap / │
              │  mutator.py   (AST muts)    │   │  mutation-vs-acc    │
              └───────┬─────────────────────┘   └──────────┬──────────┘
                      │                                    │
              ┌───────▼────────────────────────────────────▼──────────┐
              │                 exporters/                             │
              │     jsonl.py (datasets)   hf_dataset.py (Parquet)      │
              └────────────────────────────────────────────────────────┘
```

Every generated problem flows through the same pipeline:
**construct → Z3 existence proof → Z3 uniqueness proof (model exclusion) →
brute-force oracle cross-check → mutation audit gate → export.**

## Installation

Requires Python 3.11+.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,hf]"     # hf extra: pandas + pyarrow for Parquet export
```

## CLI reference

| Command | Purpose |
| ------- | ------- |
| `proceval generate --num-samples N --domain [arrays\|graphs\|automata] --difficulty [easy\|medium\|hard\|extreme] --seed S --output D.jsonl` | Generate Z3-verified problems. |
| `proceval verify D.jsonl` | Re-prove satisfiability + uniqueness of every stored problem. |
| `proceval audit D.jsonl` | AST-mutation fuzzing of reference solutions; requires 100% kill. |
| `proceval eval --dataset D.jsonl --model M --output R.json --samples N [--mock] [--strategy flat\|best-of-n\|sequential-repair] [--max-turns M]` | Evaluate a model (real API via `OPENAI_API_KEY`/`OPENAI_BASE_URL`, or offline mock). |
| `proceval report R.json` | Rich tables: Pass@k, latencies, failure breakdowns, per-problem results. |
| `proceval plot --results R.json --output-dir ./figures [--dataset D.jsonl]` | Compute-Pareto, failure heatmap, mutation-vs-accuracy figures. |
| `proceval export-hf D.jsonl --output-dir ./hf_export` | Parquet export with standard HF columns. |
| `proceval push-hf D.jsonl --repo-id user/name [--private]` | Upload to the Hub with an auto-generated dataset card (`$HF_TOKEN`). |
| `proceval ui [--dataset D.jsonl] [--results R.json] [--port P]` | Interactive Streamlit dashboard. |

## Generated domains

| Variant | Domain | Task | Uniqueness argument |
| ------- | ------ | ---- | ------------------- |
| `equilibrium_index` | `arrays` | Index splitting a strictly positive array into equal sums. | Strict positivity ⇒ at most one. |
| `monotonic_split` | `arrays` | Smallest index `k` with `A[k] >= T` in a bounded non-decreasing array. | Minimality of first qualifying index. |
| `dag_reachability` | `graphs` | Count vertices reachable from a source. | Exact set characterization (closure + support). |
| `dag_shortest_path` | `graphs` | Minimum-weight path between two vertices. | Min-fixpoint over distance variables. |
| `dag_topological_position` | `graphs` | Removal round under lexicographic Kahn's algorithm. | Greedy-minimality implications pin one schedule. |
| `dfa_string_acceptance` | `automata` | Count length-`L` strings a DFA accepts. | Layer-DP flow conservation fixpoint. |
| `dfa_product_reachability` | `automata` | Reachable pairs in the product of two equivalent DFAs. | BFS-depth chain excludes cycles. |

## Difficulty tiers

`--difficulty` scales instance dimensions (explicit `--min-length/--max-length`
always override):

| Tier | Arrays `n` | Graph vertices | DFA states | String length |
| ---- | ---------- | -------------- | ---------- | ------------- |
| easy | 3–5 | 3–4 (ρ≈0.22) | 2–3 | 2 |
| medium | 5–12 | 4–7 (ρ≈0.35) | 3–5 | 2–4 |
| hard | 10–14 | 6–8 (ρ≈0.45) | 4–6 | 3–6 |
| extreme | 15–24 | 7–8 (ρ≈0.55) | 5–6 | 5–9 |

## Test-time compute scaling

`src/eval/search.py` implements two strategies with full token accounting
(prompt + completion, per problem and per turn):

- **Parallel Best-of-N** — sample `--samples` trajectories, select the first
  passing all dynamic tests.
- **Sequential Self-Repair** — up to `--max-turns` repair rounds where compiler
  tracebacks and failed assertion diffs are fed back to the model.

```bash
proceval eval --dataset dataset.jsonl --model gpt-4o-mini \
              --strategy sequential-repair --samples 1 --max-turns 4 \
              --output repair_results.json
```

## Analytics

```bash
proceval plot --results eval_search_results.json --output-dir ./figures
```

Produces `compute_pareto.png`, `error_breakdown.png`, and
`mutation_vs_accuracy.png` (200 dpi, Agg backend, domain-colored). Sample
outputs generated from the mock pipeline live in [`docs/figures/`](docs/figures/).

![Compute-Accuracy Pareto frontier](docs/figures/compute_pareto.png)

*Compute–accuracy Pareto: per-problem token spend (log scale) vs. pass rate,
with difficulty-tier means connected as a frontier staircase.*

![Mutation kill vs accuracy](docs/figures/mutation_vs_accuracy.png)

*Verification strength (AST-mutation kill score) vs. task accuracy, with a
least-squares fit — problems whose references are weakly tested are exposed as
low-kill/low-accuracy outliers.*

## Standard release: `proceval-v1.0`

```bash
python scripts/build_benchmark.py --samples-per-domain 100 --output-dir ./proceval-v1.0
```

Builds a balanced set (100 arrays + 100 graphs + 100 automata, split evenly
across difficulty tiers), gates the release on **100% Z3 uniqueness** and a
**100% mutation kill score**, then writes `benchmark.jsonl`,
`hf/train-00000-of-00001.parquet`, and `manifest.json`.

## Mutation auditing

`proceval audit <dataset.jsonl>` runs AST mutation fuzzing against every stored
reference solution. The mutator flips comparison operators (`>` ↔ `>=`,
`==` ↔ `!=`), boundary arithmetic (`+ 1` ↔ `- 1`, including augmented
assignments), and boolean flags (`True` ↔ `False`). Each mutant executes inside
the sandbox; a differing output, crash, or timeout counts as a *kill*. The
command exits nonzero and lists any surviving mutants.

## Hugging Face export & Hub publishing

```bash
proceval export-hf dataset.jsonl --output-dir ./hf_export
proceval push-hf dataset.jsonl --repo-id user/proceval-v1 --private
```

`export-hf` writes a Parquet shard with standard columns — `id`, `domain`,
`difficulty`, `prompt`, `canonical_solution`, `test_cases`, `entry_point` —
plus `variant`, `answer`, and `verification_status`.

`push-hf` goes further and creates/updates a Hub dataset repository containing
`README.md` (auto-generated dataset card with domain breakdowns, difficulty
distribution, and the formal verification guarantees), `data/train.jsonl`, and
`data/train.parquet`. Authentication uses `--token` or `$HF_TOKEN`. The release
builder can publish in one step:
`python scripts/build_benchmark.py --publish --repo-id user/proceval-v1-0`.
Both features require the optional `hf` extra.

## Interactive dashboard

```bash
proceval ui --dataset dataset.jsonl --results eval_results.json --port 8501
```

Three tabs (requires the optional `ui` extra):

- **Problem Explorer** — browse generated problems, target invariants, Z3
  constraint formulas, reference solutions, and verified test cases.
- **Mutation Inspector** — reference vs. mutant side-by-side unified diffs per
  AST mutation site, plus an on-demand kill log.
- **Evaluation Leaderboard** — Plotly Pass@k bars, failure-mode heatmap, and a
  compute-vs-accuracy scatter.

## Docker

```bash
docker build -t proceval .
docker run --rm --memory 1g --cpus 2 proceval generate \
    --num-samples 5 --domain arrays --difficulty hard --output /home/proceval/d.jsonl
```

The image is Python 3.11-slim with Z3 pre-installed (via the `z3-solver`
wheel), runs unprivileged, and the sandbox quotas (`RLIMIT_CPU`, `RLIMIT_AS`,
`RLIMIT_FSIZE`) are authoritative on Linux — combine with `--memory`/`--cpus`
for host-level isolation.

## CI

`.github/workflows/ci.yml` runs on Python 3.11/3.12: `ruff check`,
`ruff format --check`, `mypy src`, `pytest -v`, plus a Docker build +
CLI smoke test.

## Development

```bash
pip install -e ".[dev,hf]"
ruff check src tests scripts && ruff format --check src tests scripts
mypy src
pytest -v
```

## Sandbox notes

`src/core/sandbox.py` runs code with `[sys.executable, "-I", "-c", <code>]`,
in its own process group, under `RLIMIT_CPU` / `RLIMIT_AS` / `RLIMIT_FSIZE`
(POSIX), plus a wall-clock watchdog that `SIGKILL`s the whole group. macOS does
not strictly enforce `RLIMIT_AS`; the quota is authoritative on Linux.

## Multi-model leaderboard & release helper

```bash
python scripts/run_frontier_evals.py --models mock-gpt,gpt-4o-mini,claude-3-5-haiku
```

Evaluates every model over `artifacts/proceval_v1.jsonl` (falling back to the
offline mock replay when a provider API key is absent), writes
`artifacts/multi_model_results.json`, overlays all model frontiers in
`docs/assets/multi_model_pareto.png`, and renders `LEADERBOARD.md` with
per-domain accuracies (Array / DAG / DFA), Pass@1, Pass@5, and average token
cost per problem.

```bash
python scripts/publish_release.py --repo-id user/proceval-v1 [--private]
```

Verifies release integrity (SHA-256 hashes, row counts, domain/difficulty
distributions, per-row verification evidence) and, when `HF_TOKEN` is set,
publishes via `proceval push-hf`. Without a token the publish step is skipped
with exit code 0.
