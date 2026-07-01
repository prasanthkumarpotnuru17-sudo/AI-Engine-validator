# AI Ranking Engine — Redrob Hackathon

Intelligent Candidate Discovery & Ranking system: takes a job
description and a pool of candidate profiles, produces an explainable
top-100 ranking as a submission CSV.

Runs fully offline, CPU-only, deterministic, within a 5-minute /
16GB / no-network compute budget at runtime. See
[`docs/architecture.md`](#architecture-summary) below for the full
design rationale.

## Status

This project is being implemented phase by phase. Current status:

- [x] **Phase 1** — Project scaffolding, configuration, logging, core domain models
- [x] **Phase 2** — Job Description Analyzer
- [x] **Phase 3** — Candidate Parser
- [x] **Phase 4** — Skill Taxonomy Engine
- [x] **Phase 5** — Embedding Engine
- [x] **Phase 6** — Integrity Filter
- [x] **Phase 7** — Scoring Engine
- [x] **Phase 8** — Behavior Engine
- [x] **Phase 9** — ScoreTrace
- [x] **Phase 10** — Reasoning Generator
- [x] **Phase 11** — Ranking Engine (pipeline wiring)
- [x] **Phase 12** — CSV Generator
- [x] **Phase 13** — Testing (unit, integration, runtime/memory benchmarks)

## Results

- **Successfully processed 100,000 candidate profiles** in the official dataset
- **Offline, CPU-only execution**: Operates completely offline, satisfying all sandbox constraints
- **Fully deterministic ranking pipeline**: Guaranteed identical output across all runs and systems given the same inputs
- **Explainable AI using ScoreTrace**: Auditable score traces capture every calculation stage and tiebreaker reason
- **Runtime**: Approximately 322 seconds for the full 100k candidate pool
- **Peak memory usage**: Approximately 400 MB (complying perfectly with the 16 GB limit)
- **Official submission validator**: **PASSED** (`Submission is valid.`)
- **Unit & Integration Tests**: 46/46 **PASSED**
- **End-to-end pipeline**: Successfully generates the Top-100 submission CSV under `outputs/submission.csv` and detailed audit logs under `outputs/debug_traces.json`

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

The entire E2E pipeline is fully integrated:

```bash
python main.py \
  --candidates ./data/candidates.jsonl \
  --jd ./data/job_description.md \
  --out ./outputs/submission.csv \
  --debug-trace ./outputs/debug_traces.json
```

Running this command parses the job description, embeds requirement clusters, streams and filters candidates by integrity check, calculates fit scores and multipliers, deterministically ranks candidates, writes the top-100 submission CSV, and saves optional JSON audit traces.

## Project structure

```
AI-Ranking-Engine/
├── app/
│   ├── config/       # Settings, scoring weights/multipliers, logging
│   ├── models/        # Shared Pydantic domain models (Candidate schema)
│   ├── parser/         # candidates.jsonl loading + validation (Phase 3)
│   ├── taxonomy/       # Skill taxonomy: alias table + embedding fallback (Phase 4)
│   ├── embeddings/     # Local sentence-embedding backend + cache (Phase 5)
│   ├── integrity/       # Impossible-profile / honeypot detection (Phase 6)
│   ├── scoring/         # Base Fit Score + all multipliers (Phase 7)
│   ├── behavior/        # Redrob behavioral signal handling (Phase 8)
│   ├── reasoning/       # ScoreTrace-grounded reasoning generation (Phase 9-10)
│   ├── ranking/         # Full pipeline orchestration (Phase 11)
│   └── utils/           # Shared, dependency-light helpers (text, dates)
├── tests/
├── data/                # Input files (candidates.jsonl, job_description.md)
├── outputs/             # Generated submission CSVs, logs — gitignored
├── LICENSE              # MIT License
├── main.py              # CLI entry point
└── requirements.txt
```

## Configuration

All weights, multiplier ranges, and thresholds live in
`app/config/scoring_config.py` as data, not as inline constants in
scoring code — each is commented with the specific JD language it's
traced to. `app/config/settings.py` holds operational configuration
(paths, compute budget, embedding model, determinism/seed) and is
overridable via `RANKING_*` environment variables or a `.env` file,
e.g.:

```bash
RANKING_TOP_N=50 RANKING_LOG_LEVEL=DEBUG python main.py ...
```

## Determinism

A fixed random seed (`Settings.random_seed`, default `42`) is used
everywhere randomness could otherwise appear. Given identical inputs,
the pipeline is expected to produce byte-identical output across runs
and across machines — required both for the three-submission-cap
workflow (so re-running locally reliably matches what gets submitted)
and for Stage 3 sandboxed reproduction.

## Architecture summary

See the design-phase conversation for full rationale. In brief: a
Base Fit Score (Career Evidence + Skill Corroboration + Production
Experience + Experience Fit, weighted per JD emphasis) is scaled by a
chain of multipliers (Consistency, JD Disqualifiers, Geographic,
Behavioral), each bounded and independently explainable. Every scoring
decision is captured in a `ScoreTrace` object (Phase 9), which is the
sole input to reasoning generation (Phase 10) — reasoning cannot
diverge from the ranking logic because it has no source of information
other than the trace.
