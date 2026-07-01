# Architecture: Module Dependency & Pipeline Flow

This diagram shows how the implemented modules interact end to end,
from CLI invocation to the final submission CSV. It's the reference
for anyone integrating this module from the backend/frontend side —
the only contract that matters externally is **main.py's CLI
interface in → `submission.csv` out**; everything below is internal
wiring.

```mermaid
flowchart TD
    MAIN["main.py (CLI)"]

    subgraph CFG["app/config"]
        SET[settings.py]
        SCFG[scoring_config.py]
        JCFG[jd_config.py]
    end

    subgraph MODELS["app/models"]
        CANDM[Candidate schema models]
    end

    subgraph PARSER["app/parser"]
        JDAN[JD Analyzer]
        CPARSE[Candidate Parser]
    end

    subgraph EMB["app/embeddings (Phase 5)"]
        EMBE[Embedding Engine]
    end

    subgraph TAX["app/taxonomy (Phase 4)"]
        TAXE[Skill Taxonomy Engine]
    end

    subgraph INTEG["app/integrity (Phase 6)"]
        INTF[Integrity Filter]
    end

    subgraph SCORING["app/scoring (Phase 7)"]
        CES[Career Evidence Score]
        PES[Production Experience Score]
        SKC[Skill Corroboration Score]
        EFS[Experience Fit Score]
        BASE[Base Fit Score]
        CONS[Consistency Multiplier]
        DISQ[JD Disqualifier Multiplier]
        GEO[Geographic Multiplier]
        FINAL[Final Score]
    end

    subgraph BEHAV["app/behavior (Phase 8)"]
        BEHM[Behavioral Multiplier]
    end

    ST["ScoreTrace (Phase 9)"]

    subgraph REASON["app/reasoning (Phase 10)"]
        RG[Reasoning Generator]
    end

    subgraph RANK["app/ranking (Phase 11-12)"]
        ORCH[Pipeline Orchestrator]
        SORTN[Sort / Top-N / Tiebreak]
        CSVG[CSV Generator]
    end

    OUT[("outputs/submission.csv")]

    MAIN --> ORCH
    SET --> ORCH
    ORCH --> JDAN
    ORCH --> CPARSE
    CPARSE --> CANDM
    JDAN --> EMBE
    CPARSE --> EMBE
    EMBE --> TAXE
    EMBE --> CES
    CANDM --> TAXE
    JDAN --> TAXE
    JCFG --> JDAN
    TAXE --> SKC
    CANDM --> INTF
    INTF -->|honeypots removed| SCORING
    JDAN --> CES
    JDAN --> PES
    JDAN --> DISQ
    JDAN --> GEO
    CANDM --> BEHM
    SCFG --> SCORING
    SCFG --> BEHM
    CES --> BASE
    PES --> BASE
    SKC --> BASE
    EFS --> BASE
    BASE --> CONS
    CONS --> DISQ
    DISQ --> GEO
    GEO --> BEHM
    BEHM --> FINAL
    FINAL --> ST
    CES -.contributes.-> ST
    PES -.contributes.-> ST
    SKC -.contributes.-> ST
    EFS -.contributes.-> ST
    CONS -.contributes.-> ST
    DISQ -.contributes.-> ST
    GEO -.contributes.-> ST
    BEHM -.contributes.-> ST
    ST --> RG
    RG --> SORTN
    FINAL --> SORTN
    ORCH --> INTF
    ORCH --> SORTN
    SORTN --> CSVG
    CSVG --> OUT
```

## Reading the diagram

**Layering (top to bottom = dependency direction, not execution order):**
`config` and `models` sit at the bottom of the dependency graph —
nearly everything imports from them, they import from nothing internal
to `app/`. `parser` depends only on `models` + `config`. `taxonomy` and
`embeddings` depend on `parser` output but not on each other's
internals — `taxonomy` *calls* the Embedding Engine for its fallback
path, it doesn't reimplement embedding logic. `scoring` and `behavior`
are the two heaviest consumers, pulling from `parser`, `taxonomy`,
`embeddings`, and `integrity`'s filtered output. `reasoning` has
exactly one upstream dependency — `ScoreTrace` — by design, so it
cannot introduce a claim that scoring didn't already produce.
`ranking` is the only module that knows about every other module; it's
the orchestrator, not a place business logic lives.

**Why this shape matters for integration:** the backend never needs to
know about `taxonomy`, `embeddings`, `integrity`, or the multiplier
chain — it calls `main.py` (or imports `app.ranking.pipeline.run_pipeline`
directly, once Phase 11 exists) with a JD file and a candidates file,
and gets a CSV back. The `ScoreTrace` per candidate is a secondary,
optional output (see the Integration Plan from the design phase) for
a future "why this rank" drill-down — the backend can ignore it
entirely and the contract still holds.

**Precompute vs. runtime split** (not shown as a separate diagram
here, but worth restating): `EMBE` (Embedding Engine) is the one node
with a genuinely expensive step — embedding all `career_history` text
across 100K candidates. That step runs once, offline, cached to disk;
everything downstream of it at ranking time is reading precomputed
vectors, which is what keeps the runtime path inside the 5-minute
budget.
