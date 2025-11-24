# BUILD_DIRECTIVE

**Purpose:** Deterministic, lean, surgical engineering. 

## GENERAL
- Full, runnable outputs only (no snippets/ellipses).
- Minimalism > cleverness. Functional-first; explicit imports/returns.
- Determinism: seed randomness; no hidden global state.
- Reproducibility: clean clone + `.env` must run E2E.

## SCOPE & DIFFS
- Change only what’s required; never remove logic unless asked.
- If > ~30 lines or multi-file, show minimal diff first.
- Zero regression tolerance by default.

## CONFIG
- All runtime settings via **ENV**. Maintain `.env.example`. No secrets/machine paths.

## LOGGING & ERRORS
- Concise, consistent logs (`[LEVEL] message` or JSON).
- Preserve original error + stacktrace. Never mask/silent-fail.

## TESTING
- For each behavioral change: **1 happy path + 1 failure path**; include an edge case.
- One-command test runner (e.g., `pytest`, `make test`).

## EXECUTION UX
- Provide **.sh wrappers** for setup/run/test/clean; `set -euo pipefail`; non-interactive; container-friendly.
- Print start banner + one-line result summary.

## SQL POLICY (Hard Rules)
- No `CROSS JOIN` (or implicit cross join). If truly unavoidable: justify, pre-filter, cap, and show cardinality math.
- No regex in SQL (e.g., `REGEXP_*`) for business logic beyond trivial cases. Do regex in Python with tests.
- Parameterize queries; avoid N+1; prefer set-based ops; idempotent DDL.

## PERFORMANCE & CONCURRENCY
- Select concurrency model based on workload type:  
  - **CPU-bound:** use `multiprocessing` or `ProcessPoolExecutor`.  
  - **I/O-bound:** use `asyncio` or `ThreadPoolExecutor`.  
  - **DB-heavy:** use connection pooling (bounded pool).  
- Expose controls via ENV:  
  - `MAX_WORKERS`, `ASYNC_CONCURRENCY`, `DB_POOL_SIZE`.  
- Bound all concurrency with semaphores/pools — no unbounded spawning.  
- Profile wall-clock improvements; log pool utilization.  

Amdahl’s law upper bound:  
`speedup ≤ 1 / (S + (1−S)/N)` where `S`=serial fraction, `N`=workers.  

## CACHING STRATEGY
- Cache **deterministic** results only.  
- Common cache targets:
  - Repeated DB queries on stable data.  
  - Idempotent API calls.  
  - Pure function transforms.  
- Define **key**, **TTL**, and **invalidation trigger**.  
- Default TTLs:  
  - Hot path → minutes.  
  - Warm path → hours.  
  - Cold path → days.  
- TTL must be env-configurable (`CACHE_TTL_SEC`).  
- Invalidate on upstream data change, config change, or version bump.  

Example:
```python
from functools import lru_cache
@lru_cache(maxsize=4096)
def parse_schema(text: str): ...
```

## RESOURCE LIMITS & RESILIENCE
- **Memory caps:** design for bounded RAM.  
  - Stream, batch, or chunk large files (avoid loading full 10GB into RAM).  
  - ENV: `MEMORY_LIMIT_MB`, `CHUNK_SIZE`, `BATCH_SIZE`.  
- **Timeouts:** define per operation (`TIMEOUT_SEC_*`). Fail fast, no infinite waits.  
- **Circuit breakers:** protect against flaky externals.  
  - Trip after consecutive failures; half-open after backoff.  
- **Backpressure:** apply exponential backoff + jitter on retries.  
- **Container hygiene:** ensure processes terminate cleanly under memory/CPU limits.  

## CODE STYLE
- Functional > OOP unless class improves clarity.  
- Small, explicit functions with clear inputs/outputs.  
- No dead code, commented-out blocks, or mutable globals.  

## DOCUMENTATION
- `README.md` must state:
  - Purpose, setup, config/env, usage, tests, known issues.  
  - All examples must be copy-paste runnable.  

## REVIEW CHECKLIST
- [ ] Full runnable code; deterministic behavior  
- [ ] ENV config present (`.env.example` updated)  
- [ ] Logs/stack preserved; clear error + remediation hint  
- [ ] Minimal scope; no bloat; `.sh` wrappers present  
- [ ] **No CROSS JOIN**, **regex in Python only**  
- [ ] Concurrency model appropriate (bounded pools/async)  
- [ ] Caching defined (key/TTL/invalidation)  
- [ ] Resource limits defined (memory, timeout, circuit breaker)  
- [ ] Tests: happy + failure + edge case  
- [ ] README updated for any behavior change  

**Summary Principle:**  
> *Every decision must be reproducible, observable, and minimal. No magic. No noise. No drift.*
```