# Exposure — Stage 1 Architecture & Design

## 1. Overview

Stage 1 implements the Exposure HTTP service: tracking deployed software versions from scans, matching published advisories against running packages, computing fleet risk and daily patch plans within maintenance windows and slot limits, and surviving sudden container kills (`SIGKILL`) with full state and idempotency durability.

## 2. Technology Stack & Deployment

- **Runtime**: Python 3.12 (`python:3.12-slim`), ASGI server via `uvicorn` (single worker, `--loop uvloop --http httptools`, `--backlog 2048`) + `starlette` (lightweight routing/HTTP only, `redirect_slashes=False`).
- **Why Python + Starlette + Uvicorn (single worker)**:
  - Exact arbitrary-precision integer arithmetic natively (spec §1: exact arithmetic, unbounded non-negative `day`).
  - Zero Pydantic coercion traps: all JSON parsing uses a dedicated strict parser (`strict_json.py`) built on stdlib `json.loads` with `object_pairs_hook` (rejects duplicate keys) and `parse_constant` (rejects `NaN`/`Infinity`).
  - Single-worker `asyncio` event loop with synchronous state-check → WAL-fsync → in-memory-apply transitions guarantees strict linearizability across 50+ concurrent in-flight requests with zero lock contention or race conditions.
  - Sub-10ms typical latency and ~1s cold start (well inside 1s per-request and 60s startup limits), zero outbound network calls at runtime.
- **Container & Configuration**:
  - `Dockerfile`: installs pinned `uvicorn[standard]` and `starlette` during `docker build`, creates `/data`, copies application code, starts `uvicorn` bound to `0.0.0.0:${PORT:-8000}`.
  - `DATA_DIR` env var defaults to `/data` (preserved on container writable layer across `docker kill` / `docker start`).
  - `RUN.md`: provides exact `docker build` and `docker run -e PORT=<port> -p <port>:<port>` commands with no manual setup.

## 3. Module Layout (`stage-1/`)

```text
stage-1/
├── DESIGN.md
├── Dockerfile
├── RUN.md
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── main.py          # ASGI app, routes, middleware, error handlers, startup recovery
│   ├── strict_json.py   # Strict JSON parsing, type/range/regex validators
│   ├── domain.py        # Versions, ranges, fix_by bands, weights, state model & mutations
│   ├── planner.py       # Multi-day Min-Cost Flow patch planner + proactive freshness upgrades
│   └── storage.py       # Atomic epoch snapshots + CRC32-framed fsync WAL + export/import
└── tests/
    ├── test_api.py      # Unit + adversarial contract/edge-case tests
    └── benchmark.py     # Multi-seed benchmark against Stage 1 starting policy via world_1.py
```

## 4. In-Memory Data Model

All lookups and mutations run in memory with $O(1)$ / small-$O(N)$ indexes:

- `highest_accepted_day: int` (initial `0`; rises only on `200`/`201` state-changing responses).
- `tokens: dict[str, Caller]` mapping active bearer token → `Caller(kind="role"|"team", id="feed"|"scanner"|"ops"|<team_id>)`.
- `caller_tokens: dict[str, str]` mapping `caller_key` (`role:feed`, `role:scanner`, `role:ops`, `team:<id>`) → active token.
- `seen_tokens: set[str]` of every token ever held since reset (enforces `409 token_taken`).
- `teams: dict[str, Team]` (`team_id`).
- `deployments: dict[str, Deployment]` (`deployment_id`, `team_id`, `criticality`, `windows` preserving provided order, `packages: dict[str, str]`, `last_scan_day: int | None`).
- `releases: dict[str, dict[str, int]]` (`package -> {version_str: day}`) + cached sorted version list `sorted_releases: dict[str, list[tuple[tuple[int,int,int], str]]]` maintained on each release for fast binary/linear lookup.
- `advisories: dict[str, Advisory]` (`advisory_id`, `package`, `ranges` with pre-parsed version tuples, `severity`, `likelihood`, `published_day`, `exploited_day`).
- `advisories_by_package: dict[str, list[str]]` for fast scan/advisory matching.
- `exposures: dict[str, dict[str, Exposure]]` (`deployment_id -> {advisory_id: Exposure(package, version, opened_day, fix_by)}`).
- `plans: dict[int, Plan]` (`day -> {day, slots, upgrades}`).
- `idempotency: dict[str, dict[str, IdemRecord]]` (`caller_key -> {key: {method, path, body_canonical, status, response}}`).

### Core Invariants Enforced

1. **Running software**: Only `POST /deployments/{id}/scans` mutates `deployment.packages` and `deployment.last_scan_day`. `POST /plans` never mutates deployments or exposures.
2. **Exposure lifecycle**:
   - Recomputed for affected deployment(s) on every accepted `POST /advisories` and `POST /deployments/{id}/scans`.
   - If an already-open exposure `(deployment_id, advisory_id)` still holds after a scan (even on a different vulnerable version or different range of the same advisory), keep `opened_day` and `fix_by` unchanged and update `version`.
   - If it stops holding, delete it; if it later holds again, open a brand-new exposure with the new `opened_day` and newly computed `fix_by`.
   - `fix_by`: `+7` (`severity >= 90`), `+30` (`70..89`), `+90` (`40..69`), `+180` (`0..39`).
   - `overdue`: `highest_accepted_day > fix_by` (computed dynamically on read).
   - `exploited`: `advisory.exploited_day is not None` (computed dynamically on read).
3. **Deployment changes**: `POST /deployments/{id}/changes` updates `criticality` and/or `windows` (preserving order) without modifying any open exposure's `fix_by`.

## 5. Strict Request Pipeline & Validation Contract

Every endpoint enforces the exact spec §4 precedence order, stopping at the first failure:

1. **Token (`401 unauthenticated`)**: Required on all endpoints except `/health` and `/_test/*`. Header must be `Authorization: Bearer <token>` matching an active token in `tokens`. Rotated-out tokens return `401`.
2. **Authorization (`403 forbidden`)**:
   - `feed`: `POST /releases`, `POST /advisories`, `POST /advisories/{id}/exploited`
   - `scanner`: `POST /deployments/{id}/scans`
   - `team`: `GET /deployments/{id}` (own only), `GET /exposures` (own only)
   - `ops`: `POST /plans`, `POST /deployments/{id}/changes`, `POST /tokens`, `GET /deployments/{id}`, `GET /exposures`, `GET /advisories/{id}`, `GET /summary`
3. **Path IDs (`404 not_found`)**:
   - `deployment_id` in `/deployments/{id}`, `/deployments/{id}/scans`, `/deployments/{id}/changes` (for `team` callers, another team's deployment returns `404 not_found`, not `403`).
   - `advisory_id` in `/advisories/{id}`, `/advisories/{id}/exploited`.
   - On `GET /exposures`, optional query param `deployment_id` is checked for existence and team ownership (`404 not_found`).
4. **Headers & Body Validation (`422 validation_failed`)**:
   - All 7 mutating operational endpoints require `Idempotency-Key` header of length `1..200` (no control characters).
   - Body must be valid UTF-8 JSON object; reject duplicate keys, `NaN`/`Infinity`, unknown keys at any nesting level, missing required fields, wrong types (explicitly reject `bool` and `float` for integer fields; reject `null` except for range `introduced`/`fixed`).
   - Regexes use `re.ASCII` + `re.fullmatch` (never `$` which matches trailing `\n`):
     - Package: `[a-z0-9][a-z0-9-]{0,63}`
     - IDs (`team_id`, `deployment_id`, `advisory_id`): `[A-Za-z0-9_.:-]{1,64}`
     - Version: `(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})`
   - Range objects: exact keys `introduced` and `fixed`; if both non-null, `version(introduced) < version(fixed)`.
   - `POST /advisories`: `1 <= len(ranges) <= 10`, `0 <= severity <= 100`, `0 <= likelihood <= 1000`.
   - `POST /deployments/{id}/scans`: no duplicate `package` entries in `packages`.
   - `POST /deployments/{id}/changes`: `day` plus at least one of `criticality` (`1..5`) or `windows` (non-empty list of distinct ints `0..6`).
   - `POST /tokens`: `day`, non-empty string `token`, and **exactly one** of `role` (`"feed"` or `"scanner"`) or `team_id` (valid ID format).
   - `POST /plans`: `day >= 0`, `0 <= slots <= 1000`.
   - `GET /exposures`: `limit` strict integer `1..500` (default `100`); `after` must be `<id1>/<id2>` where both parts match the ID regex (neither ID needs to exist in state).
5. **Idempotency Replay (`§12`)**:
   - Scoped to `caller_key` (survives token rotation).
   - Canonical body = `json.dumps(parsed_body, sort_keys=True, separators=(",", ":"))`.
   - If key exists for `caller_key`:
     - Same `method`, `path`, and `body_canonical` → return stored `(status, response)` verbatim without changing state (recognized before `stale_time`!).
     - Different `path` or `body_canonical` → return `409 idempotency_key_reuse` without overwriting stored record.
6. **Stale Time (`409 stale_time`)**:
   - If `day < highest_accepted_day` → persist idempotency refusal record to WAL and return `409 stale_time`.
7. **State Checks**:
   - `POST /tokens`: unknown `team_id` → `404 not_found`; token in `seen_tokens` → `409 token_taken`.
   - `POST /releases`: duplicate `(package, version)` → `409 already_released`.
   - `POST /advisories`: duplicate `advisory_id` → `409 already_exists`.
   - `POST /advisories/{id}/exploited`: already flagged → `409 already_exploited`.
   - `POST /deployments/{id}/scans`: any `(package, version)` not released → `409 unknown_release`.
   - `POST /plans`: `day` already in `plans` → `409 already_planned`.
   - All Step 7 refusals are persisted as idempotency refusal records before responding.

All errors use `{"error": {"code": "<code>", "message": "<text>"}}`.

## 6. Crash-Safe Persistence (`SIGKILL`) & State Transfer

### Durability (`storage.py`)
- Files in `DATA_DIR`:
  - `manifest.json`: `{"epoch": <int>}`
  - `snap.<epoch>.json`: complete epoch snapshot
  - `wal.<epoch>.log`: append-only framed records `[4B uint32 length][4B uint32 crc32][UTF-8 JSON payload]`
- **Write path**:
  - Every mutating request that reaches Step 6/7 constructs one atomic WAL event (containing either `{state_mutation, idem}` on success or `{idempotency_only, idem}` on Step 6/7 refusal), appends the CRC32-framed record to `wal.<epoch>.log`, calls `flush()` + `os.fsync()`, applies the mutation in memory, and only then returns the HTTP response.
- **Reset / Import path**:
  - Validate input fully before touching disk.
  - Write `snap.<epoch+1>.json.tmp` → `fsync` → `os.replace` to `snap.<epoch+1>.json`; create & `fsync` empty `wal.<epoch+1>.log`; `fsync(DATA_DIR)`; write `manifest.json.tmp` → `fsync` → `os.replace` to `manifest.json`; `fsync(DATA_DIR)`; swap in-memory state; delete old epoch files.
  - Crash at any point leaves either the complete old epoch or the complete new epoch intact.
- **Recovery on startup**:
  - Read `manifest.json` (if absent, start empty at epoch 0).
  - Load `snap.<epoch>.json`, replay valid CRC32 records from `wal.<epoch>.log`. If a trailing partial/corrupt record exists (mid-write crash before response was ever sent), truncate at last valid offset and `fsync`.

### Export / Import (`GET /_test/export`, `POST /_test/import`)
- Export envelope:
  ```json
  {
    "format": "exposure.stage1.snapshot.v1",
    "checksum": "<sha256 hex of 'exposure.stage1.snapshot.v1:' + canonical_state_json>",
    "state": { ... }
  }
  ```
- Includes ALL state: `highest_accepted_day`, `teams`, `deployments` (including `packages`, `last_scan_day`, `windows` order), `tokens`/`caller_tokens`, `seen_tokens`, `releases`, `advisories`, `exposures`, `plans`, and `idempotency`.
- Deterministic checksum (no per-process random secret) allows cross-container export/import while rejecting foreign, corrupted, or malformed documents with `422 validation_failed` without mutating existing state.

## 7. Optimal Patch-Planning Policy (`planner.py`)

The starting policy (§14) suffers from five structural inefficiencies:
1. It upgrades to the *oldest* safe version for a single advisory instead of the best/newest safe version (failing to bundle co-occurring advisories and leaving packages stale).
2. It ranks individual exposures instead of `(deployment, package)` actions.
3. It ignores maintenance window scarcity (deferring a weekly-window deployment costs 7 days of loss vs. 1 day for a daily-window deployment).
4. It ignores upcoming `fix_by` overdue cliffs (5× jump before the next window) and weekend slot bottlenecks.
5. It ignores advisory `likelihood` (expected 10× jump from exploitation).

### Our Multi-Day Optimization Algorithm

Given `day` $d$ and `slots` $S$ (if $S = 0$, return `[]`):

1. **Action-Level Target Version Selection**:
   - Group all open exposures by `(deployment_id, package)` across the **entire fleet** (all deployments, not just today's in-window ones, so future-day contention is modeled accurately).
   - For each `(deployment_id, package)` with running version $v_{\text{cur}}$, inspect all released versions $v > v_{\text{cur}}$.
   - Score each candidate $v$ by the remaining expected risk over a 14-day horizon of advisories covering $v$ (accounting for existing `fix_by` on still-open advisories and newly opened `fix_by` if $v$ would enter any advisory). Pick the candidate minimizing remaining expected risk, breaking ties toward the **newest** released version (maximizing immunity to future advisories).
   - Keep items that close at least one open exposure.

2. **Bayesian Expected Daily Weight Reduction $\Delta w_i(t)$**:
   - For each day $t \in [d, d + H - 1]$ ($H = 14$):
     - Exact overdue factor: $O(t) = 5$ if $t > \text{fix\_by}$ else $1$.
     - Expected exploit factor $\mathbb{E}[E(t)]$:
       - $10$ if `exploited_day is not None and exploited_day <= t`.
       - $1$ if $t = d$ and not exploited.
       - For $t > d$ and not yet exploited: given $p = \text{likelihood} / 1000$ and survived days $s = \max(0, d - \text{published\_day})$, using exponential hazard $\tau = 10$ days:
         $$p_{\text{post}} = \frac{p \cdot e^{-s/10}}{(1 - p) + p \cdot e^{-s/10}}, \quad \mathbb{E}[E(t)] = 1 + 9 \cdot p_{\text{post}} \cdot \left(1 - e^{-(t - d)/10}\right)$$
     - $\Delta w_i(t)$ sums $c \cdot s \cdot O(t) \cdot \mathbb{E}[E(t)]$ over exposures closed by $v_{\text{best}}$ minus any exposures opened by $v_{\text{best}}$.

3. **Exact Multi-Day Min-Cost Assignment (15-Node Residual Day Graph)**:
   - Horizon nodes: days $k \in \{0, \dots, 13\}$ (day $d + k$) plus node $14$ ("unpatched past horizon", infinite capacity).
   - Day capacities: $C_0 = S$ (exact today); for $k \ge 1$, estimate weekday capacity from the most recent stored plan for weekday $(d + k) \bmod 7$ (falling back to $S$), scaled by a headroom factor $\alpha \in (0, 1]$ (e.g., `0.75`, tuned via benchmark on `world_1.py`) to reserve room for newly arriving advisories.
   - Edge cost for scheduling item $i$ on an in-window day $k$: $\text{cost}(i, k) = \sum_{t=d}^{d+k-1} \Delta w_i(t)$ (note $\text{cost}(i, 0) = 0$). For node $14$: $\sum_{t=d}^{d+H-1} \Delta w_i(t) + 7 \cdot \Delta w_i(d + H - 1)$.
   - Solve to global optimality via greedy initialization followed by negative-cycle / negative-augmenting-path elimination on the 15-node day-to-day residual graph (Bellman-Ford over 15 nodes; capped at 200 iterations, converges in < 3 ms in Python).
   - Take all items assigned to day $k = 0$ (today) as today's primary upgrades.

4. **Rule 4 Guarantee**:
   - If `len(upgrades) < S`, check whether any remaining in-window `(deployment_id, package)` still has a closable open exposure (including severity-0 or non-positive-net-benefit edge cases) and add them (highest net benefit first, tie-broken deterministically) until `len(upgrades) == S` or none remain.

5. **Spare-Slot Proactive Freshness Upgrades** (benchmarked on `world_1.py`):
   - If `len(upgrades) < S` (all closable open exposures on today's in-window deployments are already handled), evaluate in-window `(deployment_id, package)` pairs not yet in `upgrades` that have a newer released version $v_{\text{safe}}$ lying outside **all** known advisories' ranges (pick the newest such $v_{\text{safe}}$).
   - Score candidates by `criticality * (7 / len(windows)) * fleet_pkg_popularity * staleness_exposure_prob`, where `staleness_exposure_prob` estimates the probability that the current version rank is hit by a future advisory while $v_{\text{safe}}$ is not.
   - Builder must benchmark both with and without proactive spare-slot upgrades (and tune $\alpha$ / horizon $H$) across multiple `world_1.py` seeds (including `largest()`) and pick the highest-scoring compliant configuration.

## 8. Performance & Verification Targets

- Per-request latency: p99 < 50 ms, max < 250 ms even under 50 concurrent in-flight requests and `largest()` data volume (300 deployments, 100 packages, 3,000 releases, 600 advisories, 180 days).
- Cold start & restart recovery: < 2 s (limit 60 s).
- Exposure score: significantly lower loss than the §14 starting policy across diverse `world_1.py` seeds (both default and `largest()` profiles) with zero rule violations.
