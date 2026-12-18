# Exposure — Stage 4 Architecture & Design

## 1. Overview

Stage 4 extends the Stage 3 Exposure service (copied forward into `stage-4/`, leaving `stage-1/`, `stage-2/`, and `stage-3/` untouched) with all six Stage 4 capabilities strictly per `stage-4.md`, while preserving 100% of Stage 1–3 requirements (ecosystems, version orders, shared slots, yanks, freezes, release `requires`, `via`, `as_of`, crash safety, idempotency, and `GET /dashboard`):

1. **Advisory amendments & withdrawals**: `POST /advisories/{advisory_id}/amendments` and `POST /advisories/{advisory_id}/withdrawal` (`feed`, idempotent). Advisory records always expose current `ranges` and `severity`, plus `amended_day` (`int | null`) and `withdrawn_day` (`int | null`). Amending, withdrawing, or flagging a withdrawn advisory returns `409 withdrawn`.
2. **Exploits found late (`since`)**: `POST /advisories/{advisory_id}/exploited` accepts optional `since` (`int`, `0 <= since <= day`; else `422 validation_failed`, `< published_day` -> `409 before_publication`). Sets `exploited_day = since` (or `day` if omitted) while recording acceptance sequence for exact `known` queries.
3. **Moment-ordered exposures & dynamic `fix_by`**: Every accepted mutation gets a strictly increasing `accept_seq`. Requests order by `(day, accept_seq)`. An exposure's `fix_by` is computed dynamically from its `opened_day` and the advisory's `severity` on the day read (`highest_accepted_day` or `as_of`).
4. **Late scans & Reading what was known (`known`)**: `POST /deployments/{deployment_id}/scans` allows `day >= max(scan_floor_day, highest_accepted_day - 14)` (lower -> `409 stale_time`). A late scan rewrites the affected deployment's exposure timeline by exact `(day, accept_seq)` replay. `GET /exposures` and `GET /summary` accept `known` with `as_of` (`max(as_of, known_floor_day) <= known <= highest_accepted_day`, checked after `as_of`; `known` without `as_of` -> `422`), reconstructing day `as_of` exactly as known before the first accepted request with `day > known`.
5. **Accepted risk (`POST /acceptances`)**: `team` (own deployments) or `ops` accepts an open exposure until `until >= day` (`201`, idempotent; unknown/other-team deployment -> `404 not_found`, not currently exposed / unknown / withdrawn advisory -> `409 not_exposed`). Exposure records carry `accepted_until` (max `until` among acceptances covering the day read, or `null`). Accepted exposures are not `overdue`, weigh `0` in `risk`, and are excluded from Rule 4.
6. **Stage 4 Patch Planner (revisions, late flags, accepted risk, late scans & failed/interrupted teams)**: Extends Stage 3's bundle-aware shared-slot multi-day Lagrangian + knapsack planner with:
   - Acceptance-aware risk & Rule 4 exclusion (zero risk during `[from, until]`, expiring-acceptance lookahead, soft discounting of low-severity exposures eligible for future acceptance).
   - Dynamic current-severity `fix_by`, withdrawn advisory filtering, and newest-clean-version preference (immune to 1-step range amendments).
   - **Exact Bayesian late-flag exploit model** (`p_already_exploited_today` + posterior future hazard) capturing unflagged advisories already bleeding 10x true loss.
   - **Online 2-state Bayesian team-availability HMM** (inferred purely from prior plans vs. subsequent scans) to detect multi-day team outages (`interrupted` profile), redirect paid slots to available teams, and use 0-slot shared piggybacking as free probes.
   - **Bayesian pending-late-scan deduplication** (`p_still_needed`) to avoid repeatedly burning slots on deployments whose recent upgrade likely succeeded and is awaiting a delayed scan.
7. **Stage 1/2/3 → Stage 4 Upgrades**: `POST /_test/import` accepts `v4`, `v3`, `v2`, and `v1` export documents, preserving pre-export idempotency responses verbatim and enforcing `scan_floor_day` and `known_floor_day` equal to the imported document's `highest_accepted_day` (while preserving Stage 3's `history_floor_day` for `as_of` without `known`).

---

## 2. Runtime, Deployment & Module Layout

- **Runtime**: Python 3.12 (`python:3.12-slim`), single-worker `uvicorn[standard]` (`--loop uvloop --http httptools --backlog 2048 --no-access-log`) + `starlette` (`redirect_slashes=False`). Zero outbound network access at runtime.
- **Linearizability & Latency**: Validate → WAL `fsync` → atomic in-memory apply preserves strict linearizability under 50+ concurrent requests and `SIGKILL` crash safety, keeping every HTTP response well under 1 s (target < 100 ms p99 even on `largest()`).
- **Module Layout (`stage-4/`)**:

```text
stage-4/
├── DESIGN.md
├── Dockerfile
├── RUN.md
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── versions.py      # Stage 2 ecosystem version grammars & cached order keys
│   ├── strict_json.py   # Strict JSON/query validators: amendments, withdrawal, since, acceptances, known
│   ├── domain.py        # Moment-ordered state, revisions, withdrawals, late-scan rebuild, known cutoffs, acceptances, v1–v4 snapshots
│   ├── planner.py       # Stage 4 Bayesian late-flag + team-HMM + late-scan-dedup bundle Lagrangian planner + exact Rule 3/4
│   ├── storage.py       # Atomic epoch snapshots, CRC32-framed fsync WAL, v1–v4 import/export
│   ├── dashboard.py     # Self-contained ops dashboard (preserved)
│   └── main.py          # Starlette ASGI routes & exact §4 precedence pipeline
└── tests/
    ├── test_api.py      # Comprehensive Stage 1–4 unit, adversarial, upgrade, concurrency & crash tests
    └── benchmark.py     # Multi-seed, all-profile (standard/shared/staggered/interrupted) + largest() world_4 & held.py benchmark
```

---

## 3. API Contracts, Validation & Precedence

All errors follow `{"error": {"code": "<code>", "message": "<text>"}}`.
Precedence per §4: **token (`401`) → caller role (`403`) → path IDs (`404`) → `Idempotency-Key` + body (`422`) → idempotency replay/reuse (`409` or cached response) → `stale_time` (`409`) → state checks (`404`/`409`)**. Every refusal after idempotency replay MUST be persisted in the idempotency store (`persist_refusal`).

### 3.1 Advisory Record Format
Every Stage 4 response returning `{"advisory": ...}` (`POST /advisories`, `GET /advisories/{id}`, `POST /advisories/{id}/exploited`, `POST /advisories/{id}/amendments`, `POST /advisories/{id}/withdrawal`) includes:
```json
{
  "advisory_id": "A1",
  "ecosystem": "plain",
  "package": "libz",
  "ranges": [{"introduced": "1.0.0", "fixed": "1.3.0"}],
  "severity": 85,
  "likelihood": 120,
  "published_day": 3,
  "exploited_day": null,
  "amended_day": 12,
  "withdrawn_day": null
}
```
Pre-export Stage 1–3 responses stored in `idempotency` continue to replay verbatim.

### 3.2 `POST /advisories/{advisory_id}/amendments` (`feed`, idempotent)
- Path: `advisory_id` must exist (`404 not_found`, checked before header/body).
- Body: allowed keys `{"day", "ranges", "severity"}`, required `{"day"}`, AND at least one of `"ranges"` or `"severity"` must be present (neither present, or either `null`, -> `422 validation_failed`).
  - `day`: non-negative integer (reject bool).
  - `ranges` (if present): 1..10 valid ranges in `adv.ecosystem`.
  - `severity` (if present): integer `0..100` (reject bool).
- `stale_time`: `day < highest_accepted_day` -> `409 stale_time`.
- State: if `adv.withdrawn_day is not None` -> `409 withdrawn`.
- Apply: advance `accept_seq`, update `adv.ranges` (if provided), `adv.severity` (if provided), `adv.amended_day = day`, append `(day, seq, adv.ranges, adv.severity)` to `adv.revisions`, update exposures/episodes on all deployments running `(adv.ecosystem, adv.package)`.
- Response: `200 {"advisory": adv.to_api_dict()}`.

### 3.3 `POST /advisories/{advisory_id}/withdrawal` (`feed`, idempotent)
- Path: `advisory_id` must exist (`404 not_found`).
- Body: exact keys `{"day"}` only (`day`: non-negative int, reject bool; any extra key -> `422 validation_failed`).
- `stale_time`: `day < highest_accepted_day` -> `409 stale_time`.
- State: if `adv.withdrawn_day is not None` -> `409 withdrawn`.
- Apply: advance `accept_seq`, set `adv.withdrawn_day = day`, `adv.withdrawn_seq = seq` (keep `ranges`, `severity`, `amended_day` intact), close all currently open exposures to `adv` at `day`.
- Response: `200 {"advisory": adv.to_api_dict()}`.

### 3.4 `POST /advisories/{advisory_id}/exploited` (`feed`, idempotent)
- Path: `advisory_id` must exist (`404 not_found`).
- Body: allowed keys `{"day", "since"}`, required `{"day"}`.
  - `day`: non-negative integer (reject bool).
  - `since` (if present): integer (reject bool, null, str, float) with `0 <= since <= day`; anything else -> `422 validation_failed`.
- `stale_time`: `day < highest_accepted_day` -> `409 stale_time`.
- State checks (in order, all persisted via `persist_refusal`):
  1. `adv.withdrawn_day is not None` -> `409 withdrawn`.
  2. `adv.exploited_day is not None` -> `409 already_exploited`.
  3. `since is not None and since < adv.published_day` -> `409 before_publication`.
- Apply: advance `accept_seq`, set `adv.exploited_day = since if since is not None else day`, `adv.exploited_recorded_seq = seq`.
- Response: `200 {"advisory": adv.to_api_dict()}`.

### 3.5 `POST /deployments/{deployment_id}/scans` (`scanner`, idempotent)
- Path: `deployment_id` must exist (`404 not_found`).
- Body: unchanged from Stage 2/3 (`day`, `packages` with unique `(ecosystem, package)`).
- `stale_time` (Stage 4 rule):
  ```python
  min_scan_day = max(state.scan_floor_day, state.highest_accepted_day - 14)
  if day < min_scan_day:
      return persist_refusal(..., ApiError(409, "stale_time", ...))
  ```
- State: every `(ecosystem, package, version)` must be released (`409 unknown_release`).
- Apply:
  - Advance `accept_seq`. Record `day_jump_cutoffs` if `day > highest_accepted_day`.
  - Insert `(day, seq, pkgs_dict)` into `dep.scan_events` sorted by `(day, seq)`.
  - Update `dep.packages` and `dep.last_scan_day` from `dep.scan_events[-1]` (the scan with maximum `(day, seq)`!).
  - **Crucial**:
    - If `day < state.highest_accepted_day` (late scan, EVEN IF `dep` had no earlier scans, because advisories may have been amended/withdrawn between `day` and `highest_accepted_day`!): set `dep.max_late_scan_seq = seq` and call `state.rebuild_deployment(did)`!
    - Else (`day >= state.highest_accepted_day`): run O(|pkgs|) incremental `moment` update on `did`.
- Response: `200 {"deployment": dep.to_api_dict()}` — **always reflects the deployment's CURRENT state** (i.e. `dep.packages` from max `(day, seq)` and `dep.last_scan_day = max scan day`), NOT the late scan's older payload if a newer scan exists!

### 3.6 `POST /acceptances` (`team` own deployments, `ops`, idempotent)
- Body: exact keys `{"deployment_id", "advisory_id", "until", "day"}`.
  - `deployment_id`, `advisory_id`: valid IDs (`^[A-Za-z0-9_.:-]{1,64}$`).
  - `day`: non-negative integer (reject bool).
  - `until`: integer `>= day` (reject bool; `until < day` -> `422 validation_failed`).
- Precedence: `401` -> `403` -> `422` (`Idempotency-Key` + body) -> idempotency replay/reuse -> `409 stale_time` (`day < highest_accepted_day`) -> state checks (all persisted via `persist_refusal`):
  1. `dep is None or (caller.kind == "team" and dep.team_id != caller.id)` -> `404 not_found`.
  2. `advisory_id not in state.exposures[did]` (covers unknown advisory, withdrawn advisory, or non-exposed deployment) -> `409 not_exposed`.
- Apply: advance `accept_seq`, append `(day, until, seq)` to `state.acceptances[(did, aid)]`.
- Response: `201 {"acceptance": {"deployment_id": did, "advisory_id": aid, "from": day, "until": until}}`.

### 3.7 `GET /exposures` and `GET /summary` (`as_of` and `known`)
- Query validation order on `GET /exposures`:
  1. `401` auth -> `403` role (`team` or `ops`)
  2. Duplicate `deployment_id` (`422`), `ecosystem` (`422`), `limit` (`422`), `after` (`422`), `as_of` (`422`), **`known` (`422`, checked after `as_of`)**.
  3. `deployment_id` unknown or other team's (`404 not_found`).
- Query validation order on `GET /summary`:
  1. `401` auth -> `403` role (`ops`)
  2. `as_of` (`422`), **`known` (`422`, checked after `as_of`)**.
- `known` validation rules:
  - Duplicate `known` param -> `422 validation_failed`.
  - `known` present when `as_of is None` -> `422 validation_failed`.
  - Must match `^[0-9]{1,18}$`.
  - Must satisfy `max(as_of, state.known_floor_day) <= known <= state.highest_accepted_day`; else `422 validation_failed`.
- Exposure response fields (live, `as_of`, and `as_of`+`known`):
  - `deployment_id`, `advisory_id`, `ecosystem`, `package`, `version`, `via`, `opened_day`, `fix_by`, `exploited`, `overdue`, **`accepted_until`** (`int | null`).
  - Let `d = highest_accepted_day` (if `as_of is None`) else `as_of`.
  - `fix_by = compute_fix_by(opened_day, adv.severity_on(d, cutoff_seq))`.
  - `accepted_until = state.accepted_until(did, aid, d, cutoff_seq)` = max `until` among acceptances `(f, u, s)` for `(did, aid)` with `f <= d <= u` (and `s <= cutoff_seq`), or `None`.
  - `exploited = (adv.exploited_day is not None and adv.exploited_day <= d and (cutoff_seq is None or adv.exploited_recorded_seq <= cutoff_seq))`.
  - `overdue = (d > fix_by) and (accepted_until is None)`.
- Summary fields:
  - `day`: `d`
  - `open_exposures`: count of open exposures on `d` (includes accepted exposures)
  - `overdue`: count of open exposures with `overdue == True` (excludes accepted exposures)
  - `exploited_open`: count of open exposures with `exploited == True` (includes accepted exploited exposures)
  - `risk`: sum over open exposures where `accepted_until is None` of `exposure_weight(dep.criticality_at(d), adv.severity_on(d, cutoff_seq), effective_exploited_day, fix_by, d)` (accepted exposures contribute `0`).

---

## 4. Moment-Ordered Temporal Engine & Fast `known` Queries (`app/domain.py`)

### 4.1 Acceptance Sequence & `day_jump_cutoffs`
- Every accepted (`200`/`201`) state-changing request increments `state.accept_seq` by 1 (`1, 2, 3, ...`). Refusals (`idem_only`) do NOT increment `accept_seq`.
- Before advancing `state.highest_accepted_day` when an accepted request has `day > state.highest_accepted_day`:
  - Append `(day, state.accept_seq)` (using the pre-increment `accept_seq`) to `state.day_jump_cutoffs` (`jump_days`, `jump_prev_seqs`).
- `cutoff_seq_for_known(known: int) -> int`:
  - `idx = bisect.bisect_right(self.jump_days, known)`
  - If `idx < len(self.jump_prev_seqs)`: return `self.jump_prev_seqs[idx]` (exact `accept_seq` immediately before the FIRST accepted request with `day > known`).
  - Else (`known >= highest_accepted_day`): return `self.accept_seq`.

### 4.2 Per-Entity History Structures
1. **`Advisory`**:
   - Current `ranges`, `severity`, `amended_day: int | None`, `withdrawn_day: int | None`, `withdrawn_seq: int | None`, `exploited_day: int | None`, `exploited_recorded_seq: int | None`.
   - `revisions: list[tuple[int, int, list[CompiledRange], int]]` = `[(day, seq, ranges, severity), ...]` (always non-empty; index 0 is publication).
   - `severity_on(day: int, max_seq: int | None = None) -> int`: bisect `rev_days` for `rev_day <= day` (walking back if `max_seq` given; note since non-scans never arrive late and `day <= known`, `rev_day <= day` implies `rev_seq <= cutoff_seq` automatically!).
2. **`Deployment`**:
   - `settings_history`: `settings_days`, `settings_vals` (`(criticality, windows_tuple)`).
   - `scan_events: list[tuple[int, int, dict[PkgKey, str]]]` sorted by `(day, seq)` (parallel `scan_days: list[int]` for $O(\log S)$ bisect).
   - `max_late_scan_seq: int = 0`: highest `seq` of any late scan (`day < highest_accepted_day`) received for this deployment.
   - `packages` & `last_scan_day`: always synchronized to `scan_events[-1]` (or `{}, None` if empty).
   - `scan_at(as_of: int, max_seq: int | None = None) -> tuple[dict[PkgKey, str], int | None]`: bisect `scan_days` right of `as_of`, then step backward until `seq <= max_seq` (if `max_seq is not None`).
3. **`ExposureEpisode`**:
   - `deployment_id`, `advisory_id`, `ecosystem`, `package`, `opened_day`, `closed_day: int | None`.
   - Open at end of day `d` iff `opened_day <= d and (closed_day is None or d < closed_day)`.
   - Notice: `version` and `via` on day `d` ALWAYS equal `running[pkg_key]` and `compute_via(running, releases)[pkg_key]` where `running = dep.scan_at(d, max_seq)[0]` — guaranteed identical to `world_4.py`!
4. **Immutable Imported Baseline (`baseline_import`)**:
   - After importing a Stage 1, 2, or 3 snapshot (where `scan_floor_day = imported_highest_day`), no future scan or event can ever have `day < scan_floor_day`.
   - Store the exact pre-import deployment baseline at `(scan_floor_day, seq=0)` (baseline running packages + baseline `exposure_episodes` + baseline open `held` map) so `rebuild_deployment(did)` starts from `(scan_floor_day, 0)` and replays only post-import `(day, seq >= 1)` moments. This preserves pre-import `opened_day` and `as_of` history with 100% fidelity even after Stage 1/2/3 imports!

### 4.3 Exact `rebuild_deployment` & Sub-5ms `known` Queries
- `compute_deployment_episodes(did, max_day=None, max_seq=None)` merges `did`'s scans (filtered by `max_day`/`max_seq`) with all revision and withdrawal moments of advisories for any package `did` scanned, sorts by `(day, seq)` (strict total order), and replays open/close transitions from either empty state (or `baseline_import` for post-import `seq >= 1`).
  - Complexity per deployment: ~200 moments -> **< 0.5 ms**.
- **Key Theorem for `known` reads (`as_of = a`, `known = k`, `cutoff = cutoff_seq(k)`)**:
  - Every non-scan request with `seq > cutoff` has `request.day > k >= a`. Therefore, the ONLY requests with `seq > cutoff` that can affect `as_of = a` are:
    1. Late exploit flags (`exploited_recorded_seq > cutoff` with `since <= a`) -> handled in $O(1)$ per exposure by checking `adv.exploited_recorded_seq <= cutoff`!
    2. Late scans on deployment `did` with `scan_seq > cutoff` AND `scan_day <= a`!
  - If `dep.max_late_scan_seq <= cutoff` (true for ~95%+ of deployments!), `did` is **100% unaffected** and uses its live `exposure_episodes[did]` and `dep.scan_at(a)` directly in $O(1)$!
  - Only for deployments where `dep.max_late_scan_seq > cutoff` and some scan has `seq > cutoff and day <= a`, we run `compute_deployment_episodes(did, max_day=a, max_seq=cutoff)` and `dep.scan_at(a, max_seq=cutoff)`.
  - Cache rebuilt maps keyed by `(state.accept_seq, a, cutoff)` (max 16 entries, auto-invalidated when `accept_seq` changes) so paginated `GET /exposures` + `GET /summary` for the same `(as_of, known)` share the exact computed view with zero recomputation!

---

## 5. Crash-Safe Persistence & Stage 1/2/3/4 Upgrades (`app/storage.py`)

- **WAL & Atomic Epoch Snapshots**: Preserves Stage 3's `manifest.json` + `snap.<epoch>.json` + CRC32-framed `fsync` `wal.<epoch>.log`.
  - Every accepted WAL event (`release`, `yank`, `freeze`, `advisory`, `amendment`, `withdrawal`, `exploited`, `scan`, `change`, `acceptance`, `token`, `plan`) replays deterministically via `state.apply_event(event)`, assigning the exact same `accept_seq` and `day_jump_cutoffs` across restarts.
- **Export format**: `EXPORT_FORMAT_V4 = "exposure.stage4.snapshot.v1"`, checksum = `sha256("exposure.stage4.snapshot.v1:" + canonical_json(state_dict))`.
  - Serializes `highest_accepted_day`, `history_floor_day`, `known_floor_day`, `scan_floor_day`, `accept_seq`, `day_jump_cutoffs`, `teams`, `tokens`, `seen_tokens`, `deployments` (with `settings_history`, `scan_events`, `max_late_scan_seq`), `releases`, `advisories` (with `revisions`, `amended_day`, `withdrawn_day`, `withdrawn_seq`, `exploited_day`, `exploited_recorded_seq`), `acceptances`, `freezes`, `plans`, `idempotency`, and optional `baseline_import`.
- **Import compatibility (`POST /_test/import`)**:
  - `exposure.stage4.snapshot.v1`: validates v4 checksum + strict v4 schema; restores full Stage 4 state and rebuilds live episodes/exposures deterministically.
  - `exposure.stage3.snapshot.v1`: validates v3 checksum + strict v3 schema; sets `history_floor_day = v3.history_floor_day`, `known_floor_day = v3.highest_accepted_day`, `scan_floor_day = v3.highest_accepted_day`, `accept_seq = 0`, `amended_day = None`, `withdrawn_day = None`, `exploited_recorded_seq = 0` (when exploited), `acceptances = {}`, preserves `idempotency` verbatim, captures immutable `baseline_import` at `(scan_floor_day, 0)`.
  - `exposure.stage2.snapshot.v1` and `exposure.stage1.snapshot.v1`: validates v2/v1 checksum + schema; migrates as in Stage 3 with `history_floor_day = known_floor_day = scan_floor_day = highest_accepted_day`, `accept_seq = 0`, verbatim `idempotency`, and `baseline_import`.
  - Any malformed or tampered document returns `422 validation_failed` without changing current state.

---

## 6. Stage 4 Patch Planning Optimization Policy (`app/planner.py`)

Stage 4 retains Stage 3's bundle-aware shared-slot multi-day Lagrangian + knapsack optimizer and exact Rule 3/4 guarantees, and introduces five Stage-4-specific upgrades designed to minimize true quarter loss across ALL `world_4.PROFILES` (`standard`, `shared`, `staggered`, `interrupted`) and `largest()`:

### 6.1 Correct Stage 4 Rules in Planning
1. **Dynamic `fix_by`**: Always compute `due = compute_fix_by(exp.opened_day, adv.severity)` using current `adv.severity` (never stale cached values).
2. **Withdrawn advisories**: Exclude any advisory with `adv.withdrawn_day is not None` from `_get_pkg_adv_mask`, exposure risk valuation, and Rule 4.
3. **Accepted risk**:
   - Exclude exposures with `state.accepted_until(did, aid, day) is not None` from Rule 4 (`owed` is False) and from day-0 candidate generation!
   - When computing a bundle's multi-day risk reduction across `[day .. day + val_horizon - 1]`, any exposure on a moved package that is accepted until `u >= day` has **0 risk on days `day + k <= u`**, and resumes normal risk on days `day + k > u` (giving accurate bonus credit if an acceptance is about to expire while avoiding wasting slots on long-accepted exposures).
   - For unexploited low-severity (`severity < 40`) exposures that are NOT yet accepted, optionally apply a mild acceptance-survival factor for future days `d >= opened_day + 7` (since teams accept 15%/day of such exposures for 30 days), preventing low-severity work from displacing urgent work while still obeying Rule 4 when slots remain.
4. **Amendment-resistant version choice**: Keep preferring the **newest** clean Rule-3-compatible release (which already avoids re-exposure when an advisory's `fixed` bound is later amended upward to the next release!).

### 6.2 Exact Bayesian Late-Flag Exploit Model
In Stage 4, `LATE_FLAG_SHARE = 0.35` of exploited advisories are exploited 1–7 days BEFORE the feed flags them, while true loss accrues 10x immediately from `since`.
For an unflagged advisory published `age = max(0, day - adv.published_day)` days ago with `p = likelihood / 1000`, `tau = 10.0`, `q = 0.35`:
- Hidden-already-exploited joint probability:
  $$P_{\text{hidden}} = p \sum_{t=\max(1, \text{age}-6)}^{\text{age}} \left(e^{-(t-1)/\tau} - e^{-t/\tau}\right) \cdot q \cdot \frac{7 - (\text{age} - t)}{7}$$
- Future-exploited joint probability: $P_{\text{fut}} = p \cdot e^{-\text{age}/\tau}$.
- Normalizing constant: $Z = (1 - p) + P_{\text{fut}} + P_{\text{hidden}}$.
- Posterior probabilities given unflagged today:
  $$p_{\text{now}} = \frac{P_{\text{hidden}}}{Z}, \qquad p_{\text{fut}} = \frac{P_{\text{fut}}}{Z}$$
- Expected exploit multiplier on day `day + k` (`k >= 0`):
  $$E[\text{mult}_k] = 1 + 9 \cdot \left(p_{\text{now}} + p_{\text{fut}} \cdot (1 - e^{-k/\tau})\right)$$
  (and exact $O(1)$ geometric tail sum for `k in [horizon, val_horizon - 1]`).
  This immediately surfaces high-likelihood unflagged advisories (especially bundle waves at age 1–7) that are likely ALREADY incurring 10x loss!

### 6.3 Online Bayesian Team-Availability HMM (`interrupted` Profile & Failed Upgrades)
Using ONLY `state.plans` and `dep.scan_events` (zero external signals):
- For each team `T`, walk past plan days `p_day` in chronological order (e.g., last 14–21 days before `day`):
  - For each planned upgrade `(did, pkg_key, target_ver)` of team `T` on `p_day`:
    - Count `attempts += 1`; if any scan of `did` with `scan_day > p_day` (or `did`'s current `packages`) shows `pkg_key >= target_ver`, count `successes += 1`.
    - (Deduplicate per `(did, p_day)` or per `(did, pkg_key, p_day)` so a 3-package bundle on one deployment doesn't triple-count a single team-level failure, while multiple deployments on the same day provide strong independent evidence!)
  - Maintain 2-state HMM posterior `p_up[T]` (starting at `0.92`):
    - Each day advance: transition `p_up = p_up * (1 - p_down_trans) + (1 - p_up) * p_up_trans` (e.g. `p_down_trans = 0.08`, `p_up_trans = 0.25`).
    - When `attempts > 0` on `p_day`: update via binomial likelihood with `p_obs_up = 0.90 * 0.92 ≈ 0.828` (carry & not late-scanned; if `day - p_day >= 15`, `p_obs_up = 0.90`) vs `p_obs_down = 0.015`.
- Predict expected carry probability for team `T` on day `day + k` (`k = 0..H-1`):
  - `p_up_k` evolves via the Markov transition matrix over `k` steps; `p_carry(T, k) = 0.90 * p_up_k`.
  - When a team is in a multi-day outage (`0 / m` yesterday), `p_carry(T, 0)` drops sharply (`~0.05–0.15`), while `p_carry(T, 3..4)` recovers toward `0.70–0.85`!
  - Consequently, the multi-day Lagrangian optimizer naturally **defers paid-slot work for unavailable teams** and invests today's slots in **available teams**, while **0-slot shared-slot piggybacking** STILL includes unavailable teams' in-window deployments for FREE (acting as zero-cost probes that immediately detect recovery the moment the outage ends!).

### 6.4 Bayesian Pending-Late-Scan Deduplication (`p_still_needed`)
When a deployment `did` had `(did, pkg_key)` upgraded in a recent plan `p_day` (`1 <= day - p_day <= 14`) AND **no scan of `did` has arrived with `scan_day > p_day`**:
- Note: if ANY scan of `did` arrived with `scan_day > p_day` still reporting the old version, then the upgrade definitively FAILED (because `world_4` never scans while a late report is pending), so `p_still_needed = 1.0`.
- Otherwise, update posterior `P(still unpatched in truth)` across unconfirmed recent attempts `(p_day, p_carry_then)`:
  - `surv_late = max(0.0, (15 - (day - p_day)) / 14.0)`
  - `P_unpatched_new = P_unpatched * (1 - p_carry_then)`
  - `P_late_new = P_late + P_unpatched * (p_carry_then * 0.08 * surv_late)`
  - Normalize `P_unpatched = P_unpatched_new / (P_unpatched_new + P_late_new)`.
- Multiply deployment `(did, pkg)`'s expected risk reduction on day `k` by `p_still_needed(did, pkg) * p_carry(team, k)`.
- Result: eliminates repeated slot-burning on daily-window deployments waiting for a delayed scan, without starving true failures (especially failures during team outages, where `p_carry_then` was small so `p_still_needed` stays `~0.99`!).

### 6.5 Zero-Slot Piggybacking & Exact Rule 4 Completion
- Phase 5 (0-slot shared piggybacking): upgrades any in-window, non-frozen deployment matching already-paid shared atoms at 0 extra slots (verified Rule 3 safe), including suspected-unavailable teams (free probes!) and recently-attempted deployments (free insurance!).
- Phase 6 (Exact Rule 4 completion pass): whenever `used_slots < slots`, iterates over ALL remaining **non-accepted** open exposures (`state.accepted_until(did, aid, day) is None`) on in-window, non-frozen deployments and runs the exact Rule 3/4 backtracking solver (`_exact_rule4_closing_bundle`) until `used_slots == slots` or no closing bundle exists — guaranteeing **0 `world_4.audit()` violations** on every quarter.
- Phase 7 (Proactive spare slots): when `used_slots < slots` and Rule 4 is satisfied, prefers available teams (`p_carry(T, 0)` high) and ignores withdrawn advisories.

---

## 7. Verification Plan

1. **Unit & adversarial test suite (`stage-4/tests/test_api.py`)**:
   - All Stage 1–3 tests (regression), plus exhaustive Stage 4 tests:
     - Amendments (ranges only, severity only, both, multiple same-day & cross-day amendments, `409 withdrawn`, `422` missing both / invalid range / extra fields, `404` before body check).
     - Withdrawals (`409 withdrawn` on re-withdraw / amend / exploit, `as_of` before withdrawal still shows exposure, `as_of` on/after hides it, `422` extra fields).
     - Late exploits (`since` valid `0..day`, `since == published_day`, `since < published_day` -> `409 before_publication`, `since > day` / negative / null / bool / str -> `422`, withdrawn -> `409 withdrawn`, already exploited -> `409 already_exploited`, `as_of` vs `as_of + known` before/after exploit recording).
     - Late scans (up to 14 days back allowed, 15 days back -> `409 stale_time`, response returns CURRENT deployment state when newer scan exists, late scan opening/closing/reopening exposures, late scan on never-scanned deployment with intervening amendments/withdrawals, empty `packages: []` late scan splitting an exposure, same-day `(day, seq)` tie-breaking, `last_scan_day = max(scan days)`).
     - `known` queries on `/exposures` and `/summary` (`known` without `as_of` -> `422`, `known < as_of` -> `422`, `known > highest` -> `422`, checked after `as_of`, late scans + late exploit flags invisible before accepted, visible after accepted, pagination with `after` + `known`).
     - Acceptances (`team` own / `ops` allowed, other team -> `404`, `feed`/`scanner` -> `403`, `until < day` -> `422`, unknown or withdrawn or non-exposed advisory -> `409 not_exposed`, overlapping acceptances max `until`, `overdue=false` & `risk=0` while accepted, `exploited` & `exploited_open` unchanged, expiration restores `overdue` & `risk`, Rule 4 ignores accepted exposure).
     - Stage 3 → Stage 4, Stage 2 → Stage 4, Stage 1 → Stage 4, and Stage 4 → Stage 4 export/import (including `scan_floor_day`, `known_floor_day`, Stage 3 `history_floor_day` preservation, verbatim pre-export idempotency replay, late scan after import preserving pre-import `opened_day`).
     - `SIGKILL` crash recovery across amendments, withdrawals, late scans, late exploits, acceptances, and `known` queries.
     - 50-concurrent-request stress test & latency (< 1s, target < 100ms).
     - Dashboard smoke check (`GET /dashboard`) with accepted/amended/withdrawn exposures.
2. **Multi-seed, all-profile benchmark (`stage-4/tests/benchmark.py`)**:
   - Evaluate against exact Stage 4 starting policy using `world_4.py` and `held.quarter_score` across multiple seeds on ALL `world_4.PROFILES` (`standard`, `shared`, `staggered`, `interrupted`) AND `world_4.largest(profile)` with full `world_4.audit(played, days="all")` (0 violations) and per-request latency well under 1.0 s.
3. **Docker & Official Harness**:
   - Build and run cleanly via `stage-4/RUN.md` (zero runtime outbound network).
   - Verify with `/Users/ghurki/hackaton/starfield-buildathon-2026/.venv/bin/python -m harness run --track exposure --repo /Users/ghurki/hackaton/band-work/result --stage 4 --mode isolated --out /Users/ghurki/hackaton/band-work/checks/<fresh-dir>`.
