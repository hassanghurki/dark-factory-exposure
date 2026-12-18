# Exposure — Stage 3 Architecture & Design

## 1. Overview

Stage 3 extends the Stage 2 Exposure service (copied forward into `stage-3/`, leaving `stage-1/` and `stage-2/` untouched) with four capabilities strictly per `stage-3.md`, while preserving 100% of Stage 1 and Stage 2 requirements (including ecosystems, version grammars/orders, shared slots, yanks, freezes, crash safety, idempotency, and the `GET /dashboard` browser UI):

1. **Release requirements (`requires`)**: Releases optionally declare up to 10 same-ecosystem package version-range requirements; release records always return `requires` (`[]` when absent).
2. **Top-level exposure attribution (`via`)**: Every exposure returned by `GET /exposures` carries `via`: the sorted, deduplicated package names of top-level packages running on that deployment from which the exposed package is reachable through requirements.
3. **Requirement-safe bundle planning (updated Rules 3 & 4)**: A deployment's upgrades on one day execute atomically; every requirement of or on any upgraded package must hold after the day's plan is applied, and Rule 4 forbids leaving slots unused when any valid Rule-3-compliant set of upgrades on one deployment would close an open exposure. Our planner upgrades Stage 2's multi-day shared-slot Lagrangian optimizer into a **bundle-aware shared-slot multi-day Lagrangian + knapsack optimizer** with exact Rule 3 validation and exact Rule 4 completion, designed to outperform the starting policy across all `world_3.PROFILES` (`standard`, `shared`, `staggered`).
4. **Reading the past (`as_of`) & Stage 2 → Stage 3 upgrades**: `GET /exposures`, `GET /summary`, and `GET /deployments/{deployment_id}` accept `as_of` to read exact end-of-day historical fleet state. `POST /_test/import` accepts Stage 3, Stage 2, and Stage 1 export documents, preserving pre-export idempotency responses verbatim and enforcing `as_of >= imported_highest_day` after pre-Stage-3 imports.

No future-stage features are included.

## 2. Runtime, Deployment & Module Layout

- **Runtime**: Python 3.12 (`python:3.12-slim`), `uvicorn[standard]` (single worker, `--loop uvloop --http httptools --backlog 2048 --no-access-log`) + `starlette` (`redirect_slashes=False`). Zero outbound network access at runtime.
- **Single-worker linearizability**: Validate → WAL `fsync` → atomic in-memory apply preserves strict linearizability under 50+ concurrent requests and `SIGKILL` crash safety, keeping all HTTP responses well under 1 s (target < 100 ms p99 even at `largest()` scale).
- **Module Layout (`stage-3/`)**:

```text
stage-3/
├── DESIGN.md
├── Dockerfile
├── RUN.md
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── versions.py      # Stage 2 ecosystem version grammars & cached order keys (unchanged)
│   ├── strict_json.py   # Strict JSON/query validators: release requires + as_of parsing
│   ├── domain.py        # Release requires, via graph, temporal history (as_of), v1/v2/v3 snapshots
│   ├── planner.py       # Bundle-aware shared-slot multi-day Lagrangian planner + exact Rule 3/4
│   ├── storage.py       # Atomic epoch snapshots, CRC32-framed fsync WAL, v1/v2/v3 import/export
│   ├── dashboard.py     # Stage 2 self-contained ops dashboard (preserved)
│   └── main.py          # Starlette ASGI routes, precedence pipeline, as_of & requires handlers
└── tests/
    ├── test_api.py      # Stage 1–3 unit, edge-case, requires, via, as_of, upgrade & crash tests
    └── benchmark.py     # Multi-seed, all-profile (standard/shared/staggered) world_3 + held.py benchmark
```

## 3. Release Requirements (`requires`)

### 3.1 Validation (`POST /releases`)
- **Allowed keys**: `{"ecosystem", "package", "version", "day", "requires"}`; **required**: `{"package", "version", "day"}`.
- **`ecosystem`**: optional, defaults to `"plain"`.
- **`requires`**: optional; when omitted defaults to `[]`. If present, must be a JSON list (`null` or any non-list is `422 validation_failed`) of length `0..10`.
- Each item in `requires` must be a JSON object with exact keys `{"package", "range"}`:
  - `package`: valid package name (`^[a-z0-9][a-z0-9-]{0,63}$`), MUST NOT equal the release's own `package` (`422` on self-requirement), and MUST appear at most once in the release's `requires` list (`422` on duplicate required package).
  - `range`: validated via `validate_range(item["range"], ecosystem)` in the release's ecosystem (exact keys `{"introduced", "fixed"}`; nullable valid versions in `ecosystem`; if both non-null, strictly `version_order(eco, introduced) < version_order(eco, fixed)`; `{"introduced": null, "fixed": null}` is valid and matches any running version of that package).
  - The required package need not have any release yet.
- **Response (`201`)**: Always includes `"requires"` (in validated order, `[]` when none):
  ```json
  {"release": {"ecosystem": "wren", "package": "app", "version": "2.1.0", "day": 3,
               "requires": [{"package": "libz", "range": {"introduced": "1.2.0", "fixed": "2.0.0"}}]}}
  ```
- **Raw-Body Idempotency**: Compute `body_canon = canonical_json(parsed)` from the **raw parsed JSON** before injecting defaults (`ecosystem="plain"`, `requires=[]`). This guarantees:
  1. Replaying a Stage 1 or Stage 2 pre-export `POST /releases` request (which had no `requires` field) matches the imported idempotency record and returns the pre-export response verbatim.
  2. Reusing an `Idempotency-Key` between omitting `requires` and passing `"requires": []` properly returns `409 idempotency_key_reuse`.

### 3.2 Domain Semantics & Requirement Holding
- `ReleaseRecord` stores:
  - `version_str: str`
  - `day: int`
  - `yanked_day: int | None`
  - `requires: tuple[Requirement, ...]` where `Requirement(package: str, range: CompiledRange)` preserves the original range strings (`introduced`, `fixed`) and precompiled `version_order` bounds.
- **Version equivalence**: Looking up a running package's requirements uses `releases[(eco, pkg)][version_order(eco, running_ver)].requires`, so spelling variants (e.g. `1.0.0+b1` vs `1.0.0`, `2.0.0` vs `2.0`) resolve identically.
- **Yanked releases**: A yanked release still retains its `requires` when running on a deployment (for both `via` and Rule 3 checks).
- **Holding rule**: On a deployment running `running: dict[PkgKey, str]`, a requirement `(dep_pkg, compiled_range)` of `(eco, holder_pkg)` **holds** iff `(eco, dep_pkg) in running` AND `compiled_range.contains(version_order(eco, running[(eco, dep_pkg)]))`. If `(eco, dep_pkg)` is not running, the requirement does NOT hold (even for `introduced: null, fixed: null`).

## 4. Top-Level Packages & `via`

For any deployment package map `running: dict[PkgKey, str]`:

```python
def compute_via(running: dict[PkgKey, str], releases: dict[PkgKey, dict[tuple, ReleaseRecord]]) -> dict[PkgKey, list[str]]:
```

1. For each `(eco, pkg), ver_str` in `running`:
   - Look up `rec = releases[(eco, pkg)][version_order(eco, ver_str)]`.
   - Build directed edges within the **same ecosystem** to required packages currently running:
     `edges[(eco, pkg)] = [(eco, req.package) for req in rec.requires if (eco, req.package) in running]`.
   - Note: Edges follow what a release **lists** in `requires`, **regardless of whether the range currently holds** (matching spec & `world_3.tops()`).
2. Let `required = {dst for dsts in edges.values() for dst in dsts}`.
3. Top-level keys are `tops = set(running.keys()) - required`.
4. For each `top = (eco, top_pkg)` in `tops`:
   - Perform iterative DFS/BFS with a `seen` set (cycle-safe!) starting at `top`.
   - For every visited `node`, add `top_pkg` (the package name only, not ecosystem) to `via_sets[node]`.
5. Return `{k: sorted(via_sets[k]) for k in running}`.

**Edge cases handled automatically**:
- Top-level exposed package includes itself: `via = [pkg]`.
- Pure cycle (`a <-> b`) with no external top-level package reaching it: neither `a` nor `b` is top-level, so `via[a] = []` and `via[b] = []`.
- Top-level reaching a cycle (`top -> a <-> b`): `via[a] = via[b] = ["top"]`.
- Cross-ecosystem same package name (`wren/api -> wren/libz` while deployment also runs `crane/libz`): `wren/libz` gets `["api"]`, `crane/libz` gets `["libz"]`.
- Every exposure returned by `GET /exposures` (live or `as_of`, ops or team) includes `"via": via_map[(exp.ecosystem, exp.package)]`.

## 5. Reading the Past (`as_of`)

### 5.1 Query Parameter Parsing & Precedence
- Accepted on:
  - `GET /exposures` (`team` own / `ops`)
  - `GET /summary` (`ops`)
  - `GET /deployments/{deployment_id}` (`team` own / `ops`)
- Validation:
  - Duplicate `as_of` query parameter → `422 validation_failed`.
  - Value must be a non-negative base-10 integer string (`^[0-9]{1,18}$`, rejecting negative, float, `+`, empty, whitespace, non-digits).
  - Integer value `d` must satisfy `state.history_floor_day <= d <= state.highest_accepted_day`; otherwise `422 validation_failed`.
    - Normally `history_floor_day == 0`.
    - After importing a Stage 2 (or Stage 1) export, `history_floor_day == imported_highest_accepted_day`.
- Exact precedence per endpoint:
  - `GET /deployments/{deployment_id}`: `401` → `403` → `404` (path `deployment_id` unknown or other team's) → `422` (`as_of`).
  - `GET /exposures`: `401` → `403` → `422` (duplicate `deployment_id`, `ecosystem`, `limit`, `after`, **then `as_of`** per spec: "checked after `limit` and `after`") → `404` (`deployment_id` unknown or other team's).
  - `GET /summary`: `401` → `403` → `422` (`as_of`).

### 5.2 Temporal Interval / Copy-on-Write History Model
Because `stale_time` guarantees accepted mutations occur in monotonically non-decreasing `day` order, every day `< highest_accepted_day` is immutable and only the current day can still receive same-day updates. We store compact, exact per-entity histories alongside live state:

1. **Deployment settings history (`dep.settings_history`)**:
   - `list[tuple[int, int, tuple[int, ...]]]` = `[(day, criticality, windows_tuple), ...]`, strictly increasing by `day`.
   - Initialized on reset with `[(0, crit, tuple(windows))]` (or `[(history_floor_day, crit, tuple(windows))]` on Stage 1/2 import).
   - On `change` at `day`: if `settings_history[-1][0] == day`, overwrite the last entry; else append `(day, new_crit, tuple(new_wins))`.
   - `settings_at(as_of)`: `bisect_right` on day component finds the last entry with `entry_day <= as_of` in $O(\log C)$.

2. **Deployment scan history (`dep.scan_history`)**:
   - `list[tuple[int, dict[PkgKey, str]]]` = `[(day, packages_dict), ...]`, strictly increasing by `day` (empty until first scan).
   - Each `packages_dict` is never mutated after storage (if a new scan reports identical packages to the previous entry, the same dict object may be reused while recording the new `day` for `last_scan_day`).
   - On `scan` at `day`: if `scan_history` is non-empty and `scan_history[-1][0] == day`, overwrite the last entry; else append `(day, new_pkgs)`.
   - `scan_at(as_of)`: `bisect_right` finds the last entry with `entry_day <= as_of`; if none, returns `({}, None)`.

3. **Exposure episode history (`state.exposure_history`)**:
   - `dict[str, dict[str, list[ExposureEpisode]]]` mapping `deployment_id -> advisory_id -> [episodes sorted by opened_day]`.
   - Each `ExposureEpisode` stores:
     - `deployment_id: str`, `advisory_id: str`, `ecosystem: str`, `package: str`
     - `opened_day: int`, `fix_by: int`
     - `closed_day: int | None` (open at end of day `d` iff `opened_day <= d` and (`closed_day is None` or `d < closed_day`))
     - `version_history: list[tuple[int, str]]` (strictly increasing by `day`, tracking version spelling changes while open)
   - Transitions:
     - **Open on `day`** (from `advisory` or `scan`): append `ExposureEpisode(..., opened_day=day, fix_by=due, closed_day=None, version_history=[(day, running_ver)])` and set live `state.exposures[did][adv_id]`.
     - **Stay open on `day`** (from `scan` with `running_ver`): update active episode's `version_history`: if `version_history[-1][0] == day`, overwrite `(day, running_ver)`; elif `version_history[-1][1] != running_ver`, append `(day, running_ver)`.
     - **Close on `day`** (from `scan`): on the active episode:
       - If `ep.opened_day == day` (opened and closed on the exact same day): pop it from the episode list (it was not open at the end of any day, and popping keeps same-day reopen clean!).
       - Else set `ep.closed_day = day` (open at end of days `[opened_day, day - 1]`, closed at end of `day`).
       - Remove from live `state.exposures[did]`.
   - **Exactness for same-day multi-events**: Open-then-close on day `d` leaves no episode matching `as_of=d`; close-then-reopen on day `d` closes old episode (`closed_day=d`, matching `as_of < d`) and opens new episode (`opened_day=d`, matching `as_of >= d`, with fresh `fix_by`).
   - **Gap days**: Any day `d` with no requests automatically resolves exact `overdue = (d > ep.fix_by)`, `exploited = (adv.exploited_day is not None and adv.exploited_day <= d)`, and `risk` using `dep.criticality_at(d)` and day `d` weights.

4. **Read paths**:
   - When `as_of is None` or `as_of == highest_accepted_day`: fast path uses live `dep` and `state.exposures` (computing `via` once per deployment).
   - When `as_of < highest_accepted_day`:
     - `GET /deployments/{id}?as_of=d`: returns `settings_at(d)` (`criticality`, `windows`) and `scan_at(d)` (`packages` sorted by `(ecosystem, package)`, `last_scan_day`).
     - `GET /exposures?as_of=d`: scans `exposure_history[did]` in `(deployment_id, advisory_id)` order (respecting caller scope, `deployment_id`, `ecosystem`, `after`, `limit`), lazily computes `via` from `scan_at(d)` once per deployment that has matching exposures, resolves `version` from `ep.version_at(d)`, sets `exploited = (adv.exploited_day is not None and adv.exploited_day <= d)`, `overdue = (d > ep.fix_by)`.
     - `GET /summary?as_of=d`: aggregates open count, overdue count, exploited_open count, and exact integer `risk` across all episodes open at `d` using `dep.criticality_at(d)` and `exposure_weight(..., day=d)`; returns `day = d`.

## 6. Crash-Safe Persistence & Stage 1/2/3 Upgrades (`app/storage.py`)

- **WAL & Atomic Epoch Snapshots**: Preserves Stage 2's `manifest.json` + `snap.<epoch>.json` + CRC32-framed `fsync` `wal.<epoch>.log`.
  - WAL `release` event carries `"requires"` (defaulting to `[]` if absent).
  - `apply_event()` deterministically updates both live state and `settings_history`, `scan_history`, `exposure_history`, so `SIGKILL` crash recovery replays full history identically.
- **Export format**:
  - `EXPORT_FORMAT_V3 = "exposure.stage3.snapshot.v1"`
  - Checksum: `sha256("exposure.stage3.snapshot.v1:" + canonical_json(state_dict))`
  - `state_dict` includes all v2 fields plus:
    - `history_floor_day: int`
    - `requires` on every release
    - `settings_history` and `scan_history` on every deployment
    - `exposure_history` (all episodes with `opened_day`, `fix_by`, `closed_day`, `versions`)
- **Import compatibility (`POST /_test/import`)**:
  - Accepts `exposure.stage3.snapshot.v1`: validates v3 checksum + strict v3 schema; restores full history and `history_floor_day`.
  - Accepts `exposure.stage2.snapshot.v1`: validates v2 checksum + strict v2 schema; sets `requires = []` on all releases; sets `history_floor_day = highest_accepted_day`; seeds `settings_history = [(highest_accepted_day, crit, windows)]`, `scan_history = [(last_scan_day, packages)]` (if scanned), and open `exposure_history` episodes (`closed_day = None`, `version_history = [(min(opened_day, highest_accepted_day), version)]`); preserves `idempotency` verbatim.
  - Accepts `exposure.stage1.snapshot.v1`: validates v1 checksum + strict v1 schema; migrates packages to `ecosystem = "plain"`, `requires = []`, empty `yanks`/`freezes`, `history_floor_day = highest_accepted_day`, seeded histories, verbatim `idempotency`.
  - Any invalid, tampered, or unrecognized document returns `422 validation_failed` and leaves current state unchanged.
  - `store.replace_state(new_state)` writes an atomic v3 snapshot at `epoch + 1`, so container restarts after Stage 2 import preserve `history_floor_day` and full state.

## 7. Bundle-Aware Shared-Slot Multi-Day Patch Planner (`app/planner.py`)

### 7.1 Stage 3 Problem Structure & Baseline Weakness
Stage 3 adds release dependencies (`requires`) and updates Rules 3 & 4. In `world_3.py`:
- **Base (`standard`)**: 50% of packages require 1–3 more popular same-ecosystem packages; upper bounds frequently require upgrading 1–3 dependent packages together with a vulnerable library.
- **Bundle waves (`shared` & `staggered`)**: 5 waves of 3-package `wren` bundles (`library`, `api`, `worker`) hit 20% of the fleet each with high-severity (85–100), high-likelihood (800–1000) advisories:
  - `library` has `old`, `fixed`, `supported` (which may be newer than `fixed`), and `newest` (incompatible with `worker 2.0.0` until a much later follow-up release, while `worker 3.0.0` requires an unreleased `future` version).
  - Fixing the exposure requires a **3-slot atomic bundle** `(library → supported, api → 2.0.0, worker → 2.0.0)`.
  - In `shared`, all cohort deployments share the same maintenance windows, so 1 bundle of 3 slots patches ~40–60 deployments at once!
  - In `staggered`, cohort deployments have staggered windows `{w, (w+3)%7}`, so ~2/7 of the cohort is available each day; running the bundle on 4 days covers 100% of the cohort (and delaying 3 days incurs massive high-exploit risk).
  - The **starting policy** exhausts slots on all single-package upgrades (even low-value ones) before ever considering multi-package bundles, causing massive avoidable loss!

### 7.2 Exact Requirement Checker & Dependency-Aware Bundle Solver

1. **Fast Exact Rule 3 Checker (`first_broken_requirement`)**:
   - Given `deployment_id` and `dep_upgrades: dict[PkgKey, tuple[tuple, str]]` (mapping upgraded package key to `(target_ver_key, target_ver_str)`):
   - Only inspects ecosystems touched by `dep_upgrades`!
   - For every running `(eco, pkg)` in touched ecosystems, let `v_key` be the post-upgrade version key (`dep_upgrades[k][0]` if moved else `running_ver_keys[k]`).
   - For every `req` in `releases[(eco, pkg)][v_key].requires`:
     - If `(eco, pkg)` is moved OR `(eco, req.package)` is moved:
       - Check that `(eco, req.package)` is in `running` AND `req.range.contains(post_ver_key[(eco, req.package)])`.
       - If not, return `(holder_key, dep_key, req.range)`.
   - Returns `None` iff Rule 3 holds for `deployment_id`.

2. **Fast Pruned Bundle Finder (`find_closing_bundles`)**:
   - For a deployment `did` and an exposed `(eco, pkg)` (or advisory `adv_id`):
   - **Fast path (trivial)**: If `(eco, pkg)` has no `requires` on its target version AND no running package on `did` requires `(eco, pkg)`, it is a 1-package bundle with zero search!
   - **General path (pruned repair search)**:
     - Candidate target versions `v` for `(eco, pkg)`: test non-yanked newer releases closing $\ge 1$ open exposure, prioritizing newest clean release, highest risk-reduction releases, and distinct compatibility classes (versions satisfying different dependent upper bounds, plus oldest closer).
     - Given current `chosen: dict[PkgKey, tuple[tuple, str]]` (merged with any already-planned `existing_dep_upgrades`), call `first_broken_requirement`:
       - If `None`: record valid bundle `chosen`!
       - If `(holder, dep, wanted)` is broken:
         - **Branch 1 (move `dep`)**: if `dep in running` and `dep not in chosen` and `dep not in locked_pkgs`: try non-yanked releases `v_dep > running[dep]` that satisfy `wanted.contains(v_dep)`. Order by newest clean first, then boundary versions below other dependents' `fixed` bounds, then oldest matching.
         - **Branch 2 (move `holder`)**: if `holder in running` and `holder not in chosen` and `holder not in locked_pkgs`: filter non-yanked releases `v_h > running[holder]` to ONLY those whose requirement on `dep` ALREADY holds for `dep`'s current post-upgrade version (when `dep in chosen` or `dep in locked_pkgs`), AND all of whose required packages exist in `running`!
       - Memoize visited `frozenset((k, vk) for k, (vk, _) in chosen.items())` states; bound search budget (`max_extra_slots`) tightly during heuristic candidate generation, and run **unbounded exact search** (matching `world_3.World.closing()` completeness) in the Rule 4 completion pass!
     - Because filtering `holder`'s releases to those compatible with `chosen[dep]` collapses branching to ~1–2 (e.g., immediately selecting `api 2.0.0` and `worker 2.0.0` for `library supported`), bundle discovery runs in microseconds!

3. **Exact Multi-Day Bundle-Aware Lagrangian Optimization**:
   - Precompute Bayesian exploit factors `disc_ef`, geometric tail sums `g1, g2`, freeze-aware availability `avail[did][0..H-1]` (plus extended lookahead up to $k=28$ for frozen deployments), and estimated daily capacities `caps[0..H-1]` (as in Stage 2).
   - For each deployment `did` and each exposed `(eco, pkg)` on `did`:
     - Find valid closing bundles (keeping the best minimal-size bundle AND, if distinct, a higher-risk-reduction or shared-slot-aligned bundle).
     - Deduplicate exposures per deployment so a bundle closing multiple exposures on `did` (e.g., upgrading `libz` and `api` when both are exposed) gets credit for ALL exposures it closes!
     - Compute `cost_arr[0..H]` for the exposures closed by the bundle on `did`.
   - Group candidates into:
     - **`plain` bundles**: each `(did, bundle)` has slot cost `c = len(bundle)` on day `k`.
     - **Shared bundle families (`eco != "plain"`)**: group deployments with the exact same upgrade signature `sig = frozenset((eco, p, vk) for ...)` into a `_SharedBundleFamily(slot_cost=len(sig), members=[...])`.
       - Also handle **cross-ecosystem** or **heterogeneous overlapping bundles** sharing a root `(eco, root_pkg, root_vk)`: deployments needing subsets of the same atom set naturally share slots in Phase B!
   - **Projected Subgradient Shadow Prices ($\bar{\lambda}_1, \dots, \bar{\lambda}_{H-1}$)**:
     - Run projected subgradient ascent (e.g. 30–40 iterations) over $\lambda_0, \dots, \lambda_{H-1}$:
       - Each `plain` bundle picks $k^* = \arg\min_{k \in \text{avail} \cup \{H\}} (\text{cost}[k] + c \cdot \lambda_k)$.
       - Each shared bundle family $f$ of slot cost $c_f$ picks $K_f \subseteq \{0, \dots, H-1\}$ minimizing $\sum_{k \in K_f} c_f \lambda_k + \sum_{d \in f} \min_{k \in (K_f \cap \text{avail}(d)) \cup \{H\}} \text{cost}_d[k]$ via greedy-add + 1-drop local search (accounting for `c_f` slots per active day!).
       - Update `demand[k] += c_f` for each active day $k \in K_f$; step $\lambda_k = \max(0, \lambda_k + \eta_t (\text{demand}[k] - \text{caps}[k]))$; average over the second half of iterations for stable $\bar{\lambda}_1, \dots, \bar{\lambda}_{H-1}$.
   - **Exact Day-0 Opportunity Valuation**:
     - For each day-0 available `plain` bundle $i$ of size $c_i$:
       $$V_{\text{today}}(i) = \min_{k \in (\text{avail}(i) \setminus \{0\}) \cup \{H\}} (\text{cost}_i[k] + c_i \bar{\lambda}_k) - \text{cost}_i[0]$$
     - For each shared bundle family $f$ (size $c_f$) with $\ge 1$ member available today:
       $$V_{\text{today}}(f) = J^*(f \mid K_f \subseteq \{1,\dots,H-1\}, \bar{\lambda}) - J^*(f \mid 0 \in K_f, \bar{\lambda})$$
       (excluding $c_f \bar{\lambda}_0$ from the $0 \in K_f$ term).
     - Notice for `staggered`, $V_{\text{today}}(f)$ accurately values today's ~2/7 cohort's 3-day risk delay minus future slot savings; for `shared`, $V_{\text{today}}(f)$ sums all ~40–60 cohort deployments' risk savings for just 3 slots!

4. **Knapsack-Aware Marginal-Slot Day-0 Selection**:
   - Maintain `selected_upgrades[did]`, `paid_shared_slots`, and `used_slots`.
   - When multi-slot bundles compete with 1-slot items on tight days (e.g. weekend `slots = 6` with a 3-slot bundle):
     - Evaluate candidate packages/families by exact **marginal slot cost** $\Delta s = |\text{atoms} \setminus \text{paid\_shared\_slots}|$ (for shared) or `len(bundle)` (for `plain`), and **marginal value** (recomputed excluding any already-closed exposures on already-upgraded deployments).
     - Use a fast **bounded knapsack lookahead / exact 1D DP** over top disjoint day-0 candidates when `remaining_slots <= 64` and multi-slot candidates exist, combined with iterative greedy marginal-value-per-slot selection so overlapping shared bundles (e.g., `{lib, api}` + `{lib, worker}` costing 3 slots total, not 4!) capture exact submodular slot sharing!
     - Verify `first_broken_requirement(state, did, merged_dep_upgrades) is None` before committing any deployment's upgrades to `selected_upgrades[did]`.

5. **Zero-Slot Free Piggybacking (Dependency-Safe)**:
   - After primary selection, check all in-window, non-frozen deployments:
     1. If any remaining exposed deployment has a valid closing bundle whose shared atoms are **100% already in `paid_shared_slots`** (0 extra slots!), add that bundle immediately (verified Rule 3 safe!).
     2. For every paid shared atom `(eco, pkg, ver_key)` in `paid_shared_slots`: if another in-window, non-frozen deployment runs `(eco, pkg) < ver_key` (not yet upgraded), and adding `(eco, pkg, ver_key)` (alone or together with companion atoms already in `paid_shared_slots`) is clean of all advisories (or reduces risk) AND satisfies `first_broken_requirement(...) is None`, piggyback it at **0 extra slots**!

6. **Mandatory Exact Rule 4 Completion Pass**:
   - Whenever `used_slots < slots`, scan all remaining open exposures on in-window, non-frozen deployments where `(did, pkg_key)` is not yet upgraded:
   - Run the exact backtracking solver (`find_exact_closing_bundle`, mirroring `world_3.World.closing()` semantics with `existing_dep_upgrades` locked and shared-slot cost accounting) up to `remaining_slots = slots - used_slots`.
   - Add the highest-value (preferring fewest extra slots) valid closing bundle found, update `paid_shared_slots` & `used_slots`, and repeat until `used_slots == slots` or NO open exposure on ANY in-window deployment has a valid Rule-3 closing set within remaining slots.
   - Guarantees **0 Rule 4 violations** on every possible dependency graph!

7. **Dependency-Safe Proactive Spare-Slot Freshness Upgrades**:
   - Only when `used_slots < slots` and Phase 6 confirmed no closable open exposure remains today.
   - Upgrade stale shared-ecosystem deployments to their newest clean non-yanked release where `first_broken_requirement(...) is None` (benchmarked across all 3 `world_3.PROFILES` to confirm net loss reduction).

8. **Benchmarking Requirement (`tests/benchmark.py`)**:
   - Implement a local Stage 3 starting-policy baseline matching `stage-3.md` ("A starting policy") and benchmark our planner against it across multiple seeds (e.g. seeds 1..6 + `world_3.largest(profile)`) and across **all three `world_3.PROFILES`** (`standard`, `shared`, `staggered`), verifying:
     - Zero `world_3.audit(world, days="all")` errors (and default `audit` errors),
     - Substantial `held.quarter_score` improvement well above 0 across every profile,
     - Max HTTP / planner latency well under 1 s (target < 150 ms even on `largest()`).

## 8. Key Verification Matrix

| Area | Must Verify |
|---|---|
| Release `requires` | Omitted (`[]`), empty `[]`, up to 10 items, `>10` → 422, self-dep → 422, duplicate dep → 422, invalid range / reversed bounds / wrong eco version → 422, unreleased dep allowed, `{null, null}` range valid, raw-body idempotency |
| `via` | Top-level self, multi-hop chains, diamonds (no dupes), sorted package names, cycles (`[]`), top-level reaching cycle, cross-ecosystem isolation, spelling variants, broken-requirement edge still traversed |
| Plans (Rules 3 & 4) | Single upgrade blocked by dependent, multi-package bundle (2–3+ packages), transitive cascade, broken requirement on unmoved pkg ignored, requirement on missing pkg rejected, shared-slot bundle accounting, Rule 4 exact completion when 0/1/2/3 extra slots remain, yanked release excluded from bundles, frozen deployment excluded |
| `as_of` | `GET /exposures`, `GET /summary`, `GET /deployments/{id}` across day 0, gap days, same-day multiple scans/changes, close-and-reopen, exploit day boundary (`<=`), overdue boundary (`>`), pagination (`after`, `limit`), filters (`deployment_id`, `ecosystem`), team isolation (`404`), validation & precedence (`422` after `limit`/`after`, `404` before `422` on path `deployment_id`), out-of-range (`<0`, `>highest`, non-int, duplicate) |
| Upgrades & Persistence | Stage 3 export/import preserves full `as_of` history & `requires`; Stage 2 export → Stage 3 import sets `requires=[]`, preserves ecosystems & verbatim pre-export idempotency responses, rejects `as_of < imported_highest_day` with `422`, accepts `as_of >= imported_highest_day`; Stage 1 import still works; `SIGKILL` crash recovery preserves full history & `history_floor_day`; Stage 2 dashboard still works |
| Policy & Performance | Multi-seed benchmark across `standard`, `shared`, `staggered` + `largest()` beats starting policy by wide margin with 0 `world_3.audit()` violations and all requests < 1 s |
