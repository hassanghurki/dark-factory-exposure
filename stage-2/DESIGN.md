# Exposure — Stage 2 Architecture & Design

## 1. Overview

Stage 2 extends the Stage 1 Exposure service (copied forward into `stage-2/`, leaving `stage-1/` untouched) with six capabilities strictly per `stage-2.md`:

1. **Four package ecosystems** (`plain`, `wren`, `heron`, `crane`) with composite package identity `(ecosystem, package)` and ecosystem filtering on `GET /exposures`.
2. **Ecosystem-specific version grammars, equivalence, and total orders** across all four ecosystems while preserving original input spellings on stored records.
3. **Shared-slot planning** (`wren`, `heron`, `crane` upgrades of one package to the same version share 1 slot across deployments; `plain` takes 1 slot per deployment) with an upgraded multi-day shared-slot patch planner.
4. **Yanked releases** (`POST /yanks`, feed-only) excluded from future plans while still permitted in scans.
5. **Deployment freezes** (`POST /freezes`, team-own or ops) blocking upgrades on frozen days and incorporated into multi-day planner lookahead.
6. **Stage 1 → Stage 2 state import compatibility** (`POST /_test/import` accepts both Stage 1 and Stage 2 exports, repeating pre-export responses verbatim) and a **self-contained operations dashboard** (`GET /dashboard`, zero external host dependencies).

No future-stage features are included.

## 2. Technology Stack & Deployment

- **Runtime**: Python 3.12 (`python:3.12-slim`), `uvicorn[standard]` (single worker, `--loop uvloop --http httptools --backlog 2048 --no-access-log`) + `starlette` (`redirect_slashes=False`). Zero outbound network access at runtime.
- **Single-worker linearizability**: Preserves Stage 1's synchronous validate → WAL-`fsync` → in-memory-apply pipeline for strict linearizability under 50+ concurrent requests and `SIGKILL` crash safety.
- **Module Layout (`stage-2/`)**:

```text
stage-2/
├── DESIGN.md
├── Dockerfile
├── RUN.md
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── versions.py      # Strict grammars & cached order keys for plain, wren, heron, crane
│   ├── strict_json.py   # Strict JSON parsing, type/range/ecosystem/yank/freeze validators
│   ├── domain.py        # Ecosystem-scoped state, yanks, freezes, exposures, Stage 1+2 snapshots
│   ├── planner.py       # Multi-day Lagrangian shared-slot + freeze-aware optimizer
│   ├── storage.py       # Atomic epoch snapshots, CRC32-framed fsync WAL, Stage 1+2 import/export
│   ├── dashboard.py     # Self-contained HTML/CSS/JS ops dashboard (zero external assets)
│   └── main.py          # Starlette ASGI routes, precedence pipeline, error handlers
└── tests/
    ├── test_api.py      # Unit, edge-case, version-order, yank, freeze, upgrade & UI contract tests
    └── benchmark.py     # Multi-seed Stage 2 policy benchmark via world_2.py & held.py scoring
```

## 3. Ecosystems & Version Ordering (`app/versions.py`)

### 3.1 Ecosystems & Composite Package Keys
- Valid ecosystems: `ECOSYSTEMS = ("plain", "wren", "heron", "crane")`.
- Internal package identity is `PkgKey = tuple[str, str]` = `(ecosystem, package)` everywhere in memory (`releases`, `yanked`, `advisories_by_package`, `deployment.packages`, `exposures`, `planner`).
- Request inputs:
  - `POST /releases`, `POST /advisories`, `POST /yanks`, and each element of `packages` in `POST /deployments/{id}/scans` accept optional `"ecosystem"` (default `"plain"` when omitted). Any other value (including `null`, wrong type, or unknown string) is `422 validation_failed`.
  - Duplicate `(ecosystem, package)` in a single scan's `packages` is `422 validation_failed`; the same `package` name in distinct ecosystems is allowed.
- Response outputs:
  - Every Stage 2 response record naming a package includes `"ecosystem"` beside `"package"`: `release`, `advisory`, `deployment.packages[*]`, `exposures[*]`, `plan.upgrades[*]`, and `yank`.
  - `deployment.packages` is sorted by `(ecosystem, package)` ascending (standard ASCII string order: `crane` < `heron` < `plain` < `wren`, then `package`).
  - `GET /exposures` retains `(deployment_id, advisory_id)` ordering and adds optional query parameter `ecosystem`: if provided, must be one of the 4 valid ecosystems (single occurrence; empty string, unknown value, or duplicate param is `422 validation_failed`). Pagination (`after`, `limit`, `has_more`) operates on the filtered exposure stream.

### 3.2 Version Grammars, Equivalence & Ordering
Every version string must satisfy `type(v) is str`, `v.isascii()`, and `1 <= len(v) <= 64`, otherwise `422 validation_failed`. A **number** is `(?:0|[1-9][0-9]{0,8})` (non-negative decimal integer, <= 9 digits, no leading zero except `0`).

`version_order(ecosystem: str, text: str) -> tuple` (decorated with `@functools.lru_cache(maxsize=65536)`) parses and returns a strictly comparable Python tuple key:

1. **`plain`**:
   - Regex: `^N\.N\.N$`
   - Key: `(major, minor, patch)`.
2. **`wren`**:
   - Regex: `^N\.N\.N(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$`
   - Each pre-release identifier made solely of digits (`id.isdigit()`) must match `N` (no leading zeros, <= 9 digits). Build metadata identifiers have no numeric restriction beyond `[0-9A-Za-z-]+` and total length <= 64.
   - Key:
     - Without pre-release: `(core, 1, ())`
     - With pre-release: `(core, 0, tuple((1, int(i)) if i.isdigit() else (0, i) for i in pre.split(".")))`
     - Note: per `stage-2.md`, **numeric pre-release identifiers are newer than alphanumeric ones** (`1 > 0`), and build metadata is ignored.
3. **`heron`**:
   - Regex: `^(?:(N)!)?(N(?:\.N){0,4})(?:(a|b|rc)(N)|\.(post|dev)(N))?$`
   - Release has 1–5 dot-separated numbers; at most one suffix (`aN`, `bN`, `rcN`, `.postN`, or `.devN`).
   - Strip trailing zeros from release numbers so `2.0 == 2.0.0 == 2.0.0.0.0`.
   - Suffix rank: `{"dev": 0, "a": 1, "b": 2, "rc": 3, None: 4, "post": 5}`.
   - Key: `(int(epoch or 0), tuple(stripped_nums), rank[kind], int(suffix_n or 0))`.
4. **`crane`**:
   - Regex: `^(?:(N):)?([0-9][0-9A-Za-z.+~]*)(?:-([0-9A-Za-z.+~]+))?$` AND `not re.search(r"[0-9]{10}", text)`.
   - Epoch is a **number** (no leading zero; default `0`). Upstream starts with a digit; revision (default `"0"`) is non-empty; digit runs in upstream/revision are <= 9 digits and may have leading zeros.
   - Part key `_crane_part(s)`: split into alternating `(non_digits, digits)` via `re.findall(r"([^0-9]*)([0-9]*)", s)` (keeping non-empty pairs); map non-digit chars via `{"~": -1, ".": 300, "+": 301}.get(c, ord(c))` terminated with `0` (so `~` < end-of-run < ASCII letters < `.` < `+`); parse digits as `int(digits or 0)`; append sentinel `_END = ((0,), 0)`.
   - Key: `(int(epoch or 0), _crane_part(upstream), _crane_part(revision or "0"))`.

### 3.3 Semantic Equivalence vs. Original Spelling
Two versions `a, b` in `ecosystem` are **the same version** iff `version_order(ecosystem, a) == version_order(ecosystem, b)`:
- **Releases**: Indexed by `releases[(eco, pkg)][ver_key] = ReleaseRecord(version_str, day, yanked_day)`. Publishing a version with an existing `ver_key` (even if yanked or differently spelled, e.g. `2.0` vs `2.0.0`) returns `409 already_released`.
- **Advisory ranges**: Validated in the advisory's ecosystem; when both bounds are non-null, require `version_order(eco, introduced) < version_order(eco, fixed)` strictly (`422` if equal or reversed). Range texts are stored as published.
- **Scans & exposures**: Scan verifies `version_order(eco, v) in releases.get((eco, pkg), {})` (yanked releases ARE accepted in scans!). `deployment.packages[(eco, pkg)]` and `exposure.version` keep the exact version string sent by the latest scan. If an exposure continues to hold across a scan (even with a differently spelled equivalent version), `opened_day` and `fix_by` stay immutable while `version` updates to the latest scan's text.
- **Yanks**: Match release by `ver_key`; return `version` as originally released (`ReleaseRecord.version_str`).
- **Plans**: Compare versions using `ver_key`, ignore yanked releases, and emit `version` as originally released (`ReleaseRecord.version_str`).

## 4. New Endpoints, Precedence & Idempotency

### 4.1 Request Precedence (§4) & Raw-Body Idempotency
Every endpoint checks in strict order:
`401 unauthenticated` → `403 forbidden` → `404 path IDs` → `422 headers & body` → idempotency replay / `409 idempotency_key_reuse` → `409 stale_time` → state checks (persisting refusals in steps 6–7).

**Critical Idempotency Design**: Compute `body_canon = canonical_json(parsed)` from the **validated raw parsed request JSON** (NOT after injecting default `"ecosystem": "plain"`).
- Guarantees exact compatibility with Stage 1 → Stage 2 upgraded idempotency records: when a pre-export Stage 1 request (without `"ecosystem"`) is replayed against Stage 2, `body_canon` matches the imported Stage 1 record verbatim and returns the exact Stage 1 response.
- Guarantees that changing a request body between omitting `"ecosystem"` and passing `"ecosystem": "plain"` with the same `Idempotency-Key` is properly rejected with `409 idempotency_key_reuse`.

### 4.2 `POST /yanks` (`feed`)
- **Headers**: `Idempotency-Key` (1..200 chars, no control chars).
- **Body**: allowed `{"ecosystem", "package", "version", "day"}`, required `{"package", "version", "day"}`.
- **State checks**:
  - `ver_key not in releases.get((eco, pkg), {})` → persist refusal & return `409 unknown_release`.
  - `release.yanked_day is not None` → persist refusal & return `409 already_yanked`.
- **Success (`200`)**: Mark release yanked (`yanked_day = day`), advance `highest_accepted_day`, persist WAL event + idempotency record, return:
  `{"yank": {"ecosystem": eco, "package": pkg, "version": release.version_str, "day": day}}`.

### 4.3 `POST /freezes` (`team` own deployment, or `ops`)
- **Headers**: `Idempotency-Key` (1..200 chars, no control chars).
- **Body**: exact keys `{"deployment_id", "from", "until", "day"}`.
  - `deployment_id`: valid ID (`[A-Za-z0-9_.:-]{1,64}`).
  - `day`: strict int `>= 0`; `from`: strict int `>= day`; `until`: strict int `>= from`.
- **State checks (after idempotency replay and `stale_time`, matching `POST /tokens`)**:
  - Look up `deployment_id` in `state.deployments`. If missing, or if `caller.kind == "team"` and `dep.team_id != caller.id` → persist refusal & return `404 not_found`.
- **Success (`201`)**: Append `(from_day, until_day, day)` to `state.freezes[deployment_id]` (overlapping or repeated freezes are allowed), advance `highest_accepted_day`, persist WAL event + idempotency record, return:
  `{"freeze": {"deployment_id": did, "from": from_day, "until": until_day, "day": day}}`.
- **Freeze semantics**: `state.is_frozen(did, d)` is `True` iff any freeze `(f_from, f_until, _)` for `did` satisfies `f_from <= d <= f_until`.

## 5. Crash-Safe Persistence & Stage 1 → Stage 2 Upgrades (`app/storage.py`)

- Keeps Stage 1's atomic epoch snapshot (`manifest.json`, `snap.<epoch>.json`) + CRC32-framed `fsync` WAL (`wal.<epoch>.log`) design.
- New WAL event ops: `"yank"` and `"freeze"`; existing ops `"release"`, `"advisory"`, `"scan"`, `"plan"` carry `"ecosystem"`.
- **Export format**: `EXPORT_FORMAT_V2 = "exposure.stage2.snapshot.v1"`, checksum = `sha256("exposure.stage2.snapshot.v1:" + canonical_json(state))`. State includes `yanks` (sorted list of `{ecosystem, package, version, day}`) and `freezes` (sorted list of `{deployment_id, from, until, day}`), plus `"ecosystem"` on all releases, advisories, deployment packages, exposures, and plan upgrades.
- **Import compatibility (`POST /_test/import`)**:
  - Accepts `"exposure.stage2.snapshot.v1"` (validates v2 checksum + strict v2 schema).
  - Accepts `"exposure.stage1.snapshot.v1"` (validates Stage 1 checksum `sha256("exposure.stage1.snapshot.v1:" + canonical_json(state))` + strict Stage 1 schema):
    - Migrates every release, advisory, deployment package, exposure, and plan upgrade to `ecosystem = "plain"`.
    - Initializes empty `yanks` and `freezes`.
    - Preserves `idempotency` records **completely verbatim** (`method`, `path`, `body_canonical`, `status`, `response`) so any pre-export response replays identically.
  - Any invalid/corrupted/foreign document returns `422 validation_failed` and leaves current state untouched.
  - On valid import, `store.replace_state(new_state)` atomically writes a v2 snapshot at `epoch + 1`, so subsequent container restarts recover cleanly.

## 6. Multi-Day Shared-Slot & Freeze-Aware Patch Planner (`app/planner.py`)

### 6.1 Problem Structure in Stage 2
Stage 2 halves daily slot capacity (`slots // 2`, e.g., 18 weekday / 6 weekend) while introducing:
- **Shared slots**: All upgrades of one `(eco, pkg)` (`eco != "plain"`) to the same target version share **1 slot total** regardless of how many deployments are upgraded. `plain` upgrades still cost 1 slot per deployment.
- **Known future freezes**: Freezes arrive up to 4 days in advance and block deployments for up to 7 days. Deferring an upgrade right before a freeze forces an extra 1–2 week delay (often crossing `fix_by` into 5× overdue or 10× exploit).
- **Yanks**: Yanked releases are excluded from valid upgrade targets.

### 6.2 Optimization Algorithm

Given `day` $d$ and `slots` $S$ (if $S = 0$, return `[]`):

1. **Exact Precomputation**:
   - Precompute discounted Bayesian exploit factors `disc_ef[adv_id][k]` for $k \in [0, H-1]$ ($H = 14$, $\tau = 10.0$) and $O(1)$ geometric tail sums `g1, g2` up to `val_horizon = 35` (as in Stage 1).
   - For every deployment `did`, precompute exact freeze-aware availability:
     `avail[did][k] = ((d + k) % 7 in dep.windows_set) and not state.is_frozen(did, d + k)` for $k \in [0, H-1]$, plus extended next-available lookahead up to $k = 28$ when a deployment is frozen across its next window so long freeze delays are priced accurately.
   - Filter each package's `sorted_releases` to non-yanked targets `valid_releases[(eco, pkg)]`.
   - Estimate future daily slot capacities `caps[0..H-1]` from `state.plans` weekday history (`caps[0] = S`).

2. **Target Version Selection per Exposed `(did, eco, pkg)`**:
   - Choose the non-yanked released version `v > running_ver` closing $\ge 1$ open exposure that minimizes remaining expected discounted risk over `val_horizon` (breaking ties toward the **newest** non-yanked release to maximize immunity to future advisories and maximize shared-slot alignment across deployments).
   - Fast path: if the newest non-yanked release of `(eco, pkg)` is clean of all known advisories and `> running_ver`, select it directly in $O(1)$.
   - Compute `cost_arr[k]` ($k \in [0, H]$): discounted expected risk incurred before patching on day $d + k$ (or staying unpatched through `val_horizon` at $k = H$).

3. **Joint Multi-Day Lagrangian Shadow-Price Decomposition**:
   - Group exposed items into:
     - **Individual `plain` items**: each `(did, "plain", pkg, target_v)` costs 1 slot on one available day $k$.
     - **Shared-slot families**: group exposed `wren`/`heron`/`crane` items by `(eco, pkg, target_ver_key)`. Choosing a set of days $K_f \subseteq \{0, \dots, H-1\}$ for family $f$ costs 1 slot on each day $k \in K_f$ and patches every deployment $d \in f$ on its earliest day $\min((K_f \cap \text{avail}(d)) \cup \{H\})$.
   - Maintain non-negative shadow slot prices $\lambda_0, \dots, \lambda_{H-1}$ (initialized to 0) and run fast projected subgradient updates (up to 25 iterations, early-stopping on convergence):
     - Given $\lambda$:
       - Each `plain` item picks $k^* = \arg\min_{k \in \text{avail}(i) \cup \{H\}} (\text{cost}_i[k] + \lambda_k)$ (with $\lambda_H = 0$).
       - Each shared-slot family $f$ picks $K_f \subseteq \{0, \dots, H-1\}$ minimizing $\sum_{k \in K_f} \lambda_k + \sum_{d \in f} \min_{k \in (K_f \cap \text{avail}(d)) \cup \{H\}} \text{cost}_d[k]$ via exact greedy-add + 1-drop local search (fast since $H = 14$ and $|K_f|$ is small).
     - Compute daily slot demand `demand[k]` across all `plain` items and shared families; update $\lambda_k = \max(0, \lambda_k + \eta_t (\text{demand}[k] - \text{caps}[k]))$ (using smoothed/averaged $\bar{\lambda}_1, \dots, \bar{\lambda}_{H-1}$ over the second half of iterations for stability).
   - **Exact Day-0 Opportunity Valuation** using converged future shadow prices $\bar{\lambda}_1, \dots, \bar{\lambda}_{H-1}$:
     - For each `plain` item $i$ available today ($0 \in \text{avail}(i)$):
       $$V_{\text{today}}(i) = \min_{k \in (\text{avail}(i) \setminus \{0\}) \cup \{H\}} (\text{cost}_i[k] + \bar{\lambda}_k) - \text{cost}_i[0]$$
     - For each shared-slot family $f$ with $\ge 1$ deployment available today:
       $$V_{\text{today}}(f) = J^*(f \mid K_f \subseteq \{1,\dots,H-1\}, \bar{\lambda}) - J^*(f \mid 0 \in K_f, \bar{\lambda})$$
       where $J^*(f \mid 0 \in K_f, \bar{\lambda})$ excludes $\lambda_0$. This automatically captures:
       - Multi-deployment slot leverage (5×–30× value per slot for popular shared packages),
       - Window scarcity & upcoming freezes (huge delay cost when next available day is far away),
       - Upcoming overdue cliffs & exploitation hazard,
       - Future weekend congestion ($\bar{\lambda}_k$ rises on tight days),
       - Free rides on tomorrow's shared bundle when a daily-window deployment can join tomorrow's already-scheduled bundle without paying a new slot.
   - Select top `slots` day-0 candidates with $V_{\text{today}} > 0$ (if two families share the same `(eco, pkg)` with overlapping deployments, dynamically deduplicate already-selected deployments via lazy re-scoring).

4. **Zero-Slot Free Piggybacking on Selected Shared Slots**:
   - For every selected shared slot `(eco, pkg, target_v)` (`eco != "plain"`):
     - Upgrade any other in-window, non-frozen deployment running `(eco, pkg)` at a version `< target_v` (not yet upgraded for `(eco, pkg)`):
       - Always piggyback exposed deployments when `target_v` reduces or preserves remaining expected risk.
       - Also piggyback non-exposed deployments when `target_v` is 100% clean of all known advisories (zero extra slot cost, protects against future advisories; benchmarked on `world_2.py`).

5. **Rule 4 Compliance Guarantee**:
   - While `used_slots < slots`, inspect any remaining in-window, non-frozen `(did, eco, pkg)` not yet upgraded that has any closable open exposure (including severity-0 or non-positive-benefit cases). Add its best closing upgrade (reusing an already-paid shared slot for 0 extra slots when possible, else consuming 1 slot) until `used_slots == slots` or none remain.

6. **Benchmarked Spare-Slot Proactive Freshness Upgrades**:
   - When `used_slots < slots` (no closable open exposures remain today), evaluate proactive upgrades to the newest clean non-yanked release — prioritizing shared-ecosystem packages where 1 spare slot freshens many stale deployments simultaneously.
   - Builder benchmarks proactive piggybacking, spare-slot freshness upgrades, `headroom`, `discount`, and subgradient iterations on `world_2.py` + `held.py` across multiple seeds (including `largest()`) and ships the lowest-loss compliant configuration with p99 latency well under 100 ms.

## 7. Operations Dashboard (`GET /dashboard`, `app/dashboard.py`)

- **Serving**: `GET /dashboard` returns `200 OK` with `Content-Type: text/html; charset=utf-8` and requires **no authentication**. All CSS, JS, and inline data-URI favicon (`<link rel="icon" href="data:,">`) are embedded directly in the response — zero external host requests.
- **Exact `data-testid` Contract**:
  - `dashboard-token`: `<input type="text" autocomplete="off" spellcheck="false">` for the ops token.
  - `dashboard-open`: `<button>` (also triggered on Enter in `dashboard-token`) fetching `GET /summary` and `GET /exposures?limit=50[&ecosystem=...]` in parallel.
  - `dashboard-refresh`: `<button>` re-fetching both endpoints while preserving the active token and selected ecosystem filter.
  - `dashboard-error`: visible alert banner with a clear error message whenever the token is missing, invalid (`401`), non-ops (`403`), or a request fails; hidden (`hidden` attribute / `display: none`) otherwise. Whenever `dashboard-error` is shown (including after a previously successful load), the entire fleet panel is hidden and cleared so **no `summary-*` or `exposure-*` element is visible**.
  - `summary-day`, `summary-open-exposures`, `summary-overdue`, `summary-exploited-open`, `summary-risk`: each contains **only** the plain decimal integer from `GET /summary` (no commas, no unit labels inside the element).
  - `exposures-ecosystem`: `<select>` with exactly five `<option>` elements having `value=""` (All ecosystems), `"plain"`, `"wren"`, `"heron"`, `"crane"`. Changing selection fetches matching exposures (`GET /exposures?limit=50[&ecosystem=...]`) and refreshes summary atomically.
  - `exposures`: `<tbody>` container whose **only direct children** are the exposure `<tr>` rows (up to 50 rows in API order; 0 children when empty — empty-state banner is rendered in a sibling element outside `exposures`).
  - Per-row elements (constructed safely with `document.createElement` + `.textContent`, zero `innerHTML`, and **no `text-transform: uppercase`** so `innerText` matches spec casing exactly):
    - `exposure-{deployment_id}/{advisory_id}`
    - `exposure-{deployment_id}/{advisory_id}-package`: `${e.ecosystem} ${e.package}`
    - `exposure-{deployment_id}/{advisory_id}-version`: `${e.version}`
    - `exposure-{deployment_id}/{advisory_id}-due`: `${e.fix_by}` (plain decimal integer)
    - `exposure-{deployment_id}/{advisory_id}-state`: `"exploited"` if `e.exploited`, else `"overdue"` if `e.overdue`, else `"open"`.
- **Atomic Reveal & Concurrency Safety**:
  - Before `dashboard-open` succeeds, the entire fleet container is hidden (`hidden`), so no `summary-*` or `exposure-*` element is visible.
  - `dashboard-open` awaits `Promise.all([fetchSummary, fetchExposures])`, populates all 5 summary values and all exposure rows in the DOM first, and **only then** unhides the fleet container (eliminating any race with automated tests waiting on `summary-day:visible`).
  - A monotonic request sequence counter discards stale out-of-order responses from rapid clicks or filter switches.
- **UX & Responsiveness**:
  - Clean high-contrast ops UI with clear visual states: initial locked prompt, in-flight loading indicator, error alert, empty exposures state, and populated fleet KPI cards + responsive scrollable exposure table across desktop (1440px), tablet (768px), and mobile (375px) viewports.

## 8. Performance & Verification Targets

- Per-request latency: p99 < 50 ms, max < 250 ms (strict limit: 1 s) even on `largest()` (300 deployments, 100 packages, 3,000 releases, 600 advisories, 180 days) and 50 concurrent requests.
- Zero audit violations across `world_2.py` multi-seed runs and `harness run --track exposure --repo /Users/ghurki/hackaton/band-work/result --stage 2 --mode isolated`.
- Stage 2 exposure loss significantly below the Stage 2 starting policy across multiple seeds (measured via `world_2.py` + `held.py`'s `quarter_score`).
