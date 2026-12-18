"""Core domain model, moment-ordered temporal engine, and v1-v4 snapshots for Exposure Stage 4."""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any

from app.strict_json import (
    ApiError,
    require_dict,
    require_ecosystem,
    require_exact_keys,
    require_id,
    require_int,
    require_list,
    require_package,
    require_str,
    require_version,
    validate_idempotency_key,
    validate_range,
    validate_requires,
    validate_windows,
)
from app.versions import version_order

EXPLOITED_MULTIPLIER = 10
OVERDUE_MULTIPLIER = 5
LATE_SCAN_WINDOW = 14
KNOWN_CACHE_MAX = 16

PkgKey = tuple[str, str]  # (ecosystem, package)


def compute_fix_by(opened_day: int, severity: int) -> int:
    """Compute fix-by day from opened_day and severity per spec §9 / Stage 4 rule 5."""
    if severity >= 90:
        return opened_day + 7
    if severity >= 70:
        return opened_day + 30
    if severity >= 40:
        return opened_day + 90
    return opened_day + 180


def exposure_weight(
    criticality: int,
    severity: int,
    exploited_day: int | None,
    fix_by: int,
    day: int,
) -> int:
    """Exact integer weight of an open (unaccepted) exposure on `day` per spec §11."""
    mult = 1
    if exploited_day is not None and exploited_day <= day:
        mult *= EXPLOITED_MULTIPLIER
    if day > fix_by:
        mult *= OVERDUE_MULTIPLIER
    return criticality * severity * mult


@dataclass(slots=True, frozen=True)
class Caller:
    kind: str  # "role" or "team"
    id: str    # "feed", "scanner", "ops", or team_id

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.id}"


@dataclass(slots=True, frozen=True)
class CompiledRange:
    introduced_str: str | None
    fixed_str: str | None
    introduced_ver: tuple | None
    fixed_ver: tuple | None

    @classmethod
    def from_dict(cls, raw: dict[str, str | None], ecosystem: str) -> CompiledRange:
        intro = raw["introduced"]
        fixed = raw["fixed"]
        return cls(
            introduced_str=intro,
            fixed_str=fixed,
            introduced_ver=version_order(ecosystem, intro) if intro is not None else None,
            fixed_ver=version_order(ecosystem, fixed) if fixed is not None else None,
        )

    def to_dict(self) -> dict[str, str | None]:
        return {"introduced": self.introduced_str, "fixed": self.fixed_str}

    def contains(self, ver: tuple) -> bool:
        if self.introduced_ver is not None and ver < self.introduced_ver:
            return False
        if self.fixed_ver is not None and ver >= self.fixed_ver:
            return False
        return True


@dataclass(slots=True, frozen=True)
class Requirement:
    package: str
    range: CompiledRange

    def to_dict(self) -> dict[str, Any]:
        return {"package": self.package, "range": self.range.to_dict()}


@dataclass(slots=True)
class ReleaseRecord:
    version_str: str
    day: int
    yanked_day: int | None = None
    requires: tuple[Requirement, ...] = ()


def version_in_ranges(ver: tuple, ranges: list[CompiledRange]) -> bool:
    for rng in ranges:
        if rng.contains(ver):
            return True
    return False


def compute_via(
    running: dict[PkgKey, str],
    releases: dict[PkgKey, dict[tuple, ReleaseRecord]],
) -> dict[PkgKey, list[str]]:
    """Compute top-level package reachability (`via`) for a deployment's running packages.

    Follows every requirement listed by a running package's release whose required
    package (in the same ecosystem) is also running, regardless of whether the range holds.
    """
    if not running:
        return {}
    edges: dict[PkgKey, list[PkgKey]] = {}
    required: set[PkgKey] = set()
    for pkg_key, ver_str in running.items():
        eco, _ = pkg_key
        rec = releases.get(pkg_key, {}).get(version_order(eco, ver_str))
        if rec is not None and rec.requires:
            dsts = [
                (eco, req.package)
                for req in rec.requires
                if (eco, req.package) in running
            ]
            edges[pkg_key] = dsts
            required.update(dsts)
        else:
            edges[pkg_key] = []

    via_sets: dict[PkgKey, set[str]] = {k: set() for k in running}
    for top in running:
        if top in required:
            continue
        top_name = top[1]
        seen: set[PkgKey] = set()
        stack = [top]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            via_sets[node].add(top_name)
            dsts = edges[node]
            if dsts:
                stack.extend(dsts)

    return {k: sorted(names) for k, names in via_sets.items()}


@dataclass(slots=True)
class Advisory:
    advisory_id: str
    ecosystem: str
    package: str
    ranges: list[CompiledRange]
    severity: int
    likelihood: int
    published_day: int
    exploited_day: int | None = None
    amended_day: int | None = None
    withdrawn_day: int | None = None
    withdrawn_seq: int | None = None
    exploited_recorded_seq: int | None = None
    # Chronological list of (day, seq, ranges, severity)
    revisions: list[tuple[int, int, list[CompiledRange], int]] = field(default_factory=list)
    rev_days: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.revisions:
            self.revisions = [(self.published_day, 0, self.ranges, self.severity)]
            self.rev_days = [self.published_day]
        elif not self.rev_days:
            self.rev_days = [r[0] for r in self.revisions]

    def add_revision(
        self,
        day: int,
        seq: int,
        ranges: list[CompiledRange],
        severity: int,
    ) -> None:
        self.ranges = ranges
        self.severity = severity
        self.amended_day = day
        self.revisions.append((day, seq, ranges, severity))
        self.rev_days.append(day)

    def covering_at(
        self, day: int, seq: int
    ) -> tuple[list[CompiledRange], int] | None:
        """Return (ranges, severity) at moment (day, seq), or None before pub / after withdrawal."""
        if self.withdrawn_day is not None and self.withdrawn_seq is not None:
            if (self.withdrawn_day, self.withdrawn_seq) <= (day, seq):
                return None
        idx = bisect.bisect_right(self.rev_days, day) - 1
        while idx >= 0:
            r_day, r_seq, r_ranges, r_sev = self.revisions[idx]
            if r_day < day or r_seq <= seq:
                return (r_ranges, r_sev)
            idx -= 1
        return None

    def severity_on(self, day: int, max_seq: int | None = None) -> int:
        """Return advisory severity at the end of `day` (restricted to seq <= max_seq if given)."""
        idx = bisect.bisect_right(self.rev_days, day) - 1
        if max_seq is not None:
            while idx > 0 and self.revisions[idx][1] > max_seq:
                idx -= 1
        if idx < 0:
            idx = 0
        return self.revisions[idx][3]

    def is_exploited_on(self, day: int, max_seq: int | None = None) -> bool:
        if self.exploited_day is None or self.exploited_day > day:
            return False
        if max_seq is not None and (
            self.exploited_recorded_seq is None or self.exploited_recorded_seq > max_seq
        ):
            return False
        return True

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "advisory_id": self.advisory_id,
            "ecosystem": self.ecosystem,
            "package": self.package,
            "ranges": [r.to_dict() for r in self.ranges],
            "severity": self.severity,
            "likelihood": self.likelihood,
            "published_day": self.published_day,
            "exploited_day": self.exploited_day,
            "amended_day": self.amended_day,
            "withdrawn_day": self.withdrawn_day,
        }


@dataclass(slots=True)
class Deployment:
    deployment_id: str
    team_id: str
    criticality: int
    windows: list[int]
    windows_set: frozenset[int] = field(init=False)
    packages: dict[PkgKey, str] = field(default_factory=dict)
    last_scan_day: int | None = None
    settings_days: list[int] = field(default_factory=list)
    settings_vals: list[tuple[int, tuple[int, ...]]] = field(default_factory=list)
    # Chronological by (day, seq): parallel scan_days and scan_events
    scan_days: list[int] = field(default_factory=list)
    scan_events: list[tuple[int, int, dict[PkgKey, str]]] = field(default_factory=list)
    seen_packages: set[PkgKey] = field(default_factory=set)
    max_late_scan_seq: int = 0

    def __post_init__(self) -> None:
        self.windows_set = frozenset(self.windows)
        if not self.settings_days:
            self.settings_days = [0]
            self.settings_vals = [(self.criticality, tuple(self.windows))]
        if not self.seen_packages:
            if self.packages:
                self.seen_packages.update(self.packages.keys())
            for _, _, pkgs in self.scan_events:
                self.seen_packages.update(pkgs.keys())

    def set_windows(self, windows: list[int]) -> None:
        self.windows = list(windows)
        self.windows_set = frozenset(windows)

    def record_settings(self, day: int, criticality: int, windows: list[int]) -> None:
        val = (criticality, tuple(windows))
        if self.settings_days and self.settings_days[-1] == day:
            self.settings_vals[-1] = val
        else:
            self.settings_days.append(day)
            self.settings_vals.append(val)

    def settings_at(self, as_of: int) -> tuple[int, tuple[int, ...]]:
        idx = bisect.bisect_right(self.settings_days, as_of) - 1
        if idx < 0:
            idx = 0
        return self.settings_vals[idx]

    def criticality_at(self, as_of: int) -> int:
        return self.settings_at(as_of)[0]

    def insert_scan(self, day: int, seq: int, new_pkgs: dict[PkgKey, str]) -> None:
        idx = bisect.bisect_right(self.scan_days, day)
        stored = new_pkgs
        if idx > 0 and self.scan_events[idx - 1][2] == new_pkgs:
            stored = self.scan_events[idx - 1][2]
        self.scan_days.insert(idx, day)
        self.scan_events.insert(idx, (day, seq, stored))
        self.seen_packages.update(stored.keys())
        latest_day, _, latest_pkgs = self.scan_events[-1]
        self.packages = latest_pkgs
        self.last_scan_day = latest_day

    def scan_at(
        self, as_of: int, max_seq: int | None = None
    ) -> tuple[dict[PkgKey, str], int | None]:
        idx = bisect.bisect_right(self.scan_days, as_of) - 1
        if max_seq is None:
            if idx < 0:
                return {}, None
            d, _, pkgs = self.scan_events[idx]
            return pkgs, d
        while idx >= 0 and self.scan_events[idx][1] > max_seq:
            idx -= 1
        if idx < 0:
            return {}, None
        d, _, pkgs = self.scan_events[idx]
        return pkgs, d

    def needs_known_rebuild(self, as_of: int, cutoff_seq: int) -> bool:
        if self.max_late_scan_seq <= cutoff_seq:
            return False
        idx = bisect.bisect_right(self.scan_days, as_of) - 1
        while idx >= 0:
            if self.scan_events[idx][1] > cutoff_seq:
                return True
            idx -= 1
        return False

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "team_id": self.team_id,
            "criticality": self.criticality,
            "windows": list(self.windows),
            "packages": [
                {"ecosystem": eco, "package": pkg, "version": self.packages[(eco, pkg)]}
                for eco, pkg in sorted(self.packages)
            ],
            "last_scan_day": self.last_scan_day,
        }

    def to_api_dict_at(self, as_of: int) -> dict[str, Any]:
        crit, wins = self.settings_at(as_of)
        pkgs, lsd = self.scan_at(as_of)
        return {
            "deployment_id": self.deployment_id,
            "team_id": self.team_id,
            "criticality": crit,
            "windows": list(wins),
            "packages": [
                {"ecosystem": eco, "package": pkg, "version": pkgs[(eco, pkg)]}
                for eco, pkg in sorted(pkgs)
            ],
            "last_scan_day": lsd,
        }


@dataclass(slots=True)
class Exposure:
    deployment_id: str
    advisory_id: str
    ecosystem: str
    package: str
    version: str
    opened_day: int


@dataclass(slots=True)
class ExposureEpisode:
    deployment_id: str
    advisory_id: str
    ecosystem: str
    package: str
    opened_day: int
    closed_day: int | None

    def is_open_at(self, as_of: int) -> bool:
        return self.opened_day <= as_of and (
            self.closed_day is None or as_of < self.closed_day
        )


@dataclass(slots=True)
class IdemRecord:
    method: str
    path: str
    body_canonical: str
    status: int
    response: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "path": self.path,
            "body_canonical": self.body_canonical,
            "status": self.status,
            "response": self.response,
        }


class ExposureState:
    """In-memory state of the Exposure Stage 4 service with deterministic WAL replay."""

    def __init__(self) -> None:
        self.highest_accepted_day: int = 0
        self.history_floor_day: int = 0
        self.known_floor_day: int = 0
        self.scan_floor_day: int = 0
        self.accept_seq: int = 0
        # Records (day, pre_seq) whenever an accepted request advances highest_accepted_day
        self.jump_days: list[int] = []
        self.jump_prev_seqs: list[int] = []
        self.teams: set[str] = set()
        self.tokens: dict[str, Caller] = {}
        self.caller_tokens: dict[str, str] = {}
        self.seen_tokens: set[str] = set()
        self.deployments: dict[str, Deployment] = {}
        self.sorted_deployment_ids: list[str] = []
        self.team_deployments: dict[str, list[str]] = {}
        # (ecosystem, package) -> {ver_key: ReleaseRecord}
        self.releases: dict[PkgKey, dict[tuple, ReleaseRecord]] = {}
        # (ecosystem, package) -> sorted list of (ver_key, released_version_str)
        self.sorted_releases: dict[PkgKey, list[tuple[tuple, str]]] = {}
        self.advisories: dict[str, Advisory] = {}
        self.advisories_by_package: dict[PkgKey, list[str]] = {}
        self.exposures: dict[str, dict[str, Exposure]] = {}
        # deployment_id -> advisory_id -> chronological list of ExposureEpisode
        self.exposure_history: dict[str, dict[str, list[ExposureEpisode]]] = {}
        # (deployment_id, advisory_id) -> list of (from_day, until_day, seq)
        self.acceptances: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
        # deployment_id -> list of (from_day, until_day, day)
        self.freezes: dict[str, list[tuple[int, int, int]]] = {}
        self.plans: dict[int, dict[str, Any]] = {}
        self.idempotency: dict[str, dict[str, IdemRecord]] = {}
        # Immutable pre-import baseline for Stage 1/2/3 upgrade imports
        self.baseline_import: dict[str, dict[str, Any]] | None = None
        # Bounded cache for `known` reads: (accept_seq, as_of, cutoff_seq) -> {did: (dep_hist, pkgs)}
        self._known_cache: dict[
            tuple[int, int, int],
            dict[str, tuple[dict[str, list[ExposureEpisode]], dict[PkgKey, str]]],
        ] = {}

    @classmethod
    def from_reset(cls, validated: dict[str, Any]) -> ExposureState:
        st = cls()
        for role, field_name in (
            ("feed", "feed_token"),
            ("scanner", "scanner_token"),
            ("ops", "ops_token"),
        ):
            tok = validated[field_name]
            caller = Caller("role", role)
            st.tokens[tok] = caller
            st.caller_tokens[caller.key] = tok
            st.seen_tokens.add(tok)

        for t in validated["teams"]:
            tid = t["team_id"]
            tok = t["token"]
            st.teams.add(tid)
            st.team_deployments[tid] = []
            caller = Caller("team", tid)
            st.tokens[tok] = caller
            st.caller_tokens[caller.key] = tok
            st.seen_tokens.add(tok)

        for d in validated["deployments"]:
            dep = Deployment(
                deployment_id=d["deployment_id"],
                team_id=d["team_id"],
                criticality=d["criticality"],
                windows=list(d["windows"]),
            )
            st.deployments[dep.deployment_id] = dep
            st.exposures[dep.deployment_id] = {}
            st.exposure_history[dep.deployment_id] = {}
            st.team_deployments[dep.team_id].append(dep.deployment_id)

        st.sorted_deployment_ids = sorted(st.deployments.keys())
        for tid in st.team_deployments:
            st.team_deployments[tid].sort()
        return st

    # ---- Lookup & Temporal helpers ---------------------------------------------------

    def _advance_seq(self, day: int) -> int:
        pre_seq = self.accept_seq
        if day > self.highest_accepted_day:
            self.jump_days.append(day)
            self.jump_prev_seqs.append(pre_seq)
            self.highest_accepted_day = day
        self.accept_seq = pre_seq + 1
        if self._known_cache:
            self._known_cache.clear()
        return self.accept_seq

    def cutoff_seq_for_known(self, known: int) -> int:
        """Exact accept_seq immediately before the first accepted request with day > known."""
        idx = bisect.bisect_right(self.jump_days, known)
        if idx < len(self.jump_prev_seqs):
            return self.jump_prev_seqs[idx]
        return self.accept_seq

    def min_scan_day(self) -> int:
        return max(self.scan_floor_day, self.highest_accepted_day - LATE_SCAN_WINDOW)

    def get_release(self, pkg_key: PkgKey, version_str: str) -> ReleaseRecord | None:
        pkg_rels = self.releases.get(pkg_key)
        if not pkg_rels:
            return None
        ver_key = version_order(pkg_key[0], version_str)
        return pkg_rels.get(ver_key)

    def is_yanked(self, pkg_key: PkgKey, ver_key: tuple) -> bool:
        pkg_rels = self.releases.get(pkg_key)
        if not pkg_rels:
            return False
        rec = pkg_rels.get(ver_key)
        return rec is not None and rec.yanked_day is not None

    def is_frozen(self, deployment_id: str, day: int) -> bool:
        for f_from, f_until, _ in self.freezes.get(deployment_id, ()):
            if f_from <= day <= f_until:
                return True
        return False

    def accepted_until(
        self,
        deployment_id: str,
        advisory_id: str,
        day: int,
        max_seq: int | None = None,
    ) -> int | None:
        items = self.acceptances.get((deployment_id, advisory_id))
        if not items:
            return None
        best: int | None = None
        for f_day, u_day, seq in items:
            if f_day <= day <= u_day and (max_seq is None or seq <= max_seq):
                if best is None or u_day > best:
                    best = u_day
        return best

    # ---- Idempotency helpers ---------------------------------------------------------

    def lookup_idempotency(self, caller_key: str, key: str) -> IdemRecord | None:
        bucket = self.idempotency.get(caller_key)
        if bucket is None:
            return None
        return bucket.get(key)

    def _record_idem(self, idem: dict[str, Any]) -> None:
        caller_key = idem["caller_key"]
        bucket = self.idempotency.setdefault(caller_key, {})
        bucket[idem["key"]] = IdemRecord(
            method=idem["method"],
            path=idem["path"],
            body_canonical=idem["body_canonical"],
            status=idem["status"],
            response=idem["response"],
        )

    # ---- Moment-ordered episode engine -----------------------------------------------

    def _compute_deployment_episodes(
        self,
        did: str,
        max_day: int | None = None,
        max_seq: int | None = None,
    ) -> tuple[dict[str, list[ExposureEpisode]], dict[str, Exposure]]:
        """Replay all moments affecting `did` in exact (day, seq) order."""
        dep = self.deployments[did]
        if self.baseline_import is not None:
            base_dep = self.baseline_import.get(did)
            if base_dep is not None:
                running: dict[PkgKey, str] = dict(base_dep["packages"])
                dep_hist: dict[str, list[ExposureEpisode]] = {}
                held_ep: dict[str, ExposureEpisode] = {}
                for aid, eps in base_dep["episodes"].items():
                    copied = [
                        ExposureEpisode(
                            deployment_id=ep.deployment_id,
                            advisory_id=ep.advisory_id,
                            ecosystem=ep.ecosystem,
                            package=ep.package,
                            opened_day=ep.opened_day,
                            closed_day=ep.closed_day,
                        )
                        for ep in eps
                    ]
                    dep_hist[aid] = copied
                    if copied and copied[-1].closed_day is None:
                        held_ep[aid] = copied[-1]
            else:
                running = {}
                dep_hist = {}
                held_ep = {}
            min_seq = 1
        else:
            running = {}
            dep_hist = {}
            held_ep = {}
            min_seq = 0

        # kind 0 = scan (payload = pkgs dict), kind 1 = advisory revision/withdrawal (payload = aid)
        moments: list[tuple[int, int, int, Any]] = []
        relevant_pkgs: set[PkgKey] = set(running.keys())
        for s_day, s_seq, s_pkgs in dep.scan_events:
            if s_seq < min_seq:
                continue
            if max_day is not None and s_day > max_day:
                continue
            if max_seq is not None and s_seq > max_seq:
                continue
            moments.append((s_day, s_seq, 0, s_pkgs))
            relevant_pkgs.update(s_pkgs.keys())

        seen_advs: set[str] = set()
        for pk in relevant_pkgs:
            for aid in self.advisories_by_package.get(pk, ()):
                if aid in seen_advs:
                    continue
                seen_advs.add(aid)
                adv = self.advisories[aid]
                for r_day, r_seq, _, _ in adv.revisions:
                    if r_seq < min_seq:
                        continue
                    if max_day is not None and r_day > max_day:
                        continue
                    if max_seq is not None and r_seq > max_seq:
                        continue
                    moments.append((r_day, r_seq, 1, aid))
                if adv.withdrawn_day is not None and adv.withdrawn_seq is not None:
                    w_day = adv.withdrawn_day
                    w_seq = adv.withdrawn_seq
                    if w_seq >= min_seq:
                        if (max_day is None or w_day <= max_day) and (
                            max_seq is None or w_seq <= max_seq
                        ):
                            moments.append((w_day, w_seq, 1, aid))

        moments.sort(key=lambda m: (m[0], m[1]))

        advisories = self.advisories
        adv_by_pkg = self.advisories_by_package

        for m_day, m_seq, kind, payload in moments:
            if kind == 0:
                running = payload
                check_aids: set[str] = set(held_ep.keys())
                for pk in running:
                    aids = adv_by_pkg.get(pk)
                    if aids:
                        check_aids.update(aids)
                for aid in check_aids:
                    adv = advisories[aid]
                    pk = (adv.ecosystem, adv.package)
                    v_str = running.get(pk)
                    cov = adv.covering_at(m_day, m_seq)
                    is_exposed = (
                        v_str is not None
                        and cov is not None
                        and version_in_ranges(version_order(adv.ecosystem, v_str), cov[0])
                    )
                    cur_ep = held_ep.get(aid)
                    if is_exposed:
                        if cur_ep is None:
                            ep = ExposureEpisode(
                                deployment_id=did,
                                advisory_id=aid,
                                ecosystem=adv.ecosystem,
                                package=adv.package,
                                opened_day=m_day,
                                closed_day=None,
                            )
                            dep_hist.setdefault(aid, []).append(ep)
                            held_ep[aid] = ep
                    elif cur_ep is not None:
                        del held_ep[aid]
                        if cur_ep.opened_day == m_day:
                            eps = dep_hist[aid]
                            eps.pop()
                            if not eps:
                                del dep_hist[aid]
                        else:
                            cur_ep.closed_day = m_day
            else:
                aid = payload
                if not running and aid not in held_ep:
                    continue
                adv = advisories[aid]
                pk = (adv.ecosystem, adv.package)
                v_str = running.get(pk)
                cov = adv.covering_at(m_day, m_seq)
                is_exposed = (
                    v_str is not None
                    and cov is not None
                    and version_in_ranges(version_order(adv.ecosystem, v_str), cov[0])
                )
                cur_ep = held_ep.get(aid)
                if is_exposed:
                    if cur_ep is None:
                        ep = ExposureEpisode(
                            deployment_id=did,
                            advisory_id=aid,
                            ecosystem=adv.ecosystem,
                            package=adv.package,
                            opened_day=m_day,
                            closed_day=None,
                        )
                        dep_hist.setdefault(aid, []).append(ep)
                        held_ep[aid] = ep
                elif cur_ep is not None:
                    del held_ep[aid]
                    if cur_ep.opened_day == m_day:
                        eps = dep_hist[aid]
                        eps.pop()
                        if not eps:
                            del dep_hist[aid]
                    else:
                        cur_ep.closed_day = m_day

        live_exposures: dict[str, Exposure] = {}
        for aid, ep in held_ep.items():
            v_str = running[(ep.ecosystem, ep.package)]
            live_exposures[aid] = Exposure(
                deployment_id=did,
                advisory_id=aid,
                ecosystem=ep.ecosystem,
                package=ep.package,
                version=v_str,
                opened_day=ep.opened_day,
            )
        return dep_hist, live_exposures

    def rebuild_deployment(self, did: str) -> None:
        dep_hist, live_exps = self._compute_deployment_episodes(did)
        self.exposure_history[did] = dep_hist
        self.exposures[did] = live_exps

    def _get_known_overrides(
        self,
        as_of: int,
        cutoff_seq: int,
        dep_ids: list[str] | None = None,
    ) -> dict[str, tuple[dict[str, list[ExposureEpisode]], dict[PkgKey, str]]]:
        """Return cached rebuilt (dep_hist, running_pkgs) ONLY for deployments affected by late scans > cutoff."""
        ckey = (self.accept_seq, as_of, cutoff_seq)
        cached = self._known_cache.get(ckey)
        if cached is None:
            if len(self._known_cache) >= KNOWN_CACHE_MAX:
                self._known_cache.clear()
            cached = {}
            self._known_cache[ckey] = cached

        scan_ids = self.sorted_deployment_ids if dep_ids is None else dep_ids
        for did in scan_ids:
            if did in cached:
                continue
            dep = self.deployments[did]
            if dep.needs_known_rebuild(as_of, cutoff_seq):
                dep_hist, _ = self._compute_deployment_episodes(
                    did, max_day=as_of, max_seq=cutoff_seq
                )
                pkgs, _ = dep.scan_at(as_of, max_seq=cutoff_seq)
                cached[did] = (dep_hist, pkgs)
        return cached

    # ---- Atomic WAL event application ------------------------------------------------

    def apply_event(self, event: dict[str, Any]) -> None:
        """Apply a validated WAL event atomically to in-memory state."""
        op = event["op"]
        data = event.get("data")

        if op == "idem_only":
            pass
        elif op == "release":
            eco = data.get("ecosystem", "plain")
            pkg = data["package"]
            ver = data["version"]
            day = data["day"]
            raw_reqs = data.get("requires", ())
            reqs = tuple(
                Requirement(
                    package=r["package"],
                    range=CompiledRange.from_dict(r["range"], eco),
                )
                for r in raw_reqs
            )
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            pkg_rels = self.releases.setdefault(pkg_key, {})
            pkg_rels[ver_key] = ReleaseRecord(
                version_str=ver,
                day=day,
                yanked_day=None,
                requires=reqs,
            )
            bisect.insort(self.sorted_releases.setdefault(pkg_key, []), (ver_key, ver))
            self._advance_seq(day)

        elif op == "yank":
            eco = data.get("ecosystem", "plain")
            pkg = data["package"]
            ver = data["version"]
            day = data["day"]
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            self.releases[pkg_key][ver_key].yanked_day = day
            self._advance_seq(day)

        elif op == "freeze":
            did = data["deployment_id"]
            f_from = data["from"]
            f_until = data["until"]
            day = data["day"]
            self.freezes.setdefault(did, []).append((f_from, f_until, day))
            self._advance_seq(day)

        elif op == "advisory":
            eco = data.get("ecosystem", "plain")
            pkg = data["package"]
            day = data["day"]
            seq = self._advance_seq(day)
            pkg_key = (eco, pkg)
            ranges = [CompiledRange.from_dict(r, eco) for r in data["ranges"]]
            sev = data["severity"]
            adv = Advisory(
                advisory_id=data["advisory_id"],
                ecosystem=eco,
                package=pkg,
                ranges=ranges,
                severity=sev,
                likelihood=data["likelihood"],
                published_day=day,
                exploited_day=None,
                amended_day=None,
                withdrawn_day=None,
                withdrawn_seq=None,
                exploited_recorded_seq=None,
                revisions=[(day, seq, ranges, sev)],
                rev_days=[day],
            )
            self.advisories[adv.advisory_id] = adv
            self.advisories_by_package.setdefault(pkg_key, []).append(adv.advisory_id)
            for did, dep in self.deployments.items():
                running = dep.packages.get(pkg_key)
                if running is not None:
                    v_key = version_order(eco, running)
                    if version_in_ranges(v_key, adv.ranges):
                        self.exposures[did][adv.advisory_id] = Exposure(
                            deployment_id=did,
                            advisory_id=adv.advisory_id,
                            ecosystem=eco,
                            package=pkg,
                            version=running,
                            opened_day=day,
                        )
                        self.exposure_history[did].setdefault(adv.advisory_id, []).append(
                            ExposureEpisode(
                                deployment_id=did,
                                advisory_id=adv.advisory_id,
                                ecosystem=eco,
                                package=pkg,
                                opened_day=day,
                                closed_day=None,
                            )
                        )

        elif op == "amendment":
            aid = data["advisory_id"]
            day = data["day"]
            seq = self._advance_seq(day)
            adv = self.advisories[aid]
            new_ranges = (
                [CompiledRange.from_dict(r, adv.ecosystem) for r in data["ranges"]]
                if "ranges" in data
                else adv.ranges
            )
            new_sev = data["severity"] if "severity" in data else adv.severity
            adv.add_revision(day, seq, new_ranges, new_sev)
            pkg_key = (adv.ecosystem, adv.package)
            for did, dep in self.deployments.items():
                running = dep.packages.get(pkg_key)
                is_exposed = running is not None and version_in_ranges(
                    version_order(adv.ecosystem, running), adv.ranges
                )
                held = self.exposures[did]
                cur = held.get(aid)
                if is_exposed:
                    if cur is None:
                        held[aid] = Exposure(
                            deployment_id=did,
                            advisory_id=aid,
                            ecosystem=adv.ecosystem,
                            package=adv.package,
                            version=running,
                            opened_day=day,
                        )
                        self.exposure_history[did].setdefault(aid, []).append(
                            ExposureEpisode(
                                deployment_id=did,
                                advisory_id=aid,
                                ecosystem=adv.ecosystem,
                                package=adv.package,
                                opened_day=day,
                                closed_day=None,
                            )
                        )
                elif cur is not None:
                    del held[aid]
                    dep_hist = self.exposure_history[did]
                    eps = dep_hist[aid]
                    active = eps[-1]
                    if active.opened_day == day:
                        eps.pop()
                        if not eps:
                            del dep_hist[aid]
                    else:
                        active.closed_day = day

        elif op == "withdrawal":
            aid = data["advisory_id"]
            day = data["day"]
            seq = self._advance_seq(day)
            adv = self.advisories[aid]
            adv.withdrawn_day = day
            adv.withdrawn_seq = seq
            for did in self.deployments:
                held = self.exposures[did]
                if aid in held:
                    del held[aid]
                    dep_hist = self.exposure_history[did]
                    eps = dep_hist[aid]
                    active = eps[-1]
                    if active.opened_day == day:
                        eps.pop()
                        if not eps:
                            del dep_hist[aid]
                    else:
                        active.closed_day = day

        elif op == "exploited":
            adv = self.advisories[data["advisory_id"]]
            day = data["day"]
            since = data.get("since")
            seq = self._advance_seq(day)
            adv.exploited_day = since if since is not None else day
            adv.exploited_recorded_seq = seq

        elif op == "scan":
            did = data["deployment_id"]
            day = data["day"]
            is_late = day < self.highest_accepted_day
            seq = self._advance_seq(day)
            dep = self.deployments[did]
            new_pkgs: dict[PkgKey, str] = {
                (item.get("ecosystem", "plain"), item["package"]): item["version"]
                for item in data["packages"]
            }
            dep.insert_scan(day, seq, new_pkgs)
            if is_late:
                dep.max_late_scan_seq = seq
                self.rebuild_deployment(did)
            else:
                self._reconcile_deployment_exposures(did, day)

        elif op == "change":
            did = data["deployment_id"]
            day = data["day"]
            self._advance_seq(day)
            dep = self.deployments[did]
            if "criticality" in data:
                dep.criticality = data["criticality"]
            if "windows" in data:
                dep.set_windows(data["windows"])
            dep.record_settings(day, dep.criticality, dep.windows)

        elif op == "acceptance":
            did = data["deployment_id"]
            aid = data["advisory_id"]
            day = data["day"]
            until = data["until"]
            seq = self._advance_seq(day)
            self.acceptances.setdefault((did, aid), []).append((day, until, seq))

        elif op == "token":
            day = data["day"]
            new_tok = data["token"]
            self._advance_seq(day)
            if "role" in data:
                caller = Caller("role", data["role"])
            else:
                caller = Caller("team", data["team_id"])
            old_tok = self.caller_tokens.get(caller.key)
            if old_tok is not None:
                self.tokens.pop(old_tok, None)
            self.tokens[new_tok] = caller
            self.caller_tokens[caller.key] = new_tok
            self.seen_tokens.add(new_tok)

        elif op == "plan":
            day = data["day"]
            self._advance_seq(day)
            upgrades = [
                {
                    "deployment_id": u["deployment_id"],
                    "ecosystem": u.get("ecosystem", "plain"),
                    "package": u["package"],
                    "version": u["version"],
                }
                for u in data["upgrades"]
            ]
            self.plans[day] = {
                "day": day,
                "slots": data["slots"],
                "upgrades": upgrades,
            }

        else:
            raise ValueError(f"unknown WAL op: {op!r}")

        if "idem" in event and event["idem"] is not None:
            self._record_idem(event["idem"])

    def _reconcile_deployment_exposures(self, deployment_id: str, day: int) -> None:
        """Incremental update of open exposures & episodes for one deployment on a non-late scan."""
        dep = self.deployments[deployment_id]
        held = self.exposures[deployment_id]
        dep_hist = self.exposure_history[deployment_id]

        holding: dict[str, tuple[str, str, str]] = {}
        for pkg_key, running in dep.packages.items():
            adv_ids = self.advisories_by_package.get(pkg_key)
            if not adv_ids:
                continue
            eco, pkg = pkg_key
            ver_key = version_order(eco, running)
            for adv_id in adv_ids:
                adv = self.advisories[adv_id]
                if adv.withdrawn_day is not None:
                    continue
                if version_in_ranges(ver_key, adv.ranges):
                    holding[adv_id] = (eco, pkg, running)

        # Close exposures that no longer hold
        for adv_id in [a for a in held if a not in holding]:
            del held[adv_id]
            eps = dep_hist[adv_id]
            active = eps[-1]
            if active.opened_day == day:
                eps.pop()
                if not eps:
                    del dep_hist[adv_id]
            else:
                active.closed_day = day

        # Update existing or open new exposures
        for adv_id, (eco, pkg, running) in holding.items():
            existing = held.get(adv_id)
            if existing is not None:
                existing.version = running
            else:
                held[adv_id] = Exposure(
                    deployment_id=deployment_id,
                    advisory_id=adv_id,
                    ecosystem=eco,
                    package=pkg,
                    version=running,
                    opened_day=day,
                )
                dep_hist.setdefault(adv_id, []).append(
                    ExposureEpisode(
                        deployment_id=deployment_id,
                        advisory_id=adv_id,
                        ecosystem=eco,
                        package=pkg,
                        opened_day=day,
                        closed_day=None,
                    )
                )

    # ---- Query helpers ---------------------------------------------------------------

    def list_exposures(
        self,
        caller: Caller,
        deployment_id: str | None,
        ecosystem: str | None,
        limit: int,
        after: tuple[str, str] | None,
        as_of: int | None = None,
        known: int | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        if deployment_id is not None:
            dep_ids = [deployment_id]
        elif caller.kind == "team":
            dep_ids = self.team_deployments.get(caller.id, [])
        else:
            dep_ids = self.sorted_deployment_ids

        results: list[dict[str, Any]] = []
        has_more = False
        after_d = after[0] if after is not None else None
        after_a = after[1] if after is not None else None

        cutoff_seq: int | None = None
        if known is not None and known < self.highest_accepted_day:
            cutoff_seq = self.cutoff_seq_for_known(known)

        if (as_of is None or as_of == self.highest_accepted_day) and cutoff_seq is None:
            day = self.highest_accepted_day
            for did in dep_ids:
                if after_d is not None and did < after_d:
                    continue
                held = self.exposures.get(did)
                if not held:
                    continue
                via_map: dict[PkgKey, list[str]] | None = None
                for adv_id in sorted(held.keys()):
                    if after_d is not None and did == after_d and adv_id <= after_a:
                        continue
                    exp = held[adv_id]
                    if ecosystem is not None and exp.ecosystem != ecosystem:
                        continue
                    if len(results) == limit:
                        has_more = True
                        return results, has_more
                    if via_map is None:
                        via_map = compute_via(self.deployments[did].packages, self.releases)
                    adv = self.advisories[adv_id]
                    due = compute_fix_by(exp.opened_day, adv.severity)
                    acc_until = self.accepted_until(did, adv_id, day)
                    results.append(
                        {
                            "deployment_id": exp.deployment_id,
                            "advisory_id": exp.advisory_id,
                            "ecosystem": exp.ecosystem,
                            "package": exp.package,
                            "version": exp.version,
                            "via": via_map.get((exp.ecosystem, exp.package), []),
                            "opened_day": exp.opened_day,
                            "fix_by": due,
                            "exploited": adv.is_exploited_on(day),
                            "overdue": (day > due) and (acc_until is None),
                            "accepted_until": acc_until,
                        }
                    )
            return results, has_more

        # Historical read path (as_of < highest_accepted_day, with optional known cutoff)
        day = self.highest_accepted_day if as_of is None else as_of
        overrides = (
            self._get_known_overrides(day, cutoff_seq, dep_ids)
            if cutoff_seq is not None
            else {}
        )

        for did in dep_ids:
            if after_d is not None and did < after_d:
                continue
            ov = overrides.get(did)
            if ov is not None:
                dep_hist, pkgs_at_d = ov
            else:
                dep_hist = self.exposure_history.get(did)
                pkgs_at_d = None
            if not dep_hist:
                continue
            via_map = None
            for adv_id in sorted(dep_hist.keys()):
                if after_d is not None and did == after_d and adv_id <= after_a:
                    continue
                matched_ep: ExposureEpisode | None = None
                for ep in dep_hist[adv_id]:
                    if ep.is_open_at(day):
                        matched_ep = ep
                        break
                if matched_ep is None:
                    continue
                if ecosystem is not None and matched_ep.ecosystem != ecosystem:
                    continue
                if len(results) == limit:
                    has_more = True
                    return results, has_more
                if pkgs_at_d is None:
                    pkgs_at_d, _ = self.deployments[did].scan_at(day, max_seq=cutoff_seq)
                if via_map is None:
                    via_map = compute_via(pkgs_at_d, self.releases)
                adv = self.advisories[adv_id]
                pk = (matched_ep.ecosystem, matched_ep.package)
                due = compute_fix_by(matched_ep.opened_day, adv.severity_on(day, cutoff_seq))
                acc_until = self.accepted_until(did, adv_id, day, cutoff_seq)
                results.append(
                    {
                        "deployment_id": matched_ep.deployment_id,
                        "advisory_id": matched_ep.advisory_id,
                        "ecosystem": matched_ep.ecosystem,
                        "package": matched_ep.package,
                        "version": pkgs_at_d[pk],
                        "via": via_map.get(pk, []),
                        "opened_day": matched_ep.opened_day,
                        "fix_by": due,
                        "exploited": adv.is_exploited_on(day, cutoff_seq),
                        "overdue": (day > due) and (acc_until is None),
                        "accepted_until": acc_until,
                    }
                )
        return results, has_more

    def summary(
        self,
        as_of: int | None = None,
        known: int | None = None,
    ) -> dict[str, int]:
        cutoff_seq: int | None = None
        if known is not None and known < self.highest_accepted_day:
            cutoff_seq = self.cutoff_seq_for_known(known)

        if (as_of is None or as_of == self.highest_accepted_day) and cutoff_seq is None:
            day = self.highest_accepted_day
            open_count = 0
            overdue_count = 0
            exploited_open = 0
            total_risk = 0

            for did, held in self.exposures.items():
                if not held:
                    continue
                crit = self.deployments[did].criticality
                for adv_id, exp in held.items():
                    adv = self.advisories[adv_id]
                    due = compute_fix_by(exp.opened_day, adv.severity)
                    acc_until = self.accepted_until(did, adv_id, day)
                    is_exp = adv.is_exploited_on(day)
                    open_count += 1
                    if is_exp:
                        exploited_open += 1
                    if acc_until is None:
                        if day > due:
                            overdue_count += 1
                        eff_exp = adv.exploited_day if is_exp else None
                        total_risk += exposure_weight(crit, adv.severity, eff_exp, due, day)

            return {
                "day": day,
                "open_exposures": open_count,
                "overdue": overdue_count,
                "exploited_open": exploited_open,
                "risk": total_risk,
            }

        day = self.highest_accepted_day if as_of is None else as_of
        overrides = (
            self._get_known_overrides(day, cutoff_seq) if cutoff_seq is not None else {}
        )
        open_count = 0
        overdue_count = 0
        exploited_open = 0
        total_risk = 0

        for did in self.sorted_deployment_ids:
            ov = overrides.get(did)
            dep_hist = ov[0] if ov is not None else self.exposure_history.get(did)
            if not dep_hist:
                continue
            crit = self.deployments[did].criticality_at(day)
            for adv_id, eps in dep_hist.items():
                matched_ep: ExposureEpisode | None = None
                for ep in eps:
                    if ep.is_open_at(day):
                        matched_ep = ep
                        break
                if matched_ep is None:
                    continue
                adv = self.advisories[adv_id]
                sev = adv.severity_on(day, cutoff_seq)
                due = compute_fix_by(matched_ep.opened_day, sev)
                acc_until = self.accepted_until(did, adv_id, day, cutoff_seq)
                is_exp = adv.is_exploited_on(day, cutoff_seq)
                open_count += 1
                if is_exp:
                    exploited_open += 1
                if acc_until is None:
                    if day > due:
                        overdue_count += 1
                    eff_exp = adv.exploited_day if is_exp else None
                    total_risk += exposure_weight(crit, sev, eff_exp, due, day)

        return {
            "day": day,
            "open_exposures": open_count,
            "overdue": overdue_count,
            "exploited_open": exploited_open,
            "risk": total_risk,
        }

    # ---- Snapshot export / import (Stage 1, 2, 3, 4) ---------------------------------

    def _capture_baseline_import(self) -> None:
        """Capture immutable baseline at (scan_floor_day, seq=0) after a v1/v2/v3 import."""
        base: dict[str, dict[str, Any]] = {}
        for did in self.sorted_deployment_ids:
            dep = self.deployments[did]
            eps_copy: dict[str, list[ExposureEpisode]] = {}
            for aid, eps in self.exposure_history[did].items():
                eps_copy[aid] = [
                    ExposureEpisode(
                        deployment_id=ep.deployment_id,
                        advisory_id=ep.advisory_id,
                        ecosystem=ep.ecosystem,
                        package=ep.package,
                        opened_day=ep.opened_day,
                        closed_day=ep.closed_day,
                    )
                    for ep in eps
                ]
            base[did] = {
                "packages": dict(dep.packages),
                "episodes": eps_copy,
            }
        self.baseline_import = base

    def to_snapshot_dict(self) -> dict[str, Any]:
        deployments_list: list[dict[str, Any]] = []
        for did in self.sorted_deployment_ids:
            dep = self.deployments[did]
            d_dict = dep.to_api_dict()
            d_dict["settings_history"] = [
                {"day": d, "criticality": c, "windows": list(w)}
                for d, (c, w) in zip(dep.settings_days, dep.settings_vals)
            ]
            d_dict["scan_events"] = [
                {
                    "day": d,
                    "seq": s,
                    "packages": [
                        {"ecosystem": eco, "package": pkg, "version": pkgs[(eco, pkg)]}
                        for eco, pkg in sorted(pkgs)
                    ],
                }
                for d, s, pkgs in dep.scan_events
            ]
            d_dict["max_late_scan_seq"] = dep.max_late_scan_seq
            deployments_list.append(d_dict)

        releases_list: list[dict[str, Any]] = []
        yanks_list: list[dict[str, Any]] = []
        for pkg_key in sorted(self.releases.keys()):
            eco, pkg = pkg_key
            pkg_rels = self.releases[pkg_key]
            for ver_key, _ in self.sorted_releases.get(pkg_key, ()):
                rec = pkg_rels[ver_key]
                releases_list.append(
                    {
                        "ecosystem": eco,
                        "package": pkg,
                        "version": rec.version_str,
                        "day": rec.day,
                        "requires": [req.to_dict() for req in rec.requires],
                    }
                )
                if rec.yanked_day is not None:
                    yanks_list.append(
                        {
                            "ecosystem": eco,
                            "package": pkg,
                            "version": rec.version_str,
                            "day": rec.yanked_day,
                        }
                    )

        freezes_list: list[dict[str, Any]] = []
        for did in sorted(self.freezes.keys()):
            for f_from, f_until, day in sorted(self.freezes[did]):
                freezes_list.append(
                    {
                        "deployment_id": did,
                        "from": f_from,
                        "until": f_until,
                        "day": day,
                    }
                )

        advisories_list: list[dict[str, Any]] = []
        for aid in sorted(self.advisories.keys()):
            adv = self.advisories[aid]
            a_dict = adv.to_api_dict()
            a_dict["exploited_recorded_seq"] = adv.exploited_recorded_seq
            a_dict["withdrawn_seq"] = adv.withdrawn_seq
            a_dict["revisions"] = [
                {
                    "day": r_day,
                    "seq": r_seq,
                    "ranges": [r.to_dict() for r in r_ranges],
                    "severity": r_sev,
                }
                for r_day, r_seq, r_ranges, r_sev in adv.revisions
            ]
            advisories_list.append(a_dict)

        acceptances_list: list[dict[str, Any]] = []
        for did, aid in sorted(self.acceptances.keys()):
            for f_day, u_day, seq in self.acceptances[(did, aid)]:
                acceptances_list.append(
                    {
                        "deployment_id": did,
                        "advisory_id": aid,
                        "from": f_day,
                        "until": u_day,
                        "seq": seq,
                    }
                )

        plans_list = [self.plans[d] for d in sorted(self.plans.keys())]

        idem_out: dict[str, dict[str, Any]] = {}
        for caller_key in sorted(self.idempotency.keys()):
            bucket = self.idempotency[caller_key]
            idem_out[caller_key] = {k: bucket[k].to_dict() for k in sorted(bucket.keys())}

        baseline_out: Any = None
        if self.baseline_import is not None:
            b_deps: list[dict[str, Any]] = []
            for did in sorted(self.baseline_import.keys()):
                b_entry = self.baseline_import[did]
                b_pkgs = [
                    {"ecosystem": eco, "package": pkg, "version": b_entry["packages"][(eco, pkg)]}
                    for eco, pkg in sorted(b_entry["packages"])
                ]
                b_eps = []
                for aid in sorted(b_entry["episodes"].keys()):
                    for ep in b_entry["episodes"][aid]:
                        b_eps.append(
                            {
                                "advisory_id": ep.advisory_id,
                                "ecosystem": ep.ecosystem,
                                "package": ep.package,
                                "opened_day": ep.opened_day,
                                "closed_day": ep.closed_day,
                            }
                        )
                b_deps.append(
                    {
                        "deployment_id": did,
                        "packages": b_pkgs,
                        "episodes": b_eps,
                    }
                )
            baseline_out = {"deployments": b_deps}

        return {
            "highest_accepted_day": self.highest_accepted_day,
            "history_floor_day": self.history_floor_day,
            "known_floor_day": self.known_floor_day,
            "scan_floor_day": self.scan_floor_day,
            "accept_seq": self.accept_seq,
            "day_jump_cutoffs": [
                {"day": d, "prev_seq": ps}
                for d, ps in zip(self.jump_days, self.jump_prev_seqs)
            ],
            "teams": sorted(self.teams),
            "caller_tokens": {k: self.caller_tokens[k] for k in sorted(self.caller_tokens)},
            "seen_tokens": sorted(self.seen_tokens),
            "deployments": deployments_list,
            "releases": releases_list,
            "yanks": yanks_list,
            "freezes": freezes_list,
            "advisories": advisories_list,
            "acceptances": acceptances_list,
            "plans": plans_list,
            "idempotency": idem_out,
            "baseline_import": baseline_out,
        }

    @classmethod
    def _seed_history_from_live(cls, st: ExposureState) -> None:
        """Seed Stage 4 history structures after importing a pre-Stage-3 (v1/v2) export."""
        floor = st.highest_accepted_day
        st.history_floor_day = floor
        st.known_floor_day = floor
        st.scan_floor_day = floor
        st.accept_seq = 0
        for did, dep in st.deployments.items():
            dep.settings_days = [floor]
            dep.settings_vals = [(dep.criticality, tuple(dep.windows))]
            if dep.last_scan_day is not None:
                dep.scan_days = [dep.last_scan_day]
                dep.scan_events = [(dep.last_scan_day, 0, dep.packages)]
                dep.seen_packages = set(dep.packages.keys())
            else:
                dep.scan_days = []
                dep.scan_events = []
                dep.seen_packages = set()
            dep_hist: dict[str, list[ExposureEpisode]] = {}
            for aid, exp in st.exposures[did].items():
                dep_hist[aid] = [
                    ExposureEpisode(
                        deployment_id=did,
                        advisory_id=aid,
                        ecosystem=exp.ecosystem,
                        package=exp.package,
                        opened_day=exp.opened_day,
                        closed_day=None,
                    )
                ]
            st.exposure_history[did] = dep_hist
        st._capture_baseline_import()

    @classmethod
    def _load_common_header(cls, obj: dict[str, Any]) -> ExposureState:
        st = cls()
        st.highest_accepted_day = require_int(
            obj["highest_accepted_day"], "highest_accepted_day", min_val=0
        )

        # Teams
        raw_teams = require_list(obj["teams"], "teams")
        for t in raw_teams:
            tid = require_id(t, "team_id")
            if tid in st.teams:
                raise ApiError(422, "validation_failed", f"duplicate team in snapshot: {tid!r}")
            st.teams.add(tid)
            st.team_deployments[tid] = []

        # Seen tokens
        raw_seen = require_list(obj["seen_tokens"], "seen_tokens")
        for tok in raw_seen:
            t_str = require_str(tok, "seen_token", min_len=1)
            if t_str in st.seen_tokens:
                raise ApiError(422, "validation_failed", "duplicate entry in seen_tokens")
            st.seen_tokens.add(t_str)

        # Caller tokens
        raw_ct = require_dict(obj["caller_tokens"], "caller_tokens")
        for ckey, tok in raw_ct.items():
            ck = require_str(ckey, "caller_key", min_len=1)
            t_str = require_str(tok, "token", min_len=1)
            if t_str in st.tokens:
                raise ApiError(422, "validation_failed", "duplicate active token in snapshot")
            if t_str not in st.seen_tokens:
                raise ApiError(422, "validation_failed", "active token missing from seen_tokens")
            if ck in ("role:feed", "role:scanner", "role:ops"):
                caller = Caller("role", ck.split(":", 1)[1])
            elif ck.startswith("team:"):
                tid = ck.split(":", 1)[1]
                if tid not in st.teams:
                    raise ApiError(
                        422, "validation_failed", f"caller_tokens unknown team {tid!r}"
                    )
                caller = Caller("team", tid)
            else:
                raise ApiError(422, "validation_failed", f"invalid caller_key {ck!r}")
            st.tokens[t_str] = caller
            st.caller_tokens[ck] = t_str

        if st.caller_tokens or st.teams or raw_seen:
            for req_role in ("role:feed", "role:scanner", "role:ops"):
                if req_role not in st.caller_tokens:
                    raise ApiError(
                        422, "validation_failed", f"missing {req_role} in snapshot"
                    )
            for tid in st.teams:
                if f"team:{tid}" not in st.caller_tokens:
                    raise ApiError(
                        422, "validation_failed", f"missing token for team {tid!r}"
                    )

        return st

    @classmethod
    def _load_idempotency(cls, st: ExposureState, raw_idem_obj: Any) -> None:
        raw_idem = require_dict(raw_idem_obj, "idempotency")
        for ckey, bucket_raw in raw_idem.items():
            ck = require_str(ckey, "caller_key", min_len=1)
            bucket = require_dict(bucket_raw, "idempotency bucket")
            out_bucket: dict[str, IdemRecord] = {}
            for k, rec_raw in bucket.items():
                key = validate_idempotency_key(k)
                rec = require_dict(rec_raw, "idempotency record")
                require_exact_keys(
                    rec,
                    {"method", "path", "body_canonical", "status", "response"},
                    context="idempotency record",
                )
                out_bucket[key] = IdemRecord(
                    method=require_str(rec["method"], "method", min_len=1),
                    path=require_str(rec["path"], "path", min_len=1),
                    body_canonical=require_str(
                        rec["body_canonical"], "body_canonical", min_len=1
                    ),
                    status=require_int(rec["status"], "status", min_val=100, max_val=599),
                    response=require_dict(rec["response"], "response"),
                )
            st.idempotency[ck] = out_bucket

    @classmethod
    def from_snapshot_dict_v1(cls, raw: Any) -> ExposureState:
        """Strictly validate a Stage 1 snapshot state dict and migrate it to Stage 4."""
        obj = require_dict(raw, "state")
        require_exact_keys(
            obj,
            {
                "highest_accepted_day",
                "teams",
                "caller_tokens",
                "seen_tokens",
                "deployments",
                "releases",
                "advisories",
                "exposures",
                "plans",
                "idempotency",
            },
            context="state",
        )
        st = cls._load_common_header(obj)

        for item in require_list(obj["releases"], "releases"):
            r = require_dict(item, "release")
            require_exact_keys(r, {"package", "version", "day"}, context="release")
            pkg = require_package(r["package"], "package")
            ver = require_version(r["version"], "plain", "version")
            day = require_int(r["day"], "day", min_val=0)
            pkg_key = ("plain", pkg)
            ver_key = version_order("plain", ver)
            pkg_rels = st.releases.setdefault(pkg_key, {})
            if ver_key in pkg_rels:
                raise ApiError(422, "validation_failed", f"duplicate release plain/{pkg} {ver}")
            pkg_rels[ver_key] = ReleaseRecord(version_str=ver, day=day, yanked_day=None)
            bisect.insort(st.sorted_releases.setdefault(pkg_key, []), (ver_key, ver))

        for item in require_list(obj["deployments"], "deployments"):
            d = require_dict(item, "deployment")
            require_exact_keys(
                d,
                {
                    "deployment_id",
                    "team_id",
                    "criticality",
                    "windows",
                    "packages",
                    "last_scan_day",
                },
                context="deployment",
            )
            did = require_id(d["deployment_id"], "deployment_id")
            if did in st.deployments:
                raise ApiError(422, "validation_failed", f"duplicate deployment {did!r}")
            tid = require_id(d["team_id"], "team_id")
            if tid not in st.teams:
                raise ApiError(422, "validation_failed", f"unknown team {tid!r} on deployment")
            crit = require_int(d["criticality"], "criticality", min_val=1, max_val=5)
            wins = validate_windows(d["windows"], "windows")
            lsd = d["last_scan_day"]
            if lsd is not None:
                lsd = require_int(lsd, "last_scan_day", min_val=0)
            pkgs_map: dict[PkgKey, str] = {}
            for p_item in require_list(d["packages"], "packages"):
                po = require_dict(p_item, "package entry")
                require_exact_keys(po, {"package", "version"}, context="package entry")
                pkg = require_package(po["package"], "package")
                ver = require_version(po["version"], "plain", "version")
                pkg_key = ("plain", pkg)
                if pkg_key in pkgs_map:
                    raise ApiError(
                        422, "validation_failed", f"duplicate package {pkg!r} on {did!r}"
                    )
                if version_order("plain", ver) not in st.releases.get(pkg_key, ()):
                    raise ApiError(
                        422,
                        "validation_failed",
                        f"deployment {did!r} runs unreleased plain/{pkg} {ver}",
                    )
                pkgs_map[pkg_key] = ver
            dep = Deployment(
                deployment_id=did,
                team_id=tid,
                criticality=crit,
                windows=wins,
                packages=pkgs_map,
                last_scan_day=lsd,
            )
            st.deployments[did] = dep
            st.exposures[did] = {}
            st.team_deployments[tid].append(did)

        st.sorted_deployment_ids = sorted(st.deployments.keys())
        for tid in st.team_deployments:
            st.team_deployments[tid].sort()

        for item in require_list(obj["advisories"], "advisories"):
            a = require_dict(item, "advisory")
            require_exact_keys(
                a,
                {
                    "advisory_id",
                    "package",
                    "ranges",
                    "severity",
                    "likelihood",
                    "published_day",
                    "exploited_day",
                },
                context="advisory",
            )
            aid = require_id(a["advisory_id"], "advisory_id")
            if aid in st.advisories:
                raise ApiError(422, "validation_failed", f"duplicate advisory {aid!r}")
            pkg = require_package(a["package"], "package")
            raw_ranges = require_list(a["ranges"], "ranges", min_len=1, max_len=10)
            ranges = [CompiledRange.from_dict(validate_range(r, "plain"), "plain") for r in raw_ranges]
            sev = require_int(a["severity"], "severity", min_val=0, max_val=100)
            lik = require_int(a["likelihood"], "likelihood", min_val=0, max_val=1000)
            pday = require_int(a["published_day"], "published_day", min_val=0)
            eday = a["exploited_day"]
            if eday is not None:
                eday = require_int(eday, "exploited_day", min_val=0)
            adv = Advisory(
                advisory_id=aid,
                ecosystem="plain",
                package=pkg,
                ranges=ranges,
                severity=sev,
                likelihood=lik,
                published_day=pday,
                exploited_day=eday,
                exploited_recorded_seq=0 if eday is not None else None,
            )
            st.advisories[aid] = adv
            st.advisories_by_package.setdefault(("plain", pkg), []).append(aid)

        for item in require_list(obj["exposures"], "exposures"):
            e = require_dict(item, "exposure")
            require_exact_keys(
                e,
                {"deployment_id", "advisory_id", "package", "version", "opened_day", "fix_by"},
                context="exposure",
            )
            did = require_id(e["deployment_id"], "deployment_id")
            aid = require_id(e["advisory_id"], "advisory_id")
            pkg = require_package(e["package"], "package")
            ver = require_version(e["version"], "plain", "version")
            oday = require_int(e["opened_day"], "opened_day", min_val=0)
            require_int(e["fix_by"], "fix_by", min_val=0)
            if did not in st.deployments:
                raise ApiError(422, "validation_failed", f"exposure unknown deployment {did!r}")
            if aid not in st.advisories:
                raise ApiError(422, "validation_failed", f"exposure unknown advisory {aid!r}")
            if aid in st.exposures[did]:
                raise ApiError(422, "validation_failed", f"duplicate exposure {did}/{aid}")
            st.exposures[did][aid] = Exposure(
                deployment_id=did,
                advisory_id=aid,
                ecosystem="plain",
                package=pkg,
                version=ver,
                opened_day=oday,
            )

        for item in require_list(obj["plans"], "plans"):
            p = require_dict(item, "plan")
            require_exact_keys(p, {"day", "slots", "upgrades"}, context="plan")
            day = require_int(p["day"], "day", min_val=0)
            slots = require_int(p["slots"], "slots", min_val=0, max_val=1000)
            if day in st.plans:
                raise ApiError(422, "validation_failed", f"duplicate plan for day {day}")
            upgrades: list[dict[str, str]] = []
            for u in require_list(p["upgrades"], "upgrades"):
                uo = require_dict(u, "upgrade")
                require_exact_keys(
                    uo, {"deployment_id", "package", "version"}, context="upgrade"
                )
                upgrades.append(
                    {
                        "deployment_id": require_id(uo["deployment_id"], "deployment_id"),
                        "ecosystem": "plain",
                        "package": require_package(uo["package"], "package"),
                        "version": require_version(uo["version"], "plain", "version"),
                    }
                )
            st.plans[day] = {"day": day, "slots": slots, "upgrades": upgrades}

        cls._load_idempotency(st, obj["idempotency"])
        cls._seed_history_from_live(st)
        return st

    @classmethod
    def from_snapshot_dict_v2(cls, raw: Any) -> ExposureState:
        """Strictly validate a Stage 2 snapshot state dict and migrate it to Stage 4."""
        obj = require_dict(raw, "state")
        require_exact_keys(
            obj,
            {
                "highest_accepted_day",
                "teams",
                "caller_tokens",
                "seen_tokens",
                "deployments",
                "releases",
                "yanks",
                "freezes",
                "advisories",
                "exposures",
                "plans",
                "idempotency",
            },
            context="state",
        )
        st = cls._load_common_header(obj)

        for item in require_list(obj["releases"], "releases"):
            r = require_dict(item, "release")
            require_exact_keys(
                r, {"ecosystem", "package", "version", "day"}, context="release"
            )
            eco = require_ecosystem(r["ecosystem"], "ecosystem")
            pkg = require_package(r["package"], "package")
            ver = require_version(r["version"], eco, "version")
            day = require_int(r["day"], "day", min_val=0)
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            pkg_rels = st.releases.setdefault(pkg_key, {})
            if ver_key in pkg_rels:
                raise ApiError(422, "validation_failed", f"duplicate release {eco}/{pkg} {ver}")
            pkg_rels[ver_key] = ReleaseRecord(version_str=ver, day=day, yanked_day=None)
            bisect.insort(st.sorted_releases.setdefault(pkg_key, []), (ver_key, ver))

        for item in require_list(obj["yanks"], "yanks"):
            y = require_dict(item, "yank")
            require_exact_keys(y, {"ecosystem", "package", "version", "day"}, context="yank")
            eco = require_ecosystem(y["ecosystem"], "ecosystem")
            pkg = require_package(y["package"], "package")
            ver = require_version(y["version"], eco, "version")
            day = require_int(y["day"], "day", min_val=0)
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            rec = st.releases.get(pkg_key, {}).get(ver_key)
            if rec is None:
                raise ApiError(422, "validation_failed", f"yank for unknown release {eco}/{pkg} {ver}")
            if rec.yanked_day is not None:
                raise ApiError(422, "validation_failed", f"duplicate yank {eco}/{pkg} {ver}")
            rec.yanked_day = day

        for item in require_list(obj["deployments"], "deployments"):
            d = require_dict(item, "deployment")
            require_exact_keys(
                d,
                {
                    "deployment_id",
                    "team_id",
                    "criticality",
                    "windows",
                    "packages",
                    "last_scan_day",
                },
                context="deployment",
            )
            did = require_id(d["deployment_id"], "deployment_id")
            if did in st.deployments:
                raise ApiError(422, "validation_failed", f"duplicate deployment {did!r}")
            tid = require_id(d["team_id"], "team_id")
            if tid not in st.teams:
                raise ApiError(422, "validation_failed", f"unknown team {tid!r} on deployment")
            crit = require_int(d["criticality"], "criticality", min_val=1, max_val=5)
            wins = validate_windows(d["windows"], "windows")
            lsd = d["last_scan_day"]
            if lsd is not None:
                lsd = require_int(lsd, "last_scan_day", min_val=0)
            pkgs_map: dict[PkgKey, str] = {}
            for p_item in require_list(d["packages"], "packages"):
                po = require_dict(p_item, "package entry")
                require_exact_keys(
                    po, {"ecosystem", "package", "version"}, context="package entry"
                )
                eco = require_ecosystem(po["ecosystem"], "ecosystem")
                pkg = require_package(po["package"], "package")
                ver = require_version(po["version"], eco, "version")
                pkg_key = (eco, pkg)
                if pkg_key in pkgs_map:
                    raise ApiError(
                        422,
                        "validation_failed",
                        f"duplicate package {eco}/{pkg} on {did!r}",
                    )
                if version_order(eco, ver) not in st.releases.get(pkg_key, ()):
                    raise ApiError(
                        422,
                        "validation_failed",
                        f"deployment {did!r} runs unreleased {eco}/{pkg} {ver}",
                    )
                pkgs_map[pkg_key] = ver
            dep = Deployment(
                deployment_id=did,
                team_id=tid,
                criticality=crit,
                windows=wins,
                packages=pkgs_map,
                last_scan_day=lsd,
            )
            st.deployments[did] = dep
            st.exposures[did] = {}
            st.team_deployments[tid].append(did)

        st.sorted_deployment_ids = sorted(st.deployments.keys())
        for tid in st.team_deployments:
            st.team_deployments[tid].sort()

        for item in require_list(obj["freezes"], "freezes"):
            f = require_dict(item, "freeze")
            require_exact_keys(f, {"deployment_id", "from", "until", "day"}, context="freeze")
            did = require_id(f["deployment_id"], "deployment_id")
            if did not in st.deployments:
                raise ApiError(422, "validation_failed", f"freeze unknown deployment {did!r}")
            day = require_int(f["day"], "day", min_val=0)
            f_from = require_int(f["from"], "from", min_val=day)
            f_until = require_int(f["until"], "until", min_val=f_from)
            st.freezes.setdefault(did, []).append((f_from, f_until, day))

        for item in require_list(obj["advisories"], "advisories"):
            a = require_dict(item, "advisory")
            require_exact_keys(
                a,
                {
                    "advisory_id",
                    "ecosystem",
                    "package",
                    "ranges",
                    "severity",
                    "likelihood",
                    "published_day",
                    "exploited_day",
                },
                context="advisory",
            )
            aid = require_id(a["advisory_id"], "advisory_id")
            if aid in st.advisories:
                raise ApiError(422, "validation_failed", f"duplicate advisory {aid!r}")
            eco = require_ecosystem(a["ecosystem"], "ecosystem")
            pkg = require_package(a["package"], "package")
            raw_ranges = require_list(a["ranges"], "ranges", min_len=1, max_len=10)
            ranges = [CompiledRange.from_dict(validate_range(r, eco), eco) for r in raw_ranges]
            sev = require_int(a["severity"], "severity", min_val=0, max_val=100)
            lik = require_int(a["likelihood"], "likelihood", min_val=0, max_val=1000)
            pday = require_int(a["published_day"], "published_day", min_val=0)
            eday = a["exploited_day"]
            if eday is not None:
                eday = require_int(eday, "exploited_day", min_val=0)
            adv = Advisory(
                advisory_id=aid,
                ecosystem=eco,
                package=pkg,
                ranges=ranges,
                severity=sev,
                likelihood=lik,
                published_day=pday,
                exploited_day=eday,
                exploited_recorded_seq=0 if eday is not None else None,
            )
            st.advisories[aid] = adv
            st.advisories_by_package.setdefault((eco, pkg), []).append(aid)

        for item in require_list(obj["exposures"], "exposures"):
            e = require_dict(item, "exposure")
            require_exact_keys(
                e,
                {
                    "deployment_id",
                    "advisory_id",
                    "ecosystem",
                    "package",
                    "version",
                    "opened_day",
                    "fix_by",
                },
                context="exposure",
            )
            did = require_id(e["deployment_id"], "deployment_id")
            aid = require_id(e["advisory_id"], "advisory_id")
            eco = require_ecosystem(e["ecosystem"], "ecosystem")
            pkg = require_package(e["package"], "package")
            ver = require_version(e["version"], eco, "version")
            oday = require_int(e["opened_day"], "opened_day", min_val=0)
            require_int(e["fix_by"], "fix_by", min_val=0)
            if did not in st.deployments:
                raise ApiError(422, "validation_failed", f"exposure unknown deployment {did!r}")
            adv = st.advisories.get(aid)
            if adv is None:
                raise ApiError(422, "validation_failed", f"exposure unknown advisory {aid!r}")
            if adv.ecosystem != eco or adv.package != pkg:
                raise ApiError(
                    422,
                    "validation_failed",
                    f"exposure package mismatch for {did}/{aid}",
                )
            if aid in st.exposures[did]:
                raise ApiError(422, "validation_failed", f"duplicate exposure {did}/{aid}")
            st.exposures[did][aid] = Exposure(
                deployment_id=did,
                advisory_id=aid,
                ecosystem=eco,
                package=pkg,
                version=ver,
                opened_day=oday,
            )

        for item in require_list(obj["plans"], "plans"):
            p = require_dict(item, "plan")
            require_exact_keys(p, {"day", "slots", "upgrades"}, context="plan")
            day = require_int(p["day"], "day", min_val=0)
            slots = require_int(p["slots"], "slots", min_val=0, max_val=1000)
            if day in st.plans:
                raise ApiError(422, "validation_failed", f"duplicate plan for day {day}")
            upgrades: list[dict[str, str]] = []
            for u in require_list(p["upgrades"], "upgrades"):
                uo = require_dict(u, "upgrade")
                require_exact_keys(
                    uo,
                    {"deployment_id", "ecosystem", "package", "version"},
                    context="upgrade",
                )
                eco = require_ecosystem(uo["ecosystem"], "ecosystem")
                upgrades.append(
                    {
                        "deployment_id": require_id(uo["deployment_id"], "deployment_id"),
                        "ecosystem": eco,
                        "package": require_package(uo["package"], "package"),
                        "version": require_version(uo["version"], eco, "version"),
                    }
                )
            st.plans[day] = {"day": day, "slots": slots, "upgrades": upgrades}

        cls._load_idempotency(st, obj["idempotency"])
        cls._seed_history_from_live(st)
        return st

    @classmethod
    def _parse_pkg_list_checked(
        cls,
        st: ExposureState,
        raw_list: Any,
        did_label: str,
    ) -> dict[PkgKey, str]:
        out: dict[PkgKey, str] = {}
        for p_item in require_list(raw_list, "packages"):
            po = require_dict(p_item, "package entry")
            require_exact_keys(
                po, {"ecosystem", "package", "version"}, context="package entry"
            )
            eco = require_ecosystem(po["ecosystem"], "ecosystem")
            pkg = require_package(po["package"], "package")
            ver = require_version(po["version"], eco, "version")
            pkg_key = (eco, pkg)
            if pkg_key in out:
                raise ApiError(
                    422,
                    "validation_failed",
                    f"duplicate package {eco}/{pkg} on {did_label!r}",
                )
            if version_order(eco, ver) not in st.releases.get(pkg_key, ()):
                raise ApiError(
                    422,
                    "validation_failed",
                    f"deployment {did_label!r} runs unreleased {eco}/{pkg} {ver}",
                )
            out[pkg_key] = ver
        return out

    @classmethod
    def from_snapshot_dict_v3(cls, raw: Any) -> ExposureState:
        """Strictly validate a Stage 3 snapshot state dict and upgrade it to Stage 4."""
        obj = require_dict(raw, "state")
        require_exact_keys(
            obj,
            {
                "highest_accepted_day",
                "history_floor_day",
                "teams",
                "caller_tokens",
                "seen_tokens",
                "deployments",
                "releases",
                "yanks",
                "freezes",
                "advisories",
                "exposures",
                "exposure_history",
                "plans",
                "idempotency",
            },
            context="state",
        )
        st = cls._load_common_header(obj)
        st.history_floor_day = require_int(
            obj["history_floor_day"],
            "history_floor_day",
            min_val=0,
            max_val=st.highest_accepted_day,
        )
        st.known_floor_day = st.highest_accepted_day
        st.scan_floor_day = st.highest_accepted_day
        st.accept_seq = 0

        for item in require_list(obj["releases"], "releases"):
            r = require_dict(item, "release")
            require_exact_keys(
                r,
                {"ecosystem", "package", "version", "day", "requires"},
                context="release",
            )
            eco = require_ecosystem(r["ecosystem"], "ecosystem")
            pkg = require_package(r["package"], "package")
            ver = require_version(r["version"], eco, "version")
            day = require_int(r["day"], "day", min_val=0)
            validated_reqs = validate_requires(r["requires"], eco, pkg)
            reqs = tuple(
                Requirement(
                    package=req["package"],
                    range=CompiledRange.from_dict(req["range"], eco),
                )
                for req in validated_reqs
            )
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            pkg_rels = st.releases.setdefault(pkg_key, {})
            if ver_key in pkg_rels:
                raise ApiError(422, "validation_failed", f"duplicate release {eco}/{pkg} {ver}")
            pkg_rels[ver_key] = ReleaseRecord(
                version_str=ver, day=day, yanked_day=None, requires=reqs
            )
            bisect.insort(st.sorted_releases.setdefault(pkg_key, []), (ver_key, ver))

        for item in require_list(obj["yanks"], "yanks"):
            y = require_dict(item, "yank")
            require_exact_keys(y, {"ecosystem", "package", "version", "day"}, context="yank")
            eco = require_ecosystem(y["ecosystem"], "ecosystem")
            pkg = require_package(y["package"], "package")
            ver = require_version(y["version"], eco, "version")
            day = require_int(y["day"], "day", min_val=0)
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            rec = st.releases.get(pkg_key, {}).get(ver_key)
            if rec is None:
                raise ApiError(422, "validation_failed", f"yank for unknown release {eco}/{pkg} {ver}")
            if rec.yanked_day is not None:
                raise ApiError(422, "validation_failed", f"duplicate yank {eco}/{pkg} {ver}")
            rec.yanked_day = day

        for item in require_list(obj["deployments"], "deployments"):
            d = require_dict(item, "deployment")
            require_exact_keys(
                d,
                {
                    "deployment_id",
                    "team_id",
                    "criticality",
                    "windows",
                    "packages",
                    "last_scan_day",
                    "settings_history",
                    "scan_history",
                },
                context="deployment",
            )
            did = require_id(d["deployment_id"], "deployment_id")
            if did in st.deployments:
                raise ApiError(422, "validation_failed", f"duplicate deployment {did!r}")
            tid = require_id(d["team_id"], "team_id")
            if tid not in st.teams:
                raise ApiError(422, "validation_failed", f"unknown team {tid!r} on deployment")
            crit = require_int(d["criticality"], "criticality", min_val=1, max_val=5)
            wins = validate_windows(d["windows"], "windows")
            lsd = d["last_scan_day"]
            if lsd is not None:
                lsd = require_int(lsd, "last_scan_day", min_val=0)
            pkgs_map = cls._parse_pkg_list_checked(st, d["packages"], did)

            settings_days: list[int] = []
            settings_vals: list[tuple[int, tuple[int, ...]]] = []
            for sh_item in require_list(d["settings_history"], "settings_history", min_len=1):
                sh = require_dict(sh_item, "settings_history entry")
                require_exact_keys(
                    sh, {"day", "criticality", "windows"}, context="settings_history entry"
                )
                s_day = require_int(sh["day"], "day", min_val=0)
                if settings_days and s_day <= settings_days[-1]:
                    raise ApiError(
                        422, "validation_failed", "settings_history days must be strictly increasing"
                    )
                s_crit = require_int(sh["criticality"], "criticality", min_val=1, max_val=5)
                s_wins = validate_windows(sh["windows"], "windows")
                settings_days.append(s_day)
                settings_vals.append((s_crit, tuple(s_wins)))

            scan_days: list[int] = []
            scan_events: list[tuple[int, int, dict[PkgKey, str]]] = []
            seen_pkgs: set[PkgKey] = set(pkgs_map.keys())
            for sc_item in require_list(d["scan_history"], "scan_history", min_len=0):
                sc = require_dict(sc_item, "scan_history entry")
                require_exact_keys(sc, {"day", "packages"}, context="scan_history entry")
                sc_day = require_int(sc["day"], "day", min_val=0)
                if scan_days and sc_day <= scan_days[-1]:
                    raise ApiError(
                        422, "validation_failed", "scan_history days must be strictly increasing"
                    )
                sc_map = cls._parse_pkg_list_checked(st, sc["packages"], did)
                if scan_events and scan_events[-1][2] == sc_map:
                    sc_map = scan_events[-1][2]
                scan_days.append(sc_day)
                scan_events.append((sc_day, 0, sc_map))
                seen_pkgs.update(sc_map.keys())

            dep = Deployment(
                deployment_id=did,
                team_id=tid,
                criticality=crit,
                windows=wins,
                packages=pkgs_map,
                last_scan_day=lsd,
                settings_days=settings_days,
                settings_vals=settings_vals,
                scan_days=scan_days,
                scan_events=scan_events,
                seen_packages=seen_pkgs,
                max_late_scan_seq=0,
            )
            st.deployments[did] = dep
            st.exposures[did] = {}
            st.exposure_history[did] = {}
            st.team_deployments[tid].append(did)

        st.sorted_deployment_ids = sorted(st.deployments.keys())
        for tid in st.team_deployments:
            st.team_deployments[tid].sort()

        for item in require_list(obj["freezes"], "freezes"):
            f = require_dict(item, "freeze")
            require_exact_keys(f, {"deployment_id", "from", "until", "day"}, context="freeze")
            did = require_id(f["deployment_id"], "deployment_id")
            if did not in st.deployments:
                raise ApiError(422, "validation_failed", f"freeze unknown deployment {did!r}")
            day = require_int(f["day"], "day", min_val=0)
            f_from = require_int(f["from"], "from", min_val=day)
            f_until = require_int(f["until"], "until", min_val=f_from)
            st.freezes.setdefault(did, []).append((f_from, f_until, day))

        for item in require_list(obj["advisories"], "advisories"):
            a = require_dict(item, "advisory")
            require_exact_keys(
                a,
                {
                    "advisory_id",
                    "ecosystem",
                    "package",
                    "ranges",
                    "severity",
                    "likelihood",
                    "published_day",
                    "exploited_day",
                },
                context="advisory",
            )
            aid = require_id(a["advisory_id"], "advisory_id")
            if aid in st.advisories:
                raise ApiError(422, "validation_failed", f"duplicate advisory {aid!r}")
            eco = require_ecosystem(a["ecosystem"], "ecosystem")
            pkg = require_package(a["package"], "package")
            raw_ranges = require_list(a["ranges"], "ranges", min_len=1, max_len=10)
            ranges = [CompiledRange.from_dict(validate_range(r, eco), eco) for r in raw_ranges]
            sev = require_int(a["severity"], "severity", min_val=0, max_val=100)
            lik = require_int(a["likelihood"], "likelihood", min_val=0, max_val=1000)
            pday = require_int(a["published_day"], "published_day", min_val=0)
            eday = a["exploited_day"]
            if eday is not None:
                eday = require_int(eday, "exploited_day", min_val=0)
            adv = Advisory(
                advisory_id=aid,
                ecosystem=eco,
                package=pkg,
                ranges=ranges,
                severity=sev,
                likelihood=lik,
                published_day=pday,
                exploited_day=eday,
                amended_day=None,
                withdrawn_day=None,
                withdrawn_seq=None,
                exploited_recorded_seq=0 if eday is not None else None,
            )
            st.advisories[aid] = adv
            st.advisories_by_package.setdefault((eco, pkg), []).append(aid)

        for item in require_list(obj["exposures"], "exposures"):
            e = require_dict(item, "exposure")
            require_exact_keys(
                e,
                {
                    "deployment_id",
                    "advisory_id",
                    "ecosystem",
                    "package",
                    "version",
                    "opened_day",
                    "fix_by",
                },
                context="exposure",
            )
            did = require_id(e["deployment_id"], "deployment_id")
            aid = require_id(e["advisory_id"], "advisory_id")
            eco = require_ecosystem(e["ecosystem"], "ecosystem")
            pkg = require_package(e["package"], "package")
            ver = require_version(e["version"], eco, "version")
            oday = require_int(e["opened_day"], "opened_day", min_val=0)
            require_int(e["fix_by"], "fix_by", min_val=0)
            if did not in st.deployments:
                raise ApiError(422, "validation_failed", f"exposure unknown deployment {did!r}")
            adv = st.advisories.get(aid)
            if adv is None:
                raise ApiError(422, "validation_failed", f"exposure unknown advisory {aid!r}")
            if adv.ecosystem != eco or adv.package != pkg:
                raise ApiError(
                    422,
                    "validation_failed",
                    f"exposure package mismatch for {did}/{aid}",
                )
            if aid in st.exposures[did]:
                raise ApiError(422, "validation_failed", f"duplicate exposure {did}/{aid}")
            st.exposures[did][aid] = Exposure(
                deployment_id=did,
                advisory_id=aid,
                ecosystem=eco,
                package=pkg,
                version=ver,
                opened_day=oday,
            )

        for item in require_list(obj["exposure_history"], "exposure_history"):
            eh = require_dict(item, "exposure_history entry")
            require_exact_keys(
                eh,
                {
                    "deployment_id",
                    "advisory_id",
                    "ecosystem",
                    "package",
                    "opened_day",
                    "fix_by",
                    "closed_day",
                    "versions",
                },
                context="exposure_history entry",
            )
            did = require_id(eh["deployment_id"], "deployment_id")
            aid = require_id(eh["advisory_id"], "advisory_id")
            eco = require_ecosystem(eh["ecosystem"], "ecosystem")
            pkg = require_package(eh["package"], "package")
            oday = require_int(eh["opened_day"], "opened_day", min_val=0)
            require_int(eh["fix_by"], "fix_by", min_val=0)
            cday = eh["closed_day"]
            if cday is not None:
                cday = require_int(cday, "closed_day", min_val=oday + 1)
            if did not in st.deployments:
                raise ApiError(
                    422, "validation_failed", f"exposure_history unknown deployment {did!r}"
                )
            adv = st.advisories.get(aid)
            if adv is None:
                raise ApiError(
                    422, "validation_failed", f"exposure_history unknown advisory {aid!r}"
                )
            if adv.ecosystem != eco or adv.package != pkg:
                raise ApiError(
                    422,
                    "validation_failed",
                    f"exposure_history package mismatch for {did}/{aid}",
                )
            v_days: list[int] = []
            for v_item in require_list(eh["versions"], "versions", min_len=1):
                vo = require_dict(v_item, "version entry")
                require_exact_keys(vo, {"day", "version"}, context="version entry")
                vd = require_int(vo["day"], "day", min_val=0)
                if v_days and vd <= v_days[-1]:
                    raise ApiError(
                        422,
                        "validation_failed",
                        "exposure_history version days must be strictly increasing",
                    )
                require_version(vo["version"], eco, "version")
                v_days.append(vd)

            eps = st.exposure_history[did].setdefault(aid, [])
            if eps:
                prev_ep = eps[-1]
                if prev_ep.closed_day is None or oday < prev_ep.closed_day:
                    raise ApiError(
                        422,
                        "validation_failed",
                        f"overlapping exposure_history episodes for {did}/{aid}",
                    )
            eps.append(
                ExposureEpisode(
                    deployment_id=did,
                    advisory_id=aid,
                    ecosystem=eco,
                    package=pkg,
                    opened_day=oday,
                    closed_day=cday,
                )
            )

        for item in require_list(obj["plans"], "plans"):
            p = require_dict(item, "plan")
            require_exact_keys(p, {"day", "slots", "upgrades"}, context="plan")
            day = require_int(p["day"], "day", min_val=0)
            slots = require_int(p["slots"], "slots", min_val=0, max_val=1000)
            if day in st.plans:
                raise ApiError(422, "validation_failed", f"duplicate plan for day {day}")
            upgrades: list[dict[str, str]] = []
            for u in require_list(p["upgrades"], "upgrades"):
                uo = require_dict(u, "upgrade")
                require_exact_keys(
                    uo,
                    {"deployment_id", "ecosystem", "package", "version"},
                    context="upgrade",
                )
                eco = require_ecosystem(uo["ecosystem"], "ecosystem")
                upgrades.append(
                    {
                        "deployment_id": require_id(uo["deployment_id"], "deployment_id"),
                        "ecosystem": eco,
                        "package": require_package(uo["package"], "package"),
                        "version": require_version(uo["version"], eco, "version"),
                    }
                )
            st.plans[day] = {"day": day, "slots": slots, "upgrades": upgrades}

        cls._load_idempotency(st, obj["idempotency"])
        st._capture_baseline_import()
        return st

    @classmethod
    def from_snapshot_dict_v4(cls, raw: Any) -> ExposureState:
        """Strictly validate a Stage 4 snapshot state dict and construct an ExposureState."""
        obj = require_dict(raw, "state")
        require_exact_keys(
            obj,
            {
                "highest_accepted_day",
                "history_floor_day",
                "known_floor_day",
                "scan_floor_day",
                "accept_seq",
                "day_jump_cutoffs",
                "teams",
                "caller_tokens",
                "seen_tokens",
                "deployments",
                "releases",
                "yanks",
                "freezes",
                "advisories",
                "acceptances",
                "plans",
                "idempotency",
                "baseline_import",
            },
            context="state",
        )
        st = cls._load_common_header(obj)
        st.history_floor_day = require_int(
            obj["history_floor_day"],
            "history_floor_day",
            min_val=0,
            max_val=st.highest_accepted_day,
        )
        st.known_floor_day = require_int(
            obj["known_floor_day"],
            "known_floor_day",
            min_val=0,
            max_val=st.highest_accepted_day,
        )
        st.scan_floor_day = require_int(
            obj["scan_floor_day"],
            "scan_floor_day",
            min_val=0,
            max_val=st.highest_accepted_day,
        )
        st.accept_seq = require_int(obj["accept_seq"], "accept_seq", min_val=0)

        for jc_item in require_list(obj["day_jump_cutoffs"], "day_jump_cutoffs"):
            jc = require_dict(jc_item, "day_jump_cutoff")
            require_exact_keys(jc, {"day", "prev_seq"}, context="day_jump_cutoff")
            jd = require_int(jc["day"], "day", min_val=1, max_val=st.highest_accepted_day)
            ps = require_int(jc["prev_seq"], "prev_seq", min_val=0, max_val=st.accept_seq)
            if st.jump_days and jd <= st.jump_days[-1]:
                raise ApiError(
                    422, "validation_failed", "day_jump_cutoffs days must be strictly increasing"
                )
            if st.jump_prev_seqs and ps < st.jump_prev_seqs[-1]:
                raise ApiError(
                    422, "validation_failed", "day_jump_cutoffs prev_seq must be non-decreasing"
                )
            st.jump_days.append(jd)
            st.jump_prev_seqs.append(ps)

        # Releases
        for item in require_list(obj["releases"], "releases"):
            r = require_dict(item, "release")
            require_exact_keys(
                r,
                {"ecosystem", "package", "version", "day", "requires"},
                context="release",
            )
            eco = require_ecosystem(r["ecosystem"], "ecosystem")
            pkg = require_package(r["package"], "package")
            ver = require_version(r["version"], eco, "version")
            day = require_int(r["day"], "day", min_val=0)
            validated_reqs = validate_requires(r["requires"], eco, pkg)
            reqs = tuple(
                Requirement(
                    package=req["package"],
                    range=CompiledRange.from_dict(req["range"], eco),
                )
                for req in validated_reqs
            )
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            pkg_rels = st.releases.setdefault(pkg_key, {})
            if ver_key in pkg_rels:
                raise ApiError(422, "validation_failed", f"duplicate release {eco}/{pkg} {ver}")
            pkg_rels[ver_key] = ReleaseRecord(
                version_str=ver, day=day, yanked_day=None, requires=reqs
            )
            bisect.insort(st.sorted_releases.setdefault(pkg_key, []), (ver_key, ver))

        # Yanks
        for item in require_list(obj["yanks"], "yanks"):
            y = require_dict(item, "yank")
            require_exact_keys(y, {"ecosystem", "package", "version", "day"}, context="yank")
            eco = require_ecosystem(y["ecosystem"], "ecosystem")
            pkg = require_package(y["package"], "package")
            ver = require_version(y["version"], eco, "version")
            day = require_int(y["day"], "day", min_val=0)
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            rec = st.releases.get(pkg_key, {}).get(ver_key)
            if rec is None:
                raise ApiError(422, "validation_failed", f"yank for unknown release {eco}/{pkg} {ver}")
            if rec.yanked_day is not None:
                raise ApiError(422, "validation_failed", f"duplicate yank {eco}/{pkg} {ver}")
            rec.yanked_day = day

        # Deployments
        for item in require_list(obj["deployments"], "deployments"):
            d = require_dict(item, "deployment")
            require_exact_keys(
                d,
                {
                    "deployment_id",
                    "team_id",
                    "criticality",
                    "windows",
                    "packages",
                    "last_scan_day",
                    "settings_history",
                    "scan_events",
                    "max_late_scan_seq",
                },
                context="deployment",
            )
            did = require_id(d["deployment_id"], "deployment_id")
            if did in st.deployments:
                raise ApiError(422, "validation_failed", f"duplicate deployment {did!r}")
            tid = require_id(d["team_id"], "team_id")
            if tid not in st.teams:
                raise ApiError(422, "validation_failed", f"unknown team {tid!r} on deployment")
            crit = require_int(d["criticality"], "criticality", min_val=1, max_val=5)
            wins = validate_windows(d["windows"], "windows")
            lsd = d["last_scan_day"]
            if lsd is not None:
                lsd = require_int(lsd, "last_scan_day", min_val=0)
            pkgs_map = cls._parse_pkg_list_checked(st, d["packages"], did)
            max_late = require_int(
                d["max_late_scan_seq"], "max_late_scan_seq", min_val=0, max_val=st.accept_seq
            )

            settings_days: list[int] = []
            settings_vals: list[tuple[int, tuple[int, ...]]] = []
            for sh_item in require_list(d["settings_history"], "settings_history", min_len=1):
                sh = require_dict(sh_item, "settings_history entry")
                require_exact_keys(
                    sh, {"day", "criticality", "windows"}, context="settings_history entry"
                )
                s_day = require_int(sh["day"], "day", min_val=0)
                if settings_days and s_day <= settings_days[-1]:
                    raise ApiError(
                        422, "validation_failed", "settings_history days must be strictly increasing"
                    )
                s_crit = require_int(sh["criticality"], "criticality", min_val=1, max_val=5)
                s_wins = validate_windows(sh["windows"], "windows")
                settings_days.append(s_day)
                settings_vals.append((s_crit, tuple(s_wins)))

            scan_days: list[int] = []
            scan_events: list[tuple[int, int, dict[PkgKey, str]]] = []
            seen_pkgs: set[PkgKey] = set(pkgs_map.keys())
            prev_pair: tuple[int, int] | None = None
            for sc_item in require_list(d["scan_events"], "scan_events", min_len=0):
                sc = require_dict(sc_item, "scan_events entry")
                require_exact_keys(sc, {"day", "seq", "packages"}, context="scan_events entry")
                sc_day = require_int(sc["day"], "day", min_val=0)
                sc_seq = require_int(sc["seq"], "seq", min_val=0, max_val=st.accept_seq)
                pair = (sc_day, sc_seq)
                if prev_pair is not None and pair < prev_pair:
                    raise ApiError(
                        422, "validation_failed", "scan_events must be sorted by (day, seq)"
                    )
                prev_pair = pair
                sc_map = cls._parse_pkg_list_checked(st, sc["packages"], did)
                if scan_events and scan_events[-1][2] == sc_map:
                    sc_map = scan_events[-1][2]
                scan_days.append(sc_day)
                scan_events.append((sc_day, sc_seq, sc_map))
                seen_pkgs.update(sc_map.keys())

            dep = Deployment(
                deployment_id=did,
                team_id=tid,
                criticality=crit,
                windows=wins,
                packages=pkgs_map,
                last_scan_day=lsd,
                settings_days=settings_days,
                settings_vals=settings_vals,
                scan_days=scan_days,
                scan_events=scan_events,
                seen_packages=seen_pkgs,
                max_late_scan_seq=max_late,
            )
            st.deployments[did] = dep
            st.exposures[did] = {}
            st.exposure_history[did] = {}
            st.team_deployments[tid].append(did)

        st.sorted_deployment_ids = sorted(st.deployments.keys())
        for tid in st.team_deployments:
            st.team_deployments[tid].sort()

        # Freezes
        for item in require_list(obj["freezes"], "freezes"):
            f = require_dict(item, "freeze")
            require_exact_keys(f, {"deployment_id", "from", "until", "day"}, context="freeze")
            did = require_id(f["deployment_id"], "deployment_id")
            if did not in st.deployments:
                raise ApiError(422, "validation_failed", f"freeze unknown deployment {did!r}")
            day = require_int(f["day"], "day", min_val=0)
            f_from = require_int(f["from"], "from", min_val=day)
            f_until = require_int(f["until"], "until", min_val=f_from)
            st.freezes.setdefault(did, []).append((f_from, f_until, day))

        # Advisories
        for item in require_list(obj["advisories"], "advisories"):
            a = require_dict(item, "advisory")
            require_exact_keys(
                a,
                {
                    "advisory_id",
                    "ecosystem",
                    "package",
                    "ranges",
                    "severity",
                    "likelihood",
                    "published_day",
                    "exploited_day",
                    "exploited_recorded_seq",
                    "amended_day",
                    "withdrawn_day",
                    "withdrawn_seq",
                    "revisions",
                },
                context="advisory",
            )
            aid = require_id(a["advisory_id"], "advisory_id")
            if aid in st.advisories:
                raise ApiError(422, "validation_failed", f"duplicate advisory {aid!r}")
            eco = require_ecosystem(a["ecosystem"], "ecosystem")
            pkg = require_package(a["package"], "package")
            raw_ranges = require_list(a["ranges"], "ranges", min_len=1, max_len=10)
            ranges = [CompiledRange.from_dict(validate_range(r, eco), eco) for r in raw_ranges]
            sev = require_int(a["severity"], "severity", min_val=0, max_val=100)
            lik = require_int(a["likelihood"], "likelihood", min_val=0, max_val=1000)
            pday = require_int(a["published_day"], "published_day", min_val=0)
            eday = a["exploited_day"]
            if eday is not None:
                eday = require_int(eday, "exploited_day", min_val=0)
            erec_seq = a["exploited_recorded_seq"]
            if erec_seq is not None:
                erec_seq = require_int(
                    erec_seq, "exploited_recorded_seq", min_val=0, max_val=st.accept_seq
                )
            aday = a["amended_day"]
            if aday is not None:
                aday = require_int(aday, "amended_day", min_val=0)
            wday = a["withdrawn_day"]
            if wday is not None:
                wday = require_int(wday, "withdrawn_day", min_val=0)
            wseq = a["withdrawn_seq"]
            if wseq is not None:
                wseq = require_int(wseq, "withdrawn_seq", min_val=0, max_val=st.accept_seq)
            if (wday is None) != (wseq is None):
                raise ApiError(
                    422, "validation_failed", "withdrawn_day and withdrawn_seq must both be set or null"
                )

            revs: list[tuple[int, int, list[CompiledRange], int]] = []
            rev_days: list[int] = []
            prev_rp: tuple[int, int] | None = None
            for rv_item in require_list(a["revisions"], "revisions", min_len=1):
                rv = require_dict(rv_item, "revision")
                require_exact_keys(rv, {"day", "seq", "ranges", "severity"}, context="revision")
                rd = require_int(rv["day"], "day", min_val=0)
                rs = require_int(rv["seq"], "seq", min_val=0, max_val=st.accept_seq)
                if prev_rp is not None and (rd, rs) < prev_rp:
                    raise ApiError(422, "validation_failed", "advisory revisions must be sorted")
                prev_rp = (rd, rs)
                r_raw = require_list(rv["ranges"], "ranges", min_len=1, max_len=10)
                r_comp = [CompiledRange.from_dict(validate_range(r, eco), eco) for r in r_raw]
                r_sev = require_int(rv["severity"], "severity", min_val=0, max_val=100)
                revs.append((rd, rs, r_comp, r_sev))
                rev_days.append(rd)

            adv = Advisory(
                advisory_id=aid,
                ecosystem=eco,
                package=pkg,
                ranges=ranges,
                severity=sev,
                likelihood=lik,
                published_day=pday,
                exploited_day=eday,
                amended_day=aday,
                withdrawn_day=wday,
                withdrawn_seq=wseq,
                exploited_recorded_seq=erec_seq,
                revisions=revs,
                rev_days=rev_days,
            )
            st.advisories[aid] = adv
            st.advisories_by_package.setdefault((eco, pkg), []).append(aid)

        # Acceptances
        for item in require_list(obj["acceptances"], "acceptances"):
            ac = require_dict(item, "acceptance")
            require_exact_keys(
                ac, {"deployment_id", "advisory_id", "from", "until", "seq"}, context="acceptance"
            )
            did = require_id(ac["deployment_id"], "deployment_id")
            aid = require_id(ac["advisory_id"], "advisory_id")
            if did not in st.deployments:
                raise ApiError(422, "validation_failed", f"acceptance unknown deployment {did!r}")
            if aid not in st.advisories:
                raise ApiError(422, "validation_failed", f"acceptance unknown advisory {aid!r}")
            f_day = require_int(ac["from"], "from", min_val=0)
            u_day = require_int(ac["until"], "until", min_val=f_day)
            seq = require_int(ac["seq"], "seq", min_val=0, max_val=st.accept_seq)
            st.acceptances.setdefault((did, aid), []).append((f_day, u_day, seq))

        # Plans
        for item in require_list(obj["plans"], "plans"):
            p = require_dict(item, "plan")
            require_exact_keys(p, {"day", "slots", "upgrades"}, context="plan")
            day = require_int(p["day"], "day", min_val=0)
            slots = require_int(p["slots"], "slots", min_val=0, max_val=1000)
            if day in st.plans:
                raise ApiError(422, "validation_failed", f"duplicate plan for day {day}")
            upgrades: list[dict[str, str]] = []
            for u in require_list(p["upgrades"], "upgrades"):
                uo = require_dict(u, "upgrade")
                require_exact_keys(
                    uo,
                    {"deployment_id", "ecosystem", "package", "version"},
                    context="upgrade",
                )
                eco = require_ecosystem(uo["ecosystem"], "ecosystem")
                upgrades.append(
                    {
                        "deployment_id": require_id(uo["deployment_id"], "deployment_id"),
                        "ecosystem": eco,
                        "package": require_package(uo["package"], "package"),
                        "version": require_version(uo["version"], eco, "version"),
                    }
                )
            st.plans[day] = {"day": day, "slots": slots, "upgrades": upgrades}

        # Optional baseline_import (preserved when a Stage 1/2/3-upgraded service exports v4)
        raw_base = obj["baseline_import"]
        if raw_base is not None:
            b_obj = require_dict(raw_base, "baseline_import")
            require_exact_keys(b_obj, {"deployments"}, context="baseline_import")
            base_map: dict[str, dict[str, Any]] = {}
            for bd_item in require_list(b_obj["deployments"], "baseline_import.deployments"):
                bd = require_dict(bd_item, "baseline deployment")
                require_exact_keys(
                    bd, {"deployment_id", "packages", "episodes"}, context="baseline deployment"
                )
                did = require_id(bd["deployment_id"], "deployment_id")
                if did not in st.deployments:
                    raise ApiError(422, "validation_failed", f"baseline unknown deployment {did!r}")
                b_pkgs = cls._parse_pkg_list_checked(st, bd["packages"], did)
                b_eps: dict[str, list[ExposureEpisode]] = {}
                for ep_item in require_list(bd["episodes"], "episodes"):
                    epd = require_dict(ep_item, "baseline episode")
                    require_exact_keys(
                        epd,
                        {"advisory_id", "ecosystem", "package", "opened_day", "closed_day"},
                        context="baseline episode",
                    )
                    aid = require_id(epd["advisory_id"], "advisory_id")
                    eco = require_ecosystem(epd["ecosystem"], "ecosystem")
                    pkg = require_package(epd["package"], "package")
                    oday = require_int(epd["opened_day"], "opened_day", min_val=0)
                    cday = epd["closed_day"]
                    if cday is not None:
                        cday = require_int(cday, "closed_day", min_val=oday + 1)
                    b_eps.setdefault(aid, []).append(
                        ExposureEpisode(
                            deployment_id=did,
                            advisory_id=aid,
                            ecosystem=eco,
                            package=pkg,
                            opened_day=oday,
                            closed_day=cday,
                        )
                    )
                base_map[did] = {"packages": b_pkgs, "episodes": b_eps}
            st.baseline_import = base_map

        cls._load_idempotency(st, obj["idempotency"])

        # Deterministically rebuild all deployments' live exposures and episode histories
        for did in st.sorted_deployment_ids:
            st.rebuild_deployment(did)
        return st

    @classmethod
    def from_snapshot_dict(cls, raw: Any) -> ExposureState:
        """Auto-detect internal snapshot schema (v4 vs v3 vs v2 vs v1) on startup."""
        obj = require_dict(raw, "state")
        if "accept_seq" in obj or "day_jump_cutoffs" in obj:
            return cls.from_snapshot_dict_v4(obj)
        if "history_floor_day" in obj or "exposure_history" in obj:
            return cls.from_snapshot_dict_v3(obj)
        if "yanks" in obj or "freezes" in obj:
            return cls.from_snapshot_dict_v2(obj)
        return cls.from_snapshot_dict_v1(obj)
