"""Core domain model, state transitions, and snapshot serialization for Exposure Stage 2."""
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
    validate_windows,
)
from app.versions import version_order

EXPLOITED_MULTIPLIER = 10
OVERDUE_MULTIPLIER = 5

PkgKey = tuple[str, str]  # (ecosystem, package)


def compute_fix_by(opened_day: int, severity: int) -> int:
    """Compute immutable fix-by day per spec §9."""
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
    """Exact integer weight of an open exposure on `day` per spec §11."""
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


@dataclass(slots=True)
class ReleaseRecord:
    version_str: str
    day: int
    yanked_day: int | None = None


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


def version_in_ranges(ver: tuple, ranges: list[CompiledRange]) -> bool:
    for rng in ranges:
        if rng.contains(ver):
            return True
    return False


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

    def __post_init__(self) -> None:
        self.windows_set = frozenset(self.windows)

    def set_windows(self, windows: list[int]) -> None:
        self.windows = list(windows)
        self.windows_set = frozenset(windows)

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


@dataclass(slots=True)
class Exposure:
    deployment_id: str
    advisory_id: str
    ecosystem: str
    package: str
    version: str
    opened_day: int
    fix_by: int

    def to_api_dict(self, advisory: Advisory, highest_accepted_day: int) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "advisory_id": self.advisory_id,
            "ecosystem": self.ecosystem,
            "package": self.package,
            "version": self.version,
            "opened_day": self.opened_day,
            "fix_by": self.fix_by,
            "exploited": advisory.exploited_day is not None,
            "overdue": highest_accepted_day > self.fix_by,
        }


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
    """In-memory state of the Exposure Stage 2 service with deterministic WAL replay."""

    def __init__(self) -> None:
        self.highest_accepted_day: int = 0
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
        # deployment_id -> list of (from_day, until_day, day)
        self.freezes: dict[str, list[tuple[int, int, int]]] = {}
        self.plans: dict[int, dict[str, Any]] = {}
        self.idempotency: dict[str, dict[str, IdemRecord]] = {}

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
            st.team_deployments[dep.team_id].append(dep.deployment_id)

        st.sorted_deployment_ids = sorted(st.deployments.keys())
        for tid in st.team_deployments:
            st.team_deployments[tid].sort()
        return st

    # ---- Lookup helpers --------------------------------------------------------------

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
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            pkg_rels = self.releases.setdefault(pkg_key, {})
            pkg_rels[ver_key] = ReleaseRecord(version_str=ver, day=day, yanked_day=None)
            bisect.insort(self.sorted_releases.setdefault(pkg_key, []), (ver_key, ver))
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        elif op == "yank":
            eco = data.get("ecosystem", "plain")
            pkg = data["package"]
            ver = data["version"]
            day = data["day"]
            pkg_key = (eco, pkg)
            ver_key = version_order(eco, ver)
            self.releases[pkg_key][ver_key].yanked_day = day
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        elif op == "freeze":
            did = data["deployment_id"]
            f_from = data["from"]
            f_until = data["until"]
            day = data["day"]
            self.freezes.setdefault(did, []).append((f_from, f_until, day))
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        elif op == "advisory":
            eco = data.get("ecosystem", "plain")
            pkg = data["package"]
            pkg_key = (eco, pkg)
            adv = Advisory(
                advisory_id=data["advisory_id"],
                ecosystem=eco,
                package=pkg,
                ranges=[CompiledRange.from_dict(r, eco) for r in data["ranges"]],
                severity=data["severity"],
                likelihood=data["likelihood"],
                published_day=data["day"],
                exploited_day=None,
            )
            self.advisories[adv.advisory_id] = adv
            self.advisories_by_package.setdefault(pkg_key, []).append(adv.advisory_id)
            day = adv.published_day
            due = compute_fix_by(day, adv.severity)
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
                            fix_by=due,
                        )
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        elif op == "exploited":
            adv = self.advisories[data["advisory_id"]]
            day = data["day"]
            adv.exploited_day = day
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        elif op == "scan":
            did = data["deployment_id"]
            day = data["day"]
            dep = self.deployments[did]
            new_pkgs: dict[PkgKey, str] = {
                (item.get("ecosystem", "plain"), item["package"]): item["version"]
                for item in data["packages"]
            }
            dep.packages = new_pkgs
            dep.last_scan_day = day
            self._reconcile_deployment_exposures(did, day)
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        elif op == "change":
            did = data["deployment_id"]
            day = data["day"]
            dep = self.deployments[did]
            if "criticality" in data:
                dep.criticality = data["criticality"]
            if "windows" in data:
                dep.set_windows(data["windows"])
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        elif op == "token":
            day = data["day"]
            new_tok = data["token"]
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
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        elif op == "plan":
            day = data["day"]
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
            if day > self.highest_accepted_day:
                self.highest_accepted_day = day

        else:
            raise ValueError(f"unknown WAL op: {op!r}")

        if "idem" in event and event["idem"] is not None:
            self._record_idem(event["idem"])

    def _reconcile_deployment_exposures(self, deployment_id: str, day: int) -> None:
        """Update open exposures for one deployment after a scan per spec §1 Rule 2 & §9."""
        dep = self.deployments[deployment_id]
        held = self.exposures[deployment_id]

        holding: dict[str, tuple[str, str, str]] = {}
        for pkg_key, running in dep.packages.items():
            adv_ids = self.advisories_by_package.get(pkg_key)
            if not adv_ids:
                continue
            eco, pkg = pkg_key
            ver_key = version_order(eco, running)
            for adv_id in adv_ids:
                adv = self.advisories[adv_id]
                if version_in_ranges(ver_key, adv.ranges):
                    holding[adv_id] = (eco, pkg, running)

        # Close exposures that no longer hold
        for adv_id in [a for a in held if a not in holding]:
            del held[adv_id]

        # Update existing or open new exposures
        for adv_id, (eco, pkg, running) in holding.items():
            existing = held.get(adv_id)
            if existing is not None:
                # Preserve opened_day and fix_by; update version to latest scan spelling
                existing.version = running
            else:
                adv = self.advisories[adv_id]
                held[adv_id] = Exposure(
                    deployment_id=deployment_id,
                    advisory_id=adv_id,
                    ecosystem=eco,
                    package=pkg,
                    version=running,
                    opened_day=day,
                    fix_by=compute_fix_by(day, adv.severity),
                )

    # ---- Query helpers ---------------------------------------------------------------

    def list_exposures(
        self,
        caller: Caller,
        deployment_id: str | None,
        ecosystem: str | None,
        limit: int,
        after: tuple[str, str] | None,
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
        day = self.highest_accepted_day

        for did in dep_ids:
            if after_d is not None and did < after_d:
                continue
            held = self.exposures.get(did)
            if not held:
                continue
            for adv_id in sorted(held.keys()):
                if after_d is not None and did == after_d and adv_id <= after_a:
                    continue
                exp = held[adv_id]
                if ecosystem is not None and exp.ecosystem != ecosystem:
                    continue
                if len(results) == limit:
                    has_more = True
                    return results, has_more
                adv = self.advisories[adv_id]
                results.append(exp.to_api_dict(adv, day))

        return results, has_more

    def summary(self) -> dict[str, int]:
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
                open_count += 1
                if day > exp.fix_by:
                    overdue_count += 1
                if adv.exploited_day is not None:
                    exploited_open += 1
                total_risk += exposure_weight(
                    crit, adv.severity, adv.exploited_day, exp.fix_by, day
                )

        return {
            "day": day,
            "open_exposures": open_count,
            "overdue": overdue_count,
            "exploited_open": exploited_open,
            "risk": total_risk,
        }

    # ---- Snapshot export / import ----------------------------------------------------

    def to_snapshot_dict(self) -> dict[str, Any]:
        deployments_list = [
            self.deployments[did].to_api_dict() for did in self.sorted_deployment_ids
        ]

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

        advisories_list = [
            self.advisories[aid].to_api_dict() for aid in sorted(self.advisories.keys())
        ]

        exposures_list = []
        for did in self.sorted_deployment_ids:
            held = self.exposures[did]
            for aid in sorted(held.keys()):
                exp = held[aid]
                exposures_list.append(
                    {
                        "deployment_id": exp.deployment_id,
                        "advisory_id": exp.advisory_id,
                        "ecosystem": exp.ecosystem,
                        "package": exp.package,
                        "version": exp.version,
                        "opened_day": exp.opened_day,
                        "fix_by": exp.fix_by,
                    }
                )

        plans_list = [self.plans[d] for d in sorted(self.plans.keys())]

        idem_out: dict[str, dict[str, Any]] = {}
        for caller_key in sorted(self.idempotency.keys()):
            bucket = self.idempotency[caller_key]
            idem_out[caller_key] = {k: bucket[k].to_dict() for k in sorted(bucket.keys())}

        return {
            "highest_accepted_day": self.highest_accepted_day,
            "teams": sorted(self.teams),
            "caller_tokens": {k: self.caller_tokens[k] for k in sorted(self.caller_tokens)},
            "seen_tokens": sorted(self.seen_tokens),
            "deployments": deployments_list,
            "releases": releases_list,
            "yanks": yanks_list,
            "freezes": freezes_list,
            "advisories": advisories_list,
            "exposures": exposures_list,
            "plans": plans_list,
            "idempotency": idem_out,
        }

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
        """Strictly validate a Stage 1 snapshot state dict and migrate it to Stage 2."""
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

        # Releases (all plain)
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

        # Deployments (all plain)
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

        # Advisories (all plain)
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
            )
            st.advisories[aid] = adv
            st.advisories_by_package.setdefault(("plain", pkg), []).append(aid)

        # Exposures (all plain)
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
            fby = require_int(e["fix_by"], "fix_by", min_val=0)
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
                fix_by=fby,
            )

        # Plans (all plain upgrades)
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
        return st

    @classmethod
    def from_snapshot_dict_v2(cls, raw: Any) -> ExposureState:
        """Strictly validate a Stage 2 snapshot state dict and construct an ExposureState."""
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

        # Releases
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
            )
            st.advisories[aid] = adv
            st.advisories_by_package.setdefault((eco, pkg), []).append(aid)

        # Exposures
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
            fby = require_int(e["fix_by"], "fix_by", min_val=0)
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
                fix_by=fby,
            )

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

        cls._load_idempotency(st, obj["idempotency"])
        return st

    @classmethod
    def from_snapshot_dict(cls, raw: Any) -> ExposureState:
        """Auto-detect internal snapshot schema (v2 vs legacy v1) on startup."""
        obj = require_dict(raw, "state")
        if "yanks" in obj or "freezes" in obj:
            return cls.from_snapshot_dict_v2(obj)
        return cls.from_snapshot_dict_v1(obj)
