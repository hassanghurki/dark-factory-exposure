"""Strict JSON parsing and request validation for Exposure Stage 4."""
from __future__ import annotations

import json
import re
from typing import Any

from app.versions import ECOSYSTEM_SET, MAX_VERSION_LEN, version_order

PACKAGE_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}", re.ASCII)
ID_RE = re.compile(r"[A-Za-z0-9_.:-]{1,64}", re.ASCII)
INT_QUERY_RE = re.compile(r"[0-9]+", re.ASCII)


class ApiError(Exception):
    """Structured HTTP API error matching spec §4."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def to_body(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message}}


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ApiError(422, "validation_failed", f"duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _reject_constant(token: str) -> Any:
    raise ApiError(422, "validation_failed", f"invalid JSON constant: {token!r}")


def parse_json_object(raw: bytes) -> dict[str, Any]:
    """Parse raw request bytes into a JSON object, rejecting duplicates and NaN/Infinity."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ApiError(422, "validation_failed", "request body must be valid UTF-8") from None

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ApiError:
        raise
    except (ValueError, RecursionError):
        raise ApiError(422, "validation_failed", "malformed JSON body") from None

    if type(parsed) is not dict:
        raise ApiError(422, "validation_failed", "request body must be a JSON object")
    return parsed


def canonical_json(obj: Any) -> str:
    """Deterministic canonical JSON representation for idempotency & export checksums."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def require_exact_keys(
    obj: dict[str, Any],
    allowed: set[str],
    required: set[str] | None = None,
    context: str = "body",
) -> None:
    req = allowed if required is None else required
    extra = set(obj.keys()) - allowed
    if extra:
        raise ApiError(
            422,
            "validation_failed",
            f"unexpected field(s) in {context}: {', '.join(sorted(extra))}",
        )
    missing = req - set(obj.keys())
    if missing:
        raise ApiError(
            422,
            "validation_failed",
            f"missing required field(s) in {context}: {', '.join(sorted(missing))}",
        )


def require_int(
    val: Any,
    field: str,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if type(val) is not int:
        raise ApiError(422, "validation_failed", f"{field} must be an integer")
    if min_val is not None and val < min_val:
        raise ApiError(422, "validation_failed", f"{field} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ApiError(422, "validation_failed", f"{field} must be <= {max_val}")
    return val


def require_str(
    val: Any,
    field: str,
    min_len: int = 1,
    max_len: int | None = None,
) -> str:
    if type(val) is not str:
        raise ApiError(422, "validation_failed", f"{field} must be a string")
    if len(val) < min_len:
        raise ApiError(422, "validation_failed", f"{field} must not be empty")
    if max_len is not None and len(val) > max_len:
        raise ApiError(422, "validation_failed", f"{field} exceeds max length {max_len}")
    return val


def require_id(val: Any, field: str) -> str:
    text = require_str(val, field, min_len=1, max_len=64)
    if not ID_RE.fullmatch(text):
        raise ApiError(422, "validation_failed", f"invalid {field}: {text!r}")
    return text


def require_package(val: Any, field: str = "package") -> str:
    text = require_str(val, field, min_len=1, max_len=64)
    if not PACKAGE_RE.fullmatch(text):
        raise ApiError(422, "validation_failed", f"invalid {field}: {text!r}")
    return text


def require_ecosystem(val: Any, field: str = "ecosystem") -> str:
    if type(val) is not str or val not in ECOSYSTEM_SET:
        raise ApiError(422, "validation_failed", f"invalid {field}: {val!r}")
    return val


def extract_optional_ecosystem(obj: dict[str, Any], field: str = "ecosystem") -> str:
    if field not in obj:
        return "plain"
    return require_ecosystem(obj[field], field)


def require_version(val: Any, ecosystem: str = "plain", field: str = "version") -> str:
    text = require_str(val, field, min_len=1, max_len=MAX_VERSION_LEN)
    try:
        version_order(ecosystem, text)
    except ValueError:
        raise ApiError(
            422,
            "validation_failed",
            f"invalid {ecosystem} {field}: {text!r}",
        ) from None
    return text


def require_list(
    val: Any,
    field: str,
    min_len: int = 0,
    max_len: int | None = None,
) -> list[Any]:
    if type(val) is not list:
        raise ApiError(422, "validation_failed", f"{field} must be a list")
    if len(val) < min_len:
        raise ApiError(422, "validation_failed", f"{field} must have at least {min_len} item(s)")
    if max_len is not None and len(val) > max_len:
        raise ApiError(422, "validation_failed", f"{field} must have at most {max_len} item(s)")
    return val


def require_dict(val: Any, field: str) -> dict[str, Any]:
    if type(val) is not dict:
        raise ApiError(422, "validation_failed", f"{field} must be an object")
    return val


def validate_windows(val: Any, field: str = "windows") -> list[int]:
    items = require_list(val, field, min_len=1, max_len=7)
    result: list[int] = []
    seen: set[int] = set()
    for item in items:
        day = require_int(item, field, min_val=0, max_val=6)
        if day in seen:
            raise ApiError(422, "validation_failed", f"{field} contains duplicate day {day}")
        seen.add(day)
        result.append(day)
    return result


def validate_range(val: Any, ecosystem: str = "plain") -> dict[str, str | None]:
    obj = require_dict(val, "range")
    require_exact_keys(obj, {"introduced", "fixed"}, context="range")
    intro = obj["introduced"]
    fixed = obj["fixed"]
    iv: tuple | None = None
    fv: tuple | None = None
    if intro is not None:
        intro = require_version(intro, ecosystem, "introduced")
        iv = version_order(ecosystem, intro)
    if fixed is not None:
        fixed = require_version(fixed, ecosystem, "fixed")
        fv = version_order(ecosystem, fixed)
    if iv is not None and fv is not None and not (iv < fv):
        raise ApiError(
            422,
            "validation_failed",
            "range introduced version must be strictly older than fixed version",
        )
    return {"introduced": intro, "fixed": fixed}


def validate_idempotency_key(raw: str | None) -> str:
    if raw is None or type(raw) is not str:
        raise ApiError(422, "validation_failed", "missing Idempotency-Key header")
    if len(raw) < 1 or len(raw) > 200:
        raise ApiError(
            422,
            "validation_failed",
            "Idempotency-Key must be between 1 and 200 characters",
        )
    for ch in raw:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise ApiError(
                422,
                "validation_failed",
                "Idempotency-Key must not contain control characters",
            )
    return raw


def validate_reset_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(
        body,
        {"teams", "deployments", "feed_token", "scanner_token", "ops_token"},
    )
    feed_token = require_str(body["feed_token"], "feed_token", min_len=1)
    scanner_token = require_str(body["scanner_token"], "scanner_token", min_len=1)
    ops_token = require_str(body["ops_token"], "ops_token", min_len=1)

    seen_tokens: set[str] = set()
    for name, tok in (
        ("feed_token", feed_token),
        ("scanner_token", scanner_token),
        ("ops_token", ops_token),
    ):
        if tok in seen_tokens:
            raise ApiError(422, "validation_failed", f"duplicate token in {name}")
        seen_tokens.add(tok)

    raw_teams = require_list(body["teams"], "teams")
    teams: list[dict[str, str]] = []
    team_ids: set[str] = set()
    for item in raw_teams:
        obj = require_dict(item, "team")
        require_exact_keys(obj, {"team_id", "token"}, context="team")
        tid = require_id(obj["team_id"], "team_id")
        tok = require_str(obj["token"], "token", min_len=1)
        if tid in team_ids:
            raise ApiError(422, "validation_failed", f"duplicate team_id: {tid!r}")
        if tok in seen_tokens:
            raise ApiError(422, "validation_failed", f"duplicate token for team {tid!r}")
        team_ids.add(tid)
        seen_tokens.add(tok)
        teams.append({"team_id": tid, "token": tok})

    raw_deployments = require_list(body["deployments"], "deployments")
    deployments: list[dict[str, Any]] = []
    dep_ids: set[str] = set()
    for item in raw_deployments:
        obj = require_dict(item, "deployment")
        require_exact_keys(
            obj,
            {"deployment_id", "team_id", "criticality", "windows"},
            context="deployment",
        )
        did = require_id(obj["deployment_id"], "deployment_id")
        tid = require_id(obj["team_id"], "team_id")
        crit = require_int(obj["criticality"], "criticality", min_val=1, max_val=5)
        wins = validate_windows(obj["windows"], "windows")
        if did in dep_ids:
            raise ApiError(422, "validation_failed", f"duplicate deployment_id: {did!r}")
        if tid not in team_ids:
            raise ApiError(
                422,
                "validation_failed",
                f"deployment {did!r} references unknown team_id {tid!r}",
            )
        dep_ids.add(did)
        deployments.append(
            {
                "deployment_id": did,
                "team_id": tid,
                "criticality": crit,
                "windows": wins,
            }
        )

    return {
        "teams": teams,
        "deployments": deployments,
        "feed_token": feed_token,
        "scanner_token": scanner_token,
        "ops_token": ops_token,
    }


def validate_token_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(body, {"day", "token", "role", "team_id"}, required={"day", "token"})
    has_role = "role" in body
    has_team = "team_id" in body
    if has_role == has_team:
        raise ApiError(
            422,
            "validation_failed",
            "body must specify exactly one of role or team_id",
        )
    day = require_int(body["day"], "day", min_val=0)
    token = require_str(body["token"], "token", min_len=1)
    if has_role:
        role = require_str(body["role"], "role", min_len=1)
        if role not in ("feed", "scanner"):
            raise ApiError(422, "validation_failed", "role must be 'feed' or 'scanner'")
        return {"role": role, "token": token, "day": day}
    team_id = require_id(body["team_id"], "team_id")
    return {"team_id": team_id, "token": token, "day": day}


def validate_requires(
    val: Any,
    ecosystem: str,
    own_package: str,
) -> list[dict[str, Any]]:
    items = require_list(val, "requires", min_len=0, max_len=10)
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        obj = require_dict(item, "requirement")
        require_exact_keys(obj, {"package", "range"}, context="requirement")
        dep_pkg = require_package(obj["package"], "package")
        if dep_pkg == own_package:
            raise ApiError(
                422,
                "validation_failed",
                f"release cannot require its own package {own_package!r}",
            )
        if dep_pkg in seen:
            raise ApiError(
                422,
                "validation_failed",
                f"duplicate requirement for package {dep_pkg!r}",
            )
        seen.add(dep_pkg)
        rng = validate_range(obj["range"], ecosystem)
        result.append({"package": dep_pkg, "range": rng})
    return result


def validate_release_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(
        body,
        {"ecosystem", "package", "version", "day", "requires"},
        required={"package", "version", "day"},
    )
    ecosystem = extract_optional_ecosystem(body)
    package = require_package(body["package"], "package")
    version = require_version(body["version"], ecosystem, "version")
    day = require_int(body["day"], "day", min_val=0)
    requires = (
        validate_requires(body["requires"], ecosystem, package)
        if "requires" in body
        else []
    )
    return {
        "ecosystem": ecosystem,
        "package": package,
        "version": version,
        "day": day,
        "requires": requires,
    }


def validate_yank_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(
        body,
        {"ecosystem", "package", "version", "day"},
        required={"package", "version", "day"},
    )
    ecosystem = extract_optional_ecosystem(body)
    package = require_package(body["package"], "package")
    version = require_version(body["version"], ecosystem, "version")
    day = require_int(body["day"], "day", min_val=0)
    return {"ecosystem": ecosystem, "package": package, "version": version, "day": day}


def validate_freeze_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(body, {"deployment_id", "from", "until", "day"})
    deployment_id = require_id(body["deployment_id"], "deployment_id")
    day = require_int(body["day"], "day", min_val=0)
    from_day = require_int(body["from"], "from", min_val=day)
    until_day = require_int(body["until"], "until", min_val=from_day)
    return {
        "deployment_id": deployment_id,
        "from": from_day,
        "until": until_day,
        "day": day,
    }


def validate_advisory_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(
        body,
        {"advisory_id", "ecosystem", "package", "ranges", "severity", "likelihood", "day"},
        required={"advisory_id", "package", "ranges", "severity", "likelihood", "day"},
    )
    advisory_id = require_id(body["advisory_id"], "advisory_id")
    ecosystem = extract_optional_ecosystem(body)
    package = require_package(body["package"], "package")
    raw_ranges = require_list(body["ranges"], "ranges", min_len=1, max_len=10)
    ranges = [validate_range(r, ecosystem) for r in raw_ranges]
    severity = require_int(body["severity"], "severity", min_val=0, max_val=100)
    likelihood = require_int(body["likelihood"], "likelihood", min_val=0, max_val=1000)
    day = require_int(body["day"], "day", min_val=0)
    return {
        "advisory_id": advisory_id,
        "ecosystem": ecosystem,
        "package": package,
        "ranges": ranges,
        "severity": severity,
        "likelihood": likelihood,
        "day": day,
    }


def validate_exploited_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(body, {"day", "since"}, required={"day"})
    day = require_int(body["day"], "day", min_val=0)
    result: dict[str, Any] = {"day": day}
    if "since" in body:
        result["since"] = require_int(body["since"], "since", min_val=0, max_val=day)
    return result


def validate_amendment_body(body: dict[str, Any], ecosystem: str) -> dict[str, Any]:
    require_exact_keys(body, {"day", "ranges", "severity"}, required={"day"})
    if "ranges" not in body and "severity" not in body:
        raise ApiError(
            422,
            "validation_failed",
            "amendment must specify at least one of ranges or severity",
        )
    day = require_int(body["day"], "day", min_val=0)
    result: dict[str, Any] = {"day": day}
    if "ranges" in body:
        raw_ranges = require_list(body["ranges"], "ranges", min_len=1, max_len=10)
        result["ranges"] = [validate_range(r, ecosystem) for r in raw_ranges]
    if "severity" in body:
        result["severity"] = require_int(body["severity"], "severity", min_val=0, max_val=100)
    return result


def validate_withdrawal_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(body, {"day"})
    day = require_int(body["day"], "day", min_val=0)
    return {"day": day}


def validate_acceptance_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(body, {"deployment_id", "advisory_id", "until", "day"})
    deployment_id = require_id(body["deployment_id"], "deployment_id")
    advisory_id = require_id(body["advisory_id"], "advisory_id")
    day = require_int(body["day"], "day", min_val=0)
    until = require_int(body["until"], "until", min_val=day)
    return {
        "deployment_id": deployment_id,
        "advisory_id": advisory_id,
        "until": until,
        "day": day,
    }


def validate_scan_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(body, {"day", "packages"})
    day = require_int(body["day"], "day", min_val=0)
    raw_pkgs = require_list(body["packages"], "packages")
    packages: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw_pkgs:
        obj = require_dict(item, "package entry")
        require_exact_keys(
            obj,
            {"ecosystem", "package", "version"},
            required={"package", "version"},
            context="package entry",
        )
        eco = extract_optional_ecosystem(obj)
        pkg = require_package(obj["package"], "package")
        ver = require_version(obj["version"], eco, "version")
        key = (eco, pkg)
        if key in seen:
            raise ApiError(
                422,
                "validation_failed",
                f"duplicate package in scan: {eco}/{pkg}",
            )
        seen.add(key)
        packages.append({"ecosystem": eco, "package": pkg, "version": ver})
    return {"day": day, "packages": packages}


def validate_change_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(body, {"day", "criticality", "windows"}, required={"day"})
    if "criticality" not in body and "windows" not in body:
        raise ApiError(
            422,
            "validation_failed",
            "change must specify at least one of criticality or windows",
        )
    result: dict[str, Any] = {"day": require_int(body["day"], "day", min_val=0)}
    if "criticality" in body:
        result["criticality"] = require_int(
            body["criticality"], "criticality", min_val=1, max_val=5
        )
    if "windows" in body:
        result["windows"] = validate_windows(body["windows"], "windows")
    return result


def validate_plan_body(body: dict[str, Any]) -> dict[str, Any]:
    require_exact_keys(body, {"day", "slots"})
    day = require_int(body["day"], "day", min_val=0)
    slots = require_int(body["slots"], "slots", min_val=0, max_val=1000)
    return {"day": day, "slots": slots}


def parse_limit_param(raw: str | None) -> int:
    if raw is None:
        return 100
    if not INT_QUERY_RE.fullmatch(raw):
        raise ApiError(422, "validation_failed", "limit must be an integer between 1 and 500")
    val = int(raw)
    if val < 1 or val > 500:
        raise ApiError(422, "validation_failed", "limit must be between 1 and 500")
    return val


def parse_after_param(raw: str | None) -> tuple[str, str] | None:
    if raw is None:
        return None
    parts = raw.split("/")
    if len(parts) != 2 or not ID_RE.fullmatch(parts[0]) or not ID_RE.fullmatch(parts[1]):
        raise ApiError(
            422,
            "validation_failed",
            "after must be '<deployment_id>/<advisory_id>' with valid ids",
        )
    return (parts[0], parts[1])


def parse_ecosystem_param(raw: str | None) -> str | None:
    if raw is None:
        return None
    if raw not in ECOSYSTEM_SET:
        raise ApiError(422, "validation_failed", f"invalid ecosystem: {raw!r}")
    return raw


def parse_as_of_param(raw: str | None, min_day: int, max_day: int) -> int | None:
    if raw is None:
        return None
    if not INT_QUERY_RE.fullmatch(raw) or len(raw) > 18:
        raise ApiError(
            422,
            "validation_failed",
            f"as_of must be an integer between {min_day} and {max_day}",
        )
    val = int(raw)
    if val < min_day or val > max_day:
        raise ApiError(
            422,
            "validation_failed",
            f"as_of must be between {min_day} and {max_day}",
        )
    return val


def parse_known_param(
    raw: str | None,
    as_of: int | None,
    known_floor_day: int,
    max_day: int,
) -> int | None:
    if raw is None:
        return None
    if as_of is None:
        raise ApiError(
            422,
            "validation_failed",
            "known query parameter requires as_of",
        )
    min_known = max(as_of, known_floor_day)
    if not INT_QUERY_RE.fullmatch(raw) or len(raw) > 18:
        raise ApiError(
            422,
            "validation_failed",
            f"known must be an integer between {min_known} and {max_day}",
        )
    val = int(raw)
    if val < min_known or val > max_day:
        raise ApiError(
            422,
            "validation_failed",
            f"known must be between {min_known} and {max_day}",
        )
    return val
