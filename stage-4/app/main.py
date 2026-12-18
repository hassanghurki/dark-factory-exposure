"""Exposure Stage 4 HTTP service (Starlette + Uvicorn, single-worker linearizable)."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from app.dashboard import DASHBOARD_HTML
from app.domain import Caller, ExposureState
from app.planner import compute_plan
from app.storage import (
    PersistentStore,
    build_export_document,
    validate_import_document,
)
from app.strict_json import (
    ApiError,
    canonical_json,
    parse_after_param,
    parse_as_of_param,
    parse_ecosystem_param,
    parse_json_object,
    parse_known_param,
    parse_limit_param,
    validate_acceptance_body,
    validate_advisory_body,
    validate_amendment_body,
    validate_change_body,
    validate_exploited_body,
    validate_freeze_body,
    validate_idempotency_key,
    validate_plan_body,
    validate_release_body,
    validate_reset_body,
    validate_scan_body,
    validate_token_body,
    validate_withdrawal_body,
    validate_yank_body,
)
from app.versions import version_order


def create_app(data_dir: str | None = None, fsync: bool = True) -> Starlette:
    resolved_dir = data_dir if data_dir is not None else os.environ.get("DATA_DIR", "/data")
    store = PersistentStore(resolved_dir, fsync=fsync)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        try:
            yield
        finally:
            store.close()

    # ---- Auth & Idempotency helpers --------------------------------------------------

    def authenticate(request: Request) -> Caller:
        auth_values = request.headers.getlist("authorization")
        if len(auth_values) != 1:
            raise ApiError(401, "unauthenticated", "missing or invalid Authorization header")
        auth = auth_values[0]
        if not auth.startswith("Bearer "):
            raise ApiError(401, "unauthenticated", "Authorization must use Bearer token")
        token = auth[7:]
        if not token:
            raise ApiError(401, "unauthenticated", "empty Bearer token")
        caller = store.state.tokens.get(token)
        if caller is None:
            raise ApiError(401, "unauthenticated", "unknown token")
        return caller

    def require_role(caller: Caller, *roles: str) -> None:
        if caller.kind != "role" or caller.id not in roles:
            raise ApiError(403, "forbidden", "caller is not permitted to perform this action")

    def require_team_or_ops(caller: Caller) -> None:
        if not (caller.kind == "team" or (caller.kind == "role" and caller.id == "ops")):
            raise ApiError(403, "forbidden", "caller is not permitted to perform this action")

    def get_idempotency_key(request: Request) -> str:
        vals = request.headers.getlist("idempotency-key")
        if len(vals) != 1:
            raise ApiError(422, "validation_failed", "missing or duplicate Idempotency-Key header")
        return validate_idempotency_key(vals[0])

    def check_idempotency_replay(
        caller: Caller,
        idem_key: str,
        method: str,
        path: str,
        body_canon: str,
    ) -> JSONResponse | None:
        rec = store.state.lookup_idempotency(caller.key, idem_key)
        if rec is None:
            return None
        if rec.method == method and rec.path == path and rec.body_canonical == body_canon:
            return JSONResponse(rec.response, status_code=rec.status)
        raise ApiError(
            409,
            "idempotency_key_reuse",
            "Idempotency-Key was already used for a different request",
        )

    def make_idem_record(
        caller: Caller,
        idem_key: str,
        method: str,
        path: str,
        body_canon: str,
        status: int,
        response: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "caller_key": caller.key,
            "key": idem_key,
            "method": method,
            "path": path,
            "body_canonical": body_canon,
            "status": status,
            "response": response,
        }

    def persist_refusal(
        caller: Caller,
        idem_key: str,
        method: str,
        path: str,
        body_canon: str,
        err: ApiError,
    ) -> JSONResponse:
        body = err.to_body()
        store.append_and_apply(
            {
                "op": "idem_only",
                "idem": make_idem_record(
                    caller, idem_key, method, path, body_canon, err.status, body
                ),
            }
        )
        return JSONResponse(body, status_code=err.status)

    def check_stale_time(
        day: int,
        caller: Caller,
        idem_key: str,
        method: str,
        path: str,
        body_canon: str,
        min_day: int | None = None,
    ) -> JSONResponse | None:
        threshold = store.state.highest_accepted_day if min_day is None else min_day
        if day < threshold:
            return persist_refusal(
                caller,
                idem_key,
                method,
                path,
                body_canon,
                ApiError(
                    409,
                    "stale_time",
                    f"day {day} is earlier than minimum accepted day {threshold}",
                ),
            )
        return None

    def get_as_of_param(request: Request) -> int | None:
        vals = request.query_params.getlist("as_of")
        if len(vals) > 1:
            raise ApiError(422, "validation_failed", "duplicate as_of query parameter")
        return parse_as_of_param(
            vals[0] if vals else None,
            min_day=store.state.history_floor_day,
            max_day=store.state.highest_accepted_day,
        )

    def get_known_param(request: Request, as_of: int | None) -> int | None:
        vals = request.query_params.getlist("known")
        if len(vals) > 1:
            raise ApiError(422, "validation_failed", "duplicate known query parameter")
        return parse_known_param(
            vals[0] if vals else None,
            as_of=as_of,
            known_floor_day=store.state.known_floor_day,
            max_day=store.state.highest_accepted_day,
        )

    # ---- Health, Dashboard & Test endpoints ------------------------------------------

    async def health(_request: Request) -> Response:
        return JSONResponse({"status": "ok"}, status_code=200)

    async def dashboard(_request: Request) -> Response:
        return HTMLResponse(content=DASHBOARD_HTML, status_code=200)

    async def test_reset(request: Request) -> Response:
        raw = await request.body()
        parsed = parse_json_object(raw)
        validated = validate_reset_body(parsed)
        new_state = ExposureState.from_reset(validated)
        store.replace_state(new_state)
        return Response(status_code=204)

    async def test_export(_request: Request) -> Response:
        return JSONResponse(build_export_document(store.state), status_code=200)

    async def test_import(request: Request) -> Response:
        raw = await request.body()
        parsed = parse_json_object(raw)
        new_state = validate_import_document(parsed)
        store.replace_state(new_state)
        return Response(status_code=204)

    # ---- Operational endpoints -------------------------------------------------------

    async def post_tokens(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "ops")
        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_token_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        if "team_id" in validated and validated["team_id"] not in store.state.teams:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(404, "not_found", f"unknown team_id: {validated['team_id']!r}"),
            )
        if validated["token"] in store.state.seen_tokens:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "token_taken", "token is already held or was previously held"),
            )

        if "team_id" in validated:
            resp_body = {"token": {"team_id": validated["team_id"], "day": validated["day"]}}
        else:
            resp_body = {"token": {"role": validated["role"], "day": validated["day"]}}

        store.append_and_apply(
            {
                "op": "token",
                "data": validated,
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 200, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=200)

    async def post_releases(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "feed")
        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_release_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        eco = validated["ecosystem"]
        pkg = validated["package"]
        ver = validated["version"]
        ver_key = version_order(eco, ver)
        if ver_key in store.state.releases.get((eco, pkg), ()):
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "already_released", f"{eco}/{pkg} {ver} is already released"),
            )

        resp_body = {
            "release": {
                "ecosystem": eco,
                "package": pkg,
                "version": ver,
                "day": validated["day"],
                "requires": validated["requires"],
            }
        }
        store.append_and_apply(
            {
                "op": "release",
                "data": validated,
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 201, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=201)

    async def post_yanks(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "feed")
        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_yank_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        eco = validated["ecosystem"]
        pkg = validated["package"]
        ver = validated["version"]
        ver_key = version_order(eco, ver)
        rec = store.state.releases.get((eco, pkg), {}).get(ver_key)
        if rec is None:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "unknown_release", f"{eco}/{pkg} {ver} has not been released"),
            )
        if rec.yanked_day is not None:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "already_yanked", f"{eco}/{pkg} {rec.version_str} is already yanked"),
            )

        resp_body = {
            "yank": {
                "ecosystem": eco,
                "package": pkg,
                "version": rec.version_str,
                "day": validated["day"],
            }
        }
        store.append_and_apply(
            {
                "op": "yank",
                "data": {
                    "ecosystem": eco,
                    "package": pkg,
                    "version": rec.version_str,
                    "day": validated["day"],
                },
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 200, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=200)

    async def post_freezes(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_team_or_ops(caller)
        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_freeze_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        did = validated["deployment_id"]
        dep = store.state.deployments.get(did)
        if dep is None or (caller.kind == "team" and dep.team_id != caller.id):
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(404, "not_found", f"unknown deployment_id: {did!r}"),
            )

        resp_body = {"freeze": dict(validated)}
        store.append_and_apply(
            {
                "op": "freeze",
                "data": validated,
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 201, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=201)

    async def post_advisories(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "feed")
        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_advisory_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        aid = validated["advisory_id"]
        if aid in store.state.advisories:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "already_exists", f"advisory {aid!r} already exists"),
            )

        resp_body = {
            "advisory": {
                "advisory_id": aid,
                "ecosystem": validated["ecosystem"],
                "package": validated["package"],
                "ranges": validated["ranges"],
                "severity": validated["severity"],
                "likelihood": validated["likelihood"],
                "published_day": validated["day"],
                "exploited_day": None,
                "amended_day": None,
                "withdrawn_day": None,
            }
        }
        store.append_and_apply(
            {
                "op": "advisory",
                "data": validated,
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 201, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=201)

    async def post_advisory_amendment(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "feed")
        aid = request.path_params["advisory_id"]
        adv = store.state.advisories.get(aid)
        if adv is None:
            raise ApiError(404, "not_found", f"unknown advisory_id: {aid!r}")

        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_amendment_body(parsed, adv.ecosystem)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        if adv.withdrawn_day is not None:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "withdrawn", f"advisory {aid!r} has been withdrawn"),
            )

        adv_dict = adv.to_api_dict()
        if "ranges" in validated:
            adv_dict["ranges"] = validated["ranges"]
        if "severity" in validated:
            adv_dict["severity"] = validated["severity"]
        adv_dict["amended_day"] = validated["day"]
        resp_body = {"advisory": adv_dict}

        event_data: dict[str, Any] = {"advisory_id": aid, "day": validated["day"]}
        if "ranges" in validated:
            event_data["ranges"] = validated["ranges"]
        if "severity" in validated:
            event_data["severity"] = validated["severity"]

        store.append_and_apply(
            {
                "op": "amendment",
                "data": event_data,
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 200, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=200)

    async def post_advisory_withdrawal(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "feed")
        aid = request.path_params["advisory_id"]
        adv = store.state.advisories.get(aid)
        if adv is None:
            raise ApiError(404, "not_found", f"unknown advisory_id: {aid!r}")

        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_withdrawal_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        if adv.withdrawn_day is not None:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "withdrawn", f"advisory {aid!r} has already been withdrawn"),
            )

        adv_dict = adv.to_api_dict()
        adv_dict["withdrawn_day"] = validated["day"]
        resp_body = {"advisory": adv_dict}
        store.append_and_apply(
            {
                "op": "withdrawal",
                "data": {"advisory_id": aid, "day": validated["day"]},
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 200, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=200)

    async def post_advisory_exploited(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "feed")
        aid = request.path_params["advisory_id"]
        adv = store.state.advisories.get(aid)
        if adv is None:
            raise ApiError(404, "not_found", f"unknown advisory_id: {aid!r}")

        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_exploited_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        if adv.withdrawn_day is not None:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "withdrawn", f"advisory {aid!r} has been withdrawn"),
            )

        if adv.exploited_day is not None:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "already_exploited", f"advisory {aid!r} is already flagged exploited"),
            )

        since = validated.get("since", validated["day"])
        if since < adv.published_day:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(
                    409,
                    "before_publication",
                    f"since {since} is earlier than advisory publication day {adv.published_day}",
                ),
            )

        adv_dict = adv.to_api_dict()
        adv_dict["exploited_day"] = since
        resp_body = {"advisory": adv_dict}
        event_data: dict[str, Any] = {"advisory_id": aid, "day": validated["day"]}
        if "since" in validated:
            event_data["since"] = validated["since"]
        store.append_and_apply(
            {
                "op": "exploited",
                "data": event_data,
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 200, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=200)

    async def get_advisory(request: Request) -> Response:
        caller = authenticate(request)
        require_role(caller, "ops")
        aid = request.path_params["advisory_id"]
        adv = store.state.advisories.get(aid)
        if adv is None:
            raise ApiError(404, "not_found", f"unknown advisory_id: {aid!r}")
        return JSONResponse({"advisory": adv.to_api_dict()}, status_code=200)

    async def post_deployment_scan(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "scanner")
        did = request.path_params["deployment_id"]
        dep = store.state.deployments.get(did)
        if dep is None:
            raise ApiError(404, "not_found", f"unknown deployment_id: {did!r}")

        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_scan_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(
            validated["day"],
            caller,
            idem_key,
            "POST",
            path,
            body_canon,
            min_day=store.state.min_scan_day(),
        )
        if stale is not None:
            return stale

        for item in validated["packages"]:
            eco = item["ecosystem"]
            pkg = item["package"]
            ver = item["version"]
            if version_order(eco, ver) not in store.state.releases.get((eco, pkg), ()):
                return persist_refusal(
                    caller,
                    idem_key,
                    "POST",
                    path,
                    body_canon,
                    ApiError(409, "unknown_release", f"{eco}/{pkg} {ver} has not been released"),
                )

        sorted_pkgs = sorted(
            validated["packages"], key=lambda x: (x["ecosystem"], x["package"])
        )
        scan_day = validated["day"]
        if dep.last_scan_day is None or scan_day >= dep.last_scan_day:
            resp_pkgs = sorted_pkgs
            resp_last_scan_day = scan_day
        else:
            resp_pkgs = [
                {"ecosystem": eco, "package": pkg, "version": dep.packages[(eco, pkg)]}
                for eco, pkg in sorted(dep.packages)
            ]
            resp_last_scan_day = dep.last_scan_day

        resp_body = {
            "deployment": {
                "deployment_id": dep.deployment_id,
                "team_id": dep.team_id,
                "criticality": dep.criticality,
                "windows": list(dep.windows),
                "packages": resp_pkgs,
                "last_scan_day": resp_last_scan_day,
            }
        }
        store.append_and_apply(
            {
                "op": "scan",
                "data": {
                    "deployment_id": did,
                    "day": scan_day,
                    "packages": sorted_pkgs,
                },
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 200, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=200)

    async def get_deployment(request: Request) -> Response:
        caller = authenticate(request)
        require_team_or_ops(caller)
        did = request.path_params["deployment_id"]
        dep = store.state.deployments.get(did)
        if dep is None or (caller.kind == "team" and dep.team_id != caller.id):
            raise ApiError(404, "not_found", f"unknown deployment_id: {did!r}")
        as_of = get_as_of_param(request)
        if as_of is None or as_of == store.state.highest_accepted_day:
            payload = dep.to_api_dict()
        else:
            payload = dep.to_api_dict_at(as_of)
        return JSONResponse({"deployment": payload}, status_code=200)

    async def post_deployment_change(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "ops")
        did = request.path_params["deployment_id"]
        dep = store.state.deployments.get(did)
        if dep is None:
            raise ApiError(404, "not_found", f"unknown deployment_id: {did!r}")

        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_change_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        new_crit = validated.get("criticality", dep.criticality)
        new_wins = list(validated["windows"]) if "windows" in validated else list(dep.windows)
        resp_body = {
            "deployment": {
                "deployment_id": dep.deployment_id,
                "team_id": dep.team_id,
                "criticality": new_crit,
                "windows": new_wins,
                "packages": [
                    {"ecosystem": eco, "package": pkg, "version": dep.packages[(eco, pkg)]}
                    for eco, pkg in sorted(dep.packages)
                ],
                "last_scan_day": dep.last_scan_day,
            }
        }
        event_data: dict[str, Any] = {"deployment_id": did, "day": validated["day"]}
        if "criticality" in validated:
            event_data["criticality"] = validated["criticality"]
        if "windows" in validated:
            event_data["windows"] = validated["windows"]

        store.append_and_apply(
            {
                "op": "change",
                "data": event_data,
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 200, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=200)

    async def post_acceptances(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_team_or_ops(caller)
        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_acceptance_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        did = validated["deployment_id"]
        aid = validated["advisory_id"]
        dep = store.state.deployments.get(did)
        if dep is None or (caller.kind == "team" and dep.team_id != caller.id):
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(404, "not_found", f"unknown deployment_id: {did!r}"),
            )

        if aid not in store.state.exposures.get(did, ()):
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(
                    409,
                    "not_exposed",
                    f"deployment {did!r} has no open exposure to advisory {aid!r}",
                ),
            )

        resp_body = {
            "acceptance": {
                "deployment_id": did,
                "advisory_id": aid,
                "from": validated["day"],
                "until": validated["until"],
            }
        }
        store.append_and_apply(
            {
                "op": "acceptance",
                "data": validated,
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 201, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=201)

    async def get_exposures(request: Request) -> Response:
        caller = authenticate(request)
        require_team_or_ops(caller)

        qp = request.query_params
        dep_vals = qp.getlist("deployment_id")
        if len(dep_vals) > 1:
            raise ApiError(422, "validation_failed", "duplicate deployment_id query parameter")
        dep_id: str | None = dep_vals[0] if dep_vals else None

        eco_vals = qp.getlist("ecosystem")
        if len(eco_vals) > 1:
            raise ApiError(422, "validation_failed", "duplicate ecosystem query parameter")
        ecosystem = parse_ecosystem_param(eco_vals[0] if eco_vals else None)

        limit_vals = qp.getlist("limit")
        if len(limit_vals) > 1:
            raise ApiError(422, "validation_failed", "duplicate limit query parameter")
        limit = parse_limit_param(limit_vals[0] if limit_vals else None)

        after_vals = qp.getlist("after")
        if len(after_vals) > 1:
            raise ApiError(422, "validation_failed", "duplicate after query parameter")
        after = parse_after_param(after_vals[0] if after_vals else None)

        as_of = get_as_of_param(request)
        known = get_known_param(request, as_of)

        if dep_id is not None:
            dep = store.state.deployments.get(dep_id)
            if dep is None or (caller.kind == "team" and dep.team_id != caller.id):
                raise ApiError(404, "not_found", f"unknown deployment_id: {dep_id!r}")

        exposures, has_more = store.state.list_exposures(
            caller, dep_id, ecosystem, limit, after, as_of=as_of, known=known
        )
        return JSONResponse({"exposures": exposures, "has_more": has_more}, status_code=200)

    async def post_plans(request: Request) -> Response:
        raw = await request.body()
        caller = authenticate(request)
        require_role(caller, "ops")
        idem_key = get_idempotency_key(request)
        parsed = parse_json_object(raw)
        validated = validate_plan_body(parsed)
        body_canon = canonical_json(parsed)
        path = request.url.path

        replay = check_idempotency_replay(caller, idem_key, "POST", path, body_canon)
        if replay is not None:
            return replay
        stale = check_stale_time(validated["day"], caller, idem_key, "POST", path, body_canon)
        if stale is not None:
            return stale

        day = validated["day"]
        slots = validated["slots"]
        if day in store.state.plans:
            return persist_refusal(
                caller,
                idem_key,
                "POST",
                path,
                body_canon,
                ApiError(409, "already_planned", f"a plan already exists for day {day}"),
            )

        upgrades = compute_plan(store.state, day, slots)
        resp_body = {"plan": {"day": day, "slots": slots, "upgrades": upgrades}}
        store.append_and_apply(
            {
                "op": "plan",
                "data": {"day": day, "slots": slots, "upgrades": upgrades},
                "idem": make_idem_record(caller, idem_key, "POST", path, body_canon, 201, resp_body),
            }
        )
        return JSONResponse(resp_body, status_code=201)

    async def get_summary(request: Request) -> Response:
        caller = authenticate(request)
        require_role(caller, "ops")
        as_of = get_as_of_param(request)
        known = get_known_param(request, as_of)
        return JSONResponse(store.state.summary(as_of=as_of, known=known), status_code=200)

    # ---- Exception handlers ----------------------------------------------------------

    async def handle_api_error(_request: Request, exc: ApiError) -> Response:
        return JSONResponse(exc.to_body(), status_code=exc.status)

    async def handle_http_exception(_request: Request, exc: StarletteHTTPException) -> Response:
        if exc.status_code == 404:
            code = "not_found"
            msg = "not found"
        elif exc.status_code == 405:
            code = "method_not_allowed"
            msg = "method not allowed"
        else:
            code = "http_error"
            msg = str(exc.detail)
        return JSONResponse({"error": {"code": code, "message": msg}}, status_code=exc.status_code)

    async def handle_unexpected_error(_request: Request, _exc: Exception) -> Response:
        return JSONResponse(
            {"error": {"code": "internal_error", "message": "internal server error"}},
            status_code=500,
        )

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/dashboard", dashboard, methods=["GET"]),
        Route("/_test/reset", test_reset, methods=["POST"]),
        Route("/_test/export", test_export, methods=["GET"]),
        Route("/_test/import", test_import, methods=["POST"]),
        Route("/tokens", post_tokens, methods=["POST"]),
        Route("/releases", post_releases, methods=["POST"]),
        Route("/yanks", post_yanks, methods=["POST"]),
        Route("/freezes", post_freezes, methods=["POST"]),
        Route("/advisories", post_advisories, methods=["POST"]),
        Route("/advisories/{advisory_id}/amendments", post_advisory_amendment, methods=["POST"]),
        Route("/advisories/{advisory_id}/withdrawal", post_advisory_withdrawal, methods=["POST"]),
        Route("/advisories/{advisory_id}/exploited", post_advisory_exploited, methods=["POST"]),
        Route("/advisories/{advisory_id}", get_advisory, methods=["GET"]),
        Route("/deployments/{deployment_id}/scans", post_deployment_scan, methods=["POST"]),
        Route("/deployments/{deployment_id}/changes", post_deployment_change, methods=["POST"]),
        Route("/deployments/{deployment_id}", get_deployment, methods=["GET"]),
        Route("/acceptances", post_acceptances, methods=["POST"]),
        Route("/exposures", get_exposures, methods=["GET"]),
        Route("/plans", post_plans, methods=["POST"]),
        Route("/summary", get_summary, methods=["GET"]),
    ]

    app = Starlette(
        routes=routes,
        lifespan=lifespan,
        exception_handlers={
            ApiError: handle_api_error,
            StarletteHTTPException: handle_http_exception,
            Exception: handle_unexpected_error,
        },
    )
    app.router.redirect_slashes = False
    app.state.store = store
    return app


def app_factory() -> Starlette:
    return create_app()


app = create_app() if os.environ.get("EXPOSURE_NO_AUTO_APP") != "1" else None
