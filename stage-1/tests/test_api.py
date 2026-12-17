"""Comprehensive unit, adversarial contract, crash-recovery, and concurrency tests for Stage 1."""
from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

STAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_DIR))

from app.domain import ExposureState  # noqa: E402
from app.storage import PersistentStore  # noqa: E402
from app.strict_json import validate_reset_body  # noqa: E402

IMAGE_TAG = os.environ.get("EXPOSURE_TEST_IMAGE", "exposure-stage-1-dev")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_healthy(base_url: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Service at {base_url} did not become healthy within {timeout}s")


@pytest.fixture(scope="module")
def container_service():
    """Start the built Stage 1 Docker container with no outbound network (--network none? no, port mapped)."""
    port = _free_port()
    name = f"exposure-stage1-test-{uuid.uuid4().hex[:8]}"
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "-e",
        f"PORT={port}",
        "-p",
        f"127.0.0.1:{port}:{port}",
        IMAGE_TAG,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_healthy(base_url)
        yield {"base_url": base_url, "name": name, "port": port}
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


@pytest.fixture()
def client(container_service):
    with httpx.Client(base_url=container_service["base_url"], timeout=5.0) as c:
        yield c


def base_reset_body() -> dict[str, Any]:
    return {
        "teams": [
            {"team_id": "t1", "token": "tok-t1"},
            {"team_id": "t2", "token": "tok-t2"},
        ],
        "deployments": [
            {"deployment_id": "d1", "team_id": "t1", "criticality": 3, "windows": [3, 0]},
            {"deployment_id": "d2", "team_id": "t2", "criticality": 5, "windows": [0, 1, 2, 3, 4, 5, 6]},
        ],
        "feed_token": "tok-feed",
        "scanner_token": "tok-scanner",
        "ops_token": "tok-ops",
    }


def hdr(token: str, key: str | None = None) -> dict[str, str]:
    h = {"Authorization": f"Bearer {token}"}
    if key is not None:
        h["Idempotency-Key"] = key
    return h


def do_reset(client: httpx.Client, body: dict[str, Any] | None = None) -> None:
    r = client.post("/_test/reset", json=body or base_reset_body())
    assert r.status_code == 204
    assert r.content == b""


# ---- 1. Health, routing, reset validation --------------------------------------------


def test_health_and_routing_errors(client: httpx.Client) -> None:
    r = client.get("/health")
    assert r.status_code == 200

    # Trailing slash must not 307 redirect
    r = client.post("/releases/", content=b"{}", headers=hdr("tok-feed", "k1"))
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"

    # Unknown route returns JSON error
    r = client.get("/does-not-exist")
    assert r.status_code == 404
    assert "error" in r.json()

    # Wrong method returns JSON error
    r = client.delete("/health")
    assert r.status_code == 405
    assert "error" in r.json()


def test_reset_validation_does_not_mutate_existing_state(client: httpx.Client) -> None:
    do_reset(client)
    r = client.post("/releases", json={"package": "libz", "version": "1.0.0", "day": 2}, headers=hdr("tok-feed", "r1"))
    assert r.status_code == 201

    bad_bodies = [
        {},
        {**base_reset_body(), "extra": 1},
        {**base_reset_body(), "feed_token": "tok-ops"},  # duplicate token
        {**base_reset_body(), "teams": [{"team_id": "t1", "token": "tok-t1"}, {"team_id": "t1", "token": "tok-x"}]},
        {**base_reset_body(), "deployments": [{"deployment_id": "d1", "team_id": "unknown", "criticality": 3, "windows": [0]}]},
        {**base_reset_body(), "deployments": [{"deployment_id": "d1", "team_id": "t1", "criticality": 6, "windows": [0]}]},
        {**base_reset_body(), "deployments": [{"deployment_id": "d1", "team_id": "t1", "criticality": True, "windows": [0]}]},
        {**base_reset_body(), "deployments": [{"deployment_id": "d1", "team_id": "t1", "criticality": 3, "windows": []}]},
        {**base_reset_body(), "deployments": [{"deployment_id": "d1", "team_id": "t1", "criticality": 3, "windows": [1, 1]}]},
        {**base_reset_body(), "deployments": [{"deployment_id": "d1", "team_id": "t1", "criticality": 3, "windows": [7]}]},
    ]
    for bad in bad_bodies:
        resp = client.post("/_test/reset", json=bad)
        assert resp.status_code == 422, f"expected 422 for {bad}, got {resp.status_code}"
        assert resp.json()["error"]["code"] == "validation_failed"

    # Existing state still intact (day=2, libz 1.0.0 released)
    s = client.get("/summary", headers=hdr("tok-ops"))
    assert s.status_code == 200
    assert s.json()["day"] == 2


# ---- 2. Strict JSON parsing & regex/type validation ----------------------------------


def test_strict_json_and_field_validation(client: httpx.Client) -> None:
    do_reset(client)

    raw_bad_payloads = [
        b'{"package": "libz", "package": "libz", "version": "1.0.0", "day": 0}',  # duplicate key
        b'{"package": "libz", "version": "1.0.0", "day": NaN}',
        b'{"package": "libz", "version": "1.0.0", "day": Infinity}',
        b'{"package": "libz", "version": "1.0.0", "day": -Infinity}',
        b'["not", "an", "object"]',
        b'{invalid json',
        b'\xff\xfe',  # invalid UTF-8
        b'{"package": "libz", "version": "1.0.0", "day": true}',  # bool for int
        b'{"package": "libz", "version": "1.0.0", "day": 1.0}',   # float for int
        b'{"package": "libz", "version": "1.0.0", "day": -1}',    # negative day
        b'{"package": "libz", "version": "01.0.0", "day": 0}',    # leading zero
        b'{"package": "libz", "version": "1.0.0\\n", "day": 0}',  # trailing newline
        b'{"package": "libz", "version": "1000000000.0.0", "day": 0}',  # 10 digits
        b'{"package": "Libz", "version": "1.0.0", "day": 0}',     # uppercase package
        b'{"package": "-libz", "version": "1.0.0", "day": 0}',    # leading hyphen
        b'{"package": "libz", "version": "1.0.0", "day": 0, "extra": 1}',  # extra key
    ]
    for i, raw in enumerate(raw_bad_payloads):
        r = client.post(
            "/releases",
            content=raw,
            headers={**hdr("tok-feed", f"bad-{i}"), "Content-Type": "application/json"},
        )
        assert r.status_code == 422, f"payload #{i} {raw!r} got {r.status_code}: {r.text}"
        assert r.json()["error"]["code"] == "validation_failed"

    # Valid boundary version: 0.0.0 and 999999999.999999999.999999999
    r = client.post("/releases", json={"package": "lib0", "version": "0.0.0", "day": 0}, headers=hdr("tok-feed", "v0"))
    assert r.status_code == 201
    r = client.post(
        "/releases",
        json={"package": "lib0", "version": "999999999.999999999.999999999", "day": 0},
        headers=hdr("tok-feed", "vmax"),
    )
    assert r.status_code == 201

    # Invalid Idempotency-Key (missing, empty, 201 chars)
    r = client.post("/releases", json={"package": "lib0", "version": "1.0.0", "day": 0}, headers=hdr("tok-feed"))
    assert r.status_code == 422
    r = client.post("/releases", json={"package": "lib0", "version": "1.0.0", "day": 0}, headers=hdr("tok-feed", ""))
    assert r.status_code == 422
    r = client.post("/releases", json={"package": "lib0", "version": "1.0.0", "day": 0}, headers=hdr("tok-feed", "x" * 201))
    assert r.status_code == 422
    # Length 200 is valid
    r = client.post("/releases", json={"package": "lib0", "version": "1.0.0", "day": 0}, headers=hdr("tok-feed", "x" * 200))
    assert r.status_code == 201


# ---- 3. Exact §4 Check Precedence Order ----------------------------------------------


def test_exact_check_precedence_order(client: httpx.Client) -> None:
    do_reset(client)

    # 1 (401) beats 2 (403), 3 (404), 4 (422)
    r = client.post("/deployments/no-such-dep/scans", content=b"bad", headers=hdr("bad-tok"))
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthenticated"

    # 2 (403) beats 3 (404) and 4 (422)
    r = client.post("/deployments/no-such-dep/scans", content=b"bad", headers=hdr("tok-feed"))
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "forbidden"

    # 3 (404) beats 4 (422 missing Idempotency-Key + malformed JSON)
    r = client.post("/deployments/no-such-dep/scans", content=b"bad", headers=hdr("tok-scanner"))
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"

    # Team reading another team's deployment is 404, not 403
    r = client.get("/deployments/d2", headers=hdr("tok-t1"))
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"
    r = client.get("/exposures", params={"deployment_id": "d2"}, headers=hdr("tok-t1"))
    assert r.status_code == 404

    # 4 (422) beats 5 (repeated key) and does NOT pollute idempotency key
    r = client.post("/releases", json={"package": "libz", "version": "1.0.0", "day": 5}, headers=hdr("tok-feed", "k-ok"))
    assert r.status_code == 201
    # Bad body with already-used key k-ok -> 422, not 409 idempotency_key_reuse
    r = client.post("/releases", json={"package": "INVALID!", "version": "1.0.0", "day": 1}, headers=hdr("tok-feed", "k-ok"))
    assert r.status_code == 422

    # 5 (idempotency replay) beats 6 (stale_time)
    r = client.post("/releases", json={"package": "libz", "version": "1.1.0", "day": 10}, headers=hdr("tok-feed", "k-day10"))
    assert r.status_code == 201
    # Replay day-5 request now that highest_accepted_day == 10
    r = client.post("/releases", json={"package": "libz", "version": "1.0.0", "day": 5}, headers=hdr("tok-feed", "k-ok"))
    assert r.status_code == 201
    assert r.json() == {"release": {"package": "libz", "version": "1.0.0", "day": 5}}

    # 5 (idempotency_key_reuse) beats 6 (stale_time)
    r = client.post("/releases", json={"package": "libz", "version": "1.2.0", "day": 1}, headers=hdr("tok-feed", "k-ok"))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "idempotency_key_reuse"

    # 6 (stale_time) beats 7 (already_released / unknown_team)
    r = client.post("/releases", json={"package": "libz", "version": "1.0.0", "day": 9}, headers=hdr("tok-feed", "k-stale-dup"))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "stale_time"
    # Retry of refusal replays verbatim!
    r2 = client.post("/releases", json={"package": "libz", "version": "1.0.0", "day": 9}, headers=hdr("tok-feed", "k-stale-dup"))
    assert r2.status_code == 409
    assert r2.json() == r.json()

    # Step 7 on POST /tokens (unknown team_id in body -> 404 after stale_time)
    r = client.post("/tokens", json={"team_id": "no-such-team", "token": "new-tok-1", "day": 9}, headers=hdr("tok-ops", "k-tok-stale"))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "stale_time"
    r = client.post("/tokens", json={"team_id": "no-such-team", "token": "new-tok-1", "day": 10}, headers=hdr("tok-ops", "k-tok-404"))
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"
    # Failed request did not raise highest_accepted_day nor consume "new-tok-1"
    r = client.post("/tokens", json={"team_id": "t1", "token": "new-tok-1", "day": 10}, headers=hdr("tok-ops", "k-tok-ok"))
    assert r.status_code == 200
    assert r.json() == {"token": {"team_id": "t1", "day": 10}}


# ---- 4. Lifecycle, Exposures, Rule 4 Edge Cases, Changes, Pagination -----------------


def test_exposures_lifecycle_changes_and_pagination(client: httpx.Client) -> None:
    do_reset(client)

    # Check windows order preservation before any scan
    d1 = client.get("/deployments/d1", headers=hdr("tok-t1")).json()["deployment"]
    assert d1["windows"] == [3, 0]
    assert d1["packages"] == []
    assert d1["last_scan_day"] is None

    # Release versions 1.0.0, 1.1.0, 1.9.0, 1.10.0 (numeric version ordering!)
    for i, v in enumerate(["1.0.0", "1.1.0", "1.9.0", "1.10.0"]):
        r = client.post("/releases", json={"package": "libz", "version": v, "day": 0}, headers=hdr("tok-feed", f"rel-{i}"))
        assert r.status_code == 201

    # Advisory with null introduced/fixed & ranges
    # A-all: covers ALL versions (introduced=null, fixed=null) -> severity 0!
    r = client.post(
        "/advisories",
        json={
            "advisory_id": "A-sev0",
            "package": "libz",
            "ranges": [{"introduced": None, "fixed": "1.10.0"}],
            "severity": 0,
            "likelihood": 0,
            "day": 0,
        },
        headers=hdr("tok-feed", "adv-0"),
    )
    assert r.status_code == 201

    # A-crit: severity 95 -> fix_by = opened_day + 7, covers [1.0.0, 1.10.0)
    r = client.post(
        "/advisories",
        json={
            "advisory_id": "A-crit",
            "package": "libz",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.10.0"}],
            "severity": 95,
            "likelihood": 500,
            "day": 0,
        },
        headers=hdr("tok-feed", "adv-1"),
    )
    assert r.status_code == 201

    # Reject invalid range introduced >= fixed
    r = client.post(
        "/advisories",
        json={
            "advisory_id": "A-bad",
            "package": "libz",
            "ranges": [{"introduced": "1.10.0", "fixed": "1.9.0"}],
            "severity": 50,
            "likelihood": 100,
            "day": 0,
        },
        headers=hdr("tok-feed", "adv-bad"),
    )
    assert r.status_code == 422

    # Scan d1 on day 1 with libz 1.0.0 -> opens A-crit (fix_by=8) and A-sev0 (fix_by=181)
    r = client.post(
        "/deployments/d1/scans",
        json={"day": 1, "packages": [{"package": "libz", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "scan-1"),
    )
    assert r.status_code == 200

    # Scan d1 on day 3 with libz 1.1.0 (STILL in range!) -> version updates, opened_day & fix_by UNCHANGED!
    r = client.post(
        "/deployments/d1/scans",
        json={"day": 3, "packages": [{"package": "libz", "version": "1.1.0"}]},
        headers=hdr("tok-scanner", "scan-2"),
    )
    assert r.status_code == 200
    exps = client.get("/exposures", headers=hdr("tok-t1")).json()["exposures"]
    assert len(exps) == 2
    by_aid = {e["advisory_id"]: e for e in exps}
    assert by_aid["A-crit"]["version"] == "1.1.0"
    assert by_aid["A-crit"]["opened_day"] == 1
    assert by_aid["A-crit"]["fix_by"] == 8
    assert by_aid["A-crit"]["overdue"] is False

    # Change d1 criticality to 5 and windows to [4, 2] on day 8 -> fix_by must NOT move; day == fix_by is NOT overdue!
    r = client.post(
        "/deployments/d1/changes",
        json={"day": 8, "criticality": 5, "windows": [4, 2]},
        headers=hdr("tok-ops", "chg-1"),
    )
    assert r.status_code == 200
    assert r.json()["deployment"]["windows"] == [4, 2]
    assert r.json()["deployment"]["criticality"] == 5

    s8 = client.get("/summary", headers=hdr("tok-ops")).json()
    assert s8 == {"day": 8, "open_exposures": 2, "overdue": 0, "exploited_open": 0, "risk": 5 * 95}

    # Exploit A-crit on day 9 -> now overdue (9 > 8 -> 5x) AND exploited (10x) -> 50x!
    r = client.post("/advisories/A-crit/exploited", json={"day": 9}, headers=hdr("tok-feed", "exp-1"))
    assert r.status_code == 200
    assert r.json()["advisory"]["exploited_day"] == 9
    # Double exploit -> 409 already_exploited
    r = client.post("/advisories/A-crit/exploited", json={"day": 9}, headers=hdr("tok-feed", "exp-2"))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "already_exploited"

    s9 = client.get("/summary", headers=hdr("tok-ops")).json()
    assert s9 == {"day": 9, "open_exposures": 2, "overdue": 1, "exploited_open": 1, "risk": 5 * 95 * 10 * 5}

    # Pagination check on GET /exposures
    p1 = client.get("/exposures", params={"limit": 1}, headers=hdr("tok-ops")).json()
    assert len(p1["exposures"]) == 1
    assert p1["has_more"] is True
    cursor = f"{p1['exposures'][0]['deployment_id']}/{p1['exposures'][0]['advisory_id']}"
    p2 = client.get("/exposures", params={"limit": 1, "after": cursor}, headers=hdr("tok-ops")).json()
    assert len(p2["exposures"]) == 1
    assert p2["has_more"] is False
    assert p1["exposures"][0]["advisory_id"] == "A-crit"
    assert p2["exposures"][0]["advisory_id"] == "A-sev0"

    # Bad query params on GET /exposures
    for bad_q in [
        {"limit": "0"},
        {"limit": "501"},
        {"limit": "-5"},
        {"limit": "abc"},
        {"after": "noslash"},
        {"after": "d1/a1/extra"},
        {"after": "bad!id/A1"},
        {"after": "d1/"},
    ]:
        r = client.get("/exposures", params=bad_q, headers=hdr("tok-ops"))
        assert r.status_code == 422, f"expected 422 for {bad_q}"

    # Rule 4 edge case: close A-crit by scanning d1 to 1.10.0, then scan d2 to 1.0.0 with ONLY a severity-0 exposure!
    r = client.post(
        "/deployments/d1/scans",
        json={"day": 9, "packages": []},
        headers=hdr("tok-scanner", "scan-clear-d1"),
    )
    assert r.status_code == 200
    # Add lib0 advisory of severity 0 on d2
    r = client.post("/releases", json={"package": "lib0", "version": "1.0.0", "day": 9}, headers=hdr("tok-feed", "r-l0-1"))
    assert r.status_code == 201
    r = client.post("/releases", json={"package": "lib0", "version": "2.0.0", "day": 9}, headers=hdr("tok-feed", "r-l0-2"))
    assert r.status_code == 201
    r = client.post(
        "/advisories",
        json={
            "advisory_id": "A-zero-only",
            "package": "lib0",
            "ranges": [{"introduced": "1.0.0", "fixed": "2.0.0"}],
            "severity": 0,
            "likelihood": 0,
            "day": 9,
        },
        headers=hdr("tok-feed", "adv-zero"),
    )
    assert r.status_code == 201
    r = client.post(
        "/deployments/d2/scans",
        json={"day": 9, "packages": [{"package": "lib0", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "scan-d2"),
    )
    assert r.status_code == 200

    # Plan on day 9 with slots=5 MUST close A-zero-only (Rule 4!) and MUST NOT modify d2
    plan_resp = client.post("/plans", json={"day": 9, "slots": 5}, headers=hdr("tok-ops", "plan-9"))
    assert plan_resp.status_code == 201
    upgrades = plan_resp.json()["plan"]["upgrades"]
    assert upgrades == [{"deployment_id": "d2", "package": "lib0", "version": "2.0.0"}]
    # Rule 1: d2 still runs 1.0.0!
    d2 = client.get("/deployments/d2", headers=hdr("tok-ops")).json()["deployment"]
    assert d2["packages"] == [{"package": "lib0", "version": "1.0.0"}]
    # Duplicate plan on day 9 -> 409 already_planned
    r = client.post("/plans", json={"day": 9, "slots": 5}, headers=hdr("tok-ops", "plan-9-dup"))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "already_planned"
    # Plan with slots=0 on day 10 -> empty upgrades
    r = client.post("/plans", json={"day": 10, "slots": 0}, headers=hdr("tok-ops", "plan-10"))
    assert r.status_code == 201
    assert r.json()["plan"]["upgrades"] == []


# ---- 5. Token rotation, idempotency across rotation, export/import, SIGKILL ----------


def test_token_rotation_export_import_and_sigkill_durability(
    container_service, client: httpx.Client
) -> None:
    do_reset(client)

    # Feed publishes release with key "shared-key"
    r1 = client.post(
        "/releases",
        json={"package": "liba", "version": "1.0.0", "day": 5},
        headers=hdr("tok-feed", "shared-key"),
    )
    assert r1.status_code == 201

    # Ops can use the SAME Idempotency-Key ("shared-key") independently!
    r_rot = client.post(
        "/tokens",
        json={"role": "feed", "token": "tok-feed-v2", "day": 6},
        headers=hdr("tok-ops", "shared-key"),
    )
    assert r_rot.status_code == 200
    assert r_rot.json() == {"token": {"role": "feed", "day": 6}}

    # Old feed token is now 401
    r_old = client.post(
        "/releases",
        json={"package": "liba", "version": "1.0.0", "day": 5},
        headers=hdr("tok-feed", "shared-key"),
    )
    assert r_old.status_code == 401

    # Reusing old token for anyone is 409 token_taken
    r_taken = client.post(
        "/tokens",
        json={"role": "scanner", "token": "tok-feed", "day": 6},
        headers=hdr("tok-ops", "tok-reuse-old"),
    )
    assert r_taken.status_code == 409
    assert r_taken.json()["error"]["code"] == "token_taken"

    # New feed token replays "shared-key" from BEFORE rotation (even though day 5 < 6)!
    r_replay = client.post(
        "/releases",
        json={"package": "liba", "version": "1.0.0", "day": 5},
        headers=hdr("tok-feed-v2", "shared-key"),
    )
    assert r_replay.status_code == 201
    assert r_replay.json() == r1.json()

    # Export state
    exp_resp = client.get("/_test/export")
    assert exp_resp.status_code == 200
    exported = exp_resp.json()

    # Invalid imports must 422 and change NOTHING
    tampered = copy.deepcopy(exported)
    tampered["state"]["highest_accepted_day"] = 999
    for bad_imp in [
        {},
        {"format": "wrong", "checksum": "0" * 64, "state": {}},
        tampered,
        {**exported, "checksum": "0" * 64},
    ]:
        ri = client.post("/_test/import", json=bad_imp)
        assert ri.status_code == 422
        assert ri.json()["error"]["code"] == "validation_failed"

    # Reset to blank, then import exported snapshot
    do_reset(client)
    assert client.get("/summary", headers=hdr("tok-ops")).json()["day"] == 0
    ri = client.post("/_test/import", json=exported)
    assert ri.status_code == 204
    assert client.get("/summary", headers=hdr("tok-ops")).json()["day"] == 6
    # Replay still works after import!
    r_replay2 = client.post(
        "/releases",
        json={"package": "liba", "version": "1.0.0", "day": 5},
        headers=hdr("tok-feed-v2", "shared-key"),
    )
    assert r_replay2.status_code == 201
    assert r_replay2.json() == r1.json()

    # Add one more WAL-logged release, then SIGKILL the container and restart it!
    r_wal = client.post(
        "/releases",
        json={"package": "liba", "version": "2.0.0", "day": 7},
        headers=hdr("tok-feed-v2", "wal-key"),
    )
    assert r_wal.status_code == 201

    name = container_service["name"]
    subprocess.run(["docker", "kill", "-s", "KILL", name], check=True, capture_output=True)
    subprocess.run(["docker", "start", name], check=True, capture_output=True)
    _wait_healthy(container_service["base_url"])

    with httpx.Client(base_url=container_service["base_url"], timeout=5.0) as c2:
        assert c2.get("/summary", headers=hdr("tok-ops")).json()["day"] == 7
        # Rotated token + pre-import idempotency + WAL idempotency all survive SIGKILL!
        r_post_kill = c2.post(
            "/releases",
            json={"package": "liba", "version": "2.0.0", "day": 7},
            headers=hdr("tok-feed-v2", "wal-key"),
        )
        assert r_post_kill.status_code == 201
        assert r_post_kill.json() == r_wal.json()
        # Refusal record also survived export/import + SIGKILL
        r_ref_replay = c2.post(
            "/tokens",
            json={"role": "scanner", "token": "tok-feed", "day": 6},
            headers=hdr("tok-ops", "tok-reuse-old"),
        )
        assert r_ref_replay.status_code == 409
        assert r_ref_replay.json()["error"]["code"] == "token_taken"


# ---- 6. Unit test for WAL trailing corruption recovery -------------------------------


def test_wal_partial_tail_truncation_recovery() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = PersistentStore(tmp, fsync=True)
        store.replace_state(ExposureState.from_reset(validate_reset_body(base_reset_body())))
        store.append_and_apply(
            {
                "op": "release",
                "data": {"package": "libz", "version": "1.0.0", "day": 3},
                "idem": {
                    "caller_key": "role:feed",
                    "key": "k1",
                    "method": "POST",
                    "path": "/releases",
                    "body_canonical": '{"day":3,"package":"libz","version":"1.0.0"}',
                    "status": 201,
                    "response": {"release": {"package": "libz", "version": "1.0.0", "day": 3}},
                },
            }
        )
        wal_path = Path(tmp) / f"wal.{store.epoch}.log"
        valid_size = wal_path.stat().st_size
        store.close()

        # Simulate SIGKILL mid-write by appending corrupt/truncated bytes
        with open(wal_path, "ab") as fp:
            fp.write(b"\x00\x00\x00\x50\xde\xad\xbe\xefpartial-json")

        # Reload store: must recover valid record and truncate corrupt tail
        recovered = PersistentStore(tmp, fsync=True)
        assert recovered.state.highest_accepted_day == 3
        assert "1.0.0" in recovered.state.releases.get("libz", {})
        assert recovered.state.lookup_idempotency("role:feed", "k1") is not None
        assert wal_path.stat().st_size == valid_size
        recovered.close()


# ---- 7. 50-Request Concurrency & Latency Test ----------------------------------------


def test_50_concurrent_requests_linearizable_and_fast(container_service, client: httpx.Client) -> None:
    do_reset(client)
    base_url = container_service["base_url"]

    # Seed releases
    for i in range(10):
        r = client.post(
            "/releases",
            json={"package": f"pkg{i}", "version": "1.0.0", "day": 0},
            headers=hdr("tok-feed", f"seed-r-{i}"),
        )
        assert r.status_code == 201

    # 50 concurrent requests: 25 identical plan requests with DIFFERENT keys (exactly 1 -> 201, 24 -> 409)
    # + 25 concurrent identical retry requests with SAME key (all 25 -> 201!)
    def fire_unique_plan(idx: int) -> tuple[int, float]:
        t0 = time.perf_counter()
        with httpx.Client(base_url=base_url, timeout=5.0) as c:
            r = c.post(
                "/plans",
                json={"day": 1, "slots": 10},
                headers=hdr("tok-ops", f"conc-plan-{idx}"),
            )
        return r.status_code, (time.perf_counter() - t0) * 1000.0

    def fire_same_key_release(_idx: int) -> tuple[int, float]:
        t0 = time.perf_counter()
        with httpx.Client(base_url=base_url, timeout=5.0) as c:
            r = c.post(
                "/releases",
                json={"package": "pkg0", "version": "2.0.0", "day": 1},
                headers=hdr("tok-feed", "conc-same-key"),
            )
        return r.status_code, (time.perf_counter() - t0) * 1000.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=50) as pool:
        futs_plan = [pool.submit(fire_unique_plan, i) for i in range(25)]
        futs_rel = [pool.submit(fire_same_key_release, i) for i in range(25)]
        plan_res = [f.result() for f in futs_plan]
        rel_res = [f.result() for f in futs_rel]

    plan_codes = [code for code, _ in plan_res]
    rel_codes = [code for code, _ in rel_res]
    latencies = sorted(ms for _, ms in plan_res + rel_res)

    assert plan_codes.count(201) == 1
    assert plan_codes.count(409) == 24
    assert all(c == 201 for c in rel_codes)
    assert latencies[-1] < 1000.0, f"max latency {latencies[-1]:.1f}ms exceeded 1000ms"


def test_fix_by_bands_reopening_and_partial_changes(client: httpx.Client) -> None:
    do_reset(client)

    for i, v in enumerate(["1.0.0", "1.5.0", "2.0.0", "2.5.0", "3.0.0"]):
        r = client.post(
            "/releases",
            json={"package": "libm", "version": v, "day": 0},
            headers=hdr("tok-feed", f"mrel-{i}"),
        )
        assert r.status_code == 201

    # Test exact boundary severities: 39 (+180), 40 (+90), 69 (+90), 70 (+30), 89 (+30), 90 (+7)
    bands = [
        ("B39", 39, 180),
        ("B40", 40, 90),
        ("B69", 69, 90),
        ("B70", 70, 30),
        ("B89", 89, 30),
        ("B90", 90, 7),
    ]
    for aid, sev, _delta in bands:
        r = client.post(
            "/advisories",
            json={
                "advisory_id": aid,
                "package": "libm",
                "ranges": [
                    {"introduced": "1.0.0", "fixed": "1.5.0"},
                    {"introduced": "2.0.0", "fixed": "2.5.0"},
                ],
                "severity": sev,
                "likelihood": 100,
                "day": 2,
            },
            headers=hdr("tok-feed", f"adv-{aid}"),
        )
        assert r.status_code == 201

    # Scan with an unknown release must 409 and NOT change packages or last_scan_day
    r = client.post(
        "/deployments/d1/scans",
        json={
            "day": 3,
            "packages": [
                {"package": "libm", "version": "1.0.0"},
                {"package": "libm-missing", "version": "1.0.0"},
            ],
        },
        headers=hdr("tok-scanner", "bad-scan"),
    )
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "unknown_release"
    assert client.get("/deployments/d1", headers=hdr("tok-ops")).json()["deployment"]["last_scan_day"] is None

    # Scan d1 on day 4 at 1.0.0 -> opens all 6 advisories
    r = client.post(
        "/deployments/d1/scans",
        json={"day": 4, "packages": [{"package": "libm", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "scan-open"),
    )
    assert r.status_code == 200
    exps = {e["advisory_id"]: e for e in client.get("/exposures", headers=hdr("tok-t1")).json()["exposures"]}
    for aid, _sev, delta in bands:
        assert exps[aid]["opened_day"] == 4
        assert exps[aid]["fix_by"] == 4 + delta

    # Scan d1 on day 5 to 2.0.0 (different range of SAME advisories, still continuously exposed!)
    # Spec §1 Rule 2 & §9: stays open with SAME opened_day=4 and SAME fix_by!
    r = client.post(
        "/deployments/d1/scans",
        json={"day": 5, "packages": [{"package": "libm", "version": "2.0.0"}]},
        headers=hdr("tok-scanner", "scan-stay"),
    )
    assert r.status_code == 200
    exps = {e["advisory_id"]: e for e in client.get("/exposures", headers=hdr("tok-t1")).json()["exposures"]}
    for aid, _sev, delta in bands:
        assert exps[aid]["version"] == "2.0.0"
        assert exps[aid]["opened_day"] == 4
        assert exps[aid]["fix_by"] == 4 + delta

    # Scan d1 on day 6 to 1.5.0 (safe gap between the two ranges) -> closes all 6
    r = client.post(
        "/deployments/d1/scans",
        json={"day": 6, "packages": [{"package": "libm", "version": "1.5.0"}]},
        headers=hdr("tok-scanner", "scan-close"),
    )
    assert r.status_code == 200
    assert client.get("/exposures", headers=hdr("tok-t1")).json()["exposures"] == []

    # Scan d1 on day 10 back to 1.0.0 -> NEW exposures with opened_day=10!
    r = client.post(
        "/deployments/d1/scans",
        json={"day": 10, "packages": [{"package": "libm", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "scan-reopen"),
    )
    assert r.status_code == 200
    exps = {e["advisory_id"]: e for e in client.get("/exposures", headers=hdr("tok-t1")).json()["exposures"]}
    for aid, _sev, delta in bands:
        assert exps[aid]["opened_day"] == 10
        assert exps[aid]["fix_by"] == 10 + delta

    # Cursor pagination with nonexistent IDs in `after`
    p = client.get("/exposures", params={"after": "d1/B60"}, headers=hdr("tok-t1")).json()
    assert [e["advisory_id"] for e in p["exposures"]] == ["B69", "B70", "B89", "B90"]

    # Partial deployment changes (criticality-only, then windows-only) & invalid empty change
    r = client.post("/deployments/d1/changes", json={"day": 10}, headers=hdr("tok-ops", "chg-empty"))
    assert r.status_code == 422
    r = client.post("/deployments/d1/changes", json={"day": 10, "criticality": 2}, headers=hdr("tok-ops", "chg-c"))
    assert r.status_code == 200
    assert r.json()["deployment"]["criticality"] == 2
    assert r.json()["deployment"]["windows"] == [3, 0]
    r = client.post("/deployments/d1/changes", json={"day": 10, "windows": [6, 2]}, headers=hdr("tok-ops", "chg-w"))
    assert r.status_code == 200
    assert r.json()["deployment"]["criticality"] == 2
    assert r.json()["deployment"]["windows"] == [6, 2]

    # POST /tokens rejects role="ops", both role+team_id, neither
    for i, bad_tok in enumerate([
        {"role": "ops", "token": "t-new", "day": 10},
        {"role": "feed", "team_id": "t1", "token": "t-new", "day": 10},
        {"token": "t-new", "day": 10},
    ]):
        r = client.post("/tokens", json=bad_tok, headers=hdr("tok-ops", f"bad-tok-{i}"))
        assert r.status_code == 422

