"""Comprehensive unit, adversarial contract, upgrade, dashboard, crash-recovery, and concurrency tests for Stage 4."""
from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import re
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
from app.storage import (  # noqa: E402
    EXPORT_FORMAT_V1,
    EXPORT_FORMAT_V2,
    EXPORT_FORMAT_V3,
    EXPORT_FORMAT_V4,
    PersistentStore,
    compute_export_checksum,
)
from app.strict_json import validate_reset_body  # noqa: E402
from app.versions import same_version, version_order  # noqa: E402

IMAGE_TAG = os.environ.get("EXPOSURE_TEST_IMAGE", "exposure-stage-4")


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
    """Start the built Stage 4 Docker container."""
    port = _free_port()
    name = f"exposure-stage4-test-{uuid.uuid4().hex[:8]}"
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
            {"deployment_id": "d3", "team_id": "t1", "criticality": 2, "windows": [0, 1, 2, 3, 4, 5, 6]},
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


# ---- 1. Unit tests for all 4 version grammars, ordering, and equivalence -------------


def test_version_grammars_orders_and_equivalences() -> None:
    # plain
    assert version_order("plain", "0.0.0") < version_order("plain", "0.0.1")
    assert version_order("plain", "1.9.0") < version_order("plain", "1.10.0")
    assert version_order("plain", "999999999.999999999.999999999") > version_order("plain", "999999999.999999998.0")
    for bad in ["01.0.0", "1.0", "1.0.0.0", "1.0.0-alpha", "1000000000.0.0", "", "1.0.0\n"]:
        with pytest.raises(ValueError):
            version_order("plain", bad)

    # wren: numeric pre-release > alphanumeric; build metadata ignored; shorter prefix older
    wren_chain = [
        "1.0.0-alpha",
        "1.0.0-alpha.beta",
        "1.0.0-alpha.1",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0-0",
        "1.0.0-1",
        "1.0.0-2",
        "1.0.0-10",
        "1.0.0",
        "1.0.1",
    ]
    for a, b in zip(wren_chain, wren_chain[1:]):
        assert version_order("wren", a) < version_order("wren", b), f"wren order failed: {a} < {b}"

    assert same_version("wren", "1.4.0", "1.4.0+exp.7")
    assert same_version("wren", "1.4.0-rc.2+001", "1.4.0-rc.2+build.99")
    assert not same_version("wren", "1.4.0-rc.2", "1.4.0-rc.02-a")
    for bad in ["1.0.0-01", "1.0.0-", "1.0.0+", "1.0.0-a..b", "1.0.0+a..b", "1.0.0-" + "a" * 60]:
        with pytest.raises(ValueError):
            version_order("wren", bad)

    # heron: epoch, 1-5 release nums (trailing zeros equal), .dev < a < b < rc < none < .post
    heron_chain = [
        "0.9",
        "1.0.dev0",
        "1.0.dev1",
        "1.0a0",
        "1.0a2",
        "1.0b1",
        "1.0rc0",
        "1.0rc1",
        "1.0",
        "1.0.post0",
        "1.0.post2",
        "1.0.0.0.1",
        "2",
        "1!0.1.dev0",
        "1!0.1",
    ]
    for a, b in zip(heron_chain, heron_chain[1:]):
        assert version_order("heron", a) < version_order("heron", b), f"heron order failed: {a} < {b}"

    assert same_version("heron", "2.0", "2.0.0")
    assert same_version("heron", "2.0", "0!2.0.0.0.0")
    assert same_version("heron", "0!1.2rc0", "1.2.0rc0")
    for bad in ["1.2.3.4.5.6", "1.0.a1", "1.0post1", "1.0a1.post1", "01!1.0", "1.01", "1.0a01"]:
        with pytest.raises(ValueError):
            version_order("heron", bad)

    # crane: epoch, alternating non-digit/digit runs, ~ < end < letters < . < +, missing rev == 0
    crane_chain = [
        "1.0~~",
        "1.0~",
        "1.0~a",
        "1.0~rc1",
        "1.0~rc2",
        "1.0-0~1",
        "1.0",
        "1.0-1",
        "1.0-2",
        "1.0-10",
        "1.0a",
        "1.0.0",
        "1.0+dfsg.1",
        "1.2",
        "1.10",
        "2:0.1",
    ]
    for a, b in zip(crane_chain, crane_chain[1:]):
        assert version_order("crane", a) < version_order("crane", b), f"crane order failed: {a} < {b}"

    assert same_version("crane", "1.2", "0:1.2-0")
    assert same_version("crane", "1.02-00", "1.2")
    assert same_version("crane", "1.0~0", "1.0~")
    assert same_version("crane", "1.0a0", "1.0a")
    for bad in ["a1.0", "01:1.0", ":1.0", "1.0-", "1.0-1-2", "1:2:3", "1.0000000000", "1.0_1"]:
        with pytest.raises(ValueError):
            version_order("crane", bad)

    # Max length 64 check
    assert len("1.0.0+" + "a" * 58) == 64
    version_order("wren", "1.0.0+" + "a" * 58)
    with pytest.raises(ValueError):
        version_order("wren", "1.0.0+" + "a" * 59)


# ---- 2. Health, routing, reset validation & strict JSON ------------------------------


def test_health_and_routing_errors(client: httpx.Client) -> None:
    r = client.get("/health")
    assert r.status_code == 200

    # Trailing slash must not 307 redirect
    r = client.post("/releases/", content=b"{}", headers=hdr("tok-feed", "k1"))
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"

    r = client.get("/does-not-exist")
    assert r.status_code == 404

    r = client.delete("/health")
    assert r.status_code == 405


def test_strict_json_and_ecosystem_validation(client: httpx.Client) -> None:
    do_reset(client)

    raw_bad = [
        b'{"package": "libz", "package": "libz", "version": "1.0.0", "day": 0}',
        b'{"package": "libz", "version": "1.0.0", "day": NaN}',
        b'{"package": "libz", "version": "1.0.0", "day": true}',
        b'{"ecosystem": "unknown", "package": "libz", "version": "1.0.0", "day": 0}',
        b'{"ecosystem": "plain", "package": "libz", "version": "1.0", "day": 0}',
        b'{"ecosystem": "heron", "package": "libz", "version": "1.0.0.0.0.0", "day": 0}',
        b'{"ecosystem": "wren", "package": "libz", "version": "1.0.0-01", "day": 0}',
        b'{"ecosystem": "crane", "package": "libz", "version": "a1.0", "day": 0}',
    ]
    for i, raw in enumerate(raw_bad):
        r = client.post(
            "/releases",
            content=raw,
            headers={**hdr("tok-feed", f"bad-{i}"), "Content-Type": "application/json"},
        )
        assert r.status_code == 422, f"payload #{i} got {r.status_code}: {r.text}"
        assert r.json()["error"]["code"] == "validation_failed"

    # Bad ecosystem filter on GET /exposures
    r = client.get("/exposures", params={"ecosystem": "bogus"}, headers=hdr("tok-ops"))
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_failed"


# ---- 3. Ecosystems isolation, semantic equivalence, original spelling preservation ---


def test_ecosystems_isolation_equivalence_and_spelling(client: httpx.Client) -> None:
    do_reset(client)

    # Release without ecosystem defaults to plain; response includes "ecosystem": "plain" and "requires": []
    r = client.post("/releases", json={"package": "libz", "version": "1.0.0", "day": 0}, headers=hdr("tok-feed", "r-plain-1"))
    assert r.status_code == 201
    assert r.json() == {"release": {"ecosystem": "plain", "package": "libz", "version": "1.0.0", "day": 0, "requires": []}}

    # Same package name in wren, heron, crane
    for key, eco, ver in [
        ("r-w1", "wren", "1.0.0+build1"),
        ("r-w2", "wren", "2.0.0"),
        ("r-h1", "heron", "1.0"),
        ("r-h2", "heron", "2.0"),
        ("r-c1", "crane", "1.2-0"),
        ("r-c2", "crane", "2.0"),
    ]:
        resp = client.post("/releases", json={"ecosystem": eco, "package": "libz", "version": ver, "day": 0}, headers=hdr("tok-feed", key))
        assert resp.status_code == 201
        assert resp.json()["release"] == {"ecosystem": eco, "package": "libz", "version": ver, "day": 0, "requires": []}

    # Semantic duplicate releases rejected with 409 already_released
    for key, eco, dup_ver in [
        ("r-wdup", "wren", "1.0.0+differentbuild"),
        ("r-hdup", "heron", "0!1.0.0"),
        ("r-cdup", "crane", "0:1.02"),
    ]:
        resp = client.post("/releases", json={"ecosystem": eco, "package": "libz", "version": dup_ver, "day": 0}, headers=hdr("tok-feed", key))
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "already_released"

    # Advisories with equivalent bounds (ranges kept as published)
    # Reject range where introduced == fixed semantically
    bad_adv = client.post(
        "/advisories",
        json={
            "advisory_id": "A-eq",
            "ecosystem": "heron",
            "package": "libz",
            "ranges": [{"introduced": "1.0", "fixed": "1.0.0"}],
            "severity": 50,
            "likelihood": 100,
            "day": 0,
        },
        headers=hdr("tok-feed", "a-eq"),
    )
    assert bad_adv.status_code == 422

    # Valid advisories across ecosystems
    for key, aid, eco, fixed in [
        ("a-h", "A-heron", "heron", "2.0.0"),
        ("a-w", "A-wren", "wren", "2.0.0+meta"),
        ("a-c", "A-crane", "crane", "2.0-0"),
    ]:
        resp = client.post(
            "/advisories",
            json={
                "advisory_id": aid,
                "ecosystem": eco,
                "package": "libz",
                "ranges": [{"introduced": None, "fixed": fixed}],
                "severity": 80,
                "likelihood": 200,
                "day": 0,
            },
            headers=hdr("tok-feed", key),
        )
        assert resp.status_code == 201
        assert resp.json()["advisory"]["ranges"] == [{"introduced": None, "fixed": fixed}]
        assert resp.json()["advisory"]["ecosystem"] == eco

    # Scan d2 with DIFFERENT equivalent spellings and unsorted ecosystems
    scan_resp = client.post(
        "/deployments/d2/scans",
        json={
            "day": 1,
            "packages": [
                {"ecosystem": "wren", "package": "libz", "version": "1.0.0+scanmeta"},
                {"package": "libz", "version": "1.0.0"},
                {"ecosystem": "heron", "package": "libz", "version": "1.0.0"},
                {"ecosystem": "crane", "package": "libz", "version": "0:1.02"},
            ],
        },
        headers=hdr("tok-scanner", "scan-d2-1"),
    )
    assert scan_resp.status_code == 200
    dep_pkgs = scan_resp.json()["deployment"]["packages"]
    # Must be ordered by (ecosystem, package) and preserve scan spellings!
    assert dep_pkgs == [
        {"ecosystem": "crane", "package": "libz", "version": "0:1.02"},
        {"ecosystem": "heron", "package": "libz", "version": "1.0.0"},
        {"ecosystem": "plain", "package": "libz", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "libz", "version": "1.0.0+scanmeta"},
    ]

    # GET /exposures?ecosystem=... filters accurately and keeps scan spellings
    all_exps = client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"]
    assert len(all_exps) == 3  # crane, heron, wren (plain has no advisory)

    heron_exps = client.get("/exposures", params={"ecosystem": "heron"}, headers=hdr("tok-ops")).json()["exposures"]
    assert len(heron_exps) == 1
    assert heron_exps[0]["advisory_id"] == "A-heron"
    assert heron_exps[0]["ecosystem"] == "heron"
    assert heron_exps[0]["version"] == "1.0.0"

    plain_exps = client.get("/exposures", params={"ecosystem": "plain"}, headers=hdr("tok-ops")).json()["exposures"]
    assert plain_exps == []


# ---- 4. Yanks, Freezes, Shared Slots & Rule 4 ----------------------------------------


def test_yanks_freezes_shared_slots_and_rule4(client: httpx.Client) -> None:
    do_reset(client)

    # Releases: heron libz (1.0, 2.0, 2.1), plain libp (1.0.0, 2.0.0)
    for key, body in [
        ("r1", {"ecosystem": "heron", "package": "libz", "version": "1.0", "day": 0}),
        ("r2", {"ecosystem": "heron", "package": "libz", "version": "2.0", "day": 0}),
        ("r3", {"ecosystem": "heron", "package": "libz", "version": "2.1", "day": 0}),
        ("r4", {"package": "libp", "version": "1.0.0", "day": 0}),
        ("r5", {"package": "libp", "version": "2.0.0", "day": 0}),
    ]:
        assert client.post("/releases", json=body, headers=hdr("tok-feed", key)).status_code == 201

    # Yanks auth & validation
    assert client.post("/yanks", json={"ecosystem": "heron", "package": "libz", "version": "2.1", "day": 1}, headers=hdr("tok-ops", "y-forb")).status_code == 403
    assert client.post("/yanks", json={"ecosystem": "heron", "package": "libz", "version": "9.9", "day": 1}, headers=hdr("tok-feed", "y-unk")).status_code == 409

    # Yank heron libz 2.1 using equivalent spelling "2.1.0" -> response uses released spelling "2.1"
    yr = client.post(
        "/yanks",
        json={"ecosystem": "heron", "package": "libz", "version": "2.1.0", "day": 2},
        headers=hdr("tok-feed", "y-21"),
    )
    assert yr.status_code == 200
    assert yr.json() == {"yank": {"ecosystem": "heron", "package": "libz", "version": "2.1", "day": 2}}

    # Idempotency replay with exact same body works; different spelling with same key -> 409 idempotency_key_reuse
    yr_rep = client.post(
        "/yanks",
        json={"ecosystem": "heron", "package": "libz", "version": "2.1.0", "day": 2},
        headers=hdr("tok-feed", "y-21"),
    )
    assert yr_rep.status_code == 200 and yr_rep.json() == yr.json()
    yr_diff = client.post(
        "/yanks",
        json={"ecosystem": "heron", "package": "libz", "version": "2.1", "day": 2},
        headers=hdr("tok-feed", "y-21"),
    )
    assert yr_diff.status_code == 409 and yr_diff.json()["error"]["code"] == "idempotency_key_reuse"

    # Double yank with new key -> 409 already_yanked
    yr_dup = client.post(
        "/yanks",
        json={"ecosystem": "heron", "package": "libz", "version": "2.1", "day": 2},
        headers=hdr("tok-feed", "y-21-again"),
    )
    assert yr_dup.status_code == 409 and yr_dup.json()["error"]["code"] == "already_yanked"

    # Scan may still report yanked release 2.1!
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 2, "packages": [{"ecosystem": "heron", "package": "libz", "version": "2.1"}]},
        headers=hdr("tok-scanner", "scan-yanked-ok"),
    ).status_code == 200

    # Advisories on heron libz (< 2.0) and plain libp (< 2.0.0, severity 0 to test Rule 4)
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A-hz",
            "ecosystem": "heron",
            "package": "libz",
            "ranges": [{"introduced": "1.0", "fixed": "2.0"}],
            "severity": 95,
            "likelihood": 500,
            "day": 3,
        },
        headers=hdr("tok-feed", "a-hz"),
    ).status_code == 201
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A-pl",
            "package": "libp",
            "ranges": [{"introduced": "1.0.0", "fixed": "2.0.0"}],
            "severity": 0,
            "likelihood": 0,
            "day": 3,
        },
        headers=hdr("tok-feed", "a-pl"),
    ).status_code == 201

    # Scan d1, d2, d3 on day 3: all run heron libz 1.0, d2 also runs plain libp 1.0.0
    for key, did, pkgs in [
        ("s-d1", "d1", [{"ecosystem": "heron", "package": "libz", "version": "1.0"}]),
        (
            "s-d2",
            "d2",
            [
                {"ecosystem": "heron", "package": "libz", "version": "1.0"},
                {"package": "libp", "version": "1.0.0"},
            ],
        ),
        ("s-d3", "d3", [{"ecosystem": "heron", "package": "libz", "version": "1.0"}]),
    ]:
        assert client.post(f"/deployments/{did}/scans", json={"day": 3, "packages": pkgs}, headers=hdr("tok-scanner", key)).status_code == 200

    # Freezes auth, validation, precedence, and effect
    assert client.post("/freezes", json={"deployment_id": "d1", "from": 3, "until": 5, "day": 3}, headers=hdr("tok-feed", "f-forb")).status_code == 403
    assert client.post("/freezes", json={"deployment_id": "d2", "from": 3, "until": 5, "day": 3}, headers=hdr("tok-t1", "f-other")).status_code == 404
    assert client.post("/freezes", json={"deployment_id": "d1", "from": 2, "until": 5, "day": 3}, headers=hdr("tok-t1", "f-bad1")).status_code == 422
    assert client.post("/freezes", json={"deployment_id": "d1", "from": 5, "until": 4, "day": 3}, headers=hdr("tok-t1", "f-bad2")).status_code == 422
    # Stale time beats 404 on POST /freezes
    f_stale = client.post("/freezes", json={"deployment_id": "no-such", "from": 2, "until": 5, "day": 2}, headers=hdr("tok-ops", "f-stale"))
    assert f_stale.status_code == 409 and f_stale.json()["error"]["code"] == "stale_time"

    # Team t1 freezes d1 from day 3 to day 5
    fr = client.post("/freezes", json={"deployment_id": "d1", "from": 3, "until": 5, "day": 3}, headers=hdr("tok-t1", "f-d1"))
    assert fr.status_code == 201
    assert fr.json() == {"freeze": {"deployment_id": "d1", "from": 3, "until": 5, "day": 3}}

    # Plan on day 3 (day 3 % 7 == 3, so d1 is in-window BUT FROZEN!) with slots=2:
    # - Must NOT upgrade d1 (frozen on [3, 5])
    # - Must NOT upgrade to yanked heron libz 2.1 (must pick 2.0!)
    # - heron libz -> 2.0 on BOTH d2 and d3 takes ONLY 1 shared slot!
    # - Remaining 1 slot MUST close plain libp on d2 (Rule 4, even though severity=0)!
    p3 = client.post("/plans", json={"day": 3, "slots": 2}, headers=hdr("tok-ops", "p-3"))
    assert p3.status_code == 201
    upgrades = p3.json()["plan"]["upgrades"]
    assert upgrades == [
        {"deployment_id": "d2", "ecosystem": "heron", "package": "libz", "version": "2.0"},
        {"deployment_id": "d2", "ecosystem": "plain", "package": "libp", "version": "2.0.0"},
        {"deployment_id": "d3", "ecosystem": "heron", "package": "libz", "version": "2.0"},
    ]

    # On day 7 (7 % 7 == 0, d1 window is [3, 0], freeze [3, 5] expired!), d1 IS upgraded!
    p7 = client.post("/plans", json={"day": 7, "slots": 1}, headers=hdr("tok-ops", "p-7"))
    assert p7.status_code == 201
    u7 = p7.json()["plan"]["upgrades"]
    assert any(u["deployment_id"] == "d1" and u["version"] == "2.0" for u in u7)


# ---- 5. Stage 1 -> Stage 2 upgrade import & verbatim idempotency replay --------------


def test_stage1_upgrade_import_and_verbatim_idempotency(client: httpx.Client) -> None:
    do_reset(client)

    # Construct a genuine Stage 1 export snapshot matching stage-1's exact format
    stage1_release_resp = {"release": {"package": "libz", "version": "1.0.0", "day": 2}}
    stage1_adv_resp = {
        "advisory": {
            "advisory_id": "A1",
            "package": "libz",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 90,
            "likelihood": 300,
            "published_day": 3,
            "exploited_day": None,
        }
    }
    stage1_scan_resp = {
        "deployment": {
            "deployment_id": "d1",
            "team_id": "t1",
            "criticality": 4,
            "windows": [0, 3],
            "packages": [{"package": "libz", "version": "1.0.0"}],
            "last_scan_day": 4,
        }
    }
    stage1_refusal_resp = {"error": {"code": "already_released", "message": "libz 1.0.0 is already released"}}

    s1_state = {
        "highest_accepted_day": 5,
        "teams": ["t1"],
        "caller_tokens": {
            "role:feed": "s1-feed-v2",
            "role:ops": "s1-ops",
            "role:scanner": "s1-scanner",
            "team:t1": "s1-t1",
        },
        "seen_tokens": ["s1-feed-old", "s1-feed-v2", "s1-ops", "s1-scanner", "s1-t1"],
        "deployments": [
            {
                "deployment_id": "d1",
                "team_id": "t1",
                "criticality": 4,
                "windows": [0, 3],
                "packages": [{"package": "libz", "version": "1.0.0"}],
                "last_scan_day": 4,
            }
        ],
        "releases": [
            {"package": "libz", "version": "1.0.0", "day": 2},
            {"package": "libz", "version": "1.1.0", "day": 5},
        ],
        "advisories": [stage1_adv_resp["advisory"]],
        "exposures": [
            {
                "deployment_id": "d1",
                "advisory_id": "A1",
                "package": "libz",
                "version": "1.0.0",
                "opened_day": 4,
                "fix_by": 11,
            }
        ],
        "plans": [
            {
                "day": 4,
                "slots": 1,
                "upgrades": [],
            }
        ],
        "idempotency": {
            "role:feed": {
                "k-rel-1": {
                    "method": "POST",
                    "path": "/releases",
                    "body_canonical": '{"day":2,"package":"libz","version":"1.0.0"}',
                    "status": 201,
                    "response": stage1_release_resp,
                },
                "k-rel-dup": {
                    "method": "POST",
                    "path": "/releases",
                    "body_canonical": '{"day":3,"package":"libz","version":"1.0.0"}',
                    "status": 409,
                    "response": stage1_refusal_resp,
                },
            },
            "role:scanner": {
                "k-scan-1": {
                    "method": "POST",
                    "path": "/deployments/d1/scans",
                    "body_canonical": '{"day":4,"packages":[{"package":"libz","version":"1.0.0"}]}',
                    "status": 200,
                    "response": stage1_scan_resp,
                }
            },
        },
    }
    s1_doc = {
        "format": EXPORT_FORMAT_V1,
        "checksum": compute_export_checksum(EXPORT_FORMAT_V1, s1_state),
        "state": s1_state,
    }

    imp = client.post("/_test/import", json=s1_doc)
    assert imp.status_code == 204

    # Migrated state carries "ecosystem": "plain" on reads
    dep = client.get("/deployments/d1", headers=hdr("s1-t1")).json()["deployment"]
    assert dep["packages"] == [{"ecosystem": "plain", "package": "libz", "version": "1.0.0"}]
    exps = client.get("/exposures", headers=hdr("s1-ops")).json()["exposures"]
    assert len(exps) == 1
    assert exps[0]["ecosystem"] == "plain"
    assert exps[0]["fix_by"] == 11

    # Old rotated token still rejected; new token works
    assert client.get("/summary", headers=hdr("s1-feed-old")).status_code == 401
    assert client.get("/summary", headers=hdr("s1-ops")).json()["day"] == 5

    # Pre-export idempotency replays EXACTLY as completed before export (verbatim Stage 1 JSON!)
    r_rel = client.post(
        "/releases",
        json={"package": "libz", "version": "1.0.0", "day": 2},
        headers=hdr("s1-feed-v2", "k-rel-1"),
    )
    assert r_rel.status_code == 201
    assert r_rel.json() == stage1_release_resp

    r_ref = client.post(
        "/releases",
        json={"package": "libz", "version": "1.0.0", "day": 3},
        headers=hdr("s1-feed-v2", "k-rel-dup"),
    )
    assert r_ref.status_code == 409
    assert r_ref.json() == stage1_refusal_resp

    r_scan = client.post(
        "/deployments/d1/scans",
        json={"day": 4, "packages": [{"package": "libz", "version": "1.0.0"}]},
        headers=hdr("s1-scanner", "k-scan-1"),
    )
    assert r_scan.status_code == 200
    assert r_scan.json() == stage1_scan_resp

    # Adding "ecosystem": "plain" to the same key is a different body -> 409 idempotency_key_reuse
    r_diff = client.post(
        "/releases",
        json={"ecosystem": "plain", "package": "libz", "version": "1.0.0", "day": 2},
        headers=hdr("s1-feed-v2", "k-rel-1"),
    )
    assert r_diff.status_code == 409
    assert r_diff.json()["error"]["code"] == "idempotency_key_reuse"

    # Quarter continues seamlessly: plan on day 7 (7 % 7 == 0, in d1 windows) upgrades plain libz -> 1.1.0
    p7 = client.post("/plans", json={"day": 7, "slots": 1}, headers=hdr("s1-ops", "p-7"))
    assert p7.status_code == 201
    assert p7.json()["plan"]["upgrades"] == [
        {"deployment_id": "d1", "ecosystem": "plain", "package": "libz", "version": "1.1.0"}
    ]

    # After Stage 1 import at highest_accepted_day=5, as_of < 5 is 422, as_of >= 5 is 200
    assert client.get("/summary", params={"as_of": 4}, headers=hdr("s1-ops")).status_code == 422
    assert client.get("/summary", params={"as_of": 5}, headers=hdr("s1-ops")).status_code == 200
    assert client.get("/exposures", params={"as_of": 5}, headers=hdr("s1-ops")).json()["exposures"][0]["via"] == ["libz"]

    # Stage 4 export -> re-import round trip preserves everything including history_floor_day
    exp4 = client.get("/_test/export").json()
    assert exp4["format"] == EXPORT_FORMAT_V4
    do_reset(client)
    assert client.post("/_test/import", json=exp4).status_code == 204
    assert client.get("/summary", headers=hdr("s1-ops")).json()["day"] == 7
    assert client.get("/summary", params={"as_of": 4}, headers=hdr("s1-ops")).status_code == 422
    assert client.get("/summary", params={"as_of": 5}, headers=hdr("s1-ops")).status_code == 200


# ---- 6. Dashboard contract (no token, zero external hosts, all data-testids) ---------


def test_dashboard_html_contract_and_no_external_hosts(client: httpx.Client) -> None:
    r = client.get("/dashboard")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    html = r.text

    # Zero external host references
    assert not re.search(r"https?://", html, re.IGNORECASE)
    assert 'src="//' not in html
    assert 'href="//' not in html

    # All required static data-testids present
    for tid in [
        "dashboard-token",
        "dashboard-open",
        "dashboard-refresh",
        "dashboard-error",
        "summary-day",
        "summary-open-exposures",
        "summary-overdue",
        "summary-exploited-open",
        "summary-risk",
        "exposures-ecosystem",
        "exposures",
    ]:
        assert f'data-testid="{tid}"' in html, f"missing data-testid={tid}"

    # All 5 ecosystem options present
    for val in ["", "plain", "wren", "heron", "crane"]:
        assert f'<option value="{val}">' in html, f"missing option value={val!r}"

    # Dynamic exposure row data-testids present in script
    for suffix in ["", "-package", "-version", "-due", "-state"]:
        assert f'exposure-" + key' in html


# ---- 7. Crash recovery (SIGKILL + WAL truncation) & Concurrency ----------------------


def test_sigkill_durability_with_yanks_and_freezes(container_service, client: httpx.Client) -> None:
    do_reset(client)
    assert client.post("/releases", json={"ecosystem": "crane", "package": "libz", "version": "1.0", "day": 1}, headers=hdr("tok-feed", "k-r1")).status_code == 201
    assert client.post("/yanks", json={"ecosystem": "crane", "package": "libz", "version": "1.0-0", "day": 2}, headers=hdr("tok-feed", "k-y1")).status_code == 200
    assert client.post("/freezes", json={"deployment_id": "d2", "from": 3, "until": 6, "day": 3}, headers=hdr("tok-ops", "k-f1")).status_code == 201

    name = container_service["name"]
    subprocess.run(["docker", "kill", "-s", "KILL", name], check=True, capture_output=True)
    subprocess.run(["docker", "start", name], check=True, capture_output=True)
    _wait_healthy(container_service["base_url"])

    with httpx.Client(base_url=container_service["base_url"], timeout=5.0) as c2:
        assert c2.get("/summary", headers=hdr("tok-ops")).json()["day"] == 3
        # Yank survived SIGKILL -> re-yanking is 409 already_yanked
        r_y = c2.post("/yanks", json={"ecosystem": "crane", "package": "libz", "version": "1.0", "day": 3}, headers=hdr("tok-feed", "k-y2"))
        assert r_y.status_code == 409 and r_y.json()["error"]["code"] == "already_yanked"
        # Freeze idempotency survived SIGKILL
        r_f = c2.post("/freezes", json={"deployment_id": "d2", "from": 3, "until": 6, "day": 3}, headers=hdr("tok-ops", "k-f1"))
        assert r_f.status_code == 201


def test_wal_partial_tail_truncation_recovery() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = PersistentStore(tmp, fsync=True)
        store.replace_state(ExposureState.from_reset(validate_reset_body(base_reset_body())))
        store.append_and_apply(
            {
                "op": "release",
                "data": {"ecosystem": "heron", "package": "libz", "version": "1.0", "day": 3},
                "idem": {
                    "caller_key": "role:feed",
                    "key": "k1",
                    "method": "POST",
                    "path": "/releases",
                    "body_canonical": '{"day":3,"ecosystem":"heron","package":"libz","version":"1.0"}',
                    "status": 201,
                    "response": {"release": {"ecosystem": "heron", "package": "libz", "version": "1.0", "day": 3}},
                },
            }
        )
        wal_path = Path(tmp) / f"wal.{store.epoch}.log"
        store.close()

        with open(wal_path, "ab") as fp:
            fp.write(b"\x00\x00\x00\x20\xde\xad\xbe\xefpartial-unflushed")

        store2 = PersistentStore(tmp, fsync=True)
        assert store2.state.highest_accepted_day == 3
        assert store2.state.get_release(("heron", "libz"), "1.0.0") is not None
        assert store2.state.lookup_idempotency("role:feed", "k1") is not None
        store2.close()


def test_concurrent_requests_linearizability(container_service, client: httpx.Client) -> None:
    do_reset(client)
    base_url = container_service["base_url"]

    def send_release(i: int) -> tuple[int, str]:
        with httpx.Client(base_url=base_url, timeout=10.0) as c:
            r = c.post(
                "/releases",
                json={"ecosystem": "wren", "package": "libconc", "version": "1.0.0", "day": 1},
                headers=hdr("tok-feed", f"conc-key-{i}"),
            )
            return r.status_code, r.json().get("error", {}).get("code", "ok")

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(send_release, range(50)))

    created = [r for r in results if r[0] == 201]
    conflicts = [r for r in results if r[0] == 409 and r[1] == "already_released"]
    assert len(created) == 1
    assert len(conflicts) == 49


# ---- 8. Stage 3: Release `requires` validation & raw-body idempotency ----------------


def test_stage3_release_requires_validation_and_idempotency(client: httpx.Client) -> None:
    do_reset(client)

    # Omitted requires -> returns requires: []
    r0 = client.post(
        "/releases",
        json={"ecosystem": "wren", "package": "lib-a", "version": "1.0.0", "day": 0},
        headers=hdr("tok-feed", "req-omit"),
    )
    assert r0.status_code == 201
    assert r0.json()["release"]["requires"] == []

    # Same key with explicit requires: [] is a DIFFERENT raw body -> 409 idempotency_key_reuse
    r0_reuse = client.post(
        "/releases",
        json={"ecosystem": "wren", "package": "lib-a", "version": "1.0.0", "day": 0, "requires": []},
        headers=hdr("tok-feed", "req-omit"),
    )
    assert r0_reuse.status_code == 409
    assert r0_reuse.json()["error"]["code"] == "idempotency_key_reuse"

    # Explicit empty requires with fresh key on another release works
    r1 = client.post(
        "/releases",
        json={"ecosystem": "wren", "package": "lib-a", "version": "1.1.0", "day": 0, "requires": []},
        headers=hdr("tok-feed", "req-empty"),
    )
    assert r1.status_code == 201
    assert r1.json()["release"]["requires"] == []

    # Exactly 10 requirements (including unreleased packages and {null, null} range) accepted
    ten_reqs = [
        {"package": f"dep-{i}", "range": {"introduced": None, "fixed": None}}
        for i in range(10)
    ]
    r10 = client.post(
        "/releases",
        json={"ecosystem": "wren", "package": "app-10", "version": "1.0.0", "day": 0, "requires": ten_reqs},
        headers=hdr("tok-feed", "req-10"),
    )
    assert r10.status_code == 201
    assert r10.json()["release"]["requires"] == ten_reqs

    # Validation rejections -> 422 validation_failed
    bad_bodies = [
        # >10 requirements
        {
            "ecosystem": "wren",
            "package": "app-11",
            "version": "1.0.0",
            "day": 0,
            "requires": [
                {"package": f"dep-{i}", "range": {"introduced": None, "fixed": None}}
                for i in range(11)
            ],
        },
        # Self-dependency
        {
            "ecosystem": "wren",
            "package": "selfie",
            "version": "1.0.0",
            "day": 0,
            "requires": [{"package": "selfie", "range": {"introduced": "1.0.0", "fixed": None}}],
        },
        # Duplicate required package
        {
            "ecosystem": "wren",
            "package": "dupdep",
            "version": "1.0.0",
            "day": 0,
            "requires": [
                {"package": "lib-a", "range": {"introduced": "1.0.0", "fixed": None}},
                {"package": "lib-a", "range": {"introduced": None, "fixed": "2.0.0"}},
            ],
        },
        # Reversed range bounds
        {
            "ecosystem": "wren",
            "package": "badrev",
            "version": "1.0.0",
            "day": 0,
            "requires": [{"package": "lib-a", "range": {"introduced": "2.0.0", "fixed": "1.0.0"}}],
        },
        # Semantically equal introduced and fixed
        {
            "ecosystem": "heron",
            "package": "badeq",
            "version": "1.0",
            "day": 0,
            "requires": [{"package": "lib-a", "range": {"introduced": "1.0", "fixed": "1.0.0"}}],
        },
        # Wrong ecosystem version grammar in range
        {
            "ecosystem": "plain",
            "package": "badver",
            "version": "1.0.0",
            "day": 0,
            "requires": [{"package": "lib-a", "range": {"introduced": "1.0", "fixed": None}}],
        },
        # Extra field on requirement
        {
            "ecosystem": "wren",
            "package": "badextra",
            "version": "1.0.0",
            "day": 0,
            "requires": [{"package": "lib-a", "range": {"introduced": None, "fixed": None}, "extra": 1}],
        },
        # Non-list requires
        {
            "ecosystem": "wren",
            "package": "badtype",
            "version": "1.0.0",
            "day": 0,
            "requires": "lib-a",
        },
    ]
    for idx, body in enumerate(bad_bodies):
        resp = client.post("/releases", json=body, headers=hdr("tok-feed", f"req-bad-{idx}"))
        assert resp.status_code == 422, f"bad_bodies[{idx}] got {resp.status_code}: {resp.text}"
        assert resp.json()["error"]["code"] == "validation_failed"


# ---- 9. Stage 3: Exposure `via` attribution (chains, diamonds, cycles, isolation) ----


def test_stage3_via_attribution_topologies(client: httpx.Client) -> None:
    do_reset(client)

    # Setup graph in wren:
    # - top-b -> mid -> leaf
    # - top-a -> mid -> leaf AND top-a -> leaf (diamond, sorted deduplicated)
    # - top-c -> cyc-1 -> cyc-2 -> cyc-1 (top-level reaching a cycle)
    # - iso-1 -> iso-2 -> iso-1 (isolated cycle with no top-level -> via: [])
    # - broken-top requires leaf >= 9.0.0 (broken range, STILL traversed in via!)
    # Setup cross-ecosystem heron:
    # - heron/leaf (NOT reached by wren/top-a! via: ["leaf"])
    # - heron/app 1.0 requires heron/leaf (scanned with equivalent spelling 0!1.0.0!)
    releases = [
        ("wren", "leaf", "1.0.0", []),
        ("wren", "mid", "1.0.0", [{"package": "leaf", "range": {"introduced": None, "fixed": None}}]),
        ("wren", "top-b", "1.0.0", [{"package": "mid", "range": {"introduced": None, "fixed": None}}]),
        (
            "wren",
            "top-a",
            "1.0.0",
            [
                {"package": "mid", "range": {"introduced": None, "fixed": None}},
                {"package": "leaf", "range": {"introduced": None, "fixed": None}},
            ],
        ),
        (
            "wren",
            "broken-top",
            "1.0.0",
            [{"package": "leaf", "range": {"introduced": "9.0.0", "fixed": None}}],
        ),
        ("wren", "cyc-1", "1.0.0", [{"package": "cyc-2", "range": {"introduced": None, "fixed": None}}]),
        ("wren", "cyc-2", "1.0.0", [{"package": "cyc-1", "range": {"introduced": None, "fixed": None}}]),
        ("wren", "top-c", "1.0.0", [{"package": "cyc-1", "range": {"introduced": None, "fixed": None}}]),
        ("wren", "iso-1", "1.0.0", [{"package": "iso-2", "range": {"introduced": None, "fixed": None}}]),
        ("wren", "iso-2", "1.0.0", [{"package": "iso-1", "range": {"introduced": None, "fixed": None}}]),
        ("heron", "leaf", "1.0", []),
        ("heron", "app", "1.0", [{"package": "leaf", "range": {"introduced": None, "fixed": None}}]),
    ]
    for i, (eco, pkg, ver, reqs) in enumerate(releases):
        r = client.post(
            "/releases",
            json={"ecosystem": eco, "package": pkg, "version": ver, "day": 0, "requires": reqs},
            headers=hdr("tok-feed", f"via-r-{i}"),
        )
        assert r.status_code == 201

    # Yank wren/top-b 1.0.0: yanked release running on deployment STILL keeps its requires!
    assert client.post(
        "/yanks",
        json={"ecosystem": "wren", "package": "top-b", "version": "1.0.0", "day": 0},
        headers=hdr("tok-feed", "via-yank"),
    ).status_code == 200

    # Advisories on every target we want to inspect
    for aid, eco, pkg in [
        ("A-leaf", "wren", "leaf"),
        ("A-mid", "wren", "mid"),
        ("A-top-a", "wren", "top-a"),
        ("A-cyc", "wren", "cyc-2"),
        ("A-iso", "wren", "iso-1"),
        ("A-hleaf", "heron", "leaf"),
    ]:
        r = client.post(
            "/advisories",
            json={
                "advisory_id": aid,
                "ecosystem": eco,
                "package": pkg,
                "ranges": [{"introduced": None, "fixed": None}],
                "severity": 70,
                "likelihood": 100,
                "day": 0,
            },
            headers=hdr("tok-feed", f"via-a-{aid}"),
        )
        assert r.status_code == 201

    # Scan d2 with all packages (using equivalent spelling 0!1.0.0 for heron/app!)
    scan_pkgs = [
        {"ecosystem": "wren", "package": "leaf", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "mid", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "top-a", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "top-b", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "broken-top", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "cyc-1", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "cyc-2", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "top-c", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "iso-1", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "iso-2", "version": "1.0.0"},
        {"ecosystem": "heron", "package": "leaf", "version": "1.0"},
        {"ecosystem": "heron", "package": "app", "version": "0!1.0.0"},
    ]
    assert client.post(
        "/deployments/d2/scans",
        json={"day": 1, "packages": scan_pkgs},
        headers=hdr("tok-scanner", "via-scan"),
    ).status_code == 200

    exps = {
        e["advisory_id"]: e["via"]
        for e in client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"]
    }
    assert exps["A-top-a"] == ["top-a"]
    assert exps["A-mid"] == ["top-a", "top-b"]
    assert exps["A-leaf"] == ["broken-top", "top-a", "top-b"]
    assert exps["A-cyc"] == ["top-c"]
    assert exps["A-iso"] == []
    assert exps["A-hleaf"] == ["app"]


# ---- 10. Stage 3: Rule 3 & Rule 4 bundle planning ------------------------------------


def test_stage3_rule3_rule4_bundle_planner(client: httpx.Client) -> None:
    do_reset(client)

    # Canonical Stage 3 bundle:
    # library: 1.0.0 (vulnerable), 1.1.0 (fixed), 1.1.2 (supported), 2.0.0 (newest, breaks worker 2.0.0)
    # api:     1.0.0 (needs <1.1.0), 2.0.0 (needs >=1.1.2)
    # worker:  1.0.0 (needs <1.1.0), 2.0.0 (needs [1.1.2, 2.0.0)), 3.0.0 (needs >=3.0.0 unreleased)
    # Plus an unrelated pre-existing broken pair (unmoved-h requires unmoved-d >= 9.0.0) and clean pkg u!
    rels = [
        ("wren", "libz", "1.0.0", []),
        ("wren", "libz", "1.1.0", []),
        ("wren", "libz", "1.1.2", []),
        ("wren", "libz", "2.0.0", []),
        ("wren", "api", "1.0.0", [{"package": "libz", "range": {"introduced": None, "fixed": "1.1.0"}}]),
        ("wren", "api", "2.0.0", [{"package": "libz", "range": {"introduced": "1.1.2", "fixed": None}}]),
        ("wren", "worker", "1.0.0", [{"package": "libz", "range": {"introduced": None, "fixed": "1.1.0"}}]),
        ("wren", "worker", "2.0.0", [{"package": "libz", "range": {"introduced": "1.1.2", "fixed": "2.0.0"}}]),
        ("wren", "worker", "3.0.0", [{"package": "libz", "range": {"introduced": "3.0.0", "fixed": None}}]),
        # Unrelated pre-existing broken requirement between two UNMOVED packages
        ("wren", "unmoved-d", "1.0.0", []),
        ("wren", "unmoved-h", "1.0.0", [{"package": "unmoved-d", "range": {"introduced": "9.0.0", "fixed": None}}]),
        # Package whose only newer release requires an UNINSTALLED package -> cannot be upgraded!
        ("wren", "ghost-user", "1.0.0", []),
        ("wren", "ghost-user", "2.0.0", [{"package": "not-installed", "range": {"introduced": None, "fixed": None}}]),
    ]
    for i, (eco, pkg, ver, reqs) in enumerate(rels):
        assert client.post(
            "/releases",
            json={"ecosystem": eco, "package": pkg, "version": ver, "day": 0, "requires": reqs},
            headers=hdr("tok-feed", f"b-r-{i}"),
        ).status_code == 201

    # High-severity advisory on libz (< 1.1.0) and advisory on ghost-user (< 2.0.0)
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A-libz",
            "ecosystem": "wren",
            "package": "libz",
            "ranges": [{"introduced": None, "fixed": "1.1.0"}],
            "severity": 95,
            "likelihood": 900,
            "day": 0,
        },
        headers=hdr("tok-feed", "b-a-libz"),
    ).status_code == 201
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A-ghost",
            "ecosystem": "wren",
            "package": "ghost-user",
            "ranges": [{"introduced": None, "fixed": "2.0.0"}],
            "severity": 80,
            "likelihood": 100,
            "day": 0,
        },
        headers=hdr("tok-feed", "b-a-ghost"),
    ).status_code == 201

    # Both d2 and d3 run the 3-package bundle + unmoved broken pair + ghost-user
    bundle_pkgs = [
        {"ecosystem": "wren", "package": "libz", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "api", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "worker", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "unmoved-d", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "unmoved-h", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "ghost-user", "version": "1.0.0"},
    ]
    for did in ("d2", "d3"):
        assert client.post(
            f"/deployments/{did}/scans",
            json={"day": 1, "packages": bundle_pkgs},
            headers=hdr("tok-scanner", f"b-scan-{did}"),
        ).status_code == 200

    # Day 1 with slots=2: neither libz (needs 3 slots) nor ghost-user (requires uninstalled pkg) fits -> empty plan!
    p1 = client.post("/plans", json={"day": 1, "slots": 2}, headers=hdr("tok-ops", "b-p1"))
    assert p1.status_code == 201
    assert p1.json()["plan"]["upgrades"] == []

    # Day 2 with slots=3: must upgrade BOTH d2 and d3 together using 3 shared slots to (libz 1.1.2, api 2.0.0, worker 2.0.0)
    # and MUST NOT touch ghost-user or complain about unmoved-h/unmoved-d!
    p2 = client.post("/plans", json={"day": 2, "slots": 3}, headers=hdr("tok-ops", "b-p2"))
    assert p2.status_code == 201
    assert p2.json()["plan"]["upgrades"] == [
        {"deployment_id": "d2", "ecosystem": "wren", "package": "api", "version": "2.0.0"},
        {"deployment_id": "d2", "ecosystem": "wren", "package": "libz", "version": "1.1.2"},
        {"deployment_id": "d2", "ecosystem": "wren", "package": "worker", "version": "2.0.0"},
        {"deployment_id": "d3", "ecosystem": "wren", "package": "api", "version": "2.0.0"},
        {"deployment_id": "d3", "ecosystem": "wren", "package": "libz", "version": "1.1.2"},
        {"deployment_id": "d3", "ecosystem": "wren", "package": "worker", "version": "2.0.0"},
    ]


# ---- 11. Stage 3: Historical `as_of` queries & error precedence ----------------------


def test_stage3_as_of_history_and_precedence(client: httpx.Client) -> None:
    do_reset(client)

    # Day 0: releases (wren/app 1.0.0 -> wren/lib 1.0.0; wren/lib 2.0.0)
    for k, body in [
        ("h-r1", {"ecosystem": "wren", "package": "lib", "version": "1.0.0", "day": 0}),
        ("h-r2", {"ecosystem": "wren", "package": "lib", "version": "2.0.0", "day": 0}),
        (
            "h-r3",
            {
                "ecosystem": "wren",
                "package": "app",
                "version": "1.0.0",
                "day": 0,
                "requires": [{"package": "lib", "range": {"introduced": None, "fixed": None}}],
            },
        ),
    ]:
        assert client.post("/releases", json=body, headers=hdr("tok-feed", k)).status_code == 201

    # Day 1: scan d1 (app + lib 1.0.0), advisory A1 on lib (<2.0.0, sev=90 -> fix_by = 1+7 = 8)
    assert client.post(
        "/deployments/d1/scans",
        json={
            "day": 1,
            "packages": [
                {"ecosystem": "wren", "package": "app", "version": "1.0.0"},
                {"ecosystem": "wren", "package": "lib", "version": "1.0.0"},
            ],
        },
        headers=hdr("tok-scanner", "h-s1"),
    ).status_code == 200
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A1",
            "ecosystem": "wren",
            "package": "lib",
            "ranges": [{"introduced": None, "fixed": "2.0.0"}],
            "severity": 90,
            "likelihood": 500,
            "day": 1,
        },
        headers=hdr("tok-feed", "h-a1"),
    ).status_code == 201

    # Day 2: gap day (no events at all!)

    # Day 3: multiple scans & changes on same day:
    #   scan 1 fixes lib -> 2.0.0 (closes A1), scan 2 rolls back lib -> 1.0.0 (reopens A1 with fix_by = 3+7 = 10, removes app!)
    #   change 1 sets criticality=4, change 2 sets criticality=5, windows=[1, 4]
    assert client.post(
        "/deployments/d1/scans",
        json={
            "day": 3,
            "packages": [
                {"ecosystem": "wren", "package": "app", "version": "1.0.0"},
                {"ecosystem": "wren", "package": "lib", "version": "2.0.0"},
            ],
        },
        headers=hdr("tok-scanner", "h-s3a"),
    ).status_code == 200
    assert client.post(
        "/deployments/d1/scans",
        json={
            "day": 3,
            "packages": [{"ecosystem": "wren", "package": "lib", "version": "1.0.0"}],
        },
        headers=hdr("tok-scanner", "h-s3b"),
    ).status_code == 200
    assert client.post(
        "/deployments/d1/changes",
        json={"day": 3, "criticality": 4},
        headers=hdr("tok-ops", "h-c3a"),
    ).status_code == 200
    assert client.post(
        "/deployments/d1/changes",
        json={"day": 3, "criticality": 5, "windows": [4, 1]},
        headers=hdr("tok-ops", "h-c3b"),
    ).status_code == 200

    # Day 5: A1 flagged exploited
    assert client.post(
        "/advisories/A1/exploited", json={"day": 5}, headers=hdr("tok-feed", "h-exp5")
    ).status_code == 200

    # Day 11: overdue boundary check (fix_by is 10, so day 10 is NOT overdue, day 11 IS overdue)
    # Also scan d1 on day 12 to close A1
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 12, "packages": [{"ecosystem": "wren", "package": "lib", "version": "2.0.0"}]},
        headers=hdr("tok-scanner", "h-s12"),
    ).status_code == 200

    # --- Verify historical reads across all milestones ---
    # Day 0: unscanned, no exposures, original criticality=3, windows=[3, 0]
    d1_0 = client.get("/deployments/d1", params={"as_of": 0}, headers=hdr("tok-t1")).json()["deployment"]
    assert d1_0["last_scan_day"] is None
    assert d1_0["packages"] == []
    assert d1_0["criticality"] == 3 and d1_0["windows"] == [3, 0]
    assert client.get("/summary", params={"as_of": 0}, headers=hdr("tok-ops")).json() == {
        "day": 0, "open_exposures": 0, "overdue": 0, "exploited_open": 0, "risk": 0
    }

    # Day 2 (gap day): matches end of day 1 -> via=["app"], opened_day=1, fix_by=8, crit=3, risk=270
    e2 = client.get("/exposures", params={"as_of": 2}, headers=hdr("tok-ops")).json()["exposures"]
    assert len(e2) == 1
    assert e2[0]["via"] == ["app"]
    assert e2[0]["opened_day"] == 1 and e2[0]["fix_by"] == 8
    assert e2[0]["exploited"] is False and e2[0]["overdue"] is False
    assert client.get("/summary", params={"as_of": 2}, headers=hdr("tok-ops")).json() == {
        "day": 2, "open_exposures": 1, "overdue": 0, "exploited_open": 0, "risk": 3 * 90
    }

    # Day 3 (end of day after 2 scans + 2 changes): via=["lib"], opened_day=3, fix_by=10, crit=5, windows=[4,1]
    d1_3 = client.get("/deployments/d1", params={"as_of": 3}, headers=hdr("tok-ops")).json()["deployment"]
    assert d1_3["criticality"] == 5 and d1_3["windows"] == [4, 1] and d1_3["last_scan_day"] == 3
    e3 = client.get("/exposures", params={"as_of": 3}, headers=hdr("tok-t1")).json()["exposures"]
    assert len(e3) == 1 and e3[0]["via"] == ["lib"] and e3[0]["opened_day"] == 3 and e3[0]["fix_by"] == 10
    assert client.get("/summary", params={"as_of": 3}, headers=hdr("tok-ops")).json() == {
        "day": 3, "open_exposures": 1, "overdue": 0, "exploited_open": 0, "risk": 5 * 90
    }

    # Day 5: exploited == True (10x multiplier -> 4500)
    s5 = client.get("/summary", params={"as_of": 5}, headers=hdr("tok-ops")).json()
    assert s5 == {"day": 5, "open_exposures": 1, "overdue": 0, "exploited_open": 1, "risk": 5 * 90 * 10}

    # Day 10 (== fix_by): NOT overdue yet; Day 11 (> fix_by): overdue (50x multiplier -> 22500)
    s10 = client.get("/summary", params={"as_of": 10}, headers=hdr("tok-ops")).json()
    assert s10 == {"day": 10, "open_exposures": 1, "overdue": 0, "exploited_open": 1, "risk": 5 * 90 * 10}
    s11 = client.get("/summary", params={"as_of": 11}, headers=hdr("tok-ops")).json()
    assert s11 == {"day": 11, "open_exposures": 1, "overdue": 1, "exploited_open": 1, "risk": 5 * 90 * 50}
    e11 = client.get("/exposures", params={"as_of": 11, "ecosystem": "wren"}, headers=hdr("tok-ops")).json()["exposures"]
    assert len(e11) == 1 and e11[0]["overdue"] is True and e11[0]["exploited"] is True

    # Day 12: closed
    assert client.get("/summary", params={"as_of": 12}, headers=hdr("tok-ops")).json() == {
        "day": 12, "open_exposures": 0, "overdue": 0, "exploited_open": 0, "risk": 0
    }

    # --- Team isolation & validation/precedence checks ---
    # Team t2 cannot read t1's deployment d1 with as_of -> 404
    assert client.get("/deployments/d1", params={"as_of": 3}, headers=hdr("tok-t2")).status_code == 404
    assert client.get("/exposures", params={"deployment_id": "d1", "as_of": 3}, headers=hdr("tok-t2")).status_code == 404

    # Invalid as_of values -> 422
    for bad in ["-1", "13", "abc", "", "1.0"]:
        assert client.get("/summary", params={"as_of": bad}, headers=hdr("tok-ops")).status_code == 422
        assert client.get("/exposures", params={"as_of": bad}, headers=hdr("tok-ops")).status_code == 422
        assert client.get("/deployments/d1", params={"as_of": bad}, headers=hdr("tok-ops")).status_code == 422

    # Duplicate as_of -> 422
    assert client.get("/summary?as_of=1&as_of=2", headers=hdr("tok-ops")).status_code == 422

    # Precedence: path 404 beats 422 on /deployments/{id}; query 422 beats query deployment_id 404 on /exposures
    assert client.get("/deployments/no-such", params={"as_of": 999}, headers=hdr("tok-ops")).status_code == 404
    assert client.get("/exposures", params={"deployment_id": "no-such", "as_of": 999}, headers=hdr("tok-ops")).status_code == 422


# ---- 12. Stage 2 -> Stage 3 upgrade import & SIGKILL history durability --------------


def test_stage2_upgrade_import_and_sigkill_history(container_service, client: httpx.Client) -> None:
    do_reset(client)

    # Genuine Stage 2 export snapshot (highest_accepted_day = 5, no `requires`, no history arrays)
    s2_rel_resp = {"release": {"ecosystem": "heron", "package": "libh", "version": "1.0", "day": 2}}
    s2_state = {
        "highest_accepted_day": 5,
        "teams": ["t1"],
        "caller_tokens": {
            "role:feed": "s2-feed",
            "role:ops": "s2-ops",
            "role:scanner": "s2-scanner",
            "team:t1": "s2-t1",
        },
        "seen_tokens": ["s2-feed", "s2-ops", "s2-scanner", "s2-t1"],
        "deployments": [
            {
                "deployment_id": "d1",
                "team_id": "t1",
                "criticality": 4,
                "windows": [0, 3, 6],
                "packages": [{"ecosystem": "heron", "package": "libh", "version": "1.0"}],
                "last_scan_day": 4,
            }
        ],
        "releases": [
            {"ecosystem": "heron", "package": "libh", "version": "1.0", "day": 2},
            {"ecosystem": "heron", "package": "libh", "version": "2.0", "day": 5},
        ],
        "yanks": [],
        "freezes": [],
        "advisories": [
            {
                "advisory_id": "A-s2",
                "ecosystem": "heron",
                "package": "libh",
                "ranges": [{"introduced": "1.0", "fixed": "2.0"}],
                "severity": 80,
                "likelihood": 400,
                "published_day": 3,
                "exploited_day": None,
            }
        ],
        "exposures": [
            {
                "deployment_id": "d1",
                "advisory_id": "A-s2",
                "ecosystem": "heron",
                "package": "libh",
                "version": "1.0",
                "opened_day": 4,
                "fix_by": 34,
            }
        ],
        "plans": [],
        "idempotency": {
            "role:feed": {
                "s2-rel-1": {
                    "method": "POST",
                    "path": "/releases",
                    "body_canonical": '{"day":2,"ecosystem":"heron","package":"libh","version":"1.0"}',
                    "status": 201,
                    "response": s2_rel_resp,
                }
            }
        },
    }
    s2_doc = {
        "format": EXPORT_FORMAT_V2,
        "checksum": compute_export_checksum(EXPORT_FORMAT_V2, s2_state),
        "state": s2_state,
    }

    assert client.post("/_test/import", json=s2_doc).status_code == 204

    # Pre-import days (< 5) MUST be rejected with 422 on all three endpoints
    assert client.get("/summary", params={"as_of": 4}, headers=hdr("s2-ops")).status_code == 422
    assert client.get("/exposures", params={"as_of": 4}, headers=hdr("s2-ops")).status_code == 422
    assert client.get("/deployments/d1", params={"as_of": 4}, headers=hdr("s2-t1")).status_code == 422

    # as_of == 5 succeeds and shows exposure with via=["libh"]
    e5 = client.get("/exposures", params={"as_of": 5}, headers=hdr("s2-ops")).json()["exposures"]
    assert len(e5) == 1 and e5[0]["via"] == ["libh"] and e5[0]["ecosystem"] == "heron"

    # Pre-export idempotency replays VERBATIM Stage 2 response (no `requires` field!)
    rep = client.post(
        "/releases",
        json={"ecosystem": "heron", "package": "libh", "version": "1.0", "day": 2},
        headers=hdr("s2-feed", "s2-rel-1"),
    )
    assert rep.status_code == 201
    assert rep.json() == s2_rel_resp

    # Advance quarter to day 7 with a new scan fixing libh -> 2.0 and a release with requires
    assert client.post(
        "/releases",
        json={
            "ecosystem": "heron",
            "package": "apph",
            "version": "1.0",
            "day": 6,
            "requires": [{"package": "libh", "range": {"introduced": "2.0", "fixed": None}}],
        },
        headers=hdr("s2-feed", "s3-new-rel"),
    ).status_code == 201
    assert client.post(
        "/deployments/d1/scans",
        json={
            "day": 7,
            "packages": [
                {"ecosystem": "heron", "package": "apph", "version": "1.0"},
                {"ecosystem": "heron", "package": "libh", "version": "2.0"},
            ],
        },
        headers=hdr("s2-scanner", "s3-scan-7"),
    ).status_code == 200

    # SIGKILL container and verify history_floor_day (5), historical as_of=5/6/7, and requires survive!
    name = container_service["name"]
    subprocess.run(["docker", "kill", "-s", "KILL", name], check=True, capture_output=True)
    subprocess.run(["docker", "start", name], check=True, capture_output=True)
    _wait_healthy(container_service["base_url"])

    with httpx.Client(base_url=container_service["base_url"], timeout=5.0) as c2:
        assert c2.get("/summary", params={"as_of": 4}, headers=hdr("s2-ops")).status_code == 422
        assert c2.get("/summary", params={"as_of": 5}, headers=hdr("s2-ops")).json()["open_exposures"] == 1
        assert c2.get("/summary", params={"as_of": 6}, headers=hdr("s2-ops")).json()["open_exposures"] == 1
        assert c2.get("/summary", params={"as_of": 7}, headers=hdr("s2-ops")).json()["open_exposures"] == 0
        d1_5 = c2.get("/deployments/d1", params={"as_of": 5}, headers=hdr("s2-ops")).json()["deployment"]
        assert d1_5["last_scan_day"] == 4
        d1_7 = c2.get("/deployments/d1", params={"as_of": 7}, headers=hdr("s2-ops")).json()["deployment"]
        assert d1_7["last_scan_day"] == 7


# ---- 13. Stage 3: Phase 6 Rule 4 UNSAT diamond latency & paid-atom exactness ---------


def test_stage3_rule4_unsat_diamond_latency_and_exactness(client: httpx.Client) -> None:
    # 1. Exact 6x10 UNSAT diamond repro: p0 -> p1 -> p2 -> (q, r) with q needing s in [2.0.0, 3.0.0)
    #    and r needing s >= 3.0.0, 10 releases per package, slots=10. Must finish far under 1s.
    do_reset(client)
    k = 0

    def post_rel(pkg: str, ver: str, reqs: list[dict[str, Any]], day: int = 0) -> None:
        nonlocal k
        k += 1
        resp = client.post(
            "/releases",
            json={"ecosystem": "wren", "package": pkg, "version": ver, "day": day, "requires": reqs},
            headers=hdr("tok-feed", f"r4-rel-{k}"),
        )
        assert resp.status_code == 201, resp.text

    for p in ("p0", "p1", "p2", "q", "r", "s"):
        post_rel(p, "1.0.0", [])
    for i in range(10):
        post_rel("s", f"2.{i}.0", [])
        post_rel("s", f"3.{i}.0", [])
        post_rel("q", f"2.{i}.0", [{"package": "s", "range": {"introduced": "2.0.0", "fixed": "3.0.0"}}])
        post_rel("r", f"2.{i}.0", [{"package": "s", "range": {"introduced": "3.0.0", "fixed": None}}])
        post_rel(
            "p2",
            f"2.{i}.0",
            [
                {"package": "q", "range": {"introduced": "2.0.0", "fixed": None}},
                {"package": "r", "range": {"introduced": "2.0.0", "fixed": None}},
            ],
        )
        post_rel("p1", f"2.{i}.0", [{"package": "p2", "range": {"introduced": "2.0.0", "fixed": None}}])
        post_rel("p0", f"2.{i}.0", [{"package": "p1", "range": {"introduced": "2.0.0", "fixed": None}}])

    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A-diamond",
            "ecosystem": "wren",
            "package": "p0",
            "ranges": [{"introduced": None, "fixed": "2.0.0"}],
            "severity": 90,
            "likelihood": 500,
            "day": 0,
        },
        headers=hdr("tok-feed", "r4-adv-diamond"),
    ).status_code == 201
    assert client.post(
        "/deployments/d2/scans",
        json={
            "day": 0,
            "packages": [
                {"ecosystem": "wren", "package": p, "version": "1.0.0"}
                for p in ("p0", "p1", "p2", "q", "r", "s")
            ],
        },
        headers=hdr("tok-scanner", "r4-scan-diamond"),
    ).status_code == 200

    t0 = time.perf_counter()
    p_unsat = client.post("/plans", json={"day": 0, "slots": 10}, headers=hdr("tok-ops", "r4-plan-unsat"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert p_unsat.status_code == 201
    assert elapsed_ms < 500.0, f"6x10 UNSAT diamond took {elapsed_ms:.1f}ms (expected < 500ms)"
    unsat_pkgs = {u["package"] for u in p_unsat.json()["plan"]["upgrades"]}
    assert "p0" not in unsat_pkgs

    # 2. Add a single compatible r release (2.10.0 requiring s >= 2.5.0) -> 6-pkg bundle becomes SAT
    #    and Phase 6 MUST find and return the complete Rule-3-valid 6-package closing bundle.
    post_rel("r", "2.10.0", [{"package": "s", "range": {"introduced": "2.5.0", "fixed": None}}], day=1)
    t1 = time.perf_counter()
    p_sat = client.post("/plans", json={"day": 1, "slots": 10}, headers=hdr("tok-ops", "r4-plan-sat"))
    sat_ms = (time.perf_counter() - t1) * 1000.0
    assert p_sat.status_code == 201
    assert sat_ms < 500.0, f"6x10 SAT diamond took {sat_ms:.1f}ms (expected < 500ms)"
    sat_upgs = {u["package"]: u["version"] for u in p_sat.json()["plan"]["upgrades"]}
    assert set(sat_upgs.keys()) == {"p0", "p1", "p2", "q", "r", "s"}
    assert sat_upgs["r"] == "2.10.0"
    assert sat_upgs["s"].startswith("2.") and int(sat_upgs["s"].split(".")[1]) >= 5

    # 3. Tight-budget paid-shared-atom reuse in Phase 6 (6-pkg chain):
    #    lib 2.0.0 (clean) is paid by d2; lib 2.1.0 (vulnerable) is the newest Rule-3 eq-class leader.
    #    With slots=6 (1 for lib 2.0.0 + 5 remaining), d3's 6-pkg chain p0..p4->lib MUST reuse paid lib 2.0.0!
    do_reset(client)
    k = 0
    for p in ("p0", "p1", "p2", "p3", "p4", "lib"):
        post_rel(p, "1.0.0", [])
    post_rel("lib", "2.0.0", [])
    post_rel("lib", "2.1.0", [])
    post_rel("p4", "2.0.0", [{"package": "lib", "range": {"introduced": "2.0.0", "fixed": None}}])
    post_rel("p3", "2.0.0", [{"package": "p4", "range": {"introduced": "2.0.0", "fixed": None}}])
    post_rel("p2", "2.0.0", [{"package": "p3", "range": {"introduced": "2.0.0", "fixed": None}}])
    post_rel("p1", "2.0.0", [{"package": "p2", "range": {"introduced": "2.0.0", "fixed": None}}])
    post_rel("p0", "2.0.0", [{"package": "p1", "range": {"introduced": "2.0.0", "fixed": None}}])

    for aid, pkg, rng, sev in [
        ("A-lib-old", "lib", {"introduced": None, "fixed": "2.0.0"}, 95),
        ("A-lib-new", "lib", {"introduced": "2.1.0", "fixed": None}, 95),
        ("A-p0-chain", "p0", {"introduced": None, "fixed": "2.0.0"}, 50),
    ]:
        assert client.post(
            "/advisories",
            json={
                "advisory_id": aid,
                "ecosystem": "wren",
                "package": pkg,
                "ranges": [rng],
                "severity": sev,
                "likelihood": 500,
                "day": 0,
            },
            headers=hdr("tok-feed", f"r4-adv-{aid}"),
        ).status_code == 201

    assert client.post(
        "/deployments/d2/scans",
        json={"day": 0, "packages": [{"ecosystem": "wren", "package": "lib", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "r4-scan-d2"),
    ).status_code == 200
    assert client.post(
        "/deployments/d3/scans",
        json={
            "day": 0,
            "packages": [
                {"ecosystem": "wren", "package": p, "version": "1.0.0"}
                for p in ("p0", "p1", "p2", "p3", "p4", "lib")
            ],
        },
        headers=hdr("tok-scanner", "r4-scan-d3"),
    ).status_code == 200

    p_tight = client.post("/plans", json={"day": 0, "slots": 6}, headers=hdr("tok-ops", "r4-plan-tight"))
    assert p_tight.status_code == 201
    d3_upgs = {
        u["package"]: u["version"]
        for u in p_tight.json()["plan"]["upgrades"]
        if u["deployment_id"] == "d3"
    }
    assert d3_upgs == {
        "p0": "2.0.0",
        "p1": "2.0.0",
        "p2": "2.0.0",
        "p3": "2.0.0",
        "p4": "2.0.0",
        "lib": "2.0.0",
    }



# ---- 14. Stage 4: Amendments & Withdrawals -------------------------------------------


def test_stage4_amendments_and_withdrawals(client: httpx.Client) -> None:
    do_reset(client)

    # Releases: wren/lib 1.0.0, 1.1.0, 1.2.0, 1.3.0
    for i, ver in enumerate(("1.0.0", "1.1.0", "1.2.0", "1.3.0")):
        assert client.post(
            "/releases",
            json={"ecosystem": "wren", "package": "lib", "version": ver, "day": 0},
            headers=hdr("tok-feed", f"aw-r-{i}"),
        ).status_code == 201

    # Scan d1 on day 1 with lib 1.1.0, d2 with lib 1.2.0
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 1, "packages": [{"ecosystem": "wren", "package": "lib", "version": "1.1.0"}]},
        headers=hdr("tok-scanner", "aw-s1"),
    ).status_code == 200
    assert client.post(
        "/deployments/d2/scans",
        json={"day": 1, "packages": [{"ecosystem": "wren", "package": "lib", "version": "1.2.0"}]},
        headers=hdr("tok-scanner", "aw-s2"),
    ).status_code == 200

    # Publish advisory A1 on day 2 covering [1.0.0, 1.2.0), sev=50 (fix_by = 2 + 90 = 92)
    r_adv = client.post(
        "/advisories",
        json={
            "advisory_id": "A1",
            "ecosystem": "wren",
            "package": "lib",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.2.0"}],
            "severity": 50,
            "likelihood": 300,
            "day": 2,
        },
        headers=hdr("tok-feed", "aw-a1"),
    )
    assert r_adv.status_code == 201
    adv_body = r_adv.json()["advisory"]
    assert adv_body["amended_day"] is None
    assert adv_body["withdrawn_day"] is None

    # Only d1 is exposed on day 2 (fix_by = 2 + 90 = 92)
    e2 = client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"]
    assert len(e2) == 1 and e2[0]["deployment_id"] == "d1" and e2[0]["fix_by"] == 92
    assert e2[0]["accepted_until"] is None

    # Precedence & validation on /amendments and /withdrawal
    assert client.post("/advisories/A1/amendments", json={"day": 3, "severity": 80}, headers=hdr("tok-ops", "aw-forb")).status_code == 403
    assert client.post("/advisories/NO-SUCH/amendments", json={"bad": True}, headers=hdr("tok-feed", "aw-404")).status_code == 404
    assert client.post("/advisories/NO-SUCH/withdrawal", json={"bad": True}, headers=hdr("tok-feed", "aw-w404")).status_code == 404
    # Missing both ranges and severity -> 422
    assert client.post("/advisories/A1/amendments", json={"day": 3}, headers=hdr("tok-feed", "aw-empty")).status_code == 422
    # Invalid version for ecosystem -> 422
    assert client.post(
        "/advisories/A1/amendments",
        json={"day": 3, "ranges": [{"introduced": "1.0", "fixed": "2.0"}]},
        headers=hdr("tok-feed", "aw-badver"),
    ).status_code == 422
    # Extra field on withdrawal -> 422
    assert client.post(
        "/advisories/A1/withdrawal",
        json={"day": 3, "reason": "false positive"},
        headers=hdr("tok-feed", "aw-wextra"),
    ).status_code == 422
    # Stale time on amendment -> 409 stale_time
    r_st = client.post("/advisories/A1/amendments", json={"day": 1, "severity": 80}, headers=hdr("tok-feed", "aw-stale"))
    assert r_st.status_code == 409 and r_st.json()["error"]["code"] == "stale_time"

    # Day 5: Amend A1 severity -> 95 (dynamic fix_by for d1 becomes 2 + 7 = 9!) and expand ranges -> [1.0.0, 1.3.0) (opens d2 on day 5 with fix_by = 5 + 7 = 12!)
    r_am = client.post(
        "/advisories/A1/amendments",
        json={"day": 5, "ranges": [{"introduced": "1.0.0", "fixed": "1.3.0"}], "severity": 95},
        headers=hdr("tok-feed", "aw-am5"),
    )
    assert r_am.status_code == 200
    assert r_am.json()["advisory"]["amended_day"] == 5
    assert r_am.json()["advisory"]["severity"] == 95
    assert r_am.json()["advisory"]["withdrawn_day"] is None
    # Idempotency replay
    r_am_rep = client.post(
        "/advisories/A1/amendments",
        json={"day": 5, "ranges": [{"introduced": "1.0.0", "fixed": "1.3.0"}], "severity": 95},
        headers=hdr("tok-feed", "aw-am5"),
    )
    assert r_am_rep.status_code == 200 and r_am_rep.json() == r_am.json()

    # Check live exposures on day 5: d1 has opened_day=2, fix_by=9; d2 has opened_day=5, fix_by=12
    e5 = {e["deployment_id"]: e for e in client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"]}
    assert set(e5.keys()) == {"d1", "d2"}
    assert e5["d1"]["opened_day"] == 2 and e5["d1"]["fix_by"] == 9
    assert e5["d2"]["opened_day"] == 5 and e5["d2"]["fix_by"] == 12

    # Historical read on as_of=4 still uses old severity=50 (fix_by=92) and only d1!
    e4 = client.get("/exposures", params={"as_of": 4}, headers=hdr("tok-ops")).json()["exposures"]
    assert len(e4) == 1 and e4[0]["deployment_id"] == "d1" and e4[0]["fix_by"] == 92

    # Day 6: Amend severity only -> 75 (fix_by shifts to +30 -> d1: 32, d2: 35)
    r_am6 = client.post("/advisories/A1/amendments", json={"day": 6, "severity": 75}, headers=hdr("tok-feed", "aw-am6"))
    assert r_am6.status_code == 200 and r_am6.json()["advisory"]["amended_day"] == 6
    e6 = {e["deployment_id"]: e for e in client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"]}
    assert e6["d1"]["fix_by"] == 32 and e6["d2"]["fix_by"] == 35

    # Day 10: Withdraw A1 -> closes all exposures; historical as_of=9 still open, as_of=10 empty!
    r_wd = client.post("/advisories/A1/withdrawal", json={"day": 10}, headers=hdr("tok-feed", "aw-wd10"))
    assert r_wd.status_code == 200
    assert r_wd.json()["advisory"]["withdrawn_day"] == 10
    assert r_wd.json()["advisory"]["amended_day"] == 6
    assert client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"] == []
    assert len(client.get("/exposures", params={"as_of": 9}, headers=hdr("tok-ops")).json()["exposures"]) == 2
    assert client.get("/exposures", params={"as_of": 10}, headers=hdr("tok-ops")).json()["exposures"] == []

    # Amending, withdrawing, or flagging a withdrawn advisory -> 409 withdrawn (and persisted!)
    for ep, body, key in [
        ("/advisories/A1/amendments", {"day": 11, "severity": 80}, "aw-post-am"),
        ("/advisories/A1/withdrawal", {"day": 11}, "aw-post-wd"),
        ("/advisories/A1/exploited", {"day": 11}, "aw-post-ex"),
    ]:
        rr = client.post(ep, json=body, headers=hdr("tok-feed", key))
        assert rr.status_code == 409 and rr.json()["error"]["code"] == "withdrawn"
        # Idempotent replay of 409 withdrawn
        rr2 = client.post(ep, json=body, headers=hdr("tok-feed", key))
        assert rr2.status_code == 409 and rr2.json() == rr.json()


# ---- 15. Stage 4: Exploits Found Late (`since`) --------------------------------------


def test_stage4_exploits_found_late_and_known(client: httpx.Client) -> None:
    do_reset(client)

    assert client.post("/releases", json={"package": "libx", "version": "1.0.0", "day": 0}, headers=hdr("tok-feed", "ex-r1")).status_code == 201
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 1, "packages": [{"package": "libx", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "ex-s1"),
    ).status_code == 200
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A-ex",
            "package": "libx",
            "ranges": [{"introduced": "1.0.0", "fixed": None}],
            "severity": 60,
            "likelihood": 500,
            "day": 5,
        },
        headers=hdr("tok-feed", "ex-a1"),
    ).status_code == 201

    # Validation failures on `since` -> 422
    for idx, bad_since in enumerate([-1, 11, None, True, "6", 6.0]):
        r = client.post(
            "/advisories/A-ex/exploited",
            json={"day": 10, "since": bad_since},
            headers=hdr("tok-feed", f"ex-bad-{idx}"),
        )
        assert r.status_code == 422, f"bad_since={bad_since!r} got {r.status_code}"

    # `since` < published_day (5) -> 409 before_publication
    r_bp = client.post(
        "/advisories/A-ex/exploited",
        json={"day": 10, "since": 4},
        headers=hdr("tok-feed", "ex-bp"),
    )
    assert r_bp.status_code == 409 and r_bp.json()["error"]["code"] == "before_publication"
    # Replay of persisted refusal
    r_bp2 = client.post(
        "/advisories/A-ex/exploited",
        json={"day": 10, "since": 4},
        headers=hdr("tok-feed", "ex-bp"),
    )
    assert r_bp2.status_code == 409 and r_bp2.json() == r_bp.json()

    # Advance to day 10 with flag since=6
    r_ok = client.post(
        "/advisories/A-ex/exploited",
        json={"day": 10, "since": 6},
        headers=hdr("tok-feed", "ex-ok"),
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["advisory"]["exploited_day"] == 6

    # Re-flagging -> 409 already_exploited
    r_dup = client.post("/advisories/A-ex/exploited", json={"day": 10, "since": 7}, headers=hdr("tok-feed", "ex-dup"))
    assert r_dup.status_code == 409 and r_dup.json()["error"]["code"] == "already_exploited"

    # Reading the past NOW (as_of=7 without known): exploited is True (10x risk = 3*60*10 = 1800)
    s7_now = client.get("/summary", params={"as_of": 7}, headers=hdr("tok-ops")).json()
    assert s7_now == {"day": 7, "open_exposures": 1, "overdue": 0, "exploited_open": 1, "risk": 3 * 60 * 10}
    e7_now = client.get("/exposures", params={"as_of": 7}, headers=hdr("tok-ops")).json()["exposures"]
    assert e7_now[0]["exploited"] is True

    # Reading what was KNOWN on day 9 (before day 10 flag arrived!): exploited is False (risk = 3*60 = 180)
    s7_k9 = client.get("/summary", params={"as_of": 7, "known": 9}, headers=hdr("tok-ops")).json()
    assert s7_k9 == {"day": 7, "open_exposures": 1, "overdue": 0, "exploited_open": 0, "risk": 3 * 60}
    e7_k9 = client.get("/exposures", params={"as_of": 7, "known": 9}, headers=hdr("tok-ops")).json()["exposures"]
    assert e7_k9[0]["exploited"] is False

    # Reading what was KNOWN on day 10 (flag accepted on day 10): exploited is True!
    s7_k10 = client.get("/summary", params={"as_of": 7, "known": 10}, headers=hdr("tok-ops")).json()
    assert s7_k10 == s7_now

    # Day 5 (before since=6): exploited is False even now
    s5_now = client.get("/summary", params={"as_of": 5}, headers=hdr("tok-ops")).json()
    assert s5_now["exploited_open"] == 0 and s5_now["risk"] == 3 * 60


# ---- 16. Stage 4: Late Scans, Moment Ordering, and `known` Queries -------------------


def test_stage4_late_scans_and_known_queries(client: httpx.Client) -> None:
    do_reset(client)

    for i, ver in enumerate(("1.0.0", "2.0.0")):
        assert client.post(
            "/releases", json={"package": "lib", "version": ver, "day": 0}, headers=hdr("tok-feed", f"ls-r-{i}")
        ).status_code == 201

    # Day 0: Advisory A1 covers [1.0.0, 2.0.0), sev=90 (fix_by = opened_day + 7)
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A1",
            "package": "lib",
            "ranges": [{"introduced": "1.0.0", "fixed": "2.0.0"}],
            "severity": 90,
            "likelihood": 100,
            "day": 0,
        },
        headers=hdr("tok-feed", "ls-a1"),
    ).status_code == 201

    # Day 2: d1 scanned with 1.0.0 (opens A1 on day 2, fix_by=9)
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 2, "packages": [{"package": "lib", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "ls-s2"),
    ).status_code == 200

    # Day 10: d1 scanned with 1.0.0 again (still open from day 2); highest_accepted_day = 10
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 10, "packages": [{"package": "lib", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "ls-s10"),
    ).status_code == 200

    # Day 20: advance highest_accepted_day to 20 via a release
    assert client.post(
        "/releases", json={"package": "other", "version": "1.0.0", "day": 20}, headers=hdr("tok-feed", "ls-r20")
    ).status_code == 201

    # Late scan 15 days back (day 5 < 20 - 14 = 6) -> 409 stale_time (persisted!)
    r_too_old = client.post(
        "/deployments/d1/scans",
        json={"day": 5, "packages": [{"package": "lib", "version": "2.0.0"}]},
        headers=hdr("tok-scanner", "ls-stale5"),
    )
    assert r_too_old.status_code == 409 and r_too_old.json()["error"]["code"] == "stale_time"

    # Late scan EXACTLY 14 days back (day 6 == 20 - 14) with fixed version 2.0.0!
    # Splits d1's exposure: [day 2..6) closed on day 6, then REOPENED by day 10 scan -> opened_day=10, fix_by=17!
    # Crucially, response of POST /scans MUST return CURRENT deployment state (last_scan_day=10, version=1.0.0)!
    r_late6 = client.post(
        "/deployments/d1/scans",
        json={"day": 6, "packages": [{"package": "lib", "version": "2.0.0"}]},
        headers=hdr("tok-scanner", "ls-late6"),
    )
    assert r_late6.status_code == 200
    dep6 = r_late6.json()["deployment"]
    assert dep6["last_scan_day"] == 10
    assert dep6["packages"] == [{"ecosystem": "plain", "package": "lib", "version": "1.0.0"}]

    # Check live exposure NOW (day 20): opened_day=10, fix_by=17, overdue=True
    e_now = client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"]
    assert len(e_now) == 1 and e_now[0]["opened_day"] == 10 and e_now[0]["fix_by"] == 17 and e_now[0]["overdue"] is True

    # Reading as_of=8 NOW (includes late scan from day 6!): d1 ran 2.0.0 -> NO open exposure!
    assert client.get("/exposures", params={"as_of": 8}, headers=hdr("tok-ops")).json()["exposures"] == []
    assert client.get("/summary", params={"as_of": 8}, headers=hdr("tok-ops")).json()["open_exposures"] == 0
    d1_asof8 = client.get("/deployments/d1", params={"as_of": 8}, headers=hdr("tok-ops")).json()["deployment"]
    assert d1_asof8["last_scan_day"] == 6
    assert d1_asof8["packages"] == [{"ecosystem": "plain", "package": "lib", "version": "2.0.0"}]

    # Reading as_of=8, known=19 (BEFORE day 20 late scan arrived!): d1 still exposed from day 2!
    e8_k19 = client.get("/exposures", params={"as_of": 8, "known": 19}, headers=hdr("tok-ops")).json()["exposures"]
    assert len(e8_k19) == 1 and e8_k19[0]["opened_day"] == 2 and e8_k19[0]["fix_by"] == 9
    s8_k19 = client.get("/summary", params={"as_of": 8, "known": 19}, headers=hdr("tok-ops")).json()
    assert s8_k19["open_exposures"] == 1 and s8_k19["risk"] == 3 * 90

    # Reading as_of=12, known=19: before late scan, opened_day was 2 (fix_by=9 -> OVERDUE on day 12!)
    e12_k19 = client.get("/exposures", params={"as_of": 12, "known": 19}, headers=hdr("tok-ops")).json()["exposures"]
    assert len(e12_k19) == 1 and e12_k19[0]["opened_day"] == 2 and e12_k19[0]["overdue"] is True
    # Reading as_of=12, known=20 (or without known): late scan known -> opened_day=10, fix_by=17 -> NOT overdue on day 12!
    e12_k20 = client.get("/exposures", params={"as_of": 12, "known": 20}, headers=hdr("tok-ops")).json()["exposures"]
    assert len(e12_k20) == 1 and e12_k20[0]["opened_day"] == 10 and e12_k20[0]["overdue"] is False

    # Validation & precedence of `known`
    assert client.get("/summary", params={"known": 10}, headers=hdr("tok-ops")).status_code == 422  # without as_of
    assert client.get("/exposures", params={"known": 10}, headers=hdr("tok-ops")).status_code == 422  # without as_of
    assert client.get("/summary", params={"as_of": 10, "known": 9}, headers=hdr("tok-ops")).status_code == 422  # known < as_of
    assert client.get("/summary", params={"as_of": 10, "known": 21}, headers=hdr("tok-ops")).status_code == 422  # known > highest
    assert client.get("/summary?as_of=10&known=10&known=12", headers=hdr("tok-ops")).status_code == 422  # duplicate
    # Query validation (422) beats unknown deployment_id (404) on /exposures
    assert client.get("/exposures", params={"deployment_id": "no-such", "as_of": 10, "known": 9}, headers=hdr("tok-ops")).status_code == 422


# ---- 17. Stage 4: Accepted Risk & Rule 4 Exemption -----------------------------------


def test_stage4_acceptances_and_rule4(client: httpx.Client) -> None:
    do_reset(client)

    for i, ver in enumerate(("1.0.0", "2.0.0")):
        assert client.post("/releases", json={"package": "lib", "version": ver, "day": 0}, headers=hdr("tok-feed", f"ac-r-{i}")).status_code == 201
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A-acc",
            "package": "lib",
            "ranges": [{"introduced": "1.0.0", "fixed": "2.0.0"}],
            "severity": 90,
            "likelihood": 100,
            "day": 0,
        },
        headers=hdr("tok-feed", "ac-a1"),
    ).status_code == 201
    assert client.post(
        "/advisories/A-acc/exploited", json={"day": 0}, headers=hdr("tok-feed", "ac-ex")
    ).status_code == 200
    assert client.post(
        "/deployments/d2/scans",
        json={"day": 0, "packages": [{"package": "lib", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "ac-s2"),
    ).status_code == 200

    # Auth, validation, precedence
    assert client.post(
        "/acceptances", json={"deployment_id": "d2", "advisory_id": "A-acc", "until": 10, "day": 0}, headers=hdr("tok-feed", "ac-forb")
    ).status_code == 403
    assert client.post(
        "/acceptances", json={"deployment_id": "d2", "advisory_id": "A-acc", "until": 10, "day": 0}, headers=hdr("tok-t1", "ac-other")
    ).status_code == 404  # d2 belongs to t2!
    assert client.post(
        "/acceptances", json={"deployment_id": "d2", "advisory_id": "A-acc", "until": 2, "day": 3}, headers=hdr("tok-t2", "ac-bad-until")
    ).status_code == 422  # until < day
    assert client.post(
        "/acceptances", json={"deployment_id": "d2", "advisory_id": "NO-SUCH", "until": 10, "day": 1}, headers=hdr("tok-t2", "ac-noexp")
    ).status_code == 409  # not_exposed

    # Team t2 accepts A-acc on d2 from day 1 until day 10 (advances highest_accepted_day to 1)
    r_acc1 = client.post(
        "/acceptances",
        json={"deployment_id": "d2", "advisory_id": "A-acc", "until": 10, "day": 1},
        headers=hdr("tok-t2", "ac-1"),
    )
    assert r_acc1.status_code == 201
    assert r_acc1.json() == {"acceptance": {"deployment_id": "d2", "advisory_id": "A-acc", "from": 1, "until": 10}}

    # Stale time (day=0 < highest_accepted_day=1) beats 404/409
    r_st = client.post(
        "/acceptances", json={"deployment_id": "no-such", "advisory_id": "NO-SUCH", "until": 5, "day": 0}, headers=hdr("tok-ops", "ac-stale")
    )
    assert r_st.status_code == 409 and r_st.json()["error"]["code"] == "stale_time"

    # Ops adds overlapping shorter acceptance until day 8 on day 2 -> accepted_until remains max (10)!
    r_acc2 = client.post(
        "/acceptances",
        json={"deployment_id": "d2", "advisory_id": "A-acc", "until": 8, "day": 2},
        headers=hdr("tok-ops", "ac-2"),
    )
    assert r_acc2.status_code == 201

    # Advance to day 9 (> fix_by=7, so WOULD be overdue if not accepted!)
    # Plan on day 9 with slots=1: Rule 4 ignores accepted exposure -> plan upgrades MUST be empty!
    p9 = client.post("/plans", json={"day": 9, "slots": 1}, headers=hdr("tok-ops", "ac-p9"))
    assert p9.status_code == 201
    assert p9.json()["plan"]["upgrades"] == []

    # On day 9: accepted_until=10, overdue=False, exploited=True; summary has open=1, exploited_open=1, overdue=0, risk=0!
    e9 = client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"]
    assert len(e9) == 1
    assert e9[0]["accepted_until"] == 10 and e9[0]["overdue"] is False and e9[0]["exploited"] is True
    s9 = client.get("/summary", headers=hdr("tok-ops")).json()
    assert s9 == {"day": 9, "open_exposures": 1, "overdue": 0, "exploited_open": 1, "risk": 0}

    # On day 11 (after acceptance expires!): accepted_until=None, overdue=True, risk=5*90*50=22500, plan upgrades d2!
    p11 = client.post("/plans", json={"day": 11, "slots": 1}, headers=hdr("tok-ops", "ac-p11"))
    assert p11.status_code == 201
    assert p11.json()["plan"]["upgrades"] == [
        {"deployment_id": "d2", "ecosystem": "plain", "package": "lib", "version": "2.0.0"}
    ]
    e11 = client.get("/exposures", headers=hdr("tok-ops")).json()["exposures"]
    assert e11[0]["accepted_until"] is None and e11[0]["overdue"] is True
    s11 = client.get("/summary", headers=hdr("tok-ops")).json()
    assert s11 == {"day": 11, "open_exposures": 1, "overdue": 1, "exploited_open": 1, "risk": 5 * 90 * 50}


# ---- 18. Stage 3 -> Stage 4 Upgrade Import & SIGKILL Durability ----------------------


def test_stage3_to_stage4_upgrade_import_and_sigkill(container_service, client: httpx.Client) -> None:
    do_reset(client)

    s3_adv_resp = {
        "advisory": {
            "advisory_id": "A-s3",
            "ecosystem": "wren",
            "package": "libw",
            "ranges": [{"introduced": "1.0.0", "fixed": "2.0.0"}],
            "severity": 80,
            "likelihood": 400,
            "published_day": 3,
            "exploited_day": None,
        }
    }
    s3_state = {
        "highest_accepted_day": 10,
        "history_floor_day": 2,
        "teams": ["t1"],
        "caller_tokens": {
            "role:feed": "s3-feed",
            "role:ops": "s3-ops",
            "role:scanner": "s3-scanner",
            "team:t1": "s3-t1",
        },
        "seen_tokens": ["s3-feed", "s3-ops", "s3-scanner", "s3-t1"],
        "deployments": [
            {
                "deployment_id": "d1",
                "team_id": "t1",
                "criticality": 4,
                "windows": [0, 3, 6],
                "packages": [{"ecosystem": "wren", "package": "libw", "version": "1.0.0"}],
                "last_scan_day": 4,
                "settings_history": [{"day": 0, "criticality": 4, "windows": [0, 3, 6]}],
                "scan_history": [
                    {"day": 4, "packages": [{"ecosystem": "wren", "package": "libw", "version": "1.0.0"}]}
                ],
            }
        ],
        "releases": [
            {"ecosystem": "wren", "package": "libw", "version": "1.0.0", "day": 2, "requires": []},
            {"ecosystem": "wren", "package": "libw", "version": "2.0.0", "day": 5, "requires": []},
        ],
        "yanks": [],
        "freezes": [],
        "advisories": [s3_adv_resp["advisory"]],
        "exposures": [
            {
                "deployment_id": "d1",
                "advisory_id": "A-s3",
                "ecosystem": "wren",
                "package": "libw",
                "version": "1.0.0",
                "opened_day": 4,
                "fix_by": 34,
            }
        ],
        "exposure_history": [
            {
                "deployment_id": "d1",
                "advisory_id": "A-s3",
                "ecosystem": "wren",
                "package": "libw",
                "opened_day": 4,
                "fix_by": 34,
                "closed_day": None,
                "versions": [{"day": 4, "version": "1.0.0"}],
            }
        ],
        "plans": [],
        "idempotency": {
            "role:feed": {
                "s3-adv-1": {
                    "method": "POST",
                    "path": "/advisories",
                    "body_canonical": '{"advisory_id":"A-s3","day":3,"ecosystem":"wren","likelihood":400,"package":"libw","ranges":[{"fixed":"2.0.0","introduced":"1.0.0"}],"severity":80}',
                    "status": 201,
                    "response": s3_adv_resp,
                }
            }
        },
    }
    s3_doc = {
        "format": EXPORT_FORMAT_V3,
        "checksum": compute_export_checksum(EXPORT_FORMAT_V3, s3_state),
        "state": s3_state,
    }
    assert client.post("/_test/import", json=s3_doc).status_code == 204

    # 1. Pre-export idempotency replays VERBATIM Stage 3 response (no amended_day / withdrawn_day!)
    rep = client.post(
        "/advisories",
        json={
            "advisory_id": "A-s3",
            "ecosystem": "wren",
            "package": "libw",
            "ranges": [{"introduced": "1.0.0", "fixed": "2.0.0"}],
            "severity": 80,
            "likelihood": 400,
            "day": 3,
        },
        headers=hdr("s3-feed", "s3-adv-1"),
    )
    assert rep.status_code == 201 and rep.json() == s3_adv_resp

    # 2. Advisory read carries amended_day=None, withdrawn_day=None; exposure carries accepted_until=None
    adv_g = client.get("/advisories/A-s3", headers=hdr("s3-ops")).json()["advisory"]
    assert adv_g["amended_day"] is None and adv_g["withdrawn_day"] is None
    exps_10 = client.get("/exposures", headers=hdr("s3-ops")).json()["exposures"]
    assert len(exps_10) == 1 and exps_10[0]["accepted_until"] is None and exps_10[0]["opened_day"] == 4

    # 3. as_of respects Stage 3 history_floor_day (2), while known floor is imported highest_accepted_day (10)!
    assert client.get("/summary", params={"as_of": 1}, headers=hdr("s3-ops")).status_code == 422
    assert client.get("/summary", params={"as_of": 2}, headers=hdr("s3-ops")).status_code == 200
    assert client.get("/summary", params={"as_of": 5, "known": 9}, headers=hdr("s3-ops")).status_code == 422
    assert client.get("/summary", params={"as_of": 5, "known": 10}, headers=hdr("s3-ops")).status_code == 200

    # 4. Scan floor is imported highest_accepted_day (10): day 9 -> 409 stale_time, day 10 -> 200!
    r_sc9 = client.post(
        "/deployments/d1/scans",
        json={"day": 9, "packages": [{"ecosystem": "wren", "package": "libw", "version": "1.0.0"}]},
        headers=hdr("s3-scanner", "s4-sc9"),
    )
    assert r_sc9.status_code == 409 and r_sc9.json()["error"]["code"] == "stale_time"

    # Advance to day 15 via acceptance + late scan on day 12 fixing libw -> 2.0.0
    assert client.post(
        "/acceptances",
        json={"deployment_id": "d1", "advisory_id": "A-s3", "until": 20, "day": 15},
        headers=hdr("s3-t1", "s4-acc15"),
    ).status_code == 201
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 12, "packages": [{"ecosystem": "wren", "package": "libw", "version": "2.0.0"}]},
        headers=hdr("s3-scanner", "s4-late12"),
    ).status_code == 200

    # SIGKILL container and verify Stage 4 WAL + imported baseline + known queries survive identically!
    name = container_service["name"]
    subprocess.run(["docker", "kill", "-s", "KILL", name], check=True, capture_output=True)
    subprocess.run(["docker", "start", name], check=True, capture_output=True)
    _wait_healthy(container_service["base_url"])

    with httpx.Client(base_url=container_service["base_url"], timeout=5.0) as c2:
        # Post-import late scan on day 12 closed A-s3 on day 12; as_of=5 still open with opened_day=4!
        assert c2.get("/exposures", headers=hdr("s3-ops")).json()["exposures"] == []
        e5 = c2.get("/exposures", params={"as_of": 5}, headers=hdr("s3-ops")).json()["exposures"]
        assert len(e5) == 1 and e5[0]["opened_day"] == 4
        # At known=14 (before day 15 late scan arrived), day 13 still shows open!
        e13_k14 = c2.get("/exposures", params={"as_of": 13, "known": 14}, headers=hdr("s3-ops")).json()["exposures"]
        assert len(e13_k14) == 1 and e13_k14[0]["opened_day"] == 4
        # At known=15 (late scan arrived on day 15), day 13 shows closed!
        e13_k15 = c2.get("/exposures", params={"as_of": 13, "known": 15}, headers=hdr("s3-ops")).json()["exposures"]
        assert e13_k15 == []
        # Scan floor & known floor survived SIGKILL!
        assert c2.get("/summary", params={"as_of": 5, "known": 9}, headers=hdr("s3-ops")).status_code == 422
        r_sc9_after = c2.post(
            "/deployments/d1/scans",
            json={"day": 9, "packages": [{"ecosystem": "wren", "package": "libw", "version": "1.0.0"}]},
            headers=hdr("s3-scanner", "s4-sc9-after"),
        )
        assert r_sc9_after.status_code == 409 and r_sc9_after.json()["error"]["code"] == "stale_time"


def test_stage4_late_scan_edge_cases_and_known_pagination(client: httpx.Client) -> None:
    do_reset(client)

    assert client.post(
        "/releases", json={"ecosystem": "plain", "package": "lib", "version": "1.0.0", "day": 0}, headers=hdr("tok-feed", "ls-r1")
    ).status_code == 201
    assert client.post(
        "/advisories",
        json={
            "advisory_id": "A-edge",
            "ecosystem": "plain",
            "package": "lib",
            "ranges": [{"introduced": "1.0.0", "fixed": "2.0.0"}],
            "severity": 50,
            "likelihood": 100,
            "day": 1,
        },
        headers=hdr("tok-feed", "ls-a1"),
    ).status_code == 201

    # d1 scanned on day 2 and day 6 with lib@1.0.0; d2 never scanned until late scan on day 10
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 2, "packages": [{"ecosystem": "plain", "package": "lib", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "ls-d1-2"),
    ).status_code == 200
    assert client.post(
        "/advisories/A-edge/amendments",
        json={"day": 5, "severity": 90},
        headers=hdr("tok-feed", "ls-am5"),
    ).status_code == 200
    assert client.post(
        "/deployments/d1/scans",
        json={"day": 6, "packages": [{"ecosystem": "plain", "package": "lib", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "ls-d1-6"),
    ).status_code == 200
    assert client.post(
        "/advisories/A-edge/withdrawal",
        json={"day": 8},
        headers=hdr("tok-feed", "ls-wd8"),
    ).status_code == 200
    # Advance clock to day 10 via plan
    assert client.post("/plans", json={"day": 10, "slots": 0}, headers=hdr("tok-ops", "ls-p10")).status_code == 201

    # 1. Late scan on NEVER-SCANNED deployment d2 dated day 2 arrives on day 10!
    r_d2 = client.post(
        "/deployments/d2/scans",
        json={"day": 2, "packages": [{"ecosystem": "plain", "package": "lib", "version": "1.0.0"}]},
        headers=hdr("tok-scanner", "ls-d2-late2"),
    )
    assert r_d2.status_code == 200 and r_d2.json()["deployment"]["last_scan_day"] == 2

    # 2. Empty packages:[] late scan on d1 dated day 4 splits d1's exposure (closed day 4, reopened day 6!)
    r_d1_empty = client.post(
        "/deployments/d1/scans",
        json={"day": 4, "packages": []},
        headers=hdr("tok-scanner", "ls-d1-empty4"),
    )
    assert r_d1_empty.status_code == 200
    # Response still shows current deployment state (day 6 scan)
    assert r_d1_empty.json()["deployment"]["last_scan_day"] == 6
    assert len(r_d1_empty.json()["deployment"]["packages"]) == 1

    # On day 6 as known NOW: d1 has opened_day=6 (fix_by=6+7=13), d2 has opened_day=2 (fix_by=2+7=9)!
    # Verify pagination (limit=1 + after) with as_of=6, known=10!
    page1 = client.get("/exposures", params={"as_of": 6, "known": 10, "limit": 1}, headers=hdr("tok-ops")).json()
    assert page1["has_more"] is True and len(page1["exposures"]) == 1
    assert page1["exposures"][0]["deployment_id"] == "d1" and page1["exposures"][0]["opened_day"] == 6
    assert page1["exposures"][0]["fix_by"] == 13
    page2 = client.get(
        "/exposures",
        params={"as_of": 6, "known": 10, "limit": 1, "after": "d1/A-edge"},
        headers=hdr("tok-ops"),
    ).json()
    assert page2["has_more"] is False and len(page2["exposures"]) == 1
    assert page2["exposures"][0]["deployment_id"] == "d2" and page2["exposures"][0]["opened_day"] == 2
    assert page2["exposures"][0]["fix_by"] == 9

    # On day 6 as known at day 9 (BEFORE day 10 late scans!): only d1 exists, with opened_day=2 (fix_by=9)!
    k9 = client.get("/exposures", params={"as_of": 6, "known": 9}, headers=hdr("tok-ops")).json()["exposures"]
    assert len(k9) == 1 and k9[0]["deployment_id"] == "d1" and k9[0]["opened_day"] == 2 and k9[0]["fix_by"] == 9

    # On day 8 (withdrawn): neither d1 nor d2 is exposed
    assert client.get("/exposures", params={"as_of": 8}, headers=hdr("tok-ops")).json()["exposures"] == []

