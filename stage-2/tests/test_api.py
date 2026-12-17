"""Comprehensive unit, adversarial contract, upgrade, dashboard, crash-recovery, and concurrency tests for Stage 2."""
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
from app.storage import EXPORT_FORMAT_V1, PersistentStore, compute_export_checksum  # noqa: E402
from app.strict_json import validate_reset_body  # noqa: E402
from app.versions import same_version, version_order  # noqa: E402

IMAGE_TAG = os.environ.get("EXPOSURE_TEST_IMAGE", "exposure-stage-2")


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
    """Start the built Stage 2 Docker container."""
    port = _free_port()
    name = f"exposure-stage2-test-{uuid.uuid4().hex[:8]}"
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

    # Release without ecosystem defaults to plain; response includes "ecosystem": "plain"
    r = client.post("/releases", json={"package": "libz", "version": "1.0.0", "day": 0}, headers=hdr("tok-feed", "r-plain-1"))
    assert r.status_code == 201
    assert r.json() == {"release": {"ecosystem": "plain", "package": "libz", "version": "1.0.0", "day": 0}}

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
        assert resp.json()["release"] == {"ecosystem": eco, "package": "libz", "version": ver, "day": 0}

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

    # Stage 2 export -> re-import round trip preserves everything
    exp2 = client.get("/_test/export").json()
    assert exp2["format"] == "exposure.stage2.snapshot.v1"
    do_reset(client)
    assert client.post("/_test/import", json=exp2).status_code == 204
    assert client.get("/summary", headers=hdr("s1-ops")).json()["day"] == 7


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
