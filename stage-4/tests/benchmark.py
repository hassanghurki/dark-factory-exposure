"""Multi-seed, multi-profile benchmark for Stage 4 patch planner against Stage 4 starting policy.

Uses `world_4.py` and `held.py`'s `quarter_score` across `standard`, `shared`, `staggered`,
`interrupted`, and `largest(profile)` quarters with full `world_4.audit(world, days="all")` verification.
Run with:
    /Users/ghurki/hackaton/starfield-buildathon-2026/.venv/bin/python -u tests/benchmark.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
from pathlib import Path
from typing import Any

STAGE_DIR = Path(__file__).resolve().parents[1]
TEST_DIR = Path("/Users/ghurki/hackaton/starfield-buildathon-2026/challenges/exposure/test")
sys.path.insert(0, str(STAGE_DIR))
sys.path.insert(0, str(TEST_DIR))

import held  # noqa: E402
import world_4  # noqa: E402

from app.domain import (  # noqa: E402
    ExposureState,
    PkgKey,
    compute_fix_by,
    exposure_weight,
    version_in_ranges,
)
from app.planner import (  # noqa: E402
    DEFAULT_CONFIG,
    PlannerConfig,
    SharedAtom,
    UpgradeMap,
    _build_dep_eco_running,
    _first_broken_requirement,
    _newer_valid_releases,
    compute_plan,
)
from app.strict_json import (  # noqa: E402
    validate_acceptance_body,
    validate_advisory_body,
    validate_amendment_body,
    validate_change_body,
    validate_exploited_body,
    validate_freeze_body,
    validate_plan_body,
    validate_release_body,
    validate_reset_body,
    validate_scan_body,
    validate_token_body,
    validate_withdrawal_body,
    validate_yank_body,
)
from app.versions import version_order  # noqa: E402


def _min_size_closing_bundle(
    state: ExposureState,
    eco: str,
    eco_running: dict[PkgKey, tuple],
    existing_eco: UpgradeMap,
    paid_atoms: set[SharedAtom],
    remaining_slots: int,
    target_pk: PkgKey,
    closers: list[tuple[tuple, str]],
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
) -> UpgradeMap | None:
    """Find a fewest-upgrades Rule-3-valid set joining `existing_eco` within `remaining_slots`."""
    if target_pk in existing_eco or target_pk not in eco_running:
        return None
    is_plain = eco == "plain"

    def extra_cost(chosen: UpgradeMap) -> int:
        if is_plain:
            return len(chosen)
        return sum(1 for pk, (vk, _) in chosen.items() if (pk[0], pk[1], vk) not in paid_atoms)

    max_len = min(len(eco_running) - len(existing_eco), remaining_slots if is_plain else len(eco_running))
    for limit in range(1, max_len + 1):
        seen: set[frozenset[tuple[PkgKey, tuple]]] = set()

        def dfs(chosen: UpgradeMap) -> UpgradeMap | None:
            sig = frozenset((k, v[0]) for k, v in chosen.items())
            if sig in seen:
                return None
            seen.add(sig)
            if extra_cost(chosen) > remaining_slots:
                return None
            merged = dict(existing_eco)
            merged.update(chosen)
            problem = _first_broken_requirement(state, eco, eco_running, merged)
            if problem is None:
                return chosen
            if len(chosen) >= limit:
                return None
            holder_pk, _, dep_pk, wanted, _ = problem
            options: list[tuple[PkgKey, tuple, str]] = []
            if dep_pk not in chosen and dep_pk not in existing_eco and dep_pk in eco_running:
                for dv, ds in _newer_valid_releases(state, dep_pk, eco_running[dep_pk], valid_rel_cache):
                    if wanted.contains(dv):
                        options.append((dep_pk, dv, ds))
            if holder_pk not in chosen and holder_pk not in existing_eco and holder_pk in eco_running:
                for hv, hs in _newer_valid_releases(state, holder_pk, eco_running[holder_pk], valid_rel_cache):
                    options.append((holder_pk, hv, hs))
            for npk, nv, ns in options:
                nxt = dict(chosen)
                nxt[npk] = (nv, ns)
                found = dfs(nxt)
                if found is not None:
                    return found
            return None

        for tv, ts in closers:
            found = dfs({target_pk: (tv, ts)})
            if found is not None:
                return found
    return None


def starting_policy_plan(state: ExposureState, day: int, slots: int) -> list[dict[str, str]]:
    """Exact implementation of Stage 4 starting policy from spec/stage-4.md.

    Stage 3 starting policy with every open exposure accepted on the plan's day left off the list.
    """
    if slots <= 0:
        return []
    wd = day % 7
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]] = {}
    ranked: list[tuple[int, str, str, str, str, list[tuple[tuple, str]]]] = []
    dep_eco_running: dict[str, dict[str, dict[PkgKey, tuple]]] = {}

    for did in state.sorted_deployment_ids:
        dep = state.deployments[did]
        if wd not in dep.windows_set or state.is_frozen(did, day):
            continue
        dep_eco_running[did] = _build_dep_eco_running(dep)
        held_exps = state.exposures[did]
        for aid, exp in held_exps.items():
            if state.accepted_until(did, aid, day) is not None:
                continue
            adv = state.advisories[aid]
            pkg_key = (exp.ecosystem, exp.package)
            running_ver = version_order(exp.ecosystem, exp.version)
            newer = _newer_valid_releases(state, pkg_key, running_ver, valid_rel_cache)
            closers = [
                (cand_ver, cand_str)
                for cand_ver, cand_str in newer
                if not version_in_ranges(cand_ver, adv.ranges)
            ]
            if not closers:
                continue
            due = compute_fix_by(exp.opened_day, adv.severity)
            w = exposure_weight(dep.criticality, adv.severity, adv.exploited_day, due, day)
            ranked.append((-w, did, aid, exp.ecosystem, exp.package, closers))

    ranked.sort(key=lambda x: (x[0], x[1], x[2]))
    dep_upgrades: dict[str, dict[str, UpgradeMap]] = {did: {} for did in dep_eco_running}
    paid_atoms: set[SharedAtom] = set()
    used_slots = 0

    while used_slots < slots:
        added_single = False
        for _, did, _aid, eco, pkg, closers in ranked:
            if used_slots >= slots:
                break
            pk = (eco, pkg)
            existing = dep_upgrades[did].get(eco, {})
            if pk in existing:
                continue
            eco_run = dep_eco_running[did][eco]
            for cv, cs in closers:
                extra_s = 1 if (eco == "plain" or (eco, pkg, cv) not in paid_atoms) else 0
                if used_slots + extra_s > slots:
                    continue
                trial = dict(existing)
                trial[pk] = (cv, cs)
                if _first_broken_requirement(state, eco, eco_run, trial) is None:
                    dep_upgrades[did][eco] = trial
                    used_slots += extra_s
                    if eco != "plain":
                        paid_atoms.add((eco, pkg, cv))
                    added_single = True
                    break
            if added_single:
                break

        if added_single:
            continue

        added_bundle = False
        for _, did, _aid, eco, pkg, closers in ranked:
            pk = (eco, pkg)
            existing = dep_upgrades[did].get(eco, {})
            if pk in existing:
                continue
            eco_run = dep_eco_running[did][eco]
            found = _min_size_closing_bundle(
                state,
                eco,
                eco_run,
                existing,
                paid_atoms,
                slots - used_slots,
                pk,
                closers,
                valid_rel_cache,
            )
            if found is not None:
                merged = dict(existing)
                merged.update(found)
                dep_upgrades[did][eco] = merged
                if eco == "plain":
                    used_slots += len(found)
                else:
                    for fpk, (fvk, _) in found.items():
                        atom = (fpk[0], fpk[1], fvk)
                        if atom not in paid_atoms:
                            paid_atoms.add(atom)
                            used_slots += 1
                added_bundle = True
                break
        if not added_bundle:
            break

    upgrades: list[dict[str, str]] = []
    for did in sorted(dep_upgrades.keys()):
        for eco in sorted(dep_upgrades[did].keys()):
            for (_, pkg), (_, vs) in sorted(dep_upgrades[did][eco].items()):
                upgrades.append(
                    {"deployment_id": did, "ecosystem": eco, "package": pkg, "version": vs}
                )
    return upgrades


class InProcessService:
    """Fast in-process adapter implementing the world_4.py Service interface."""

    def __init__(self, planner_fn) -> None:
        self.planner_fn = planner_fn
        self.state = ExposureState()
        self.plan_times: list[float] = []

    def reset(self, body: dict[str, Any]) -> None:
        self.state = ExposureState.from_reset(validate_reset_body(body))

    def get(self, path: str, token: str, **params) -> dict[str, Any]:
        caller = self.state.tokens[token]
        as_of_raw = params.get("as_of")
        as_of = int(as_of_raw) if as_of_raw is not None else None
        known_raw = params.get("known")
        known = int(known_raw) if known_raw is not None else None
        if path == "/summary":
            return self.state.summary(as_of=as_of, known=known)
        if path == "/exposures":
            dep_id = params.get("deployment_id")
            eco = params.get("ecosystem")
            limit = int(params.get("limit", 100))
            after_raw = params.get("after")
            after = tuple(after_raw.split("/")) if after_raw else None
            exps, has_more = self.state.list_exposures(
                caller, dep_id, eco, limit, after, as_of=as_of, known=known
            )
            return {"exposures": exps, "has_more": has_more}
        if path.startswith("/deployments/"):
            did = path.split("/", 2)[2]
            dep = self.state.deployments[did]
            if as_of is None or as_of == self.state.highest_accepted_day:
                return {"deployment": dep.to_api_dict()}
            return {"deployment": dep.to_api_dict_at(as_of)}
        if path.startswith("/advisories/"):
            aid = path.split("/", 2)[2]
            return {"advisory": self.state.advisories[aid].to_api_dict()}
        raise ValueError(f"unexpected GET {path}")

    def post(self, path: str, token: str, body: dict[str, Any], _key: str) -> tuple[int, dict[str, Any]]:
        _ = self.state.tokens[token]
        if path == "/releases":
            v = validate_release_body(body)
            self.state.apply_event({"op": "release", "data": v})
            return 201, {"release": v}
        if path == "/yanks":
            v = validate_yank_body(body)
            rec = self.state.get_release((v["ecosystem"], v["package"]), v["version"])
            assert rec is not None
            self.state.apply_event({"op": "yank", "data": v})
            return 200, {
                "yank": {
                    "ecosystem": v["ecosystem"],
                    "package": v["package"],
                    "version": rec.version_str,
                    "day": v["day"],
                }
            }
        if path == "/freezes":
            v = validate_freeze_body(body)
            self.state.apply_event({"op": "freeze", "data": v})
            return 201, {"freeze": v}
        if path == "/advisories":
            v = validate_advisory_body(body)
            self.state.apply_event({"op": "advisory", "data": v})
            return 201, {"advisory": self.state.advisories[v["advisory_id"]].to_api_dict()}
        if path.startswith("/advisories/") and path.endswith("/amendments"):
            aid = path.split("/")[2]
            adv = self.state.advisories[aid]
            v = validate_amendment_body(body, adv.ecosystem)
            self.state.apply_event({"op": "amendment", "data": {"advisory_id": aid, **v}})
            return 200, {"advisory": self.state.advisories[aid].to_api_dict()}
        if path.startswith("/advisories/") and path.endswith("/withdrawal"):
            aid = path.split("/")[2]
            v = validate_withdrawal_body(body)
            self.state.apply_event({"op": "withdrawal", "data": {"advisory_id": aid, "day": v["day"]}})
            return 200, {"advisory": self.state.advisories[aid].to_api_dict()}
        if path.startswith("/advisories/") and path.endswith("/exploited"):
            aid = path.split("/")[2]
            v = validate_exploited_body(body)
            ev: dict[str, Any] = {"advisory_id": aid, "day": v["day"]}
            if "since" in v:
                ev["since"] = v["since"]
            self.state.apply_event({"op": "exploited", "data": ev})
            return 200, {"advisory": self.state.advisories[aid].to_api_dict()}
        if path.startswith("/deployments/") and path.endswith("/scans"):
            did = path.split("/")[2]
            v = validate_scan_body(body)
            self.state.apply_event(
                {
                    "op": "scan",
                    "data": {"deployment_id": did, "day": v["day"], "packages": v["packages"]},
                }
            )
            return 200, {"deployment": self.state.deployments[did].to_api_dict()}
        if path.startswith("/deployments/") and path.endswith("/changes"):
            did = path.split("/")[2]
            v = validate_change_body(body)
            self.state.apply_event({"op": "change", "data": {"deployment_id": did, **v}})
            return 200, {"deployment": self.state.deployments[did].to_api_dict()}
        if path == "/acceptances":
            v = validate_acceptance_body(body)
            self.state.apply_event({"op": "acceptance", "data": v})
            return 201, {
                "acceptance": {
                    "deployment_id": v["deployment_id"],
                    "advisory_id": v["advisory_id"],
                    "from": v["day"],
                    "until": v["until"],
                }
            }
        if path == "/tokens":
            v = validate_token_body(body)
            self.state.apply_event({"op": "token", "data": v})
            resp = {"token": {k: v[k] for k in v if k != "token"}}
            return 200, resp
        if path == "/plans":
            v = validate_plan_body(body)
            t0 = time.perf_counter()
            upgrades = self.planner_fn(self.state, v["day"], v["slots"])
            self.plan_times.append((time.perf_counter() - t0) * 1000.0)
            self.state.apply_event(
                {"op": "plan", "data": {"day": v["day"], "slots": v["slots"], "upgrades": upgrades}}
            )
            return 201, {"plan": {"day": v["day"], "slots": v["slots"], "upgrades": upgrades}}
        raise ValueError(f"unexpected POST {path}")


def _worker_run(
    task: tuple[str, str, int, bool, PlannerConfig | None, str | None]
) -> tuple[str, str, int, float, float]:
    label, profile, seed, is_largest, config, audit_mode = task
    if is_largest:
        q = world_4.make_quarter(seed, profile=profile, **world_4.largest(profile))
    else:
        q = world_4.make_quarter(seed, profile=profile)
    if config is None:
        fn = starting_policy_plan
    else:
        fn = lambda st, d, s, cfg=config: compute_plan(st, d, s, cfg)
    svc = InProcessService(fn)
    world = world_4.World(q, svc, stage=4)
    result = world.play()
    if audit_mode == "all":
        world_4.audit(world, days="all")
    elif audit_mode == "default":
        world_4.audit(world)
    avg_ms = sum(svc.plan_times) / max(1, len(svc.plan_times))
    max_ms = max(svc.plan_times, default=0.0)
    return label, profile, result.loss, avg_ms, max_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Stage 4 patch planner")
    parser.add_argument("--sweep", action="store_true", help="Run hyperparameter sweep")
    parser.add_argument("--seeds", type=int, default=5, help="Default seeds per profile")
    parser.add_argument("--largest-seeds", type=int, default=2, help="largest() seeds per profile")
    parser.add_argument("--audit-all", action="store_true", help="Audit all days on default runs")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    specs: list[tuple[str, str, int, bool]] = []
    for profile in world_4.PROFILES:
        for s in range(1, args.seeds + 1):
            specs.append((f"{profile}-{s}", profile, s, False))
        for s in range(1, args.largest_seeds + 1):
            specs.append((f"{profile}-lg-{s}", profile, 100 + s, True))

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        print(
            f"Computing Stage 4 baselines across {len(specs)} quarters ({args.workers} workers)...",
            flush=True,
        )
        base_tasks = [(lbl, prof, seed, is_lg, None, "default") for lbl, prof, seed, is_lg in specs]
        baselines = {lbl: loss for lbl, _, loss, _, _ in pool.map(_worker_run, base_tasks)}

        if args.sweep:
            configs: list[tuple[str, PlannerConfig]] = [
                ("default (Bellman+HMM+dedup+LF)", DEFAULT_CONFIG),
                ("bellman_day0=False", PlannerConfig(bellman_day0=False)),
                ("no HMM", PlannerConfig(hmm_enabled=False)),
                ("no pending-scan dedup", PlannerConfig(pending_scan_dedup=False)),
                ("no late-flag model", PlannerConfig(late_flag_share=0.0)),
                ("low_sev_acc=0.10", PlannerConfig(low_sev_accept_rate=0.10)),
                ("hmm_up=0.15 hmm_down=0.04", PlannerConfig(hmm_up_trans=0.15, hmm_down_trans=0.04)),
                ("H=14 V=40 g=0.95", PlannerConfig(val_horizon=40, discount=0.95)),
            ]
            print("\n--- Multi-Profile Stage 4 Hyperparameter Sweep ---", flush=True)
            for name, cfg in configs:
                tasks = [(lbl, prof, seed, is_lg, cfg, "default") for lbl, prof, seed, is_lg in specs]
                results = list(pool.map(_worker_run, tasks))
                by_p: dict[str, list[float]] = {p: [] for p in world_4.PROFILES}
                for lbl, prof, loss, _, _ in results:
                    by_p[prof].append(held.quarter_score(loss, baselines[lbl]))
                all_sc = [s for lst in by_p.values() for s in lst]
                avg_ms = sum(a for _, _, _, a, _ in results) / len(results)
                max_ms = max(m for _, _, _, _, m in results)
                print(
                    f"{name:34s} | all={sum(all_sc)/len(all_sc):5.2f} | "
                    f"std={sum(by_p['standard'])/len(by_p['standard']):5.2f} | "
                    f"shr={sum(by_p['shared'])/len(by_p['shared']):5.2f} | "
                    f"stg={sum(by_p['staggered'])/len(by_p['staggered']):5.2f} | "
                    f"int={sum(by_p['interrupted'])/len(by_p['interrupted']):5.2f} | "
                    f"avg={avg_ms:5.1f}ms | max={max_ms:5.1f}ms",
                    flush=True,
                )
            return

        audit_mode = "all" if args.audit_all else "default"
        print(f"\n--- Evaluating DEFAULT_CONFIG with world_4.audit(days={audit_mode!r}) ---", flush=True)
        print(f"Config: {DEFAULT_CONFIG}", flush=True)
        tasks = [(lbl, prof, seed, is_lg, DEFAULT_CONFIG, audit_mode) for lbl, prof, seed, is_lg in specs]
        results = list(pool.map(_worker_run, tasks))
        by_p: dict[str, list[float]] = {p: [] for p in world_4.PROFILES}
        for lbl, prof, loss, avg_ms, max_ms in results:
            base = baselines[lbl]
            sc = held.quarter_score(loss, base)
            by_p[prof].append(sc)
            print(
                f"  {lbl:18s} | baseline={base:11,d} | ours={loss:11,d} | "
                f"score={sc:5.1f} | plan_avg={avg_ms:5.2f}ms | plan_max={max_ms:6.2f}ms",
                flush=True,
            )
        for prof in world_4.PROFILES:
            lst = by_p[prof]
            print(f"Profile {prof:12s} ({len(lst):2d}): mean quarter_score = {sum(lst)/len(lst):.2f}")
        all_s = [s for lst in by_p.values() for s in lst]
        print(f"Overall              ({len(all_s):2d}): mean quarter_score = {sum(all_s)/len(all_s):.2f}")


if __name__ == "__main__":
    main()
