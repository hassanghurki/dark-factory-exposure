"""Multi-seed benchmark for Stage 2 patch planner against the Stage 2 starting policy.

Uses `world_2.py` and `held.py`'s `quarter_score` across default and `largest()` quarters.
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
import world_2  # noqa: E402

from app.domain import ExposureState, exposure_weight, version_in_ranges  # noqa: E402
from app.planner import DEFAULT_CONFIG, PlannerConfig, compute_plan  # noqa: E402
from app.strict_json import (  # noqa: E402
    validate_advisory_body,
    validate_change_body,
    validate_exploited_body,
    validate_freeze_body,
    validate_plan_body,
    validate_release_body,
    validate_reset_body,
    validate_scan_body,
    validate_token_body,
    validate_yank_body,
)
from app.versions import version_order  # noqa: E402


def starting_policy_plan(state: ExposureState, day: int, slots: int) -> list[dict[str, str]]:
    """Exact implementation of Stage 2 starting policy."""
    if slots <= 0:
        return []
    wd = day % 7
    ranked: list[tuple[int, str, str, str, str, list[tuple[tuple, str]]]] = []

    for did in state.sorted_deployment_ids:
        dep = state.deployments[did]
        if wd not in dep.windows_set or state.is_frozen(did, day):
            continue
        held_exps = state.exposures[did]
        for aid, exp in held_exps.items():
            adv = state.advisories[aid]
            pkg_key = (exp.ecosystem, exp.package)
            running_ver = version_order(exp.ecosystem, exp.version)
            pkg_map = state.releases.get(pkg_key, {})
            closers = [
                (cand_ver, cand_str)
                for cand_ver, cand_str in state.sorted_releases.get(pkg_key, ())
                if pkg_map[cand_ver].yanked_day is None
                and cand_ver > running_ver
                and not version_in_ranges(cand_ver, adv.ranges)
            ]
            if not closers:
                continue
            w = exposure_weight(dep.criticality, adv.severity, adv.exploited_day, exp.fix_by, day)
            ranked.append((-w, did, aid, exp.ecosystem, exp.package, closers))

    ranked.sort(key=lambda x: (x[0], x[1], x[2]))
    upgrades: list[dict[str, str]] = []
    done: set[tuple[str, str, str]] = set()
    shared_used: set[tuple[str, str, tuple]] = set()
    used_slots = 0

    for _, did, _aid, eco, pkg, closers in ranked:
        if (did, eco, pkg) in done:
            continue
        chosen_str: str | None = None
        chosen_vk: tuple | None = None
        adds_slot = False
        for cand_ver, cand_str in closers:
            if eco == "plain":
                if used_slots + 1 <= slots:
                    chosen_str, chosen_vk, adds_slot = cand_str, cand_ver, True
                    break
            else:
                skey = (eco, pkg, cand_ver)
                if skey in shared_used:
                    chosen_str, chosen_vk, adds_slot = cand_str, cand_ver, False
                    break
                if used_slots + 1 <= slots:
                    chosen_str, chosen_vk, adds_slot = cand_str, cand_ver, True
                    break
        if chosen_str is None:
            continue
        done.add((did, eco, pkg))
        if adds_slot:
            used_slots += 1
            if eco != "plain":
                shared_used.add((eco, pkg, chosen_vk))
        upgrades.append(
            {
                "deployment_id": did,
                "ecosystem": eco,
                "package": pkg,
                "version": chosen_str,
            }
        )
    return upgrades


class InProcessService:
    """Fast in-process adapter implementing the world_2.py Service interface."""

    def __init__(self, planner_fn) -> None:
        self.planner_fn = planner_fn
        self.state = ExposureState()
        self.plan_times: list[float] = []

    def reset(self, body: dict[str, Any]) -> None:
        self.state = ExposureState.from_reset(validate_reset_body(body))

    def get(self, path: str, token: str, **params) -> dict[str, Any]:
        caller = self.state.tokens[token]
        if path == "/summary":
            return self.state.summary()
        if path == "/exposures":
            dep_id = params.get("deployment_id")
            eco = params.get("ecosystem")
            limit = int(params.get("limit", 100))
            after_raw = params.get("after")
            after = tuple(after_raw.split("/")) if after_raw else None
            exps, has_more = self.state.list_exposures(caller, dep_id, eco, limit, after)
            return {"exposures": exps, "has_more": has_more}
        if path.startswith("/deployments/"):
            did = path.split("/", 2)[2]
            return {"deployment": self.state.deployments[did].to_api_dict()}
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
        if path.startswith("/advisories/") and path.endswith("/exploited"):
            aid = path.split("/")[2]
            v = validate_exploited_body(body)
            self.state.apply_event({"op": "exploited", "data": {"advisory_id": aid, "day": v["day"]}})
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


def _worker_run(task: tuple[str, int, bool, PlannerConfig | None, bool]) -> tuple[str, int, float, float]:
    label, seed, is_largest, config, do_audit = task
    q = world_2.make_quarter(seed, **world_2.largest()) if is_largest else world_2.make_quarter(seed)
    if config is None:
        fn = starting_policy_plan
    else:
        fn = lambda st, d, s, cfg=config: compute_plan(st, d, s, cfg)
    svc = InProcessService(fn)
    world = world_2.World(q, svc, stage=2)
    result = world.play()
    if do_audit:
        world_2.audit(world)
    avg_ms = sum(svc.plan_times) / max(1, len(svc.plan_times))
    max_ms = max(svc.plan_times, default=0.0)
    return label, result.loss, avg_ms, max_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Stage 2 patch planner")
    parser.add_argument("--sweep", action="store_true", help="Run hyperparameter sweep")
    parser.add_argument("--seeds", type=int, default=10, help="Number of default seeds")
    parser.add_argument("--largest-seeds", type=int, default=3, help="Number of largest() seeds")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    specs = [(f"default-{s}", s, False) for s in range(1, args.seeds + 1)] + [
        (f"largest-{s}", 100 + s, True) for s in range(1, args.largest_seeds + 1)
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        print(f"Computing Stage 2 baselines across {len(specs)} quarters ({args.workers} workers)...", flush=True)
        base_tasks = [(lbl, seed, is_lg, None, True) for lbl, seed, is_lg in specs]
        baselines = {lbl: loss for lbl, loss, _, _ in pool.map(_worker_run, base_tasks)}

        if args.sweep:
            configs: list[tuple[str, PlannerConfig]] = [
                ("base H=14 V=35 g=0.95 pig=T pro=F", PlannerConfig(horizon=14, val_horizon=35, discount=0.95, piggyback_clean_non_exposed=True, proactive_spare_slots=False)),
                ("pig=F pro=F", PlannerConfig(horizon=14, val_horizon=35, discount=0.95, piggyback_clean_non_exposed=False, proactive_spare_slots=False)),
                ("pig=T pro=T (all)", PlannerConfig(horizon=14, val_horizon=35, discount=0.95, piggyback_clean_non_exposed=True, proactive_spare_slots=True, proactive_shared_only=False)),
                ("pig=T pro=T (shared only)", PlannerConfig(horizon=14, val_horizon=35, discount=0.95, piggyback_clean_non_exposed=True, proactive_spare_slots=True, proactive_shared_only=True)),
                ("H=14 V=45 g=0.97 pig=T pro=T(sh)", PlannerConfig(horizon=14, val_horizon=45, discount=0.97, piggyback_clean_non_exposed=True, proactive_spare_slots=True, proactive_shared_only=True)),
                ("H=21 V=45 g=0.95 pig=T pro=T(sh)", PlannerConfig(horizon=21, val_horizon=45, discount=0.95, piggyback_clean_non_exposed=True, proactive_spare_slots=True, proactive_shared_only=True)),
                ("H=14 V=35 g=0.95 h=0.85 pig=T pro=T", PlannerConfig(horizon=14, val_horizon=35, discount=0.95, headroom=0.85, piggyback_clean_non_exposed=True, proactive_spare_slots=True, proactive_shared_only=False)),
                ("H=14 V=35 g=0.95 h=0.75 pig=T pro=T", PlannerConfig(horizon=14, val_horizon=35, discount=0.95, headroom=0.75, piggyback_clean_non_exposed=True, proactive_spare_slots=True, proactive_shared_only=False)),
                ("H=14 V=35 g=0.95 it=40 step=0.35", PlannerConfig(horizon=14, val_horizon=35, discount=0.95, lagrangian_iters=40, step_scale=0.35, piggyback_clean_non_exposed=True, proactive_spare_slots=True)),
                ("H=14 V=35 g=0.95 it=40 step=0.70", PlannerConfig(horizon=14, val_horizon=35, discount=0.95, lagrangian_iters=40, step_scale=0.70, piggyback_clean_non_exposed=True, proactive_spare_slots=True)),
            ]
            print("\n--- Parallel Hyperparameter Sweep (10 default + 3 largest) ---", flush=True)
            for name, cfg in configs:
                tasks = [(lbl, seed, is_lg, cfg, True) for lbl, seed, is_lg in specs]
                results = list(pool.map(_worker_run, tasks))
                def_sc = [held.quarter_score(loss, baselines[lbl]) for lbl, loss, _, _ in results if lbl.startswith("default-")]
                lg_sc = [held.quarter_score(loss, baselines[lbl]) for lbl, loss, _, _ in results if lbl.startswith("largest-")]
                all_sc = def_sc + lg_sc
                avg_ms = sum(a for _, _, a, _ in results) / len(results)
                max_ms = max(m for _, _, _, m in results)
                print(
                    f"{name:36s} | all={sum(all_sc)/len(all_sc):5.2f} | def={sum(def_sc)/len(def_sc):5.2f} | "
                    f"lg={sum(lg_sc)/len(lg_sc):5.2f} | avg={avg_ms:5.1f}ms | max={max_ms:5.1f}ms",
                    flush=True,
                )
            return

        print("\n--- Evaluating DEFAULT_CONFIG with full world_2.audit() ---", flush=True)
        print(f"Config: {DEFAULT_CONFIG}", flush=True)
        tasks = [(lbl, seed, is_lg, DEFAULT_CONFIG, True) for lbl, seed, is_lg in specs]
        results = list(pool.map(_worker_run, tasks))
        def_scores: list[float] = []
        lg_scores: list[float] = []
        for lbl, loss, avg_ms, max_ms in results:
            base = baselines[lbl]
            sc = held.quarter_score(loss, base)
            (def_scores if lbl.startswith("default-") else lg_scores).append(sc)
            print(
                f"  {lbl:12s} | baseline={base:11,d} | ours={loss:11,d} | "
                f"score={sc:5.1f} | plan_avg={avg_ms:5.2f}ms | plan_max={max_ms:6.2f}ms",
                flush=True,
            )
        print(f"\nDefault quarters ({len(def_scores)}): mean quarter_score = {sum(def_scores)/len(def_scores):.2f}")
        print(f"Largest quarters ({len(lg_scores)}): mean quarter_score = {sum(lg_scores)/len(lg_scores):.2f}")
        all_s = def_scores + lg_scores
        print(f"Overall ({len(all_s)}):          mean quarter_score = {sum(all_s)/len(all_s):.2f}")


if __name__ == "__main__":
    main()
