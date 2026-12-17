"""Optimal multi-day Min-Cost Flow patch planner for Exposure Stage 1."""
from __future__ import annotations

import bisect
import heapq
import math
from dataclasses import dataclass
from typing import Any

from app.domain import (
    EXPLOITED_MULTIPLIER,
    OVERDUE_MULTIPLIER,
    ExposureState,
    compute_fix_by,
    version_in_ranges,
)
from app.strict_json import parse_version_tuple

COST_SCALE = 1000
INF_COST = 10**18


@dataclass(frozen=True)
class PlannerConfig:
    horizon: int = 14
    val_horizon: int = 35
    discount: float = 0.95
    headroom: float = 1.0
    headroom_decay: float = 1.0
    exploit_tau: float = 10.0
    proactive_spare_slots: bool = False
    proactive_use_expected_wait: bool = True
    max_bf_iters: int = 500


DEFAULT_CONFIG = PlannerConfig()


@dataclass(slots=True)
class _ActionItem:
    deployment_id: str
    package: str
    target_version: str
    in_window_today: bool
    allowed_days: list[int]
    cost_arr: list[int]
    total_benefit: float


def _expected_wait_days(windows_set: frozenset[int]) -> float:
    """Exact expected days a random-day advisory waits before the next maintenance window."""
    if len(windows_set) >= 7:
        return 0.0
    total = 0
    for d in range(7):
        best = 7
        for w in windows_set:
            diff = (w - d) % 7
            if diff < best:
                best = diff
        total += best
    return total / 7.0


def _precompute_advisory_models(
    state: ExposureState,
    day: int,
    horizon: int,
    val_horizon: int,
    discount: float,
    tau: float,
) -> tuple[dict[str, list[float]], dict[str, tuple[bool, float]], list[float], list[float]]:
    """Precompute discounted exploit factors over [0..horizon-1] and O(1) geometric tail tables."""
    # Discounted exploit factors E[E(day+k)] * discount^k for k in 0..horizon-1
    disc_pow = [discount ** k for k in range(horizon)]
    decay_h = [math.exp(-k / tau) for k in range(horizon)]

    # Prefix sums G1[n] = sum_{k=0..n-1} discount^k
    #             G2[n] = sum_{k=0..n-1} (discount * exp(-1/tau))^k
    r1 = discount
    r2 = discount * math.exp(-1.0 / tau)
    g1 = [0.0] * (val_horizon + 1)
    g2 = [0.0] * (val_horizon + 1)
    p1 = 1.0
    p2 = 1.0
    for k in range(val_horizon):
        g1[k + 1] = g1[k] + p1
        g2[k + 1] = g2[k] + p2
        p1 *= r1
        p2 *= r2

    disc_ef: dict[str, list[float]] = {}
    tail_params: dict[str, tuple[bool, float]] = {}  # adv_id -> (is_exploited, p_post)

    for adv_id, adv in state.advisories.items():
        if adv.exploited_day is not None:
            disc_ef[adv_id] = [EXPLOITED_MULTIPLIER * d for d in disc_pow]
            tail_params[adv_id] = (True, 1.0)
        elif adv.likelihood <= 0:
            disc_ef[adv_id] = disc_pow
            tail_params[adv_id] = (False, 0.0)
        else:
            p = adv.likelihood / 1000.0
            survived = max(0, day - adv.published_day)
            surv = math.exp(-survived / tau)
            p_post = (p * surv) / ((1.0 - p) + p * surv)
            c9 = (EXPLOITED_MULTIPLIER - 1.0) * p_post
            disc_ef[adv_id] = [
                disc_pow[0] if k == 0 else (1.0 + c9 * (1.0 - decay_h[k])) * disc_pow[k]
                for k in range(horizon)
            ]
            tail_params[adv_id] = (False, p_post)

    return disc_ef, tail_params, g1, g2


def _tail_discounted_risk(
    base: int,
    due: int,
    day: int,
    horizon: int,
    val_horizon: int,
    is_exploited: bool,
    p_post: float,
    g1: list[float],
    g2: list[float],
) -> float:
    """Exact O(1) discounted risk sum over k in [horizon, val_horizon - 1]."""
    if base == 0 or val_horizon <= horizon:
        return 0.0

    # For k in [horizon, split): day + k <= due (ov = 1)
    # For k in [split, val_horizon): day + k > due (ov = 5)
    split = due - day + 1
    if split < horizon:
        split = horizon
    elif split > val_horizon:
        split = val_horizon

    if is_exploited:
        s1 = EXPLOITED_MULTIPLIER * (g1[split] - g1[horizon])
        s2 = EXPLOITED_MULTIPLIER * (g1[val_horizon] - g1[split])
    elif p_post == 0.0:
        s1 = g1[split] - g1[horizon]
        s2 = g1[val_horizon] - g1[split]
    else:
        a = 1.0 + (EXPLOITED_MULTIPLIER - 1.0) * p_post
        b = (EXPLOITED_MULTIPLIER - 1.0) * p_post
        s1 = a * (g1[split] - g1[horizon]) - b * (g2[split] - g2[horizon])
        s2 = a * (g1[val_horizon] - g1[split]) - b * (g2[val_horizon] - g2[split])

    return base * (s1 + OVERDUE_MULTIPLIER * s2)


def _estimate_day_capacities(
    state: ExposureState,
    day: int,
    slots: int,
    horizon: int,
    headroom: float,
    headroom_decay: float,
) -> list[int]:
    """Estimate daily slot capacities from observed plan history without hardcoding."""
    weekday_latest: dict[int, int] = {}
    for p_day in sorted(state.plans.keys()):
        weekday_latest[p_day % 7] = state.plans[p_day]["slots"]

    if weekday_latest:
        fallback = sum(weekday_latest.values()) / len(weekday_latest)
    else:
        fallback = float(slots)

    caps = [0] * horizon
    caps[0] = slots
    h_factor = headroom
    for k in range(1, horizon):
        wd = (day + k) % 7
        est = float(weekday_latest.get(wd, fallback))
        caps[k] = max(0, int(round(est * h_factor)))
        h_factor *= headroom_decay
    return caps


def _choose_best_version(
    state: ExposureState,
    pkg: str,
    running_ver: tuple[int, int, int],
    open_adv_ids: list[str],
    open_fix_by: dict[str, int],
    crit: int,
    day: int,
    horizon: int,
    val_horizon: int,
    disc_ef: dict[str, list[float]],
    tail_params: dict[str, tuple[bool, float]],
    g1: list[float],
    g2: list[float],
    newest_clean_cache: dict[str, tuple[tuple[int, int, int], str] | None],
    zero_risk_h: list[float],
) -> tuple[str, list[float], float] | None:
    """Choose the newer released version closing >=1 open exposure with minimal remaining risk.

    Returns `(best_version_str, target_disc_daily_risk[0..horizon-1], target_tail_risk)`.
    """
    rels = state.sorted_releases.get(pkg)
    if not rels:
        return None

    if pkg not in newest_clean_cache:
        newest_ver, newest_str = rels[-1]
        pkg_adv_ids = state.advisories_by_package.get(pkg, ())
        if any(version_in_ranges(newest_ver, state.advisories[aid].ranges) for aid in pkg_adv_ids):
            newest_clean_cache[pkg] = None
        else:
            newest_clean_cache[pkg] = (newest_ver, newest_str)

    clean = newest_clean_cache[pkg]
    if clean is not None and clean[0] > running_ver:
        return clean[1], zero_risk_h, 0.0

    idx = bisect.bisect_right(rels, (running_ver, "\uffff"))
    if idx >= len(rels):
        return None

    pkg_adv_ids = state.advisories_by_package.get(pkg, ())
    open_adv_set = set(open_adv_ids)

    best_ver_str: str | None = None
    best_ver_tuple: tuple[int, int, int] | None = None
    best_total_risk = math.inf
    best_daily_risk: list[float] | None = None
    best_tail_risk = 0.0

    for cand_ver, cand_str in rels[idx:]:
        closes_any = False
        for aid in open_adv_set:
            if not version_in_ranges(cand_ver, state.advisories[aid].ranges):
                closes_any = True
                break
        if not closes_any:
            continue

        daily_risk = [0.0] * horizon
        tail_risk = 0.0
        total_risk = 0.0
        for aid in pkg_adv_ids:
            adv = state.advisories[aid]
            if not version_in_ranges(cand_ver, adv.ranges):
                continue
            base = crit * adv.severity
            if base == 0:
                continue
            due = open_fix_by[aid] if aid in open_fix_by else compute_fix_by(day, adv.severity)
            ef = disc_ef[aid]
            for k in range(horizon):
                ov = OVERDUE_MULTIPLIER if (day + k) > due else 1
                w = base * ov * ef[k]
                daily_risk[k] += w
                total_risk += w
            is_exp, p_post = tail_params[aid]
            tr = _tail_discounted_risk(base, due, day, horizon, val_horizon, is_exp, p_post, g1, g2)
            tail_risk += tr
            total_risk += tr

        if (
            best_ver_str is None
            or total_risk < best_total_risk - 1e-9
            or (abs(total_risk - best_total_risk) <= 1e-9 and cand_ver > best_ver_tuple)
        ):
            best_ver_str = cand_str
            best_ver_tuple = cand_ver
            best_total_risk = total_risk
            best_daily_risk = daily_risk
            best_tail_risk = tail_risk

    if best_ver_str is None or best_daily_risk is None:
        return None
    return best_ver_str, best_daily_risk, best_tail_risk


def _solve_min_cost_assignment(
    items: list[_ActionItem],
    caps: list[int],
    horizon: int,
    max_iters: int,
) -> list[int]:
    """Globally optimal multi-day assignment via incremental negative-cycle elimination."""
    n_items = len(items)
    if n_items == 0:
        return []

    unpatched = horizon
    free_node = horizon + 1
    num_nodes = horizon + 2

    # 1. Greedy initialization ordered by (unpatched_cost - best_cost) descending
    order: list[tuple[int, int, str, str, int]] = []
    for i, item in enumerate(items):
        ca = item.cost_arr
        ad = item.allowed_days
        best_c = ca[ad[0]]
        second_c = ca[ad[1]] if len(ad) > 1 else best_c
        max_c = ca[unpatched]
        order.append((-(max_c - best_c), -(second_c - best_c), item.deployment_id, item.package, i))
    order.sort()

    assign = [unpatched] * n_items
    used = [0] * (horizon + 1)
    day_items: list[set[int]] = [set() for _ in range(horizon)]

    for _, _, _, _, i in order:
        item = items[i]
        ca = item.cost_arr
        best_node = unpatched
        best_c = INF_COST
        for node in item.allowed_days:
            if node == unpatched or used[node] < caps[node]:
                c = ca[node]
                if c < best_c:
                    best_c = c
                    best_node = node
        assign[i] = best_node
        used[best_node] += 1
        if best_node < horizon:
            day_items[best_node].add(i)

    # 2. Build incremental residual edge matrices + lazy heaps for `unpatched` -> `v`
    edge_cost: list[list[int]] = [[INF_COST] * num_nodes for _ in range(num_nodes)]
    edge_item: list[list[int]] = [[-1] * num_nodes for _ in range(num_nodes)]

    unpatched_heaps: list[list[tuple[int, int]]] = [[] for _ in range(horizon)]
    for i, item in enumerate(items):
        if assign[i] == unpatched:
            ca = item.cost_arr
            cu = ca[unpatched]
            for v in item.allowed_days:
                if v < horizon:
                    unpatched_heaps[v].append((ca[v] - cu, i))
    for v in range(horizon):
        heapq.heapify(unpatched_heaps[v])

    def rebuild_day_row(u: int) -> None:
        row_c = [INF_COST] * num_nodes
        row_i = [-1] * num_nodes
        for i in day_items[u]:
            item = items[i]
            ca = item.cost_arr
            cu = ca[u]
            for v in item.allowed_days:
                if v == u:
                    continue
                delta = ca[v] - cu
                if delta < row_c[v]:
                    row_c[v] = delta
                    row_i[v] = i
        edge_cost[u] = row_c
        edge_item[u] = row_i

    def refresh_unpatched_row() -> None:
        row_c = edge_cost[unpatched]
        row_i = edge_item[unpatched]
        for v in range(horizon):
            h = unpatched_heaps[v]
            while h and assign[h[0][1]] != unpatched:
                heapq.heappop(h)
            if h:
                row_c[v], row_i[v] = h[0]
            else:
                row_c[v] = INF_COST
                row_i[v] = -1

    for u in range(horizon):
        rebuild_day_row(u)
    refresh_unpatched_row()

    # 3. Negative-cycle elimination on the (horizon + 2)-node residual graph
    for _ in range(max_iters):
        free_row = edge_cost[free_node]
        for node in range(horizon + 1):
            edge_cost[node][free_node] = 0 if (node == unpatched or used[node] < caps[node]) else INF_COST
            free_row[node] = 0 if used[node] > 0 else INF_COST

        edges: list[tuple[int, int, int]] = []
        for u in range(num_nodes):
            row = edge_cost[u]
            for v in range(num_nodes):
                w = row[v]
                if w < INF_COST:
                    edges.append((u, v, w))

        dist = [0] * num_nodes
        parent = [-1] * num_nodes
        x = -1
        for _step in range(num_nodes):
            x = -1
            for u, v, w in edges:
                nd = dist[u] + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    x = v
            if x == -1:
                break

        if x == -1:
            break

        curr = x
        for _ in range(num_nodes):
            curr = parent[curr]

        cycle: list[int] = []
        v = curr
        while True:
            cycle.append(v)
            v = parent[v]
            if v == curr:
                break
        cycle.reverse()

        cycle_len = len(cycle)
        cyc_cost = 0
        for idx in range(cycle_len):
            u = cycle[idx]
            nxt = cycle[(idx + 1) % cycle_len]
            cyc_cost += edge_cost[u][nxt]
        if cyc_cost >= 0:
            break

        dirty_days: set[int] = set()
        dirty_unpatched = False
        moves: list[tuple[int, int, int]] = []
        for idx in range(cycle_len):
            u = cycle[idx]
            nxt = cycle[(idx + 1) % cycle_len]
            if u == free_node or nxt == free_node:
                continue
            item_idx = edge_item[u][nxt]
            assert item_idx >= 0
            moves.append((item_idx, u, nxt))

        for item_idx, u, nxt in moves:
            assign[item_idx] = nxt
            used[u] -= 1
            used[nxt] += 1
            if u < horizon:
                day_items[u].remove(item_idx)
                dirty_days.add(u)
            else:
                dirty_unpatched = True
            if nxt < horizon:
                day_items[nxt].add(item_idx)
                dirty_days.add(nxt)
            else:
                dirty_unpatched = True
                item = items[item_idx]
                ca = item.cost_arr
                cu = ca[unpatched]
                for tv in item.allowed_days:
                    if tv < horizon:
                        heapq.heappush(unpatched_heaps[tv], (ca[tv] - cu, item_idx))

        for u in dirty_days:
            rebuild_day_row(u)
        if dirty_unpatched:
            refresh_unpatched_row()

    return assign


def _select_proactive_upgrades(
    state: ExposureState,
    day: int,
    remaining_slots: int,
    selected_pairs: set[tuple[str, str]],
    config: PlannerConfig,
) -> list[dict[str, str]]:
    """Fill spare slots with proactive freshness upgrades to safe newer versions."""
    if remaining_slots <= 0:
        return []

    wd = day % 7
    pkg_install_counts: dict[str, int] = {}
    for dep in state.deployments.values():
        for pkg in dep.packages:
            pkg_install_counts[pkg] = pkg_install_counts.get(pkg, 0) + 1

    pkg_safe_newest: dict[str, tuple[tuple[int, int, int], str] | None] = {}

    def get_safe_newest(pkg: str) -> tuple[tuple[int, int, int], str] | None:
        if pkg in pkg_safe_newest:
            return pkg_safe_newest[pkg]
        rels = state.sorted_releases.get(pkg)
        if not rels:
            pkg_safe_newest[pkg] = None
            return None
        adv_ids = state.advisories_by_package.get(pkg, ())
        for cand_ver, cand_str in reversed(rels):
            if not any(
                version_in_ranges(cand_ver, state.advisories[aid].ranges)
                for aid in adv_ids
            ):
                pkg_safe_newest[pkg] = (cand_ver, cand_str)
                return pkg_safe_newest[pkg]
        pkg_safe_newest[pkg] = None
        return None

    candidates: list[tuple[float, str, str, str]] = []
    for did in state.sorted_deployment_ids:
        dep = state.deployments[did]
        if wd not in dep.windows_set:
            continue
        if config.proactive_use_expected_wait:
            window_weight = 0.2 + _expected_wait_days(dep.windows_set)
        else:
            window_weight = 7.0 / len(dep.windows_set)
        for pkg, running in dep.packages.items():
            if (did, pkg) in selected_pairs:
                continue
            safe = get_safe_newest(pkg)
            if safe is None:
                continue
            target_ver, target_str = safe
            running_ver = parse_version_tuple(running)
            assert running_ver is not None
            if not (target_ver > running_ver):
                continue

            pop = pkg_install_counts.get(pkg, 1)
            adv_hist = len(state.advisories_by_package.get(pkg, ()))
            pkg_activity = pop + 2.0 * adv_hist
            score = dep.criticality * window_weight * pkg_activity
            candidates.append((-score, did, pkg, target_str))

    candidates.sort()
    return [
        {"deployment_id": did, "package": pkg, "version": target_str}
        for _, did, pkg, target_str in candidates[:remaining_slots]
    ]


def compute_plan(
    state: ExposureState,
    day: int,
    slots: int,
    config: PlannerConfig = DEFAULT_CONFIG,
) -> list[dict[str, str]]:
    """Compute the optimal compliant patch plan for `day` with `slots` budget."""
    if slots <= 0:
        return []

    horizon = config.horizon
    val_horizon = max(horizon, config.val_horizon)
    wd_today = day % 7
    disc_ef, tail_params, g1, g2 = _precompute_advisory_models(
        state, day, horizon, val_horizon, config.discount, config.exploit_tau
    )
    caps = _estimate_day_capacities(
        state, day, slots, horizon, config.headroom, config.headroom_decay
    )
    newest_clean_cache: dict[str, tuple[tuple[int, int, int], str] | None] = {}
    zero_risk_h = [0.0] * horizon

    flow_items: list[_ActionItem] = []
    in_window_closable: list[tuple[float, str, str, str]] = []

    for did in state.sorted_deployment_ids:
        held = state.exposures.get(did)
        if not held:
            continue
        dep = state.deployments[did]
        in_win_today = wd_today in dep.windows_set

        by_pkg: dict[str, list[str]] = {}
        for adv_id, exp in held.items():
            by_pkg.setdefault(exp.package, []).append(adv_id)

        for pkg, open_adv_ids in sorted(by_pkg.items()):
            running = dep.packages.get(pkg)
            if running is None:
                continue
            running_ver = parse_version_tuple(running)
            assert running_ver is not None

            open_fix_by = {aid: held[aid].fix_by for aid in open_adv_ids}
            chosen = _choose_best_version(
                state=state,
                pkg=pkg,
                running_ver=running_ver,
                open_adv_ids=open_adv_ids,
                open_fix_by=open_fix_by,
                crit=dep.criticality,
                day=day,
                horizon=horizon,
                val_horizon=val_horizon,
                disc_ef=disc_ef,
                tail_params=tail_params,
                g1=g1,
                g2=g2,
                newest_clean_cache=newest_clean_cache,
                zero_risk_h=zero_risk_h,
            )
            if chosen is None:
                continue
            target_str, target_daily_risk, target_tail_risk = chosen

            cur_daily_risk = [0.0] * horizon
            cur_tail_risk = 0.0
            for aid in open_adv_ids:
                adv = state.advisories[aid]
                base = dep.criticality * adv.severity
                if base == 0:
                    continue
                due = open_fix_by[aid]
                ef = disc_ef[aid]
                for k in range(horizon):
                    ov = OVERDUE_MULTIPLIER if (day + k) > due else 1
                    cur_daily_risk[k] += base * ov * ef[k]
                is_exp, p_post = tail_params[aid]
                cur_tail_risk += _tail_discounted_risk(
                    base, due, day, horizon, val_horizon, is_exp, p_post, g1, g2
                )

            prefix = [0.0] * (horizon + 1)
            for k in range(horizon):
                prefix[k + 1] = prefix[k] + (cur_daily_risk[k] - target_daily_risk[k])
            total_benefit = prefix[horizon] + (cur_tail_risk - target_tail_risk)

            if in_win_today:
                in_window_closable.append((-total_benefit, did, pkg, target_str))

            if total_benefit <= 0.0:
                continue

            allowed_days = [k for k in range(horizon) if (day + k) % 7 in dep.windows_set]
            allowed_days.append(horizon)

            cost_arr = [INF_COST] * (horizon + 1)
            for k in allowed_days:
                if k < horizon:
                    cost_arr[k] = int(round(prefix[k] * COST_SCALE))
                else:
                    cost_arr[horizon] = int(round(total_benefit * COST_SCALE))

            flow_items.append(
                _ActionItem(
                    deployment_id=did,
                    package=pkg,
                    target_version=target_str,
                    in_window_today=in_win_today,
                    allowed_days=allowed_days,
                    cost_arr=cost_arr,
                    total_benefit=total_benefit,
                )
            )

    assignment = _solve_min_cost_assignment(flow_items, caps, horizon, config.max_bf_iters)

    upgrades: list[dict[str, str]] = []
    selected_pairs: set[tuple[str, str]] = set()
    for i, assigned_day in enumerate(assignment):
        if assigned_day == 0:
            item = flow_items[i]
            upgrades.append(
                {
                    "deployment_id": item.deployment_id,
                    "package": item.package,
                    "version": item.target_version,
                }
            )
            selected_pairs.add((item.deployment_id, item.package))

    # Spec §1 Rule 4 guarantee
    if len(upgrades) < slots and in_window_closable:
        in_window_closable.sort()
        for _, did, pkg, target_str in in_window_closable:
            if len(upgrades) >= slots:
                break
            if (did, pkg) in selected_pairs:
                continue
            upgrades.append(
                {
                    "deployment_id": did,
                    "package": pkg,
                    "version": target_str,
                }
            )
            selected_pairs.add((did, pkg))

    # Optional proactive freshness upgrades on spare slots
    if config.proactive_spare_slots and len(upgrades) < slots:
        proactive = _select_proactive_upgrades(
            state=state,
            day=day,
            remaining_slots=slots - len(upgrades),
            selected_pairs=selected_pairs,
            config=config,
        )
        upgrades.extend(proactive)

    upgrades.sort(key=lambda u: (u["deployment_id"], u["package"]))
    return upgrades
