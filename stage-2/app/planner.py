"""Multi-day Lagrangian shared-slot & freeze-aware patch planner for Exposure Stage 2."""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any

from app.domain import (
    EXPLOITED_MULTIPLIER,
    OVERDUE_MULTIPLIER,
    ExposureState,
    PkgKey,
    compute_fix_by,
    version_in_ranges,
)
from app.versions import version_order


@dataclass(frozen=True)
class PlannerConfig:
    horizon: int = 14
    val_horizon: int = 30
    discount: float = 0.94
    headroom: float = 1.0
    headroom_decay: float = 1.0
    exploit_tau: float = 10.0
    lagrangian_iters: int = 40
    step_scale: float = 0.35
    piggyback_clean_non_exposed: bool = True
    proactive_spare_slots: bool = True
    proactive_shared_only: bool = True
    proactive_use_expected_wait: bool = True


DEFAULT_CONFIG = PlannerConfig()


@dataclass(slots=True)
class _PlainItem:
    deployment_id: str
    ecosystem: str
    package: str
    target_ver_key: tuple
    target_version: str
    in_window_today: bool
    allowed_days: list[int]  # subset of [0..horizon-1] plus horizon
    cost_arr: list[float]    # length horizon + 1
    total_benefit: float


@dataclass(slots=True)
class _FamilyMember:
    deployment_id: str
    allowed_days: list[int]  # subset of [0..horizon-1]
    cost_arr: list[float]    # length horizon + 1
    unpatched_cost: float


@dataclass(slots=True)
class _SharedFamily:
    ecosystem: str
    package: str
    target_ver_key: tuple
    target_version: str
    members: list[_FamilyMember]
    # day k -> list of (member_idx, cost_arr[k]) for members available on day k
    day_members: list[list[tuple[int, float]]]
    active_days: list[int]
    has_day0: bool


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
    disc_pow = [discount ** k for k in range(horizon)]
    decay_h = [math.exp(-k / tau) for k in range(horizon)]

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
    tail_params: dict[str, tuple[bool, float]] = {}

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


def _get_valid_releases(
    state: ExposureState,
    pkg_key: PkgKey,
    cache: dict[PkgKey, list[tuple[tuple, str]]],
) -> list[tuple[tuple, str]]:
    """Return sorted non-yanked `(ver_key, released_ver_str)` list for `pkg_key`."""
    cached = cache.get(pkg_key)
    if cached is not None:
        return cached
    rels = state.sorted_releases.get(pkg_key)
    if not rels:
        cache[pkg_key] = []
        return []
    pkg_map = state.releases[pkg_key]
    valid = [(vk, vs) for vk, vs in rels if pkg_map[vk].yanked_day is None]
    cache[pkg_key] = valid
    return valid


def _choose_best_version(
    state: ExposureState,
    pkg_key: PkgKey,
    running_ver: tuple,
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
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
    newest_clean_cache: dict[PkgKey, tuple[tuple, str] | None],
    zero_risk_h: list[float],
) -> tuple[tuple, str, list[float], float] | None:
    """Choose the newer non-yanked release closing >=1 open exposure with minimal remaining risk.

    Ties break toward the newest non-yanked release to maximize future advisory immunity
    and shared-slot alignment across deployments.
    """
    valid_rels = _get_valid_releases(state, pkg_key, valid_rel_cache)
    if not valid_rels:
        return None

    if pkg_key not in newest_clean_cache:
        newest_ver, newest_str = valid_rels[-1]
        pkg_adv_ids = state.advisories_by_package.get(pkg_key, ())
        if any(version_in_ranges(newest_ver, state.advisories[aid].ranges) for aid in pkg_adv_ids):
            newest_clean_cache[pkg_key] = None
        else:
            newest_clean_cache[pkg_key] = (newest_ver, newest_str)

    clean = newest_clean_cache[pkg_key]
    if clean is not None and clean[0] > running_ver:
        return clean[0], clean[1], zero_risk_h, 0.0

    # Binary search for first release strictly newer than running_ver
    idx = bisect.bisect_right(valid_rels, (running_ver, "\uffff"))
    if idx >= len(valid_rels):
        return None

    pkg_adv_ids = state.advisories_by_package.get(pkg_key, ())
    open_adv_set = set(open_adv_ids)

    best_ver_key: tuple | None = None
    best_ver_str: str | None = None
    best_total_risk = math.inf
    best_daily_risk: list[float] | None = None
    best_tail_risk = 0.0

    for cand_ver, cand_str in valid_rels[idx:]:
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
            tr = _tail_discounted_risk(
                base, due, day, horizon, val_horizon, is_exp, p_post, g1, g2
            )
            tail_risk += tr
            total_risk += tr

        if (
            best_ver_key is None
            or total_risk < best_total_risk - 1e-9
            or (abs(total_risk - best_total_risk) <= 1e-9 and cand_ver > best_ver_key)
        ):
            best_ver_key = cand_ver
            best_ver_str = cand_str
            best_total_risk = total_risk
            best_daily_risk = daily_risk
            best_tail_risk = tail_risk

    if best_ver_key is None or best_ver_str is None or best_daily_risk is None:
        return None
    return best_ver_key, best_ver_str, best_daily_risk, best_tail_risk


def _solve_family_ufl(
    fam: _SharedFamily,
    lam: list[float],
    allow_day0: bool = True,
    force_day0: bool = False,
) -> tuple[float, list[int]]:
    """Solve uncapacitated facility location for one shared-slot family over H days.

    Minimizes: sum_{k in K} lam[k] + sum_{m in members} min_{k in (K cap avail_m) U {H}} cost_m[k].
    When `force_day0=True`, day 0 is forced into K with 0 slot cost (used to compute V_today).
    Returns `(objective_value, chosen_days_list)`.
    """
    members = fam.members
    n_m = len(members)
    day_members = fam.day_members

    # Fast path for single-member families: exact O(|active_days|) minimum
    if n_m == 1:
        m0 = members[0]
        ca = m0.cost_arr
        if force_day0:
            best_v = ca[0]
            best_k = 0
            for k in fam.active_days:
                if k == 0:
                    continue
                v = ca[k] + lam[k]
                if v < best_v:
                    best_v = v
                    best_k = k
            return (best_v, [0]) if best_k == 0 else (best_v, [0, best_k])
        best_v = m0.unpatched_cost
        best_k = -1
        for k in fam.active_days:
            if not allow_day0 and k == 0:
                continue
            v = ca[k] + lam[k]
            if v < best_v:
                best_v = v
                best_k = k
        return (best_v, [] if best_k == -1 else [best_k])

    best_c = [m.unpatched_cost for m in members]
    chosen: list[int] = []
    chosen_set: set[int] = set()
    slot_cost = 0.0

    if force_day0:
        chosen.append(0)
        chosen_set.add(0)
        for m_idx, c0 in day_members[0]:
            if c0 < best_c[m_idx]:
                best_c[m_idx] = c0

    # Candidate days to consider adding
    if allow_day0 and not force_day0:
        cand_days = fam.active_days
    else:
        cand_days = [k for k in fam.active_days if k != 0]

    # Greedy-add loop
    while True:
        best_k = -1
        best_gain = 1e-9
        for k in cand_days:
            if k in chosen_set:
                continue
            saving = 0.0
            for m_idx, ck in day_members[k]:
                diff = best_c[m_idx] - ck
                if diff > 0.0:
                    saving += diff
            gain = saving - lam[k]
            if gain > best_gain:
                best_gain = gain
                best_k = k
        if best_k == -1:
            break
        chosen.append(best_k)
        chosen_set.add(best_k)
        slot_cost += lam[best_k]
        for m_idx, ck in day_members[best_k]:
            if ck < best_c[m_idx]:
                best_c[m_idx] = ck

    # 1-drop local search (never drops forced day 0)
    if len(chosen) > (1 if force_day0 else 1):
        improved = True
        while improved and len(chosen) > (1 if force_day0 else 0):
            improved = False
            for drop_k in list(chosen):
                if force_day0 and drop_k == 0:
                    continue
                # Compute penalty of dropping drop_k
                extra_member_cost = 0.0
                for m_idx, ck in day_members[drop_k]:
                    if best_c[m_idx] < ck - 1e-12:
                        continue
                    # Find second-best cost among remaining chosen days
                    m = members[m_idx]
                    alt = m.unpatched_cost
                    ca = m.cost_arr
                    for other_k in chosen:
                        if other_k != drop_k:
                            co = ca[other_k]
                            if co < alt:
                                alt = co
                    extra_member_cost += alt - best_c[m_idx]
                if lam[drop_k] - extra_member_cost > 1e-9:
                    chosen.remove(drop_k)
                    chosen_set.remove(drop_k)
                    slot_cost -= lam[drop_k]
                    # Recompute best_c cleanly
                    best_c = [m.unpatched_cost for m in members]
                    for k in chosen:
                        for m_idx, ck in day_members[k]:
                            if ck < best_c[m_idx]:
                                best_c[m_idx] = ck
                    improved = True
                    break

    total_obj = slot_cost + sum(best_c)
    return total_obj, chosen


def _compute_lagrangian_shadow_prices(
    plain_items: list[_PlainItem],
    families: list[_SharedFamily],
    caps: list[int],
    horizon: int,
    config: PlannerConfig,
) -> list[float]:
    """Compute future daily slot shadow prices via projected subgradient ascent."""
    lam = [0.0] * horizon
    if not plain_items and not families:
        return lam

    # Determine scale-invariant step size from initial day-0 / overall benefits
    unit_vals: list[float] = []
    for item in plain_items:
        unit_vals.append(item.total_benefit)
    for fam in families:
        unit_vals.append(sum(m.unpatched_cost for m in fam.members))
    unit_vals.sort(reverse=True)
    ref_idx = min(len(unit_vals) - 1, max(0, caps[0] - 1))
    unit_scale = max(1.0, unit_vals[ref_idx])

    iters = config.lagrangian_iters
    avg_start = iters // 2
    lam_sum = [0.0] * horizon
    avg_count = 0

    for t in range(iters):
        demand = [0] * horizon

        # Best response for plain items
        for item in plain_items:
            ca = item.cost_arr
            best_k = horizon
            best_v = ca[horizon]
            for k in item.allowed_days:
                if k == horizon:
                    continue
                v = ca[k] + lam[k]
                if v < best_v:
                    best_v = v
                    best_k = k
            if best_k < horizon:
                demand[best_k] += 1

        # Best response for shared-slot families
        for fam in families:
            _, chosen_days = _solve_family_ufl(fam, lam, allow_day0=True, force_day0=False)
            for k in chosen_days:
                demand[k] += 1

        # Check early convergence (complementary slackness)
        converged = True
        for k in range(horizon):
            if demand[k] > caps[k] or (demand[k] < caps[k] and lam[k] > 1e-6):
                converged = False
                break

        if t >= avg_start or converged:
            for k in range(horizon):
                lam_sum[k] += lam[k]
            avg_count += 1

        if converged:
            break

        step = config.step_scale * unit_scale / math.sqrt(t + 1.0)
        for k in range(horizon):
            diff = demand[k] - caps[k]
            if diff != 0:
                denom = max(1.0, float(caps[k]))
                nv = lam[k] + step * (diff / denom)
                lam[k] = nv if nv > 0.0 else 0.0

    if avg_count > 0:
        return [s / avg_count for s in lam_sum]
    return lam


def _piggyback_shared_slot(
    state: ExposureState,
    pkg_key: PkgKey,
    target_ver_key: tuple,
    target_ver_str: str,
    day: int,
    horizon: int,
    val_horizon: int,
    in_window_deps: list[str],
    selected_triples: set[tuple[str, str, str]],
    disc_ef: dict[str, list[float]],
    tail_params: dict[str, tuple[bool, float]],
    g1: list[float],
    g2: list[float],
    piggyback_clean_non_exposed: bool,
) -> list[dict[str, str]]:
    """Upgrade other in-window, non-frozen deployments onto an already-paid shared slot (0 cost)."""
    eco, pkg = pkg_key
    pkg_adv_ids = state.advisories_by_package.get(pkg_key, ())

    # Check if target version is 100% clean of all known advisories
    target_adv_ids = [
        aid for aid in pkg_adv_ids if version_in_ranges(target_ver_key, state.advisories[aid].ranges)
    ]
    target_is_clean = len(target_adv_ids) == 0

    added: list[dict[str, str]] = []
    for did in in_window_deps:
        if (did, eco, pkg) in selected_triples:
            continue
        dep = state.deployments[did]
        running = dep.packages.get(pkg_key)
        if running is None:
            continue
        running_ver = version_order(eco, running)
        if not (target_ver_key > running_ver):
            continue

        # Check open exposures on this deployment & package
        held = state.exposures[did]
        open_on_pkg = [
            aid for aid, exp in held.items() if exp.ecosystem == eco and exp.package == pkg
        ]

        if not open_on_pkg:
            if piggyback_clean_non_exposed and target_is_clean:
                selected_triples.add((did, eco, pkg))
                added.append(
                    {
                        "deployment_id": did,
                        "ecosystem": eco,
                        "package": pkg,
                        "version": target_ver_str,
                    }
                )
            continue

        # Deployment is exposed on (eco, pkg)
        if target_is_clean:
            selected_triples.add((did, eco, pkg))
            added.append(
                {
                    "deployment_id": did,
                    "ecosystem": eco,
                    "package": pkg,
                    "version": target_ver_str,
                }
            )
            continue

        # Target is not completely clean: compute exact remaining risk delta
        open_set = set(open_on_pkg)
        closes_any = any(aid not in target_adv_ids for aid in open_set)
        if not closes_any:
            continue

        cur_risk = 0.0
        for aid in open_on_pkg:
            adv = state.advisories[aid]
            base = dep.criticality * adv.severity
            if base == 0:
                continue
            due = held[aid].fix_by
            ef = disc_ef[aid]
            for k in range(horizon):
                ov = OVERDUE_MULTIPLIER if (day + k) > due else 1
                cur_risk += base * ov * ef[k]
            is_exp, p_post = tail_params[aid]
            cur_risk += _tail_discounted_risk(
                base, due, day, horizon, val_horizon, is_exp, p_post, g1, g2
            )

        tgt_risk = 0.0
        for aid in target_adv_ids:
            adv = state.advisories[aid]
            base = dep.criticality * adv.severity
            if base == 0:
                continue
            due = held[aid].fix_by if aid in open_set else compute_fix_by(day, adv.severity)
            ef = disc_ef[aid]
            for k in range(horizon):
                ov = OVERDUE_MULTIPLIER if (day + k) > due else 1
                tgt_risk += base * ov * ef[k]
            is_exp, p_post = tail_params[aid]
            tgt_risk += _tail_discounted_risk(
                base, due, day, horizon, val_horizon, is_exp, p_post, g1, g2
            )

        if tgt_risk <= cur_risk + 1e-9:
            selected_triples.add((did, eco, pkg))
            added.append(
                {
                    "deployment_id": did,
                    "ecosystem": eco,
                    "package": pkg,
                    "version": target_ver_str,
                }
            )

    return added


def _select_proactive_upgrades(
    state: ExposureState,
    day: int,
    remaining_slots: int,
    in_window_deps: list[str],
    selected_triples: set[tuple[str, str, str]],
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
    config: PlannerConfig,
) -> list[dict[str, str]]:
    """Fill spare slots with proactive freshness upgrades to safe newest non-yanked releases."""
    if remaining_slots <= 0:
        return []

    pkg_install_counts: dict[PkgKey, int] = {}
    for dep in state.deployments.values():
        for pk in dep.packages:
            pkg_install_counts[pk] = pkg_install_counts.get(pk, 0) + 1

    pkg_safe_newest: dict[PkgKey, tuple[tuple, str] | None] = {}

    def get_safe_newest(pk: PkgKey) -> tuple[tuple, str] | None:
        if pk in pkg_safe_newest:
            return pkg_safe_newest[pk]
        valid_rels = _get_valid_releases(state, pk, valid_rel_cache)
        if not valid_rels:
            pkg_safe_newest[pk] = None
            return None
        adv_ids = state.advisories_by_package.get(pk, ())
        for cand_ver, cand_str in reversed(valid_rels):
            if not any(version_in_ranges(cand_ver, state.advisories[aid].ranges) for aid in adv_ids):
                pkg_safe_newest[pk] = (cand_ver, cand_str)
                return pkg_safe_newest[pk]
        pkg_safe_newest[pk] = None
        return None

    # Shared bundles: (eco, pkg, target_ver_str) -> (total_score, list of dids)
    shared_bundles: dict[tuple[str, str, str], tuple[float, list[str]]] = {}
    plain_cands: list[tuple[float, str, str, str]] = []

    for did in in_window_deps:
        dep = state.deployments[did]
        if config.proactive_use_expected_wait:
            window_weight = 0.2 + _expected_wait_days(dep.windows_set)
        else:
            window_weight = 7.0 / len(dep.windows_set)
        for pk, running in dep.packages.items():
            eco, pkg = pk
            if config.proactive_shared_only and eco == "plain":
                continue
            if (did, eco, pkg) in selected_triples:
                continue
            safe = get_safe_newest(pk)
            if safe is None:
                continue
            target_ver, target_str = safe
            running_ver = version_order(eco, running)
            if not (target_ver > running_ver):
                continue

            pop = pkg_install_counts.get(pk, 1)
            adv_hist = len(state.advisories_by_package.get(pk, ()))
            pkg_activity = pop + 2.0 * adv_hist
            score = dep.criticality * window_weight * pkg_activity

            if eco == "plain":
                plain_cands.append((-score, did, pkg, target_str))
            else:
                bkey = (eco, pkg, target_str)
                prev = shared_bundles.get(bkey)
                if prev is None:
                    shared_bundles[bkey] = (score, [did])
                else:
                    prev[1].append(did)
                    shared_bundles[bkey] = (prev[0] + score, prev[1])

    # Rank all 1-slot proactive actions (shared bundles vs plain items)
    ranked: list[tuple[float, str, str, str, list[str]]] = []
    for (eco, pkg, target_str), (tot_score, dids) in shared_bundles.items():
        ranked.append((-tot_score, eco, pkg, target_str, dids))
    for neg_score, did, pkg, target_str in plain_cands:
        ranked.append((neg_score, "plain", pkg, target_str, [did]))
    ranked.sort()

    added: list[dict[str, str]] = []
    used = 0
    for _, eco, pkg, target_str, dids in ranked:
        if used >= remaining_slots:
            break
        any_added = False
        for did in dids:
            if (did, eco, pkg) in selected_triples:
                continue
            selected_triples.add((did, eco, pkg))
            added.append(
                {
                    "deployment_id": did,
                    "ecosystem": eco,
                    "package": pkg,
                    "version": target_str,
                }
            )
            any_added = True
        if any_added:
            used += 1

    return added


def compute_plan(
    state: ExposureState,
    day: int,
    slots: int,
    config: PlannerConfig = DEFAULT_CONFIG,
) -> list[dict[str, str]]:
    """Compute the optimal compliant Stage 2 patch plan for `day` with `slots` budget."""
    if slots <= 0:
        return []

    horizon = config.horizon
    val_horizon = max(horizon, config.val_horizon)
    disc_ef, tail_params, g1, g2 = _precompute_advisory_models(
        state, day, horizon, val_horizon, config.discount, config.exploit_tau
    )
    caps = _estimate_day_capacities(
        state, day, slots, horizon, config.headroom, config.headroom_decay
    )

    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]] = {}
    newest_clean_cache: dict[PkgKey, tuple[tuple, str] | None] = {}
    zero_risk_h = [0.0] * horizon

    # Precompute freeze-aware deployment availability
    in_window_deps: list[str] = []
    dep_avail: dict[str, list[int]] = {}
    for did in state.sorted_deployment_ids:
        dep = state.deployments[did]
        wset = dep.windows_set
        avail = [
            k for k in range(horizon) if ((day + k) % 7 in wset) and not state.is_frozen(did, day + k)
        ]
        dep_avail[did] = avail
        if avail and avail[0] == 0:
            in_window_deps.append(did)

    in_window_set = set(in_window_deps)

    plain_items: list[_PlainItem] = []
    # Shared families keyed by (eco, pkg, target_ver_key)
    fam_members_map: dict[tuple[str, str, tuple], tuple[str, list[_FamilyMember]]] = {}
    # All in-window, non-frozen closable exposed triples for Rule 4 guarantee
    in_window_closable: list[tuple[float, str, str, str, tuple, str]] = []

    for did in state.sorted_deployment_ids:
        held = state.exposures.get(did)
        if not held:
            continue
        dep = state.deployments[did]
        in_win_today = did in in_window_set
        avail = dep_avail[did]

        by_pkg: dict[PkgKey, list[str]] = {}
        for adv_id, exp in held.items():
            by_pkg.setdefault((exp.ecosystem, exp.package), []).append(adv_id)

        for pkg_key, open_adv_ids in sorted(by_pkg.items()):
            running = dep.packages.get(pkg_key)
            if running is None:
                continue
            eco, pkg = pkg_key
            running_ver = version_order(eco, running)
            open_fix_by = {aid: held[aid].fix_by for aid in open_adv_ids}

            chosen = _choose_best_version(
                state=state,
                pkg_key=pkg_key,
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
                valid_rel_cache=valid_rel_cache,
                newest_clean_cache=newest_clean_cache,
                zero_risk_h=zero_risk_h,
            )
            if chosen is None:
                continue
            target_ver_key, target_str, target_daily_risk, target_tail_risk = chosen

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
                in_window_closable.append(
                    (-total_benefit, did, eco, pkg, target_ver_key, target_str)
                )

            if total_benefit <= 0.0 or not avail:
                continue

            cost_arr = [math.inf] * (horizon + 1)
            for k in avail:
                cost_arr[k] = prefix[k]
            cost_arr[horizon] = total_benefit

            if eco == "plain":
                plain_items.append(
                    _PlainItem(
                        deployment_id=did,
                        ecosystem=eco,
                        package=pkg,
                        target_ver_key=target_ver_key,
                        target_version=target_str,
                        in_window_today=in_win_today,
                        allowed_days=avail + [horizon],
                        cost_arr=cost_arr,
                        total_benefit=total_benefit,
                    )
                )
            else:
                fkey = (eco, pkg, target_ver_key)
                entry = fam_members_map.get(fkey)
                member = _FamilyMember(
                    deployment_id=did,
                    allowed_days=avail,
                    cost_arr=cost_arr,
                    unpatched_cost=total_benefit,
                )
                if entry is None:
                    fam_members_map[fkey] = (target_str, [member])
                else:
                    entry[1].append(member)

    # Finalize _SharedFamily objects with inverted day indices
    families: list[_SharedFamily] = []
    for (eco, pkg, target_ver_key), (target_str, members) in sorted(
        fam_members_map.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[1][0])
    ):
        day_members: list[list[tuple[int, float]]] = [[] for _ in range(horizon)]
        for m_idx, m in enumerate(members):
            ca = m.cost_arr
            for k in m.allowed_days:
                day_members[k].append((m_idx, ca[k]))
        active_days = [k for k in range(horizon) if day_members[k]]
        families.append(
            _SharedFamily(
                ecosystem=eco,
                package=pkg,
                target_ver_key=target_ver_key,
                target_version=target_str,
                members=members,
                day_members=day_members,
                active_days=active_days,
                has_day0=bool(day_members[0]),
            )
        )

    # Compute converged future shadow prices via Lagrangian decomposition
    bar_lam = _compute_lagrangian_shadow_prices(plain_items, families, caps, horizon, config)

    # Evaluate exact day-0 opportunity value V_today for each day-0 candidate
    # Candidate tuple: (-v_today, kind, ref)
    # kind == 0 -> plain item; kind == 1 -> shared family
    day0_candidates: list[tuple[float, int, str, str, str, Any]] = []

    for item in plain_items:
        if not item.in_window_today:
            continue
        ca = item.cost_arr
        best_later = ca[horizon]
        for k in item.allowed_days:
            if k == 0 or k == horizon:
                continue
            v = ca[k] + bar_lam[k]
            if v < best_later:
                best_later = v
        v_today = best_later - ca[0]
        if v_today > 0.0:
            day0_candidates.append(
                (-v_today, 0, item.deployment_id, item.ecosystem, item.package, item)
            )

    for fam in families:
        if not fam.has_day0:
            continue
        j_without_0, _ = _solve_family_ufl(fam, bar_lam, allow_day0=False, force_day0=False)
        j_with_0, _ = _solve_family_ufl(fam, bar_lam, allow_day0=True, force_day0=True)
        v_today = j_without_0 - j_with_0
        if v_today > 0.0:
            day0_candidates.append(
                (-v_today, 1, "", fam.ecosystem, fam.package, fam)
            )

    day0_candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]))

    upgrades: list[dict[str, str]] = []
    selected_triples: set[tuple[str, str, str]] = set()
    selected_shared_slots: list[tuple[PkgKey, tuple, str]] = []
    selected_shared_set: set[tuple[str, str, tuple]] = set()
    used_slots = 0

    for _, kind, _, _, _, obj in day0_candidates:
        if used_slots >= slots:
            break
        if kind == 0:
            item: _PlainItem = obj
            triple = (item.deployment_id, item.ecosystem, item.package)
            if triple in selected_triples:
                continue
            selected_triples.add(triple)
            upgrades.append(
                {
                    "deployment_id": item.deployment_id,
                    "ecosystem": item.ecosystem,
                    "package": item.package,
                    "version": item.target_version,
                }
            )
            used_slots += 1
        else:
            fam: _SharedFamily = obj
            skey = (fam.ecosystem, fam.package, fam.target_ver_key)
            if skey in selected_shared_set:
                continue
            added_any = False
            for m_idx, _ in fam.day_members[0]:
                did = fam.members[m_idx].deployment_id
                triple = (did, fam.ecosystem, fam.package)
                if triple in selected_triples:
                    continue
                selected_triples.add(triple)
                upgrades.append(
                    {
                        "deployment_id": did,
                        "ecosystem": fam.ecosystem,
                        "package": fam.package,
                        "version": fam.target_version,
                    }
                )
                added_any = True
            if added_any:
                selected_shared_set.add(skey)
                selected_shared_slots.append(
                    ((fam.ecosystem, fam.package), fam.target_ver_key, fam.target_version)
                )
                used_slots += 1

    # Zero-slot free piggybacking onto selected shared slots
    for pkg_key, target_ver_key, target_ver_str in selected_shared_slots:
        upgrades.extend(
            _piggyback_shared_slot(
                state=state,
                pkg_key=pkg_key,
                target_ver_key=target_ver_key,
                target_ver_str=target_ver_str,
                day=day,
                horizon=horizon,
                val_horizon=val_horizon,
                in_window_deps=in_window_deps,
                selected_triples=selected_triples,
                disc_ef=disc_ef,
                tail_params=tail_params,
                g1=g1,
                g2=g2,
                piggyback_clean_non_exposed=config.piggyback_clean_non_exposed,
            )
        )

    # Spec Rule 4 guarantee: never leave slots unused while any allowed upgrade closes an open exposure
    if used_slots < slots and in_window_closable:
        in_window_closable.sort()
        new_shared_slots: list[tuple[PkgKey, tuple, str]] = []
        for _, did, eco, pkg, target_ver_key, target_str in in_window_closable:
            triple = (did, eco, pkg)
            if triple in selected_triples:
                continue
            if eco != "plain":
                skey = (eco, pkg, target_ver_key)
                if skey in selected_shared_set:
                    # Free reuse of an already-paid shared slot
                    selected_triples.add(triple)
                    upgrades.append(
                        {
                            "deployment_id": did,
                            "ecosystem": eco,
                            "package": pkg,
                            "version": target_str,
                        }
                    )
                    continue
                if used_slots >= slots:
                    continue
                selected_triples.add(triple)
                selected_shared_set.add(skey)
                new_shared_slots.append(((eco, pkg), target_ver_key, target_str))
                upgrades.append(
                    {
                        "deployment_id": did,
                        "ecosystem": eco,
                        "package": pkg,
                        "version": target_str,
                    }
                )
                used_slots += 1
            else:
                if used_slots >= slots:
                    continue
                selected_triples.add(triple)
                upgrades.append(
                    {
                        "deployment_id": did,
                        "ecosystem": eco,
                        "package": pkg,
                        "version": target_str,
                    }
                )
                used_slots += 1

        # Piggyback any newly added shared slots from Rule 4 pass
        for pkg_key, target_ver_key, target_ver_str in new_shared_slots:
            upgrades.extend(
                _piggyback_shared_slot(
                    state=state,
                    pkg_key=pkg_key,
                    target_ver_key=target_ver_key,
                    target_ver_str=target_ver_str,
                    day=day,
                    horizon=horizon,
                    val_horizon=val_horizon,
                    in_window_deps=in_window_deps,
                    selected_triples=selected_triples,
                    disc_ef=disc_ef,
                    tail_params=tail_params,
                    g1=g1,
                    g2=g2,
                    piggyback_clean_non_exposed=config.piggyback_clean_non_exposed,
                )
            )

    # Optional spare-slot proactive freshness upgrades
    if config.proactive_spare_slots and used_slots < slots:
        upgrades.extend(
            _select_proactive_upgrades(
                state=state,
                day=day,
                remaining_slots=slots - used_slots,
                in_window_deps=in_window_deps,
                selected_triples=selected_triples,
                valid_rel_cache=valid_rel_cache,
                config=config,
            )
        )

    upgrades.sort(key=lambda u: (u["deployment_id"], u["ecosystem"], u["package"]))
    return upgrades
