"""Bundle-aware multi-day Lagrangian shared-slot patch planner for Exposure Stage 3."""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any

from app.domain import (
    EXPLOITED_MULTIPLIER,
    OVERDUE_MULTIPLIER,
    CompiledRange,
    Deployment,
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

# Canonical shared-slot atom: (ecosystem, package, version_order_key)
SharedAtom = tuple[str, str, tuple]
# Canonical bundle signature for non-plain ecosystems: sorted tuple of SharedAtoms
BundleSig = tuple[SharedAtom, ...]
# Upgrade map on one deployment: (eco, pkg) -> (ver_key, ver_str)
UpgradeMap = dict[PkgKey, tuple[tuple, str]]


@dataclass(slots=True)
class _PlainBundle:
    deployment_id: str
    upgrades: tuple[tuple[str, str, tuple, str], ...]  # (eco, pkg, ver_key, ver_str)
    slot_cost: int
    in_window_today: bool
    allowed_days: list[int]  # subset of [0..horizon-1] plus horizon
    cost_arr: list[float]    # length horizon + 1
    total_benefit: float
    primary: bool


@dataclass(slots=True)
class _FamilyMember:
    deployment_id: str
    allowed_days: list[int]  # subset of [0..horizon-1]
    cost_arr: list[float]    # length horizon + 1
    unpatched_cost: float


@dataclass(slots=True)
class _BundleFamily:
    sig: BundleSig
    # (eco, pkg, ver_key, ver_str) for each atom in sig
    atoms: tuple[tuple[str, str, tuple, str], ...]
    slot_cost: int
    members: list[_FamilyMember]
    # day k -> list of (member_idx, cost_arr[k]) for members available on day k
    day_members: list[list[tuple[int, float]]]
    active_days: list[int]
    has_day0: bool
    primary: bool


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


def _newer_valid_releases(
    state: ExposureState,
    pkg_key: PkgKey,
    running_ver: tuple,
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
) -> list[tuple[tuple, str]]:
    """Return sorted non-yanked releases of `pkg_key` strictly newer than `running_ver`."""
    valid = _get_valid_releases(state, pkg_key, valid_rel_cache)
    if not valid:
        return []
    idx = bisect.bisect_right(valid, (running_ver, "\uffff"))
    return valid[idx:]


def _build_dep_eco_running(dep: Deployment) -> dict[str, dict[PkgKey, tuple]]:
    """Group a deployment's running packages by ecosystem with parsed version keys."""
    by_eco: dict[str, dict[PkgKey, tuple]] = {}
    for pk, ver_str in dep.packages.items():
        eco = pk[0]
        bucket = by_eco.get(eco)
        vk = version_order(eco, ver_str)
        if bucket is None:
            by_eco[eco] = {pk: vk}
        else:
            bucket[pk] = vk
    return by_eco


def _first_broken_requirement(
    state: ExposureState,
    eco: str,
    eco_running: dict[PkgKey, tuple],
    eco_upgrades: UpgradeMap,
    pkg_rev_holders: dict[PkgKey, tuple[PkgKey, ...]] | None = None,
) -> tuple[PkgKey, tuple, PkgKey, CompiledRange, tuple | None] | None:
    """Exact Stage 3 Rule 3 check for one ecosystem on one deployment.

    Returns `(holder_pk, holder_vk, dep_pk, wanted_range, dep_vk_or_None)` for the
    first requirement on or of a moved package that does not hold post-upgrade, or None.
    """
    if not eco_upgrades:
        return None
    releases = state.releases

    if pkg_rev_holders is not None:
        # 1. Check all outgoing requirements of moved packages
        for pk, (v_key, _) in eco_upgrades.items():
            rec = releases[pk].get(v_key)
            if rec is None or not rec.requires:
                continue
            for req in rec.requires:
                dep_pk = (eco, req.package)
                if dep_pk in eco_upgrades:
                    dep_vk: tuple | None = eco_upgrades[dep_pk][0]
                else:
                    dep_vk = eco_running.get(dep_pk)
                if dep_vk is None or not req.range.contains(dep_vk):
                    return (pk, v_key, dep_pk, req.range, dep_vk)
        # 2. Check incoming requirements from unmoved packages that ever require a moved package
        checked_holders: set[PkgKey] = set()
        for moved_pk in eco_upgrades:
            holders = pkg_rev_holders.get(moved_pk)
            if not holders:
                continue
            for h_pk in holders:
                if h_pk in eco_upgrades or h_pk in checked_holders:
                    continue
                orig_vk = eco_running.get(h_pk)
                if orig_vk is None:
                    continue
                checked_holders.add(h_pk)
                rec = releases[h_pk].get(orig_vk)
                if rec is None or not rec.requires:
                    continue
                for req in rec.requires:
                    dep_pk = (eco, req.package)
                    if dep_pk in eco_upgrades:
                        dep_vk = eco_upgrades[dep_pk][0]
                        if not req.range.contains(dep_vk):
                            return (h_pk, orig_vk, dep_pk, req.range, dep_vk)
        return None

    for pk, orig_vk in eco_running.items():
        moved_pk = pk in eco_upgrades
        v_key = eco_upgrades[pk][0] if moved_pk else orig_vk
        rec = releases[pk].get(v_key)
        if rec is None or not rec.requires:
            continue
        for req in rec.requires:
            dep_pk = (eco, req.package)
            if moved_pk or dep_pk in eco_upgrades:
                if dep_pk in eco_upgrades:
                    dep_vk = eco_upgrades[dep_pk][0]
                else:
                    dep_vk = eco_running.get(dep_pk)
                if dep_vk is None or not req.range.contains(dep_vk):
                    return (pk, v_key, dep_pk, req.range, dep_vk)
    return None


def _get_pkg_adv_mask(
    state: ExposureState,
    pk: PkgKey,
    ver_key: tuple,
    adv_mask_cache: dict[tuple[PkgKey, tuple], int],
) -> int:
    """Return bitmask of advisories in `state.advisories_by_package[pk]` covering `ver_key`."""
    key = (pk, ver_key)
    cached = adv_mask_cache.get(key)
    if cached is not None:
        return cached
    adv_ids = state.advisories_by_package.get(pk)
    if not adv_ids:
        adv_mask_cache[key] = 0
        return 0
    advisories = state.advisories
    mask = 0
    bit = 1
    for aid in adv_ids:
        if version_in_ranges(ver_key, advisories[aid].ranges):
            mask |= bit
        bit <<= 1
    adv_mask_cache[key] = mask
    return mask


def _build_global_dep_indices(
    state: ExposureState,
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
    adv_mask_cache: dict[tuple[PkgKey, tuple], int],
) -> tuple[
    dict[PkgKey, tuple[PkgKey, ...]],
    dict[PkgKey, tuple[PkgKey, ...]],
    dict[PkgKey, list[tuple[tuple, str]]],
    dict[PkgKey, list[tuple[tuple, str]]],
    dict[PkgKey, dict[tuple, tuple]],
]:
    """Precompute global dependency graph and per-package equivalence-class leaders once per plan.

    Returns `(pkg_neighbors, pkg_rev_holders, pkg_dedup_valid, pkg_rule3_dedup, pkg_r3_key)` where:
    - `pkg_dedup_valid[pk]` contains valid non-yanked releases sorted newest-first, deduplicated
      to the newest release per `(incoming_requirement_satisfaction_mask, outgoing_requires, advisory_mask)` class.
    - `pkg_rule3_dedup[pk]` contains valid non-yanked releases sorted newest-first, deduplicated
      to the newest release per `(incoming_requirement_satisfaction_mask, outgoing_requires)` class
      (exact for Rule 3 requirement feasibility regardless of advisories).
    - `pkg_r3_key[pk][cv]` maps each leader `cv` in `pkg_dedup_valid[pk]` to its `(inc_mask, own_reqs)` key.
    """
    nb_sets: dict[PkgKey, set[PkgKey]] = {}
    rev_sets: dict[PkgKey, set[PkgKey]] = {}
    incoming_sets: dict[PkgKey, set[CompiledRange]] = {}

    for pk, rel_map in state.releases.items():
        eco = pk[0]
        for rec in rel_map.values():
            if not rec.requires:
                continue
            nb_pk = nb_sets.get(pk)
            if nb_pk is None:
                nb_pk = set()
                nb_sets[pk] = nb_pk
            for req in rec.requires:
                dep_pk = (eco, req.package)
                nb_pk.add(dep_pk)
                nb_dep = nb_sets.get(dep_pk)
                if nb_dep is None:
                    nb_sets[dep_pk] = {pk}
                else:
                    nb_dep.add(pk)
                rev_dep = rev_sets.get(dep_pk)
                if rev_dep is None:
                    rev_sets[dep_pk] = {pk}
                else:
                    rev_dep.add(pk)
                inc_dep = incoming_sets.get(dep_pk)
                if inc_dep is None:
                    incoming_sets[dep_pk] = {req.range}
                else:
                    inc_dep.add(req.range)

    pkg_neighbors = {pk: tuple(sorted(s)) for pk, s in nb_sets.items()}
    pkg_rev_holders = {pk: tuple(sorted(s)) for pk, s in rev_sets.items()}

    pkg_dedup_valid: dict[PkgKey, list[tuple[tuple, str]]] = {}
    pkg_rule3_dedup: dict[PkgKey, list[tuple[tuple, str]]] = {}
    pkg_r3_key: dict[PkgKey, dict[tuple, tuple]] = {}
    releases = state.releases
    for pk in state.releases:
        valid_asc = _get_valid_releases(state, pk, valid_rel_cache)
        if not valid_asc:
            pkg_dedup_valid[pk] = []
            pkg_rule3_dedup[pk] = []
            pkg_r3_key[pk] = {}
            continue
        inc_set = incoming_sets.get(pk)
        inc_ranges = tuple(inc_set) if inc_set else ()
        pkg_rels = releases[pk]
        seen_eq: set[tuple] = set()
        seen_r3: set[tuple] = set()
        leaders_desc: list[tuple[tuple, str]] = []
        r3_leaders_desc: list[tuple[tuple, str]] = []
        r3_key_by_ver: dict[tuple, tuple] = {}
        for cv, cs in reversed(valid_asc):
            inc_mask = 0
            if inc_ranges:
                bit = 1
                for rng in inc_ranges:
                    if rng.contains(cv):
                        inc_mask |= bit
                    bit <<= 1
            rec = pkg_rels.get(cv)
            own_reqs = rec.requires if rec is not None else ()
            r3_key = (inc_mask, own_reqs)
            if r3_key not in seen_r3:
                seen_r3.add(r3_key)
                r3_leaders_desc.append((cv, cs))
            adv_mask = _get_pkg_adv_mask(state, pk, cv, adv_mask_cache)
            eq_key = (inc_mask, own_reqs, adv_mask)
            if eq_key not in seen_eq:
                seen_eq.add(eq_key)
                leaders_desc.append((cv, cs))
                r3_key_by_ver[cv] = r3_key
        pkg_dedup_valid[pk] = leaders_desc
        pkg_rule3_dedup[pk] = r3_leaders_desc
        pkg_r3_key[pk] = r3_key_by_ver

    return pkg_neighbors, pkg_rev_holders, pkg_dedup_valid, pkg_rule3_dedup, pkg_r3_key


def _newer_dedup_desc(
    pk: PkgKey,
    running_ver: tuple,
    pkg_dedup_valid: dict[PkgKey, list[tuple[tuple, str]]],
) -> list[tuple[tuple, str]]:
    """Return equivalence-class-deduped valid releases of `pk` strictly newer than `running_ver` (newest-first)."""
    leaders = pkg_dedup_valid.get(pk)
    if not leaders or leaders[0][0] <= running_ver:
        return []
    # Usually all or first few are > running_ver; take prefix while vk > running_ver
    out: list[tuple[tuple, str]] = []
    for item in leaders:
        if item[0] > running_ver:
            out.append(item)
        else:
            break
    return out


def _release_reqs_feasible(
    state: ExposureState,
    eco: str,
    holder_pk: PkgKey,
    cand_vk: tuple,
    eco_running: dict[PkgKey, tuple],
    chosen: UpgradeMap,
    locked_eco: UpgradeMap,
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
    pkg_dedup_valid: dict[PkgKey, list[tuple[tuple, str]]] | None = None,
) -> bool:
    """Fast O(|reqs|) necessary condition for moving `holder_pk` to `cand_vk`."""
    rec = state.releases[holder_pk].get(cand_vk)
    if rec is None:
        return False
    for req in rec.requires:
        r_pk = (eco, req.package)
        if r_pk not in eco_running:
            return False
        if r_pk in chosen:
            if not req.range.contains(chosen[r_pk][0]):
                return False
        elif r_pk in locked_eco:
            if not req.range.contains(locked_eco[r_pk][0]):
                return False
        else:
            cur_vk = eco_running[r_pk]
            if req.range.contains(cur_vk):
                continue
            # Must exist at least one newer valid release of r_pk satisfying req.range
            if pkg_dedup_valid is not None:
                found_ok = False
                for vk, _ in pkg_dedup_valid.get(r_pk, ()):
                    if vk <= cur_vk:
                        break
                    if req.range.contains(vk):
                        found_ok = True
                        break
                if not found_ok:
                    return False
            else:
                newer = _newer_valid_releases(state, r_pk, cur_vk, valid_rel_cache)
                if not any(req.range.contains(vk) for vk, _ in newer):
                    return False
    return True


def _find_repair_bundle_for_target(
    state: ExposureState,
    eco: str,
    eco_running: dict[PkgKey, tuple],
    target_pk: PkgKey,
    target_vk: tuple,
    target_vs: str,
    max_bundle_size: int,
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
    repair_cache: dict[tuple, tuple[UpgradeMap | None, int]],
    eco_state_key: tuple,
    pkg_dedup_valid: dict[PkgKey, list[tuple[tuple, str]]],
    pkg_rev_holders: dict[PkgKey, tuple[PkgKey, ...]],
    node_budget: int = 48,
) -> UpgradeMap | None:
    """Find a minimum-size Rule-3-valid bundle containing `(target_pk -> target_vk)`."""
    if max_bundle_size < 1:
        return None
    cap = min(max_bundle_size, len(eco_running))
    cache_key = (eco_state_key, target_pk, target_vk)
    cached = repair_cache.get(cache_key)
    if cached is not None:
        cached_bundle, searched_cap = cached
        if cached_bundle is not None:
            return cached_bundle if len(cached_bundle) <= cap else None
        if searched_cap >= cap:
            return None
        start_limit = max(2, searched_cap + 1)
    else:
        start_limit = 2

    initial: UpgradeMap = {target_pk: (target_vk, target_vs)}
    if cached is None:
        if _first_broken_requirement(state, eco, eco_running, initial, pkg_rev_holders) is None:
            repair_cache[cache_key] = (initial, 1)
            return initial

        if cap == 1:
            repair_cache[cache_key] = (None, 1)
            return None

        empty_locked: UpgradeMap = {}
        if not _release_reqs_feasible(
            state, eco, target_pk, target_vk, eco_running, initial, empty_locked, valid_rel_cache, pkg_dedup_valid
        ):
            repair_cache[cache_key] = (None, len(eco_running))
            return None

        # Quick infeasibility check on current holders of target_pk:
        # if a running holder breaks on target_vk and has no feasible newer release compatible with target_vk, abort.
        releases = state.releases
        rev_h = pkg_rev_holders.get(target_pk)
        if rev_h:
            for pk in rev_h:
                if pk == target_pk:
                    continue
                cur_vk = eco_running.get(pk)
                if cur_vk is None:
                    continue
                rec = releases[pk].get(cur_vk)
                if rec is None or not rec.requires:
                    continue
                breaks_target = False
                for req in rec.requires:
                    if req.package == target_pk[1] and not req.range.contains(target_vk):
                        breaks_target = True
                        break
                if breaks_target:
                    ok_holder = False
                    for hv, _ in pkg_dedup_valid.get(pk, ()):
                        if hv <= cur_vk:
                            break
                        if _release_reqs_feasible(
                            state, eco, pk, hv, eco_running, initial, empty_locked, valid_rel_cache, pkg_dedup_valid
                        ):
                            ok_holder = True
                            break
                    if not ok_holder:
                        repair_cache[cache_key] = (None, len(eco_running))
                        return None
    else:
        empty_locked = {}

    nodes = [0]
    exhausted_limit = start_limit - 1

    for limit in range(start_limit, cap + 1):
        seen: set[frozenset[tuple[PkgKey, tuple]]] = set()
        hit_limit = [False]

        def dfs(chosen: UpgradeMap) -> UpgradeMap | None:
            if nodes[0] >= node_budget:
                return None
            nodes[0] += 1
            sig = frozenset((k, v[0]) for k, v in chosen.items())
            if sig in seen:
                return None
            seen.add(sig)

            problem = _first_broken_requirement(state, eco, eco_running, chosen, pkg_rev_holders)
            if problem is None:
                return chosen
            if len(chosen) >= limit:
                hit_limit[0] = True
                return None

            holder_pk, _, dep_pk, wanted, _ = problem
            options: list[tuple[PkgKey, tuple, str]] = []

            if dep_pk not in chosen and dep_pk in eco_running:
                d_cur = eco_running[dep_pk]
                for dv, ds in pkg_dedup_valid.get(dep_pk, ()):
                    if dv <= d_cur:
                        break
                    if wanted.contains(dv) and _release_reqs_feasible(
                        state, eco, dep_pk, dv, eco_running, chosen, empty_locked, valid_rel_cache, pkg_dedup_valid
                    ):
                        options.append((dep_pk, dv, ds))

            if holder_pk not in chosen and holder_pk in eco_running:
                h_cur = eco_running[holder_pk]
                for hv, hs in pkg_dedup_valid.get(holder_pk, ()):
                    if hv <= h_cur:
                        break
                    if _release_reqs_feasible(
                        state, eco, holder_pk, hv, eco_running, chosen, empty_locked, valid_rel_cache, pkg_dedup_valid
                    ):
                        options.append((holder_pk, hv, hs))

            for next_pk, nv, ns in options:
                nxt = dict(chosen)
                nxt[next_pk] = (nv, ns)
                found = dfs(nxt)
                if found is not None:
                    return found
            return None

        found_bundle = dfs(initial)
        if found_bundle is not None:
            repair_cache[cache_key] = (found_bundle, limit)
            return found_bundle
        if nodes[0] >= node_budget:
            break
        if not hit_limit[0]:
            # Search tree completely exhausted without hitting size limit -> no larger bundle exists!
            repair_cache[cache_key] = (None, len(eco_running))
            return None
        exhausted_limit = limit

    prev_cap = cached[1] if cached is not None else 0
    repair_cache[cache_key] = (None, max(prev_cap, exhausted_limit))
    return None


def _exact_rule4_closing_bundle(
    state: ExposureState,
    eco: str,
    eco_running: dict[PkgKey, tuple],
    existing_eco_upgrades: UpgradeMap,
    paid_shared_atoms: set[SharedAtom],
    remaining_slots: int,
    target_pk: PkgKey,
    target_closers: list[tuple[tuple, str]],
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
    pkg_dedup_valid: dict[PkgKey, list[tuple[tuple, str]]] | None = None,
    pkg_rev_holders: dict[PkgKey, tuple[PkgKey, ...]] | None = None,
    paid_by_pkg: dict[PkgKey, list[tuple[tuple, str]]] | None = None,
) -> UpgradeMap | None:
    """Exact Stage 3 Rule 4 repair search matching `world_3.World.closing()` semantics.

    Finds a set of extra upgrades `chosen` on one deployment (disjoint from `existing_eco_upgrades`)
    moving `target_pk` to one of `target_closers` such that `existing_eco_upgrades | chosen`
    has no broken requirement AND incremental slot cost <= `remaining_slots`.

    Branches per package only over newer `pkg_dedup_valid[pk]` union newer already-paid
    shared atoms (`paid_shared_atoms`), which is 100% exact for Rule 4 feasibility & slot cost.
    """
    if target_pk in existing_eco_upgrades or target_pk not in eco_running:
        return None

    is_plain = eco == "plain"

    if not is_plain and paid_by_pkg is None and paid_shared_atoms:
        built_paid: dict[PkgKey, list[tuple[tuple, str]]] = {}
        for a_eco, a_pkg, a_vk in paid_shared_atoms:
            if a_eco != eco:
                continue
            apk = (a_eco, a_pkg)
            rec = state.releases.get(apk, {}).get(a_vk)
            if rec is not None and rec.yanked_day is None:
                built_paid.setdefault(apk, []).append((a_vk, rec.version_str))
        for lst in built_paid.values():
            lst.sort(key=lambda x: x[0], reverse=True)
        paid_by_pkg = built_paid

    def extra_cost(chosen: UpgradeMap) -> int:
        if is_plain:
            return len(chosen)
        new_atoms = 0
        for pk, (vk, _) in chosen.items():
            if (pk[0], pk[1], vk) not in paid_shared_atoms:
                new_atoms += 1
        return new_atoms

    def pkg_candidates(
        pk: PkgKey, cur_vk: tuple, paid_only: bool
    ) -> list[tuple[tuple, str]]:
        out: list[tuple[tuple, str]] = []
        seen_vks: set[tuple] = set()
        if not is_plain and paid_by_pkg is not None:
            paid_list = paid_by_pkg.get(pk)
            if paid_list:
                for pv, ps in paid_list:
                    if pv <= cur_vk:
                        break
                    out.append((pv, ps))
                    seen_vks.add(pv)
        if paid_only:
            return out
        if pkg_dedup_valid is not None:
            for dv, ds in pkg_dedup_valid.get(pk, ()):
                if dv <= cur_vk:
                    break
                if dv not in seen_vks:
                    out.append((dv, ds))
        else:
            newer = _newer_valid_releases(state, pk, cur_vk, valid_rel_cache)
            for dv, ds in reversed(newer):
                if dv not in seen_vks:
                    out.append((dv, ds))
        return out

    seen: set[frozenset[tuple[PkgKey, tuple]]] = set()

    def search(chosen: UpgradeMap) -> UpgradeMap | None:
        sig = frozenset((k, v[0]) for k, v in chosen.items())
        if sig in seen:
            return None
        seen.add(sig)
        cur_cost = extra_cost(chosen)
        if cur_cost > remaining_slots:
            return None

        merged = dict(existing_eco_upgrades)
        merged.update(chosen)
        problem = _first_broken_requirement(
            state, eco, eco_running, merged, pkg_rev_holders
        )
        if problem is None:
            return chosen

        if cur_cost == remaining_slots:
            if is_plain:
                return None
            paid_only = True
        else:
            paid_only = False

        holder_pk, _, dep_pk, wanted, _ = problem
        options: list[tuple[PkgKey, tuple, str]] = []

        if (
            dep_pk not in chosen
            and dep_pk not in existing_eco_upgrades
            and dep_pk in eco_running
        ):
            for dv, ds in pkg_candidates(dep_pk, eco_running[dep_pk], paid_only):
                if wanted.contains(dv) and _release_reqs_feasible(
                    state,
                    eco,
                    dep_pk,
                    dv,
                    eco_running,
                    chosen,
                    existing_eco_upgrades,
                    valid_rel_cache,
                    pkg_dedup_valid,
                ):
                    options.append((dep_pk, dv, ds))

        if (
            holder_pk not in chosen
            and holder_pk not in existing_eco_upgrades
            and holder_pk in eco_running
        ):
            for hv, hs in pkg_candidates(holder_pk, eco_running[holder_pk], paid_only):
                if _release_reqs_feasible(
                    state,
                    eco,
                    holder_pk,
                    hv,
                    eco_running,
                    chosen,
                    existing_eco_upgrades,
                    valid_rel_cache,
                    pkg_dedup_valid,
                ):
                    options.append((holder_pk, hv, hs))

        for next_pk, nv, ns in options:
            nxt = dict(chosen)
            nxt[next_pk] = (nv, ns)
            found = search(nxt)
            if found is not None:
                return found
        return None

    for tv, ts in target_closers:
        found = search({target_pk: (tv, ts)})
        if found is not None:
            return found
    return None


def _get_cur_pkg_risk(
    state: ExposureState,
    did: str,
    pk: PkgKey,
    day: int,
    horizon: int,
    val_horizon: int,
    disc_ef: dict[str, list[float]],
    tail_params: dict[str, tuple[bool, float]],
    g1: list[float],
    g2: list[float],
    cur_pkg_risk_cache: dict[tuple[str, PkgKey], tuple[list[float], float, list[float], float]],
    zero_h: list[float],
    zero_h1: list[float],
) -> tuple[list[float], float, list[float], float]:
    """Return cached `(daily, tail, prefix, total_benefit)` of current open risk on `(did, pk)`."""
    ckey = (did, pk)
    cached = cur_pkg_risk_cache.get(ckey)
    if cached is not None:
        return cached
    held = state.exposures[did]
    pkg_adv_ids = state.advisories_by_package.get(pk)
    if not held or not pkg_adv_ids:
        res = (zero_h, 0.0, zero_h1, 0.0)
        cur_pkg_risk_cache[ckey] = res
        return res
    open_on_pkg = [aid for aid in pkg_adv_ids if aid in held]
    if not open_on_pkg:
        res = (zero_h, 0.0, zero_h1, 0.0)
        cur_pkg_risk_cache[ckey] = res
        return res

    crit = state.deployments[did].criticality
    daily = [0.0] * horizon
    tail = 0.0
    for aid in open_on_pkg:
        adv = state.advisories[aid]
        base = crit * adv.severity
        if base == 0:
            continue
        due = held[aid].fix_by
        ef = disc_ef[aid]
        for k in range(horizon):
            ov = OVERDUE_MULTIPLIER if (day + k) > due else 1
            daily[k] += base * ov * ef[k]
        is_exp, p_post = tail_params[aid]
        tail += _tail_discounted_risk(
            base, due, day, horizon, val_horizon, is_exp, p_post, g1, g2
        )
    prefix = [0.0] * (horizon + 1)
    acc = 0.0
    for k in range(horizon):
        acc += daily[k]
        prefix[k + 1] = acc
    total_benefit = acc + tail
    res = (daily, tail, prefix, total_benefit)
    cur_pkg_risk_cache[ckey] = res
    return res


def _bundle_risk_profile(
    state: ExposureState,
    did: str,
    bundle: UpgradeMap,
    day: int,
    horizon: int,
    val_horizon: int,
    disc_ef: dict[str, list[float]],
    tail_params: dict[str, tuple[bool, float]],
    g1: list[float],
    g2: list[float],
    cur_pkg_risk_cache: dict[tuple[str, PkgKey], tuple[list[float], float, list[float], float]],
    adv_mask_cache: dict[tuple[PkgKey, tuple], int],
    zero_h: list[float],
    zero_h1: list[float],
) -> tuple[list[float], float]:
    """Compute `(prefix[0..horizon], total_benefit)` of applying `bundle` on `did`.

    Sums risk reduction across every package moved by `bundle` (including bonus
    closure of companion advisories and subtracting any newly opened advisory risk).
    """
    # O(1) fast path when every moved package lands on a clean release and <= 1 has open risk
    single_res: tuple[list[float], float] | None = None
    multi_active = False
    has_dirty = False
    for pk, (target_vk, _) in bundle.items():
        if not state.advisories_by_package.get(pk):
            continue
        if _get_pkg_adv_mask(state, pk, target_vk, adv_mask_cache) != 0:
            has_dirty = True
            break
        cur_daily, _, cur_prefix, cur_tot = _get_cur_pkg_risk(
            state, did, pk, day, horizon, val_horizon, disc_ef, tail_params, g1, g2,
            cur_pkg_risk_cache, zero_h, zero_h1,
        )
        if cur_daily is not zero_h:
            if single_res is None:
                single_res = (cur_prefix, cur_tot)
            else:
                multi_active = True
                break

    if not has_dirty and not multi_active:
        return single_res if single_res is not None else (zero_h1, 0.0)

    dep = state.deployments[did]
    crit = dep.criticality
    held = state.exposures[did]

    diff_daily = [0.0] * horizon
    diff_tail = 0.0

    for pk, (target_vk, _) in bundle.items():
        pkg_adv_ids = state.advisories_by_package.get(pk)
        if not pkg_adv_ids:
            continue

        cur_daily, cur_tail, _, _ = _get_cur_pkg_risk(
            state, did, pk, day, horizon, val_horizon, disc_ef, tail_params, g1, g2,
            cur_pkg_risk_cache, zero_h, zero_h1,
        )
        if cur_daily is not zero_h:
            for k in range(horizon):
                diff_daily[k] += cur_daily[k]
            diff_tail += cur_tail

        t_mask = _get_pkg_adv_mask(state, pk, target_vk, adv_mask_cache)
        if t_mask == 0:
            continue

        bit = 1
        for aid in pkg_adv_ids:
            if t_mask & bit:
                adv = state.advisories[aid]
                base = crit * adv.severity
                if base != 0:
                    due = held[aid].fix_by if aid in held else compute_fix_by(day, adv.severity)
                    ef = disc_ef[aid]
                    for k in range(horizon):
                        ov = OVERDUE_MULTIPLIER if (day + k) > due else 1
                        diff_daily[k] -= base * ov * ef[k]
                    is_exp, p_post = tail_params[aid]
                    diff_tail -= _tail_discounted_risk(
                        base, due, day, horizon, val_horizon, is_exp, p_post, g1, g2
                    )
            bit <<= 1

    prefix = [0.0] * (horizon + 1)
    acc = 0.0
    for k in range(horizon):
        acc += diff_daily[k]
        prefix[k + 1] = acc
    total_benefit = acc + diff_tail
    return prefix, total_benefit


def _solve_family_ufl(
    fam: _BundleFamily,
    lam: list[float],
    allow_day0: bool = True,
    force_day0: bool = False,
) -> tuple[float, list[int]]:
    """Solve uncapacitated facility location for one shared-slot bundle family over H days.

    Opening the bundle on day `k` costs `fam.slot_cost * lam[k]`.
    When `force_day0=True`, day 0 is forced into K with 0 slot cost (used to compute V_today).
    """
    members = fam.members
    n_m = len(members)
    day_members = fam.day_members
    sc = fam.slot_cost

    if n_m == 1:
        m0 = members[0]
        ca = m0.cost_arr
        if force_day0:
            best_v = ca[0]
            best_k = 0
            for k in fam.active_days:
                if k == 0:
                    continue
                v = ca[k] + sc * lam[k]
                if v < best_v:
                    best_v = v
                    best_k = k
            return (best_v, [0]) if best_k == 0 else (best_v, [0, best_k])
        best_v = m0.unpatched_cost
        best_k = -1
        for k in fam.active_days:
            if not allow_day0 and k == 0:
                continue
            v = ca[k] + sc * lam[k]
            if v < best_v:
                best_v = v
                best_k = k
        return (best_v, [] if best_k == -1 else [best_k])

    if len(fam.active_days) == 1:
        k0 = fam.active_days[0]
        total_unpatched = sum(m.unpatched_cost for m in members)
        if force_day0:
            if k0 == 0:
                saving = sum(members[mi].unpatched_cost - c0 for mi, c0 in day_members[0])
                return total_unpatched - saving, [0]
            return total_unpatched, [0]
        if not allow_day0 and k0 == 0:
            return total_unpatched, []
        saving = sum(members[mi].unpatched_cost - ck for mi, ck in day_members[k0])
        if saving > sc * lam[k0] + 1e-9:
            return total_unpatched - saving + sc * lam[k0], [k0]
        return total_unpatched, []

    best_c = [m.unpatched_cost for m in members]
    chosen: list[int] = []
    chosen_set: set[int] = set()
    slot_cost_acc = 0.0

    if force_day0:
        chosen.append(0)
        chosen_set.add(0)
        for m_idx, c0 in day_members[0]:
            if c0 < best_c[m_idx]:
                best_c[m_idx] = c0

    if allow_day0 and not force_day0:
        cand_days = fam.active_days
    else:
        cand_days = [k for k in fam.active_days if k != 0]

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
            gain = saving - sc * lam[k]
            if gain > best_gain:
                best_gain = gain
                best_k = k
        if best_k == -1:
            break
        chosen.append(best_k)
        chosen_set.add(best_k)
        slot_cost_acc += sc * lam[best_k]
        for m_idx, ck in day_members[best_k]:
            if ck < best_c[m_idx]:
                best_c[m_idx] = ck

    # 1-drop local search (never drops forced day 0)
    if len(chosen) > 1:
        improved = True
        while improved and len(chosen) > (1 if force_day0 else 0):
            improved = False
            for drop_k in list(chosen):
                if force_day0 and drop_k == 0:
                    continue
                extra_member_cost = 0.0
                for m_idx, ck in day_members[drop_k]:
                    if best_c[m_idx] < ck - 1e-12:
                        continue
                    m = members[m_idx]
                    alt = m.unpatched_cost
                    ca = m.cost_arr
                    for other_k in chosen:
                        if other_k != drop_k:
                            co = ca[other_k]
                            if co < alt:
                                alt = co
                    extra_member_cost += alt - best_c[m_idx]
                if sc * lam[drop_k] - extra_member_cost > 1e-9:
                    chosen.remove(drop_k)
                    chosen_set.remove(drop_k)
                    slot_cost_acc -= sc * lam[drop_k]
                    best_c = [m.unpatched_cost for m in members]
                    for k in chosen:
                        for m_idx, ck in day_members[k]:
                            if ck < best_c[m_idx]:
                                best_c[m_idx] = ck
                    improved = True
                    break

    total_obj = slot_cost_acc + sum(best_c)
    return total_obj, chosen


def _compute_lagrangian_shadow_prices(
    plain_items: list[_PlainBundle],
    families: list[_BundleFamily],
    caps: list[int],
    horizon: int,
    config: PlannerConfig,
) -> list[float]:
    """Compute future daily slot shadow prices via projected subgradient ascent."""
    lam = [0.0] * horizon
    primary_plain = [p for p in plain_items if p.primary]
    primary_fams = [f for f in families if f.primary]
    if not primary_plain and not primary_fams:
        return lam

    unit_vals: list[float] = []
    for item in primary_plain:
        unit_vals.append(item.total_benefit / max(1, item.slot_cost))
    for fam in primary_fams:
        unit_vals.append(sum(m.unpatched_cost for m in fam.members) / max(1, fam.slot_cost))
    unit_vals.sort(reverse=True)
    ref_idx = min(len(unit_vals) - 1, max(0, caps[0] - 1))
    unit_scale = max(1.0, unit_vals[ref_idx])

    iters = config.lagrangian_iters
    avg_start = iters // 2
    lam_sum = [0.0] * horizon
    avg_count = 0

    for t in range(iters):
        demand = [0] * horizon

        for item in primary_plain:
            ca = item.cost_arr
            sc = item.slot_cost
            best_k = horizon
            best_v = ca[horizon]
            for k in item.allowed_days:
                if k == horizon:
                    continue
                v = ca[k] + sc * lam[k]
                if v < best_v:
                    best_v = v
                    best_k = k
            if best_k < horizon:
                demand[best_k] += sc

        for fam in primary_fams:
            _, chosen_days = _solve_family_ufl(fam, lam, allow_day0=True, force_day0=False)
            sc = fam.slot_cost
            for k in chosen_days:
                demand[k] += sc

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


def _knapsack_select_day0(
    day0_candidates: list[tuple[float, int, int, str, str, Any]],
    slots: int,
) -> list[int]:
    """Exact 0-1 knapsack selection balancing multi-slot bundles against 1-slot items.

    Each entry in `day0_candidates` is `(-v_today, cost, kind, tie1, tie2, obj)`.
    Returns indices into `day0_candidates` chosen by the knapsack (multi-slot first, then 1-slot).
    """
    if slots <= 0 or not day0_candidates:
        return []

    singles: list[tuple[float, int]] = []  # (v_today, idx)
    multis: list[tuple[float, int, int]] = []  # (v_today, cost, idx)

    for idx, (neg_v, cost, _, _, _, _) in enumerate(day0_candidates):
        v = -neg_v
        if v <= 0.0 or cost <= 0 or cost > slots:
            continue
        if cost == 1:
            singles.append((v, idx))
        else:
            multis.append((v, cost, idx))

    singles.sort(key=lambda x: (-x[0], x[1]))

    if not multis:
        return [idx for _, idx in singles[:slots]]

    # Cap DP items to top 80 multi-slot bundles by density for guaranteed sub-millisecond speed
    if len(multis) > 80:
        multis.sort(key=lambda x: (-(x[0] / x[1]), -x[0], x[2]))
        multis = multis[:80]

    # Prefix sums of top-r 1-slot items
    n_s = min(len(singles), slots)
    single_prefix = [0.0] * (n_s + 1)
    for i in range(n_s):
        single_prefix[i + 1] = single_prefix[i] + singles[i][0]

    # 0-1 Knapsack DP over `multis` up to budget `slots`
    dp = [0.0] * (slots + 1)
    picked: list[tuple[int, ...]] = [() for _ in range(slots + 1)]

    for m_pos, (v, cost, orig_idx) in enumerate(multis):
        for c in range(slots, cost - 1, -1):
            cand_v = dp[c - cost] + v
            if cand_v > dp[c] + 1e-9:
                dp[c] = cand_v
                picked[c] = picked[c - cost] + (orig_idx,)

    best_total = -1.0
    best_c = 0
    for c in range(slots + 1):
        rem = min(n_s, slots - c)
        tot = dp[c] + single_prefix[rem]
        if tot > best_total + 1e-9:
            best_total = tot
            best_c = c

    chosen_multis = list(picked[best_c])
    rem_singles = [idx for _, idx in singles[: min(n_s, slots - best_c)]]
    return chosen_multis + rem_singles


def _can_commit_bundle_on_dep(
    state: ExposureState,
    eco: str,
    eco_running: dict[PkgKey, tuple],
    existing_eco_upgrades: UpgradeMap,
    atoms: tuple[tuple[str, str, tuple, str], ...],
    pkg_rev_holders: dict[PkgKey, tuple[PkgKey, ...]] | None = None,
) -> UpgradeMap | None:
    """Return merged eco upgrades if `atoms` can cleanly join `existing_eco_upgrades`, else None."""
    merged = dict(existing_eco_upgrades)
    added_any = False
    for a_eco, a_pkg, a_vk, a_vs in atoms:
        pk = (a_eco, a_pkg)
        orig_vk = eco_running.get(pk)
        if orig_vk is None or not (a_vk > orig_vk):
            return None
        prev = merged.get(pk)
        if prev is not None:
            if prev[0] != a_vk:
                return None
            continue
        merged[pk] = (a_vk, a_vs)
        added_any = True
    if not added_any:
        return None
    if _first_broken_requirement(state, eco, eco_running, merged, pkg_rev_holders) is not None:
        return None
    return merged


def _piggyback_paid_shared_atoms(
    state: ExposureState,
    day: int,
    horizon: int,
    val_horizon: int,
    in_window_deps: list[str],
    dep_eco_running: dict[str, dict[str, dict[PkgKey, tuple]]],
    dep_upgrades: dict[str, dict[str, UpgradeMap]],
    paid_shared_atoms_map: dict[SharedAtom, str],
    disc_ef: dict[str, list[float]],
    tail_params: dict[str, tuple[bool, float]],
    g1: list[float],
    g2: list[float],
    cur_pkg_risk_cache: dict[tuple[str, PkgKey], tuple[list[float], float, list[float], float]],
    adv_mask_cache: dict[tuple[PkgKey, tuple], int],
    zero_h: list[float],
    zero_h1: list[float],
    piggyback_clean_non_exposed: bool,
    pkg_rev_holders: dict[PkgKey, tuple[PkgKey, ...]] | None = None,
) -> None:
    """Apply zero-extra-slot shared-ecosystem upgrades onto already-paid shared atoms.

    Handles both multi-package bundles whose atoms are all already paid and single-atom
    upgrades, always enforcing Rule 3 via `_first_broken_requirement`.
    """
    if not paid_shared_atoms_map:
        return

    # Group paid atoms by ecosystem -> pkg_key -> list of (ver_key, ver_str) sorted newest-first
    by_eco: dict[str, dict[PkgKey, list[tuple[tuple, str]]]] = {}
    for (eco, pkg, vk), vs in paid_shared_atoms_map.items():
        by_eco.setdefault(eco, {}).setdefault((eco, pkg), []).append((vk, vs))
    for eco_map in by_eco.values():
        for lst in eco_map.values():
            lst.sort(key=lambda x: x[0], reverse=True)

    # Cache advisory bitmasks of paid atoms
    atom_target_mask: dict[SharedAtom, int] = {}
    for atom in paid_shared_atoms_map:
        eco, pkg, vk = atom
        atom_target_mask[atom] = _get_pkg_adv_mask(state, (eco, pkg), vk, adv_mask_cache)

    def pkg_atom_beneficial(did: str, pk: PkgKey, vk: tuple) -> bool:
        eco, pkg = pk
        t_mask = atom_target_mask[(eco, pkg, vk)]
        held = state.exposures[did]
        pkg_advs = state.advisories_by_package.get(pk, ())
        open_mask = 0
        bit = 1
        for aid in pkg_advs:
            if aid in held:
                open_mask |= bit
            bit <<= 1
        if open_mask == 0:
            return piggyback_clean_non_exposed and t_mask == 0
        if t_mask == 0:
            return True
        if (t_mask & open_mask) == open_mask:
            return False
        _, net = _bundle_risk_profile(
            state,
            did,
            {pk: (vk, "")},
            day,
            horizon,
            val_horizon,
            disc_ef,
            tail_params,
            g1,
            g2,
            cur_pkg_risk_cache,
            adv_mask_cache,
            zero_h,
            zero_h1,
        )
        return net >= -1e-9

    for did in in_window_deps:
        eco_runs = dep_eco_running[did]
        for eco, eco_paid in by_eco.items():
            eco_run = eco_runs.get(eco)
            if not eco_run:
                continue
            existing = dep_upgrades[did].get(eco)
            if existing is None:
                existing = {}

            # Find all beneficial newer paid atoms applicable to packages in eco_run
            applicable: dict[PkgKey, tuple[tuple, str]] = {}
            for pk, orig_vk in eco_run.items():
                if pk in existing:
                    continue
                cands = eco_paid.get(pk)
                if not cands:
                    continue
                for vk, vs in cands:
                    if vk > orig_vk and pkg_atom_beneficial(did, pk, vk):
                        applicable[pk] = (vk, vs)
                        break

            if not applicable:
                continue

            # First try committing ALL beneficial paid atoms in `eco` together (catches 2-3 pkg bundles!)
            if len(applicable) >= 2:
                merged_all = dict(existing)
                merged_all.update(applicable)
                if _first_broken_requirement(state, eco, eco_run, merged_all, pkg_rev_holders) is None:
                    dep_upgrades[did][eco] = merged_all
                    continue

            # Otherwise try greedy addition of individual paid atoms (or pairs via iterative pass)
            cur = dict(existing)
            changed = True
            while changed:
                changed = False
                for pk in sorted(list(applicable.keys())):
                    if pk in cur:
                        continue
                    trial = dict(cur)
                    trial[pk] = applicable[pk]
                    if _first_broken_requirement(state, eco, eco_run, trial, pkg_rev_holders) is None:
                        cur = trial
                        changed = True
            if len(cur) > len(existing):
                dep_upgrades[did][eco] = cur


def _select_proactive_upgrades(
    state: ExposureState,
    remaining_slots: int,
    in_window_deps: list[str],
    dep_eco_running: dict[str, dict[str, dict[PkgKey, tuple]]],
    dep_upgrades: dict[str, dict[str, UpgradeMap]],
    paid_shared_atoms_map: dict[SharedAtom, str],
    valid_rel_cache: dict[PkgKey, list[tuple[tuple, str]]],
    config: PlannerConfig,
    pkg_rev_holders: dict[PkgKey, tuple[PkgKey, ...]] | None = None,
) -> int:
    """Fill spare slots with dependency-safe proactive freshness upgrades.

    Returns the number of additional slots consumed.
    """
    if remaining_slots <= 0:
        return 0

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
            if not any(
                version_in_ranges(cand_ver, state.advisories[aid].ranges) for aid in adv_ids
            ):
                pkg_safe_newest[pk] = (cand_ver, cand_str)
                return pkg_safe_newest[pk]
        pkg_safe_newest[pk] = None
        return None

    shared_bundles: dict[tuple[str, str, tuple, str], tuple[float, list[str]]] = {}
    plain_cands: list[tuple[float, str, str, tuple, str]] = []

    for did in in_window_deps:
        dep = state.deployments[did]
        if config.proactive_use_expected_wait:
            window_weight = 0.2 + _expected_wait_days(dep.windows_set)
        else:
            window_weight = 7.0 / len(dep.windows_set)
        eco_runs = dep_eco_running[did]

        for eco, eco_run in eco_runs.items():
            if config.proactive_shared_only and eco == "plain":
                continue
            existing = dep_upgrades[did].get(eco, {})
            for pk, running_ver in eco_run.items():
                if pk in existing:
                    continue
                safe = get_safe_newest(pk)
                if safe is None:
                    continue
                target_ver, target_str = safe
                if not (target_ver > running_ver):
                    continue
                # Must pass Rule 3 standalone with existing upgrades on this deployment
                trial = dict(existing)
                trial[pk] = (target_ver, target_str)
                if _first_broken_requirement(state, eco, eco_run, trial, pkg_rev_holders) is not None:
                    continue

                pop = pkg_install_counts.get(pk, 1)
                adv_hist = len(state.advisories_by_package.get(pk, ()))
                pkg_activity = pop + 2.0 * adv_hist
                score = dep.criticality * window_weight * pkg_activity

                if eco == "plain":
                    plain_cands.append((-score, did, pk[1], target_ver, target_str))
                else:
                    bkey = (eco, pk[1], target_ver, target_str)
                    prev = shared_bundles.get(bkey)
                    if prev is None:
                        shared_bundles[bkey] = (score, [did])
                    else:
                        prev[1].append(did)
                        shared_bundles[bkey] = (prev[0] + score, prev[1])

    ranked: list[tuple[float, str, str, tuple, str, list[str]]] = []
    for (eco, pkg, t_vk, t_vs), (tot_score, dids) in shared_bundles.items():
        ranked.append((-tot_score, eco, pkg, t_vk, t_vs, dids))
    for neg_score, did, pkg, t_vk, t_vs in plain_cands:
        ranked.append((neg_score, "plain", pkg, t_vk, t_vs, [did]))
    ranked.sort(key=lambda x: (x[0], x[1], x[2], x[4]))

    used = 0
    for _, eco, pkg, t_vk, t_vs, dids in ranked:
        if used >= remaining_slots:
            break
        atom = (eco, pkg, t_vk)
        already_paid = eco != "plain" and atom in paid_shared_atoms_map
        any_added = False
        pk = (eco, pkg)
        for did in dids:
            eco_run = dep_eco_running[did][eco]
            existing = dep_upgrades[did].get(eco, {})
            if pk in existing:
                continue
            trial = dict(existing)
            trial[pk] = (t_vk, t_vs)
            if _first_broken_requirement(state, eco, eco_run, trial, pkg_rev_holders) is not None:
                continue
            dep_upgrades[did][eco] = trial
            any_added = True
        if any_added:
            if eco != "plain":
                if not already_paid:
                    paid_shared_atoms_map[atom] = t_vs
                    used += 1
            else:
                used += 1
    return used


def compute_plan(
    state: ExposureState,
    day: int,
    slots: int,
    config: PlannerConfig = DEFAULT_CONFIG,
) -> list[dict[str, str]]:
    """Compute the optimal compliant Stage 3 patch plan for `day` with `slots` budget."""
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
    repair_cache: dict[tuple, tuple[UpgradeMap | None, int]] = {}
    cur_pkg_risk_cache: dict[tuple[str, PkgKey], tuple[list[float], float, list[float], float]] = {}
    adv_mask_cache: dict[tuple[PkgKey, tuple], int] = {}
    zero_h = [0.0] * horizon
    zero_h1 = [0.0] * (horizon + 1)

    # Precompute global dependency graph, reverse-holder index, and equivalence-class leaders ONCE
    (
        pkg_neighbors,
        pkg_rev_holders,
        pkg_dedup_valid,
        pkg_rule3_dedup,
        pkg_r3_key,
    ) = _build_global_dep_indices(state, valid_rel_cache, adv_mask_cache)

    # Precompute freeze-aware deployment availability & per-ecosystem running packages
    in_window_deps: list[str] = []
    dep_avail: dict[str, list[int]] = {}
    dep_eco_running: dict[str, dict[str, dict[PkgKey, tuple]]] = {}

    for did in state.sorted_deployment_ids:
        dep = state.deployments[did]
        wset = dep.windows_set
        avail = [
            k
            for k in range(horizon)
            if ((day + k) % 7 in wset) and not state.is_frozen(did, day + k)
        ]
        dep_avail[did] = avail
        if avail and avail[0] == 0:
            in_window_deps.append(did)
        dep_eco_running[did] = _build_dep_eco_running(dep)

    in_window_set = set(in_window_deps)

    # Phase 1: Discover Rule-3-valid closing bundles for every exposed (did, eco, pkg)
    plain_items: list[_PlainBundle] = []
    # Shared families keyed by BundleSig -> (atoms, primary_flag, {did: _FamilyMember})
    fam_map: dict[BundleSig, tuple[tuple[tuple[str, str, tuple, str], ...], list[bool], dict[str, _FamilyMember]]] = {}
    seen_plain_sigs: set[tuple[str, BundleSig]] = set()

    for did in state.sorted_deployment_ids:
        held = state.exposures.get(did)
        if not held:
            continue
        avail = dep_avail[did]
        if not avail:
            continue
        in_win_today = did in in_window_set
        eco_runs = dep_eco_running[did]
        dep_comp_cache: dict[PkgKey, tuple[dict[PkgKey, tuple], tuple]] = {}

        by_pkg: dict[PkgKey, list[str]] = {}
        for adv_id, exp in held.items():
            by_pkg.setdefault((exp.ecosystem, exp.package), []).append(adv_id)

        for pkg_key, open_adv_ids in sorted(by_pkg.items()):
            eco = pkg_key[0]
            eco_run = eco_runs.get(eco)
            if not eco_run or pkg_key not in eco_run:
                continue
            running_ver = eco_run[pkg_key]

            cand_newer_desc = _newer_dedup_desc(pkg_key, running_ver, pkg_dedup_valid)
            if not cand_newer_desc:
                continue

            # Compute open advisory bitmask on pkg_key and filter to closers (already newest-first)
            pkg_adv_ids = state.advisories_by_package.get(pkg_key, ())
            open_set = set(open_adv_ids)
            open_mask = 0
            bit = 1
            for aid in pkg_adv_ids:
                if aid in open_set:
                    open_mask |= bit
                bit <<= 1

            all_bits = (1 << len(pkg_adv_ids)) - 1
            always_present = all_bits
            closers_desc: list[tuple[tuple, str, int]] = []
            for cv, cs in cand_newer_desc:
                cv_mask = _get_pkg_adv_mask(state, pkg_key, cv, adv_mask_cache)
                if (cv_mask & open_mask) != open_mask:
                    closers_desc.append((cv, cs, cv_mask))
                    always_present &= cv_mask
            if not closers_desc:
                continue

            # Connected component of pkg_key in eco_run (cached across sibling packages on this deployment)
            comp_entry = dep_comp_cache.get(pkg_key)
            if comp_entry is None:
                nbs = pkg_neighbors.get(pkg_key)
                if not nbs:
                    comp_run = {pkg_key: running_ver}
                else:
                    comp_run = {pkg_key: running_ver}
                    stack = [pkg_key]
                    while stack:
                        cur_p = stack.pop()
                        for nxt_p in pkg_neighbors.get(cur_p, ()):
                            if nxt_p in eco_run and nxt_p not in comp_run:
                                comp_run[nxt_p] = eco_run[nxt_p]
                                stack.append(nxt_p)
                comp_skey = tuple(sorted(comp_run.items()))
                comp_entry = (comp_run, comp_skey)
                for cp in comp_run:
                    dep_comp_cache[cp] = comp_entry
            else:
                comp_run, comp_skey = comp_entry

            closable_mask = all_bits & ~always_present
            max_search = 5 if in_win_today else 4
            search_cap = min(max(slots, 4), max_search, len(comp_run))
            node_budget = 48 if in_win_today else 24

            # Track best valid bundle per size (Pareto front: size vs benefit)
            best_by_size: dict[int, tuple[float, tuple, UpgradeMap, list[float]]] = {}
            optimal_sizes: set[int] = set()

            for cv, cs, cv_mask in closers_desc:
                if search_cap < 1:
                    break
                if len(comp_run) == 1:
                    rec_cv = state.releases[pkg_key].get(cv)
                    if rec_cv is not None and rec_cv.requires:
                        continue
                    bundle: UpgradeMap | None = {pkg_key: (cv, cs)}
                elif search_cap == 1:
                    cand_map: UpgradeMap = {pkg_key: (cv, cs)}
                    bundle = (
                        cand_map
                        if _first_broken_requirement(state, eco, comp_run, cand_map, pkg_rev_holders) is None
                        else None
                    )
                else:
                    bundle = _find_repair_bundle_for_target(
                        state=state,
                        eco=eco,
                        eco_running=comp_run,
                        target_pk=pkg_key,
                        target_vk=cv,
                        target_vs=cs,
                        max_bundle_size=search_cap,
                        valid_rel_cache=valid_rel_cache,
                        repair_cache=repair_cache,
                        eco_state_key=comp_skey,
                        pkg_dedup_valid=pkg_dedup_valid,
                        pkg_rev_holders=pkg_rev_holders,
                        node_budget=node_budget,
                    )
                if bundle is None:
                    continue
                bsize = len(bundle)
                if bsize in optimal_sizes:
                    continue

                prefix, total_benefit = _bundle_risk_profile(
                    state,
                    did,
                    bundle,
                    day,
                    horizon,
                    val_horizon,
                    disc_ef,
                    tail_params,
                    g1,
                    g2,
                    cur_pkg_risk_cache,
                    adv_mask_cache,
                    zero_h,
                    zero_h1,
                )
                prev = best_by_size.get(bsize)
                if (
                    prev is None
                    or total_benefit > prev[0] + 1e-9
                    or (abs(total_benefit - prev[0]) <= 1e-9 and cv > prev[1])
                ):
                    best_by_size[bsize] = (total_benefit, cv, bundle, prefix)

                # If target closes all closable advisories on pkg_key and all companions are clean,
                # no older release can do better at size >= bsize!
                if (cv_mask & closable_mask) == 0 and all(
                    (bpk == pkg_key or _get_pkg_adv_mask(state, bpk, bvk, adv_mask_cache) == 0)
                    for bpk, (bvk, _) in bundle.items()
                ):
                    optimal_sizes.add(bsize)
                    if not in_win_today:
                        break
                    if bsize - 1 < search_cap:
                        search_cap = bsize - 1
                    if bsize == 1:
                        break

            if not best_by_size:
                continue

            # Filter to Pareto-undominated bundles (strictly higher benefit for larger size)
            pareto: list[tuple[int, float, UpgradeMap, list[float]]] = []
            max_ben_so_far = -math.inf
            for bsize in sorted(best_by_size.keys()):
                ben, _, bundle, prefix = best_by_size[bsize]
                if ben > 0.0 and ben > max_ben_so_far + 1e-9:
                    pareto.append((bsize, ben, bundle, prefix))
                    max_ben_so_far = ben

            if not pareto:
                continue

            # Primary bundle for Lagrangian demand: highest density (benefit / size)
            primary_idx = max(range(len(pareto)), key=lambda i: (pareto[i][1] / pareto[i][0], pareto[i][1]))

            for p_i, (bsize, total_benefit, bundle, prefix) in enumerate(pareto):
                is_primary = p_i == primary_idx
                cost_arr = [math.inf] * (horizon + 1)
                for k in avail:
                    cost_arr[k] = prefix[k]
                cost_arr[horizon] = total_benefit

                atoms = tuple(
                    (pk[0], pk[1], vk, vs)
                    for pk, (vk, vs) in sorted(bundle.items())
                )
                sig: BundleSig = tuple((a[0], a[1], a[2]) for a in atoms)

                if eco == "plain":
                    if (did, sig) in seen_plain_sigs:
                        continue
                    seen_plain_sigs.add((did, sig))
                    plain_items.append(
                        _PlainBundle(
                            deployment_id=did,
                            upgrades=atoms,
                            slot_cost=bsize,
                            in_window_today=in_win_today,
                            allowed_days=avail + [horizon],
                            cost_arr=cost_arr,
                            total_benefit=total_benefit,
                            primary=is_primary,
                        )
                    )
                else:
                    entry = fam_map.get(sig)
                    member = _FamilyMember(
                        deployment_id=did,
                        allowed_days=avail,
                        cost_arr=cost_arr,
                        unpatched_cost=total_benefit,
                    )
                    if entry is None:
                        fam_map[sig] = (atoms, [is_primary], {did: member})
                    else:
                        if is_primary:
                            entry[1][0] = True
                        prev_m = entry[2].get(did)
                        if prev_m is None or member.unpatched_cost > prev_m.unpatched_cost:
                            entry[2][did] = member

    # Finalize _BundleFamily objects
    families: list[_BundleFamily] = []
    for sig in sorted(fam_map.keys(), key=lambda s: tuple((a[0], a[1]) for a in s)):
        atoms, prim_box, members_dict = fam_map[sig]
        members = [members_dict[d] for d in sorted(members_dict.keys())]
        day_members: list[list[tuple[int, float]]] = [[] for _ in range(horizon)]
        for m_idx, m in enumerate(members):
            ca = m.cost_arr
            for k in m.allowed_days:
                day_members[k].append((m_idx, ca[k]))
        active_days = [k for k in range(horizon) if day_members[k]]
        families.append(
            _BundleFamily(
                sig=sig,
                atoms=atoms,
                slot_cost=len(sig),
                members=members,
                day_members=day_members,
                active_days=active_days,
                has_day0=bool(day_members[0]),
                primary=prim_box[0],
            )
        )

    # Phase 2: Compute converged future shadow prices via bundle-aware Lagrangian decomposition
    bar_lam = _compute_lagrangian_shadow_prices(plain_items, families, caps, horizon, config)

    # Phase 3: Compute exact day-0 opportunity value V_today for each day-0 candidate
    # Entry: (-v_today, slot_cost, kind, tie1, tie2, obj)
    day0_candidates: list[tuple[float, int, int, str, str, Any]] = []

    for item in plain_items:
        if not item.in_window_today or item.slot_cost > slots:
            continue
        ca = item.cost_arr
        sc = item.slot_cost
        best_later = ca[horizon]
        for k in item.allowed_days:
            if k == 0 or k == horizon:
                continue
            v = ca[k] + sc * bar_lam[k]
            if v < best_later:
                best_later = v
        v_today = best_later - ca[0]
        if v_today > 0.0:
            day0_candidates.append(
                (-v_today, sc, 0, item.deployment_id, item.upgrades[0][1], item)
            )

    for fam in families:
        if not fam.has_day0 or fam.slot_cost > slots:
            continue
        j_without_0, _ = _solve_family_ufl(fam, bar_lam, allow_day0=False, force_day0=False)
        j_with_0, _ = _solve_family_ufl(fam, bar_lam, allow_day0=True, force_day0=True)
        v_today = j_without_0 - j_with_0
        if v_today > 0.0:
            day0_candidates.append(
                (-v_today, fam.slot_cost, 1, fam.atoms[0][0], fam.atoms[0][1], fam)
            )

    day0_candidates.sort(key=lambda x: (x[0] / max(1, x[1]), x[0], x[2], x[3], x[4]))

    # Phase 4: Knapsack + marginal-slot selection with ironclad Rule 3 verification
    dep_upgrades: dict[str, dict[str, UpgradeMap]] = {did: {} for did in in_window_deps}
    paid_shared_atoms_map: dict[SharedAtom, str] = {}
    used_slots = 0
    consumed_cand_indices: set[int] = set()

    def try_apply_candidate(cand_idx: int) -> bool:
        nonlocal used_slots
        _, _, kind, _, _, obj = day0_candidates[cand_idx]
        if kind == 0:
            item: _PlainBundle = obj
            did = item.deployment_id
            eco = item.upgrades[0][0]
            eco_run = dep_eco_running[did][eco]
            existing = dep_upgrades[did].get(eco, {})
            merged = _can_commit_bundle_on_dep(
                state, eco, eco_run, existing, item.upgrades, pkg_rev_holders
            )
            if merged is None:
                return False
            extra = len(merged) - len(existing)
            if used_slots + extra > slots:
                return False
            dep_upgrades[did][eco] = merged
            used_slots += extra
            return True
        else:
            fam: _BundleFamily = obj
            eco = fam.atoms[0][0]
            new_atoms = [a for a in fam.atoms if (a[0], a[1], a[2]) not in paid_shared_atoms_map]
            marginal_cost = len(new_atoms)
            if used_slots + marginal_cost > slots:
                return False
            # Test which day-0 members can cleanly accept this bundle
            staged: list[tuple[str, UpgradeMap]] = []
            for m_idx, _ in fam.day_members[0]:
                did = fam.members[m_idx].deployment_id
                eco_run = dep_eco_running[did][eco]
                existing = dep_upgrades[did].get(eco, {})
                merged = _can_commit_bundle_on_dep(
                    state, eco, eco_run, existing, fam.atoms, pkg_rev_holders
                )
                if merged is not None:
                    staged.append((did, merged))
            if not staged:
                return False
            for did, merged in staged:
                dep_upgrades[did][eco] = merged
            for a_eco, a_pkg, a_vk, a_vs in new_atoms:
                paid_shared_atoms_map[(a_eco, a_pkg, a_vk)] = a_vs
            used_slots += marginal_cost
            return True

    # 4a. Knapsack DP selection for optimal integer slot packing of multi-slot vs 1-slot items
    ks_indices = _knapsack_select_day0(day0_candidates, slots)
    for c_idx in ks_indices:
        if used_slots >= slots:
            break
        if try_apply_candidate(c_idx):
            consumed_cand_indices.add(c_idx)

    # 4b. Iterative marginal-value-per-marginal-slot pass (handles conflicts & shared-atom discounts!)
    while used_slots < slots:
        best_idx = -1
        best_ratio = 0.0
        best_v = 0.0
        for c_idx, (neg_v, sc, kind, _, _, obj) in enumerate(day0_candidates):
            if c_idx in consumed_cand_indices:
                continue
            v = -neg_v
            if kind == 0:
                m_cost = sc
            else:
                fam_obj: _BundleFamily = obj
                m_cost = sum(
                    1
                    for a in fam_obj.atoms
                    if (a[0], a[1], a[2]) not in paid_shared_atoms_map
                )
            if used_slots + m_cost > slots:
                continue
            ratio = math.inf if m_cost == 0 else (v / m_cost)
            if ratio > best_ratio + 1e-9 or (
                ratio == best_ratio and v > best_v + 1e-9
            ):
                best_ratio = ratio
                best_v = v
                best_idx = c_idx
        if best_idx == -1:
            break
        consumed_cand_indices.add(best_idx)
        try_apply_candidate(best_idx)

    # Phase 5: Dependency-safe zero-slot piggybacking onto all paid shared atoms
    _piggyback_paid_shared_atoms(
        state=state,
        day=day,
        horizon=horizon,
        val_horizon=val_horizon,
        in_window_deps=in_window_deps,
        dep_eco_running=dep_eco_running,
        dep_upgrades=dep_upgrades,
        paid_shared_atoms_map=paid_shared_atoms_map,
        disc_ef=disc_ef,
        tail_params=tail_params,
        g1=g1,
        g2=g2,
        cur_pkg_risk_cache=cur_pkg_risk_cache,
        adv_mask_cache=adv_mask_cache,
        zero_h=zero_h,
        zero_h1=zero_h1,
        piggyback_clean_non_exposed=config.piggyback_clean_non_exposed,
        pkg_rev_holders=pkg_rev_holders,
    )

    # Phase 6: Exact Rule 4 completion pass (guaranteed 0 Rule 4 violations)
    if used_slots < slots:
        # Order open in-window exposures by descending urgency/weight so Rule 4 fills best first
        open_triples: list[tuple[float, str, str, str, list[str]]] = []
        for did in in_window_deps:
            held = state.exposures.get(did)
            if not held:
                continue
            dep = state.deployments[did]
            by_pkg: dict[PkgKey, list[str]] = {}
            for aid, exp in held.items():
                by_pkg.setdefault((exp.ecosystem, exp.package), []).append(aid)
            for (eco, pkg), adv_ids in by_pkg.items():
                score = sum(
                    dep.criticality
                    * state.advisories[aid].severity
                    * (EXPLOITED_MULTIPLIER if state.advisories[aid].exploited_day is not None else 1)
                    * (OVERDUE_MULTIPLIER if day > held[aid].fix_by else 1)
                    for aid in adv_ids
                )
                open_triples.append((-score, did, eco, pkg, sorted(adv_ids)))
        open_triples.sort()

        rule4_changed = True
        while used_slots < slots and rule4_changed:
            rule4_changed = False
            paid_atoms_set = set(paid_shared_atoms_map.keys())
            paid_by_pkg: dict[PkgKey, list[tuple[tuple, str]]] = {}
            for (a_eco, a_pkg, a_vk), a_vs in paid_shared_atoms_map.items():
                paid_by_pkg.setdefault((a_eco, a_pkg), []).append((a_vk, a_vs))
            for lst in paid_by_pkg.values():
                lst.sort(key=lambda x: x[0], reverse=True)
            new_paid_added = False

            for _, did, eco, pkg, adv_ids in open_triples:
                if used_slots >= slots:
                    break
                pk = (eco, pkg)
                existing_eco = dep_upgrades[did].get(eco, {})
                if pk in existing_eco:
                    continue
                eco_run = dep_eco_running[did].get(eco)
                if not eco_run or pk not in eco_run:
                    continue
                running_ver = eco_run[pk]

                # Closers for any open advisory on (did, pk):
                # Paid shared atoms (0 extra slots, newest-first) union unpaid deduped closers
                # (1 best closer per Rule-3 (inc_mask, own_reqs) class, cleanest/newest first).
                pkg_adv_ids = state.advisories_by_package.get(pk, ())
                open_set = set(adv_ids)
                open_mask = 0
                bit = 1
                for aid in pkg_adv_ids:
                    if aid in open_set:
                        open_mask |= bit
                    bit <<= 1

                closers: list[tuple[tuple, str]] = []
                seen_vks: set[tuple] = set()
                if eco != "plain":
                    for pv, ps in paid_by_pkg.get(pk, ()):
                        if pv <= running_ver:
                            break
                        if (_get_pkg_adv_mask(state, pk, pv, adv_mask_cache) & open_mask) != open_mask:
                            closers.append((pv, ps))
                            seen_vks.add(pv)

                r3_keys_pk = pkg_r3_key.get(pk, {})
                best_unpaid_by_r3: dict[tuple, tuple[int, int, tuple, str]] = {}
                for cv, cs in pkg_dedup_valid.get(pk, ()):
                    if cv <= running_ver:
                        break
                    if cv in seen_vks:
                        continue
                    c_mask = _get_pkg_adv_mask(state, pk, cv, adv_mask_cache)
                    if (c_mask & open_mask) == open_mask:
                        continue
                    rem_open = (c_mask & open_mask).bit_count()
                    rem_all = c_mask.bit_count()
                    r3_k = r3_keys_pk[cv]
                    prev_best = best_unpaid_by_r3.get(r3_k)
                    if prev_best is None or (rem_open, rem_all) < (prev_best[0], prev_best[1]):
                        best_unpaid_by_r3[r3_k] = (rem_open, rem_all, cv, cs)
                if best_unpaid_by_r3:
                    for _, _, cv, cs in sorted(
                        best_unpaid_by_r3.values(),
                        key=lambda x: (x[0], x[1]),
                    ):
                        closers.append((cv, cs))

                if not closers:
                    continue

                found = _exact_rule4_closing_bundle(
                    state=state,
                    eco=eco,
                    eco_running=eco_run,
                    existing_eco_upgrades=existing_eco,
                    paid_shared_atoms=paid_atoms_set,
                    remaining_slots=slots - used_slots,
                    target_pk=pk,
                    target_closers=closers,
                    valid_rel_cache=valid_rel_cache,
                    pkg_dedup_valid=pkg_rule3_dedup,
                    pkg_rev_holders=pkg_rev_holders,
                    paid_by_pkg=paid_by_pkg,
                )
                if found is None:
                    continue

                merged = dict(existing_eco)
                merged.update(found)
                dep_upgrades[did][eco] = merged

                if eco == "plain":
                    used_slots += len(found)
                else:
                    for f_pk, (f_vk, f_vs) in found.items():
                        atom = (f_pk[0], f_pk[1], f_vk)
                        if atom not in paid_atoms_set:
                            paid_atoms_set.add(atom)
                            paid_shared_atoms_map[atom] = f_vs
                            p_list = paid_by_pkg.setdefault(f_pk, [])
                            p_list.append((f_vk, f_vs))
                            p_list.sort(key=lambda x: x[0], reverse=True)
                            used_slots += 1
                            new_paid_added = True
                rule4_changed = True

            if new_paid_added:
                _piggyback_paid_shared_atoms(
                    state=state,
                    day=day,
                    horizon=horizon,
                    val_horizon=val_horizon,
                    in_window_deps=in_window_deps,
                    dep_eco_running=dep_eco_running,
                    dep_upgrades=dep_upgrades,
                    paid_shared_atoms_map=paid_shared_atoms_map,
                    disc_ef=disc_ef,
                    tail_params=tail_params,
                    g1=g1,
                    g2=g2,
                    cur_pkg_risk_cache=cur_pkg_risk_cache,
                    adv_mask_cache=adv_mask_cache,
                    zero_h=zero_h,
                    zero_h1=zero_h1,
                    piggyback_clean_non_exposed=config.piggyback_clean_non_exposed,
                    pkg_rev_holders=pkg_rev_holders,
                )

    # Phase 7: Dependency-safe proactive spare-slot freshness upgrades
    if config.proactive_spare_slots and used_slots < slots:
        used_slots += _select_proactive_upgrades(
            state=state,
            remaining_slots=slots - used_slots,
            in_window_deps=in_window_deps,
            dep_eco_running=dep_eco_running,
            dep_upgrades=dep_upgrades,
            paid_shared_atoms_map=paid_shared_atoms_map,
            valid_rel_cache=valid_rel_cache,
            config=config,
            pkg_rev_holders=pkg_rev_holders,
        )

    # Flatten and sort deterministically
    upgrades: list[dict[str, str]] = []
    for did in sorted(dep_upgrades.keys()):
        eco_map = dep_upgrades[did]
        for eco in sorted(eco_map.keys()):
            for (_, pkg), (_, ver_str) in sorted(eco_map[eco].items()):
                upgrades.append(
                    {
                        "deployment_id": did,
                        "ecosystem": eco,
                        "package": pkg,
                        "version": ver_str,
                    }
                )
    upgrades.sort(key=lambda u: (u["deployment_id"], u["ecosystem"], u["package"]))
    return upgrades
