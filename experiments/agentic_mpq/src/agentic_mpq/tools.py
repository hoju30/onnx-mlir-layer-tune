"""Deterministic allocation tools and an isolated adapter for the frozen baseline.

The allocation format is deliberately independent of the LLM transport::

    {"cost_unit": "bc_proxy", "backend": "EXHAUSTIVE_REFERENCE",
     "time_limit_seconds": 1, "max_combinations": 100,
     "constraints": {"max_size_bytes": 100, "max_bops": 1000},
     "sites": [{"id": "site:0", "candidates": [
         {"id": "w4a4", "cost": 1, "size_bytes": 10, "bops": 100}]}]}

An optional ``exclude_allocations`` list holds complete allocations the solver must not
return (no-good cuts), so a search can ask for the next-best alternative; with
``min_changed_sites`` d the solution must differ from each of them in at least d sites.
Backends: EXHAUSTIVE_REFERENCE (small fixtures), MILP_HIGHS (exact), LP_RELAXATION_REPAIR
(LP bound + rounding + greedy repair / improvement) and PARETO_BEAM (non-dominated beam search,
``beam_width``); the two heuristics return FEASIBLE solutions without optimality claims.

An allocation maps each site ID to exactly one candidate ID. Costs in one problem
must have the same explicit unit and context. This first adapter supports additive
costs only; measured interaction terms need a separately validated extension.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


def _finite(value: Any, name: str, *, positive: bool = False,
            nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return float(value)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _normalize_problem(problem: dict) -> tuple[list, dict, str]:
    if not isinstance(problem, dict):
        raise ValueError("problem must be an object")
    unit = _identifier(problem.get("cost_unit"), "cost_unit")
    if problem.get("pairwise_terms"):
        raise ValueError("pairwise_terms is not read (the objective is additive plus explicit 'interactions'); "
                         "use interactions so that no term is silently discarded")
    constraints = problem.get("constraints")
    if not isinstance(constraints, dict):
        raise ValueError("constraints must be an object")
    for name in ("max_size_bytes", "max_bops"):
        _finite(constraints.get(name), f"constraints.{name}", positive=True)
    allowed = constraints.get("allowed_formats")
    if allowed is not None and (not isinstance(allowed, list) or
                                any(not isinstance(value, str) for value in allowed)):
        raise ValueError("allowed_formats must be a list of format names")
    sites = problem.get("sites")
    if not isinstance(sites, list) or not sites:
        raise ValueError("sites must be a nonempty list")
    seen_sites = set()
    for site in sites:
        if not isinstance(site, dict):
            raise ValueError("every site must be an object")
        site_id = _identifier(site.get("id"), "site.id")
        if site_id in seen_sites:
            raise ValueError(f"duplicate site ID: {site_id}")
        seen_sites.add(site_id)
        candidates = site.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"{site_id}: candidates must be a nonempty list")
        seen_candidates = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError(f"{site_id}: candidate must be an object")
            candidate_id = _identifier(candidate.get("id"), "candidate.id")
            if candidate_id in seen_candidates:
                raise ValueError(f"{site_id}: duplicate candidate ID: {candidate_id}")
            seen_candidates.add(candidate_id)
            _finite(candidate.get("cost"), f"{site_id}/{candidate_id}.cost")
            for name in ("size_bytes", "bops"):
                _finite(candidate.get(name), f"{site_id}/{candidate_id}.{name}", nonnegative=True)
            if candidate.get("cost_unit", unit) != unit:
                raise ValueError("candidate costs use different units")
            if candidate.get("context_id", problem.get("context_id")) != problem.get("context_id"):
                raise ValueError("candidate costs use different contexts")
            # Unsupported dependency models must not silently become independent
            # site switches. Their implementation is a separate capability.
            if candidate.get("requires") or candidate.get("incompatible_with"):
                raise ValueError("candidate dependencies require a supported joint-candidate backend")
    excluded = problem.get("exclude_allocations", [])
    if not isinstance(excluded, list) or any(
            not isinstance(item, dict) or set(item) != seen_sites or
            any(not isinstance(value, str) for value in item.values()) for item in excluded):
        raise ValueError("exclude_allocations must be complete allocations over the problem's sites")
    changed = problem.get("min_changed_sites", 1)
    if isinstance(changed, bool) or not isinstance(changed, int) or not 1 <= changed <= len(sites):
        raise ValueError("min_changed_sites must be an integer in 1..number of sites")
    if changed > 1 and problem.get("backend") not in ("MILP_HIGHS", "EXHAUSTIVE_REFERENCE"):
        raise ValueError("min_changed_sites > 1 needs MILP_HIGHS or EXHAUSTIVE_REFERENCE")
    interactions = problem.get("interactions", [])
    if not isinstance(interactions, list):
        raise ValueError("interactions must be a list")
    by_id = {site["id"]: {c["id"] for c in site["candidates"]} for site in sites}
    for term in interactions:
        pair = term.get("sites") if isinstance(term, dict) else None
        if not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1] or any(s not in by_id for s in pair):
            raise ValueError("an interaction needs two distinct problem sites")
        if not isinstance(term.get("terms"), dict):
            raise ValueError("an interaction needs terms {'a_candidate|b_candidate': value}")
        for key, value in term["terms"].items():
            parts = key.split("|")
            if len(parts) != 2 or parts[0] not in by_id[pair[0]] or parts[1] not in by_id[pair[1]]:
                raise ValueError(f"interaction term {key} names no candidate pair of {pair}")
            _finite(value, f"interaction {pair} {key}")
    if interactions and problem.get("backend") not in ("MILP_HIGHS", "EXHAUSTIVE_REFERENCE"):
        raise ValueError("interactions need MILP_HIGHS or EXHAUSTIVE_REFERENCE")
    return sites, constraints, unit


def validate_allocation(problem: dict, allocation: dict) -> dict:
    """Recompute totals and enforce hard constraints independently of the solver.

    Malformed problems raise ValueError. A malformed/infeasible allocation returns
    ``valid=False`` with violations, allowing the Runtime to record a rejection.
    """
    sites, constraints, unit = _normalize_problem(problem)
    violations = []
    if not isinstance(allocation, dict):
        return {"valid": False, "violations": ["allocation must be an object"]}
    changed = problem.get("min_changed_sites", 1)
    for banned in problem.get("exclude_allocations", []):
        if sum(allocation.get(site) != choice for site, choice in banned.items()) < changed:
            violations.append(f"allocation differs from an excluded allocation in fewer than {changed} sites")
            break
    expected = {site["id"] for site in sites}
    if set(allocation) != expected:
        violations.append("allocation must choose exactly one candidate for every site and no extra sites")
    selected = []
    for site in sites:
        choice = allocation.get(site["id"])
        candidate = next((item for item in site["candidates"] if item["id"] == choice), None)
        if candidate is None:
            violations.append(f"{site['id']}: unknown or missing candidate")
            continue
        if candidate.get("supported", True) is not True or candidate.get("enabled", True) is not True:
            violations.append(f"{site['id']}: candidate is unavailable")
        allowed = constraints.get("allowed_formats")
        if allowed is not None:
            for key in ("weight_format", "activation_format"):
                if key in candidate and candidate[key] not in allowed:
                    violations.append(f"{site['id']}: unsupported {key}")
        selected.append(candidate)
    try:
        size = math.fsum(item["size_bytes"] for item in selected)
        bops = math.fsum(item["bops"] for item in selected)
        objective = math.fsum([item["cost"] for item in selected] + [
            term["terms"].get(f"{allocation.get(term['sites'][0])}|{allocation.get(term['sites'][1])}", 0.0)
            for term in problem.get("interactions", [])])
    except OverflowError as error:
        raise ValueError("aggregate objective or resource cost is nonfinite") from error
    if not all(math.isfinite(value) for value in (size, bops, objective)):
        violations.append("aggregate objective or resource cost is nonfinite")
    # No slack is added here: solver tolerances do not relax hard budgets.
    if size > constraints["max_size_bytes"]:
        violations.append("size_bytes exceeds max_size_bytes")
    if bops > constraints["max_bops"]:
        violations.append("bops exceeds max_bops")
    return {"valid": not violations, "violations": violations, "objective": objective,
            "cost_unit": unit, "size_bytes": size, "bops": bops,
            "resource_usage": {"size_bytes": size, "bops": bops}}


BACKENDS = ("EXHAUSTIVE_REFERENCE", "MILP_HIGHS", "LP_RELAXATION_REPAIR", "PARETO_BEAM")


def _usable(item, constraints):
    allowed = constraints.get("allowed_formats")
    ok = item.get("supported", True) is True and item.get("enabled", True) is True
    return ok and (allowed is None or all(item.get(k) is None or item[k] in allowed
                                          for k in ("weight_format", "activation_format")))


def _totals(sites, choice):
    picked = [site["candidates"][choice[k]] for k, site in enumerate(sites)]
    return (math.fsum(c["cost"] for c in picked), math.fsum(c["size_bytes"] for c in picked),
            math.fsum(c["bops"] for c in picked))


def _excess(size, bops, constraints):
    return max(size / constraints["max_size_bytes"] - 1, 0) + max(bops / constraints["max_bops"] - 1, 0)


def _repair_and_improve(problem, sites, constraints, choice):
    """Greedy repair to feasibility (cheapest cost increase per unit of resource excess removed), then greedy
    improvement (largest cost decrease that stays feasible). Excluded allocations count as infeasible."""
    excluded = [tuple(a[s["id"]] for s in sites) for a in problem.get("exclude_allocations", [])]
    ids = lambda c: tuple(sites[k]["candidates"][c[k]]["id"] for k in range(len(sites)))  # noqa: E731
    usable = [[i for i, c in enumerate(site["candidates"]) if _usable(c, constraints)] for site in sites]
    steps = 0
    while True:
        cost, size, bops = _totals(sites, choice)
        excess = _excess(size, bops, constraints)
        if excess <= 0 and ids(choice) not in excluded:
            break
        best = None
        for k, site in enumerate(sites):
            current = site["candidates"][choice[k]]
            for i in usable[k]:
                if i == choice[k]:
                    continue
                c = site["candidates"][i]
                trial = list(choice)
                trial[k] = i
                new_excess = _excess(size - current["size_bytes"] + c["size_bytes"],
                                     bops - current["bops"] + c["bops"], constraints)
                gain = excess - new_excess
                if excess > 0 and gain <= 0:
                    continue
                score = (c["cost"] - current["cost"]) / gain if excess > 0 else c["cost"] - current["cost"]
                if best is None or score < best[0]:
                    best = (score, trial)
        if best is None or steps > 10 * len(sites) * 8:
            return None, steps
        choice, steps = best[1], steps + 1
    while True:                                   # improvement: only feasible, non-excluded moves
        cost, size, bops = _totals(sites, choice)
        best = None
        for k, site in enumerate(sites):
            current = site["candidates"][choice[k]]
            for i in usable[k]:
                c = site["candidates"][i]
                if c["cost"] >= current["cost"]:
                    continue
                if _excess(size - current["size_bytes"] + c["size_bytes"], bops - current["bops"] + c["bops"],
                           constraints) > 0:
                    continue
                trial = list(choice)
                trial[k] = i
                if ids(trial) in excluded:
                    continue
                if best is None or c["cost"] - current["cost"] < best[0]:
                    best = (c["cost"] - current["cost"], trial)
        if best is None:                          # pair moves: one site up, one site down, still feasible
            moves = [(k, i, site["candidates"][i]["cost"] - site["candidates"][choice[k]]["cost"],
                      site["candidates"][i]["size_bytes"] - site["candidates"][choice[k]]["size_bytes"],
                      site["candidates"][i]["bops"] - site["candidates"][choice[k]]["bops"])
                     for k, site in enumerate(sites) for i in usable[k] if i != choice[k]]
            for a in moves:
                for b in moves:
                    if a[0] >= b[0] or a[2] + b[2] >= 0 or (best and a[2] + b[2] >= best[0]):
                        continue
                    if _excess(size + a[3] + b[3], bops + a[4] + b[4], constraints) > 0:
                        continue
                    trial = list(choice)
                    trial[a[0]], trial[b[0]] = a[1], b[1]
                    if ids(trial) not in excluded:
                        best = (a[2] + b[2], trial)
        if best is None:
            return choice, steps
        choice, steps = best[1], steps + 1


def _result(problem, sites, unit, backend, choice, started, **extra):
    out = {"backend": backend, "status": "INFEASIBLE", "allocation": None, "objective": None, "cost_unit": unit,
           "wall_seconds": time.monotonic() - started, **extra}
    if choice is None:
        return out
    allocation = {site["id"]: site["candidates"][choice[k]]["id"] for k, site in enumerate(sites)}
    check = validate_allocation(problem, allocation)
    if not check["valid"]:
        return {**out, "status": "INVALID_SOLUTION", "validation": check}
    return {**out, "status": "FEASIBLE", "allocation": allocation, "objective": check["objective"],
            "validation": check, "size_bytes": check["size_bytes"], "bops": check["bops"]}


def _lp_relaxation_repair(problem, sites, constraints, unit, limit, started):
    """LP relaxation of the same problem (HiGHS), largest fractional choice per site, then greedy repair /
    improvement. The LP optimum is a lower bound of the integer problem, so the gap is a true bound."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as error:
        raise RuntimeError("LP_RELAXATION_REPAIR needs scipy/numpy") from error
    flat = [(k, i, c) for k, site in enumerate(sites) for i, c in enumerate(site["candidates"])]
    row, col, val = [], [], []
    for j, (k, i, c) in enumerate(flat):
        row += [k, len(sites), len(sites) + 1]
        col += [j] * 3
        val += [1, c["size_bytes"] / constraints["max_size_bytes"], c["bops"] / constraints["max_bops"]]
    matrix = coo_matrix((val, (row, col)), shape=(len(sites) + 2, len(flat))).tocsc()
    lp = milp(np.array([c["cost"] for _, _, c in flat]), integrality=np.zeros(len(flat)),
              bounds=Bounds(np.zeros(len(flat)), np.array([1.0 if _usable(c, constraints) else 0.0 for _, _, c in flat])),
              constraints=LinearConstraint(matrix, np.array([1.] * len(sites) + [-np.inf] * 2),
                                           np.array([1.] * len(sites) + [1.] * 2)),
              options={"time_limit": limit})
    if lp.x is None:
        return _result(problem, sites, unit, "LP_RELAXATION_REPAIR", None, started, lp_status=int(lp.status))
    choice = []
    for k, site in enumerate(sites):
        weights = [(lp.x[j], -c["cost"], i) for j, (kk, i, c) in enumerate(flat) if kk == k and _usable(c, constraints)]
        choice.append(max(weights)[2])
    fractional = int(sum(1 for v in lp.x if 1e-6 < v < 1 - 1e-6))
    choice, steps = _repair_and_improve(problem, sites, constraints, choice)
    out = _result(problem, sites, unit, "LP_RELAXATION_REPAIR", choice, started, lp_bound=float(lp.fun),
                  fractional_variables=fractional, repair_steps=steps,
                  note="the LP bound ignores excluded allocations" if problem.get("exclude_allocations") else None)
    if out["objective"] is not None:
        out["gap"] = out["objective"] - float(lp.fun)
    return out


def _pareto_beam(problem, sites, constraints, unit, started):
    """Beam search over sites keeping states non-dominated in (cost, size, BOPs) that can still meet the caps;
    at most ``beam_width`` states per depth (evenly spread along cost). Returns the cheapest feasible end
    state and the size of the final non-dominated archive (explored states only, not the global frontier)."""
    width = _positive_int(problem.get("beam_width", 64), "beam_width")
    usable = [[i for i, c in enumerate(site["candidates"]) if _usable(c, constraints)] for site in sites]
    if any(not u for u in usable):
        return _result(problem, sites, unit, "PARETO_BEAM", None, started)
    min_size = [min(sites[k]["candidates"][i]["size_bytes"] for i in usable[k]) for k in range(len(sites))]
    min_bops = [min(sites[k]["candidates"][i]["bops"] for i in usable[k]) for k in range(len(sites))]
    rest_size = [math.fsum(min_size[k:]) for k in range(len(sites) + 1)]
    rest_bops = [math.fsum(min_bops[k:]) for k in range(len(sites) + 1)]
    excluded = {tuple(a[s["id"]] for s in sites) for a in problem.get("exclude_allocations", [])}
    states = [(0.0, 0.0, 0.0, ())]
    for k, site in enumerate(sites):
        grown = []
        for cost, size, bops, picks in states:
            for i in usable[k]:
                c = site["candidates"][i]
                s2, b2 = size + c["size_bytes"], bops + c["bops"]
                if s2 + rest_size[k + 1] > constraints["max_size_bytes"] or b2 + rest_bops[k + 1] > constraints["max_bops"]:
                    continue
                grown.append((cost + c["cost"], s2, b2, picks + (i,)))
        grown.sort()
        front, best_size, best_bops = [], [], []
        for state in grown:                        # cost-sorted: keep states not dominated by a cheaper one
            if any(s <= state[1] and b <= state[2] for s, b in zip(best_size, best_bops)):
                continue
            front.append(state)
            best_size.append(state[1])
            best_bops.append(state[2])
        if len(front) > width:
            step = (len(front) - 1) / (width - 1) if width > 1 else 0
            front = [front[round(j * step)] for j in range(width)] if width > 1 else front[:1]
        states = front
    final = [st for st in states if tuple(sites[k]["candidates"][i]["id"] for k, i in enumerate(st[3])) not in excluded]
    choice = list(min(final)[3]) if final else None
    return _result(problem, sites, unit, "PARETO_BEAM", choice, started, beam_width=width,
                   archive_size=len(states), archive=[{"cost": st[0], "size_bytes": st[1], "bops": st[2]}
                                                       for st in states[:32]])


def solve_allocation(problem: dict) -> dict:
    """Solve one explicit, bounded additive allocation problem.

    No backend fallback is implicit. EXHAUSTIVE_REFERENCE is a small-fixture
    reference solver, never a substitute labelled as HiGHS. MILP_HIGHS lazily
    imports SciPy and reports unavailable dependencies instead of fabricating a
    solution. Every proposed allocation passes an independent constraint check.
    """
    sites, constraints, unit = _normalize_problem(problem)
    limit = _finite(problem.get("time_limit_seconds"), "time_limit_seconds", positive=True)
    backend = problem.get("backend")
    if backend not in BACKENDS:
        raise ValueError(f"backend must explicitly select one of {BACKENDS}")
    started = time.monotonic()
    if backend == "LP_RELAXATION_REPAIR":
        return _lp_relaxation_repair(problem, sites, constraints, unit, limit, started)
    if backend == "PARETO_BEAM":
        return _pareto_beam(problem, sites, constraints, unit, started)
    if backend == "EXHAUSTIVE_REFERENCE":
        cap = _positive_int(problem.get("max_combinations"), "max_combinations")
        count = math.prod(len(site["candidates"]) for site in sites)
        if count > cap:
            raise ValueError(f"reference enumeration has {count} combinations, exceeding limit {cap}")
        best = None
        checked = 0
        timed_out = False
        for choices in itertools.product(*(site["candidates"] for site in sites)):
            if time.monotonic() - started >= limit:
                timed_out = True
                break
            checked += 1
            allocation = {site["id"]: choice["id"] for site, choice in zip(sites, choices)}
            validation = validate_allocation(problem, allocation)
            if validation["valid"] and (best is None or validation["objective"] < best[1]["objective"]):
                best = (allocation, validation)
        status = ("FEASIBLE" if best else "TIMEOUT") if timed_out else ("OPTIMAL" if best else "INFEASIBLE")
        result = {"backend": backend, "status": status, "allocation": best[0] if best else None,
                  "objective": best[1]["objective"] if best else None, "cost_unit": unit,
                  "validation": best[1] if best else None, "combinations_checked": checked,
                  "timed_out": timed_out, "wall_seconds": time.monotonic() - started}
        if best:
            result.update(size_bytes=best[1]["size_bytes"], bops=best[1]["bops"])
        return result
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as error:
        raise RuntimeError("MILP_HIGHS is unavailable: install the declared scipy/numpy optional dependencies") from error
    flat = [(site["id"], item) for site in sites for item in site["candidates"]]
    n = len(flat)
    row, col, values = [], [], []
    site_index = {site["id"]: index for index, site in enumerate(sites)}
    upper_bounds = []
    for index, (site_id, item) in enumerate(flat):
        row.extend((site_index[site_id], len(sites), len(sites) + 1))
        col.extend((index,) * 3)
        values.extend((1, item["size_bytes"] / constraints["max_size_bytes"],
                       item["bops"] / constraints["max_bops"]))
        usable = item.get("supported", True) is True and item.get("enabled", True) is True
        allowed = constraints.get("allowed_formats")
        if allowed is not None:
            usable = usable and all(item.get(key) is None or item[key] in allowed
                                    for key in ("weight_format", "activation_format"))
        upper_bounds.append(1 if usable else 0)
    # one no-good row per excluded allocation: at most |sites| - 1 of its choices may be kept
    excluded = problem.get("exclude_allocations", [])
    index_of = {(site_id, item["id"]): index for index, (site_id, item) in enumerate(flat)}
    for k, banned in enumerate(excluded):
        for site_id, choice in banned.items():
            if (site_id, choice) in index_of:
                row.append(len(sites) + 2 + k)
                col.append(index_of[(site_id, choice)])
                values.append(1)
    # interactions: y = x_a AND x_b per measured candidate pair (y >= x_a + x_b - 1, y <= x_a, y <= x_b)
    pair_rows, pair_cost = [], []
    n_rows = len(sites) + 2 + len(excluded)
    for term in problem.get("interactions", []):
        a, b = term["sites"]
        for key, value in term["terms"].items():
            ca, cb = key.split("|")
            j = n + len(pair_cost)
            pair_cost.append(value)
            for coefficients, lo, hi in (({j: 1, index_of[(a, ca)]: -1, index_of[(b, cb)]: -1}, -1.0, np.inf),
                                         ({j: 1, index_of[(a, ca)]: -1}, -np.inf, 0.0),
                                         ({j: 1, index_of[(b, cb)]: -1}, -np.inf, 0.0)):
                for column, coefficient in coefficients.items():
                    row.append(n_rows + len(pair_rows))
                    col.append(column)
                    values.append(coefficient)
                pair_rows.append((lo, hi))
    total = n + len(pair_cost)
    matrix = coo_matrix((values, (row, col)), shape=(n_rows + len(pair_rows), total)).tocsc()
    lower = np.array([1.] * len(sites) + [-np.inf, -np.inf] + [-np.inf] * len(excluded) + [lo for lo, _ in pair_rows])
    nogood = [len(sites) - float(problem.get("min_changed_sites", 1))] * len(excluded) + [hi for _, hi in pair_rows]
    # HiGHS accepts rows up to its feasibility tolerance, but the hard budgets are checked exactly.
    # A solution just over a cap is re-solved once with both resource rows shrunk by 1 ppm.
    for shrink in (0.0, 1e-6):
        upper = np.array([1.] * len(sites) + [1. - shrink] * 2 + nogood)
        remaining = limit - (time.monotonic() - started)
        if remaining <= 0:
            return {"backend": backend, "status": "TIMEOUT", "allocation": None,
                    "objective": None, "cost_unit": unit, "timed_out": True,
                    "wall_seconds": time.monotonic() - started}
        result = milp(np.array([item["cost"] for _, item in flat] + pair_cost),
                      integrality=np.array([1] * n + [0] * len(pair_cost)),
                      bounds=Bounds(np.zeros(total), np.array(upper_bounds + [1.0] * len(pair_cost))),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options={"time_limit": remaining, "mip_rel_gap": 0.0})
        status = {0: "OPTIMAL", 1: "TIMEOUT", 2: "INFEASIBLE", 3: "UNBOUNDED"}.get(result.status, "ERROR")
        output = {"backend": backend, "status": status, "allocation": None,
                  "objective": None, "cost_unit": unit, "solver_status": int(result.status),
                  "message": str(result.message), "timed_out": result.status == 1,
                  "cap_shrink": shrink, "wall_seconds": time.monotonic() - started}
        if result.x is None:
            break
        allocation = {}
        for (site_id, item), value in zip(flat, result.x[:n]):
            if value > .5:
                if site_id in allocation:
                    raise RuntimeError("solver returned multiple choices for a site")
                allocation[site_id] = item["id"]
        check = validate_allocation(problem, allocation)
        if not check["valid"]:
            output.update(status="INVALID_SOLUTION", validation=check)
            continue
        output.update(allocation=allocation, objective=check["objective"], validation=check,
                      size_bytes=check["size_bytes"], bops=check["bops"])
        if result.status == 1:
            output["status"] = "FEASIBLE"
        break
    for key in ("mip_gap", "mip_dual_bound"):
        value = getattr(result, key, None)
        output[key] = float(value) if value is not None and math.isfinite(value) else None
    return output


class LegacyBaselineAdapter:
    """Run the existing CLI in a separate process and a new artifact directory.

    It preserves legacy signed-affine activation quantization and symmetric,
    per-channel weights. Its held-out evaluation must not be used by the adaptive
    Agent loop; that requires a separate split-aware adapter.
    """

    MODELS = ("mobilenetv2", "resnet18", "efficientnet_b0", "gpt2", "bert", "qwen3")

    def __init__(self, repo_root: str | Path, python_executable: str | Path = sys.executable):
        self.repo_root = Path(repo_root).resolve()
        self.script = self.repo_root / "experiments/mixed_precision/run_native_auto.py"
        # Venv Python executables often symlink to the system binary. Resolving
        # that link loses the nearby pyvenv.cfg and silently switches packages.
        # Absolute paths are sufficient for subprocess isolation; preserve links.
        self.python_executable = Path(os.path.abspath(python_executable))
        if not self.script.is_file():
            raise ValueError(f"legacy baseline entry point does not exist: {self.script}")
        if not self.python_executable.is_file():
            raise ValueError("python_executable must point to an existing interpreter")

    def plan(self, *, model: str, run_dir: str | Path, timeout_seconds: float,
             images_dir: str | Path | None = None, num_eval: int = 1000,
             time_limit_seconds: float = 10, eval_chunks: int = 1,
             fp32_baseline: bool = True) -> dict:
        if model not in self.MODELS:
            raise ValueError(f"unsupported legacy model: {model}")
        _finite(timeout_seconds, "timeout_seconds", positive=True)
        _finite(time_limit_seconds, "time_limit_seconds", positive=True)
        _positive_int(num_eval, "num_eval")
        _positive_int(eval_chunks, "eval_chunks")
        if not isinstance(fp32_baseline, bool):
            raise ValueError("fp32_baseline must be boolean")
        run = Path(run_dir).resolve()
        if run.exists() and (not run.is_dir() or any(run.iterdir())):
            raise ValueError("run_dir must be new or empty to preserve previous artifacts")
        command = [str(self.python_executable), str(self.script), "--models", model,
                   "--out-dir", str(run / "artifacts"), "--policy", "2d",
                   "--num-eval", str(num_eval), "--time-limit", str(time_limit_seconds),
                   "--eval-chunks", str(eval_chunks)]
        if images_dir is not None:
            images = Path(images_dir).resolve()
            if not images.is_dir():
                raise ValueError("images_dir must be an existing directory")
            command.extend(("--images-dir", str(images)))
        if not fp32_baseline:
            command.append("--no-fp32-baseline")
        return {"tool": "LEGACY_NATIVE_AUTO", "command": command, "cwd": str(run),
                "timeout_seconds": timeout_seconds,
                "environment_overrides": {"ONNX_MLIR_ROOT": str(self.repo_root)},
                "quantization_semantics": {"activation": "SIGNED_AFFINE_STATIC_MINMAX",
                                           "weight": "SIGNED_SYMMETRIC_PER_CHANNEL"},
                "evaluation_split": "LEGACY_HELD_OUT", "usable_for_agent_selection": False,
                "stdout_log": str(run / "stdout.log"), "stderr_log": str(run / "stderr.log"),
                "result_path": str(run / "artifacts/summary.json")}

    def invoke(self, **arguments) -> dict:
        """Execute only a plan constructed from validated CLI parameters."""
        plan = self.plan(**arguments)
        run = Path(plan["cwd"])
        run.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also prevents a repeated action from rerunning the
        # expensive baseline after this adapter has already started it.
        with (run / "legacy_plan.json").open("x") as handle:
            json.dump(plan, handle, indent=2, allow_nan=False)
            handle.write("\n")
        env = os.environ.copy()
        env.update(plan["environment_overrides"])
        started = time.monotonic()
        status = "SUCCESS"
        timed_out = False
        with open(plan["stdout_log"], "w") as stdout, open(plan["stderr_log"], "w") as stderr:
            try:
                process = subprocess.Popen(plan["command"], cwd=run, env=env, stdout=stdout,
                                           stderr=stderr, start_new_session=True)
                try:
                    code = process.wait(timeout=plan["timeout_seconds"])
                except subprocess.TimeoutExpired:
                    timed_out = True
                    status = "TIMEOUT"
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    code = process.wait()
                if code != 0 and not timed_out:
                    status = "FAILED"
            except OSError as error:
                code = None
                status = "FAILED_TO_START"
                stderr.write(str(error) + "\n")
        report = {"tool": plan["tool"], "status": status, "exit_code": code,
                  "timed_out": timed_out, "wall_seconds": time.monotonic() - started,
                  "stdout_log": plan["stdout_log"], "stderr_log": plan["stderr_log"],
                  "result_path": plan["result_path"],
                  "quantization_semantics": plan["quantization_semantics"],
                  "evaluation_split": plan["evaluation_split"], "usable_for_agent_selection": False}
        if status == "SUCCESS":
            result_path = Path(plan["result_path"])
            if not result_path.is_file():
                report.update(status="INVALID_RESULT", error="legacy process produced no summary.json")
            else:
                try:
                    report["legacy_results"] = json.loads(result_path.read_text(),
                                                         parse_constant=lambda value: (_ for _ in ()).throw(
                                                             ValueError(f"nonfinite JSON value: {value}")))
                    if not isinstance(report["legacy_results"], dict) or not report["legacy_results"]:
                        raise ValueError("legacy summary must be a nonempty object")
                except (ValueError, OSError) as error:
                    report.update(status="INVALID_RESULT", error=str(error))
        (run / "legacy_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return report
