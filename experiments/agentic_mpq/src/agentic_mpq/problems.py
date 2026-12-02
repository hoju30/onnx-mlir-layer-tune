"""Candidate pools and cost tables registered by the Runtime, and the search problem built from them.

A *candidate pool* says which candidates every allocation site may use::

    {"pool_id": "pool:<hash>", "quantizer_id": "q:<hash>", "quantizer": {...}, "parent_pool_id": None,
     "sites": {"site:main:w1": [{"id": "int4", "weight_format": "int4", "activation_format": "int8",
                                  "size_bytes": 10.0, "bops": 100.0}, ...]}}

A *cost table* holds one estimator's per-site, per-candidate costs for one quantizer::

    {"table_id": "table:BC:<hash>", "method": "BC", "cost_unit": "...", "context_id": "...",
     "quantizer_id": "q:<hash>", "calibration": {"dataset_id": ..., "samples": 10},
     "costs": {"site:main:w1": {"int4": 0.5, "int6": 0.01}}}

``build_problem`` joins a pool and a table into the additive problem of ``tools.solve_allocation``.
Missing costs are an error (never zero), and tables of other quantizers are rejected. The Runtime
rebuilds the problem from its own committed pool and table to check every search result.
"""
from __future__ import annotations

import math

from .contracts import ContractError, digest


def _number(value, name, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError("SCHEMA_INVALID", f"{name} must be a finite number")
    if nonnegative and value < 0:
        raise ContractError("SCHEMA_INVALID", f"{name} must be nonnegative")
    return value


def pool_id(pool: dict) -> str:
    return "pool:" + digest({k: pool[k] for k in ("quantizer_id", "sites")})[:16]


def table_id(table: dict) -> str:
    content = {k: table[k] for k in ("method", "cost_unit", "context_id", "quantizer_id", "calibration", "costs")}
    if table.get("interactions"):
        content["interactions"] = table["interactions"]
    if table.get("background_candidate_id"):
        content["background_candidate_id"] = table["background_candidate_id"]
    if table.get("route_context"):
        content["route_context"] = table["route_context"]
    return f"table:{table['method']}:" + digest(content)[:16]


def validate_pool(pool: dict, allocation_sites: list[str]) -> dict:
    if not isinstance(pool, dict) or not isinstance(pool.get("sites"), dict):
        raise ContractError("SCHEMA_INVALID", "candidate_pool needs a sites object")
    if not isinstance(pool.get("quantizer_id"), str) or not isinstance(pool.get("quantizer"), dict):
        raise ContractError("SCHEMA_INVALID", "candidate_pool needs quantizer and quantizer_id")
    if pool["quantizer_id"] != "q:" + digest(pool["quantizer"])[:16]:
        raise ContractError("SCHEMA_INVALID", "quantizer_id does not match the quantizer")
    if set(pool["sites"]) != set(allocation_sites):
        raise ContractError("INVALID_TARGET", "candidate_pool must cover exactly the configured allocation sites")
    for site, candidates in pool["sites"].items():
        if not isinstance(candidates, list) or not candidates:
            raise ContractError("EMPTY_SITE", f"{site} has no candidate")
        ids = [c.get("id") for c in candidates if isinstance(c, dict)]
        if len(ids) != len(candidates) or len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
            raise ContractError("SCHEMA_INVALID", f"{site}: candidates need unique ids")
        for c in candidates:
            for key in ("weight_format", "activation_format"):
                if not isinstance(c.get(key), str):
                    raise ContractError("SCHEMA_INVALID", f"{site}/{c['id']}: {key} is required")
            for key in ("size_bytes", "bops"):
                _number(c.get(key), f"{site}/{c['id']}.{key}", nonnegative=True)
    if pool.get("pool_id") != pool_id(pool):
        raise ContractError("SCHEMA_INVALID", "pool_id does not match the pool content")
    return pool


def validate_table(table: dict, pools: dict) -> dict:
    """A table must belong to a registered quantizer and cover every site of at least one pool of it."""
    if not isinstance(table, dict):
        raise ContractError("SCHEMA_INVALID", "cost_table must be an object")
    for key in ("method", "cost_unit", "context_id", "quantizer_id"):
        if not isinstance(table.get(key), str) or not table[key]:
            raise ContractError("SCHEMA_INVALID", f"cost_table.{key} is required")
    if not isinstance(table.get("calibration"), dict) or not isinstance(table.get("costs"), dict):
        raise ContractError("SCHEMA_INVALID", "cost_table needs calibration and costs")
    for site, row in table["costs"].items():
        if not isinstance(row, dict):
            raise ContractError("SCHEMA_INVALID", f"cost_table row {site} must be an object")
        for candidate, value in row.items():
            if value is not None:          # None: the estimator forbids / could not score this option
                _number(value, f"cost {site}/{candidate}")
    for term in table.get("interactions", []):
        if not isinstance(term, dict) or not isinstance(term.get("sites"), list) or len(term["sites"]) != 2 \
                or any(s not in table["costs"] for s in term["sites"]) or not isinstance(term.get("terms"), dict):
            raise ContractError("SCHEMA_INVALID", "interactions need two table sites and their terms")
        for key, value in term["terms"].items():
            _number(value, f"interaction {term['sites']} {key}")
    if not any(p["quantizer_id"] == table["quantizer_id"] and set(p["sites"]) <= set(table["costs"])
               for p in pools.values()):
        raise ContractError("QUANTIZER_MISMATCH", "cost_table matches no registered candidate pool")
    if table.get("table_id") != table_id(table):
        raise ContractError("SCHEMA_INVALID", "table_id does not match the table content")
    return table


SOLVER_OPTIONS = ("beam_width", "min_changed_sites")


def build_problem(pool: dict, table: dict, constraints: dict, *, backend: str, time_limit_seconds: float,
                  exclude_allocations: list[dict] | None = None, options: dict | None = None) -> dict:
    if table["quantizer_id"] != pool["quantizer_id"]:
        raise ContractError("QUANTIZER_MISMATCH", "cost table was computed for another quantizer")
    sites, missing, forced = [], [], []
    for site in sorted(pool["sites"]):
        row = table["costs"].get(site, {})
        candidates = []
        if len(pool["sites"][site]) == 1 and row.get(pool["sites"][site][0]["id"]) is None:
            # one candidate left (e.g. a scoped pool keeps a background's choice): no decision depends on the unknown
            # cost, so it is a constant left out of the objective, listed, never priced as zero for a choice
            forced.append(site)
            sites.append({"id": site, "candidates": [{**pool["sites"][site][0], "cost": 0.0, "cost_unknown": True}]})
            continue
        for candidate in pool["sites"][site]:
            cost = row.get(candidate["id"])
            if cost is None:
                missing.append(f"{site}/{candidate['id']}")
                continue
            candidates.append({**candidate, "cost": cost})
        sites.append({"id": site, "candidates": candidates})
    if missing:
        raise ContractError("MISSING_COST", f"cost table has no value for {len(missing)} pool candidates, "
                                            f"e.g. {missing[:3]}; request a table for this pool")
    problem = {"backend": backend, "cost_unit": table["cost_unit"], "context_id": table["context_id"],
               "time_limit_seconds": time_limit_seconds, "constraints": dict(constraints), "sites": sites,
               "exclude_allocations": list(exclude_allocations or [])}
    if forced:
        problem["forced_sites_without_cost"] = forced
    if table.get("interactions"):             # measured pairs, restricted to the pool's candidates
        offered = {s["id"]: {c["id"] for c in s["candidates"]} for s in sites}
        problem["interactions"] = [
            {"sites": term["sites"], "terms": {k: v for k, v in sorted(term["terms"].items())
                                               if k.split("|")[0] in offered[term["sites"][0]]
                                               and k.split("|")[1] in offered[term["sites"][1]]}}
            for term in table["interactions"] if all(s in offered for s in term["sites"])]
    for key, value in (options or {}).items():
        if key not in SOLVER_OPTIONS:
            raise ContractError("SCHEMA_INVALID", f"unknown solver option {key}")
        problem[key] = value
    return problem


def summarize_pool(pool: dict) -> dict:
    """Sites grouped by their candidate list: compact enough for every observation."""
    groups: dict[str, list[str]] = {}
    for site in sorted(pool["sites"]):
        groups.setdefault(",".join(c["id"] for c in pool["sites"][site]), []).append(site)
    return {"quantizer_id": pool["quantizer_id"], "parent_pool_id": pool.get("parent_pool_id"),
            "sites_by_candidates": groups}


def summarize_table(table: dict, *, with_costs: bool = True) -> dict:
    def short(value):
        return None if value is None else float(f"{value:.3g}")
    summary = {"method": table["method"], "cost_unit": table["cost_unit"], "quantizer_id": table["quantizer_id"],
               "calibration": table["calibration"]}
    if table.get("background_candidate_id"):
        summary["background_candidate_id"] = table["background_candidate_id"]
    if table.get("route_context"):
        summary["route_context"] = {k: v for k, v in table["route_context"].items() if k != "policy"}
    if table.get("interactions"):
        summary["interaction_pairs"] = [t["sites"] for t in table["interactions"]]
    if with_costs:
        summary["costs"] = {site: {c: short(v) for c, v in row.items()} for site, row in sorted(table["costs"].items())}
        if table.get("interactions"):
            summary["interactions"] = [{"sites": t["sites"], "terms": {k: short(v) for k, v in t["terms"].items()}}
                                       for t in table["interactions"]]
    return summary
