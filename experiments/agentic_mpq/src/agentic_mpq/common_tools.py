"""Model-independent tools and helpers shared by every model family (CNN, dense Transformer, MoE).

Candidate pools are lists of candidates per site with exact resource contributions; the search tools
here only read pools, cost tables and candidates committed by the Runtime, so they work unchanged for
any family whose adapter registers pools and tables. Model-specific work (estimators, compilation,
evaluation, transformations) stays in the family's adapter.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re

from .contracts import ContractError, digest
# FORMAT_BITS: bits per value for resources (BOPs, weight bytes): INT, every native posit p<N>e<ES>, f16 / bf16, fp32
from .formats import FORMAT_BITS, NATIVE_POSIT_FORMATS as POSIT_FORMATS, format_order  # noqa: F401
from .problems import build_problem, pool_id, table_id
from .runtime import Tool
from .tools import solve_allocation

SEARCH_BACKENDS = ("MILP_HIGHS", "LP_RELAXATION_REPAIR", "PARETO_BEAM")


def candidate_id(weight_format, activation_format="int8"):
    """Candidate ids: the weight format for INT8 activations (the CNN baselines' setting), else weight+activation."""
    return weight_format if activation_format == "int8" else f"{weight_format}+{activation_format}"


def tool_folder(run_root: Path, proposal: dict) -> Path:
    return Path(run_root) / "tool_runs" / re.sub(r"[^A-Za-z0-9_.-]", "_", proposal["action_id"])


def pool_from_sites(quantizer: dict, sites: dict, parent_pool_id: str | None = None) -> dict:
    pool = {"quantizer": quantizer, "quantizer_id": "q:" + digest(quantizer)[:16], "sites": sites,
            "parent_pool_id": parent_pool_id}
    pool["pool_id"] = pool_id(pool)
    return pool


def pool_lookup(state, args, key="pool_id"):
    """The pool named in args (default: the active pool), of the current model version."""
    pid = args.get(key, state["active_pool"])
    if pid not in state["pools"]:
        raise ContractError("NO_POOL", "No such candidate pool; the Quantization Policy registers one first")
    pool = state["pools"][pid]
    if pool["quantizer"].get("model_version", "m0") != state["versions"]["model"]:
        raise ContractError("STALE_ARTIFACT", "The pool belongs to another model version")
    return pool


def _file_sha(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check_run_context(run_dir, state: dict, context_root, test_dataset: dict) -> None:
    """Before a run's held-out test: the context given must be the one the run used (its context.json digest, as
    the run recorded it) and its test split the run's configured one (id and sample ids)."""
    ref_path = Path(run_dir) / "context_ref.json"
    if not ref_path.exists():
        raise ContractError("CONTEXT_MISMATCH", "The run recorded no context; its held-out test cannot be attributed")
    import json
    ref = json.loads(ref_path.read_text())
    if ref.get("context_sha256") != _file_sha(Path(context_root) / "context.json"):
        raise ContractError("CONTEXT_MISMATCH", f"The run used another context ({ref.get('context_dir')}, digest "
                                                f"{str(ref.get('context_sha256'))[:12]}) than the one given")
    configured = state["config"]["datasets"]["test"]
    if configured.get("id") != test_dataset["id"] or configured.get("sample_ids") != test_dataset["sample_ids"]:
        raise ContractError("DATASET_MISMATCH", "The context's test split is not the run's configured test split")


def _feasible(sites, constraints, message):
    """Early rejection only when a necessary condition fails: the sum of each site's smallest size, or of each site's
    smallest BOPs (independent lower bounds: the smallest-size candidate need not have the smallest BOPs), exceeds
    its cap. Passing both does not prove feasibility; the solver decides that."""
    if (sum(min(x["size_bytes"] for x in c) for c in sites.values()) > constraints["max_size_bytes"] or
            sum(min(x["bops"] for x in c) for c in sites.values()) > constraints["max_bops"]):
        raise ContractError("INFEASIBLE_POOL", message)


def search_tools(*, n_sites: int, max_solver_seconds: float = 60) -> dict[str, Tool]:
    """SELECT_CANDIDATE_POOL, SELECT_SEARCH_SCOPE, SELECT_INTERACTION_SCOPE, SOLVE_MILP, RUN_SEARCH_BACKEND and
    PROPOSE_VALIDATION_CANDIDATES (execution mode REAL)."""

    def restricted(proposal, state):
        args = proposal["arguments"]
        base = pool_lookup(state, args, "base_pool_id")
        remove = args.get("remove")
        if not isinstance(remove, dict) or not remove:
            raise ContractError("SCHEMA_INVALID", "remove must map site ids to candidate ids to drop")
        if set(remove) - set(proposal["targets"]):
            raise ContractError("TARGET_OUT_OF_SCOPE", "remove may only change sites listed in targets")
        sites = copy.deepcopy(base["sites"])
        for site, dropped in remove.items():
            if site not in sites or not isinstance(dropped, list) or not dropped:
                raise ContractError("SCHEMA_INVALID", f"remove[{site}] must list candidate ids of a pool site")
            known = {c["id"] for c in sites[site]}
            if set(dropped) - known:
                raise ContractError("INVALID_TARGET", f"{site} has no candidate {sorted(set(dropped) - known)}")
            sites[site] = [c for c in sites[site] if c["id"] not in dropped]
            if not sites[site]:
                raise ContractError("EMPTY_SITE", f"{site} would have no candidate left")
        _feasible(sites, state["config"]["constraints"], "Even the lightest remaining candidates exceed the hard constraints")
        return pool_from_sites(base["quantizer"], sites, base["pool_id"])

    def scoped(proposal, state):
        """A pool in which the sites outside targets may only keep the choice of from_candidate_id."""
        args = proposal["arguments"]
        base = pool_lookup(state, args, "base_pool_id")
        source = state["candidates"].get(args.get("from_candidate_id"))
        if source is None:
            raise ContractError("INVALID_TARGET", "from_candidate_id must name an existing candidate")
        free = set(proposal["targets"])
        if not free or free - set(base["sites"]):
            raise ContractError("SCHEMA_INVALID", "targets must list the sites that stay free")
        sites = copy.deepcopy(base["sites"])
        for site in set(sites) - free:
            keep = [c for c in sites[site] if c["id"] == source["allocation"][site]]
            if not keep:
                raise ContractError("INVALID_TARGET", f"{site}: the candidate's choice is not in the base pool")
            sites[site] = keep
        _feasible(sites, state["config"]["constraints"], "With these sites fixed no allocation meets the hard constraints")
        return pool_from_sites(base["quantizer"], sites, base["pool_id"])

    def interaction_scope(proposal, state):
        args = proposal["arguments"]
        table = state["cost_tables"].get(args.get("cost_table_id"))
        if table is None or not table.get("interactions"):
            raise ContractError("NO_COST_TABLE", "cost_table_id must name a table with measured interactions")
        keep = args.get("keep_pairs")
        if not isinstance(keep, list) or any(not isinstance(p, list) or len(p) != 2 for p in keep):
            raise ContractError("SCHEMA_INVALID", "keep_pairs must list site pairs ([] keeps none: additive)")
        measured = {tuple(t["sites"]): t for t in table["interactions"]}
        wanted = {tuple(sorted(p)) for p in keep}
        if wanted - set(measured):
            raise ContractError("INVALID_TARGET", f"pairs without measured terms: {sorted(wanted - set(measured))}")
        scoped_table = {k: copy.deepcopy(v) for k, v in table.items() if k not in ("table_id", "interactions")}
        if wanted:
            scoped_table["interactions"] = [measured[p] for p in sorted(wanted)]
        scoped_table["context_id"] = table["context_id"].split("; interactions")[0] + (
            "; interactions: the pair jointly, rest FP32" if wanted else "")
        scoped_table["table_id"] = table_id(scoped_table)
        return {"status": "SUCCESS", "cost_table": scoped_table, "kept_pairs": sorted(map(list, wanted))}

    def problem_for(proposal, state, backend="MILP_HIGHS", options=None):
        args = proposal["arguments"]
        table = state["cost_tables"].get(args.get("cost_table_id"))
        if table is None:
            raise ContractError("NO_COST_TABLE", "cost_table_id must name a registered cost table")
        pool = pool_lookup(state, args)
        seconds = args.get("time_limit_seconds", max_solver_seconds)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= max_solver_seconds:
            raise ContractError("SCHEMA_INVALID", f"time_limit_seconds must be in (0, {max_solver_seconds}]")
        excluded = args.get("exclude_candidate_ids", [])
        if not isinstance(excluded, list) or any(c not in state["candidates"] for c in excluded):
            raise ContractError("INVALID_TARGET", "exclude_candidate_ids must list existing candidates")
        problem = build_problem(pool, table, state["config"]["constraints"], backend=backend,
                                time_limit_seconds=seconds,
                                exclude_allocations=[state["candidates"][c]["allocation"] for c in excluded
                                                     if state["candidates"][c].get("quantizer_id") == pool["quantizer_id"]],
                                options=options)
        if problem.get("interactions") and backend != "MILP_HIGHS":
            raise ContractError("SCHEMA_INVALID", "tables with interaction terms need the MILP_HIGHS backend")
        return problem, pool, table

    def backend_of(args):
        backend = args.get("backend", "MILP_HIGHS")
        if backend not in SEARCH_BACKENDS:
            raise ContractError("SCHEMA_INVALID", f"backend must be one of {SEARCH_BACKENDS}")
        options = {}
        if "beam_width" in args:
            if backend != "PARETO_BEAM" or isinstance(args["beam_width"], bool) or \
                    not isinstance(args["beam_width"], int) or not 1 <= args["beam_width"] <= 512:
                raise ContractError("SCHEMA_INVALID", "beam_width (PARETO_BEAM only) must be an integer in 1..512")
            options["beam_width"] = args["beam_width"]
        elif backend == "PARETO_BEAM":
            options["beam_width"] = 64
        return backend, options

    def solved(problem, pool, table, backend):
        result = solve_allocation(problem)
        if result["status"] not in ("OPTIMAL", "FEASIBLE"):
            raise ContractError("NO_FEASIBLE_ALLOCATION", f"{backend} status {result['status']}: {result.get('message')}")
        return {**result, "problem": problem, "pool_id": pool["pool_id"], "cost_table_id": table["table_id"]}

    def solve(proposal, state):
        problem, pool, table = problem_for(proposal, state)
        return solved(problem, pool, table, "MILP")

    def run_backend(proposal, state):
        backend, options = backend_of(proposal["arguments"])
        problem, pool, table = problem_for(proposal, state, backend, options)
        return solved(problem, pool, table, backend)

    def proposals_of(args):
        k, d = args.get("k", 3), args.get("min_changed_sites", 1)
        for name, value, top in (("k", k, 5), ("min_changed_sites", d, n_sites)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= top:
                raise ContractError("SCHEMA_INVALID", f"{name} must be an integer in 1..{top}")
        return k, d

    def propose_validation(proposal, state):
        """k allocations, each the best one differing from every allocation before it (and from the excluded
        candidates) in at least min_changed_sites sites: a diverse shortlist for validation."""
        k, d = proposals_of(proposal["arguments"])
        problem, pool, table = problem_for(proposal, state)
        solutions, found = [], []
        for _ in range(k):
            trial = {**problem, "exclude_allocations": problem["exclude_allocations"] + found, "min_changed_sites": d}
            result = solve_allocation(trial)
            if result["status"] not in ("OPTIMAL", "FEASIBLE"):
                break
            solutions.append({k2: result[k2] for k2 in ("allocation", "objective", "status", "size_bytes", "bops")})
            found.append(result["allocation"])
        if not solutions:
            raise ContractError("NO_FEASIBLE_ALLOCATION", "No allocation satisfies the constraints and exclusions")
        return {"status": "SUCCESS", "problem": problem, "solutions": solutions, "requested": k,
                "min_changed_sites": d, "pool_id": pool["pool_id"], "cost_table_id": table["table_id"]}

    return {
        "SELECT_CANDIDATE_POOL": Tool(
            lambda p, s: {"status": "SUCCESS", "candidate_pool": restricted(p, s)}, {"tool_calls": 1}, "REAL",
            ("base_pool_id", "remove"), precheck=lambda p, s: restricted(p, s) and None, commit="pool",
            description=("Derive a smaller pool from base_pool_id (default: the active pool): remove maps site ids "
                         "(each must be in targets) to candidate ids they may no longer use. Rejected if a site "
                         "would have no candidate or the lightest remaining choices break the hard constraints. "
                         "Cost tables of the base pool stay valid for the new pool (same quantizer).")),
        "SELECT_SEARCH_SCOPE": Tool(
            lambda p, s: {"status": "SUCCESS", "candidate_pool": scoped(p, s)}, {"tool_calls": 1}, "REAL",
            ("base_pool_id", "from_candidate_id"), precheck=lambda p, s: scoped(p, s) and None, commit="pool",
            description=("Local search scope: a new pool from base_pool_id (default: the active pool) in which only the "
                         "sites in targets stay free and every other site keeps the choice of from_candidate_id. The "
                         "hard constraints still apply to the whole model. Cost tables of the base pool stay valid.")),
        "SELECT_INTERACTION_SCOPE": Tool(
            interaction_scope, {"tool_calls": 1}, "REAL", ("cost_table_id", "keep_pairs"),
            precheck=lambda p, s: interaction_scope(p, s) and None, commit="cost_table",
            description=("Choose which measured interaction terms a search uses: a new table from cost_table_id that "
                         "keeps only keep_pairs (site pairs; [] gives the additive table). Solve with the new "
                         "table_id; only MILP_HIGHS handles interactions.")),
        "SOLVE_MILP": Tool(
            solve, {"tool_calls": 1, "backend_calls": 1}, "REAL",
            ("cost_table_id", "pool_id", "exclude_candidate_ids", "time_limit_seconds"),
            precheck=lambda p, s: problem_for(p, s) and None,
            description=(f"Exact HiGHS MILP: minimize the summed costs of cost_table_id over pool_id (default: active "
                         f"pool; the table must be for the pool's quantizer) under the global hard constraints. "
                         f"exclude_candidate_ids forbids allocations of existing candidates (next-best alternative). "
                         f"time_limit_seconds <= {max_solver_seconds}. The solution becomes a candidate.")),
        "RUN_SEARCH_BACKEND": Tool(
            run_backend, {"tool_calls": 1, "backend_calls": 1}, "REAL",
            ("backend", "beam_width", "cost_table_id", "pool_id", "exclude_candidate_ids", "time_limit_seconds"),
            precheck=lambda p, s: (backend_of(p["arguments"]), problem_for(p, s, *backend_of(p["arguments"]))) and None,
            description=("Like SOLVE_MILP with a chosen backend: MILP_HIGHS (exact), LP_RELAXATION_REPAIR (LP lower "
                         "bound, rounding, greedy repair / improvement; reports the bound and gap; much faster on "
                         "thousands of sites) or PARETO_BEAM (non-dominated beam search over (cost, size, BOPs), "
                         "beam_width <= 512, default 64). The heuristics return a feasible allocation without an "
                         "optimality guarantee.")),
        "PROPOSE_VALIDATION_CANDIDATES": Tool(
            propose_validation, {"tool_calls": 1, "backend_calls": 5}, "REAL",
            ("k", "min_changed_sites", "cost_table_id", "pool_id", "exclude_candidate_ids", "time_limit_seconds"),
            precheck=lambda p, s: (proposals_of(p["arguments"]), problem_for(p, s)) and None,
            cost_fn=lambda p: {"tool_calls": 1, "backend_calls": p["arguments"].get("k", 3)},
            min_cost={"tool_calls": 1, "backend_calls": 1},
            description=("A diverse shortlist for validation: k (<= 5, default 3) exact MILP allocations, each the best "
                         "one that differs from all earlier ones and from exclude_candidate_ids in at least "
                         "min_changed_sites sites (default 1). Every allocation becomes a candidate. Costs k backend "
                         "calls.")),
    }


PROFILES = ("0.42", "0.41", "0.40", "0.39", "0.36")
FAMILY_SETTINGS = ("weight_format_family", "activation_format_family")


def apply_prompt_profile(config: dict, profile: str | None, *, lm: bool = False) -> dict:
    """config prompt_profile: "0.36" reproduces the frozen 0.36 experiment config, an ablation of what 0.37-0.39 added
    (number_formats.posit_vs_int, the start diagnosis with activation statistics, run_facts format families,
    preview_review; for the LM tools also the start diagnosis itself). "0.39": the 0.39 config (the CNN tools build
    it without 0.40's pool_base; the LM tools' config is the same in both). "0.40": the CNN tools build it without
    0.41's activation_range_overrides. "0.41": the CNN tools build it without 0.42's preview_candidates and
    incumbent_base. None or "0.42": the current config."""
    import copy
    if profile in (None, "0.42"):
        return config
    if profile not in PROFILES:
        raise ContractError("CONFIG_INVALID", f"prompt_profile must be one of {list(PROFILES)}")
    config = copy.deepcopy(config)
    if profile in ("0.41", "0.40"):
        config["prompt_profile"] = profile
        return config
    config.pop("pool_base", None)
    if profile == "0.39":
        config["prompt_profile"] = profile
        return config
    for key in ("auto_diagnose_arguments", "preview_review") + (("auto_diagnose_before_quantizer",) if lm else ()):
        config.pop(key, None)
    config.get("number_formats", {}).pop("posit_vs_int", None)
    for key in FAMILY_SETTINGS:
        config.get("run_facts", {}).get("quantizer_settings", {}).pop(key, None)
        (config.get("preview_reference") or {}).get("settings", {}).pop(key, None)
    config["prompt_profile"] = profile
    return config

