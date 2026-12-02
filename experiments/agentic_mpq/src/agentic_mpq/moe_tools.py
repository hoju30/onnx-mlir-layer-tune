"""Agent tools for a Mixture-of-Experts causal LM (OLMoE-1B-7B first) on the Torch streamed-QDQ backend.

Sites are the expert projections (gate / up / down of every expert of every layer) that the FP32 router used on
the calibration windows; experts with zero calibration coverage are UNKNOWN (not zero-sensitivity): they keep the
historical protected setting (BF16 weights, FP32 activations) outside the search and are counted in the fixed
storage. The router, attention, norms, embedding and LM head stay FP32. A candidate is (weight format, activation
format of the projection's input and output). Formal quality = DYNAMIC_SELF next-token NLL (every candidate routes
with its own hidden states) on article-isolated windows, with a routing audit against the FP32 routes; the
execution artifact is an immutable QDQ manifest verified by loading and running it (TORCH_STREAMED_QDQ: simulated
quantization, no low-bit kernels). Cost tables are tied to their route context (the FP32 calibration routes, or a
candidate's own routes after a refresh). Only tools validated on this family are offered: no SQNR, OS+, AdaRound or
HAWQ adapter exists for MoE yet.
"""
from __future__ import annotations

import json
from pathlib import Path

from .cnn_tools import Worker, _sha, diagnosis_summary
from .common_tools import (FORMAT_BITS, candidate_id, check_run_context, format_order, pool_from_sites, pool_lookup,
                           search_tools, tool_folder)
from .contracts import ContractError, digest
from .problems import table_id
from .runtime import Tool

WORKER = Path(__file__).with_name("moe_worker.py")
CONTEXT_VERSION = "agentic-mpq-moe-context/0.1"
QUANTIZER_SEMANTICS = "agentic-mpq-moe-quantizer/0.1 (DevQuant, corrected activation QDQ)"
WEIGHT_FORMATS = ("int4", "int5", "int6", "int7", "int8", "p6e1", "p8e1")
ACTIVATION_FORMATS = ("int8", "p8e1", "f16")
DEFAULT_WEIGHTS, DEFAULT_ACTIVATIONS = ["int4", "int6", "int8"], ["int8", "p8e1", "f16"]
PROTECTED = {"w": "bf16", "a": "fp32"}
BC_DEFINITION = ("corrected BC: B = sum_c G_c / d_in * ||Q_w(W_c) - W_c||^2 (G_c: summed squared per-window weight-"
                 "gradient rows), C = mean-corrected gradient-weighted activation QDQ error of the projection's input "
                 "and output at the fixed ranges (variance + coherent-bias parts); summed next-token CE gradients over "
                 "the calibration windows, expert routes held fixed (run_olmoe_proxy_refresh.build_table)")
SECONDS_HINT = {"PROPOSE_CANDIDATE": 5, "DIAGNOSE_RISK": 240, "USE_BC": 600, "REFRESH_SENSITIVITY": 600,
                "CONDITIONAL_EVAL": 300, "REQUEST_COMPILE": 180, "FULL_EVAL": 400, "SELECT_CANDIDATE_POOL": 5,
                "SELECT_SEARCH_SCOPE": 5, "SELECT_INTERACTION_SCOPE": 5, "SOLVE_MILP": 600,
                "RUN_SEARCH_BACKEND": 600, "PROPOSE_VALIDATION_CANDIDATES": 1200}


class MoEWorker(Worker):
    """The worker protocol of cnn_tools.Worker with moe_worker.py (CUDA PyTorch interpreter)."""

    def __init__(self, python, mixed_precision_dir, *, model: str = "olmoe", context_dir=None):
        super().__init__(python, mixed_precision_dir, model=model, context_dir=context_dir, script=WORKER)


def _structure(sites, model):
    """A structural graph (no ONNX for this backend): layers, routers, expert SwiGLU blocks and their projections."""
    nodes, patterns = [], {}
    for s in sites:
        nodes.append({"id": f"op:{s['name']}", "kind": "OP", "name": s["name"], "op_type": "Linear",
                      "layer": s["layer"], "expert": s["expert"], "role": s["role"]})
        block = f"block:L{s['layer']:02d}:E{s['expert']:02d}"
        patterns.setdefault(block, {"id": block, "pattern_type": "SWIGLU_EXPERT", "match_status": "STRUCTURAL",
                                    "router": s["router"], "member_op_ids": []})["member_op_ids"].append(f"op:{s['name']}")
    for l in range(model["num_hidden_layers"]):
        nodes.append({"id": f"op:L{l}.router", "kind": "OP", "name": f"L{l}.router", "op_type": "Router",
                      "layer": l, "top_k": model["num_experts_per_tok"], "normalized_top_k": model["norm_topk_prob"]})
    return {"graph_version": "moe-structure/0.1", "model_family": "moe_transformer",
            "quantization_sites": [{"id": s["site_id"]} for s in sites if s["searched"]], "nodes": nodes,
            "pattern_report": {"patterns": list(patterns.values())}}


def prepare_moe_context(output, worker: MoEWorker, data_worker: MoEWorker, *, model_dir, tokenizer_dir,
                        model_name: str, tiny: bool = False,
                        calibration_tokens=None, calibration_source=None, calibration_source_id=None,
                        calibration_articles: int = 10, reference_ranges=None, reference_table=None,
                        validation_articles: int, test_articles: int, split_seed: int, sequence_length: int = 128,
                        vocab_size: int | None = None, knee: dict | None = None, timeout: float = 7200) -> dict:
    out = Path(output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ContractError("RUN_EXISTS", "Context directory must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    common = {"context_dir": str(out), "tokenizer_dir": str(Path(tokenizer_dir).resolve()),
              "sequence_length": sequence_length, "vocab_size": vocab_size}
    # windows first, on the CPU interpreter (WikiText-103 parquet), then the model passes on the GPU one
    drawn = data_worker.call("draw_articles", out / "draw_articles", {
        **common, "calibration_tokens": str(Path(calibration_tokens).resolve()) if calibration_tokens else None,
        "calibration_source": calibration_source, "calibration_source_id": calibration_source_id,
        "calibration_articles": calibration_articles, "validation_articles": validation_articles,
        "test_articles": test_articles, "split_seed": split_seed}, timeout)
    response = worker.call("prepare_moe_context", out / "prepare", {
        **common, "tiny": tiny,
        "model": {"key": model_name, "model_dir": str(Path(model_dir).resolve()) if model_dir else None,
                  "source_kind": "checkpoint", "dtype": "bfloat16 checkpoint, float32 compute",
                  "execution_backend": "TORCH_STREAMED_QDQ", "quantizer_semantics": QUANTIZER_SEMANTICS},
        "reference_ranges": str(reference_ranges) if reference_ranges else None,
        "reference_table": str(reference_table) if reference_table else None,
        "default_weight_formats": DEFAULT_WEIGHTS, "default_activation_formats": DEFAULT_ACTIVATIONS,
        **{f"knee_{k}": v for k, v in (knee or {}).items()}}, timeout)
    model = response["model"]
    (out / "graph.json").write_text(json.dumps(_structure(response["sites"], model), sort_keys=True) + "\n")
    names = ["graph.json", "ranges.json"] + [f"{s}_{k}" for s in ("calibration", "validation", "test")
                                             for k in ("tokens.npy", "routes_fp32.npz")]
    files = {name: {"path": name, "sha256": _sha(out / name)} for name in names}
    datasets = {}
    for split, content in drawn["datasets"].items():
        ids = content["sample_ids"]
        datasets[split] = {"id": f"{model_name}:{split}:" + digest(ids)[:12], "size": len(ids), **content}
    points = {k: v for k, v in response["resource_points"].items() if not k.startswith("_")}
    fp32 = response["fp32_reference"]
    (out / "fp32_reference.json").write_text(json.dumps({"hidden_from_agents": True, **fp32}, indent=1) + "\n")
    context = {"schema_version": CONTEXT_VERSION, "model_family": "moe_transformer", "model": model,
               "split_seed": split_seed, "sites": response["sites"], "coverage": response["coverage"],
               "datasets": datasets, "resource_points": points, "resource_rule": response["resource_points"]["_rule"],
               "resource_info": response["resource_points"]["_info"], "R_min": response["resource_points"]["_R_min"],
               "int8_reference": response["resource_points"]["_int8_reference"],
               "ranges_source": response["ranges_source"], "fixed_outside_scope": response["fixed_outside_scope"],
               "route_reference": {"calibration_routes_sha256": fp32["calibration"]["routes_sha256"],
                                   "validation_routes_sha256": fp32["validation"]["routes_sha256"],
                                   "mode": "FP32 model, own router (top-k, weights not renormalized)"},
               "reference_table": str(reference_table) if reference_table else None,
               "article_pool": drawn["article_pool"], "segments_registry": drawn["segments_registry"],
               "files": files, "weight_formats_offered": list(WEIGHT_FORMATS),
               "activation_formats_offered": list(ACTIVATION_FORMATS), "default_weight_formats": DEFAULT_WEIGHTS,
               "default_activation_formats": DEFAULT_ACTIVATIONS,
               "notes": ["validation and test: the first sequence_length tokens of distinct WikiText-103 train articles "
                         "never used by earlier rounds (content-hash scan), registered for later scans",
                         "UNKNOWN-coverage experts keep BF16 weights / FP32 activations outside the search"]}
    (out / "context.json").write_text(json.dumps(context, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return context


class MoEContext:
    def __init__(self, path, *, verify_files: bool = True):
        self.root = Path(path).resolve()
        self.data = json.loads((self.root / "context.json").read_text())
        if self.data.get("schema_version") != CONTEXT_VERSION:
            raise ContractError("CONFIG_INVALID", "not an MoE context")
        if verify_files:
            for entry in self.data["files"].values():
                if _sha(self.root / entry["path"]) != entry["sha256"]:
                    raise ContractError("STALE_ARTIFACT", f"context file changed: {entry['path']}")
        self.all_sites = {s["site_id"]: s for s in self.data["sites"]}
        self.sites = {k: s for k, s in self.all_sites.items() if s["searched"]}
        self.graph = json.loads((self.root / "graph.json").read_text())

    @property
    def model(self):
        return self.data["model"]["key"]

    @property
    def allocation_sites(self):
        return [s["site_id"] for s in self.data["sites"] if s["searched"]]

    @property
    def route_reference(self):
        return self.data["route_reference"]["calibration_routes_sha256"]

    def dataset(self, split):
        return self.data["datasets"][split]

    def constraints(self, point):
        caps = self.data["resource_points"][point]
        return {"max_size_bytes": caps["max_weight_bytes"], "max_bops": caps["max_bops"]}

    def experiment_config(self, *, point: str, metric: str = "nll", min_improvement: float = 0.0,
                          budgets: dict | None = None, variant: str = "FOUR_AGENT") -> dict:
        if metric != "nll":
            raise ContractError("CONFIG_INVALID", "MoE experiments select by DYNAMIC_SELF validation NLL")
        m, fixed = self.data["model"], self.data["fixed_outside_scope"]
        seq = m["sequence_length"]
        return {
            "execution_mode": "REAL", "variant": variant, "metric": "nll", "metric_direction": "min",
            "min_improvement": min_improvement, "execution_backend": "TORCH_STREAMED_QDQ",
            "route_reference": self.route_reference, "quality_route_mode": "DYNAMIC_SELF",
            "constraints": self.constraints(point), "resource_point": point, "allocation_sites": self.allocation_sites,
            "experiment_context": {
                "model_family": "moe_transformer", "model": self.model, "task": "causal language modelling",
                "metric_definition": "nll: total next-token cross-entropy / valid targets on the validation windows, "
                                     "every candidate routing with its own hidden states (DYNAMIC_SELF); lower is "
                                     "better; ppl = exp(nll)",
                "architecture": f"{m['num_hidden_layers']} layers x {m['num_experts']} experts, top-"
                                f"{m['num_experts_per_tok']} routing (weights not renormalized), SwiGLU experts",
                "data": f"windows of {seq} tokens ({seq - 1} targets); validation and test from distinct WikiText-103 "
                        f"articles; calibration: {self.dataset('calibration').get('source', 'WikiText-103 articles')}",
                "sites": f"{len(self.sites)} expert projections with calibration coverage; {fixed['unknown_sites']} "
                         f"UNKNOWN-coverage projections fixed at BF16 weights / FP32 activations "
                         f"({fixed['unknown_weight_bytes']:.0f} fixed bytes, outside the caps); router, attention, "
                         f"norms, embedding, LM head FP32",
                "resources": "weight bytes of the searched projections; BOPs proxy = elements x calibration routed "
                             "rows x weight bits x activation bits (FULL_EVAL also reports the actual dispatch)",
                "route_reference": "cost tables are tied to their route context: the FP32 calibration routes or, "
                                   "after REFRESH_SENSITIVITY, a candidate's own routes"},
            "budgets": budgets or {"max_agent_steps": 40, "max_local_steps": 8, "max_walltime_seconds": 10800,
                                   "resources": {"tool_calls": 24, "backend_calls": 8, "full_evaluations": 4,
                                                 "llm_micro_usd": 3_000_000, "tool_seconds": 7200}},
            "datasets": {s: {"id": self.dataset(s)["id"], "sample_ids": self.dataset(s)["sample_ids"]}
                         for s in ("calibration", "validation", "test")},
        }


def moe_quantizer(context: MoEContext) -> dict:
    ranges = context.data["files"]["ranges.json"]
    return {"weight": {"scheme": "INT_SIGNED_SYMMETRIC_PER_OUTPUT_CHANNEL", "granularity": "PER_CHANNEL",
                       "rounding": "NEAREST", "rounded_weights": None, "rounding_config": {},
                       "layout": "torch Linear [out, in], output channel axis 0", "posit": "unscaled posit<N,1> LUT"},
            "activation": {"symmetry": "AFFINE", "range_method": "BASELINE_FIXED", "corrected_device_qdq": True,
                           "ranges": {"path": str(context.root / ranges["path"]), "sha256": ranges["sha256"]},
                           "posit": "p8e1: unscaled posit<8,1>", "f16": "IEEE half"},
            "unknown_coverage": PROTECTED, "route_policy": "DYNAMIC_SELF",
            "model_version": "m0", "semantics": QUANTIZER_SEMANTICS}


def make_moe_pool(context: MoEContext, weight_formats, activation_formats) -> dict:
    sites = {}
    for site_id, site in context.sites.items():
        acts = [a for a in activation_formats if site["has_ranges"] or not a.startswith("int")]
        if not acts:
            raise ContractError("EMPTY_SITE", f"{site_id} has no activation ranges; offer a non-INT activation format")
        sites[site_id] = [{"id": candidate_id(w, a), "weight_format": w, "activation_format": a,
                           "size_bytes": site["elements"] * FORMAT_BITS[w] / 8,
                           "bops": site["macs_proxy"] * FORMAT_BITS[w] * FORMAT_BITS[a]}
                          for w in sorted(weight_formats, key=format_order) for a in sorted(acts, key=format_order)]
    return pool_from_sites(moe_quantizer(context), sites)


def full_config(context: MoEContext, candidate) -> dict:
    """Every expert projection's {w, a}: the candidate's choice for searched sites, PROTECTED for UNKNOWN coverage."""
    by_site = {s["id"]: {c["id"]: c for c in s["candidates"]} for s in candidate["problem"]["sites"]}
    config = {s["name"]: dict(PROTECTED) for s in context.all_sites.values() if not s["searched"]}
    for site, choice in candidate["allocation"].items():
        c = by_site[site][choice]
        config[context.sites[site]["name"]] = {"w": c["weight_format"], "a": c["activation_format"]}
    return config


def moe_tools(context: MoEContext, run_root, worker: MoEWorker, *, metric: str = "nll",
              max_solver_seconds: float = 600, timeouts: dict | None = None,
              disabled_tools: tuple[str, ...] = ()) -> dict[str, Tool]:
    run_root = Path(run_root).resolve()
    cache = {"cache_dir": str(context.root / "cache")}       # posit oracle, weight-error cache (by checkpoint hash)
    limit = {"diagnose": 1800, "bc": 3600, "compile": 1800, "evaluate": 3600, **(timeouts or {})}
    n_cal = context.dataset("calibration")["size"]
    choices = (n_cal,)              # fewer windows leave experts without coverage: their costs would be unknown
    name_to_site = {s["name"]: k for k, s in context.sites.items()}

    def listed(args, key, offered, default):
        value = args.get(key, default)
        if not isinstance(value, list) or not value or len(set(value)) != len(value) or set(value) - set(offered):
            raise ContractError("SCHEMA_INVALID", f"{key} must be a nonempty list of distinct formats from {list(offered)}")
        return value

    def propose_check(proposal, state):
        args = proposal["arguments"]
        listed(args, "weight_formats", WEIGHT_FORMATS, DEFAULT_WEIGHTS)
        listed(args, "activation_formats", ACTIVATION_FORMATS, DEFAULT_ACTIVATIONS)

    def propose(proposal, state):
        args = proposal["arguments"]
        return {"status": "SUCCESS", "candidate_pool": make_moe_pool(
            context, listed(args, "weight_formats", WEIGHT_FORMATS, DEFAULT_WEIGHTS),
            listed(args, "activation_formats", ACTIVATION_FORMATS, DEFAULT_ACTIVATIONS))}

    def diagnose(proposal, state):
        response = worker.call("diagnose", tool_folder(run_root, proposal), dict(cache), limit["diagnose"])
        sites = {name_to_site.get(n, n): row for n, row in response["sites"].items()}
        searched = {k: v for k, v in sites.items() if k in context.sites}
        summary = diagnosis_summary(searched)
        rows = sorted(((k, v["routed_rows"]) for k, v in searched.items()), key=lambda r: r[1])
        summary["lowest_coverage"] = [[k, r] for k, r in rows[:3]]
        summary["unknown_coverage_projections"] = context.data["fixed_outside_scope"]["unknown_sites"]
        return {"status": "SUCCESS", "sites": sites, "definitions": response["definitions"], "summary": summary,
                "wall_seconds": response["wall_seconds"]}

    def samples_check(proposal, state):
        if proposal["arguments"].get("calibration_samples") not in choices:
            raise ContractError("SCHEMA_INVALID", f"calibration_samples must be one of {list(choices)}")
        pool_lookup(state, proposal["arguments"])

    def table_of(pool, response, n, *, method, background=None):
        B, C = response["B"], response["C"]

        def cost(name, c):
            if name not in B:                                # no coverage in this route context: unknown, not zero
                return None
            b, a = B[name].get(c["weight_format"]), C[name].get(c["activation_format"])
            return None if b is None or a is None else b + a
        costs = {s: {c["id"]: cost(context.sites[s]["name"], c) for c in cands} for s, cands in pool["sites"].items()}
        route = response["route_context"]
        calibration = {"dataset_id": context.dataset("calibration")["id"], "subset": "calibration", "samples": n,
                       "selection": "prefix"}
        table = {"method": method, "cost_unit": "bc_corrected_summed_ce_curvature", "quantizer_id": pool["quantizer_id"],
                 "context_id": (f"single-site, rest FP32, FP32 routes fixed; {calibration['dataset_id']}[:{n}]"
                                if background is None else
                                f"single-site, rest quantized as {background}, its own routes fixed; "
                                f"{calibration['dataset_id']}[:{n}]"),
                 "calibration": calibration, "costs": costs, "route_context": route,
                 "definition": BC_DEFINITION if background is None else BC_DEFINITION + "; " + route["policy"]}
        if background is not None:
            table["background_candidate_id"] = background
        table["table_id"] = table_id(table)
        unknown = [name_to_site.get(n, n) for n in response["unknown_coverage"]]
        note = None
        if unknown:
            note = (f"{len(unknown)} projections got no calibration routes in this route context: their costs are "
                    f"unknown (null). To search on this table keep them at one candidate, e.g. SELECT_SEARCH_SCOPE "
                    f"with every other site in targets" + (f" and from_candidate_id {background}" if background else ""))
        return {"status": "SUCCESS", "cost_table": table, "unknown_coverage_sites": unknown, "search_note": note,
                "route_context": route, "checks": response["checks"], "timing": response["timing"],
                **({"reference_check": response["reference_check"]} if "reference_check" in response else {}),
                "wall_seconds": response["wall_seconds"]}

    def bc(proposal, state):
        args = proposal["arguments"]
        pool = pool_lookup(state, args)
        n = args["calibration_samples"]
        payload = {**cache, "calibration_samples": n}
        if context.data.get("reference_table"):           # reproduction of the frozen corrected table, recorded
            payload["reference_table"] = context.data["reference_table"]
        response = worker.call("bc", tool_folder(run_root, proposal), payload, limit["bc"])
        return table_of(pool, response, n, method="BC")

    def compiled(state, cid):
        candidate = state["candidates"].get(cid)
        if candidate is None or not candidate.get("compile_report"):
            raise ContractError("NOT_COMPILED", f"{cid} has no verified execution manifest; REQUEST_COMPILE first")
        return candidate

    def refresh_check(proposal, state):
        samples_check(proposal, state)
        pool = pool_lookup(state, proposal["arguments"])
        candidate = compiled(state, proposal["arguments"].get("background_candidate_id"))
        if candidate.get("quantizer_id") != pool["quantizer_id"]:
            raise ContractError("INVALID_TARGET", "background_candidate_id must be a candidate of the pool's quantizer")

    def refresh(proposal, state):
        args = proposal["arguments"]
        pool = pool_lookup(state, args)
        report = compiled(state, args["background_candidate_id"])["compile_report"]
        response = worker.call("refresh", tool_folder(run_root, proposal), {
            **cache, "calibration_samples": args["calibration_samples"], "manifest": report["manifest"],
            "manifest_sha256": report["manifest_sha256"]}, limit["bc"])
        return table_of(pool, response, args["calibration_samples"], method="BC_REFRESH",
                        background=args["background_candidate_id"])

    def fixed_check(proposal, state):
        compiled(state, proposal["arguments"].get("candidate_id"))

    def fixed_route(proposal, state):
        cid = proposal["arguments"]["candidate_id"]
        candidate = compiled(state, cid)
        report = candidate["compile_report"]
        response = worker.call("fixed_route_eval", tool_folder(run_root, proposal), {
            **cache, "manifest": report["manifest"], "manifest_sha256": report["manifest_sha256"]}, limit["evaluate"])
        dynamic = (candidate.get("quality") or {}).get("value")
        fixed = response["metrics"]["nll"]
        r5 = lambda v: None if v is None else round(float(v), 5)       # noqa: E731  (NLL differences are small)
        summary = {"candidate_id": cid, "route_mode": "FIXED_REFERENCE", "nll_fixed_reference": r5(fixed),
                   "nll_dynamic_self": r5(dynamic), "route_shift_effect": None if dynamic is None else r5(dynamic - fixed)}
        return {"status": "SUCCESS", "summary": summary, "candidate_id": cid, "route_mode": "FIXED_REFERENCE",
                "metrics_fixed_reference": response["metrics"], "standard_errors": response["standard_errors"],
                "routes_sha256": response["routes_sha256"], "dataset_id": context.dataset("validation")["id"],
                "note": "diagnostic: the FP32 model's routes replayed; not a quality and never compared with "
                        "DYNAMIC_SELF qualities as one", "wall_seconds": response["wall_seconds"]}

    def compile_candidate(proposal, state):
        cid = proposal["arguments"]["candidate_id"]
        candidate = state["candidates"][cid]
        pool = state["pools"].get(candidate.get("pool_id"))
        if pool is None:
            raise ContractError("NO_POOL", "The candidate's pool is not registered")
        response = worker.call("compile", tool_folder(run_root, proposal), {
            **cache, "candidate_id": cid, "formats": full_config(context, candidate)}, limit["compile"])
        return {"status": "SUCCESS", "backend": "TORCH_STREAMED_QDQ", "artifact_kind": "qdq_manifest",
                **{k: response[k] for k in ("verified", "manifest", "manifest_sha256", "config_checks", "smoke",
                                            "artifact_note")},
                "quantizer_id": pool["quantizer_id"], "wall_seconds": response["wall_seconds"]}

    def evaluate(proposal, state):
        candidate = state["candidates"][proposal["arguments"]["candidate_id"]]
        report = candidate["compile_report"]
        response = worker.call("evaluate", tool_folder(run_root, proposal), {
            **cache, "split": "validation", "manifest": report["manifest"],
            "manifest_sha256": report["manifest_sha256"]}, limit["evaluate"])
        audit = response["routing_audit"]
        return {"status": "SUCCESS", "value": response["metrics"][metric], "metric": metric,
                "route_mode": response["route_mode"], "dataset_id": context.dataset("validation")["id"],
                "n": response["n"], "targets": response["targets"], "metrics": response["metrics"],
                "standard_errors": response["standard_errors"],
                "routing_audit": {"positions_with_changed_set_mean": audit["positions_with_changed_set_mean"],
                                  "mean_overlap": audit["mean_overlap"],
                                  "worst_layer": max(audit["per_layer"], key=lambda r: r["positions_with_changed_set"])},
                "routing_audit_per_layer": audit["per_layer"], "dispatch": response["dispatch"],
                "wall_seconds": response["wall_seconds"], "per_window": response["per_window"]}

    m = context.data["model"]
    n_val = context.dataset("validation")["size"]
    tools = {
        "PROPOSE_CANDIDATE": Tool(
            propose, {"tool_calls": 1}, "REAL", ("weight_formats", "activation_formats"), precheck=propose_check,
            commit="pool",
            description=(f"Register a candidate pool over the {len(context.sites)} covered expert projections: each "
                         f"may use every weight format of weight_formats (subset of {list(WEIGHT_FORMATS)}, default "
                         f"{DEFAULT_WEIGHTS}; symmetric per-output-channel INT or unscaled posit, nearest) with every "
                         f"activation format of activation_formats (subset of {list(ACTIVATION_FORMATS)}, default "
                         f"{DEFAULT_ACTIVATIONS}; int8 affine at the baseline ranges, p8e1 posit, f16 half) for the "
                         f"projection's input and output. Candidate ids: the weight format, +activation unless int8 "
                         f"(e.g. int4+p8e1). UNKNOWN-coverage experts stay BF16 / FP32 outside the pool.")),
        "DIAGNOSE_RISK": Tool(
            diagnose, {"tool_calls": 1}, "REAL", (), commit="evidence",
            description=("Per expert projection: calibration coverage (routed rows, windows, mean routing weight), "
                         "outlier output channels, relative weight quantization error at int4/6/8, the fixed "
                         "activation ranges. Reads every expert weight once: a few minutes.")),
        "USE_BC": Tool(
            bc, {"tool_calls": 1}, "REAL", ("calibration_samples", "pool_id"), precheck=samples_check,
            commit="cost_table",
            description=(f"Corrected BC cost table for every covered projection and candidate of pool_id (default: "
                         f"active pool) on the calibration windows (calibration_samples: {list(choices)}), in the "
                         f"FP32 working state with the FP32 model's routes fixed. {BC_DEFINITION}. About 2-4 min.")),
        "REFRESH_SENSITIVITY": Tool(
            refresh, {"tool_calls": 1}, "REAL", ("background_candidate_id", "calibration_samples", "pool_id"),
            precheck=refresh_check, commit="cost_table",
            description=("The same BC estimator re-measured in the quantized working state of a compiled candidate "
                         "(background_candidate_id): forward with that candidate's own routes, backward with them "
                         "fixed and straight-through activation QDQ (an approximation, recorded in the table). A "
                         "new table tied to that route context, to re-search near the candidate. Experts that the "
                         "candidate's routes no longer reach get unknown costs (listed in the result): keep them at "
                         "the candidate's choice with SELECT_SEARCH_SCOPE before solving. About 3-5 min.")),
        "CONDITIONAL_EVAL": Tool(
            fixed_route, {"tool_calls": 1}, "REAL", ("candidate_id",), precheck=fixed_check, commit="evidence",
            description=(f"Diagnostic: NLL of a compiled candidate on the {n_val} validation windows with the FP32 "
                         f"model's routes replayed (FIXED_REFERENCE) instead of its own; with its DYNAMIC_SELF quality "
                         f"this separates route-shift damage from the expert computation itself. Evidence, never a "
                         f"quality. About 1-2 min.")),
        "REQUEST_COMPILE": Tool(
            compile_candidate, {"tool_calls": 1}, "REAL", ("candidate_id",),
            description=("Build the candidate's immutable QDQ execution manifest (checkpoint, every expert's formats, "
                         "quantizer, ranges, DYNAMIC_SELF route policy, code hashes) and verify it by loading and "
                         "running one smoke window (TORCH_STREAMED_QDQ; about 1 min).")),
        "FULL_EVAL": Tool(
            evaluate, {"tool_calls": 1, "full_evaluations": 1}, "REAL", ("candidate_id",),
            description=(f"DYNAMIC_SELF next-token NLL of a compiled candidate on the {n_val} selection-validation "
                         f"windows (the objective; also PPL), with the routing audit against the FP32 routes and the "
                         f"actual expert dispatch. About 1-2 min.")),
    }
    tools.update(search_tools(n_sites=len(context.sites), max_solver_seconds=max_solver_seconds))
    for name, tool in tools.items():
        tool.seconds_hint = SECONDS_HINT.get(name, 60)
    del m
    unknown = set(disabled_tools) - set(tools)
    if unknown:
        raise ContractError("CONFIG_INVALID", f"cannot disable unregistered tools {sorted(unknown)}")
    return {name: tool for name, tool in tools.items() if name not in disabled_tools}


def moe_m0_checks(context: MoEContext, worker: MoEWorker, *, windows: int = 2, timeout: float = 3600) -> dict:
    """Before any run: streamed FP32 dynamic forward vs transformers, FIXED_REFERENCE replay vs dynamic (FP32 and a
    quantized configuration), device vs CPU quantizer bitwise. Written next to the context, hidden from agents."""
    target = context.root / "m0_checks.json"
    if target.exists():
        raise ContractError("RUN_EXISTS", f"{target} exists")
    response = worker.call("m0_checks", context.root / "m0_checks_work",
                           {"windows": windows, "cache_dir": str(context.root / "cache")}, timeout)
    report = {"hidden_from_agents": True, "context_sha256": _sha(context.root / "context.json"),
              **{k: v for k, v in response.items() if k not in ("status",)}}
    target.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return report


def moe_evaluate_test(context: MoEContext, run_dir, worker: MoEWorker, *, timeout: float = 7200) -> dict:
    """After a run ends: the incumbent on the held-out test windows (once), DYNAMIC_SELF with its routing audit."""
    run_dir = Path(run_dir).resolve()
    state = json.loads((run_dir / "state.json").read_text())
    if state["status"] == "ACTIVE":
        raise ContractError("RUN_ACTIVE", "The held-out test is evaluated only after the run has ended")
    if state["incumbent"] is None:
        raise ContractError("NO_INCUMBENT", "The run accepted no configuration")
    if (run_dir / "test_report.json").exists():
        raise ContractError("RUN_EXISTS", "test_report.json exists; the test split is evaluated once")
    check_run_context(run_dir, state, context.root, context.dataset("test"))
    candidate = state["candidates"][state["incumbent"]]
    report = candidate["compile_report"]
    response = worker.call("evaluate", run_dir / "test_eval", {
        "cache_dir": str(context.root / "cache"), "split": "test", "manifest": report["manifest"],
        "manifest_sha256": report["manifest_sha256"]}, timeout)
    out = {"run_status": state["status"], "incumbent": state["incumbent"], "allocation": candidate["allocation"],
           "backend": "TORCH_STREAMED_QDQ (QDQ simulation, no low-bit kernels)",
           "resources": {k: candidate["search_report"].get(k) for k in ("size_bytes", "bops")},
           "constraints": state["config"]["constraints"], "dataset_id": context.dataset("test")["id"],
           "route_mode": response["route_mode"], "n": response["n"], "targets": response["targets"],
           "metrics": response["metrics"], "standard_errors": response["standard_errors"],
           "routing_audit": response["routing_audit"], "dispatch": response["dispatch"],
           "validation_quality": {k: candidate["quality"].get(k) for k in ("value", "metrics", "n", "route_mode")},
           "per_window": response["per_window"]}
    (run_dir / "test_report.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    return out


def run_moe(context: MoEContext, output, policy_backend, model: dict, worker: MoEWorker, *, point: str = "knee",
            budgets: dict | None = None, variant: str = "FOUR_AGENT", llm_ledger=None, context_settings=None,
            **tool_options) -> dict:
    from .runtime import Runtime
    from .storage import ArtifactStore
    try:
        import scipy.optimize  # noqa: F401
    except ImportError as error:
        raise ContractError("DEPENDENCY_MISSING", "SOLVE_MILP needs SciPy") from error
    out = Path(output).resolve()
    if (out / "state.json").exists():
        raise ContractError("RUN_EXISTS", "Run already exists; use a new output directory")
    store = ArtifactStore(out)
    graph_ref = store.put(context.graph)
    store.write("context_ref.json", {"context_dir": str(context.root), "context_sha256": _sha(context.root / "context.json"),
                                     "resource_point": point, "metric": "nll"})
    config = context.experiment_config(point=point, budgets=budgets, variant=variant)
    if context_settings is not None:                  # agentic-mpq-context/1 (None: FULL, as before)
        config["context"] = dict(context_settings)
    runtime = Runtime(config, store, moe_tools(context, out, worker, **tool_options), set(context.allocation_sites),
                      model=model, evidence={"graph": graph_ref})
    if llm_ledger is not None:
        llm_ledger.account = runtime
    return runtime.run(policy_backend)
