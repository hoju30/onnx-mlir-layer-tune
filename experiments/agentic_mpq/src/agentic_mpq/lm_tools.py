"""Agent tools for a dense causal-LM Transformer (Qwen3-0.6B first) on the onnx-mlir native pipeline.

Sites are the weight MatMuls of every layer (q/k/v/o, gate/up/down: 196 for Qwen3-0.6B); embedding,
tied LM head, norms and activation x activation MatMuls stay FP32 outside the search (not counted in
the resources). A candidate is (weight format, activation format of the projection's input and
output). Quality is next-token NLL = total CE / valid targets on article-isolated windows (PPL =
exp(NLL), never a mean of window PPLs). Only tools validated on this family are offered: candidate
pools, diagnosis, the native B + C estimator, the shared search tools, native compile and
validation; with the GPU worker also SQNR, HAWQ, OS+ and AdaRound. Seeded stochastic weight rounding runs
on the CPU worker.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

from .cnn_tools import Worker, _sha, diagnosis_summary
from .common_tools import (FORMAT_BITS, candidate_id, check_run_context, format_order, pool_from_sites, pool_lookup,
                           search_tools, tool_folder)
from .contracts import ContractError, digest
from .formats import (INT_FORMATS, NAMING_NOTE, NATIVE_POSIT_FORMATS, POSIT_LUT_MAX_BITS, POSIT_MECHANISM,
                      TORCH_POSIT_MAX_BITS, format_list_error, grid_text, is_posit, posit_spec)
from .problems import build_problem, table_id
from .runtime import Tool
from .tools import solve_allocation

WORKER = Path(__file__).with_name("lm_worker.py")
CONTEXT_VERSION = "agentic-mpq-lm-context/0.1"
# the CNN tools' grid (INT and every native posit p<N>e<ES>, formats.py) plus f16 activations for the Transformer
INT_WEIGHT_FORMATS = INT_FORMATS
WEIGHT_FORMATS = INT_FORMATS + NATIVE_POSIT_FORMATS
INT_ACTIVATION_FORMATS = INT_FORMATS                 # affine per-tensor on the fixed ranges, the same bits as the weights
ACTIVATION_FORMATS = INT_ACTIVATION_FORMATS + NATIVE_POSIT_FORMATS + ("f16",)
DEFAULT_WEIGHTS, DEFAULT_ACTIVATIONS = ["int4", "int6", "int8"], ["int8", "p8e1", "f16"]
# which estimators price which family (run_facts number_formats: those of the experiment's tools). USE_SQNR replays
# posit through torch tables of at most TORCH_POSIT_MAX_BITS bits; USE_HAWQ and ADAROUND take INT weights only.
LM_SCORING = {"int_weights": ["USE_BC", "USE_SQNR", "USE_HAWQ", "PREVIEW_POOL"],
              "posit_weights": ["USE_BC", f"USE_SQNR / PREVIEW_POOL (posit of at most {TORCH_POSIT_MAX_BITS} bits)"],
              "int_activations": ["USE_BC", "USE_SQNR", "PREVIEW_POOL"],
              "posit_activations": ["USE_BC", f"USE_SQNR / PREVIEW_POOL (posit of at most {TORCH_POSIT_MAX_BITS} bits)"],
              "f16_activations": ["USE_BC", "USE_SQNR", "PREVIEW_POOL"]}


CAP_FIELDS = {"max_size_bytes": "size_bytes", "max_bops": "bops"}     # hard cap -> candidate resource field


def lm_run_facts_spec() -> dict:
    """run_facts for the Coordinator: the paths to a new validated candidate (agent steps: each delegation about three,
    compile one, ACCEPT one; a new pool also needs its USE_BC table, charged by its windows) and how a pool's quantizer
    settings are read (Runtime.run_facts)."""
    tail = ["SOLVE_MILP", "REQUEST_COMPILE", "FULL_EVAL"]
    return {
        "paths": {
            "new_pool_via_PROPOSE_CANDIDATE": {
                "tools": ["PROPOSE_CANDIDATE", "USE_BC"] + tail, "optional_tools": ["PREVIEW_POOL"], "steps": 14,
                "kind": "new_quantizer",
                "note": f"TUNE_QUANTIZER (nearest weight rounding; any weight and activation formats; a calibrated "
                        f"activation range method holds {RANGE_SECONDS} tool_seconds), REQUEST_ESTIMATE (USE_BC: "
                        f"charged by its windows; little when this run already priced the pool's formats at those "
                        f"windows with the same activation ranges and symmetry), RUN_SEARCH, compile, FULL_EVAL, ACCEPT"},
            "new_pool_via_QUANTIZE_CANDIDATE": {
                "tools": ["QUANTIZE_CANDIDATE", "USE_BC"] + tail, "optional_tools": ["PREVIEW_POOL"], "steps": 14,
                "kind": "new_quantizer",
                "note": f"the same with STOCHASTIC or ADAROUND weight rounding (INT weights): STOCHASTIC holds "
                        f"{STOCHASTIC_SECONDS} tool_seconds; ADAROUND (GPU) holds {ADAROUND_SECONDS_PER_FORMAT} "
                        f"per INT weight format of at most {ADAROUND_MAX_BITS} bits; needs counts a call with all of "
                        f"them ({', '.join(ADAROUND_FORMATS)})"},
            "another_allocation_from_an_existing_pool": {
                "tools": tail, "steps": 8, "kind": "allocation",
                "note": "RUN_SEARCH on a pool that has a cost table, compile, FULL_EVAL, ACCEPT"},
        },
        "quantizer_settings": {
            "weight_rounding": {"path": ["weight", "rounding"], "default": "NEAREST",
                                "values": ["NEAREST", "STOCHASTIC", "ADAROUND"],
                                "requires_tool": {"STOCHASTIC": "QUANTIZE_CANDIDATE", "ADAROUND": "QUANTIZE_CANDIDATE"}},
            "weight_granularity": {"path": ["weight", "granularity"], "default": "PER_CHANNEL",
                                   "values": list(GRANULARITIES)},
            "weight_rounding_scope": {"path": ["weight", "rounding_scope"], "default": "ALL", "values": list(SCOPES),
                                      "requires_tool": {"GROUPS": "QUANTIZE_CANDIDATE"}},
            "activation_symmetry": {"path": ["activation", "symmetry"], "default": "AFFINE", "values": list(SYMMETRIES)},
            "activation_range_method": {"path": ["activation", "range_method"], "default": "BASELINE_FIXED",
                                        "values": list(RANGE_METHODS)},
            "activation_range_scope": {"path": ["activation", "range_scope"], "default": "ALL", "values": list(SCOPES)},
            # 0.38: the number-format families a pool offers (weight_formats / activation_formats name the formats)
            "weight_format_family": {"option_family": "weight_format", "default": ["INT"], "values": ["INT", "POSIT"]},
            "activation_format_family": {"option_family": "activation_format", "default": ["FLOAT16", "INT", "POSIT"],
                                         "values": ["INT", "POSIT", "FLOAT16"]},
            "model_transform": {"model_transform": True, "default": "NONE", "values": ["NONE", "OS_PLUS_SCALE_ONLY"],
                                "requires_tool": {"OS_PLUS_SCALE_ONLY": "OS_PLUS"}},
            "weight_formats": {"option_field": "weight_format"},
            "activation_formats": {"option_field": "activation_format"},
        },
    }


def paired_window_differences(per_window, dataset_id, candidates, *, exclude=None) -> dict:
    """This candidate minus each other measured candidate on the same validation windows: the difference of the NLL
    (total cross-entropy / total targets) and its standard error window by window (ratio estimator), much smaller
    than either measurement's. {} when the per-window data cannot be read."""
    import numpy as np
    try:
        z = np.load(per_window)
        ce, count = z["ce"].astype(np.float64), z["count"].astype(np.float64)
    except Exception:                           # a result without per-window data: nothing to pair
        return {}
    total = count.sum()
    out = {}
    for cid, other in candidates.items():
        quality = other.get("quality") or {}
        if cid == exclude or quality.get("dataset_id") != dataset_id or not quality.get("per_window"):
            continue
        try:
            z = np.load(quality["per_window"])
            ce2, count2 = z["ce"].astype(np.float64), z["count"].astype(np.float64)
        except Exception:
            continue
        if ce2.shape != ce.shape or not np.array_equal(count, count2) or total <= 0:
            continue
        diff = (ce.sum() - ce2.sum()) / total
        k = len(count)
        se = float(np.sqrt(k / (k - 1) * np.sum((count / total * ((ce - ce2) / count - diff)) ** 2))) if k > 1 else 0.0
        out[cid] = {"diff": float(diff), "se": se}
    return out


def lm_number_formats_spec() -> dict:
    """The formats this model and backend execute and which estimators score each family (Runtime.number_formats)."""
    return {
        "note": ("Weight and activation formats of this model on the native onnx-mlir backend. posit p<N>e<ES> is "
                 "unscaled posit<N,ES> (N bits, ES exponent bits, nearest): the same N with another ES is another "
                 "format with other values and costs the same bits, so each is its own candidate. Formats listed "
                 "under tried were in a pool; scored_by names the cost tables that priced them."),
        "weights": {"int": list(INT_FORMATS), "posit": grid_text(NATIVE_POSIT_FORMATS)},
        "activations": {"int": list(INT_ACTIVATION_FORMATS), "posit": grid_text(NATIVE_POSIT_FORMATS),
                        "half": ["f16"]},
        "naming": NAMING_NOTE,
        "posit_vs_int": POSIT_MECHANISM,
        "scoring": LM_SCORING,
        "posit_execution": (f"weights: Universal's rounding folded at compile time (a table up to "
                            f"{POSIT_LUT_MAX_BITS} bits, direct conversion above); activations: an inlined table up to "
                            f"{POSIT_LUT_MAX_BITS} bits, the posit runtime above"),
        "weight_formats": list(WEIGHT_FORMATS), "activation_formats": list(ACTIVATION_FORMATS)}
BC_DEFINITION = ("native B + C: B = sum over output channels of mean(g^2) ||dW_c||^2 of the projection's weight at the "
                 "candidate's weight format (dW of the pool's weight quantizer: granularity and rounding), C = gradient-weighted activation quantization error of its input and "
                 "output at the candidate's activation format (the pool's fixed ranges, also for a shorter "
                 "calibration prefix), every other projection FP32; summed "
                 "next-token CE gradients over the calibration windows (run_native_bc_pipeline.native_tables)")
SQNR_DEFINITION = ("SQNR (sqnr_tables.py's criterion) by PyTorch replay on the GPU: the site alone quantized at the "
                   "candidate (weight, and its input / output activations with the pool's activation quantizer; the "
                   "pass's arithmetic), every other projection FP32; N = sum over the calibration windows, positions and "
                   "vocabulary of (logit - FP32 logit)^2. Additive across sites by assumption")
HAWQ_DEFINITION = ("HAWQ-style weight cost (as the CNN tool): Tr(H_W) / #params x ||Q_w(W) - W||^2, H the Hessian "
                   "of the mean next-token CE on the calibration windows w.r.t. the projection's weight, Tr by "
                   "Hutchinson's estimator; activations are not priced")
# OS+ groups (lm_worker.OS_GROUPS): consumers of one scaled input and where its 1/s is folded
OS_GROUPS = {"qkv": (("q_proj", "k_proj", "v_proj"), "input_layernorm"),
             "mlp_in": (("gate_proj", "up_proj"), "post_attention_layernorm"),
             "o": (("o_proj",), "v_proj rows (one scale per KV channel, shared by its query heads)"),
             "down": (("down_proj",), "up_proj rows")}
ROLE_GROUP = {r: g for g, (roles, _) in OS_GROUPS.items() for r in roles}
HUTCHINSON_PROBES = (50, 100, 200)
ADAROUND_MAX_BITS = 6
# USE_BC's fixed charge (Tool.nominal_seconds): native BC of a pool's formats at a calibration prefix with no statistics
# yet, measured on Qwen3-0.6B (516 s at 2 windows, 630 s at 4, about 18 min at 10); the native statistics are cached
# in the context and shared by its runs, so the charge ignores that cache. Formats this run already priced at the same
# prefix and model version (another rounding of them, e.g. ADAROUND: 25 s measured) cost BC_REUSE_SECONDS.
BC_FRESH_SECONDS = {2: 540, 4: 660, 10: 1080}
BC_REUSE_SECONDS = 30
ADAROUND_FORMATS = tuple(f for f in INT_WEIGHT_FORMATS if int(f[3:]) <= ADAROUND_MAX_BITS)
# GPU AdaRound of the 196 Qwen3-0.6B projections at one format: 1,425 s (int4, 2026-11-14), 2,959 s for int4 + int6
# and about 4,260 s for int4 + int5 + int6 (live runs, 2026-11-26)
ADAROUND_SECONDS_PER_FORMAT = 1500
ADAROUND_TIMEOUT_FACTOR = 1.5           # the worker call's limit over its estimate
# QUANTIZE_CANDIDATE with STOCHASTIC rounding (CPU: reads the ONNX weights, rounds every INT format, writes the codes;
# Qwen3-0.6B int4 + int6 + int8: 85 s, 2026-11-27)
STOCHASTIC_SECONDS = 180
ROUNDINGS = ("STOCHASTIC", "ADAROUND")
ADAROUND_MIN_SECONDS = 120              # AdaRound of a few projections: the model load and the input capture
# activation quantizer of a pool (lm_worker.op_calibrate_ranges / lm_range): one range per projection input / output
# tensor, shared by every INT width; posit and f16 activations are unscaled
RANGE_METHODS = ("BASELINE_FIXED", "MINMAX", "PERCENTILE", "MSE", "KL")
SYMMETRIES = ("AFFINE", "SYMMETRIC")
RANGE_BITS = (4, 5, 6, 7, 8)
MAX_OVERRIDES = 4
SCOPES = ("ALL", "GROUPS")
GRANULARITIES = ("PER_CHANNEL", "PER_TENSOR")      # INT weight scale; posit weights are unscaled
# a calibrated range method (PyTorch taps of every projection, two passes): Qwen3-0.6B, 10 windows, 308 tensors,
# 5-12 s on the GPU (2026-11-28)
RANGE_SECONDS = 60
# PREVIEW_POOL's hold per calibration window: Qwen3-0.6B, 2 windows, 9 candidates per projection: 80 s (SQNR replay
# 75 s on the GPU + MILP), 2026-11-28
PREVIEW_SECONDS_PER_WINDOW = 60
SECONDS_HINT = {"PROPOSE_CANDIDATE": RANGE_SECONDS, "DIAGNOSE_RISK": 300, "USE_BC": max(BC_FRESH_SECONDS.values()), "USE_SQNR": 900, "USE_HAWQ": 1800,
                "PREVIEW_POOL": 10 * PREVIEW_SECONDS_PER_WINDOW,
                "QUANTIZE_CANDIDATE": len(ADAROUND_FORMATS) * ADAROUND_SECONDS_PER_FORMAT + RANGE_SECONDS, "OS_PLUS": 360, "REQUEST_COMPILE": 900,
                "FULL_EVAL": 900, "SELECT_CANDIDATE_POOL": 5, "SELECT_SEARCH_SCOPE": 5, "SELECT_INTERACTION_SCOPE": 5,
                "SOLVE_MILP": 120, "RUN_SEARCH_BACKEND": 120, "PROPOSE_VALIDATION_CANDIDATES": 300}


class LMWorker(Worker):
    """The worker protocol of cnn_tools.Worker with lm_worker.py."""

    def __init__(self, python, mixed_precision_dir, *, model: str = "qwen3", context_dir=None):
        super().__init__(python, mixed_precision_dir, model=model, context_dir=context_dir, script=WORKER)


def prepare_lm_context(output, worker: LMWorker, *, source_dir, hf_dir, tokenizer_dir=None, reference_dir=None,
                       model_name: str,
                       validation_articles: int, test_articles: int, split_seed: int, vocab_size: int | None = None,
                       timeout: float = 3600) -> dict:
    out = Path(output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ContractError("RUN_EXISTS", "Context directory must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    response = worker.call("prepare_lm_context", out / "prepare", {
        "context_dir": str(out), "source_dir": str(Path(source_dir).resolve()), "hf_dir": str(Path(hf_dir).resolve()),
        "tokenizer_dir": str(Path(tokenizer_dir or hf_dir).resolve()),
        "reference_dir": str(Path(reference_dir).resolve()) if reference_dir else None,
        "validation_articles": validation_articles, "test_articles": test_articles, "split_seed": split_seed,
        "vocab_size": vocab_size, "default_weight_formats": DEFAULT_WEIGHTS,
        "default_activation_formats": DEFAULT_ACTIVATIONS}, timeout)
    names = ["graph.json", "ranges.json"] + [f"{s}_tokens.npy" for s in ("calibration", "validation", "test")]
    files = {name: {"path": name, "sha256": _sha(out / name)} for name in names}
    datasets = {}
    for split, content in response["datasets"].items():
        ids = content["sample_ids"]
        datasets[split] = {"id": f"{model_name}:{split}:" + digest(ids)[:12], "size": len(ids), **content}
    points = {k: v for k, v in response["resource_points"].items() if not k.startswith("_")}
    context = {"schema_version": CONTEXT_VERSION, "model_family": "dense_transformer", "model": {
                   "key": model_name, **response["model"], "dtype": "float32",
                   "execution_backend": "ONNX_MLIR_NATIVE", "quantizer_semantics": "agentic-mpq-lm-quantizer/0.1"},
               "split_seed": split_seed, "sites": response["sites"], "datasets": datasets, "resource_points": points,
               "resource_rule": response["resource_points"]["_rule"], "R_min": response["resource_points"]["_R_min"],
               "int8_reference": response["resource_points"]["_int8_reference"], "ranges_source": response["ranges_source"],
               "reference_dir": str(Path(reference_dir).resolve()) if reference_dir else None,
               "article_pool": response["article_pool"], "segments_registry": response["segments_registry"],
               "files": files, "weight_formats_offered": list(WEIGHT_FORMATS),
               "activation_formats_offered": list(ACTIVATION_FORMATS),
               "default_weight_formats": DEFAULT_WEIGHTS, "default_activation_formats": DEFAULT_ACTIVATIONS,
               "fixed_outside_sites": "embedding, tied LM head, norms and activation x activation MatMuls: FP32",
               "notes": ["validation and test windows: the first sequence_length tokens of distinct WikiText-103 train "
                         "articles never used by earlier rounds (content-hash scan); registered for later scans",
                         "calibration: the reference run's WikiText-2 validation windows (BC reproduction)"]}
    (out / "context.json").write_text(json.dumps(context, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return context


class LMContext:
    def __init__(self, path, *, verify_files: bool = True):
        self.root = Path(path).resolve()
        self.data = json.loads((self.root / "context.json").read_text())
        if self.data.get("schema_version") != CONTEXT_VERSION:
            raise ContractError("CONFIG_INVALID", "not an LM context")
        if verify_files:
            for entry in self.data["files"].values():
                if _sha(self.root / entry["path"]) != entry["sha256"]:
                    raise ContractError("STALE_ARTIFACT", f"context file changed: {entry['path']}")
        self.sites = {s["site_id"]: s for s in self.data["sites"]}
        self.graph = json.loads((self.root / "graph.json").read_text())

    @property
    def model(self):
        return self.data["model"]["key"]

    @property
    def allocation_sites(self):
        return [s["site_id"] for s in self.data["sites"]]

    def dataset(self, split):
        return self.data["datasets"][split]

    def constraints(self, point):
        caps = self.data["resource_points"][point]
        return {"max_size_bytes": caps["max_weight_bytes"], "max_bops": caps["max_bops"]}

    def experiment_config(self, *, point: str, metric: str = "nll", min_improvement: float = 0.0,
                          budgets: dict | None = None, variant: str = "FOUR_AGENT") -> dict:
        if metric != "nll":
            raise ContractError("CONFIG_INVALID", "LM experiments select by validation NLL")
        seq = self.data["model"]["sequence_length"]
        return {
            "execution_mode": "REAL", "variant": variant, "metric": "nll", "metric_direction": "min",
            "min_improvement": min_improvement, "execution_backend": "ONNX_MLIR_NATIVE",
            "constraints": self.constraints(point), "resource_point": point, "allocation_sites": self.allocation_sites,
            "experiment_context": {
                "model_family": "dense_transformer", "model": self.model, "task": "causal language modelling",
                "metric_definition": "nll: total next-token cross-entropy / valid targets on the validation windows "
                                     "(lower is better); ppl = exp(nll)",
                "data": f"windows of {seq} tokens, {seq - 1} targets each; validation and test from distinct "
                        f"WikiText-103 articles; calibration: WikiText-2 validation windows",
                "sites": f"{len(self.sites)} projections (q/k/v/o, gate/up/down per layer); "
                         + self.data["fixed_outside_sites"],
                "candidates": "weight format x activation format of the projection's input and output; resources: "
                              "weight bytes and BOPs = MACs x weight bits x activation bits"},
            "budgets": budgets or {"max_agent_steps": 40, "max_local_steps": 8, "max_walltime_seconds": 14400,
                                   "resources": {"tool_calls": 24, "backend_calls": 8, "full_evaluations": 4,
                                                 "llm_micro_usd": 3_000_000, "tool_seconds": 10800}},
            "datasets": {s: {"id": self.dataset(s)["id"], "sample_ids": self.dataset(s)["sample_ids"]}
                         for s in ("calibration", "validation", "test")},
            "number_formats": lm_number_formats_spec(),
            "accept_min_paired_sigmas": 1.0,
            "noise_paired_sigmas": 2.0,
            "run_facts": lm_run_facts_spec(),
            "stop_review": True,
            "search_review": True,
            # 0.39: a search / compile / validation of a pool previewed >= 3x the best previewed pool is reviewed once
            "preview_review": {"ratio": 3.0},
            # 0.37: the run starts with DIAGNOSE_RISK including the activation statistics (the fewest windows), so
            # magnitudes and stretched ranges are evidence from the first observation on (as the CNN tools)
            "auto_diagnose_before_quantizer": True,
            "auto_diagnose_arguments": {"activation_samples": min(
                [n for n in (2, 4, 10) if n <= self.dataset("calibration")["size"]] or [self.dataset("calibration")["size"]])},
        }


def base_ranges(context: LMContext, model: dict | None = None) -> dict:
    """The ranges BASELINE_FIXED keeps: the context's (the reference calibration), or the OS+ model version's."""
    if model is None:
        return {"path": str(context.root / context.data["files"]["ranges.json"]["path"]),
                "sha256": context.data["files"]["ranges.json"]["sha256"]}
    return {"path": model["artifacts"]["ranges"], "sha256": model["artifacts"]["ranges_sha256"]}


def lm_quantizer(context: LMContext, rounding: dict | None = None, model: dict | None = None,
                 activation: dict | None = None, granularity: str = "PER_CHANNEL") -> dict:
    """rounding: {"method": "ADAROUND" | "STOCHASTIC", "rounded_weights": {path, sha256}, "config": {...},
    "scope": {roles, layers, sites} of a GROUPS rounding} or None (nearest);
    model: the transformed model version's record (OS+), None for the context's model;
    activation: the pool's activation settings (activation_settings, with "ranges" when calibrated), None for
    AFFINE + BASELINE_FIXED; granularity: one INT weight scale per output channel (PER_CHANNEL) or per tensor."""
    version = "m0" if model is None else model["version"]
    activation = dict(activation or {"symmetry": "AFFINE", "range_method": "BASELINE_FIXED", "range_scope": "ALL"})
    activation.setdefault("ranges", base_ranges(context, model))
    if model is not None and activation["range_method"] == "BASELINE_FIXED":
        activation["range_method"] = "MINMAX_TRANSFORMED_MODEL"
    rounding = rounding or {"method": "NEAREST", "rounded_weights": None, "config": {}}
    scheme = "INT_SIGNED_SYMMETRIC_PER_OUTPUT_CHANNEL" if granularity == "PER_CHANNEL" else "INT_SIGNED_SYMMETRIC_PER_TENSOR"
    return {"weight": {"scheme": scheme, "granularity": granularity,
                       "rounding": rounding["method"], "rounded_weights": rounding["rounded_weights"],
                       "rounding_config": rounding["config"],
                       "rounding_scope": "GROUPS" if rounding.get("scope") else "ALL",
                       **({"rounding_sites": rounding["scope"]} if rounding.get("scope") else {}),
                       "layout": "ONNX MatMul [in, out], output channel axis 1"},
            "activation": {**activation, "int": "AFFINE: scale (hi - lo) / (2^b - 1), zero point; SYMMETRIC: "
                                                "T = max(|lo|, |hi|), scale T / (2^(b-1) - 1), zero point 0",
                           "posit": "unscaled posit<N,ES> of each p<N>e<ES>", "f16": "IEEE half"},
            "activation_tensors": "input and output of every projection; " + context.data["fixed_outside_sites"],
            "model_version": version, "semantics": context.data["model"]["quantizer_semantics"]}


def make_lm_pool(context: LMContext, weight_formats, activation_formats, rounding: dict | None = None,
                 model: dict | None = None, activation: dict | None = None, granularity: str = "PER_CHANNEL") -> dict:
    sites = {}
    for site_id, site in context.sites.items():
        sites[site_id] = [{"id": candidate_id(w, a), "weight_format": w, "activation_format": a,
                           "size_bytes": site["elements"] * FORMAT_BITS[w] / 8,
                           "bops": site["macs"] * FORMAT_BITS[w] * FORMAT_BITS[a]}
                          for w in sorted(weight_formats, key=format_order)
                          for a in sorted(activation_formats, key=format_order)]
    return pool_from_sites(lm_quantizer(context, rounding, model, activation, granularity), sites)


def model_record(state):
    version = state["versions"]["model"]
    return None if version == "m0" else state["models"][version]


def version_payload(state) -> dict:
    """The current model version's artifacts for the worker (nothing for the context's model)."""
    record = model_record(state)
    return {} if record is None else {"model_version": record["artifacts"]}


def rounded_payload(pool) -> dict:
    rounded = pool["quantizer"]["weight"].get("rounded_weights")
    return {"rounded_weights": rounded["path"], "rounded_weights_sha256": rounded["sha256"]} if rounded else {}


def weight_payload(pool) -> dict:
    """The pool's weight quantizer for the worker: its pre-rounded weights and INT scale granularity."""
    per_tensor = pool["quantizer"]["weight"].get("granularity") == "PER_TENSOR"
    return {**rounded_payload(pool), **({"weight_per_tensor": True} if per_tensor else {})}


def ranges_payload(pool) -> dict:
    """The pool's activation quantizer for the worker: its ranges file (checked against the hash) and symmetry."""
    act = pool["quantizer"]["activation"]
    return {"ranges": act["ranges"]["path"], "ranges_sha256": act["ranges"]["sha256"],
            "activation_symmetric": act.get("symmetry") == "SYMMETRIC"}


def pool_payload(pool) -> dict:
    return {**weight_payload(pool), **ranges_payload(pool)}


def lm_tools(context: LMContext, run_root, worker: LMWorker, *, gpu_worker: LMWorker | None = None,
             metric: str = "nll", eval_chunks: int = 8,
             max_solver_seconds: float = 120, timeouts: dict | None = None,
             disabled_tools: tuple[str, ...] = ()) -> dict[str, Tool]:
    run_root = Path(run_root).resolve()
    # the imported model (keyed by the ONNX hash) and the posit runtime: shared by the context's runs
    cache = {"cache_dir": str(context.root / "cache")}
    # adaround: by default ADAROUND_TIMEOUT_FACTOR times the call's estimate (adaround_seconds)
    limit = {"diagnose": 1200, "bc": 7200, "sqnr": 3600, "os_plus": 3600, "compile": 3600, "evaluate": 3600,
             "round": 1800, "ranges": 1800, **(timeouts or {})}
    n_cal = context.dataset("calibration")["size"]
    choices = tuple(n for n in (2, 4, 10) if n <= n_cal) or (n_cal,)

    def listed(args, key, offered, default):
        value = args.get(key, default)
        if not isinstance(value, list) or not value or len(set(value)) != len(value) or set(value) - set(offered):
            raise ContractError("SCHEMA_INVALID", format_list_error(key, value, offered))
        return value

    roles = list(dict.fromkeys(s["role"] for s in context.data["sites"]))
    first_layer = min(s["layer"] for s in context.data["sites"])
    last_layer = max(s["layer"] for s in context.data["sites"])
    tensor_rows = [(s[f"{kind}_tensor"], kind, s["role"], s["layer"]) for s in context.data["sites"]
                   for kind in ("input", "output")]
    group_doc = (f"{{\"roles\": a subset of {roles} (default all), \"layers\": [first, last] within "
                 f"{first_layer}-{last_layer} (default all)}}")
    activation_doc = (
        f"activation (optional): {{\"symmetry\": AFFINE|SYMMETRIC, \"range_method\": BASELINE_FIXED|MINMAX|"
        f"PERCENTILE|MSE|KL, \"percentile\": 99..99.999 (PERCENTILE, default 99.99), \"range_bits\": 4..8 (the INT "
        f"width MSE / KL fit a range to, default 8), \"calibration_samples\": one of {list(choices)} (default "
        f"{n_cal}), \"overrides\": up to {MAX_OVERRIDES} of {{\"tensor\": input|output, \"roles\", \"layers\", "
        f"\"range_method\", \"percentile\"}} applied in order (roles and layers as {group_doc})}}; default AFFINE + "
        f"BASELINE_FIXED (the reference calibration's min / max; on an OS+ model its own min / max). The ranges "
        f"apply to INT activations only (posit and f16 are unscaled): AFFINE scale (hi - lo) / (2^b - 1) with a "
        f"zero point; SYMMETRIC T = max(|lo|, |hi|), scale T / (2^(b-1) - 1), zero point 0. A calibrated method "
        f"sets one range per projection input / output tensor on the calibration windows (PyTorch, about "
        f"{RANGE_SECONDS // 60} min), shared by every INT width of the pool; an input read by several projections "
        f"(q/k/v, gate/up) is one tensor, so an override naming one of them sets it for all. Pools with other "
        f"ranges or symmetry need their own USE_BC native statistics (charged as fresh)")

    def selector(value, what):
        """(roles, [first, last]) of a group of projections (defaults: every role, every layer)."""
        if not isinstance(value, dict) or set(value) - {"roles", "layers"}:
            raise ContractError("SCHEMA_INVALID", f"{what}: {group_doc}")
        chosen, layers = value.get("roles", roles), value.get("layers", [first_layer, last_layer])
        if not isinstance(chosen, list) or not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(roles):
            raise ContractError("SCHEMA_INVALID", f"{what}: roles must be a nonempty subset of {roles}")
        if not isinstance(layers, list) or len(layers) != 2 or \
                any(isinstance(x, bool) or not isinstance(x, int) for x in layers) or \
                not first_layer <= layers[0] <= layers[1] <= last_layer:
            raise ContractError("SCHEMA_INVALID", f"{what}: layers must be [first, last] within "
                                                  f"{first_layer}-{last_layer}")
        return [r for r in roles if r in chosen], list(layers)

    def method_of(spec, what):
        method = spec.get("range_method", "BASELINE_FIXED")
        if method not in RANGE_METHODS:
            raise ContractError("SCHEMA_INVALID", f"{what}: range_method must be one of {list(RANGE_METHODS)}")
        if method != "PERCENTILE":
            if "percentile" in spec:
                raise ContractError("SCHEMA_INVALID", f"{what}: percentile applies to PERCENTILE")
            return method, None
        percentile = spec.get("percentile", 99.99)
        if isinstance(percentile, bool) or not isinstance(percentile, (int, float)) or not 99 <= percentile <= 99.999:
            raise ContractError("SCHEMA_INVALID", f"{what}: percentile must be within 99..99.999")
        return method, float(percentile)

    def activation_settings(args):
        """The pool's activation settings (defaults filled in) and its calibration plan {tensor: [method,
        percentile]} (tensors left at BASELINE_FIXED keep the current ranges), the calibration windows and range_bits."""
        spec = args.get("activation", {})
        keys = {"symmetry", "range_method", "percentile", "range_bits", "calibration_samples", "overrides"}
        if not isinstance(spec, dict) or set(spec) - keys:
            raise ContractError("SCHEMA_INVALID", activation_doc)
        symmetry = spec.get("symmetry", "AFFINE")
        if symmetry not in SYMMETRIES:
            raise ContractError("SCHEMA_INVALID", f"activation: symmetry must be one of {list(SYMMETRIES)}")
        method, percentile = method_of(spec, "activation")
        overrides = spec.get("overrides", [])
        if not isinstance(overrides, list) or len(overrides) > MAX_OVERRIDES:
            raise ContractError("SCHEMA_INVALID", f"activation: overrides must be a list of at most {MAX_OVERRIDES}")
        assign = {t: (method, percentile) for t, *_ in tensor_rows}
        normalized = []
        for i, o in enumerate(overrides):
            what = f"activation.overrides[{i}]"
            if not isinstance(o, dict) or o.get("tensor") not in ("input", "output") or \
                    set(o) - {"tensor", "roles", "layers", "range_method", "percentile"}:
                raise ContractError("SCHEMA_INVALID", f"{what}: {{\"tensor\": input|output, \"roles\", "
                                                      f"\"layers\", \"range_method\", \"percentile\"}}")
            chosen, layers = selector({k: v for k, v in o.items() if k in ("roles", "layers")}, what)
            m, p = method_of(o, what)
            hit = sorted({t for t, kind, role, layer in tensor_rows
                          if kind == o["tensor"] and role in chosen and layers[0] <= layer <= layers[1]})
            for t in hit:
                assign[t] = (m, p)
            normalized.append({"tensor": o["tensor"], "roles": chosen, "layers": layers, "range_method": m,
                               **({"percentile": p} if p is not None else {}), "tensors": len(hit)})
        plan = {t: [m, p] for t, (m, p) in assign.items() if m != "BASELINE_FIXED"}
        if "calibration_samples" in spec and not plan:
            raise ContractError("SCHEMA_INVALID", "activation: calibration_samples applies to a calibrated range method")
        n = spec.get("calibration_samples", n_cal)
        if n not in choices:
            raise ContractError("SCHEMA_INVALID", f"activation: calibration_samples must be one of {list(choices)}")
        fitted = any(m in ("MSE", "KL") for m, _ in plan.values())
        if "range_bits" in spec and not fitted:
            raise ContractError("SCHEMA_INVALID", "activation: range_bits applies to MSE / KL")
        bits = spec.get("range_bits", 8)
        if isinstance(bits, bool) or bits not in RANGE_BITS:
            raise ContractError("SCHEMA_INVALID", f"activation: range_bits must be one of {list(RANGE_BITS)}")
        record = {"symmetry": symmetry, "range_method": method, **({"percentile": percentile} if percentile else {}),
                  "range_scope": "GROUPS" if normalized else "ALL", **({"overrides": normalized} if normalized else {}),
                  **({"calibration_samples": n} if plan else {}), **({"range_bits": bits} if fitted else {})}
        return record, plan, n, bits

    def calibrating(proposal):
        try:
            return bool(activation_settings(proposal.get("arguments") or {})[1])
        except ContractError:
            return False

    def calibrated_activation(proposal, state, folder):
        """The pool's activation settings with its own ranges file when a range method calibrates any tensor (the
        report of that calibration, else None)."""
        record, plan, n, bits = activation_settings(proposal["arguments"])
        if not plan:
            return record, None
        response = (gpu_worker or worker).call("calibrate_ranges", folder / "ranges", {
            **cache, **version_payload(state), "plan": plan, "calibration_samples": n, "bits": bits,
            "activation_symmetric": record["symmetry"] == "SYMMETRIC"}, limit["ranges"])
        record["ranges"] = {"path": response["ranges"], "sha256": response["ranges_sha256"]}
        return record, {k: response[k] for k in ("calibrated", "methods", "clipped_fraction",
                                                 "range_width_vs_minmax_median")}

    elements = {s["site_id"]: s["elements"] for s in context.data["sites"]}

    def rounding_sites(args):
        """The projections a QUANTIZE_CANDIDATE rounding applies to (rounding_scope) and the pool's record of them;
        (None, None) for every projection."""
        if "rounding_scope" not in args:
            return None, None
        chosen, layers = selector(args["rounding_scope"], "rounding_scope")
        sites = [s["site_id"] for s in context.data["sites"]
                 if s["role"] in chosen and layers[0] <= s["layer"] <= layers[1]]
        if len(sites) == len(context.sites):
            return None, None
        return sites, {"roles": chosen, "layers": layers, "sites": len(sites),
                       "others": "nearest rounding"}

    def granularity_of(args):
        value = args.get("weight_granularity", "PER_CHANNEL")
        if value not in GRANULARITIES:
            raise ContractError("SCHEMA_INVALID", f"weight_granularity must be one of {list(GRANULARITIES)}")
        return value

    def propose_check(proposal, state):
        args = proposal["arguments"]
        activation_settings(args)
        granularity_of(args)
        reachable_check(listed(args, "weight_formats", WEIGHT_FORMATS, DEFAULT_WEIGHTS),
                        listed(args, "activation_formats", ACTIVATION_FORMATS, DEFAULT_ACTIVATIONS), state)

    def lowest_shares(weights, acts, caps):
        """Each cap's share used when every projection takes its smallest candidate (the smallest weight format with
        the smallest activation format, so one allocation reaches both minima): the pool's lowest reachable resources."""
        sites = make_lm_pool(context, weights, acts)["sites"]
        return {cap: sum(min(c[field] for c in options) for options in sites.values()) / caps[cap]
                for cap, field in CAP_FIELDS.items() if caps.get(cap)}

    def reachable_check(weights, acts, state, *, int_weights_only=False):
        """A pool whose smallest candidates already exceed a hard cap has no feasible allocation: refused before any
        quantizer work runs (nothing charged), with each cap's lowest share and the smaller weight or activation formats
        (full names) that would fit."""
        caps = state["config"].get("constraints") or {}
        shares = lowest_shares(weights, acts, caps)
        if all(share <= 1 for share in shares.values()):
            return
        fits = []
        for kind, mine, offered in (("weight", weights, INT_WEIGHT_FORMATS if int_weights_only else WEIGHT_FORMATS),
                                    ("activation", acts, ACTIVATION_FORMATS)):
            smallest = min(FORMAT_BITS[f] for f in mine)
            lower = [f for f in offered if FORMAT_BITS[f] < smallest]
            for bits in sorted({FORMAT_BITS[f] for f in lower}, reverse=True):   # resources depend on the bits only
                same = [f for f in lower if FORMAT_BITS[f] == bits]
                with_f = lowest_shares(weights + same[:1], acts, caps) if kind == "weight" else \
                    lowest_shares(weights, acts + same[:1], caps)
                if all(share <= 1 for share in with_f.values()):
                    fits.append(f"adding a {bits}-bit {kind} format ({', '.join(same)}) lowers it to "
                                + ", ".join(f"{CAP_FIELDS[c]} {v:.0%}" for c, v in with_f.items()))
                    break                                 # the widest smaller width that fits is enough
        hint = ("; " + "; ".join(fits)) if fits else "; no smaller offered format reaches the caps"
        raise ContractError("NO_FEASIBLE_ALLOCATION", (
            f"Nothing ran or was charged: with weight_formats {weights} and activation_formats {acts}, even every "
            f"projection at its smallest candidate needs "
            + ", ".join(f"{CAP_FIELDS[c]} {v:.0%} of its cap" for c, v in shares.items())
            + f", so no allocation meets the hard caps{hint}"))

    def propose(proposal, state):
        args = proposal["arguments"]
        activation, ranges = calibrated_activation(proposal, state, tool_folder(run_root, proposal))
        return {"status": "SUCCESS", "candidate_pool": make_lm_pool(
            context, listed(args, "weight_formats", WEIGHT_FORMATS, DEFAULT_WEIGHTS),
            listed(args, "activation_formats", ACTIVATION_FORMATS, DEFAULT_ACTIVATIONS), model=model_record(state),
            activation=activation, granularity=granularity_of(args)), **({"ranges": ranges} if ranges else {})}

    def quantize_check(proposal, state):
        args = proposal["arguments"]
        rounding = args.get("rounding", "ADAROUND")
        if rounding not in ROUNDINGS:
            raise ContractError("SCHEMA_INVALID", f"rounding must be one of {list(ROUNDINGS)} (PROPOSE_CANDIDATE "
                                                  f"is nearest)")
        if rounding == "ADAROUND" and gpu_worker is None:
            raise ContractError("CAPABILITY_MISSING", "ADAROUND needs the GPU worker")
        weights = listed(args, "weight_formats", WEIGHT_FORMATS, DEFAULT_WEIGHTS)
        acts = listed(args, "activation_formats", ACTIVATION_FORMATS, DEFAULT_ACTIVATIONS)
        if any(is_posit(w) for w in weights):
            raise ContractError("SCHEMA_INVALID", f"{rounding} needs INT weight formats (no posit)")
        if rounding == "ADAROUND":
            if not any(int(w[3:]) <= ADAROUND_MAX_BITS for w in weights):
                raise ContractError("SCHEMA_INVALID", f"ADAROUND applies to formats up to int{ADAROUND_MAX_BITS}")
            if args.get("calibration_samples", n_cal) not in choices:
                raise ContractError("SCHEMA_INVALID", f"calibration_samples must be one of {list(choices)}")
            if "seed" in args:
                raise ContractError("SCHEMA_INVALID", "seed applies to STOCHASTIC rounding")
        else:
            if "calibration_samples" in args:
                raise ContractError("SCHEMA_INVALID", "STOCHASTIC rounding uses no calibration data")
            seed = args.get("seed", 0)
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ContractError("SCHEMA_INVALID", "seed must be a nonnegative integer")
        activation_settings(args)
        rounding_sites(args)
        granularity_of(args)
        reachable_check(weights, acts, state, int_weights_only=True)

    def adaround_seconds(proposal):
        """AdaRound runs once per INT weight format of at most ADAROUND_MAX_BITS bits, over the weights of its
        rounding_scope (time in proportion to their elements, at least ADAROUND_MIN_SECONDS)."""
        args = proposal.get("arguments") or {}
        weights = args.get("weight_formats") or DEFAULT_WEIGHTS
        rounded = {w for w in weights if w in ADAROUND_FORMATS} if isinstance(weights, list) else set()
        seconds = ADAROUND_SECONDS_PER_FORMAT * max(1, len(rounded))
        try:
            sites, _ = rounding_sites(args)
        except ContractError:
            sites = None
        if sites is None:
            return seconds
        share = sum(elements[s] for s in sites) / sum(elements.values())
        return max(ADAROUND_MIN_SECONDS, math.ceil(seconds * share))

    def quantize_seconds(proposal):
        """QUANTIZE_CANDIDATE's hold: STOCHASTIC_SECONDS or adaround_seconds, plus RANGE_SECONDS when it calibrates
        activation ranges."""
        ranges = RANGE_SECONDS if calibrating(proposal) else 0
        if (proposal.get("arguments") or {}).get("rounding", "ADAROUND") == "STOCHASTIC":
            return STOCHASTIC_SECONDS + ranges
        return adaround_seconds(proposal) + ranges

    def stochastic(proposal, state, weights, acts, folder, activation, sites, scope):
        seed = proposal["arguments"].get("seed", 0)
        per_tensor = granularity_of(proposal["arguments"]) == "PER_TENSOR"
        response = worker.call("stochastic_round", folder / "round", {
            **cache, **version_payload(state), "seed": seed, "formats": sorted(weights, key=format_order),
            **({"sites": sites} if sites else {}), **({"weight_per_tensor": True} if per_tensor else {})},
            limit["round"])
        rounding = {"method": "STOCHASTIC", "rounded_weights": {"path": response["rounded_weights"],
                                                                "sha256": response["rounded_weights_sha256"]},
                    "config": {"seed": seed, "formats": response["formats"],
                               "rule": "up with probability equal to the fractional part, per-output-channel grid"},
                    "scope": scope}
        return {"status": "SUCCESS", "candidate_pool": make_lm_pool(context, weights, acts, rounding, model_record(state),
                                                                    activation, granularity_of(proposal["arguments"])),
                "rounding": {"formats": response["formats"], "seed": seed,
                             "requant_max_steps": response["requant_max_steps"],
                             "weight_error_vs_nearest_median": response["weight_error_vs_nearest_median"]}}

    def quantize(proposal, state):
        args = proposal["arguments"]
        weights = listed(args, "weight_formats", WEIGHT_FORMATS, DEFAULT_WEIGHTS)
        acts = listed(args, "activation_formats", ACTIVATION_FORMATS, DEFAULT_ACTIVATIONS)
        folder = tool_folder(run_root, proposal)
        activation, ranges = calibrated_activation(proposal, state, folder)
        sites, scope = rounding_sites(args)
        if args.get("rounding", "ADAROUND") == "STOCHASTIC":
            result = stochastic(proposal, state, weights, acts, folder, activation, sites, scope)
            return {**result, **({"ranges": ranges} if ranges else {})}
        n = args.get("calibration_samples", n_cal)
        response = gpu_worker.call("adaround", folder / "adaround", {
            **cache, **version_payload(state), "calibration_samples": n, "formats": sorted(weights, key=format_order),
            **({"sites": sites} if sites else {}),
            **({"weight_per_tensor": True} if granularity_of(args) == "PER_TENSOR" else {})},
            limit.get("adaround") or math.ceil(ADAROUND_TIMEOUT_FACTOR * adaround_seconds(proposal)))
        rounding = {"method": "ADAROUND", "rounded_weights": {"path": response["rounded_weights"],
                                                              "sha256": response["rounded_weights_sha256"]},
                    "config": {**response["config"], "calibration_samples": n, "formats": response["formats"],
                               "inputs": "FP32 projection inputs (shared by every activation format)"},
                    "scope": scope}
        layers = response["layers"]
        ratios = sorted((v["reconstruction_adaround"] / v["reconstruction_nearest"], k) for k, v in layers.items()
                        if v["reconstruction_nearest"] > 0)
        return {"status": "SUCCESS", "candidate_pool": make_lm_pool(context, weights, acts, rounding, model_record(state),
                                                                    activation, granularity_of(args)),
                **({"ranges": ranges} if ranges else {}),
                "rounding": {"formats": response["formats"], "seconds": response["seconds"],
                             "reconstruction_ratio_median": response["reconstruction_ratio_median"],
                             "least_gain": [[k, round(r, 3)] for r, k in ratios[-3:]],
                             "changed_vs_nearest_mean": float(sum(v["changed_vs_nearest"] for v in layers.values())
                                                              / max(len(layers), 1))}}

    def os_plus_groups(proposal):
        return sorted({(context.sites[s]["layer"], ROLE_GROUP[context.sites[s]["role"]]) for s in proposal["targets"]})

    def os_plus_check(proposal, state):
        if gpu_worker is None:
            raise ContractError("CAPABILITY_MISSING", "OS+ needs the GPU worker")
        if state["versions"]["model"] != "m0":
            raise ContractError("INVALID_STATE", "OS+ applies to the untransformed model (NONE returns to it)")
        if not proposal["targets"] or set(proposal["targets"]) - set(context.sites):
            raise ContractError("SCHEMA_INVALID", "targets must list projection sites whose inputs are transformed")
        args = proposal["arguments"]
        if args.get("weight_format", "int8") not in INT_WEIGHT_FORMATS or args.get("calibration_samples", n_cal) not in choices \
                or args.get("activation_format", "int8") not in ("int8", "p8e1"):
            raise ContractError("SCHEMA_INVALID", f"arguments: weight_format in {list(INT_WEIGHT_FORMATS)} and "
                                                  f"activation_format in [int8, p8e1] (the objective's formats), "
                                                  f"calibration_samples in {list(choices)}")

    def os_plus(proposal, state):
        folder = tool_folder(run_root, proposal)
        args = proposal["arguments"]
        n, fmt = args.get("calibration_samples", n_cal), args.get("weight_format", "int8")
        groups = os_plus_groups(proposal)
        search = gpu_worker.call("os_plus_search", folder / "search", {
            **cache, "groups": [list(g) for g in groups], "weight_format": fmt, "calibration_samples": n,
            "activation_format": args.get("activation_format", "int8")}, limit["os_plus"])
        if not search["improved"]:
            raise ContractError("NO_IMPROVEMENT", "OS+ reduces the output error of none of the targeted groups; the "
                                f"model is unchanged. Per group: {json.dumps(search['groups'])[:1500]}")
        applied = gpu_worker.call("apply_os_plus", folder / "apply", {
            **cache, "scales": search["scales"], "scales_sha256": search["scales_sha256"]}, limit["os_plus"])
        if not applied["fp_equivalence"]["equivalent"]:
            raise ContractError("FP_EQUIVALENCE_FAILED", f"OS+ model is not FP32-equivalent: {applied['fp_equivalence']}")
        artifacts = {"onnx": applied["model_onnx"], "onnx_sha256": applied["model_sha256"],
                     "onnx_data_sha256": applied["model_data_sha256"], "ranges": applied["ranges"],
                     "ranges_sha256": applied["ranges_sha256"], "scales": search["scales"],
                     "scales_sha256": search["scales_sha256"]}
        return {"status": "SUCCESS", "model": {
            "version": "m1:" + applied["model_sha256"][:12], "onnx_path": applied["model_onnx"],
            "sha256": applied["model_sha256"], "artifacts": artifacts,
            "transform": {"method": "OS_PLUS_SCALE_ONLY", "groups": search["improved"],
                          "requested_targets": sorted(proposal["targets"]), "base": "m0",
                          "objective": search["objective"], "calibration_samples": n,
                          "folds": {g: OS_GROUPS[g][1] for g in OS_GROUPS},
                          "ranges": applied["ranges_source"]},
            "fp_equivalence": applied["fp_equivalence"]},
            "search": search["groups"]}

    def diagnose_check(proposal, state):
        if proposal["arguments"].get("activation_samples", 0) not in (0,) + choices:
            raise ContractError("SCHEMA_INVALID", f"activation_samples must be 0 or one of {list(choices)}")

    def diagnose(proposal, state):
        folder = tool_folder(run_root, proposal)
        response = worker.call("diagnose", folder, version_payload(state), limit["diagnose"])
        sites, definitions = response["sites"], response["definitions"]
        n = proposal["arguments"].get("activation_samples", 0)
        if n:
            profile = (gpu_worker or worker).call("activation_profile", folder / "activations", {
                **cache, **version_payload(state), "calibration_samples": n}, limit["diagnose"])
            for site_id, row in sites.items():
                row.update(profile["sites"][site_id])
            definitions["input_activation / output_activation"] = (
                f"FP32 activations of the projection on the first {n} calibration windows: per-channel (last axis) "
                f"max |x| spread and zero fraction; nonzero_abs_median / nonzero_abs_p999: median and 99.9th "
                f"percentile of the nonzero |x|; absmax_over_p999: how far the largest value stretches a per-tensor "
                f"range beyond 99.9% of them (see number_formats.posit_vs_int)")
        return {"status": "SUCCESS", "sites": sites, "definitions": definitions,
                "summary": diagnosis_summary(sites), "wall_seconds": response["wall_seconds"]}

    def bc_check(proposal, state):
        if proposal["arguments"].get("calibration_samples") not in choices:
            raise ContractError("SCHEMA_INVALID", f"calibration_samples must be one of {list(choices)}")
        pool_lookup(state, proposal["arguments"])

    def pool_formats(pool):
        options = [c for cands in pool["sites"].values() for c in cands]
        return {c["weight_format"] for c in options}, {c["activation_format"] for c in options}

    def act_key(pool):
        act = pool["quantizer"]["activation"]
        return pool["quantizer"].get("model_version", "m0"), act["ranges"]["sha256"], act.get("symmetry", "AFFINE")

    def bc_seconds(proposal, state):
        """USE_BC's fixed charge: as if the context had no native statistics before this run (they are shared by its
        runs); BC_REUSE_SECONDS when this run already priced every format of the pool at the same prefix, model
        version, activation ranges and symmetry (the native statistics' key)."""
        args = proposal.get("arguments") or {}
        n = args.get("calibration_samples")
        fresh = BC_FRESH_SECONDS.get(n, max(BC_FRESH_SECONDS.values()))
        try:
            pool = pool_lookup(state, args)
        except ContractError:
            return fresh
        key = act_key(pool)
        done_w, done_a = set(), set()
        for table in state["cost_tables"].values():
            if table.get("method") != "BC" or (table.get("calibration") or {}).get("samples") != n:
                continue
            for other in state["pools"].values():
                if other["quantizer_id"] == table["quantizer_id"] and act_key(other) == key:
                    w, a = pool_formats(other)
                    done_w, done_a = done_w | w, done_a | a
        w, a = pool_formats(pool)
        return BC_REUSE_SECONDS if w <= done_w and a <= done_a else fresh

    def bc(proposal, state):
        args = proposal["arguments"]
        pool = pool_lookup(state, args)
        n = args["calibration_samples"]
        response = worker.call("bc", tool_folder(run_root, proposal), {
            **cache, "calibration_samples": n, **pool_payload(pool), **version_payload(state),
            "weight_formats": sorted({c["weight_format"] for cands in pool["sites"].values() for c in cands}),
            "activation_formats": sorted({c["activation_format"] for cands in pool["sites"].values() for c in cands})},
            limit["bc"])
        B, C = response["B"], response["C"]

        def cost(node, c):
            b, a = B[node].get(c["weight_format"]), C[node].get(c["activation_format"])
            return None if b is None or a is None else b + a
        costs = {s: {c["id"]: cost(context.sites[s]["node"], c) for c in cands} for s, cands in pool["sites"].items()}
        calibration = {"dataset_id": context.dataset("calibration")["id"], "subset": "calibration", "samples": n,
                       "selection": "prefix"}
        table = {"method": "BC", "cost_unit": "bc_native_summed_ce_curvature", "quantizer_id": pool["quantizer_id"],
                 "context_id": f"single-site, rest FP32; {calibration['dataset_id']}[:{n}]",
                 "calibration": calibration, "costs": costs, "definition": BC_DEFINITION}
        table["table_id"] = table_id(table)
        # timing, wall_seconds and native_statistics_cached stay in the tool folder's response.json: they show what
        # the context's shared cache held, i.e. what earlier runs computed
        return {"status": "SUCCESS", "cost_table": table,
                "activation_ranges": response.get("activation_ranges"),
                # min / max measured on these windows against the pool's ranges (large for clipping range methods)
                "prefix_minmax_vs_pool_ranges_max_rel": response["ranges_vs_context_max_rel"],
                "weight_error_source": response.get("weight_error_source"),
                "curvature_check": response.get("curvature_check")}

    def sqnr_check(proposal, state):
        bc_check(proposal, state)
        pool = pool_lookup(state, proposal["arguments"])
        wide = sorted({f for cands in pool["sites"].values() for c in cands
                       for f in (c["weight_format"], c["activation_format"])
                       if is_posit(f) and posit_spec(f)[0] > TORCH_POSIT_MAX_BITS})
        if wide:
            raise ContractError("UNSUPPORTED_ESTIMATOR", f"USE_SQNR replays posit formats of at most "
                                f"{TORCH_POSIT_MAX_BITS} bits; this pool has {wide} (USE_BC prices them)")

    def candidate_pool(state, candidate):
        pool = state["pools"].get(candidate.get("pool_id"))
        if pool is None:
            raise ContractError("NO_POOL", "The candidate's pool is not registered")
        return pool

    def sqnr(proposal, state):
        args = proposal["arguments"]
        pool = pool_lookup(state, args)
        n = args["calibration_samples"]
        specs = {c["id"]: [c["weight_format"], c["activation_format"]] for cands in pool["sites"].values() for c in cands}
        response = gpu_worker.call("sqnr", tool_folder(run_root, proposal), {
            **cache, "calibration_samples": n, "candidate_specs": specs, **pool_payload(pool),
            **version_payload(state)}, limit["sqnr"])
        offered = {s: {c["id"] for c in cands} for s, cands in pool["sites"].items()}
        costs = {s: {c: v for c, v in response["costs"][s].items() if c in offered[s]} for s in pool["sites"]}
        calibration = {"dataset_id": context.dataset("calibration")["id"], "subset": "calibration", "samples": n,
                       "selection": "prefix"}
        table = {"method": "SQNR", "cost_unit": "logit_squared_error_sum", "quantizer_id": pool["quantizer_id"],
                 "context_id": f"single-site, rest FP32; {calibration['dataset_id']}[:{n}]",
                 "calibration": calibration, "costs": costs, "definition": SQNR_DEFINITION}
        table["table_id"] = table_id(table)
        return {"status": "SUCCESS", "cost_table": table, "nonfinite_options": response["nonfinite"],
                "replay_check_max_abs_logit": response["replay_check_max_abs_logit"],
                "seconds": response["seconds"], "wall_seconds": response["wall_seconds"]}

    def preview_args(proposal):
        args = proposal["arguments"]
        return {**({"pool_id": args["pool_id"]} if "pool_id" in args else {}),
                "calibration_samples": args.get("calibration_samples", choices[0])}

    def preview_check(proposal, state):
        sqnr_check({**proposal, "arguments": preview_args(proposal)}, state)

    def preview_seconds(proposal):
        """PREVIEW_POOL's hold: the SQNR replay grows with the windows and the candidates per projection."""
        args = proposal.get("arguments") or {}
        n = args.get("calibration_samples", choices[0])
        return math.ceil(PREVIEW_SECONDS_PER_WINDOW * (n if n in choices else max(choices)))

    def preview(proposal, state):
        """PREVIEW_POOL: the pool's SQNR table (one of this run that prices every candidate of the pool on the same
        windows is reused) and one MILP at the hard constraints; the best allocation's predicted damage per
        calibration window is comparable across quantizers."""
        args = preview_args(proposal)
        pool = pool_lookup(state, args)
        n = args["calibration_samples"]
        started = time.perf_counter()
        known = [t for t in state["cost_tables"].values()
                 if t["method"] == "SQNR" and t["quantizer_id"] == pool["quantizer_id"]
                 and t["calibration"]["samples"] == n
                 and all(t["costs"].get(s, {}).get(c["id"]) is not None for s, cands in pool["sites"].items()
                         for c in cands)]
        table = known[0] if known else sqnr({**proposal, "arguments": {"pool_id": pool["pool_id"],
                                                                        "calibration_samples": n}}, state)["cost_table"]
        problem = build_problem(pool, table, state["config"]["constraints"], backend="MILP_HIGHS",
                                time_limit_seconds=max_solver_seconds)
        solved = solve_allocation(problem)
        if solved["status"] not in ("OPTIMAL", "FEASIBLE"):
            raise ContractError("NO_FEASIBLE_ALLOCATION", f"MILP status {solved['status']}: {solved.get('message')}")
        counts = {}
        for choice in solved["allocation"].values():
            counts[choice] = counts.get(choice, 0) + 1
        return {"status": "SUCCESS", "cost_table": table, "pool_id": pool["pool_id"],
                "quantizer_id": pool["quantizer_id"], "table_reused": bool(known),
                "preview": {"objective": solved["objective"] / n, "objective_total": solved["objective"],
                            "calibration_samples": n,
                            "unit": "logit_squared_error_sum per calibration window (lower is better)",
                            "solver_status": solved["status"], "choice_counts": dict(sorted(counts.items())),
                            "size_bytes": solved.get("size_bytes"), "bops": solved.get("bops")},
                "wall_seconds": time.perf_counter() - started}

    def hawq_check(proposal, state):
        args = proposal["arguments"]
        if args.get("calibration_samples") not in choices:
            raise ContractError("SCHEMA_INVALID", f"calibration_samples must be one of {list(choices)}")
        if args.get("hutchinson_probes", 100) not in HUTCHINSON_PROBES:
            raise ContractError("SCHEMA_INVALID", f"hutchinson_probes must be one of {list(HUTCHINSON_PROBES)}")
        pool = pool_lookup(state, args)
        acts = {c["activation_format"] for cands in pool["sites"].values() for c in cands}
        weights = {c["weight_format"] for cands in pool["sites"].values() for c in cands}
        if acts != {"int8"} or any(not w.startswith("int") for w in weights):
            raise ContractError("UNSUPPORTED_ESTIMATOR", "USE_HAWQ prices INT weights only: it needs a pool with int8 "
                                                         "activations only (PROPOSE_CANDIDATE activation_formats [int8])")

    def hawq(proposal, state):
        args = proposal["arguments"]
        pool = pool_lookup(state, args)
        n, probes = args["calibration_samples"], args.get("hutchinson_probes", 100)
        formats = sorted({c["weight_format"] for cands in pool["sites"].values() for c in cands}, key=format_order)
        response = gpu_worker.call("hawq", tool_folder(run_root, proposal), {
            **cache, "calibration_samples": n, "probes": probes, "formats": formats, **weight_payload(pool),
            **version_payload(state)}, limit["sqnr"])
        costs = {s: {c["id"]: response["costs"][s][c["weight_format"]] for c in cands} for s, cands in pool["sites"].items()}
        calibration = {"dataset_id": context.dataset("calibration")["id"], "subset": "calibration", "samples": n,
                       "selection": "prefix"}
        table = {"method": "HAWQ", "cost_unit": "hutchinson_trace_weighted_weight_error",
                 "quantizer_id": pool["quantizer_id"],
                 "context_id": f"weights only, rest FP32; {calibration['dataset_id']}[:{n}]; {probes} probes, seed 0",
                 "calibration": calibration, "costs": costs, "definition": HAWQ_DEFINITION}
        table["table_id"] = table_id(table)
        return {"status": "SUCCESS", "cost_table": table, "negative_traces": response["negative_traces"],
                "seconds": response["seconds"], "wall_seconds": response["wall_seconds"]}

    def compile_candidate(proposal, state):
        candidate = state["candidates"][proposal["arguments"]["candidate_id"]]
        by_site = {s["id"]: {c["id"]: c for c in s["candidates"]} for s in candidate["problem"]["sites"]}
        chosen = {context.sites[s]["node"]: by_site[s][c] for s, c in candidate["allocation"].items()}
        response = worker.call("compile", tool_folder(run_root, proposal), {
            **cache, "weight_formats": {n: c["weight_format"] for n, c in chosen.items()},
            "activation_formats": {n: c["activation_format"] for n, c in chosen.items()},
            **pool_payload(candidate_pool(state, candidate)), **version_payload(state)}, limit["compile"])
        return {"status": "SUCCESS", "backend": "ONNX_MLIR_NATIVE", "artifact_kind": "native_library",
                **{k: response[k] for k in ("verified", "library", "library_bytes", "constants_bytes", "compile_seconds",
                                            "pass_warnings", "smoke", "node_formats_env_sha256", "weight_per_channel",
                                            "artifact_note")}, "prerounded": response.get("prerounded"),
                "artifact_sha256": response.get("artifact_sha256"), "model_key": response.get("model_key"),
                "quantizer_id": candidate_pool(state, candidate)["quantizer_id"],
                "wall_seconds": response["wall_seconds"]}

    def evaluate(proposal, state):
        candidate = state["candidates"][proposal["arguments"]["candidate_id"]]
        response = worker.call("evaluate", tool_folder(run_root, proposal), {
            "split": "validation", "library": candidate["compile_report"]["library"], "chunks": eval_chunks,
            "artifact_sha256": candidate["compile_report"].get("artifact_sha256"),
            "timeout_seconds": limit["evaluate"]}, limit["evaluate"] + 60)
        return {"status": "SUCCESS", "value": response["metrics"][metric], "metric": metric,
                "dataset_id": context.dataset("validation")["id"], "n": response["n"], "targets": response["targets"],
                "metrics": response["metrics"], "standard_errors": response["standard_errors"],
                "wall_seconds": response["wall_seconds"], "per_window": response["per_window"],
                "paired": paired_window_differences(response["per_window"], context.dataset("validation")["id"],
                                                    state["candidates"], exclude=proposal["arguments"]["candidate_id"])}

    n_val = context.dataset("validation")["size"]
    tools = {
        "PROPOSE_CANDIDATE": Tool(
            propose, {"tool_calls": 1}, "REAL", ("weight_formats", "activation_formats", "activation",
                                                 "weight_granularity"),
            precheck=propose_check, commit="pool", min_seconds=5,
            seconds_fn=lambda proposal: RANGE_SECONDS if calibrating(proposal) else 5,
            description=(f"Register a candidate pool: every projection may use each weight format in weight_formats "
                         f"({list(INT_FORMATS)} symmetric with one scale per output channel, or per tensor with "
                         f"weight_granularity PER_TENSOR (default PER_CHANNEL), or posit p<N>e<ES> of "
                         f"{grid_text(NATIVE_POSIT_FORMATS)}, shorthand for the full names, e.g. p4e0-3 = p4e0, p4e1, p4e2, p4e3; "
                         f"nearest; default {DEFAULT_WEIGHTS}) with each activation "
                         f"format in activation_formats ({list(INT_ACTIVATION_FORMATS)} on the pool's activation "
                         f"quantizer, the same posits, or f16 half; default {DEFAULT_ACTIVATIONS}) for the projection's "
                         f"input and output. p<N>e<ES> is unscaled posit<N,ES> (N bits, ES exponent bits): the same N with "
                         f"another ES is another format (other values, same bits). Candidate ids: the weight format, "
                         f"+activation unless int8 (e.g. int4+p8e1). Every new format costs USE_BC native statistics "
                         f"once (later pools with the same ranges reuse them). {activation_doc}.")),
        "DIAGNOSE_RISK": Tool(
            diagnose, {"tool_calls": 1}, "REAL", ("activation_samples",), precheck=diagnose_check, commit="evidence",
            description=(f"Per-projection statistics: weight share, outlier output channels, relative weight "
                         f"quantization error at int4/6/8, baseline activation ranges, SwiGLU block membership (reads "
                         f"the 3 GB of weights: about 1-3 min); with activation_samples (one of {list(choices)}) also "
                         f"each projection's input and output activations on that many calibration windows: per-channel "
                         f"max |x| spread, zero fraction and magnitudes (median and 99.9th percentile of the nonzero "
                         f"|x|, absmax / p99.9; PyTorch FP32, about 1 min more).")),
        "USE_BC": Tool(
            bc, {"tool_calls": 1}, "REAL", ("calibration_samples", "pool_id"), precheck=bc_check, commit="cost_table",
            nominal_seconds=bc_seconds, min_seconds=BC_REUSE_SECONDS,
            description=(f"Cost table of the native BC estimator (B + C) for every projection and candidate of pool_id "
                         f"(default: active pool), on the first calibration_samples (one of {list(choices)}) calibration "
                         f"windows. {BC_DEFINITION}. Charged "
                         + " / ".join(str(BC_FRESH_SECONDS.get(c, max(BC_FRESH_SECONDS.values()))) for c in choices)
                         + f" tool_seconds for {' / '.join(map(str, choices))} windows; {BC_REUSE_SECONDS} when this "
                         f"run already priced every format of the pool at the same windows, model version, activation "
                         f"ranges and symmetry (e.g. the same formats with another weight rounding or granularity).")),
        "REQUEST_COMPILE": Tool(
            compile_candidate, {"tool_calls": 1}, "REAL", ("candidate_id",),
            description="Native onnx-mlir build of the candidate and a finite-NLL smoke window (about 3-5 min)."),
        "FULL_EVAL": Tool(
            evaluate, {"tool_calls": 1, "full_evaluations": 1}, "REAL", ("candidate_id",),
            description=(f"Next-token NLL of a compiled candidate on the {n_val} selection-validation windows (the "
                         f"objective; also PPL and top-1). About {max(1, n_val // 8)} min.")),
    }
    if gpu_worker is not None:
        tools["USE_SQNR"] = Tool(
            sqnr, {"tool_calls": 1}, "REAL", ("calibration_samples", "pool_id"), precheck=sqnr_check, commit="cost_table",
            description=(f"SQNR cost table for every projection and candidate of pool_id (default: active pool) on "
                         f"the first calibration_samples (one of {list(choices)}) calibration windows. "
                         f"{SQNR_DEFINITION}. Prices posit (up to {TORCH_POSIT_MAX_BITS} bits) and f16 activations "
                         f"too. About 5-10 min at 10 windows and 9 candidates per projection (GPU); the time grows "
                         f"with the candidates."))
        tools["OS_PLUS"] = Tool(
            os_plus, {"tool_calls": 1}, "REAL", ("weight_format", "activation_format", "calibration_samples"),
            precheck=os_plus_check,
            commit="model",
            description=("OS+ without the shift (the projections have no bias to absorb one): for the input of each "
                         "targeted projection's group (a layer's q/k/v input, gate/up input, o_proj input or down_proj "
                         "input; targeting one member transforms the shared input of all), a channel scale "
                         "s = max(1, max|x| / t) with t chosen over quantiles by the output error of the group at "
                         "activation_format inputs (int8 default, or p8e1) and weight_format weights (default int8); "
                         "folded exactly into the RMSNorm weight, the v_proj rows or the up_proj rows. Checks FP32 "
                         "equivalence and creates a new model version with its own min/max ranges: earlier pools, "
                         "tables and candidates no longer apply; NONE returns to the original model. About 3-6 min "
                         "(GPU)."))
        tools["PREVIEW_POOL"] = Tool(
            preview, {"tool_calls": 1, "backend_calls": 1}, "REAL", ("pool_id", "calibration_samples"),
            precheck=preview_check, commit="cost_table", methods=("SQNR",), seconds_fn=preview_seconds,
            min_seconds=preview_seconds({"arguments": {"calibration_samples": choices[0]}}),
            description=(f"Preview a candidate pool (pool_id, default the active pool): its SQNR cost table on the "
                         f"first calibration_samples (one of {list(choices)}, default {choices[0]}) calibration "
                         f"windows, reused when this run already has one pricing every candidate of the pool on the "
                         f"same windows, and one MILP at the hard constraints. preview.objective is the best "
                         f"allocation's predicted damage per calibration window (logit squared error summed over "
                         f"projections, divided by the windows): the same unit for every pool and window count, so "
                         f"pools with different quantizers (rounding, granularity, activation ranges) can be compared "
                         f"by it (lower is better). The table is registered like USE_SQNR's (posit of at most "
                         f"{TORCH_POSIT_MAX_BITS} bits); no candidate is registered. About "
                         f"{math.ceil(PREVIEW_SECONDS_PER_WINDOW * choices[0] / 60)} min at {choices[0]} windows and "
                         f"9 candidates per projection (GPU); the time grows with the windows and candidates."))
        tools["USE_HAWQ"] = Tool(
            hawq, {"tool_calls": 1}, "REAL", ("calibration_samples", "hutchinson_probes", "pool_id"),
            precheck=hawq_check, commit="cost_table",
            description=(f"HAWQ cost table (weights only) for a pool of INT weights with int8 activations only, on "
                         f"the first calibration_samples ({list(choices)}) windows with hutchinson_probes "
                         f"({list(HUTCHINSON_PROBES)}, default 100). {HAWQ_DEFINITION}; Tr(H_W) is negative where H is "
                         f"indefinite, and a negative cost favours quantizing that projection. About 6 / 13 / 26 min "
                         f"for 50 / 100 / 200 probes (GPU)."))
    tools["QUANTIZE_CANDIDATE"] = Tool(
        quantize, {"tool_calls": 1}, "REAL",
        ("weight_formats", "activation_formats", "activation", "weight_granularity", "rounding", "rounding_scope",
         "calibration_samples", "seed"),
        precheck=quantize_check, commit="pool", seconds_fn=quantize_seconds,
        min_seconds=min(STOCHASTIC_SECONDS, ADAROUND_MIN_SECONDS),
        description=(f"Like PROPOSE_CANDIDATE (INT weight formats only), but every projection's weights get another "
                     f"rounding (rounding, default ADAROUND). STOCHASTIC: each weight rounded up with probability equal "
                     f"to its fractional part on the nearest quantizer's per-output-channel grid, at every INT format "
                     f"of the pool (seed, default 0); unbiased, with a larger expected squared error than nearest; "
                     f"about {STOCHASTIC_SECONDS // 60} min (CPU), no calibration data. ADAROUND: layer-local AdaRound "
                     f"for the INT formats up to int{ADAROUND_MAX_BITS} (higher formats keep nearest), on its FP32 "
                     f"inputs over the first calibration_samples ({list(choices)}, default {n_cal}) calibration "
                     f"windows. The pool's estimators and compiles use these weights (USE_BC reuses this run's native "
                     f"statistics of the same formats and windows). BC's weight term is per output channel and "
                     f"ignores the input correlations AdaRound exploits, so it can rate AdaRound weights below nearest "
                     f"ones; SQNR measures them end to end. ADAROUND takes about {ADAROUND_SECONDS_PER_FORMAT // 60} "
                     f"min (GPU) per INT weight format of at most {ADAROUND_MAX_BITS} bits in weight_formats "
                     f"({', '.join(ADAROUND_FORMATS)}): int4 + int6 about {2 * ADAROUND_SECONDS_PER_FORMAT // 60} min; "
                     f"the call holds that many tool_seconds. rounding_scope (optional) {group_doc}: only those "
                     f"projections get the rounding, the others keep nearest (ADAROUND time in proportion to their "
                     f"weights, at least {ADAROUND_MIN_SECONDS // 60} min). {activation_doc}.")
        + ("" if gpu_worker is not None else " ADAROUND is unavailable (no GPU worker)."))
    tools.update(search_tools(n_sites=len(context.sites), max_solver_seconds=max_solver_seconds))
    for name, tool in tools.items():
        tool.seconds_hint = SECONDS_HINT.get(name, 60)
    if gpu_worker is None:                              # STOCHASTIC only
        tools["QUANTIZE_CANDIDATE"].seconds_hint = STOCHASTIC_SECONDS + RANGE_SECONDS
    unknown = set(disabled_tools) - set(tools)
    if unknown:
        raise ContractError("CONFIG_INVALID", f"cannot disable unregistered tools {sorted(unknown)}")
    return {name: tool for name, tool in tools.items() if name not in disabled_tools}


def lm_check_evaluator(context: LMContext, worker: LMWorker, *, splits=("validation", "test"), chunks: int = 8,
                       timeout: float = 7200) -> dict:
    """Context-level check before any run: the streamed evaluator on an FP32 native build against the HF PyTorch
    checkpoint on the same windows. Written next to the context (not one of its hashed files) and never shown to
    the agents."""
    target = context.root / "evaluator_check.json"
    if target.exists():
        raise ContractError("RUN_EXISTS", f"{target} exists")
    response = worker.call("evaluator_check", context.root / "evaluator_check_work", {
        "splits": list(splits), "chunks": chunks, "timeout_seconds": timeout, "cache_dir": str(context.root / "cache")},
        timeout + 3600)
    report = {"hidden_from_agents": True, "context_sha256": _sha(context.root / "context.json"),
              **{k: response[k] for k in ("splits", "fp32_build_seconds", "pass_warnings", "definition")},
              "wall_seconds": response["wall_seconds"]}
    target.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return report


def lm_evaluate_test(context: LMContext, run_dir, worker: LMWorker, *, chunks: int = 8, timeout: float = 7200) -> dict:
    """After a run ends: the incumbent on the held-out test windows (once)."""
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
    response = worker.call("evaluate", run_dir / "test_eval", {
        "split": "test", "library": candidate["compile_report"]["library"], "chunks": chunks,
        "artifact_sha256": candidate["compile_report"].get("artifact_sha256"),
        "timeout_seconds": timeout}, timeout + 60)
    report = {"run_status": state["status"], "incumbent": state["incumbent"], "allocation": candidate["allocation"],
              "resources": {k: candidate["search_report"].get(k) for k in ("size_bytes", "bops")},
              "constraints": state["config"]["constraints"], "dataset_id": context.dataset("test")["id"],
              "n": response["n"], "targets": response["targets"], "metrics": response["metrics"],
              "standard_errors": response["standard_errors"], "validation_quality": candidate["quality"],
              "per_window": response["per_window"]}
    (run_dir / "test_report.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return report


def run_lm(context: LMContext, output, policy_backend, model: dict, worker: LMWorker, *, point: str = "knee",
           budgets: dict | None = None, variant: str = "FOUR_AGENT", llm_ledger=None, context_settings=None,
           **tool_options) -> dict:
    """context_settings: the run's agentic-mpq-context/1 section (None: FULL, as before)."""
    from .runtime import Runtime
    from .storage import ArtifactStore
    try:
        import scipy.optimize  # noqa: F401
    except ImportError as error:
        raise ContractError("DEPENDENCY_MISSING", "SOLVE_MILP needs SciPy: run with the onnx-mlir venv python") from error
    out = Path(output).resolve()
    if (out / "state.json").exists():
        raise ContractError("RUN_EXISTS", "Run already exists; use a new output directory")
    store = ArtifactStore(out)
    graph_ref = store.put(context.graph)
    store.write("context_ref.json", {"context_dir": str(context.root), "context_sha256": _sha(context.root / "context.json"),
                                     "resource_point": point, "metric": "nll"})
    config = context.experiment_config(point=point, budgets=budgets, variant=variant)
    if context_settings is not None:
        config["context"] = dict(context_settings)
    runtime = Runtime(config, store, lm_tools(context, out, worker, **tool_options), set(context.allocation_sites),
                      model=model, evidence={"graph": graph_ref})
    if llm_ledger is not None:
        llm_ledger.account = runtime
    return runtime.run(policy_backend)
