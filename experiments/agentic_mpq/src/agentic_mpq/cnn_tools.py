"""Real agent tools for CNN weight mixed precision on the onnx-mlir native pipeline (ResNet18 first).

The default setting is the one of the CNN baseline comparison (onnx-mlir-layer-tune/experiments/
mixed_precision/run_cnn_baselines.py), so agent results can be put next to BC / SQNR / HTQ / HAWQ at
the same caps:

- sites: every Conv / Gemm weight; the first convolution and the classifier are fixed at INT8;
- weights: symmetric per-output-channel INT (int4..int8 offered), nearest rounding by default;
- activations of every weight node's input and output: INT8 per-tensor; by default affine with the
  baseline's fixed ranges (the legacy quantizer). The Quantization Policy can choose a symmetric
  quantizer and calibrated ranges (MINMAX / PERCENTILE / MSE / KL), STOCHASTIC or ADAROUND weight
  rounding, and the OS+ transformation of convolution inputs (a new model version);
- resources: weight bytes and BOPs = MACs x weight bits x 8 over all weight nodes;
- data: calibration "pool" = prefix of the baselines' calibration pool (BC / SQNR), calibration "wide"
  = random training images of many classes (ranges, AdaRound, OS+); validation (agent selection) and
  held-out test = one fixed split of the baselines' never-used ImageNet validation shard.

``prepare_context`` (once, outside a run) writes the context directory. ``cnn_tools`` returns the
Runtime tools; numerical work runs ``mpq_worker.py`` in its own process (onnx-mlir venv; AdaRound and
the OS+ search in the GPU venv) and its own new folder under ``<run>/tool_runs``. Arguments are
checked in ``precheck``, before the Runtime charges any budget.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from .contracts import ContractError, digest
from .problems import build_problem, pool_id, table_id
from .common_tools import apply_prompt_profile, check_run_context, search_tools
from .formats import FORMAT_BITS as ALL_FORMAT_BITS, INT_FORMATS, NAMING_NOTE, NATIVE_POSIT_FORMATS, \
    POSIT_LUT_MAX_BITS, POSIT_MECHANISM, format_list_error, grid_text, is_posit
from .runtime import Tool
from .tools import solve_allocation

SRC = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("mpq_worker.py")
FORMAT_BITS = {f: b for f, b in ALL_FORMAT_BITS.items() if f in INT_FORMATS or is_posit(f)}
# unscaled posit<N,ES> (nearest), every (N, ES) of the native posit runtime: the same N with another ES is another
# format (formats.py)
POSIT_FORMATS = NATIVE_POSIT_FORMATS
CAP_FIELDS = {"max_size_bytes": "size_bytes", "max_bops": "bops"}     # hard cap -> candidate resource field
ACTIVATION_BITS = 8
INT_ACTIVATION_FORMATS = ("int4", "int6", "int8")
ACTIVATION_FORMATS = INT_ACTIVATION_FORMATS + POSIT_FORMATS          # posit activations need no range
# Which estimators price which format family here (the backend's facts; run_facts number_formats lists those of the
# experiment's tools): onnxruntime simulates INT activations only, so posit activations are priced by USE_BC's native
# activation term alone; USE_HAWQ and STOCHASTIC / ADAROUND rounding take INT weights only.
SCORING = {"int_weights": ["USE_SQNR", "USE_BC", "USE_OUTPUT_KL", "USE_RECON_MSE", "USE_HAWQ", "PREVIEW_POOL"],
           "posit_weights": ["USE_SQNR", "USE_BC", "USE_OUTPUT_KL", "USE_RECON_MSE", "PREVIEW_POOL"],
           "int_activations": ["USE_SQNR", "USE_BC", "USE_OUTPUT_KL", "USE_RECON_MSE", "PREVIEW_POOL"],
           "posit_activations": ["USE_BC"]}


def number_formats_spec() -> dict:
    """The formats this model and backend execute, which estimators score each family, and how posit is computed
    (the Runtime adds what the run's pools and cost tables have used: Runtime.number_formats)."""
    return {
        "note": ("Weight and activation formats of this model on the native onnx-mlir backend. posit p<N>e<ES> is "
                 "unscaled posit<N,ES> (N bits, ES exponent bits, nearest): the same N with another ES is another "
                 "format with other values and costs the same bits, so each is its own candidate. Formats listed "
                 "under tried were in a pool; scored_by names the cost tables that priced them."),
        "weights": {"int": list(INT_FORMATS), "posit": grid_text(POSIT_FORMATS)},
        "activations": {"int": list(INT_ACTIVATION_FORMATS), "posit": grid_text(POSIT_FORMATS)},
        "naming": NAMING_NOTE,
        "posit_vs_int": POSIT_MECHANISM,
        "scoring": SCORING,
        "posit_execution": (f"weights: Universal's rounding folded at compile time (a table up to "
                            f"{POSIT_LUT_MAX_BITS} bits, direct conversion above); activations: an inlined table "
                            f"up to {POSIT_LUT_MAX_BITS} bits, the posit runtime above"),
        "weight_formats": list(INT_FORMATS) + list(POSIT_FORMATS),
        "activation_formats": list(ACTIVATION_FORMATS)}


def _format_order(fmt):
    """Bits first, then the name: a fixed order also between equally wide formats (int8 / p8e0 / p8e1)."""
    return FORMAT_BITS[fmt], fmt


def candidate_id(weight_format, activation_format="int8"):
    """Candidate ids: the weight format for INT8 activations (the baselines' setting), else weight+activation."""
    return weight_format if activation_format == "int8" else f"{weight_format}+{activation_format}"
CONTEXT_VERSION = "agentic-mpq-cnn-context/0.1"
COST_UNITS = {"BC": "bc_native_weight_curvature", "SQNR": "logit_squared_error_sum",
              "OUTPUT_KL": "logit_kl_nats_sum", "RECON_MSE": "layer_output_squared_error_sum",
              "HAWQ": "hessian_trace_per_param_times_weight_error"}
DEFINITIONS = {
    "BC": "sum_c mean(g^2)_c ||dW_c||^2 of the site's weight at the candidate format (with the pool's rounding), "
          "every other site FP32 (onnx-mlir native gradient statistics)",
    "SQNR": "sum over calibration images of ||logits(site at candidate format with the pool's rounding, its "
            "activations INT8 with the pool's ranges, rest FP32) - logits_FP32||^2 (onnxruntime simulation)",
    "BC_ACT": "B + C: the weight term B of the site's weight at the candidate's weight format plus the activation "
              "term C = sum over its input and output points of the per-channel gradient-weighted activation "
              "quantization error at the candidate's activation format with the pool's ranges, every other site FP32 "
              "(onnx-mlir native gradient and error statistics)",
    "OUTPUT_KL": "sum over calibration images of KL(softmax(logits_FP32) || softmax(logits with the site at the "
                 "candidate format, rest FP32)) (onnxruntime simulation)",
    "RECON_MSE": "sum over calibration images of the squared error of the site's own INT8-quantized output tensor "
                 "with the site at the candidate format, rest FP32: local, ignores downstream propagation",
    "HAWQ": "HAWQ-v2 style: mean Hutchinson trace (Rademacher probes, GPU) of the cross-entropy Hessian of the "
            "site's weight / #params x ||Q(W) - W||^2 with the pool's rounding; on the exported model, whose "
            "convolution weights have BatchNorm folded in (the baselines' HAWQ used the unfolded PyTorch model)",
}
SYMMETRIES = ("AFFINE", "SYMMETRIC")
HUTCHINSON_PROBES = (50, 100, 200)
RANGE_METHODS = ("BASELINE_FIXED", "MINMAX", "PERCENTILE", "MSE", "KL")
ROUNDINGS = ("NEAREST", "STOCHASTIC", "ADAROUND")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class Worker:
    """Runs one worker op in a fresh process and a new folder; a timeout kills the whole process group."""

    def __init__(self, python: str | Path, mixed_precision_dir: str | Path, *, model: str = "resnet18",
                 context_dir: str | Path | None = None, script: str | Path | None = None):
        self.python = Path(os.path.abspath(python))      # keep venv symlinks (see LegacyBaselineAdapter)
        self.script = Path(script).resolve() if script else None      # None: mpq_worker.py (WORKER at call time)
        self.mixed = Path(mixed_precision_dir).resolve()
        self.model = model
        self.context_dir = Path(context_dir).resolve() if context_dir else None
        if not self.python.is_file():
            raise ContractError("CONFIG_INVALID", f"worker python does not exist: {self.python}")
        if not (self.mixed / "run_cnn_baselines.py").is_file():
            raise ContractError("CONFIG_INVALID", f"not the mixed_precision folder: {self.mixed}")

    def call(self, op: str, work_dir: str | Path, payload: dict, timeout: float) -> dict:
        work = Path(work_dir).resolve()
        work.mkdir(parents=True, exist_ok=False)          # never rerun into an existing tool folder
        request = {"op": op, "model": self.model, "mixed_precision_dir": str(self.mixed), "agentic_src": str(SRC),
                   "context_dir": str(self.context_dir) if self.context_dir else payload.get("context_dir"),
                   "work_dir": str(work), **payload}
        (work / "request.json").write_text(json.dumps(request, indent=1, allow_nan=False) + "\n")
        started = time.monotonic()
        with open(work / "stdout.log", "w") as out, open(work / "stderr.log", "w") as err:
            process = subprocess.Popen([str(self.python), str(self.script or WORKER), str(work / "request.json"),
                                        str(work / "response.json")], cwd=work, stdout=out, stderr=err,
                                       start_new_session=True)
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise ContractError("TOOL_TIMEOUT", f"{op} exceeded {timeout:.0f} s (logs in {work})")
        response_path = work / "response.json"
        if not response_path.exists():
            raise ContractError("TOOL_FAILED", f"{op} wrote no response (exit {process.returncode}; logs in {work})")
        response = json.loads(response_path.read_text())
        if response.get("status") != "SUCCESS":
            raise ContractError("TOOL_FAILED", f"{op}: {response.get('error')}: {str(response.get('message'))[-600:]}")
        response["wall_seconds"] = time.monotonic() - started
        return response


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #
def prepare_context(output: str | Path, worker: Worker, *, validation_images: int, calibration_images: int,
                    split_seed: int, wide_calibration_images: int = 0, caps_path: str | Path | None = None,
                    timeout: float = 1800) -> dict:
    out = Path(output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ContractError("RUN_EXISTS", "Context directory must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    response = worker.call("prepare_context", out / "prepare", {
        "context_dir": str(out), "validation_images": validation_images, "calibration_images": calibration_images,
        "split_seed": split_seed, "wide_calibration_images": wide_calibration_images,
        **({"caps_path": str(Path(caps_path).resolve())} if caps_path else {})}, timeout)
    names = ["graph.json", "ranges.json", "baseline_reference.json"] + [
        f"{s}_{k}.npy" for s in ("calibration", "validation", "test") for k in ("inputs", "labels")]
    if wide_calibration_images:
        names.append("wide_calibration_manifest.json")
    files = {name: {"path": name, "sha256": _sha(out / name)} for name in sorted(names)}
    datasets = {}
    for split, content in response["datasets"].items():
        ids = content["sample_ids"]
        datasets[split] = {"id": f"{worker.model}:{split}:" + digest(ids)[:12], "sample_ids": ids,
                           "indices": content["indices"], "size": len(ids),
                           **{k: content[k] for k in ("subsets", "wide_classes") if k in content}}
    context = {"schema_version": CONTEXT_VERSION, "model": response["model"], "baseline_run": response["baseline_run"],
               "split_seed": split_seed, "sites": response["sites"], "datasets": datasets,
               "resource_points": response["resource_points"], "int8_reference": response["int8_reference"],
               "R_min": response["R_min"], "activation_ranges_source": response["activation_ranges_source"],
               "eval_manifest_sha256": response["eval_manifest_sha256"],
               "pool_manifest_sha256": response["pool_manifest_sha256"], "files": files,
               "weight_formats_offered": sorted(FORMAT_BITS, key=_format_order),
               "default_weight_formats": ["int4", "int6", "int8"],
               "notes": ["baseline_reference.json is for reports only; it is never shown to the agents",
                         "calibration subset 'pool' is a prefix of a 10-class training-image pool (the baselines' "
                         "choice, used by BC / SQNR); subset 'wide' holds random training images of the locally "
                         "available train shards (ranges, AdaRound, OS+)"]}
    (out / "context.json").write_text(json.dumps(context, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return context


class CNNContext:
    def __init__(self, path: str | Path, *, verify_files: bool = True):
        self.root = Path(path).resolve()
        self.data = json.loads((self.root / "context.json").read_text())
        if self.data.get("schema_version") != CONTEXT_VERSION:
            raise ContractError("CONFIG_INVALID", "unknown context schema")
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

    def subset_size(self, name):
        subsets = self.dataset("calibration").get("subsets")
        if subsets is None:                              # contexts without subsets: one calibration set
            return self.dataset("calibration")["size"]
        if name not in subsets:
            return 0
        start, end = subsets[name]
        return end - start

    def constraints(self, point: str) -> dict:
        caps = self.data["resource_points"][point]
        return {"max_size_bytes": caps["max_weight_bytes"], "max_bops": caps["max_bops"]}

    def reference_quality(self):
        """The unquantized model on the validation split (fp32_validation.json beside the context), or None."""
        path = self.root / "fp32_validation.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("dataset_id") != self.dataset("validation")["id"] or \
                data.get("model_onnx_sha256") != self.data["model"]["onnx_sha256"]:
            raise ContractError("CONTEXT_MISMATCH", "fp32_validation.json belongs to another split or model")
        return {"model": "FP32 (unquantized)", "dataset_id": data["dataset_id"], "n": data["n"],
                "metrics": data["metrics"], "standard_errors": data.get("standard_errors"), "backend": data["backend"]}

    def timing_profile(self):
        """The measured tool times of this model on this machine (timing_profile.json beside the context, written by
        check-cnn-context), or None: the tools then hold their fixed seconds (measured on ResNet18). It must match the
        model. holds: calibration (a full range calibration), adaround_per_format (AdaRound of every weight at one
        format), hawq_fixed / hawq_per_probe at 10 and 64 samples (interpolated between)."""
        path = self.root / "timing_profile.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("schema") != TIMING_SCHEMA or data.get("model_onnx_sha256") != self.data["model"]["onnx_sha256"]:
            raise ContractError("CONTEXT_MISMATCH", "timing_profile.json belongs to another model or schema")
        holds = data["holds"]
        missing = {"calibration", "adaround_per_format", "hawq_fixed", "hawq_per_probe"} - set(holds)
        if missing:
            raise ContractError("CONTEXT_MISMATCH", f"timing_profile.json lacks holds {sorted(missing)}")
        return data

    def preview_reference(self, point: str):
        """The default quantizer's PREVIEW_POOL objective at this resource point (default_preview.json beside the
        context: measured once, deterministic), or None. It must match the model, calibration split, caps, default
        weight formats and activation ranges of this context."""
        path = self.root / "default_preview.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("model_onnx_sha256") != self.data["model"]["onnx_sha256"] or \
                data.get("calibration_dataset_id") != self.dataset("calibration")["id"] or \
                data.get("ranges_sha256") != self.data["files"]["ranges.json"]["sha256"] or \
                data.get("weight_formats") != list(self.data["default_weight_formats"]):
            raise ContractError("CONTEXT_MISMATCH", "default_preview.json belongs to another model, calibration, ranges "
                                                    "or default formats")
        entry = (data.get("points") or {}).get(point)
        if entry is None:
            return None
        if entry.get("constraints") != self.constraints(point):
            raise ContractError("CONTEXT_MISMATCH", f"default_preview.json point {point} has other caps")
        return {"quantizer": "experiment default (PROPOSE_CANDIDATE without arguments): weight formats "
                             f"{'/'.join(data['weight_formats'])}, NEAREST rounding, PER_CHANNEL weights, int8 AFFINE "
                             "activations on BASELINE_FIXED ranges",
                "preview_objective": entry["preview_objective"], "calibration_samples": entry["calibration_samples"],
                "unit": entry["unit"], "source": entry["source"],
                # run_facts.quantizer_settings of that pool (what a new pool's changes_vs is read against)
                "settings": {"weight_rounding": "NEAREST", "weight_granularity": "PER_CHANNEL",
                             "activation_symmetry": "AFFINE", "activation_range_method": "BASELINE_FIXED",
                             "model_transform": "NONE", "weight_formats": sorted(data["weight_formats"]),
                             "activation_formats": ["int8"], "weight_format_family": ["INT"],
                             "activation_format_family": ["INT"]}}

    def experiment_config(self, *, point: str, metric: str = "top1", min_improvement: float = 0.0,
                          budgets: dict | None = None, variant: str = "FOUR_AGENT", prompt_profile: str | None = None) -> dict:
        if metric not in ("top1", "loss"):
            raise ContractError("CONFIG_INVALID", "metric must be top1 or loss")
        unified = prompt_profile in (None, "0.42", "0.41", "0.40")
        layered = prompt_profile in (None, "0.42", "0.41")
        direct = prompt_profile in (None, "0.42")
        return apply_prompt_profile(self._experiment_config(point, metric, min_improvement, budgets, variant, unified,
                                                            layered, direct), prompt_profile)

    def _experiment_config(self, point, metric, min_improvement, budgets, variant, unified=True, layered=True,
                           direct=True) -> dict:
        preview = self.preview_reference(point)
        if preview and layered:                       # 0.41: the default quantizer has no range overrides
            preview["settings"]["activation_range_overrides"] = []
        return {
            "execution_mode": "REAL", "variant": variant, "metric": metric, "execution_backend": "ONNX_MLIR_NATIVE",
            "experiment_context": {
                "model_family": "cnn", "model": self.model, "task": "ImageNet image classification",
                "metric_definition": "top1: validation top-1 accuracy (higher is better)" if metric == "top1" else
                                     "loss: validation mean cross-entropy (lower is better)",
                "calibration": "subset 'pool': prefix of a 10-class training-image pool; subset 'wide': random "
                               "training images of many classes",
                "sites": "every Conv / Gemm weight; the first convolution and the classifier are fixed at INT8"},
            "metric_direction": "max" if metric == "top1" else "min", "min_improvement": min_improvement,
            "auto_diagnose_before_quantizer": True,
            # the activation statistics too (the smallest wide sample): magnitudes and stretched ranges are evidence
            # for the activation range method and format family from the first observation on
            **({"auto_diagnose_arguments": {"activation_samples": wide[0]}}
               if (wide := [n for n in (256, 512, 1024) if n <= self.subset_size("wide")]) else {}),
            "accept_min_paired_sigmas": 1.0,
            "noise_paired_sigmas": 2.0,
            "auto_preview_pools": True,
            # 0.42 (agents only: run_cnn drops both for a rule policy): a pool's auto preview registers its MILP
            # allocation as a candidate, and PROPOSE_CANDIDATE without base_pool_id starts from the incumbent's pool
            **({key: True for key in AGENT_ONLY_CONFIG} if direct else {}),
            "run_facts": run_facts_spec(unified=unified, layered=layered, direct=direct),
            # 0.40: PROPOSE_CANDIDATE builds any quantizer, optionally from a base pool (prompt texts, changes_vs)
            **({"pool_base": True} if unified else {}),
            "number_formats": number_formats_spec(),
            "stop_review": True,
            "search_review": True,
            # 0.39: a search / compile / validation of a pool previewed >= 3x the best previewed pool is reviewed once
            "preview_review": {"ratio": 3.0},
            **({"preview_reference": preview} if preview else {}),
            **({"reference_quality": reference} if (reference := self.reference_quality()) else {}),
            "constraints": self.constraints(point), "resource_point": point,
            "allocation_sites": self.allocation_sites,
            "budgets": budgets or {"max_agent_steps": 40, "max_local_steps": 8, "max_walltime_seconds": 7200,
                                   "resources": {"tool_calls": 24, "backend_calls": 8, "full_evaluations": 6,
                                                 "llm_micro_usd": 3_000_000, "tool_seconds": 5400}},
            "datasets": {s: {"id": self.dataset(s)["id"], "sample_ids": self.dataset(s)["sample_ids"]}
                         for s in ("calibration", "validation", "test")},
        }


def run_facts_spec(*, unified: bool = True, layered: bool = True, direct: bool = True) -> dict:
    """run_facts for the Coordinator: the paths to a new validated candidate (agent steps: each delegation about three,
    compile one, ACCEPT one) and how a pool's quantizer settings are read (Runtime.run_facts). unified (0.40): one
    pool tool for every rounding; else (0.39) PROPOSE_CANDIDATE for nearest and QUANTIZE_CANDIDATE. direct (0.42):
    the auto preview registers the new pool's candidate, so the path needs no RUN_SEARCH."""
    tail = ["SOLVE_MILP", "REQUEST_COMPILE", "FULL_EVAL"]
    spec = run_facts_spec_039(tail)
    if unified:
        spec["paths"] = {"new_pool_via_PROPOSE_CANDIDATE": {
            "tools": ["PROPOSE_CANDIDATE"] + tail, "optional_tools": ["PREVIEW_POOL"], "steps": 11,
            "kind": "new_quantizer",
            "note": "TUNE_QUANTIZER (any weight rounding, granularity, activation range method, symmetry or bits; "
                    "base_pool_id changes only the given settings of a registered pool; auto preview), RUN_SEARCH, "
                    "compile, FULL_EVAL, ACCEPT (tool_seconds of the dearest call)"},
            "another_allocation_from_an_existing_pool": spec["paths"]["another_allocation_from_an_existing_pool"]}
        if direct:
            spec["paths"]["new_pool_via_PROPOSE_CANDIDATE"].update(
                tools=["PROPOSE_CANDIDATE", "REQUEST_COMPILE", "FULL_EVAL"], steps=8,
                note="TUNE_QUANTIZER (any weight rounding, granularity, activation range method, symmetry or bits; "
                     "base_pool_id changes only the given settings of a registered pool, by default the incumbent's; "
                     "the auto preview registers the pool's MILP allocation as a candidate), compile, FULL_EVAL, "
                     "ACCEPT (tool_seconds of the dearest call); a search only for another allocation")
        del spec["quantizer_settings"]["weight_rounding"]["requires_tool"]
    if layered:                    # 0.41: the per-group range methods (activation.overrides), one setting
        spec["quantizer_settings"]["activation_range_overrides"] = {"path": ["activation", "overrides"], "default": []}
    return spec


def run_facts_spec_039(tail) -> dict:
    return {
        "paths": {
            "new_pool_via_PROPOSE_CANDIDATE": {
                "tools": ["PROPOSE_CANDIDATE"] + tail, "optional_tools": ["PREVIEW_POOL"], "steps": 11,
                "kind": "new_quantizer",
                "note": "TUNE_QUANTIZER (nearest weight rounding; any weight granularity, activation range method, "
                        "symmetry or bits; auto preview), RUN_SEARCH, compile, FULL_EVAL, ACCEPT"},
            "new_pool_via_QUANTIZE_CANDIDATE": {
                "tools": ["QUANTIZE_CANDIDATE"] + tail, "optional_tools": ["PREVIEW_POOL"], "steps": 11,
                "kind": "new_quantizer",
                "note": "the same with STOCHASTIC or ADAROUND weight rounding (tool_seconds of the dearest call)"},
            "another_allocation_from_an_existing_pool": {
                "tools": tail, "steps": 8, "kind": "allocation",
                "note": "RUN_SEARCH on a pool that has a cost table, compile, FULL_EVAL, ACCEPT"},
        },
        "quantizer_settings": {
            "weight_rounding": {"path": ["weight", "rounding"], "default": "NEAREST", "values": list(ROUNDINGS),
                                "requires_tool": {"STOCHASTIC": "QUANTIZE_CANDIDATE", "ADAROUND": "QUANTIZE_CANDIDATE"}},
            "weight_granularity": {"path": ["weight", "granularity"], "default": "PER_CHANNEL",
                                   "values": ["PER_CHANNEL", "PER_TENSOR"]},
            "activation_symmetry": {"path": ["activation", "symmetry"], "default": "AFFINE", "values": list(SYMMETRIES)},
            "activation_range_method": {"path": ["activation", "range_method"], "default": "BASELINE_FIXED",
                                        "values": list(RANGE_METHODS)},
            # 0.38: the number-format families a pool offers (weight_formats / activation_formats name the formats)
            "weight_format_family": {"option_family": "weight_format", "default": ["INT"], "values": ["INT", "POSIT"]},
            "activation_format_family": {"option_family": "activation_format", "default": ["INT"],
                                         "values": ["INT", "POSIT"]},
            "model_transform": {"model_transform": True, "default": "NONE", "values": ["NONE", "OS_PLUS"],
                                "requires_tool": {"OS_PLUS": "OS_PLUS"}},
            "weight_formats": {"option_field": "weight_format"},
            "activation_formats": {"option_field": "activation_format"},
        },
    }


def baseline_quantizer(context: CNNContext) -> dict:
    """The baselines' quantizer: nearest weight rounding, affine INT8 activations on the fixed ranges."""
    ranges = context.data["files"]["ranges.json"]
    return {"weight": {"scheme": "INT_SIGNED_SYMMETRIC_PER_OUTPUT_CHANNEL", "rounding": "NEAREST",
                       "rounded_weights": None, "rounding_config": {}},
            "activation": {"bits": ACTIVATION_BITS, "symmetry": "AFFINE", "range_method": "BASELINE_FIXED",
                           "ranges": {"path": str(context.root / ranges["path"]), "sha256": ranges["sha256"]}},
            "activation_tensors": "input and output tensor of every weight node; other ops FP32",
            "model_version": "m0"}


def make_pool(context: CNNContext, weight_formats: list[str], *, quantizer: dict | None = None,
              sites: dict | None = None, parent_pool_id: str | None = None,
              activation_formats: list[str] | tuple = ("int8",)) -> dict:
    """Candidates per site (weight format x activation format) with exact resource contributions (BOPs = MACs x
    weight bits x activation bits); fixed sites keep their single int8 / int8 candidate."""
    quantizer = quantizer or baseline_quantizer(context)
    if sites is None:
        sites = {}
        for site_id, site in context.sites.items():
            formats = [site["fixed_format"]] if site["fixed_format"] else weight_formats
            acts = ["int8"] if site["fixed_format"] else activation_formats
            sites[site_id] = [{"id": candidate_id(f, a), "weight_format": f, "activation_format": a,
                               "size_bytes": site["elements"] * FORMAT_BITS[f] / 8,
                               "bops": site["macs"] * FORMAT_BITS[f] * FORMAT_BITS[a]}
                              for f in sorted(formats, key=_format_order)
                              for a in sorted(acts, key=_format_order)]
    pool = {"quantizer": quantizer, "quantizer_id": "q:" + digest(quantizer)[:16], "sites": sites,
            "parent_pool_id": parent_pool_id}
    pool["pool_id"] = pool_id(pool)
    return pool


def _short(value):
    return None if value is None else float(f"{value:.3g}")


MAGNITUDE_KEYS = ("nonzero_abs_median", "nonzero_abs_p999", "absmax_over_p999")      # 0.37 diagnosis statistics


def diagnosis_summary(sites: dict, *, magnitudes: bool = True) -> dict:
    """Key findings of a DIAGNOSE_RISK result for the other roles: the top sites per risk statistic."""
    def top(get, k=3):
        rows = [(site, get(row)) for site, row in sites.items()]
        rows = [(site, v) for site, v in rows if isinstance(v, (int, float))]
        return [[site, _short(v)] for site, v in sorted(rows, key=lambda r: -r[1])[:k]]
    summary = {"sites": len(sites),
               "highest_int4_weight_error": top(lambda r: (r.get("weight_relative_quant_error") or {}).get("int4")),
               "most_weight_channel_outliers": top(lambda r: r.get("channel_absmax_max_over_median")),
               "largest_weight_share": top(lambda r: r.get("weight_share"))}
    if any("input_activation" in r for r in sites.values()):
        summary["most_activation_channel_outliers"] = top(
            lambda r: (r.get("input_activation") or {}).get("channel_absmax_max_over_median"))
        summary["sparsest_inputs"] = top(lambda r: (r.get("input_activation") or {}).get("zero_fraction"))
    if magnitudes and any("input_activation" in r for r in sites.values()):
        summary["most_stretched_input_ranges"] = top(
            lambda r: (r.get("input_activation") or {}).get("absmax_over_p999"))
    if magnitudes and any("output_activation" in r for r in sites.values()):
        summary["most_stretched_output_ranges"] = top(
            lambda r: (r.get("output_activation") or {}).get("absmax_over_p999"))
    return summary


def _folder(run_root: Path, proposal: dict) -> Path:
    return run_root / "tool_runs" / re.sub(r"[^A-Za-z0-9_.-]", "_", proposal["action_id"])


def _model_payload(state) -> dict:
    version = state["versions"]["model"]
    if version == "m0":
        return {}
    record = state["models"][version]
    return {"model_onnx": record["onnx_path"], "model_sha256": record["sha256"]}


def _quantizer_payload(state, quantizer) -> dict:
    payload = {**_model_payload(state), "ranges_path": quantizer["activation"]["ranges"]["path"],
               "ranges_path_sha256": quantizer["activation"]["ranges"]["sha256"],
               "weight_per_channel": quantizer["weight"].get("granularity", "PER_CHANNEL") == "PER_CHANNEL"}
    rounded = quantizer["weight"]["rounded_weights"]
    if rounded:
        payload.update(rounded_weights=rounded["path"], rounded_weights_sha256=rounded["sha256"])
    return payload


def cnn_tools(context: CNNContext, run_root: str | Path, worker: Worker, *, gpu_worker: Worker | None = None,
              metric: str = "top1", calibration_choices: tuple[int, ...] = (10, 32, 64),
              wide_choices: tuple[int, ...] = (256, 512, 1024), max_solver_seconds: float = 60,
              eval_chunks: int = 12, timeouts: dict | None = None,
              disabled_tools: tuple[str, ...] = (), prompt_profile: str | None = None) -> dict[str, Tool]:
    """``disabled_tools``: actions left out of this experiment (recorded in the run manifest's capabilities);
    ``prompt_profile`` "0.36": the 0.36 texts and diagnosis fields (common_tools.apply_prompt_profile)."""
    if prompt_profile not in (None, "0.42", "0.41", "0.40", "0.39", "0.36"):
        raise ContractError("CONFIG_INVALID", "prompt_profile must be 0.42, 0.41, 0.40, 0.39 or 0.36")
    legacy = prompt_profile == "0.36"
    # 0.40: one pool tool, PROPOSE_CANDIDATE, for every weight rounding, optionally from a registered pool (base_pool_id)
    # changing only the given arguments; 0.39 / 0.36: PROPOSE_CANDIDATE (nearest) and QUANTIZE_CANDIDATE
    unified = prompt_profile in (None, "0.42", "0.41", "0.40")
    # 0.41: activation.overrides set the range method of groups of sites (the rest keep the pool default / base pool)
    layered = prompt_profile in (None, "0.42", "0.41")
    # 0.42: texts of the auto preview's candidate and the incumbent's pool as the default base (the behaviour follows
    # the run config: preview_candidates / incumbent_base, which a rule policy's run leaves out)
    direct = prompt_profile in (None, "0.42")
    run_root = Path(run_root).resolve()
    cache = {"cache_dir": str(run_root / "tool_cache")}          # e.g. the posit runtime, built once per run
    limit = {"diagnose": 300, "bc": 1800, "sqnr": 1800, "compile": 900, "evaluate": 3600, "ranges": 900,
             "round": 900, "export": 300, "adaround": 3600, "os_plus": 1800, **(timeouts or {})}
    # the context's INT formats and every native posit (contexts prepared before the (N, ES) grid list p4e1/p6e1/p8e1)
    offered = sorted({f for f in context.data["weight_formats_offered"] if not is_posit(f)} | set(POSIT_FORMATS),
                     key=_format_order)
    int_offered = [f for f in offered if not is_posit(f)]
    choices = tuple(n for n in calibration_choices if n <= context.subset_size("pool"))
    wide = tuple(n for n in wide_choices if n <= context.subset_size("wide"))
    offered_roundings = ROUNDINGS if unified and wide else ("NEAREST",)
    # holds: this model's measured times (timing_profile.json, check-cnn-context) when present, else the fixed seconds
    # measured on ResNet18 (unchanged for a context without a profile)
    timing = context.timing_profile()
    holds = timing["holds"] if timing else None
    adaround_per_format = holds["adaround_per_format"] if holds else ADAROUND_SECONDS_PER_FORMAT

    def hawq_hold(n, probes, key="holds"):
        """Seconds of USE_HAWQ at n pool images and probes (fixed + probes x per probe, linear in n between 10 and
        64) from the profile; key "predicted" for the description, "holds" for the hold."""
        table = timing[key]

        def at(name):
            lo, hi = table[name]["10"], table[name]["64"]
            return lo + (hi - lo) * (n - 10) / 54
        return math.ceil(at("hawq_fixed") + probes * at("hawq_per_probe"))
    if metric not in ("top1", "loss"):
        raise ContractError("CONFIG_INVALID", "metric must be top1 or loss")
    first_conv = next(s for s in context.data["sites"] if s["op"] == "Conv")["site_id"]
    site_names = {sid: sid.split(":", 2)[-1] for sid in context.sites}
    override_doc = OVERRIDE_DOC.format(prefix=_stage_example(site_names.values()))
    site_tensors = {sid: (s["input_tensor"], s["output_tensor"]) for sid, s in context.sites.items()}
    all_tensors = sorted({t for pair in site_tensors.values() for t in pair})

    def pool_of(state, args, key="pool_id"):
        pid = args.get(key, state["active_pool"])
        if pid not in state["pools"]:
            raise ContractError("NO_POOL", "No such candidate pool; the Quantization Policy registers one first")
        pool = state["pools"][pid]
        if pool["quantizer"].get("model_version", "m0") != state["versions"]["model"]:
            raise ContractError("STALE_ARTIFACT", "The pool belongs to another model version")
        return pool

    # Quantization Policy: quantizer settings -----------------------------------------
    def formats_of(args):
        value = args.get("weight_formats", context.data["default_weight_formats"])
        if not isinstance(value, list) or not value or len(set(value)) != len(value) or set(value) - set(offered):
            raise ContractError("SCHEMA_INVALID", format_list_error("weight_formats", value, offered))
        return value

    activation_keys = ("symmetry", "range_method", "percentile", "calibration_samples") + (("overrides",) if layered else ())

    def percentile_of(spec, what=""):
        if spec["range_method"] == "PERCENTILE":
            p = spec.setdefault("percentile", 99.99)
            if isinstance(p, bool) or not isinstance(p, (int, float)) or not 99.0 <= p < 100:
                raise ContractError("SCHEMA_INVALID", f"{what}percentile must be in [99, 100)")
        elif "percentile" in spec:
            raise ContractError("SCHEMA_INVALID", f"{what}percentile only applies to PERCENTILE")

    def override_sites(o):
        """The sites an override names: its site ids, or every site whose name starts with name_prefix."""
        if "sites" in o:
            return sorted(o["sites"])
        return sorted(s for s, n in site_names.items() if n.startswith(o["name_prefix"]))

    def overrides_of(value):
        """0.41 activation.overrides, normalized: [{sites | name_prefix, tensor, range_method, percentile?}]."""
        if not isinstance(value, list) or len(value) > CNN_MAX_OVERRIDES:
            raise ContractError("SCHEMA_INVALID", f"activation.overrides must be a list of at most {CNN_MAX_OVERRIDES}")
        out = []
        for i, o in enumerate(value):
            what = f"activation.overrides[{i}]: "
            if not isinstance(o, dict) or set(o) - {"sites", "name_prefix", "tensor", "range_method", "percentile"} \
                    or ("sites" in o) == ("name_prefix" in o) or "range_method" not in o:
                raise ContractError("SCHEMA_INVALID", what + override_doc)
            if "sites" in o:
                if not isinstance(o["sites"], list) or not o["sites"] or len(set(o["sites"])) != len(o["sites"]) \
                        or set(o["sites"]) - set(context.sites):
                    raise ContractError("INVALID_TARGET", f"{what}sites must be distinct site ids of this model")
            elif not isinstance(o["name_prefix"], str) or not o["name_prefix"] or not override_sites(o):
                raise ContractError("INVALID_TARGET", f"{what}no site name starts with {o['name_prefix']!r} (site names "
                                                      f"are site ids without 'site:main:', e.g. "
                                                      f"{list(site_names.values())[1]!r})")
            entry = {"sites": sorted(o["sites"])} if "sites" in o else {"name_prefix": o["name_prefix"]}
            entry.update(tensor=o.get("tensor", "both"), range_method=o["range_method"])
            if entry["tensor"] not in ("input", "output", "both") or entry["range_method"] not in RANGE_METHODS:
                raise ContractError("SCHEMA_INVALID", f"{what}tensor in input|output|both, range_method in {RANGE_METHODS}")
            if "percentile" in o:
                entry["percentile"] = o["percentile"]
            percentile_of(entry, what)
            out.append(entry)
        return out

    def activation_of(args, state):
        spec = args.get("activation", {})
        if not isinstance(spec, dict) or set(spec) - set(activation_keys):
            raise ContractError("SCHEMA_INVALID", "activation takes " + ", ".join(activation_keys))
        spec = {"symmetry": "AFFINE", "range_method": "BASELINE_FIXED", **spec}
        if spec["symmetry"] not in SYMMETRIES or spec["range_method"] not in RANGE_METHODS:
            raise ContractError("SCHEMA_INVALID", f"symmetry in {SYMMETRIES}, range_method in {RANGE_METHODS}")
        overrides = overrides_of(spec.pop("overrides")) if "overrides" in spec else []
        methods = {spec["range_method"]} | {o["range_method"] for o in overrides}
        if "BASELINE_FIXED" in methods and state["versions"]["model"] != "m0":
            raise ContractError("UNSUPPORTED_ACTION", "The baseline ranges do not cover a transformed model; "
                                                      "calibrate ranges (MINMAX, PERCENTILE, MSE, KL)")
        if methods == {"BASELINE_FIXED"}:
            if set(spec) - {"symmetry", "range_method"}:
                raise ContractError("SCHEMA_INVALID", "BASELINE_FIXED ranges take no calibration settings")
        else:
            if spec.get("calibration_samples", wide[-1] if wide else None) not in wide:
                raise ContractError("SCHEMA_INVALID", f"activation.calibration_samples must be one of {list(wide)}")
            spec["calibration_samples"] = spec.get("calibration_samples", wide[-1])
            percentile_of(spec)
        if overrides:
            spec["overrides"] = overrides
        return spec

    def assignment(spec):
        """{tensor: (range method, percentile)} of every site input / output tensor: the pool default, then each
        override in order (a tensor several sites read is one tensor: an override naming one of them sets it)."""
        assign = {t: (spec["range_method"], spec.get("percentile")) for t in all_tensors}
        for o in spec.get("overrides", ()):
            for site in override_sites(o):
                x, y = site_tensors[site]
                for t in {"input": (x,), "output": (y,), "both": (x, y)}[o["tensor"]]:
                    assign[t] = (o["range_method"], o.get("percentile"))
        return assign

    def override_report(spec):
        """Per override: its sites, the tensors it sets, and other sites reading or writing those tensors."""
        report = []
        for o in spec.get("overrides", ()):
            sites = override_sites(o)
            tensors = {t for site in sites for t in
                       {"input": site_tensors[site][:1], "output": site_tensors[site][1:], "both": site_tensors[site]}[o["tensor"]]}
            shared = sorted(s for s in context.sites if s not in sites and set(site_tensors[s]) & tensors)
            report.append({"sites": len(sites), "tensors": len(tensors), **({"also_sets_tensors_of": shared} if shared else {})})
        return report

    def rounding_of(args, *, allowed):
        rounding = args.get("rounding", "NEAREST")
        if rounding not in allowed:
            raise ContractError("SCHEMA_INVALID", f"rounding must be one of {list(allowed)}")
        if rounding == "ADAROUND":
            if gpu_worker is None:
                raise ContractError("CAPABILITY_MISSING", "ADAROUND needs the GPU worker")
            if args.get("calibration_samples", wide[-1] if wide else None) not in wide:
                raise ContractError("SCHEMA_INVALID", f"calibration_samples must be one of {list(wide)}")
        elif "calibration_samples" in args:
            raise ContractError("SCHEMA_INVALID", "calibration_samples applies to ADAROUND only")
        seed = args.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ContractError("SCHEMA_INVALID", "seed must be a nonnegative integer")
        return rounding

    def acts_of(args):
        value = args.get("activation_formats", ["int8"])
        if not isinstance(value, list) or not value or len(set(value)) != len(value) or set(value) - set(ACTIVATION_FORMATS):
            raise ContractError("SCHEMA_INVALID", format_list_error("activation_formats", value, ACTIVATION_FORMATS))
        return value

    def granularity_of(args, rounding, formats):
        granularity = args.get("weight_granularity", "PER_CHANNEL")
        if granularity not in ("PER_CHANNEL", "PER_TENSOR"):
            raise ContractError("SCHEMA_INVALID", "weight_granularity must be PER_CHANNEL or PER_TENSOR")
        if rounding != "NEAREST" and set(formats) & set(POSIT_FORMATS):
            raise ContractError("SCHEMA_INVALID", "STOCHASTIC / ADAROUND need INT weight formats (no posit)")
        return granularity

    def spec_of(pool):
        """The normalized PROPOSE_CANDIDATE arguments of a registered pool, read from the pool itself (its free sites'
        formats and its quantizer)."""
        quantizer, act = pool["quantizer"], pool["quantizer"]["activation"]
        free = [options for site, options in pool["sites"].items() if not context.sites[site]["fixed_format"]]
        activation = {"symmetry": act.get("symmetry", "AFFINE"), "range_method": act.get("range_method", "BASELINE_FIXED")}
        if activation["range_method"] != "BASELINE_FIXED":
            activation["calibration_samples"] = act["calibration_samples"]
        if activation["range_method"] == "PERCENTILE":
            activation["percentile"] = act["percentile"]
        if act.get("overrides"):
            activation["overrides"] = act["overrides"]
            activation.setdefault("calibration_samples", act.get("calibration_samples"))
            if activation["calibration_samples"] is None:
                del activation["calibration_samples"]
        weight = quantizer["weight"]
        spec = {"weight_formats": sorted({c["weight_format"] for o in free for c in o}, key=_format_order),
                "activation_formats": sorted({c["activation_format"] for o in free for c in o}, key=_format_order),
                "weight_granularity": weight.get("granularity", "PER_CHANNEL"), "activation": activation,
                "rounding": weight.get("rounding", "NEAREST")}
        if spec["rounding"] != "NEAREST":
            spec["seed"] = (weight.get("rounding_config") or {}).get("seed", 0)
        if spec["rounding"] == "ADAROUND":
            spec["calibration_samples"] = weight["rounding_config"]["calibration_samples"]
        return spec

    def incumbent_pool(state):
        """0.42: the pool an incumbent was found in (its unrestricted pool), if it belongs to the current model."""
        candidate = state["candidates"].get(state.get("incumbent") or "") or {}
        pid = candidate.get("pool_id")
        while pid in state["pools"] and state["pools"][pid].get("parent_pool_id"):
            pid = state["pools"][pid]["parent_pool_id"]
        if pid not in state["pools"] or \
                state["pools"][pid]["quantizer"].get("model_version", "m0") != state["versions"]["model"]:
            return None
        return pid

    def resolved(args, state):
        """0.40 PROPOSE_CANDIDATE: the arguments a call builds with and its base pool (None without base_pool_id).
        0.42 (config incumbent_base): without base_pool_id the incumbent's pool is the base, once there is one;
        base_pool_id null builds from the experiment defaults.
        With a base, its settings stand where the call gives none: activation merged by key (a new range_method drops
        the old percentile, BASELINE_FIXED the calibration_samples), the rounding's seed / calibration_samples kept
        while the rounding uses them."""
        if "base_pool_id" not in args:
            implicit = incumbent_pool(state) if state.get("config", {}).get("incumbent_base") else None
            if implicit is None:
                return args, None
            args = {**args, "base_pool_id": implicit}
        elif args["base_pool_id"] is None and state.get("config", {}).get("incumbent_base"):
            return {k: v for k, v in args.items() if k != "base_pool_id"}, None      # 0.42: null = the defaults
        base = pool_of(state, args, "base_pool_id")
        if base.get("parent_pool_id"):
            raise ContractError("SCHEMA_INVALID", f"base_pool_id {args['base_pool_id']} is a search restriction of "
                                                  f"{base['parent_pool_id']}: use that pool as the base")
        spec = spec_of(base)
        change = args.get("activation", {})
        if not isinstance(change, dict):
            raise ContractError("SCHEMA_INVALID", activation_doc)
        activation = dict(spec["activation"])
        if change.get("range_method", activation["range_method"]) != activation["range_method"]:
            activation.pop("percentile", None)
            if change["range_method"] == "BASELINE_FIXED":
                activation.pop("calibration_samples", None)
        activation.update(change)
        overrides = activation.get("overrides") if isinstance(activation.get("overrides"), list) else []
        methods = {activation["range_method"]} | {o.get("range_method") for o in overrides if isinstance(o, dict)}
        if methods == {"BASELINE_FIXED"} and "calibration_samples" not in change:
            activation.pop("calibration_samples", None)            # nothing left to calibrate
        merged = {k: args.get(k, spec[k]) for k in ("weight_formats", "activation_formats", "weight_granularity",
                                                    "rounding")}
        merged["activation"] = activation
        if merged["rounding"] != "NEAREST" or "seed" in args:
            merged["seed"] = args.get("seed", spec.get("seed", 0))
        if merged["rounding"] == "ADAROUND":
            merged["calibration_samples"] = args.get("calibration_samples", spec.get("calibration_samples",
                                                                                     wide[-1] if wide else None))
        elif "calibration_samples" in args:
            merged["calibration_samples"] = args["calibration_samples"]          # rounding_of rejects it
        return merged, base

    def plan_of(args, base, state):
        """What a build with these (resolved) arguments reuses from the base pool and what it computes (with the
        reason), and the tool_seconds it holds: the rounding work it runs, else a calibration, else almost nothing."""
        formats, acts = formats_of(args), acts_of(args)
        spec = activation_of(args, state)
        rounding = rounding_of(args, allowed=offered_roundings)
        granularity = granularity_of(args, rounding, formats)
        new = {"weight_formats": sorted(formats, key=_format_order), "activation_formats": sorted(acts, key=_format_order),
               "weight_granularity": granularity, "rounding": rounding}
        if rounding != "NEAREST":
            new["seed"] = args.get("seed", 0)
        if rounding == "ADAROUND":
            new["calibration_samples"] = args.get("calibration_samples", wide[-1])
        plan = {"reuse_ranges": False, "reuse_rounding": False, "range_tensors": None, "adaround_sites": None}
        if base is not None:
            old = spec_of(base)
            changed = {k: {"from": old.get(k), "to": new.get(k)} for k in
                       ("weight_formats", "activation_formats", "weight_granularity", "rounding", "seed",
                        "calibration_samples") if old.get(k) != new.get(k)}
            changed.update({f"activation.{k}": {"from": old["activation"].get(k), "to": spec.get(k)}
                            for k in sorted(set(old["activation"]) | set(spec))
                            if old["activation"].get(k) != spec.get(k)})
            plan["reuse_ranges"] = old["activation"] == spec
            if layered and not plan["reuse_ranges"] and (spec.get("overrides") or old["activation"].get("overrides")):
                # 0.41: per tensor, a range whose method, symmetry and calibration are unchanged is copied
                before, after = assignment(old["activation"]), assignment(spec)
                same = old["activation"]["symmetry"] == spec["symmetry"]
                plan["range_tensors"] = [t for t in all_tensors if not (
                    same and before[t] == after[t] and (after[t][0] == "BASELINE_FIXED" or
                                                       old["activation"].get("calibration_samples") ==
                                                       spec.get("calibration_samples")))]
            reasons = []
            if rounding != "NEAREST":
                if old["rounding"] != rounding:
                    reasons.append(f"the base pool rounds {old['rounding']}")
                reasons += [f"{k} changes" for k in ("weight_formats", "weight_granularity", "seed", "calibration_samples")
                            if k in new and old["rounding"] == rounding and old.get(k) != new[k]]
                if rounding == "ADAROUND" and old["rounding"] == rounding and not plan["reuse_ranges"]:
                    moved = set(plan["range_tensors"] if plan["range_tensors"] is not None else all_tensors)
                    rerun = [site for site in context.sites if site_tensors[site][0] in moved]
                    if reasons or len(rerun) == len(context.sites):
                        reasons.append("ADAROUND fits each layer's rounding to its INT8 input range, and the activation "
                                       "ranges change")
                    elif rerun:              # layer-local: only the sites whose input range changes are fitted again
                        plan["adaround_sites"] = rerun
                        reasons.append(f"ADAROUND fits each layer's rounding to its INT8 input range: refitted on the "
                                       f"{len(rerun)} of {len(context.sites)} sites whose input range changes; the "
                                       f"other sites keep the base pool's rounding")
                plan["reuse_rounding"] = not reasons
            recomputed = {}
            if plan["range_tensors"] is not None:
                recomputed["activation_ranges"] = (f"{len(plan['range_tensors'])} of {len(all_tensors)} site tensors "
                                                   f"(the rest copied from the base pool)")
            elif not plan["reuse_ranges"]:
                recomputed["activation_ranges"] = (
                    "calibrated on the wide subset" if spec["range_method"] != "BASELINE_FIXED" or spec.get("overrides")
                    else "the baselines' fixed ranges" + (", made symmetric" if spec["symmetry"] == "SYMMETRIC" else ""))
            if rounding != "NEAREST" and not plan["reuse_rounding"]:
                recomputed["rounded_weights"] = "; ".join(reasons)
            reused = [name for name, ok in (("activation_ranges", plan["reuse_ranges"]),
                                            ("rounded_weights", plan["reuse_rounding"])) if ok]
            if plan["range_tensors"] is not None and len(plan["range_tensors"]) < len(all_tensors):
                reused.append(f"activation_ranges of {len(all_tensors) - len(plan['range_tensors'])} site tensors")
            if plan["adaround_sites"]:
                reused.append(f"rounded_weights of {len(context.sites) - len(plan['adaround_sites'])} sites")
            plan.update(changed=changed, recomputed=recomputed, reused=reused)
        low = [f for f in formats if not is_posit(f) and FORMAT_BITS[f] <= 6]
        work = (STOCHASTIC_SECONDS if rounding == "STOCHASTIC" else
                adaround_per_format * max(1, len(low)) if rounding == "ADAROUND" else 0)
        if plan["adaround_sites"]:
            work = max(PARTIAL_ADAROUND_MIN_SECONDS,
                       math.ceil(work * len(plan["adaround_sites"]) / len(context.sites)))
        if plan["reuse_rounding"]:
            work = 0
        computes_ranges = not plan["reuse_ranges"]
        if holds:                       # measured: a calibration and a rounding refit both run, so they add up
            methods = {spec["range_method"]} | {o["range_method"] for o in spec.get("overrides", [])}
            calibrates = computes_ranges and methods != {"BASELINE_FIXED"}
            plan["seconds"] = ((holds["calibration"] if calibrates else 0) + work) or (
                SECONDS_HINT["PROPOSE_CANDIDATE"] if base is None or computes_ranges else REUSE_SECONDS)
        else:
            plan["seconds"] = work or (SECONDS_HINT["PROPOSE_CANDIDATE"] if base is None or computes_ranges
                                       else REUSE_SECONDS)
        return plan

    def layered_ranges(spec, folder, model, base, plan):
        """0.41: the ranges file of a spec with overrides, per site tensor: copied from the base pool when unchanged
        (plan.range_tensors lists the others), the baselines' fixed range for BASELINE_FIXED (made symmetric when
        asked), else calibrated (one calibrate_ranges call for every calibrated tensor)."""
        assign = assignment(spec)
        todo = set(plan["range_tensors"]) if base is not None else set(all_tensors)
        values = {}
        if base is not None:
            old = json.loads(Path(base["quantizer"]["activation"]["ranges"]["path"]).read_text())
            values.update({t: old[t] for t in all_tensors if t not in todo})
        fixed = json.loads(Path(baseline_quantizer(context)["activation"]["ranges"]["path"]).read_text())
        for t in sorted(todo):
            if assign[t][0] == "BASELINE_FIXED":
                lo, hi = fixed[t]
                bound = max(abs(lo), abs(hi))
                values[t] = [-128 * bound / 127, bound] if spec["symmetry"] == "SYMMETRIC" else [lo, hi]
        calibrate = {t: [m, p] for t, (m, p) in sorted(assign.items()) if t in todo and m != "BASELINE_FIXED"}
        info = {"tensors_recomputed": len(todo), "tensors_from_base": len(all_tensors) - len(todo) if base else 0,
                "overrides": override_report(spec)}
        if calibrate:
            response = worker.call("calibrate_ranges", folder / "ranges", {
                **model, "plan": calibrate, "symmetry": spec["symmetry"],
                "calibration_samples": spec["calibration_samples"]}, limit["ranges"])
            values.update(json.loads(Path(response["ranges_path"]).read_text()))
            info.update(tensors_calibrated=len(calibrate), seconds=response["seconds"],
                        clipped_fraction=response["clipped_fraction"])
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "ranges_layered.json"
        path.write_text(json.dumps({t: values[t] for t in sorted(values)}, indent=1) + "\n")
        activation = {"bits": ACTIVATION_BITS, **spec, **({"calibration_subset": "wide"} if "calibration_samples" in spec
                                                           else {}),
                      "ranges": {"path": str(path), "sha256": _sha(path)}}
        return activation, info

    def merge_rounded(base_rounded, new_rounded, path):
        """The base pool's rounded weights with the refitted sites' entries ("node|format") replaced."""
        import numpy as np
        merged = dict(np.load(base_rounded["path"]))
        merged.update(dict(np.load(new_rounded["path"])))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **merged)
        return path

    def build_quantizer(proposal, state, *, allowed, base=None, plan=None):
        args = proposal["arguments"]
        formats = formats_of(args)
        acts = acts_of(args)
        spec = activation_of(args, state)
        rounding = rounding_of(args, allowed=allowed)
        folder = _folder(run_root, proposal)
        model = _model_payload(state)
        quantizer = copy.deepcopy(baseline_quantizer(context))
        quantizer["model_version"] = state["versions"]["model"]
        granularity = granularity_of(args, rounding, formats)
        if granularity == "PER_TENSOR":
            quantizer["weight"].update(scheme="INT_SIGNED_SYMMETRIC_PER_TENSOR", granularity="PER_TENSOR")
        if set(formats) & set(POSIT_FORMATS):
            quantizer["weight"]["posit"] = "UNSCALED_POSIT_N_ES_NEAREST"        # posit<N,ES> of each p<N>e<ES>
        details = {}
        if plan and plan["reuse_ranges"]:                     # the base pool's ranges: same settings, same model
            quantizer["activation"] = copy.deepcopy(base["quantizer"]["activation"])
        elif layered and (spec.get("overrides") or (plan and plan["range_tensors"] is not None)):
            quantizer["activation"], details["ranges"] = layered_ranges(
                spec, folder, model, base if plan and plan["range_tensors"] is not None else None, plan)
        elif spec["range_method"] == "BASELINE_FIXED":
            if spec["symmetry"] == "SYMMETRIC":
                fixed_ranges = json.loads(Path(quantizer["activation"]["ranges"]["path"]).read_text())
                encoded = {t: [-128 * max(abs(lo), abs(hi)) / 127, max(abs(lo), abs(hi))]
                           for t, (lo, hi) in fixed_ranges.items()}
                folder.mkdir(parents=True, exist_ok=False)
                path = folder / "ranges_symmetric.json"
                path.write_text(json.dumps(encoded, indent=1, sort_keys=True) + "\n")
                quantizer["activation"]["ranges"] = {"path": str(path), "sha256": _sha(path)}
            quantizer["activation"].update(symmetry=spec["symmetry"])
        else:
            response = worker.call("calibrate_ranges", folder / "ranges", {**model, **{
                k: spec[k] for k in ("symmetry", "range_method", "calibration_samples", "percentile") if k in spec}},
                limit["ranges"])
            quantizer["activation"] = {"bits": ACTIVATION_BITS, **spec, "calibration_subset": "wide",
                                       "ranges": {"path": response["ranges_path"], "sha256": response["ranges_sha256"]}}
            details["ranges"] = {k: response[k] for k in ("clipped_fraction", "range_width_vs_minmax", "seconds")}
        weight_formats = sorted(set(formats) | {"int8"}, key=_format_order)     # fixed sites use int8
        seed = args.get("seed", 0)
        per_channel = {"weight_per_channel": granularity == "PER_CHANNEL"}
        if plan and plan["reuse_rounding"]:                   # the base pool's rounded weights are still valid
            quantizer["weight"] = copy.deepcopy(base["quantizer"]["weight"])
        elif rounding == "STOCHASTIC":
            response = worker.call("stochastic_round", folder / "round", {**model, **per_channel, "formats": weight_formats,
                                                                          "seed": seed}, limit["round"])
            quantizer["weight"].update(rounding="STOCHASTIC", rounding_config={"seed": seed},
                                       rounded_weights={"path": response["rounded_weights"],
                                                        "sha256": response["rounded_weights_sha256"]})
            details["rounding"] = {"requant_max_steps": response["requant_max_steps"]}
        elif rounding == "ADAROUND":
            export = worker.call("export_graph", folder / "export", model, limit["export"])
            n = args.get("calibration_samples", wide[-1])
            partial = plan["adaround_sites"] if plan else None       # 0.41: refit only these, the rest from the base
            response = gpu_worker.call("adaround", folder / "adaround", {
                **model, **per_channel, "graph_export": export["graph_export"], "graph_weights": export["weights"],
                "ranges_path": quantizer["activation"]["ranges"]["path"],
                "ranges_path_sha256": quantizer["activation"]["ranges"]["sha256"],
                "nodes": [context.sites[s]["node"] for s in partial] if partial else
                         [s["node"] for s in context.data["sites"]], "formats": weight_formats,
                "calibration_samples": n, "seed": seed}, limit["adaround"])
            rounded = {"path": response["rounded_weights"], "sha256": response["rounded_weights_sha256"]}
            config = {**response["config"], "calibration_subset": "wide", "calibration_samples": n, "seed": seed,
                      "objective": response["note"]}
            if partial:
                merged = merge_rounded(base["quantizer"]["weight"]["rounded_weights"], rounded, folder / "rounded_merged.npz")
                rounded = {"path": str(merged), "sha256": _sha(merged)}
                config.update(refitted_sites=sorted(partial),
                              base_rounded_weights_sha256=base["quantizer"]["weight"]["rounded_weights"]["sha256"])
            quantizer["weight"].update(rounding="ADAROUND", rounded_weights=rounded, rounding_config=config)
            ratios = sorted(v["reconstruction_adaround"] / max(v["reconstruction_nearest"], 1e-30)
                            for v in response["layers"].values() if v["rounding"] == "ADAROUND")
            details["rounding"] = {"seconds": response["seconds"], "device": response["device"],
                                   **({"refitted_sites": len(partial)} if partial else {}),
                                   "adaround_formats": [f for f in weight_formats if FORMAT_BITS[f] <= response["config"]["max_bits"]],
                                   "reconstruction_ratio_median": ratios[len(ratios) // 2] if ratios else None}
        return make_pool(context, formats, quantizer=quantizer, activation_formats=acts), details

    def propose(proposal, state):
        if not unified:
            pool, details = build_quantizer(proposal, state, allowed=("NEAREST",))
            return {"status": "SUCCESS", "candidate_pool": pool, "details": details,
                    "fixed_sites": sorted(s for s, v in context.sites.items() if v["fixed_format"])}
        args, base = resolved(proposal["arguments"], state)
        plan = plan_of(args, base, state)
        pool, details = build_quantizer({**proposal, "arguments": args}, state, allowed=offered_roundings,
                                        base=base, plan=plan)
        result = {"status": "SUCCESS", "candidate_pool": pool, "details": details,
                  "fixed_sites": sorted(s for s, v in context.sites.items() if v["fixed_format"])}
        if base is not None:
            result.update(derived_from=base["pool_id"], changed=plan["changed"], reused=plan["reused"],
                          recomputed=plan["recomputed"])
            if "base_pool_id" not in proposal["arguments"]:            # 0.42: the incumbent's pool, by default
                result["base_rule"] = INCUMBENT_BASE_NOTE
        return result

    planned_seconds = {}           # action_id -> the hold its precheck planned (seconds_fn sees the arguments only)

    def propose_check(proposal, state):
        args, base = resolved(proposal["arguments"], state)
        plan = plan_of(args, base, state)
        reachable_check(formats_of(args), acts_of(args), args.get("rounding", "NEAREST"), state)
        planned_seconds[proposal.get("action_id")] = plan["seconds"]

    def propose_seconds(proposal):
        planned = planned_seconds.pop(proposal.get("action_id"), None)
        return planned if planned is not None else quantize_seconds(proposal)

    def quantize(proposal, state):
        pool, details = build_quantizer(proposal, state, allowed=("STOCHASTIC", "ADAROUND"))
        return {"status": "SUCCESS", "candidate_pool": pool, "details": details}

    def quantizer_check(allowed):
        def check(proposal, state):
            args = proposal["arguments"]
            formats = formats_of(args)
            acts = acts_of(args)
            activation_of(args, state)
            rounding = rounding_of(args, allowed=allowed)
            granularity_of(args, rounding, formats)
            if rounding == "NEAREST" and "rounding" in args and allowed != ("NEAREST",):
                raise ContractError("SCHEMA_INVALID", "use PROPOSE_CANDIDATE for nearest rounding")
            reachable_check(formats, acts, rounding, state)
        return check

    def lowest_shares(formats, acts, caps):
        """Each cap's share used when every site takes its smallest candidate (the smallest weight format with the
        smallest activation format, so one allocation reaches both minima): the pool's lowest reachable resources."""
        sites = make_pool(context, formats, activation_formats=acts)["sites"]
        return {cap: sum(min(c[field] for c in options) for options in sites.values()) / caps[cap]
                for cap, field in CAP_FIELDS.items() if caps.get(cap)}

    def reachable_check(formats, acts, rounding, state):
        """A pool whose smallest candidates already exceed a hard cap has no feasible allocation: refused before any
        quantizer work runs (nothing charged), with each cap's lowest share and the smaller formats that would fit."""
        caps = state["config"].get("constraints") or {}
        shares = lowest_shares(formats, acts, caps)
        over = {cap: share for cap, share in shares.items() if share > 1}
        if not over:
            return
        smallest = min(formats, key=_format_order)
        lower = [f for f in offered if FORMAT_BITS[f] < FORMAT_BITS[smallest]
                 and (rounding == "NEAREST" or f not in POSIT_FORMATS)]
        fits = []                             # resources depend on the bits only: one line per smaller width
        for bits in sorted({FORMAT_BITS[f] for f in lower}, reverse=True):
            same = [f for f in lower if FORMAT_BITS[f] == bits]
            with_f = lowest_shares(formats + same[:1], acts, caps)
            if all(share <= 1 for share in with_f.values()):
                fits.append(f"adding a {bits}-bit format ({', '.join(same)}) lowers it to "
                            + ", ".join(f"{CAP_FIELDS[c]} {s:.0%}" for c, s in with_f.items()))
        hint = ("; " + "; ".join(fits)) if fits else "; no smaller offered weight format reaches the caps"
        raise ContractError("NO_FEASIBLE_ALLOCATION", (
            f"Nothing ran or was charged: with weight_formats {formats} and activation_formats {acts} (fixed sites "
            f"keep int8), even every site at its smallest candidate needs "
            + ", ".join(f"{CAP_FIELDS[c]} {s:.0%} of its cap" for c, s in shares.items())
            + f", so no allocation meets the hard caps{hint}"))

    # Quantization Policy: OS+ ------------------------------------------------------------
    def os_plus_check(proposal, state):
        if gpu_worker is None:
            raise ContractError("CAPABILITY_MISSING", "OS+ needs the GPU worker")
        targets = proposal["targets"]
        if not targets:
            raise ContractError("SCHEMA_INVALID", "targets must list the convolution sites to transform")
        for site in targets:
            if site not in context.sites or context.sites[site]["op"] != "Conv":
                raise ContractError("INVALID_TARGET", f"{site} is not a convolution weight site")
            if site == first_conv:
                raise ContractError("INVALID_TARGET", f"The first convolution {first_conv} reads the image; OS+ does "
                                    f"not apply: send explicit targets without it (target_scope_ref passes every "
                                    f"site, so it cannot be used here)")
        args = proposal["arguments"]
        int_formats = [f for f in offered if f not in POSIT_FORMATS]     # the objective quantizes weights as INT
        if args.get("calibration_samples", 256) not in wide or args.get("symmetry", "SYMMETRIC") not in SYMMETRIES \
                or args.get("weight_format", "int8") not in int_formats:
            raise ContractError("SCHEMA_INVALID", f"arguments: calibration_samples in {list(wide)}, symmetry in "
                                                  f"{SYMMETRIES}, weight_format in {int_formats}")

    def os_plus(proposal, state):
        folder = _folder(run_root, proposal)
        nodes = sorted(context.sites[s]["node"] for s in proposal["targets"])
        n = proposal["arguments"].get("calibration_samples", 256)
        export = worker.call("export_graph", folder / "export", {}, limit["export"])       # always the base model
        symmetry = proposal["arguments"].get("symmetry", "SYMMETRIC")
        search = gpu_worker.call("os_plus_search", folder / "search", {
            "graph_export": export["graph_export"], "graph_weights": export["weights"], "nodes": nodes,
            "calibration_samples": n, "symmetry": symmetry,
            "weight_format": proposal["arguments"].get("weight_format", "int8")}, limit["os_plus"])
        by_node = {context.sites[s]["node"]: s for s in proposal["targets"]}
        report = {by_node[k]: v for k, v in search["targets"].items()}
        if not search["improved"]:
            raise ContractError("NO_IMPROVEMENT", "OS+ reduces the output error on none of the targets; the model is "
                                f"unchanged. Per target: {json.dumps(report)}")
        applied = worker.call("apply_os_plus", folder / "apply", {
            "nodes": search["improved"], "parameters": search["parameters"],
            "parameters_sha256": search["parameters_sha256"]}, limit["os_plus"])
        if not applied["fp_equivalence"]["equivalent"]:
            raise ContractError("FP_EQUIVALENCE_FAILED", f"OS+ model is not FP32-equivalent: {applied['fp_equivalence']}")
        version = "m1:" + applied["model_sha256"][:12]
        return {"status": "SUCCESS", "model": {
            "version": version, "onnx_path": applied["model_onnx"], "sha256": applied["model_sha256"],
            "transform": {"method": "OS_PLUS", "targets": sorted(by_node[k] for k in search["improved"]),
                          "requested_targets": sorted(proposal["targets"]), "base": "m0", "objective_symmetry": symmetry,
                          "objective_weight_format": proposal["arguments"].get("weight_format", "int8"),
                          "calibration_subset": "wide", "calibration_samples": n,
                          "parameters": {"path": search["parameters"], "sha256": search["parameters_sha256"]}},
            "fp_equivalence": applied["fp_equivalence"]},
            "search": report, "objective": search["objective"]}

    # Search: restrict a pool ----------------------------------------------------
    # Evaluation: diagnosis and estimators ---------------------------------------------
    def diagnose_check(proposal, state):
        if proposal["arguments"].get("pool_id") is not None or state["versions"]["model"] != "m0":
            pool_of(state, proposal["arguments"])
        if proposal["arguments"].get("activation_samples", 0) not in (0,) + wide:
            raise ContractError("SCHEMA_INVALID", f"activation_samples must be 0 or one of {list(wide)}")

    def diagnose(proposal, state):
        args = proposal["arguments"]
        payload, used = _model_payload(state), None
        if args.get("pool_id") is not None or state["versions"]["model"] != "m0":
            used = pool_of(state, args)
            payload = {**cache, **_quantizer_payload(state, used["quantizer"])}
        folder = _folder(run_root, proposal)
        response = worker.call("diagnose", folder / "static", {**payload, "formats": offered}, limit["diagnose"])
        sites, definitions = response["sites"], response["definitions"]
        if args.get("activation_samples"):
            profile = worker.call("activation_profile", folder / "activations", {
                **_model_payload(state), "calibration_samples": args["activation_samples"]}, limit["diagnose"])
            by_node = profile["sites"]
            for site_id, row in sites.items():
                row["input_activation"] = by_node[context.sites[site_id]["node"]]
                if legacy:                                 # 0.36: no magnitude statistics
                    for key in MAGNITUDE_KEYS:
                        row["input_activation"].pop(key, None)
            definitions["input_activation"] = (f"FP32 input activation of the site on {args['activation_samples']} wide "
                                               "calibration images: per-channel max |x| spread and zero fraction"
                                               + ("" if legacy else
                                                  "; nonzero_abs_median / nonzero_abs_p999: median and 99.9th percentile "
                                                  "of the nonzero |x|; absmax_over_p999: how far the largest value "
                                                  "stretches a per-tensor range beyond 99.9% of them (see "
                                                  "number_formats.posit_vs_int)"))
        return {"status": "SUCCESS", "sites": sites, "definitions": definitions,
                "summary": diagnosis_summary(sites, magnitudes=not legacy),
                "pool_id": used and used["pool_id"], "quantizer_id": used and used["quantizer_id"],
                "wall_seconds": response["wall_seconds"]}

    def calibration_of(args):
        subset = args.get("calibration_subset", "pool")
        allowed = {"pool": choices, "wide": tuple(n for n in (64, 128, 256) if n <= context.subset_size("wide"))}
        if subset not in allowed or not allowed[subset]:
            raise ContractError("SCHEMA_INVALID", f"calibration_subset must be one of {[k for k, v in allowed.items() if v]}")
        if args.get("calibration_samples") not in allowed[subset]:
            raise ContractError("SCHEMA_INVALID", f"calibration_samples for {subset} must be one of {list(allowed[subset])}")
        return subset, args["calibration_samples"]

    def acts_in(pool):
        return sorted({c["activation_format"] for cands in pool["sites"].values() for c in cands}, key=_format_order)

    def no_posit_activations(pool):
        if set(acts_in(pool)) & set(POSIT_FORMATS):
            raise ContractError("UNSUPPORTED_ACTION", "posit activations cannot be simulated in onnxruntime; this "
                                                      "pool's costs come from USE_BC (native B + C) only")

    def specs_of(pool):
        return {c["id"]: [c["weight_format"], c["activation_format"]] for cands in pool["sites"].values() for c in cands}

    def estimate_check(proposal, state):
        calibration_of(proposal["arguments"])
        pool = pool_of(state, proposal["arguments"])
        if proposal["action"] == "USE_HAWQ" and acts_in(pool) != ["int8"]:
            raise ContractError("UNSUPPORTED_ACTION", "HAWQ estimates weight error only; this pool has activation "
                                                      "format choices (use USE_BC, which adds the activation term)")
        if proposal["action"] != "USE_BC":
            no_posit_activations(pool)
        if proposal["action"] == "USE_HAWQ" and (pool["quantizer"]["weight"].get("granularity") == "PER_TENSOR" or any(
                c["weight_format"] in POSIT_FORMATS for cands in pool["sites"].values() for c in cands)):
            raise ContractError("UNSUPPORTED_ACTION", "USE_HAWQ supports per-channel INT weights only")
        if proposal["arguments"].get("hutchinson_probes", 100) not in HUTCHINSON_PROBES:
            raise ContractError("SCHEMA_INVALID", f"hutchinson_probes must be one of {list(HUTCHINSON_PROBES)}")

    def estimator(method):
        def run(proposal, state):
            args = proposal["arguments"]
            pool = pool_of(state, args)
            formats = sorted({c["weight_format"] for cands in pool["sites"].values() for c in cands}, key=_format_order)
            subset, n = calibration_of(args)
            specs = specs_of(pool)
            payload = {**cache, **_quantizer_payload(state, pool["quantizer"]), "formats": formats, "act_formats": acts_in(pool),
                       "activation_term": method == "BC" and acts_in(pool) != ["int8"],
                       "candidates": sorted(specs), "candidate_specs": specs,
                       "calibration_samples": n, "calibration_subset": subset}
            folder = _folder(run_root, proposal)
            if method == "HAWQ":
                export = worker.call("export_graph", folder / "export", _model_payload(state), limit["export"])
                probes = args.get("hutchinson_probes", 100)
                response = gpu_worker.call("hawq", folder / "hawq", {
                    **payload, "graph_export": export["graph_export"], "graph_weights": export["weights"],
                    "nodes": [s["node"] for s in context.data["sites"]], "iterations": probes}, limit["sqnr"])
            else:
                response = worker.call(method.lower(), folder, payload, limit.get(method.lower(), limit["sqnr"]))
            by_node = response["costs"]
            costs = {site_id: {c: by_node[site["node"]][c] for c in sorted(specs)}
                     for site_id, site in context.sites.items()}
            calibration = {"dataset_id": context.dataset("calibration")["id"], "subset": subset, "samples": n,
                           "selection": "prefix"}
            definition = DEFINITIONS[method]
            if response.get("definition") == "B + C":
                definition = DEFINITIONS["BC_ACT"]
            table = {"method": method, "cost_unit": COST_UNITS[method], "quantizer_id": pool["quantizer_id"],
                     "context_id": f"single-site, rest FP32; {calibration['dataset_id']}/{subset}[:{n}]",
                     "calibration": calibration, "costs": costs, "definition": definition}
            table["table_id"] = table_id(table)
            return {"status": "SUCCESS", "cost_table": table, "wall_seconds": response["wall_seconds"],
                    "timing": response.get("timing")}
        return run

    def preview_check(proposal, state):
        args = proposal["arguments"]
        pool = pool_of(state, args)
        no_posit_activations(pool)
        if args.get("calibration_samples", choices[0]) not in choices:
            raise ContractError("SCHEMA_INVALID", f"calibration_samples must be one of {list(choices)}")

    def preview(proposal, state):
        """PREVIEW_POOL: the pool's SQNR table on the calibration pool (an existing one is reused) and the best
        allocation's predicted damage at the hard constraints, comparable across quantizers (same unit)."""
        args = proposal["arguments"]
        pool = pool_of(state, args)
        n = args.get("calibration_samples", choices[0])
        # a table of the same quantizer is reused only when it prices every candidate of this pool (a pool that adds
        # formats to a previewed one needs its own table: the old one has no cost for the new candidates)
        known = [t for t in state["cost_tables"].values() if t["method"] == "SQNR" and t["quantizer_id"] ==
                 pool["quantizer_id"] and t["calibration"].get("subset") == "pool" and t["calibration"]["samples"] == n
                 and all(t["costs"].get(site, {}).get(c["id"]) is not None
                         for site, cands in pool["sites"].items() for c in cands)]
        started = time.perf_counter()
        if known:
            table = known[0]
        else:
            table = estimator("SQNR")({**proposal, "arguments": {"pool_id": pool["pool_id"], "calibration_samples": n,
                                                                  "calibration_subset": "pool"}}, state)["cost_table"]
        problem = build_problem(pool, table, state["config"]["constraints"], backend="MILP_HIGHS",
                                time_limit_seconds=max_solver_seconds)
        solved = solve_allocation(problem)
        if solved["status"] not in ("OPTIMAL", "FEASIBLE"):
            raise ContractError("NO_FEASIBLE_ALLOCATION", f"MILP status {solved['status']}: {solved.get('message')}")
        counts = {}
        for choice in solved["allocation"].values():
            counts[choice] = counts.get(choice, 0) + 1
        samples = table["calibration"]["samples"]          # the table sums over its images: compare per image
        # 0.42 (config preview_candidates): the Runtime registers this allocation as a candidate (and drops this key)
        solution = ({"preview_solution": {"problem": problem, "solution": solved}}
                    if state.get("config", {}).get("preview_candidates") else {})
        return {"status": "SUCCESS", "cost_table": table, "pool_id": pool["pool_id"], **solution,
                "quantizer_id": pool["quantizer_id"], "table_reused": bool(known),
                "preview": {"objective": solved["objective"] / samples, "objective_total": solved["objective"],
                            "calibration_samples": samples,
                            "unit": f"{COST_UNITS['SQNR']} per calibration image (lower is better)",
                            "solver_status": solved["status"], "choice_counts": dict(sorted(counts.items())),
                            "size_bytes": solved.get("size_bytes"), "bops": solved.get("bops")},
                "wall_seconds": time.perf_counter() - started}

    # Evaluation: interactions, conditional estimates, blocks -----------------------------------
    def pool_formats(pool):
        return {context.sites[site]["node"]: [c["id"] for c in cands] for site, cands in pool["sites"].items()}

    def sqnr_base(state, args, key="base_table_id"):
        table = state["cost_tables"].get(args.get(key))
        if table is None or table["method"] != "SQNR" or table["calibration"].get("subset", "pool") != "pool":
            raise ContractError("NO_COST_TABLE", f"{key} must name a registered SQNR table on the calibration pool")
        pool = pool_of(state, args)
        if pool["quantizer_id"] != table["quantizer_id"]:
            raise ContractError("QUANTIZER_MISMATCH", "The table and the pool use different quantizers")
        return table, pool

    def pairs_of(proposal):
        pairs = proposal["arguments"].get("pairs")
        if not isinstance(pairs, list) or not 1 <= len(pairs) <= 8 or any(
                not isinstance(p, list) or len(p) != 2 or p[0] == p[1] or any(s not in context.sites for s in p)
                for p in pairs):
            raise ContractError("SCHEMA_INVALID", "pairs must list 1..8 pairs of two distinct site ids")
        if {s for p in pairs for s in p} - set(proposal["targets"]):
            raise ContractError("TARGET_OUT_OF_SCOPE", "every site of pairs must be in targets")
        return [sorted(p) for p in pairs]

    def pair_check(proposal, state):
        pairs_of(proposal)
        sqnr_base(state, proposal["arguments"])
        no_posit_activations(pool_of(state, proposal["arguments"]))

    def estimate_pairs(proposal, state):
        base, pool = sqnr_base(state, proposal["arguments"])
        pairs = pairs_of(proposal)
        formats = pool_formats(pool)
        node = {s: context.sites[s]["node"] for p in pairs for s in p}
        response = worker.call("sqnr_pairs", _folder(run_root, proposal), {
            **cache, **_quantizer_payload(state, pool["quantizer"]), "calibration_samples": base["calibration"]["samples"],
            "pairs": [[node[a], node[b]] for a, b in pairs], "formats": formats, "candidate_specs": specs_of(pool)},
            limit["sqnr"])
        drift = max(abs(v - base["costs"][s][f]) / max(abs(base["costs"][s][f]), 1e-30)
                    for s in node for f, v in response["singles"][node[s]].items())
        if drift > 1e-6:
            raise ContractError("TOOL_RESULT_INVALID", f"single-site noise differs from the base table ({drift:.2e})")
        terms = [{"sites": [a, b], "terms": response["interactions"][f"{node[a]}|{node[b]}"]} for a, b in pairs]
        table = {k: copy.deepcopy(base[k]) for k in ("cost_unit", "quantizer_id", "calibration", "costs")}
        merged = {tuple(t["sites"]): t for t in base.get("interactions", [])}
        merged.update({tuple(t["sites"]): t for t in terms})
        table.update(method="SQNR", base_table_id=base.get("base_table_id", base["table_id"]),
                     interactions=[merged[k] for k in sorted(merged)],
                     context_id=base["context_id"] + "; interactions: the pair jointly, rest FP32",
                     definition=DEFINITIONS["SQNR"] + "; interaction = joint pair noise - the two single noises")
        table["table_id"] = table_id(table)
        return {"status": "SUCCESS", "cost_table": table, "pairs": terms, "wall_seconds": response["wall_seconds"]}

    def background_of(state, args, pool):
        candidate = state["candidates"].get(args.get("background_candidate_id"))
        if candidate is None or candidate.get("quantizer_id") != pool["quantizer_id"]:
            raise ContractError("INVALID_TARGET", "background_candidate_id must be a candidate of the pool's quantizer")
        return {context.sites[s]["node"]: c for s, c in candidate["allocation"].items()}         # candidate ids

    def refresh_check(proposal, state):
        args = proposal["arguments"]
        if args.get("calibration_samples") not in choices:
            raise ContractError("SCHEMA_INVALID", f"calibration_samples must be one of {list(choices)}")
        pool = pool_of(state, args)
        background_of(state, args, pool)
        no_posit_activations(pool)
        if proposal["action"] == "CONDITIONAL_EVAL" and (not proposal["targets"] or len(proposal["targets"]) > 8):
            raise ContractError("SCHEMA_INVALID", "targets must list 1..8 sites to measure")

    def conditional(proposal, state, nodes):
        args = proposal["arguments"]
        pool = pool_of(state, args)
        background = background_of(state, args, pool)
        response = worker.call("sqnr_conditional", _folder(run_root, proposal), {
            **cache, **_quantizer_payload(state, pool["quantizer"]), "calibration_samples": args["calibration_samples"],
            "background": background, "targets": nodes, "formats": pool_formats(pool), "candidate_specs": specs_of(pool)},
            limit["sqnr"])
        return pool, response

    def refresh(proposal, state):
        args = proposal["arguments"]
        pool, response = conditional(proposal, state, [s["node"] for s in context.data["sites"]])
        n = args["calibration_samples"]
        calibration = {"dataset_id": context.dataset("calibration")["id"], "subset": "pool", "samples": n,
                       "selection": "prefix"}
        table = {"method": "SQNR_CONDITIONAL", "cost_unit": COST_UNITS["SQNR"], "quantizer_id": pool["quantizer_id"],
                 "background_candidate_id": args["background_candidate_id"], "calibration": calibration,
                 "context_id": f"single site, the rest quantized as {args['background_candidate_id']}; "
                               f"{calibration['dataset_id']}/pool[:{n}]",
                 "costs": {s: response["costs"][v["node"]] for s, v in context.sites.items()},
                 "definition": "conditional SQNR: logit noise the site adds at the candidate format while every other "
                               "site is quantized as in the background candidate (reference: that background with "
                               "the site FP32)"}
        table["table_id"] = table_id(table)
        return {"status": "SUCCESS", "cost_table": table, "wall_seconds": response["wall_seconds"]}

    def conditional_eval(proposal, state):
        pool, response = conditional(proposal, state, [context.sites[s]["node"] for s in proposal["targets"]])
        costs = {s: response["costs"][context.sites[s]["node"]] for s in proposal["targets"]}
        return {"status": "SUCCESS", "background_candidate_id": proposal["arguments"]["background_candidate_id"],
                "pool_id": pool["pool_id"], "quantizer_id": pool["quantizer_id"],
                "summary": {"background_candidate_id": proposal["arguments"]["background_candidate_id"],
                            "costs": {s: {c: _short(v) for c, v in row.items()} for s, row in costs.items()}},
                "costs": costs,
                "cost_unit": COST_UNITS["SQNR"], "calibration_samples": proposal["arguments"]["calibration_samples"],
                "wall_seconds": response["wall_seconds"]}

    blocks = {}
    names = {n["id"]: n.get("value_name") for n in context.graph.get("nodes", [])
             if n.get("kind") in ("TENSOR", "INITIALIZER")}
    ops = {n["id"]: n for n in context.graph.get("nodes", []) if n.get("kind") == "OP"}
    by_node = {s["node"]: s["site_id"] for s in context.data["sites"]}
    for pattern in context.graph.get("pattern_report", {}).get("patterns", []):
        members = [ops[o]["name"] for o in pattern["member_op_ids"] if ops[o]["name"] in by_node]
        if pattern.get("match_status") == "VERIFIED" and members and len(pattern.get("exit_tensors", [])) == 1:
            blocks[pattern["id"]] = {"id": pattern["id"], "type": pattern.get("pattern_type"), "nodes": sorted(members),
                                     "sites": sorted(by_node[m] for m in members),
                                     "output": names[pattern["exit_tensors"][0]]}

    def block_check(proposal, state):
        ids = proposal["arguments"].get("block_ids")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 3 or any(b not in blocks for b in ids):
            raise ContractError("SCHEMA_INVALID", f"block_ids must list 1..3 of {sorted(blocks)}")
        if proposal["arguments"].get("calibration_samples") not in choices:
            raise ContractError("SCHEMA_INVALID", f"calibration_samples must be one of {list(choices)}")
        no_posit_activations(pool_of(state, proposal["arguments"]))

    def block_eval(proposal, state):
        args = proposal["arguments"]
        pool = pool_of(state, args)
        chosen = [blocks[b] for b in args["block_ids"]]
        response = worker.call("block_eval", _folder(run_root, proposal), {
            **cache, **_quantizer_payload(state, pool["quantizer"]), "calibration_samples": args["calibration_samples"],
            "blocks": [{k: b[k] for k in ("id", "nodes", "output")} for b in chosen], "formats": pool_formats(pool),
            "candidate_specs": specs_of(pool)}, limit["sqnr"])
        ratios = {b: max((abs(v["non_additivity"]) / max(v["sum_of_singles"], 1e-30)
                          for v in row.get("combos", {}).values()), default=None)
                  for b, row in response["blocks"].items()}
        return {"status": "SUCCESS", "blocks": response["blocks"], "wall_seconds": response["wall_seconds"],
                "pool_id": pool["pool_id"], "quantizer_id": pool["quantizer_id"],
                "summary": {"largest_non_additivity_over_sum_of_singles": {b: _short(v) for b, v in ratios.items()}},
                "definition": "squared error of the block output tensor, summed over images; non_additivity = joint "
                              "- sum of the single-site errors"}

    # Search: MILP -------------------------------------------------------------
    # Coordinator: compile; Evaluation: validation measurement --------------------------------
    def candidate_pool(state, candidate):
        pool = state["pools"].get(candidate.get("pool_id"))
        if pool is None:
            raise ContractError("NO_POOL", "The candidate's pool is not registered")
        return pool

    def compile_candidate(proposal, state):
        candidate = state["candidates"][proposal["arguments"]["candidate_id"]]
        pool = candidate_pool(state, candidate)
        by_site = {s["id"]: {c["id"]: c for c in s["candidates"]} for s in candidate["problem"]["sites"]}
        formats = {context.sites[site]["node"]: by_site[site][choice]["weight_format"]
                   for site, choice in candidate["allocation"].items()}
        acts = {context.sites[site]["node"]: by_site[site][choice]["activation_format"]
                for site, choice in candidate["allocation"].items()}
        response = worker.call("compile", _folder(run_root, proposal),
                               {**cache, **_quantizer_payload(state, pool["quantizer"]), "weight_formats": formats,
                                "activation_formats": acts}, limit["compile"])
        return {"status": "SUCCESS", "backend": "ONNX_MLIR_NATIVE", "artifact_kind": "native_library", **{k: response[k] for k in (
            "verified", "library", "library_bytes", "constants_bytes", "compile_seconds", "pass_warnings", "smoke",
            "prerounded_requant_max_steps", "node_formats_env_sha256", "weight_per_channel", "artifact_note")},
            "quantizer_id": pool["quantizer_id"], "wall_seconds": response["wall_seconds"]}

    def evaluate(proposal, state):
        candidate = state["candidates"][proposal["arguments"]["candidate_id"]]
        response = worker.call("evaluate", _folder(run_root, proposal), {
            "split": "validation", "library": candidate["compile_report"]["library"], "chunks": eval_chunks,
            "timeout_seconds": limit["evaluate"]}, limit["evaluate"] + 60)
        return {"status": "SUCCESS", "value": response["metrics"][metric], "metric": metric,
                "dataset_id": context.dataset("validation")["id"], "n": response["n"],
                "metrics": response["metrics"], "standard_errors": response["standard_errors"],
                "wall_seconds": response["wall_seconds"], "per_image": response["per_image"],
                "paired": paired_differences(response["per_image"], state)}

    def paired_differences(per_image, state):
        """This candidate minus each other measured candidate on the same images: the mean difference of the
        objective metric and its standard error (image by image, so much smaller than either measurement's)."""
        import numpy as np
        field = {"top1": "correct1", "loss": "loss"}[metric]
        try:
            mine = np.load(per_image)[field].astype(np.float64)
        except Exception:                          # a result without per-image data: nothing to pair
            return {}
        out = {}
        for cid, other in state["candidates"].items():
            quality = other.get("quality") or {}
            if quality.get("dataset_id") != context.dataset("validation")["id"] or not quality.get("per_image"):
                continue
            try:
                theirs = np.load(quality["per_image"])[field].astype(np.float64)
            except Exception:
                continue
            if theirs.shape != mine.shape:
                continue
            d = mine - theirs
            out[cid] = {"diff": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0}
        return out

    fixed = sorted(s for s, v in context.sites.items() if v["fixed_format"])
    activation_doc = (f"activation (optional): {{\"symmetry\": AFFINE|SYMMETRIC, \"range_method\": BASELINE_FIXED|MINMAX|"
                      f"PERCENTILE|MSE|KL, \"percentile\": 99..99.999 (PERCENTILE), \"calibration_samples\": one of "
                      f"{list(wide)}}}; default AFFINE + BASELINE_FIXED (the baselines' fixed ranges, untransformed "
                      f"model only); other methods calibrate INT8 ranges on the wide calibration subset (~10-40 s)"
                      + (f"; \"overrides\": up to {CNN_MAX_OVERRIDES}, applied in order, set the range method of the "
                         f"input and / or output tensors of groups of sites ({override_doc}); the other tensors keep the "
                         f"pool's range_method (with base_pool_id: the base pool's ranges, copied when unchanged). A "
                         f"tensor several sites read (e.g. a block input shared by conv1 and downsample) is one tensor: "
                         f"the result names the other sites an override also sets (also_sets_tensors_of). Calibration, "
                         f"previews, cost tables and the compiled candidate all use the pool's one ranges file; ADAROUND "
                         f"is refitted only on sites whose input range changes" if layered else ""))
    def quantize_seconds(proposal):
        """QUANTIZE_CANDIDATE's hold: STOCHASTIC is quick; ADAROUND runs once per INT format of at most 6 bits."""
        args = proposal.get("arguments") or {}
        if args.get("rounding") != "ADAROUND":
            return STOCHASTIC_SECONDS                  # (also PROPOSE_CANDIDATE's nearest hold, 60 s)
        formats = args.get("weight_formats") or context.data["default_weight_formats"]
        low = [f for f in formats if str(f).startswith("int") and FORMAT_BITS.get(f, 99) <= 6]
        return adaround_per_format * max(1, len(low))

    adaround_minutes = (f"{round(2 * timing['predicted']['adaround_per_format'] / 60)} min" if timing else "6-7 min")
    rounding_doc = (
        f" rounding: NEAREST (default), STOCHASTIC (seeded by seed, default 0; seconds) or ADAROUND (layer-local "
        f"AdaRound on the GPU of every weight at every format of at most 6 bits, nearest above, fitted to each layer's "
        f"INT8 input range on calibration_samples in {list(wide)} wide calibration images, default "
        f"{wide[-1] if wide else None}; about {adaround_minutes} for int4 + int6); "
        f"optimized rounding keeps the weights on the "
        f"same grid and needs INT weight formats." + ("" if gpu_worker else " ADAROUND is unavailable (no GPU worker).")
        + f" base_pool_id (optional): start from that registered pool's settings (weight_formats, "
        f"activation_formats, weight_granularity, activation, rounding with its seed and calibration_samples) and "
        f"change only the arguments given (activation merged by key: a new range_method drops the old percentile, "
        f"BASELINE_FIXED its calibration_samples); "
        + ("without it, once there is an incumbent, the incumbent's pool is the base (the result says base_rule); "
           "base_pool_id null, or no incumbent yet, starts every setting not given from its default. The result "
           if direct else "without it every setting not given takes its default. The result ")
        + f"lists derived_from, changed (from -> to), reused (activation ranges or rounded weights still valid for the "
        f"new settings) and recomputed (with the reason; e.g. ADAROUND fits each layer to its input range, so new "
        f"activation ranges recompute it), and the call holds only what it recomputes "
        + (f"({adaround_per_format} s per ADAROUND format, {STOCHASTIC_SECONDS} s STOCHASTIC, {holds['calibration']} s a "
           f"calibration, the two added when both run; {REUSE_SECONDS} s when everything is reused)." if holds else
           f"({ADAROUND_SECONDS_PER_FORMAT} s per ADAROUND format, {STOCHASTIC_SECONDS} s STOCHASTIC or a calibration, "
           f"{REUSE_SECONDS} s when everything is reused).")) if unified and wide else ""
    tools = {
        "PROPOSE_CANDIDATE": Tool(
            propose, {"tool_calls": 1}, "REAL",
            ("weight_formats", "activation_formats", "activation", "weight_granularity")
            + (("rounding", "calibration_samples", "seed", "base_pool_id") if unified else ()),
            precheck=propose_check if unified else quantizer_check(("NEAREST",)), commit="pool",
            seconds_fn=propose_seconds if unified and wide else None,
            min_seconds=SECONDS_HINT["PROPOSE_CANDIDATE"] if unified and wide else None,
            description=(("Register a candidate pool: every non-fixed site may use each of " if unified else
                          "Register a candidate pool with nearest weight rounding: every non-fixed site may use each of ")
                         + f"weight_formats ({int_offered} or posit p<N>e<ES> of {grid_text(POSIT_FORMATS)}, shorthand for the full "
                         f"names, e.g. p4e0-3 = p4e0, p4e1, p4e2, p4e3; default "
                         f"{context.data['default_weight_formats']}); fixed sites {fixed} keep int8. "
                         f"activation_formats ({list(INT_ACTIVATION_FORMATS)} or the same posits, default [int8]) "
                         f"makes the activation bits of each site a choice too: candidates become weight x activation "
                         f"(ids like int4+int6 or p6e2+p8e0; plain int4 = int8 activations), BOPs use both bit "
                         f"widths; USE_BC then adds the activation term C, the simulation estimators price int "
                         f"activations, and posit activations only USE_BC. weight_granularity: "
                         f"PER_CHANNEL (default, symmetric per output channel) or PER_TENSOR (one scale per tensor); "
                         f"p<N>e<ES> is unscaled posit<N,ES> (N bits, ES exponent bits): the same N with another ES is "
                         f"another format (other values, same bits). {activation_doc}.{rounding_doc} The new pool "
                         f"becomes the active pool.")),
        "DIAGNOSE_RISK": Tool(
            diagnose, {"tool_calls": 1}, "REAL", ("pool_id", "activation_samples"), precheck=diagnose_check,
            commit="evidence",
            description=(f"Per-site statistics: weight and MAC shares, per-channel weight outliers, relative weight "
                         f"quantization error per format, activation ranges (of pool_id; default the baseline "
                         f"ranges) and INT8 step, residual-block membership; with activation_samples (one of "
                         + (f"{list(wide)}) also the input activations' per-channel max spread and zero fraction on "
                            f"wide calibration images (FP32 inference, ~10-30 s)." if legacy else
                            f"{list(wide)}) also the input activations' per-channel max spread, zero fraction and "
                            f"magnitudes (median and 99.9th percentile of the nonzero |x|, absmax / p99.9) on wide "
                            f"calibration images (FP32 inference, ~10-30 s)."))),
        "USE_BC": Tool(
            estimator("BC"), {"tool_calls": 1}, "REAL", ("calibration_samples", "calibration_subset", "pool_id"),
            precheck=estimate_check, commit="cost_table",
            description=(f"Cost table of the BC estimator for every site and candidate of pool_id (default: active "
                         f"pool) and its quantizer, on the first calibration_samples images of calibration_subset: "
                         f"'pool' (default; the baselines' 10-class pool, samples in {list(choices)}) or 'wide' "
                         f"(many classes, samples in 64/128/256; more coverage, proportionally slower). "
                         f"{DEFINITIONS['BC']}. About 15-20 s at 10 samples.")),
        "USE_SQNR": Tool(
            estimator("SQNR"), {"tool_calls": 1}, "REAL", ("calibration_samples", "calibration_subset", "pool_id"),
            precheck=estimate_check, commit="cost_table",
            description=(f"Cost table of the SQNR estimator, same arguments as USE_BC. {DEFINITIONS['SQNR']}. "
                         f"About 10-15 s at 10 samples.")),
        "USE_OUTPUT_KL": Tool(
            estimator("OUTPUT_KL"), {"tool_calls": 1}, "REAL", ("calibration_samples", "calibration_subset", "pool_id"),
            precheck=estimate_check, commit="cost_table",
            description=f"Cost table of the OUTPUT_KL estimator, same arguments as USE_BC. {DEFINITIONS['OUTPUT_KL']}. "
                        f"About 10-15 s at 10 samples."),
        "USE_RECON_MSE": Tool(
            estimator("RECON_MSE"), {"tool_calls": 1}, "REAL", ("calibration_samples", "calibration_subset", "pool_id"),
            precheck=estimate_check, commit="cost_table",
            description=f"Cost table of the RECON_MSE estimator, same arguments as USE_BC. {DEFINITIONS['RECON_MSE']}. "
                        f"About 20 s at 10 samples."),
        "ESTIMATE_PAIR": Tool(
            estimate_pairs, {"tool_calls": 1}, "REAL", ("base_table_id", "pairs", "pool_id"), precheck=pair_check,
            commit="cost_table",
            description=("Measure pairwise interactions on top of an SQNR table (base_table_id, calibration pool): for "
                         "each pair in pairs (1..8 pairs of sites, all in targets) and each candidate combination, "
                         "the joint logit noise minus the two single noises. Registers a new table = the base costs "
                         "plus these interaction terms (the MILP then includes them; earlier pairs of the base are "
                         "kept). About 1 s per combination.")),
        "REFRESH_SENSITIVITY": Tool(
            refresh, {"tool_calls": 1}, "REAL", ("background_candidate_id", "calibration_samples", "pool_id"),
            precheck=refresh_check, commit="cost_table",
            description=("A conditional SQNR cost table around a candidate: the logit noise each site adds at each "
                         "pool format while every other site is quantized as in background_candidate_id (the "
                         "single-site SQNR table has an all-FP32 background). Use it to re-search near a candidate "
                         "when the single-site tables may mislead. About 30-40 s at 10 samples.")),
        "CONDITIONAL_EVAL": Tool(
            conditional_eval, {"tool_calls": 1}, "REAL", ("background_candidate_id", "calibration_samples", "pool_id"),
            precheck=refresh_check, commit="evidence",
            description=("Like REFRESH_SENSITIVITY for the sites in targets only (1..8): evidence, not a cost table.")),
        "ESTIMATE_BLOCK": Tool(
            block_eval, {"tool_calls": 1}, "REAL", ("block_ids", "calibration_samples", "pool_id"), precheck=block_check,
            commit="evidence",
            description=(f"Block output error of residual blocks (block_ids, 1..3 of {sorted(blocks)}): every "
                         "combination of the block's weight sites' formats, with the sum of the single-site errors "
                         "and the non-additivity. Evidence about interactions inside a block, not a cost table.")),
        "REQUEST_COMPILE": Tool(
            compile_candidate, {"tool_calls": 1}, "REAL", ("candidate_id",),
            description="Native onnx-mlir build of the candidate with its pool's quantizer and a finite-output check "
                        "(about 5-10 s)."),
        "FULL_EVAL": Tool(
            evaluate, {"tool_calls": 1, "full_evaluations": 1}, "REAL", ("candidate_id",),
            description=(f"Measure a compiled candidate on the fixed selection-validation split "
                         f"({len(context.dataset('validation')['sample_ids'])} images): reports {metric} "
                         f"(the objective), top5 and loss. About {len(context.dataset('validation')['sample_ids']) // 7} s.")),
    }
    tools.update(search_tools(n_sites=len(context.sites), max_solver_seconds=max_solver_seconds))
    tools["PREVIEW_POOL"] = Tool(
        preview, {"tool_calls": 1, "backend_calls": 1}, "REAL", ("pool_id", "calibration_samples"),
        precheck=preview_check, commit="cost_table", methods=("SQNR",),
        description=(f"Preview a candidate pool (pool_id, default the active pool): its SQNR cost table on "
                     f"calibration_samples (one of {list(choices)}, default {choices[0]}) pool images, reused when "
                     f"already registered, and one MILP at the hard constraints. preview.objective is the best "
                     f"allocation's predicted damage per calibration image ({COST_UNITS['SQNR']} summed over sites, "
                     f"divided by the images): the same unit for every pool and sample count, so pools with "
                     f"different quantizers can be compared by it (lower is better). The "
                     f"table is registered like USE_SQNR's; "
                     + (f"the allocation is registered as a candidate (candidate_id; the one SOLVE_MILP on that table "
                        f"finds), ready for REQUEST_COMPILE and FULL_EVAL." if direct else
                        f"no candidate is registered.")))
    if wide:
        if not unified:
            tools["QUANTIZE_CANDIDATE"] = Tool(
                quantize, {"tool_calls": 1}, "REAL",
                ("weight_formats", "activation_formats", "activation", "weight_granularity", "rounding",
                 "calibration_samples", "seed"),
                precheck=quantizer_check(("STOCHASTIC", "ADAROUND")), commit="pool",
                seconds_fn=quantize_seconds, min_seconds=STOCHASTIC_SECONDS,
                description=(f"Register a candidate pool like PROPOSE_CANDIDATE, but with optimized weight rounding: "
                             f"rounding STOCHASTIC (seeded, seconds) or ADAROUND (layer-local AdaRound on the GPU of every "
                             f"weight at every format of at most 6 bits, nearest above, with calibration_samples in "
                             f"{list(wide)} wide calibration images; about 6-7 min for int4 + int6). Weights stay on the same "
                             f"per-channel grid. {activation_doc}.")
                + ("" if gpu_worker else " ADAROUND is unavailable (no GPU worker)."))
        if gpu_worker is not None:
            tools["USE_HAWQ"] = Tool(
                estimator("HAWQ"), {"tool_calls": 1}, "REAL",
                ("calibration_samples", "calibration_subset", "pool_id", "hutchinson_probes"),
                precheck=estimate_check, commit="cost_table",
                description=(f"Cost table of the HAWQ estimator, same arguments as USE_BC plus hutchinson_probes (one "
                             f"of {list(HUTCHINSON_PROBES)}, default 100). {DEFINITIONS['HAWQ']}. Weight error only "
                             f"(per-channel INT, INT8 activations). About "
                             + (f"{hawq_hold(10, 50, 'predicted')} s (10 samples, 50 probes) to "
                                f"{hawq_hold(64, 200, 'predicted')} s (64 samples, 200 probes) on this model." if timing
                                else "5 s (10 samples, 50 probes) to 25 s (64 samples, 100 probes).")),
                seconds_fn=(lambda proposal: hawq_hold(
                    int((proposal.get("arguments") or {}).get("calibration_samples", 64)),
                    int((proposal.get("arguments") or {}).get("hutchinson_probes", 100)))) if timing else None)
            tools["OS_PLUS"] = Tool(
                os_plus, {"tool_calls": 1}, "REAL", ("calibration_samples", "symmetry", "weight_format"),
                precheck=os_plus_check,
                commit="model",
                description=(f"OS+ on the convolution sites in targets (not {first_conv}): per input channel, the best of "
                             f"no change, shift z = (max + min) / 2, scale s >= 1, or both, by the conv output error "
                             f"with INT8 inputs (symmetry AFFINE|SYMMETRIC, default SYMMETRIC) and weights of "
                             f"weight_format (an INT format, default int8; folding s into W raises per-channel max |W|, which costs "
                             f"most at low bits, so use the format the site will get; the result reports the error at "
                             f"int4/int6/int8) on wide calibration "
                             f"images (calibration_samples in {list(wide)}, default 256); only improved targets are "
                             f"rewritten (explicit zero padding, W * s, b + sum W z) and checked for FP32 equivalence; "
                             f"rejected when no target improves. It "
                             f"creates a new model version from the untransformed model: pools, cost tables and "
                             f"candidates of the previous version no longer apply, and the baseline ranges do not "
                             f"cover it. NONE returns to the untransformed model. About 1-2 min."))
    for name, tool in tools.items():
        tool.seconds_hint = SECONDS_HINT.get(name, 60)
    if unified and wide:                     # the unified tool's dearest call: QUANTIZE_CANDIDATE's
        tools["PROPOSE_CANDIDATE"].seconds_hint = SECONDS_HINT["QUANTIZE_CANDIDATE"]
    if holds:                                # measured: the dearest calls of this model
        if unified and wide:
            tools["PROPOSE_CANDIDATE"].seconds_hint = 3 * adaround_per_format + holds["calibration"]
        if "QUANTIZE_CANDIDATE" in tools:
            tools["QUANTIZE_CANDIDATE"].seconds_hint = 3 * adaround_per_format
        if "USE_HAWQ" in tools:
            tools["USE_HAWQ"].seconds_hint = hawq_hold(64, max(HUTCHINSON_PROBES))
    unknown = set(disabled_tools) - set(tools)
    if unknown:
        raise ContractError("CONFIG_INVALID", f"cannot disable unregistered tools {sorted(unknown)}")
    return {name: tool for name, tool in tools.items() if name not in disabled_tools}


TIMING_SCHEMA = "agentic-mpq-timing/1"   # timing_profile.json (check-cnn-context): per-model holds
STOCHASTIC_SECONDS = 60                 # QUANTIZE_CANDIDATE with STOCHASTIC rounding: like PROPOSE_CANDIDATE
REUSE_SECONDS = 5                       # 0.40 PROPOSE_CANDIDATE from a base pool that recomputes nothing
PARTIAL_ADAROUND_MIN_SECONDS = 30       # 0.41: AdaRound refitted on the sites whose input range changes
AGENT_ONLY_CONFIG = ("preview_candidates", "incumbent_base")     # 0.42 run config; a rule policy runs without them
INCUMBENT_BASE_NOTE = ("base_pool_id was not given: the incumbent's pool is the base; base_pool_id null starts from "
                       "the experiment defaults")
CNN_MAX_OVERRIDES = 4                   # 0.41 activation.overrides
OVERRIDE_DOC = ("an override is {{\"sites\": [site ids] | \"name_prefix\": <start of site names, e.g. {prefix}>, "
                "\"tensor\": input|output|both (default both), \"range_method\": BASELINE_FIXED|MINMAX|PERCENTILE|MSE|KL, "
                "\"percentile\": 99..100 (PERCENTILE, default 99.99)}}")


def _stage_of(name: str) -> str:
    """A site name's stage: 'layer3' (ResNet layer3.0.conv1), 'blocks.3' (timm blocks.3.1.conv_pw), else its first part."""
    parts = name.split(".")
    if len(parts) > 1 and parts[1].isdigit() and not parts[0][-1:].isdigit():
        return ".".join(parts[:2])
    return parts[0]


def _stage_example(names) -> str:
    """The override doc's name_prefix example: the middle stage of the model in order (ResNet18: layer3)."""
    stages = list(dict.fromkeys(_stage_of(n) for n in names))
    return stages[len(stages) // 2]
ADAROUND_SECONDS_PER_FORMAT = 210       # GPU AdaRound of every weight at one format (int4 + int6: about 6-7 min)


# Seconds held from tool_seconds before a call: typical upper estimates on the 12-core CPU / RTX 3060 of the
# ResNet18 runs (charged the measured time afterwards; a longer call is still charged in full).
SECONDS_HINT = {"PROPOSE_CANDIDATE": 60, "QUANTIZE_CANDIDATE": 3 * ADAROUND_SECONDS_PER_FORMAT, "OS_PLUS": 300, "SELECT_CANDIDATE_POOL": 5,
                "SELECT_SEARCH_SCOPE": 5, "SELECT_INTERACTION_SCOPE": 5, "DIAGNOSE_RISK": 60, "USE_BC": 300,
                "USE_SQNR": 120, "USE_OUTPUT_KL": 120, "USE_RECON_MSE": 120, "USE_HAWQ": 120, "ESTIMATE_PAIR": 120,
                "REFRESH_SENSITIVITY": 120, "CONDITIONAL_EVAL": 60, "ESTIMATE_BLOCK": 60, "SOLVE_MILP": 60,
                "RUN_SEARCH_BACKEND": 60, "PROPOSE_VALIDATION_CANDIDATES": 300, "REQUEST_COMPILE": 120,
                "FULL_EVAL": 300, "PREVIEW_POOL": 150}


def evaluate_test(context: CNNContext, run_dir: str | Path, worker: Worker, *, chunks: int = 12,
                  timeout: float = 7200) -> dict:
    """After a run ends: the incumbent on the held-out test split, next to the hidden baseline reference."""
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
        "timeout_seconds": timeout}, timeout + 60)
    reference = json.loads((context.root / "baseline_reference.json").read_text())
    pool = state.get("pools", {}).get(candidate.get("pool_id"), {})
    report = {"run_status": state["status"], "incumbent": state["incumbent"], "allocation": candidate["allocation"],
              "quantizer": pool.get("quantizer"), "model_version": candidate["versions"]["model"],
              "resources": {k: candidate["search_report"].get(k) for k in ("size_bytes", "bops")},
              "constraints": state["config"]["constraints"], "dataset_id": context.dataset("test")["id"],
              "n": response["n"], "metrics": response["metrics"], "standard_errors": response["standard_errors"],
              "validation_quality": candidate["quality"], "per_image": response["per_image"],
              "baseline_reference_test": {cid: {k: v for k, v in r.items() if k.startswith("test_") or k == "labels"}
                                          for cid, r in reference["configs"].items()}}
    (run_dir / "test_report.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return report


def rule_config(config: dict) -> dict:
    """A rule policy's run config: without the 0.42 agent bookkeeping (AGENT_ONLY_CONFIG)."""
    return {k: v for k, v in config.items() if k not in AGENT_ONLY_CONFIG}


def run_cnn(context: CNNContext, output: str | Path, policy_backend, model: dict, worker: Worker, *,
            point: str = "knee", metric: str = "top1", budgets: dict | None = None, variant: str = "FOUR_AGENT",
            llm_ledger=None, context_settings=None, prompt_profile: str | None = None, rule: bool = False,
            **tool_options) -> dict:
    """One run with the real tools; every decision comes from ``policy_backend``. With ``llm_ledger``,
    LLM requests are charged to the Runtime's llm_micro_usd grants. ``rule``: a rule policy's run, without the 0.42
    agent bookkeeping (AGENT_ONLY_CONFIG), so that rules keep the pools and candidates they had before."""
    from .runtime import Runtime
    from .storage import ArtifactStore
    try:
        import scipy.optimize  # noqa: F401   (SOLVE_MILP runs HiGHS in this process)
    except ImportError as error:
        raise ContractError("DEPENDENCY_MISSING", "SOLVE_MILP needs SciPy: run with the onnx-mlir venv python") from error
    out = Path(output).resolve()
    if (out / "state.json").exists():
        raise ContractError("RUN_EXISTS", "Run already exists; use a new output directory")
    store = ArtifactStore(out)
    graph_ref = store.put(context.graph)
    store.write("context_ref.json", {"context_dir": str(context.root), "context_sha256": _sha(context.root / "context.json"),
                                     "resource_point": point, "metric": metric})
    config = context.experiment_config(point=point, metric=metric, budgets=budgets, variant=variant,
                                       prompt_profile=prompt_profile)
    if context_settings is not None:                  # agentic-mpq-context/1 (None: FULL, as before)
        config["context"] = dict(context_settings)
    if rule:
        config = rule_config(config)
    runtime = Runtime(config, store, cnn_tools(context, out, worker, metric=metric, prompt_profile=prompt_profile,
                                               **tool_options),
                      set(context.allocation_sites), model=model, evidence={"graph": graph_ref})
    if llm_ledger is not None:
        llm_ledger.account = runtime
    return runtime.run(policy_backend)
