"""Explicit commands. Live API calls happen only in probe / live-demo / cnn-run --policy live, and only with
--allow-live. Commands that run the real CNN tools need the onnx-mlir venv (onnx, onnxruntime, SciPy)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .cnn_tools import CNNContext, Worker, evaluate_test, prepare_context, run_cnn
from .lm_tools import LMContext, LMWorker, lm_check_evaluator, lm_evaluate_test, prepare_lm_context, run_lm
from .moe_tools import MoEContext, MoEWorker, moe_evaluate_test, moe_m0_checks, prepare_moe_context, run_moe
from .config import read_config, shared_model
from .context import resolve_settings
from .contracts import ContractError
from .demo import run_demo, run_live_demo
from .live import LLMLedger, live_backend, load_probe, probe, _new_dir
from .graph import build_graph, load_onnx_graph
from .policies import RulePolicy
from .storage import ArtifactStore
from .tools import LegacyBaselineAdapter, solve_allocation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPILER_ROOT = PROJECT_ROOT.parents[1]
WORKSPACE = COMPILER_ROOT.parent
DEFAULT_BACKEND_CONFIG = PROJECT_ROOT.parent / "agentic_mpq_spec_v0.2/configs/llm_backend.example.yaml"
LIVE_BACKEND_CONFIG = PROJECT_ROOT / "configs/openrouter_live.yaml"
# the legacy pipeline needs onnx / onnxruntime, which the system interpreter does not have
LEGACY_PYTHON = COMPILER_ROOT / "venv/bin/python"
MIXED_PRECISION = COMPILER_ROOT / "experiments/mixed_precision"
GPU_PYTHON = WORKSPACE / "HTQ/.venv/bin/python"      # CUDA PyTorch: AdaRound and the OS+ search
# Qwen3-0.6B: the ONNX export, the HF checkpoint / tokenizer and the native BC reference run of the research rounds
QWEN3_SOURCE = MIXED_PRECISION / "runs/qwen3_prepare_20261011"
QWEN3_HF = MIXED_PRECISION / "qwen3_assets/model"
QWEN3_REFERENCE = MIXED_PRECISION / "runs/native_eps_fix_20261014/qwen3"
# OLMoE-1B-7B: BF16 checkpoint, the research rounds' calibration windows, fixed ranges and corrected static BC table
OLMOE_MODEL = MIXED_PRECISION / "olmoe_assets/model"
OLMOE_CALIBRATION = MIXED_PRECISION / "runs/olmoe_fixed_route_20261015/tokens_calibration.npy"
OLMOE_RANGES = MIXED_PRECISION / "runs/olmoe_multipoint_20261015/ranges.json"
OLMOE_TABLE = MIXED_PRECISION / "runs/olmoe_proxy_refresh_20261022/table_static.json"


def _worker_options(command):
    command.add_argument("--worker-python", type=Path, default=LEGACY_PYTHON,
                         help="interpreter of the numerical worker (onnx-mlir venv)")
    command.add_argument("--mixed-precision-dir", type=Path, default=MIXED_PRECISION)


def _context_arguments(command):
    command.add_argument("--context-mode", choices=["COMPACT", "FULL"], default="COMPACT",
                         help="agentic-mpq-context/1: COMPACT (bounded observations and history; default) or FULL (the "
                              "earlier observation and append-only history, the control)")
    command.add_argument("--history-mode", choices=["BOUNDED", "APPEND_ONLY"], default=None,
                         help="COMPACT only (default BOUNDED; a live BOUNDED run needs a probe run with "
                              "--history-mode BOUNDED); APPEND_ONLY keeps the whole history (single-turn reduction)")


def _context_settings(args):
    if args.context_mode == "FULL":
        if args.history_mode not in (None, "APPEND_ONLY"):
            raise ContractError("CONFIG_INVALID", "FULL keeps the append-only history")
        return resolve_settings({"mode": "FULL"})
    return resolve_settings({"mode": "COMPACT", "history_mode": args.history_mode or "BOUNDED"})


def parser():
    result = argparse.ArgumentParser(description="Agentic MPQ implementation foundation")
    sub = result.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect-config", help="Inspect configured shared model without network access")
    inspect.add_argument("--backend-config", type=Path, default=DEFAULT_BACKEND_CONFIG)
    demo = sub.add_parser("demo", help="Run a labelled synthetic four-role integration scenario, no API or model inference")
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--backend-config", type=Path, default=DEFAULT_BACKEND_CONFIG)
    demo.add_argument("--solver", choices=["EXHAUSTIVE_REFERENCE", "MILP_HIGHS"], default="EXHAUSTIVE_REFERENCE")
    graph = sub.add_parser("graph", help="Build QHHG from an ONNX model or a JSON graph description")
    graph.add_argument("input", type=Path)
    graph.add_argument("--output", type=Path, required=True)
    solve = sub.add_parser("solve", help="Solve an explicit versioned cost problem; no model execution")
    solve.add_argument("input", type=Path)
    solve.add_argument("--output", type=Path)
    live_probe = sub.add_parser("probe", help="Live tool-calling probe of the shared model (a few cents): two turns "
                                              "(APPEND_ONLY) or three with a history compaction (BOUNDED); writes probe.json")
    live_probe.add_argument("--backend-config", type=Path, default=LIVE_BACKEND_CONFIG)
    live_probe.add_argument("--history-mode", choices=["BOUNDED", "APPEND_ONLY"], default="BOUNDED",
                            help="the history mode the probe covers (runs default to COMPACT / BOUNDED)")
    live_probe.add_argument("--output", type=Path, required=True)
    live_probe.add_argument("--allow-live", action="store_true", help="required: this sends paid API requests")
    live = sub.add_parser("live-demo", help="Synthetic four-role scenario with every decision made by the live model")
    live.add_argument("--backend-config", type=Path, default=LIVE_BACKEND_CONFIG)
    live.add_argument("--probe", type=Path, required=True, help="probe.json written by the probe command")
    live.add_argument("--output", type=Path, required=True)
    live.add_argument("--solver", choices=["EXHAUSTIVE_REFERENCE", "MILP_HIGHS"], default="EXHAUSTIVE_REFERENCE")
    live.add_argument("--allow-live", action="store_true", help="required: this sends paid API requests")
    _context_arguments(live)
    bench = sub.add_parser("context-bench", help="Offline FULL vs COMPACT request sizes on synthetic dense / MoE "
                                                 "fixtures: rule policy behind a fake transport, no model, no API")
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--scales", nargs="+", choices=["dense", "moe"], default=["dense", "moe"])
    prepare = sub.add_parser("prepare-cnn-context",
                             help="Data splits, sites, ranges and hidden baseline reference of a CNN run (no agent)")
    prepare.add_argument("--model", choices=["resnet18", "mobilenetv2", "efficientnet_b0"], default="resnet18")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--validation-images", type=int, default=1000)
    prepare.add_argument("--calibration-images", type=int, default=64)
    prepare.add_argument("--split-seed", type=int, default=20261113)
    prepare.add_argument("--wide-calibration-images", type=int, default=1024,
                         help="random many-class training images for ranges, AdaRound and OS+ (0: none)")
    prepare.add_argument("--caps", type=Path, help="resource caps (caps.json format) when the baseline run has none")
    _worker_options(prepare)
    check = sub.add_parser("check-cnn-context",
                           help="Readiness check of a CNN context (no LLM): every tool once, timing probes of the dear "
                                "ones, timing_profile.json beside the context (the tools' holds on this machine)")
    check.add_argument("--context", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True, help="new folder for the report and the smoke run")
    check.add_argument("--point", default="aggressive")
    check.add_argument("--report-only", action="store_true", help="measure and report, write no timing_profile.json")
    check.add_argument("--gpu-python", type=Path, default=GPU_PYTHON)
    _worker_options(check)
    cnn = sub.add_parser("cnn-run", help="Four-role run with the real CNN tools (rule policy or the live model)")
    cnn.add_argument("--context", type=Path, required=True)
    cnn.add_argument("--output", type=Path, required=True)
    cnn.add_argument("--policy", choices=["rule", "live"], required=True)
    cnn.add_argument("--point", choices=["aggressive", "knee", "loose"], default="knee",
                     help="hard caps: the CNN baselines' resource point of this name")
    cnn.add_argument("--metric", choices=["top1", "loss"], default="top1")
    cnn.add_argument("--variant", choices=["FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"], default="FOUR_AGENT")
    _context_arguments(cnn)
    cnn.add_argument("--disable-tool", action="append", default=[], metavar="ACTION",
                     help="leave a tool action out of the experiment (repeatable), e.g. USE_HAWQ")
    cnn.add_argument("--budgets", type=Path, help="JSON object replacing the default budgets")
    cnn.add_argument("--eval-chunks", type=int, default=12, help="processes per validation evaluation")
    cnn.add_argument("--rule-calibration-samples", type=int, default=10)
    cnn.add_argument("--rule-preview-quantizers", type=json.loads, default=None, metavar="JSON",
                     help='rule policy: register and PREVIEW_POOL each quantizer, keep the lowest preview, e.g. '
                          '[{"rounding": "NEAREST"}, {"rounding": "ADAROUND"}, '
                          '{"rounding": "NEAREST", "activation": {"range_method": "MSE"}}]')
    cnn.add_argument("--rule-preview-samples", type=int, default=None,
                     help="rule policy: calibration images of each PREVIEW_POOL (default --rule-calibration-samples)")
    cnn.add_argument("--rule-estimators", nargs="+", default=["BC", "SQNR"], choices=["BC", "SQNR"],
                     help="rule policy: cost tables to build, in order (the first one drives the extra candidates)")
    cnn.add_argument("--rule-min-candidates", type=int, default=2,
                     help="rule policy: validated candidates to collect (MILP again, excluding those found)")
    cnn.add_argument("--rule-rounding", choices=["NEAREST", "STOCHASTIC", "ADAROUND"], default="NEAREST")
    cnn.add_argument("--rule-weight-formats", type=lambda text: [f for f in text.split(",") if f], default=None,
                     metavar="F1,F2,...", help="rule policy weight formats, e.g. int4,int5,int6,int7,int8 "
                                               "(default: the tool's default grid)")
    cnn.add_argument("--rule-activation-formats", type=lambda text: [f for f in text.split(",") if f], default=None,
                     metavar="F1,F2,...", help="rule policy activation formats of every pool, e.g. int6,int8 "
                                               "(default: int8 only)")
    cnn.add_argument("--rule-activation", type=json.loads, default=None,
                     help='rule policy activation quantizer, JSON, e.g. {"symmetry": "SYMMETRIC", "range_method": "MSE"}')
    cnn.add_argument("--prompt-profile", choices=["0.42", "0.41", "0.40", "0.39", "0.36"], default=None,
                     help="default / 0.42: the current prompt and tools (a pool's auto preview registers its MILP "
                          "allocation as a candidate; PROPOSE_CANDIDATE without base_pool_id starts from the "
                          "incumbent's pool); 0.41: without those two (activation.overrides per group of sites); "
                          "0.40: one pool tool with base_pool_id, no range overrides; 0.39: the "
                          "frozen H3 version (PROPOSE_CANDIDATE + QUANTIZE_CANDIDATE); 0.36: the frozen 0.36 prompt "
                          "texts, config and diagnosis fields (an ablation of 0.37-0.39)")
    cnn.add_argument("--rule-weight-granularity", choices=["PER_CHANNEL", "PER_TENSOR"], default=None,
                     help="rule policy INT weight scale granularity (default: the tool's, PER_CHANNEL)")
    cnn.add_argument("--gpu-python", type=Path, default=GPU_PYTHON,
                     help="interpreter of the GPU worker (AdaRound, OS+); a missing file disables those tools")
    cnn.add_argument("--probe", type=Path, help="probe.json (live policy)")
    cnn.add_argument("--backend-config", type=Path, default=LIVE_BACKEND_CONFIG)
    cnn.add_argument("--allow-live", action="store_true", help="required for the live policy: paid API requests")
    _worker_options(cnn)
    test = sub.add_parser("evaluate-test", help="After a run ended: its incumbent on the held-out test split (once)")
    test.add_argument("--context", type=Path, required=True)
    test.add_argument("--run", type=Path, required=True)
    test.add_argument("--eval-chunks", type=int, default=12)
    _worker_options(test)
    lm_prepare = sub.add_parser("prepare-lm-context",
                                help="Sites, article-isolated validation / test windows, calibration and caps of a "
                                     "dense causal-LM run (no agent)")
    lm_prepare.add_argument("--model", default="qwen3", help="name recorded in the context")
    lm_prepare.add_argument("--output", type=Path, required=True)
    lm_prepare.add_argument("--source-dir", type=Path, default=QWEN3_SOURCE,
                            help="qwen3_prepare.py output: model.onnx, node_mapping.json, validation_tokens.npy")
    lm_prepare.add_argument("--hf-dir", type=Path, default=QWEN3_HF, help="HF checkpoint (hashed)")
    lm_prepare.add_argument("--tokenizer-dir", type=Path, default=QWEN3_HF)
    lm_prepare.add_argument("--reference-dir", type=Path, default=QWEN3_REFERENCE,
                            help="native BC run of the same calibration (table.json, ranges_by_point.json); "
                                 "'none': ranges from onnxruntime, fixed caps (tiny models)")
    lm_prepare.add_argument("--validation-articles", type=int, default=32)
    lm_prepare.add_argument("--test-articles", type=int, default=64)
    lm_prepare.add_argument("--split-seed", type=int, default=20261114)
    lm_prepare.add_argument("--vocab-size", type=int, help="tokens taken mod this (tiny random models)")
    _worker_options(lm_prepare)
    lm = sub.add_parser("lm-run", help="Agent run with the real dense causal-LM tools (rule policy or the live model)")
    lm.add_argument("--context", type=Path, required=True)
    lm.add_argument("--output", type=Path, required=True)
    lm.add_argument("--policy", choices=["rule", "live"], required=True)
    lm.add_argument("--point", choices=["aggressive", "knee", "loose"], default="knee")
    lm.add_argument("--variant", choices=["FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"], default="FOUR_AGENT")
    _context_arguments(lm)
    lm.add_argument("--disable-tool", action="append", default=[], metavar="ACTION")
    lm.add_argument("--budgets", type=Path, help="JSON object replacing the default budgets")
    lm.add_argument("--eval-chunks", type=int, default=8, help="processes per validation evaluation")
    lm.add_argument("--rule-calibration-samples", type=int, default=10)
    lm.add_argument("--rule-estimators", nargs="+", default=["BC"], choices=["BC", "SQNR"],
                    help="cost tables the rule policy builds (one MILP allocation each)")
    lm.add_argument("--rule-weight-formats", type=lambda text: [f for f in text.split(",") if f], default=None,
                    metavar="F1,F2,...", help="rule policy weight formats (default: the tool's default)")
    lm.add_argument("--rule-activation-formats", type=lambda text: [f for f in text.split(",") if f], default=None,
                    metavar="F1,F2,...", help="rule policy activation formats (default: the tool's default)")
    lm.add_argument("--rule-min-candidates", type=int, default=2,
                    help="rule policy: validated candidates to collect (MILP again, excluding those found)")
    lm.add_argument("--rule-rounding", choices=["NEAREST", "STOCHASTIC", "ADAROUND"], default="NEAREST",
                    help="rule policy weight rounding (STOCHASTIC / ADAROUND: QUANTIZE_CANDIDATE)")
    lm.add_argument("--rule-weight-granularity", choices=["PER_CHANNEL", "PER_TENSOR"], default=None,
                    help="rule policy INT weight scale granularity (default: the tool's, PER_CHANNEL)")
    lm.add_argument("--rule-activation", type=json.loads, default=None,
                    help='rule policy activation quantizer, JSON (the tool\'s activation argument), e.g. '
                         '{"symmetry": "SYMMETRIC", "range_method": "MSE", "range_bits": 8}')
    lm.add_argument("--rule-preview-samples", type=int, default=None,
                    help="rule policy: calibration windows of each PREVIEW_POOL (default --rule-calibration-samples)")
    lm.add_argument("--rule-preview-quantizers", type=json.loads, default=None, metavar="JSON",
                    help='rule policy: register and PREVIEW_POOL each quantizer, keep the lowest preview, e.g. '
                         '[{"rounding": "NEAREST"}, {"rounding": "NEAREST", "activation": {"range_method": "MSE"}}, '
                         '{"rounding": "NEAREST", "weight_granularity": "PER_TENSOR"}]')
    lm.add_argument("--gpu-python", type=Path, default=GPU_PYTHON,
                    help="interpreter of the GPU worker (USE_SQNR); a missing file disables those tools")
    lm.add_argument("--probe", type=Path, help="probe.json (live policy)")
    lm.add_argument("--backend-config", type=Path, default=LIVE_BACKEND_CONFIG)
    lm.add_argument("--allow-live", action="store_true", help="required for the live policy: paid API requests")
    _worker_options(lm)
    lm_check = sub.add_parser("lm-check-evaluator",
                              help="Before any run: the evaluator on an FP32 native build vs HF PyTorch (hidden)")
    lm_check.add_argument("--context", type=Path, required=True)
    lm_check.add_argument("--splits", nargs="+", default=["validation", "test"])
    lm_check.add_argument("--eval-chunks", type=int, default=8)
    _worker_options(lm_check)
    lm_test = sub.add_parser("lm-evaluate-test", help="After an LM run ended: its incumbent on the test windows (once)")
    lm_test.add_argument("--context", type=Path, required=True)
    lm_test.add_argument("--run", type=Path, required=True)
    lm_test.add_argument("--eval-chunks", type=int, default=8)
    _worker_options(lm_test)
    moe_prepare = sub.add_parser("prepare-moe-context",
                                 help="Expert sites, coverage, article-isolated windows, FP32 routes and caps of an "
                                      "MoE run (no agent; GPU worker)")
    moe_prepare.add_argument("--model", default="olmoe-1b-7b", help="name recorded in the context")
    moe_prepare.add_argument("--output", type=Path, required=True)
    moe_prepare.add_argument("--tiny", action="store_true",
                             help="a random 3-layer, 8-expert OLMoE (engineering checks only): articles for "
                                  "calibration, ranges from the FP32 calibration taps, fixed caps")
    moe_prepare.add_argument("--model-dir", type=Path, default=OLMOE_MODEL)
    moe_prepare.add_argument("--tokenizer-dir", type=Path, default=OLMOE_MODEL)
    moe_prepare.add_argument("--calibration-tokens", type=Path, default=OLMOE_CALIBRATION)
    moe_prepare.add_argument("--reference-ranges", type=Path, default=OLMOE_RANGES)
    moe_prepare.add_argument("--reference-table", type=Path, default=OLMOE_TABLE,
                             help="corrected static BC table of the same calibration (caps, reproduction check)")
    moe_prepare.add_argument("--calibration-articles", type=int, default=4, help="--tiny only")
    moe_prepare.add_argument("--validation-articles", type=int, default=32)
    moe_prepare.add_argument("--test-articles", type=int, default=64)
    moe_prepare.add_argument("--split-seed", type=int, default=20261114)
    moe_prepare.add_argument("--vocab-size", type=int, help="tokens taken mod this (--tiny: 256)")
    moe_prepare.add_argument("--worker-python", type=Path, default=GPU_PYTHON)
    moe_prepare.add_argument("--data-python", type=Path, default=LEGACY_PYTHON,
                             help="interpreter of the article / tokenizer step (needs pyarrow: onnx-mlir venv)")
    moe_prepare.add_argument("--mixed-precision-dir", type=Path, default=MIXED_PRECISION)
    moe_check = sub.add_parser("moe-check", help="Before any run: M0 checks of an MoE context (hidden from agents)")
    moe_check.add_argument("--context", type=Path, required=True)
    moe_check.add_argument("--windows", type=int, default=2)
    moe_check.add_argument("--worker-python", type=Path, default=GPU_PYTHON)
    moe_check.add_argument("--mixed-precision-dir", type=Path, default=MIXED_PRECISION)
    moe = sub.add_parser("moe-run", help="Agent run with the MoE tools (rule policy or the live model)")
    moe.add_argument("--context", type=Path, required=True)
    moe.add_argument("--output", type=Path, required=True)
    moe.add_argument("--policy", choices=["rule", "live"], required=True)
    moe.add_argument("--point", choices=["aggressive", "knee", "loose"], default="knee")
    moe.add_argument("--variant", choices=["FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"], default="FOUR_AGENT")
    _context_arguments(moe)
    moe.add_argument("--disable-tool", action="append", default=[], metavar="ACTION")
    moe.add_argument("--budgets", type=Path, help="JSON object replacing the default budgets")
    moe.add_argument("--max-solver-seconds", type=float, default=600)
    moe.add_argument("--probe", type=Path, help="probe.json (live policy)")
    moe.add_argument("--backend-config", type=Path, default=LIVE_BACKEND_CONFIG)
    moe.add_argument("--allow-live", action="store_true", help="required for the live policy: paid API requests")
    moe.add_argument("--worker-python", type=Path, default=GPU_PYTHON)
    moe.add_argument("--mixed-precision-dir", type=Path, default=MIXED_PRECISION)
    moe_test = sub.add_parser("moe-evaluate-test", help="After an MoE run ended: its incumbent on the test windows")
    moe_test.add_argument("--context", type=Path, required=True)
    moe_test.add_argument("--run", type=Path, required=True)
    moe_test.add_argument("--worker-python", type=Path, default=GPU_PYTHON)
    moe_test.add_argument("--mixed-precision-dir", type=Path, default=MIXED_PRECISION)
    for name in ("baseline-plan", "baseline-run"):
        baseline = sub.add_parser(name, help="Plan or explicitly execute the isolated frozen legacy baseline")
        baseline.add_argument("--repo", type=Path, default=COMPILER_ROOT)
        baseline.add_argument("--python", dest="python_executable",
                              default=str(LEGACY_PYTHON) if LEGACY_PYTHON.exists() else sys.executable)
        baseline.add_argument("--model", required=True, choices=["resnet18", "mobilenetv2", "efficientnet_b0", "gpt2", "bert", "qwen3"])
        baseline.add_argument("--run-dir", type=Path, required=True)
        baseline.add_argument("--timeout-seconds", type=float, required=True)
        baseline.add_argument("--solver-time-limit", type=float, default=10)
        baseline.add_argument("--num-eval", type=int, default=1000)
        baseline.add_argument("--images-dir", type=Path)
    return result


def _live_run(args, run):
    """A run whose decisions come from the live model; LLM usage charged to the run's budget and written out."""
    if args.probe is None:
        raise ContractError("CONFIG_INVALID", "the live policy needs --probe")
    config = read_config(args.backend_config)
    evidence = load_probe(args.probe)
    out = _new_dir(args.output)
    ledger = LLMLedger(out / "llm_ledger.jsonl", config.get("pricing", {}))
    backend = live_backend(config, evidence, ledger, allow_live=True)
    model = {"model_id": backend.model_id, "source": backend.model_source, "provider_only": backend.providers,
             "reasoning_effort": backend.reasoning_effort, "probe_evidence_ref": evidence["evidence_ref"],
             "live_api_called": True}
    try:
        result = run(out, backend, model, ledger)
    finally:
        (out / "llm_usage.json").write_text(json.dumps(ledger.summary(), indent=1, allow_nan=False) + "\n")
    return {**result, "llm_usage": ledger.summary()}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "inspect-config":
            model = shared_model(args.backend_config)
            config = read_config(args.backend_config)
            result = {"shared_model": model, "provider": config.get("provider"),
                      "live_api_called": False, "implementation_status": "OFFLINE_FOUNDATION",
                      "unresolved_live_settings": [key for key, value in {
                          "routing.provider_only": config.get("routing", {}).get("provider_only"),
                          "request.max_output_tokens": config.get("request", {}).get("max_output_tokens"),
                          "request.request_timeout_seconds": config.get("request", {}).get("request_timeout_seconds"),
                          "request.max_attempts": config.get("request", {}).get("max_attempts"),
                          "budgets.max_llm_tokens": config.get("budgets", {}).get("max_llm_tokens"),
                          "budgets.max_usd": config.get("budgets", {}).get("max_usd"),
                      }.items() if value is None]}
        elif args.command == "demo":
            result = run_demo(args.output, shared_model(args.backend_config), backend=args.solver)
        elif args.command in ("probe", "live-demo") and not args.allow_live or (
                args.command in ("cnn-run", "lm-run", "moe-run") and args.policy == "live" and not args.allow_live):
            raise ContractError("LIVE_DISABLED", f"{args.command} sends paid API requests; pass --allow-live")
        elif args.command == "prepare-cnn-context":
            worker = Worker(args.worker_python, args.mixed_precision_dir, model=args.model)
            context = prepare_context(args.output, worker, validation_images=args.validation_images,
                                      calibration_images=args.calibration_images, split_seed=args.split_seed,
                                      wide_calibration_images=args.wide_calibration_images, caps_path=args.caps)
            result = {"status": "PREPARED", "context": str(args.output / "context.json"),
                      "sites": len(context["sites"]),
                      "datasets": {k: v["size"] for k, v in context["datasets"].items()},
                      "resource_points": context["resource_points"]}
        elif args.command == "check-cnn-context":
            from .readiness import check_cnn_context
            context = CNNContext(args.context)
            worker = Worker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            gpu = (Worker(args.gpu_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
                   if args.gpu_python.is_file() else None)
            report = check_cnn_context(args.context, args.output, worker=worker, gpu_worker=gpu,
                                       report_only=args.report_only, point=args.point)
            result = {k: report.get(k) for k in ("model", "ready", "failed", "over_fixed_hold", "predicted", "holds",
                                                 "holds_vs_fixed", "profile_written")}
        elif args.command == "cnn-run":
            context = CNNContext(args.context)
            worker = Worker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            budgets = read_config(args.budgets) if args.budgets else None
            gpu = (Worker(args.gpu_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
                   if args.gpu_python.is_file() else None)
            options = {"point": args.point, "metric": args.metric, "budgets": budgets, "eval_chunks": args.eval_chunks,
                       "gpu_worker": gpu, "variant": args.variant, "disabled_tools": tuple(args.disable_tool),
                       "context_settings": _context_settings(args), "prompt_profile": args.prompt_profile}
            if args.policy == "rule":
                policy = RulePolicy(calibration_samples=args.rule_calibration_samples, rounding=args.rule_rounding,
                                    activation=args.rule_activation, weight_formats=args.rule_weight_formats,
                                    min_candidates=args.rule_min_candidates,
                                    estimators=tuple(args.rule_estimators),
                                    preview_quantizers=args.rule_preview_quantizers,
                                    activation_formats=args.rule_activation_formats,
                                    weight_granularity=args.rule_weight_granularity,
                                    preview_samples=args.rule_preview_samples)
                model = {"model_id": None, "policy": policy.mode, "live_api_called": False}
                result = run_cnn(context, args.output, policy, model, worker, rule=True, **options)
            else:
                result = _live_run(args, lambda out, backend, model, ledger: run_cnn(
                    context, out, backend, model, worker, llm_ledger=ledger, **options))
        elif args.command == "prepare-lm-context":
            reference = None if str(args.reference_dir).lower() == "none" else args.reference_dir
            worker = LMWorker(args.worker_python, args.mixed_precision_dir, model=args.model)
            context = prepare_lm_context(args.output, worker, source_dir=args.source_dir, hf_dir=args.hf_dir,
                                         tokenizer_dir=args.tokenizer_dir, reference_dir=reference,
                                         model_name=args.model, validation_articles=args.validation_articles,
                                         test_articles=args.test_articles, split_seed=args.split_seed,
                                         vocab_size=args.vocab_size)
            result = {"status": "PREPARED", "context": str(args.output / "context.json"), "sites": len(context["sites"]),
                      "datasets": {k: v["size"] for k, v in context["datasets"].items()},
                      "resource_points": context["resource_points"], "resource_rule": context["resource_rule"]}
        elif args.command == "lm-run":
            context = LMContext(args.context)
            worker = LMWorker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            gpu = (LMWorker(args.gpu_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
                   if args.gpu_python.is_file() else None)
            options = {"point": args.point, "budgets": read_config(args.budgets) if args.budgets else None,
                       "eval_chunks": args.eval_chunks, "variant": args.variant, "gpu_worker": gpu,
                       "disabled_tools": tuple(args.disable_tool), "context_settings": _context_settings(args)}
            if args.policy == "rule":
                policy = RulePolicy(calibration_samples=args.rule_calibration_samples,
                                    estimators=tuple(args.rule_estimators), weight_formats=args.rule_weight_formats,
                                    activation_formats=args.rule_activation_formats,
                                    min_candidates=args.rule_min_candidates, rounding=args.rule_rounding,
                                    activation=args.rule_activation, weight_granularity=args.rule_weight_granularity,
                                    preview_quantizers=args.rule_preview_quantizers,
                                    preview_samples=args.rule_preview_samples)
                model = {"model_id": None, "policy": policy.mode, "live_api_called": False}
                result = run_lm(context, args.output, policy, model, worker, **options)
            else:
                result = _live_run(args, lambda out, backend, model, ledger: run_lm(
                    context, out, backend, model, worker, llm_ledger=ledger, **options))
        elif args.command == "lm-check-evaluator":
            context = LMContext(args.context)
            worker = LMWorker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            report = lm_check_evaluator(context, worker, splits=args.splits, chunks=args.eval_chunks)
            result = {"status": "CHECKED", "output": str(args.context / "evaluator_check.json"), **report}
        elif args.command == "prepare-moe-context":
            worker = MoEWorker(args.worker_python, args.mixed_precision_dir, model=args.model)
            data_worker = MoEWorker(args.data_python, args.mixed_precision_dir, model=args.model)
            real = not args.tiny
            context = prepare_moe_context(
                args.output, worker, data_worker, model_dir=args.model_dir if real else None, tokenizer_dir=args.tokenizer_dir,
                model_name=args.model, tiny=args.tiny, calibration_tokens=args.calibration_tokens if real else None,
                calibration_source="WikiText-2 validation windows 0-9 of the research rounds' stage 1 "
                                   "(runs/olmoe_fixed_route_20261015/tokens_calibration.npy)" if real else None,
                calibration_source_id="wt2-validation-olmoe-stage1" if real else None,
                calibration_articles=args.calibration_articles,
                reference_ranges=args.reference_ranges if real else None,
                reference_table=args.reference_table if real else None,
                validation_articles=args.validation_articles, test_articles=args.test_articles,
                split_seed=args.split_seed, vocab_size=args.vocab_size or (256 if args.tiny else None))
            result = {"status": "PREPARED", "context": str(args.output / "context.json"),
                      "sites_searched": sum(1 for s in context["sites"] if s["searched"]),
                      "sites_unknown_coverage": context["fixed_outside_scope"]["unknown_sites"],
                      "datasets": {k: v["size"] for k, v in context["datasets"].items()},
                      "resource_points": context["resource_points"], "resource_rule": context["resource_rule"],
                      "resource_info": context["resource_info"]}
        elif args.command == "moe-check":
            context = MoEContext(args.context)
            worker = MoEWorker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            report = moe_m0_checks(context, worker, windows=args.windows)
            result = {"status": "CHECKED" if report["pass"] else "CHECK_FAILED",
                      "output": str(args.context / "m0_checks.json"),
                      **{k: v for k, v in report.items() if k != "quantizer_checks"},
                      "quantizer_checks": len(report["quantizer_checks"])}
        elif args.command == "moe-run":
            context = MoEContext(args.context)
            worker = MoEWorker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            options = {"point": args.point, "budgets": read_config(args.budgets) if args.budgets else None,
                       "variant": args.variant, "disabled_tools": tuple(args.disable_tool),
                       "max_solver_seconds": args.max_solver_seconds, "context_settings": _context_settings(args)}
            if args.policy == "rule":
                policy = RulePolicy(calibration_samples=context.dataset("calibration")["size"], estimators=("BC",))
                model = {"model_id": None, "policy": policy.mode, "live_api_called": False}
                result = run_moe(context, args.output, policy, model, worker, **options)
            else:
                result = _live_run(args, lambda out, backend, model, ledger: run_moe(
                    context, out, backend, model, worker, llm_ledger=ledger, **options))
        elif args.command == "moe-evaluate-test":
            context = MoEContext(args.context)
            worker = MoEWorker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            report = moe_evaluate_test(context, args.run, worker)
            result = {"status": "EVALUATED", "output": str(args.run / "test_report.json"), "n": report["n"],
                      "targets": report["targets"], "metrics": report["metrics"], "route_mode": report["route_mode"],
                      "standard_errors": report["standard_errors"],
                      "routing_audit_mean": report["routing_audit"]["positions_with_changed_set_mean"]}
        elif args.command == "lm-evaluate-test":
            context = LMContext(args.context)
            worker = LMWorker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            report = lm_evaluate_test(context, args.run, worker, chunks=args.eval_chunks)
            result = {"status": "EVALUATED", "output": str(args.run / "test_report.json"), "n": report["n"],
                      "targets": report["targets"], "metrics": report["metrics"],
                      "standard_errors": report["standard_errors"]}
        elif args.command == "evaluate-test":
            context = CNNContext(args.context)
            worker = Worker(args.worker_python, args.mixed_precision_dir, model=context.model, context_dir=args.context)
            report = evaluate_test(context, args.run, worker, chunks=args.eval_chunks)
            result = {"status": "EVALUATED", "output": str(args.run / "test_report.json"), "n": report["n"],
                      "metrics": report["metrics"], "standard_errors": report["standard_errors"]}
        elif args.command == "probe":
            evidence = probe(read_config(args.backend_config), args.output, allow_live=True,
                             history_mode=args.history_mode)
            result = {"status": "VERIFIED" if evidence["verified"] else "FAILED", "output": str(args.output / "probe.json"),
                      **{k: evidence[k] for k in ("error", "model_id", "provider", "response_model_ids", "history_mode",
                                                  "actual_providers", "usage_cost_reported", "evidence_ref")}}
        elif args.command == "live-demo":
            config = read_config(args.backend_config)
            evidence = load_probe(args.probe)
            out = _new_dir(args.output)
            ledger = LLMLedger(out / "llm_ledger.jsonl", config.get("pricing", {}))
            backend = live_backend(config, evidence, ledger, allow_live=True)
            model = {"model_id": backend.model_id, "source": backend.model_source, "provider_only": backend.providers,
                     "reasoning_effort": backend.reasoning_effort, "probe_evidence_ref": evidence["evidence_ref"],
                     "live_api_called": True}
            try:
                result = run_live_demo(out, backend, model, solver=args.solver, llm_ledger=ledger,
                                       llm_micro_usd=int(config["budgets"]["max_usd"] * 1e6),
                                       context_settings=_context_settings(args))
            finally:
                (out / "llm_usage.json").write_text(json.dumps(ledger.summary(), indent=1, allow_nan=False) + "\n")
            result = {**result, "llm_usage": ledger.summary()}
        elif args.command == "context-bench":
            from .context_bench import run_benchmark
            report = run_benchmark(args.output, scales=tuple(args.scales))
            result = {"status": "DONE", "output": str(args.output / "context_benchmark.json"),
                      "comparisons": report["comparisons"], "note": report["note"]}
        elif args.command == "graph":
            result = build_graph(read_config(args.input)) if args.input.suffix == ".json" else load_onnx_graph(args.input)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            ArtifactStore(args.output.parent).write(args.output.name, result)
            result = {"output": str(args.output), "schema_version": result["schema_version"],
                      "validation": result["validation"]}
        elif args.command == "solve":
            result = solve_allocation(read_config(args.input))
            if args.output:
                ArtifactStore(args.output.parent).write(args.output.name, result)
        else:
            adapter = LegacyBaselineAdapter(args.repo, args.python_executable)
            parameters = {"model": args.model, "run_dir": args.run_dir,
                          "timeout_seconds": args.timeout_seconds, "images_dir": args.images_dir,
                          "num_eval": args.num_eval, "time_limit_seconds": args.solver_time_limit}
            result = adapter.plan(**parameters) if args.command == "baseline-plan" else adapter.invoke(**parameters)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        success = {"baseline-run": {"SUCCESS"}, "solve": {"OPTIMAL", "FEASIBLE"}, "demo": {"STOPPED"},
                   "probe": {"VERIFIED"}, "live-demo": {"STOPPED"}, "prepare-cnn-context": {"PREPARED"},
                   "cnn-run": {"STOPPED"}, "evaluate-test": {"EVALUATED"}, "prepare-lm-context": {"PREPARED"},
                   "lm-run": {"STOPPED"}, "lm-evaluate-test": {"EVALUATED"}, "lm-check-evaluator": {"CHECKED"},
                   "prepare-moe-context": {"PREPARED"}, "moe-check": {"CHECKED"}, "moe-run": {"STOPPED"},
                   "moe-evaluate-test": {"EVALUATED"}, "context-bench": {"DONE"}}
        return 0 if args.command not in success or result.get("status") in success[args.command] else 1
    except (ContractError, ValueError, RuntimeError, OSError, KeyError, ImportError) as exc:
        print(json.dumps({"status": "ERROR", "code": getattr(exc, "code", type(exc).__name__),
                          "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
