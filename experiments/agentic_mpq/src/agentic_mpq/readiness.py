"""check-cnn-context: is a CNN context ready for agent runs, and what do its dear tools cost on this machine?

1. Tool smoke (no LLM): every tool whose cost does not depend on the model's size much is called once through the
   runtime with the arguments an agent would send (SINGLE_AGENT, 0.42 tools); failures are reported, the next tool runs.
   Their measured seconds are compared with their fixed holds (a flag when a call takes longer than it holds).
2. Timing probes of the dear operations, by direct worker calls at reduced size, extrapolated linearly:
   - range calibration: one full calibration (KL, the largest wide sample count);
   - AdaRound: every weight at one format with 50 and 100 iterations -> fixed + per iteration, at 1000 iterations;
   - HAWQ: 2 and 4 Hutchinson probes at 10 and 64 pool images -> fixed + per probe at each (linear in images between).
   These also check that the worker operations run on the model (e.g. GPU memory).
3. timing_profile.json beside the context (unless report_only): predicted seconds and holds = MARGIN x predicted
   (rounded up to 5 s); the CNN tools then hold these instead of the fixed seconds measured on ResNet18.
The profile belongs to the machine: it records the GPU / CPU, and a new machine needs a new check."""
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

from .cnn_tools import (ADAROUND_SECONDS_PER_FORMAT, CNNContext, TIMING_SCHEMA, SECONDS_HINT, _quantizer_payload, _sha,
                        cnn_tools)
from .runtime import Runtime
from .storage import ArtifactStore

MARGIN = 1.2
ADAROUND_ITERATIONS = (50, 100)          # probes; the tool runs 1000
HAWQ_PROBES = (2, 4)
HAWQ_IMAGES = (10, 64)
PROFILED = {"PROPOSE_CANDIDATE", "USE_HAWQ"}     # holds from the profile: no flag from the fixed hold


def _hardware() -> dict:
    gpu = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()
    return {"gpu": gpu, "cpu": cpu, "cpu_count": os.cpu_count(), "host": platform.node()}


def _hold(seconds: float) -> int:
    return int(5 * math.ceil(MARGIN * seconds / 5))


def _conv_groups(context: CNNContext) -> dict:
    """node -> group attribute of the model's convolutions (OS+ / pair targets: one grouped, one plain)."""
    import onnx
    model = onnx.load(context.data["model"]["onnx_path"])
    return {n.name: next((a.i for a in n.attribute if a.name == "group"), 1) for n in model.graph.node if n.op_type == "Conv"}


def check_cnn_context(context_dir, output, *, worker, gpu_worker, report_only: bool = False,
                      point: str = "aggressive") -> dict:
    context = CNNContext(context_dir)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"context": str(Path(context_dir).resolve()), "model": context.model, "hardware": _hardware(),
              "point": point, "smoke": [], "probes": {}}

    def save():
        (out / "readiness.json").write_text(json.dumps(report, indent=1) + "\n")

    # 1. tool smoke ---------------------------------------------------------------------------------------------------
    store = ArtifactStore(out / "smoke")
    store.write("context_ref.json", {"context_dir": str(Path(context_dir).resolve()),
                                     "context_sha256": _sha(Path(context_dir) / "context.json"),
                                     "resource_point": point, "metric": "top1"})
    budgets = {"max_agent_steps": 80, "max_local_steps": 8, "max_walltime_seconds": 14400,
               "resources": {"tool_calls": 80, "backend_calls": 60, "full_evaluations": 6, "llm_micro_usd": 0,
                             "tool_seconds": 14400}}
    config = context.experiment_config(point=point, variant="SINGLE_AGENT", budgets=budgets, prompt_profile="0.42")
    tools = cnn_tools(context, store.root, worker, gpu_worker=gpu_worker, prompt_profile="0.42")
    runtime = Runtime(config, store, tools, set(context.allocation_sites), model={"model_id": "readiness-check"})
    groups = _conv_groups(context)
    free = [s for s in context.allocation_sites if not context.sites[s]["fixed_format"]]
    convs = [s for s in free if context.sites[s]["node"] in groups]
    grouped = next((s for s in convs if groups[context.sites[s]["node"]] > 1), None)
    plain = next(s for s in convs if groups[context.sites[s]["node"]] == 1)
    pair = [s for s in (grouped, plain) if s] if grouped else [plain, next(s for s in convs if s != plain)]
    blocks = sorted({b for s in context.sites.values() for b in s.get("blocks", [])})

    def call(action, arguments, targets=(), name=None):
        name = name or action
        sent = {"action_id": name, "action": action, "targets": list(targets), "arguments": arguments,
                "reason_codes": ["READINESS"], "evidence_refs": [], "requested_budget": {},
                "on_failure": "KEEP_INCUMBENT", "decision_summary": name}
        before = runtime.state.get("tool_seconds_total", 0)
        started = time.monotonic()
        try:
            result = runtime.execute("coordinator", sent)
            if result.get("status") == "PREVIEW_REVIEW":
                sent["action_id"] = name + "_again"
                result = runtime.execute("coordinator", sent)
        except Exception as exc:                               # noqa: BLE001 - recorded, the next tool runs
            result = {"status": "EXCEPTION", "error": type(exc).__name__, "message": str(exc)}
        ok = result.get("status") not in ("FAILED", "REJECTED", "NOT_EXECUTED", "EXCEPTION") and not result.get("error")
        seconds = runtime.state.get("tool_seconds_total", 0) - before
        hold = tools[action].seconds_hint if action in tools else None
        entry = {"name": name, "action": action, "ok": ok, "tool_seconds": seconds,
                 "wall_seconds": round(time.monotonic() - started, 1), "fixed_hold": hold,
                 "over_hold": bool(ok and hold is not None and action not in PROFILED and seconds > hold)}
        if not ok:
            entry.update(error=result.get("error"), message=str(result.get("message") or "")[:500])
        report["smoke"].append(entry)
        save()
        return result if ok else None

    p0 = call("PROPOSE_CANDIDATE", {}, name="propose_default")
    if p0 is None:
        report["ready"] = False
        report["stopped"] = "the default pool could not be built; nothing else can run"
        save()
        return report
    pool = p0["pool_id"]
    call("DIAGNOSE_RISK", {"pool_id": pool, "activation_samples": 0})
    for method in ("USE_SQNR", "USE_BC", "USE_OUTPUT_KL", "USE_RECON_MSE"):
        call(method, {"pool_id": pool, "calibration_samples": 10})
    sqnr = next(tid for tid, t in runtime.state["cost_tables"].items()
                if t["quantizer_id"] == runtime.state["pools"][pool]["quantizer_id"] and t["method"] == "SQNR")
    solved = call("SOLVE_MILP", {"cost_table_id": sqnr, "pool_id": pool})
    cand = solved["candidate_id"] if solved else None
    call("RUN_SEARCH_BACKEND", {"backend": "LP_RELAXATION_REPAIR", "cost_table_id": sqnr, "pool_id": pool})
    call("PROPOSE_VALIDATION_CANDIDATES", {"k": 2, "cost_table_id": sqnr, "pool_id": pool})
    estimated = call("ESTIMATE_PAIR", {"base_table_id": sqnr, "pairs": [pair], "pool_id": pool}, targets=pair)
    if cand:
        call("REFRESH_SENSITIVITY", {"background_candidate_id": cand, "pool_id": pool, "calibration_samples": 10})
        call("CONDITIONAL_EVAL", {"background_candidate_id": cand, "pool_id": pool, "calibration_samples": 10},
             targets=pair)
        call("SELECT_SEARCH_SCOPE", {"base_pool_id": pool, "from_candidate_id": cand}, targets=pair)
    if blocks:
        call("ESTIMATE_BLOCK", {"block_ids": blocks[:1], "pool_id": pool, "calibration_samples": 10})
    call("SELECT_CANDIDATE_POOL", {"base_pool_id": pool, "remove": {plain: ["int4"]}}, targets=[plain])
    if estimated and estimated.get("table_id"):
        call("SELECT_INTERACTION_SCOPE", {"cost_table_id": estimated["table_id"], "keep_pairs": []})
    call("PREVIEW_POOL", {"pool_id": pool, "calibration_samples": 32})
    if cand:
        call("REQUEST_COMPILE", {"candidate_id": cand})
        call("FULL_EVAL", {"candidate_id": cand})
    if "PROPOSE_CANDIDATE" in tools and "STOCHASTIC" in tools["PROPOSE_CANDIDATE"].description:
        call("PROPOSE_CANDIDATE", {"base_pool_id": pool, "rounding": "STOCHASTIC"}, name="propose_stochastic")
    if "OS_PLUS" in tools:                     # last: OS+ makes a new model version
        call("OS_PLUS", {}, targets=pair, name="os_plus")

    # 2. timing probes ------------------------------------------------------------------------------------------------
    probe_root = out / "probes"
    quantizer = runtime.state["pools"][pool]["quantizer"]
    payload = {"cache_dir": str(probe_root / "tool_cache"), **_quantizer_payload({"versions": {"model": "m0"}}, quantizer)}
    wide = context.subset_size("wide")
    wide_n = max((n for n in (256, 512, 1024) if n <= wide), default=0)

    def timed(name, run):
        started = time.monotonic()
        try:
            response = run()
            entry = {"ok": True, "seconds": round(time.monotonic() - started, 2)}
        except Exception as exc:                               # noqa: BLE001
            response, entry = None, {"ok": False, "seconds": round(time.monotonic() - started, 2),
                                     "error": f"{type(exc).__name__}: {str(exc)[:400]}"}
        report["probes"][name] = entry
        save()
        return response, entry

    if wide_n:
        timed("calibration_kl", lambda: worker.call("calibrate_ranges", probe_root / "calibration", {
            "symmetry": "AFFINE", "range_method": "KL", "calibration_samples": wide_n}, 900))
    export, _ = timed("export_graph", lambda: worker.call("export_graph", probe_root / "export", {}, 300))
    nodes = [s["node"] for s in context.data["sites"]]
    if export and gpu_worker is not None:
        graph = {"graph_export": export["graph_export"], "graph_weights": export["weights"]}
        if wide_n:
            for it in ADAROUND_ITERATIONS:
                timed(f"adaround_{it}", lambda it=it: gpu_worker.call("adaround", probe_root / f"adaround_{it}", {
                    **payload, **graph, "nodes": nodes, "formats": ["int4"], "calibration_samples": wide_n, "seed": 0,
                    "config": {"iterations": it}}, 3600))
        for n in HAWQ_IMAGES:
            if n > context.subset_size("pool"):
                continue
            for k in HAWQ_PROBES:
                timed(f"hawq_{n}_{k}", lambda n=n, k=k: gpu_worker.call("hawq", probe_root / f"hawq_{n}_{k}", {
                    **payload, **graph, "formats": ["int4", "int6", "int8"], "act_formats": ["int8"],
                    "activation_term": False, "calibration_samples": n, "calibration_subset": "pool",
                    "nodes": nodes, "iterations": k}, 1800))

    # 3. profile ------------------------------------------------------------------------------------------------------
    probes = report["probes"]
    ok = lambda name: probes.get(name, {}).get("ok")                # noqa: E731
    predicted = {}
    if ok("calibration_kl"):
        predicted["calibration"] = probes["calibration_kl"]["seconds"]
    if all(ok(f"adaround_{it}") for it in ADAROUND_ITERATIONS):
        (i1, i2), (t1, t2) = ADAROUND_ITERATIONS, (probes[f"adaround_{it}"]["seconds"] for it in ADAROUND_ITERATIONS)
        per_iteration = max(t2 - t1, 0.0) / (i2 - i1)
        predicted["adaround_per_format"] = round(t1 + (1000 - i1) * per_iteration, 1)
    hawq = {}
    for n in HAWQ_IMAGES:
        if all(ok(f"hawq_{n}_{k}") for k in HAWQ_PROBES):
            (k1, k2), (t1, t2) = HAWQ_PROBES, (probes[f"hawq_{n}_{k}"]["seconds"] for k in HAWQ_PROBES)
            per_probe = max(t2 - t1, 0.0) / (k2 - k1)
            hawq[str(n)] = {"fixed": max(t1 - k1 * per_probe, 0.0), "per_probe": per_probe}
    if len(hawq) == len(HAWQ_IMAGES):
        predicted["hawq_fixed"] = {n: round(v["fixed"], 2) for n, v in hawq.items()}
        predicted["hawq_per_probe"] = {n: round(v["per_probe"], 3) for n, v in hawq.items()}
    complete = {"calibration", "adaround_per_format", "hawq_fixed", "hawq_per_probe"} <= set(predicted)
    holds = {}
    if complete:
        holds = {"calibration": _hold(predicted["calibration"]),
                 "adaround_per_format": _hold(predicted["adaround_per_format"]),
                 "hawq_fixed": {n: round(MARGIN * v, 2) for n, v in predicted["hawq_fixed"].items()},
                 "hawq_per_probe": {n: round(MARGIN * v, 3) for n, v in predicted["hawq_per_probe"].items()}}
        hawq_default = {n: math.ceil(holds["hawq_fixed"][n] + 100 * holds["hawq_per_probe"][n]) for n in holds["hawq_fixed"]}
        report["holds_vs_fixed"] = {
            "calibration": {"profile": holds["calibration"], "fixed": SECONDS_HINT["PROPOSE_CANDIDATE"]},
            "adaround_per_format": {"profile": holds["adaround_per_format"], "fixed": ADAROUND_SECONDS_PER_FORMAT},
            "hawq_64_images_100_probes": {"profile": hawq_default["64"], "fixed": SECONDS_HINT["USE_HAWQ"]}}
    failed = [c["name"] for c in report["smoke"] if not c["ok"]] + [k for k, v in probes.items() if not v["ok"]]
    report.update(predicted=predicted, holds=holds, failed=failed,
                  over_fixed_hold=[c["name"] for c in report["smoke"] if c["over_hold"]],
                  ready=not failed and complete)
    if complete and not report_only:
        profile = {"schema": TIMING_SCHEMA, "model_onnx_sha256": context.data["model"]["onnx_sha256"],
                   "context": str(Path(context_dir).resolve()), "hardware": report["hardware"],
                   "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "margin": MARGIN,
                   "method": {"calibration": f"one KL calibration of every site tensor on {wide_n} wide images",
                              "adaround_per_format": f"every weight at int4 with {list(ADAROUND_ITERATIONS)} iterations "
                                                     f"on {wide_n} wide images, linear in iterations, at 1000",
                              "hawq": f"{list(HAWQ_PROBES)} probes at {list(HAWQ_IMAGES)} pool images: fixed + per probe"},
                   "predicted": predicted, "holds": holds, "report": str(out / "readiness.json")}
        (Path(context_dir) / "timing_profile.json").write_text(json.dumps(profile, indent=1) + "\n")
        report["profile_written"] = str(Path(context_dir) / "timing_profile.json")
    save()
    return report
