"""Dense causal-LM tool adapter and its Runtime commits, with a fake numerical worker (no onnx-mlir, no model)."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

from handoff import delegation_for, returning

from agentic_mpq import lm_tools
from agentic_mpq.contracts import ContractError, digest
from agentic_mpq.lm_tools import LMContext, LMWorker, lm_evaluate_test, make_lm_pool
from agentic_mpq.policies import RulePolicy
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore
from agentic_mpq.tools import validate_allocation

try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

# (site, node, layer, role, elements, macs)
SITES = [("site:L00:q_proj", "/l0/q/MatMul", 0, "q_proj", 1000, 8000.0),
         ("site:L00:down_proj", "/l0/down/MatMul", 0, "down_proj", 4000, 32000.0),
         ("site:L01:q_proj", "/l1/q/MatMul", 1, "q_proj", 1000, 8000.0),
         ("site:L01:down_proj", "/l1/down/MatMul", 1, "down_proj", 4000, 32000.0)]
B = {n: {"fp32": 0.0, "int4": 5.0 * (1 + k), "int6": 1.0 * (1 + k), "int8": 0.1, "p8e1": 0.3}
     for k, (_, n, *_rest) in enumerate(SITES)}
C = {n: {"fp32": 0.0, "int8": 0.5, "p8e1": 0.2, "f16": 0.0} for _, n, *_ in SITES}
PENALTY = {"int4": 0.05, "int6": 0.01, "int8": 0.0, "p8e1": 0.002, "f16": 0.0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_context(root: Path) -> LMContext:
    root.mkdir(parents=True, exist_ok=True)
    sites = [{"site_id": s, "node": n, "layer": layer, "block": "mlp" if "down" in role else "self_attn", "role": role,
              "elements": e, "macs": m, "input_tensor": n + ".x", "output_tensor": n + ".y", "blocks": []}
             for s, n, layer, role, e, m in SITES]
    (root / "graph.json").write_text(json.dumps({"quantization_sites": [{"id": s[0]} for s in SITES], "nodes": []}))
    (root / "ranges.json").write_text("{}")
    files = {}
    for name in ["graph.json", "ranges.json"] + [f"{s}_tokens.npy" for s in ("calibration", "validation", "test")]:
        if not (root / name).exists():
            (root / name).write_bytes(name.encode())
        files[name] = {"path": name, "sha256": sha(root / name)}
    datasets = {s: {"id": f"toy:{s}", "sample_ids": [f"{s}:{i}" for i in range(n)], "size": n}
                for s, n in (("calibration", 10), ("validation", 4), ("test", 6))}
    ref = {"weight_bytes": 10000, "bops": 64 * 80000.0}
    context = {"schema_version": lm_tools.CONTEXT_VERSION, "model_family": "dense_transformer",
               "model": {"key": "toy-lm", "sequence_length": 8, "quantizer_semantics": "agentic-mpq-lm-quantizer/0.1",
                         "execution_backend": "ONNX_MLIR_NATIVE"},
               "sites": sites, "datasets": datasets, "files": files, "int8_reference": ref,
               "resource_points": {"knee": {"R": 0.75, "max_weight_bytes": 0.75 * ref["weight_bytes"],
                                            "max_bops": 0.75 * ref["bops"]}},
               "fixed_outside_sites": "embedding, LM head, norms: FP32"}
    (root / "context.json").write_text(json.dumps(context))
    return LMContext(root)


class FakeLMWorker:
    """Canned lm_worker responses; the validation NLL follows the compiled formats."""

    def __init__(self, backend_note="fake", os_improves=True, os_equivalent=True):
        self.calls, self.payloads, self.libraries, self.timeouts = [], [], {}, []
        self.os_improves, self.os_equivalent = os_improves, os_equivalent

    def call(self, op, work_dir, payload, timeout):
        Path(work_dir).mkdir(parents=True, exist_ok=False)
        self.calls.append(op)
        self.timeouts.append(timeout)
        self.payloads.append((op, dict(payload)))
        if op == "diagnose":
            return {"sites": {s[0]: {"weight_share": s[4] / 10000} for s in SITES}, "definitions": {},
                    "wall_seconds": 0.0}
        if op == "activation_profile":
            stats = lambda k: {"absmax": 10.0 * k, "absmax_over_p999": float(k), "nonzero_abs_median": 0.5,  # noqa: E731
                               "zero_fraction": 0.0}
            return {"sites": {sid: {"input_activation": stats(i + 1), "output_activation": stats(2 * i + 1)}
                              for i, (sid, *_r) in enumerate(SITES)}, "calibration_samples": payload["calibration_samples"],
                    "seconds": 0.0, "wall_seconds": 0.0}
        if op == "bc":
            return {"B": B, "C": C, "timing": {"total_s": 1.0}, "reference_check": None,
                    "ranges_vs_context_max_rel": 0.0, "wall_seconds": 0.0}
        if op == "sqnr":
            scale = 4.0 if payload.get("weight_per_tensor") else 1.0           # per-tensor weights: more damage
            return {"costs": {sid: {cid: scale * (10.0 * PENALTY[w] + PENALTY[a])
                                    for cid, (w, a) in payload["candidate_specs"].items()} for sid, *_ in SITES},
                    "nonfinite": 0, "replay_check_max_abs_logit": 0.0, "seconds": 0.0, "wall_seconds": 0.0}
        if op == "adaround":
            path = Path(work_dir) / "rounded.npz"
            path.write_bytes(b"rounded")
            layers = {f"{sid}|{f}": {"reconstruction_nearest": 1.0, "reconstruction_adaround": 0.4,
                                     "changed_vs_nearest": 0.1} for sid, *_ in SITES for f in payload["formats"]
                      if int(f[3:]) <= 6}
            return {"rounded_weights": str(path), "rounded_weights_sha256": sha(path),
                    "formats": [f for f in payload["formats"] if int(f[3:]) <= 6], "config": {"iterations": 1},
                    "device": "cpu", "seconds": 0.0, "layers": layers, "reconstruction_ratio_median": 0.4,
                    "wall_seconds": 0.0}
        if op == "calibrate_ranges":
            path = Path(work_dir) / "ranges.json"
            path.write_text(json.dumps({"plan": payload["plan"], "bits": payload["bits"]}, sort_keys=True))
            methods = {}
            for method, _ in payload["plan"].values():
                methods[method] = methods.get(method, 0) + 1
            return {"ranges": str(path), "ranges_sha256": sha(path), "tensors": 16, "calibrated": len(payload["plan"]),
                    "methods": methods, "bits": payload["bits"], "symmetric": payload["activation_symmetric"],
                    "calibration_samples": payload["calibration_samples"],
                    "clipped_fraction": {"max": 0.001, "mean": 0.0001}, "range_width_vs_minmax_median": 0.8,
                    "minmax_vs_current_max_rel_width": 0.0, "device": "cpu", "seconds": 0.0, "wall_seconds": 0.0}
        if op == "stochastic_round":
            path = Path(work_dir) / "rounded.npz"
            path.write_bytes(b"stochastic" + str(payload["seed"]).encode())
            return {"rounded_weights": str(path), "rounded_weights_sha256": sha(path),
                    "formats": [f for f in payload["formats"] if f.startswith("int")], "seed": payload["seed"],
                    "requant_max_steps": 0.0, "weight_error_vs_nearest_median": 2.0, "seconds": 0.0,
                    "wall_seconds": 0.0}
        if op == "os_plus_search":
            groups = {f"L{l}|{g}": {"chosen": g != "o", "relative_gain": 0.1 if g != "o" else 0.0}
                      for l, g in payload["groups"]}
            path = Path(work_dir) / "scales.npz"
            path.write_bytes(b"scales")
            improved = [k for k, v in groups.items() if v["chosen"]] if self.os_improves else []
            return {"scales": str(path), "scales_sha256": sha(path), "improved": improved, "groups": groups,
                    "seconds": 0.0, "objective": "fake", "wall_seconds": 0.0}
        if op == "apply_os_plus":
            folder = Path(work_dir) / "model"
            folder.mkdir()
            for name in ("model.onnx", "ranges.json"):
                (folder / name).write_text(name)
            return {"model_onnx": str(folder / "model.onnx"), "model_sha256": sha(folder / "model.onnx"),
                    "model_data_sha256": "d" * 64, "ranges": str(folder / "ranges.json"),
                    "ranges_sha256": sha(folder / "ranges.json"),
                    "fp_equivalence": {"equivalent": self.os_equivalent, "relative_to_max_logit": 1e-7},
                    "ranges_source": "fake", "wall_seconds": 0.0}
        if op == "hawq":
            return {"costs": {sid: {f: PENALTY[f] for f in payload["formats"]} for sid, *_ in SITES},
                    "traces": {}, "negative_traces": 0, "seconds": 0.0, "wall_seconds": 0.0}
        if op == "compile":
            library = f"/fake/{digest([payload['weight_formats'], payload['activation_formats']])[:8]}.so"
            self.libraries[library] = (payload["weight_formats"], payload["activation_formats"])
            return {"verified": True, "library": library, "library_bytes": 1, "constants_bytes": 1,
                    "compile_seconds": 0.0, "pass_warnings": [], "smoke": {"finite_nll": True, "nll": 3.0},
                    "node_formats_env_sha256": "x", "weight_per_channel": True, "artifact_note": "fake",
                    "wall_seconds": 0.0}
        if op == "evaluate":
            w, a = self.libraries[payload["library"]]
            nll = 3.0 + sum(PENALTY[f] for f in w.values()) + sum(PENALTY[f] for f in a.values())
            n = 4 if payload["split"] == "validation" else 6
            return {"split": payload["split"], "n": n, "targets": 7 * n,
                    "metrics": {"nll": nll, "ppl": 2.718 ** nll, "top1": 0.3}, "standard_errors": {"nll": 0.01},
                    "per_window": "x", "wall_seconds": 0.0}
        raise AssertionError(op)


def proposal(action, *, arguments=None, action_id=None, budget=None, targets=None):
    return {"action_id": action_id or f"t:{action}", "action": action,
            "targets": [s[0] for s in SITES] if targets is None else targets,
            "arguments": arguments or {}, "reason_codes": ["TEST"], "evidence_refs": [],
            "requested_budget": budget or {}, "on_failure": "KEEP_INCUMBENT"}


class LMToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.context = make_context(self.root / "context")
        self.worker = FakeLMWorker()

    def runtime(self, *, variant="FOUR_AGENT", config=None, run="run"):
        config = config or self.context.experiment_config(point="knee", variant=variant)
        store = ArtifactStore(self.root / run)
        store.write("context_ref.json", {"context_dir": str(self.context.root), "context_sha256": sha(self.context.root / "context.json")})
        return Runtime(config, store, lm_tools.lm_tools(self.context, store.root, self.worker),
                       set(self.context.allocation_sites), model={"model_id": "test"})

    def delegate(self, runtime, action, role, budget):
        if runtime.timed and "tool_seconds" not in budget:
            budget = {**budget, "tool_seconds": runtime.budget.remaining(runtime.current_task["grant"])["tool_seconds"]}
        result = runtime.execute("coordinator", proposal(action, budget=budget, arguments=delegation_for(runtime, action),
                                                         action_id=f"d:{action}:{runtime.state['steps']}"))
        self.assertEqual(result["status"], "DELEGATED", result)

    def test_pool_ids_and_resources(self):
        pool = make_lm_pool(self.context, ["int4", "int8"], ["int8", "p8e1", "f16"])
        down = {c["id"]: c for c in pool["sites"]["site:L00:down_proj"]}
        self.assertEqual(sorted(down), ["int4", "int4+f16", "int4+p8e1", "int8", "int8+f16", "int8+p8e1"])
        self.assertEqual(down["int4"]["size_bytes"], 2000)
        self.assertEqual(down["int4+f16"]["bops"], 32000 * 4 * 16)
        self.assertEqual(down["int8+p8e1"]["bops"], 32000 * 64)
        self.assertEqual(pool["quantizer"]["weight"]["granularity"], "PER_CHANNEL")

    def test_experiment_records_family_backend_and_metric(self):
        config = self.context.experiment_config(point="knee")
        self.assertEqual((config["metric"], config["metric_direction"]), ("nll", "min"))
        self.assertEqual(config["execution_backend"], "ONNX_MLIR_NATIVE")
        self.assertEqual(config["experiment_context"]["model_family"], "dense_transformer")
        with self.assertRaises(ContractError):
            self.context.experiment_config(point="knee", metric="top1")
        observation = self.runtime().observation()
        self.assertEqual(observation["experiment"]["execution_backend"], "ONNX_MLIR_NATIVE")
        self.assertIn("nll", observation["experiment"]["metric_definition"])

    def test_bad_formats_rejected_before_budget(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        used = dict(runtime.budget.grants["global"]["used"])
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={
            "weight_formats": ["p8e3"]}))                                   # 8-bit posits have es 0-2
        self.assertEqual(result["error"], "SCHEMA_INVALID")
        self.assertIn("p8e0-2", result["message"])
        self.assertEqual(runtime.budget.grants["global"]["used"], used)

    def test_posit_shorthand_is_expanded_in_the_rejection(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={
            "weight_formats": ["int4"], "activation_formats": ["p6e0-3", "p8e0-2"]}))
        self.assertEqual(result["error"], "SCHEMA_INVALID")
        self.assertIn('"p6e0-3" is shorthand, not a format name: write ["p6e0", "p6e1", "p6e2", "p6e3"]',
                      result["message"])
        self.assertIn('write ["p8e0", "p8e1", "p8e2"]', result["message"])
        comma = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="c", arguments={
            "weight_formats": ["int4"], "activation_formats": ["p8e0,2"]}))
        self.assertIn('write ["p8e0", "p8e2"]', comma["message"])
        self.assertIn("shorthand", runtime.observation()["number_formats"]["naming"])

    def test_pool_covered_by_an_earlier_pool_is_noted(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 3})
        wide = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="w", arguments={
            "weight_formats": ["int4", "int5", "int8"]}))
        self.assertNotIn("covered_by", wide)
        narrow = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="n", arguments={
            "weight_formats": ["int4", "int8"]}))
        self.assertEqual(narrow["covered_by"]["pool_id"], wide["pool_id"])
        self.assertIn("cannot reach a lower objective", narrow["covered_by"]["note"])
        other = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="o", arguments={
            "weight_formats": ["int4", "p4e2"]}))                         # p4e2 is new: not covered
        self.assertNotIn("covered_by", other)
        pools = runtime.observation()["candidate_pools"]
        self.assertEqual(pools[narrow["pool_id"]]["covered_by"]["pool_id"], wide["pool_id"])
        self.assertNotIn("covered_by", pools[wide["pool_id"]])

    def test_a_pool_that_cannot_reach_the_caps_is_refused_before_anything_runs(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        before = runtime.budget.remaining(runtime.current_task["grant"])
        refused = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={
            "weight_formats": ["int8"], "activation_formats": ["int8"]}))           # W8A8 is above the knee caps
        self.assertEqual(refused["error"], "NO_FEASIBLE_ALLOCATION", refused)
        self.assertIn("Nothing ran or was charged", refused["message"])
        self.assertIn("adding a 6-bit weight format (int6, p6e0, p6e1, p6e2, p6e3)", refused["message"])
        self.assertEqual(runtime.budget.remaining(runtime.current_task["grant"]), before)
        self.assertFalse(runtime.state["pools"])

    def test_stop_review_lists_the_formats_no_pool_offered(self):
        runtime = self.runtime()
        self.assertIn("run_facts", runtime.observation())
        first = runtime.execute("coordinator", proposal("STOP", action_id="s1", targets=[]))
        self.assertEqual(first["status"], "STOP_REVIEW", first)
        self.assertIn("new_pool_via_PROPOSE_CANDIDATE", first["affordable_paths"])
        self.assertIn("f16", first["formats_not_tried"]["activations"])
        self.assertIn("p6e3", first["formats_not_tried"]["weights"])               # full names, no shorthand
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p", arguments={
            "weight_formats": ["int4", "int8"], "activation_formats": ["int8", "p8e1", "f16"]}))
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r")))
        second = runtime.execute("coordinator", proposal("STOP", action_id="s2", targets=[]))
        self.assertEqual(second["status"], "STOP_REVIEW", second)            # a new pool: reviewed again
        acts = second["formats_not_tried"]["activations"]
        self.assertNotIn("f16", acts)
        self.assertIn("int4", acts)
        self.assertIn("p8e0", acts)
        self.assertNotIn("p8e1", acts)
        self.assertIn("p8e0, p8e2", second["message"])
        third = runtime.execute("coordinator", proposal("STOP", action_id="s3", targets=[]))
        self.assertEqual(third["status"], "STOPPED", third)

    def test_paired_window_differences(self):
        import numpy as np
        ce = {"a": np.array([30.0, 28.0, 33.0, 29.0]), "b": np.array([31.0, 28.5, 33.5, 30.5])}
        count = np.array([7.0, 7.0, 7.0, 7.0])
        paths = {}
        for k, v in ce.items():
            paths[k] = self.root / f"{k}.npz"
            np.savez(paths[k], ce=v, count=count)
        candidates = {"cfg:b": {"quality": {"dataset_id": "val", "per_window": str(paths["b"])}},
                      "cfg:other_split": {"quality": {"dataset_id": "test", "per_window": str(paths["b"])}},
                      "cfg:a": {"quality": {"dataset_id": "val", "per_window": str(paths["a"])}}}
        out = lm_tools.paired_window_differences(str(paths["a"]), "val", candidates, exclude="cfg:a")
        self.assertEqual(sorted(out), ["cfg:b"])
        d = (ce["a"] - ce["b"]) / count
        self.assertAlmostEqual(out["cfg:b"]["diff"], d.mean())
        self.assertAlmostEqual(out["cfg:b"]["se"], d.std(ddof=1) / 2)        # equal windows: the plain paired SE
        self.assertEqual(lm_tools.paired_window_differences("x", "val", candidates), {})

    def test_posit_grid_pool_is_priced_per_format(self):
        config = self.context.experiment_config(point="knee")
        store = ArtifactStore(self.root / "run_grid")
        store.write("context_ref.json", {"context_dir": str(self.context.root),
                                         "context_sha256": sha(self.context.root / "context.json")})
        runtime = Runtime(config, store, lm_tools.lm_tools(self.context, store.root, self.worker, gpu_worker=self.worker),
                          set(self.context.allocation_sites), model={"model_id": "test"})
        formats = runtime.observation()["number_formats"]
        self.assertEqual(formats["activations"]["half"], ["f16"])
        self.assertEqual(formats["activations"]["int"], ["int4", "int5", "int6", "int7", "int8"])
        self.assertIn("p4e0-3", formats["weights"]["posit"])
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 3})
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={
            "weight_formats": ["int4", "p4e0", "p4e2"], "activation_formats": ["int6", "int7", "int8", "p8e0", "p16e1"]}))
        self.assertEqual(result["status"], "SUCCESS", result)
        pool = runtime.state["pools"][result["pool_id"]]
        ids = {c["id"]: c for c in pool["sites"]["site:L00:down_proj"]}
        self.assertEqual((ids["p4e0+p16e1"]["bops"], ids["p4e2+int6"]["size_bytes"]),
                         (ids["int4+p16e1"]["bops"], ids["int4+int6"]["size_bytes"]))
        self.assertEqual(ids["int4+int7"]["bops"] * 8, ids["int4"]["bops"] * 7)       # int7 activations: 7 bits
        refused = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id="q1", arguments={
            "rounding": "ADAROUND", "weight_formats": ["int4", "p4e1"]}))
        self.assertEqual(refused["error"], "SCHEMA_INVALID")              # AdaRound: INT weights only
        wide = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p32", arguments={
            "weight_formats": ["int4", "int8"], "activation_formats": ["int8", "p32e2"]}))
        self.assertEqual(wide["status"], "SUCCESS", wide)
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 2})
        sqnr = runtime.execute("evaluation", proposal("USE_SQNR", arguments={
            "calibration_samples": 10, "pool_id": wide["pool_id"]}, action_id="s1"))
        self.assertEqual(sqnr["error"], "UNSUPPORTED_ESTIMATOR")            # torch tables stop at 16 bits
        runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10,
                                                                    "pool_id": result["pool_id"]}, action_id="b1"))
        sent = self.worker.payloads[-1][1]
        self.assertEqual((sent["weight_formats"], sent["activation_formats"]),
                         (["int4", "p4e0", "p4e2"], ["int6", "int7", "int8", "p16e1", "p8e0"]))

    def test_bc_table_is_b_plus_c_per_candidate(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        self.assertEqual(runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE"))["status"], "SUCCESS")
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 2})
        bad = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 7}))
        self.assertEqual(bad["error"], "SCHEMA_INVALID")
        result = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10}, action_id="b2"))
        self.assertEqual(result["status"], "SUCCESS", result)
        table = runtime.state["cost_tables"][result["table_id"]]
        node = "/l0/down/MatMul"
        self.assertAlmostEqual(table["costs"]["site:L00:down_proj"]["int4+p8e1"], B[node]["int4"] + C[node]["p8e1"])
        self.assertAlmostEqual(table["costs"]["site:L00:down_proj"]["int6"], B[node]["int6"] + C[node]["int8"])
        self.assertEqual(table["calibration"]["samples"], 10)
        self.assertEqual(self.worker.payloads[-1][1]["calibration_samples"], 10)

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_rule_policy_end_to_end_each_variant(self):
        for variant in ("FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"):
            with self.subTest(variant=variant):
                self.worker = FakeLMWorker()
                runtime = self.runtime(variant=variant, run=f"run_{variant}")
                report = runtime.run(RulePolicy(estimators=("BC",)))
                self.assertEqual(report["status"], "STOPPED", report)
                state = runtime.state
                self.assertIsNotNone(state["incumbent"])
                best = state["candidates"][state["incumbent"]]
                self.assertEqual(best["quality"]["metric"], "nll")
                self.assertEqual(best["compile_report"]["backend"], "ONNX_MLIR_NATIVE")
                self.assertEqual(best["compile_report"]["artifact_kind"], "native_library")
                self.assertTrue(validate_allocation(best["problem"], best["allocation"])["valid"])
                self.assertEqual([e for e in state["events"] if e.get("status") == "REJECTED"], [])
                self.assertEqual(self.worker.calls.count("bc"), 1)
                values = [c["quality"]["value"] for c in state["candidates"].values() if c.get("quality")]
                self.assertEqual(best["quality"]["value"], min(values))            # NLL: lower is better

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_backend_mismatch_is_rejected(self):
        config = self.context.experiment_config(point="knee")
        config["execution_backend"] = "TORCH_STREAMED_QDQ"         # the tools build native libraries
        runtime = self.runtime(config=config)
        report = runtime.run(RulePolicy(estimators=("BC",), min_candidates=1))
        self.assertIsNone(runtime.state["incumbent"])
        errors = [e.get("error") for e in runtime.state["events"] if e.get("action") == "REQUEST_COMPILE"]
        self.assertIn("BACKEND_MISMATCH", errors, report)
        self.assertFalse(any(c.get("compile_report") for c in runtime.state["candidates"].values()))
        self.assertNotIn("evaluate", self.worker.calls)

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_held_out_test_once_after_the_run(self):
        runtime = self.runtime()
        report = runtime.run(RulePolicy(estimators=("BC",), min_candidates=1))
        self.assertEqual(report["status"], "STOPPED")
        test = lm_evaluate_test(self.context, runtime.store.root, self.worker)
        self.assertEqual((test["n"], test["targets"]), (6, 42))
        self.assertIn("nll", test["metrics"])
        self.assertEqual(self.worker.payloads[-1][1]["split"], "test")
        with self.assertRaises(ContractError):
            lm_evaluate_test(self.context, runtime.store.root, self.worker)

    def test_gpu_estimators_only_with_a_gpu_worker(self):
        tools = lm_tools.lm_tools(self.context, self.root / "r", self.worker)
        self.assertFalse({"USE_SQNR", "USE_HAWQ"} & set(tools))
        tools = lm_tools.lm_tools(self.context, self.root / "r2", self.worker, gpu_worker=self.worker)
        self.assertTrue({"USE_SQNR", "USE_HAWQ"} <= set(tools))

    def gpu_runtime(self, variant="SINGLE_AGENT", run="gpu_run"):
        config = self.context.experiment_config(point="knee", variant=variant)
        store = ArtifactStore(self.root / run)
        store.write("context_ref.json", {"context_dir": str(self.context.root), "context_sha256": sha(self.context.root / "context.json")})
        return Runtime(config, store, lm_tools.lm_tools(self.context, store.root, self.worker, gpu_worker=self.worker),
                       set(self.context.allocation_sites), model={"model_id": "test"})

    def act(self, runtime, action, arguments=None):
        return runtime.execute("coordinator", proposal(action, arguments=arguments,
                                                       action_id=f"a{runtime.state['steps']}:{action}"))

    def test_sqnr_table_for_weight_and_activation_candidates(self):
        runtime = self.gpu_runtime()
        self.act(runtime, "PROPOSE_CANDIDATE")
        result = self.act(runtime, "USE_SQNR", {"calibration_samples": 10})
        self.assertEqual(result["status"], "SUCCESS", result)
        table = runtime.state["cost_tables"][result["table_id"]]
        self.assertEqual((table["method"], table["cost_unit"]), ("SQNR", "logit_squared_error_sum"))
        self.assertAlmostEqual(table["costs"]["site:L00:q_proj"]["int4+p8e1"], 10 * 0.05 + 0.002)
        specs = self.worker.payloads[-1][1]["candidate_specs"]
        self.assertEqual(specs["int6+f16"], ["int6", "f16"])

    def test_hawq_needs_an_int8_activation_pool(self):
        runtime = self.gpu_runtime()
        self.act(runtime, "PROPOSE_CANDIDATE")                         # int8 / p8e1 / f16 activations
        self.assertEqual(self.act(runtime, "USE_HAWQ", {"calibration_samples": 10})["error"], "UNSUPPORTED_ESTIMATOR")
        self.act(runtime, "PROPOSE_CANDIDATE", {"activation_formats": ["int8"]})
        bad = self.act(runtime, "USE_HAWQ", {"calibration_samples": 10, "hutchinson_probes": 7})
        self.assertEqual(bad["error"], "SCHEMA_INVALID")
        result = self.act(runtime, "USE_HAWQ", {"calibration_samples": 10, "hutchinson_probes": 50})
        self.assertEqual(result["status"], "SUCCESS", result)
        table = runtime.state["cost_tables"][result["table_id"]]
        self.assertEqual(sorted(table["costs"]["site:L01:down_proj"]), ["int4", "int6", "int8"])
        self.assertEqual(self.worker.payloads[-1][1]["probes"], 50)

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_adaround_pool_feeds_estimators_and_compile(self):
        runtime = self.gpu_runtime()
        bad = self.act(runtime, "QUANTIZE_CANDIDATE", {"weight_formats": ["int8"], "rounding": "ADAROUND"})
        self.assertEqual(bad["error"], "SCHEMA_INVALID")                   # nothing at or below int6 to round
        result = self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "ADAROUND", "activation_formats": ["int8"]})
        self.assertEqual(result["status"], "SUCCESS", result)
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        self.assertEqual(pool["quantizer"]["weight"]["rounding"], "ADAROUND")
        nearest = make_lm_pool(self.context, ["int4", "int6", "int8"], ["int8"])
        self.assertNotEqual(pool["quantizer_id"], nearest["quantizer_id"])
        rounded = pool["quantizer"]["weight"]["rounded_weights"]
        for action, args in (("USE_BC", {"calibration_samples": 10}), ("USE_SQNR", {"calibration_samples": 10}),
                             ("USE_HAWQ", {"calibration_samples": 10, "hutchinson_probes": 50})):
            self.assertEqual(self.act(runtime, action, args)["status"], "SUCCESS", action)
            self.assertEqual(self.worker.payloads[-1][1]["rounded_weights"], rounded["path"])
        table = next(t for t in runtime.state["cost_tables"].values() if t["method"] == "BC")
        cid = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table["table_id"]})["candidate_id"]
        self.assertEqual(self.act(runtime, "REQUEST_COMPILE", {"candidate_id": cid})["status"], "SUCCESS")
        self.assertEqual(self.worker.payloads[-1][1]["rounded_weights_sha256"], rounded["sha256"])

    def test_adaround_holds_and_waits_by_its_formats(self):
        per = lm_tools.ADAROUND_SECONDS_PER_FORMAT
        runtime = self.gpu_runtime(variant="FOUR_AGENT", run="adaround_run")
        tool = runtime.tools["QUANTIZE_CANDIDATE"]
        seconds = lambda args: tool.seconds_fn({"arguments": {"rounding": "ADAROUND", **args}})
        self.assertEqual(seconds({}), 2 * per)                                  # default int4 / int6 / int8
        self.assertEqual(seconds({"weight_formats": ["int4", "int5", "int6", "int8"]}), 3 * per)
        self.assertEqual(seconds({"weight_formats": ["int4", "int8"]}), per)
        self.assertEqual(tool.seconds_hint, 3 * per + lm_tools.RANGE_SECONDS)    # int4, int5, int6 + ranges
        self.assertIn(f"Holds {lm_tools.ADAROUND_MIN_SECONDS}-{3 * per + lm_tools.RANGE_SECONDS} tool_seconds",
                      runtime._guide("quantization_policy", "QUANTIZE_CANDIDATE"))
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 2, "tool_seconds": 2 * per})
        self.assertIn("QUANTIZE_CANDIDATE", runtime.allowed_actions())
        calls = len(self.worker.calls)
        three = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id="q1", arguments={
            "rounding": "ADAROUND", "weight_formats": ["int4", "int5", "int6", "int8"]}))
        self.assertEqual(three["error"], "BUDGET_EXCEEDED", three)
        self.assertIn(f"holds {3 * per} tool_seconds; {2 * per} left", three["message"])
        self.assertEqual(len(self.worker.calls), calls)                          # nothing ran or was charged
        self.assertEqual(runtime.budget.remaining(runtime.current_task["grant"])["tool_calls"], 2)
        two = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id="q2",
                                                              arguments={"rounding": "ADAROUND"}))
        self.assertEqual(two["status"], "SUCCESS", two)
        self.assertEqual(self.worker.timeouts[-1], math.ceil(lm_tools.ADAROUND_TIMEOUT_FACTOR * 2 * per))

    def test_os_plus_needs_an_allow_model_transform_task(self):
        runtime = self.gpu_runtime(variant="FOUR_AGENT", run="pinned_run")
        need = ("model_transform OS_PLUS_SCALE_ONLY needs a TUNE_QUANTIZER delegation with version_policy "
                "ALLOW_MODEL_TRANSFORM: under PINNED (the delegation examples' value) OS_PLUS is not offered")
        self.assertEqual(runtime.run_facts()["settings"]["model_transform"]["requires"], need)
        stop = runtime.execute("coordinator", proposal("STOP", action_id="s1", targets=[]))
        self.assertEqual(stop["status"], "STOP_REVIEW", stop)
        self.assertIn(need, stop["message"])
        budget = {"tool_calls": 2, "tool_seconds": runtime.budget.remaining(runtime.current_task["grant"])["tool_seconds"]}
        pinned = runtime.execute("coordinator", proposal("TUNE_QUANTIZER", action_id="d1", budget=budget, arguments=(
            delegation_for(runtime, "TUNE_QUANTIZER", transform=False))))             # the examples' PINNED
        self.assertEqual(pinned["status"], "DELEGATED", pinned)
        self.assertNotIn("OS_PLUS", runtime.allowed_actions())
        calls = len(self.worker.calls)
        refused = runtime.execute("quantization_policy", proposal("OS_PLUS", action_id="o1", targets=[
            "site:L00:q_proj"], arguments={"weight_format": "int4"}))
        self.assertEqual(refused["error"], "VERSION_PINNED", refused)
        self.assertIn("ALLOW_MODEL_TRANSFORM; nothing ran or was charged", refused["message"])
        self.assertEqual(len(self.worker.calls), calls)
        self.assertEqual(runtime.budget.remaining(runtime.current_task["grant"])["tool_calls"], 2)
        self.assertEqual(runtime.state["versions"]["model"], "m0")

    def test_bc_is_charged_a_fixed_time_whatever_the_shared_cache_holds(self):
        runtime = self.gpu_runtime()
        self.assertTrue(runtime.timed)
        fresh, reuse = lm_tools.BC_FRESH_SECONDS, lm_tools.BC_REUSE_SECONDS
        self.assertIn(f"Holds and is charged {reuse}-{max(fresh.values())} tool_seconds",
                      runtime._guide("coordinator", "USE_BC"))
        left = lambda: runtime.budget.remaining(runtime.current_task["grant"])["tool_seconds"]
        self.act(runtime, "PROPOSE_CANDIDATE")
        before = left()
        result = self.act(runtime, "USE_BC", {"calibration_samples": 10})     # the fake worker answers at once
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(before - left(), fresh[10])
        for hidden in ("native_statistics_cached", "timing", "wall_seconds"):   # what earlier runs computed
            self.assertNotIn(hidden, result)
        self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "ADAROUND"})       # the same formats, other rounding
        before = left()
        self.assertEqual(self.act(runtime, "USE_BC", {"calibration_samples": 10})["status"], "SUCCESS")
        self.assertEqual(before - left(), reuse)                                # priced earlier in this run
        before = left()
        self.assertEqual(self.act(runtime, "USE_BC", {"calibration_samples": 2})["status"], "SUCCESS")
        self.assertEqual(before - left(), fresh[2])                             # another prefix: fresh again

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_activation_range_method_with_group_overrides(self):
        runtime = self.gpu_runtime()
        tool = runtime.tools["PROPOSE_CANDIDATE"]
        self.assertEqual(tool.seconds_fn({"arguments": {}}), 5)
        spec = {"symmetry": "SYMMETRIC", "range_method": "MSE", "range_bits": 4, "calibration_samples": 4,
                "overrides": [{"tensor": "input", "roles": ["down_proj"], "range_method": "PERCENTILE",
                               "percentile": 99.9},
                              {"tensor": "output", "layers": [1, 1], "range_method": "BASELINE_FIXED"}]}
        self.assertEqual(tool.seconds_fn({"arguments": {"activation": spec}}), lm_tools.RANGE_SECONDS)
        result = self.act(runtime, "PROPOSE_CANDIDATE", {"activation": spec, "activation_formats": ["int8", "p8e1"]})
        self.assertEqual(result["status"], "SUCCESS", result)
        op, payload = self.worker.payloads[-1]
        self.assertEqual(op, "calibrate_ranges")
        self.assertEqual((payload["bits"], payload["calibration_samples"], payload["activation_symmetric"]),
                         (4, 4, True))
        plan = payload["plan"]
        self.assertEqual(plan["/l0/down/MatMul.x"], ["PERCENTILE", 99.9])
        self.assertEqual(plan["/l0/q/MatMul.y"], ["MSE", None])
        self.assertNotIn("/l1/q/MatMul.y", plan)                            # layer 1 outputs keep the baseline
        self.assertEqual(len(plan), 6)
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        act = pool["quantizer"]["activation"]
        self.assertEqual((act["symmetry"], act["range_method"], act["range_scope"], act["range_bits"]),
                         ("SYMMETRIC", "MSE", "GROUPS", 4))
        self.assertEqual([o["tensors"] for o in act["overrides"]], [2, 2])
        self.assertEqual(Path(act["ranges"]["path"]).parent.name, "ranges")      # the pool's own ranges file
        self.assertEqual(act["ranges"]["sha256"], sha(act["ranges"]["path"]))
        settings = runtime.run_facts()["pools"][0]["settings"]
        self.assertEqual((settings["activation_symmetry"], settings["activation_range_method"],
                          settings["activation_range_scope"]), ("SYMMETRIC", "MSE", "GROUPS"))
        table = self.act(runtime, "USE_BC", {"calibration_samples": 10})
        self.assertEqual(table["status"], "SUCCESS", table)
        bc = self.worker.payloads[-1][1]
        self.assertEqual((bc["ranges"], bc["ranges_sha256"], bc["activation_symmetric"]),
                         (act["ranges"]["path"], act["ranges"]["sha256"], True))
        solved = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table["table_id"]})
        self.assertIn("candidate_id", solved, solved)
        self.act(runtime, "REQUEST_COMPILE", {"candidate_id": solved["candidate_id"]})
        self.assertEqual(self.worker.payloads[-1][0], "compile")
        self.assertEqual(self.worker.payloads[-1][1]["ranges_sha256"], act["ranges"]["sha256"])

    def test_bad_activation_settings_are_refused_before_any_work(self):
        runtime = self.gpu_runtime()
        for bad in ({"range_method": "MSE", "percentile": 99.9}, {"range_method": "MINMAX", "range_bits": 4},
                    {"calibration_samples": 4}, {"range_method": "PERCENTILE", "percentile": 98},
                    {"symmetry": "SIGNED"}, {"range_method": "MSE", "range_bits": 3}, {"scale": 1},
                    {"overrides": [{"tensor": "weight", "range_method": "MSE"}]},
                    {"overrides": [{"tensor": "input", "layers": [0, 5], "range_method": "MSE"}]},
                    {"overrides": [{"tensor": "input", "roles": ["lm_head"], "range_method": "MSE"}]},
                    {"overrides": [{"tensor": "input", "range_method": "MSE"}] * 5}):
            result = self.act(runtime, "PROPOSE_CANDIDATE", {"activation": bad})
            self.assertEqual(result["error"], "SCHEMA_INVALID", (bad, result))
        self.assertEqual(self.worker.calls, [])

    def test_symmetric_baseline_ranges_and_bc_reuse_by_ranges(self):
        runtime = self.gpu_runtime()
        fresh, reuse = lm_tools.BC_FRESH_SECONDS[10], lm_tools.BC_REUSE_SECONDS
        left = lambda: runtime.budget.remaining(runtime.current_task["grant"])["tool_seconds"]   # noqa: E731
        affine = self.act(runtime, "PROPOSE_CANDIDATE")
        before = left()
        self.act(runtime, "USE_BC", {"calibration_samples": 10})
        self.assertEqual(before - left(), fresh)
        symmetric = self.act(runtime, "PROPOSE_CANDIDATE", {"activation": {"symmetry": "SYMMETRIC"}})
        self.assertNotIn("calibrate_ranges", self.worker.calls)               # the baseline ranges, no calibration
        pools = runtime.state["pools"]
        self.assertNotEqual(pools[affine["pool_id"]]["quantizer_id"], pools[symmetric["pool_id"]]["quantizer_id"])
        self.assertEqual(pools[symmetric["pool_id"]]["quantizer"]["activation"]["ranges"],
                         pools[affine["pool_id"]]["quantizer"]["activation"]["ranges"])
        before = left()
        self.act(runtime, "USE_BC", {"calibration_samples": 10})
        self.assertEqual(before - left(), fresh)                               # other symmetry: fresh statistics
        self.assertTrue(self.worker.payloads[-1][1]["activation_symmetric"])
        self.act(runtime, "PROPOSE_CANDIDATE", {"activation": {"range_method": "KL"}})
        before = left()
        self.act(runtime, "USE_BC", {"calibration_samples": 10})
        self.assertEqual(before - left(), fresh)                               # other ranges: fresh statistics
        self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC", "activation": {"symmetry": "SYMMETRIC"}})
        before = left()
        self.act(runtime, "USE_BC", {"calibration_samples": 10})
        self.assertEqual(before - left(), reuse)                               # same ranges + symmetry as before

    def test_rounding_scope_rounds_a_group_only(self):
        runtime = self.gpu_runtime()
        tool = runtime.tools["QUANTIZE_CANDIDATE"]
        per = lm_tools.ADAROUND_SECONDS_PER_FORMAT
        scope = {"roles": ["down_proj"]}
        self.assertEqual(tool.seconds_fn({"arguments": {"rounding": "ADAROUND", "rounding_scope": scope}}),
                         math.ceil(2 * per * 0.8))                              # down_proj: 8000 of 10000 weights
        self.assertEqual(tool.seconds_fn({"arguments": {"rounding": "ADAROUND", "rounding_scope": {
            "roles": ["q_proj"], "layers": [0, 0]}}}), math.ceil(2 * per * 0.1))
        tiny = {"rounding": "ADAROUND", "weight_formats": ["int4", "int8"], "rounding_scope": {
            "roles": ["q_proj"], "layers": [0, 0]}}
        self.assertEqual(tool.seconds_fn({"arguments": tiny}), max(lm_tools.ADAROUND_MIN_SECONDS, math.ceil(per * 0.1)))
        bad = self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC", "rounding_scope": {"roles": []}})
        self.assertEqual(bad["error"], "SCHEMA_INVALID", bad)
        result = self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC", "rounding_scope": scope})
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(self.worker.payloads[-1][1]["sites"], ["site:L00:down_proj", "site:L01:down_proj"])
        weight = runtime.state["pools"][runtime.state["active_pool"]]["quantizer"]["weight"]
        self.assertEqual((weight["rounding_scope"], weight["rounding_sites"]["sites"]), ("GROUPS", 2))
        whole = self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "ADAROUND", "rounding_scope": {
            "roles": ["q_proj", "down_proj"]}})                                   # every projection: ALL
        self.assertEqual(whole["status"], "SUCCESS", whole)
        self.assertNotIn("sites", self.worker.payloads[-1][1])
        self.assertEqual(runtime.state["pools"][whole["pool_id"]]["quantizer"]["weight"]["rounding_scope"], "ALL")

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_per_tensor_weights_reach_every_tool_and_reuse_the_statistics(self):
        runtime = self.gpu_runtime()
        bad = self.act(runtime, "PROPOSE_CANDIDATE", {"weight_granularity": "PER_GROUP"})
        self.assertEqual(bad["error"], "SCHEMA_INVALID", bad)
        left = lambda: runtime.budget.remaining(runtime.current_task["grant"])["tool_seconds"]   # noqa: E731
        self.act(runtime, "PROPOSE_CANDIDATE", {"activation_formats": ["int8"]})
        self.act(runtime, "USE_BC", {"calibration_samples": 10})
        self.assertNotIn("weight_per_tensor", self.worker.payloads[-1][1])
        result = self.act(runtime, "PROPOSE_CANDIDATE", {"weight_granularity": "PER_TENSOR",
                                                         "activation_formats": ["int8"]})
        pool = runtime.state["pools"][result["pool_id"]]
        weight = pool["quantizer"]["weight"]
        self.assertEqual((weight["granularity"], weight["scheme"]), ("PER_TENSOR", "INT_SIGNED_SYMMETRIC_PER_TENSOR"))
        self.assertEqual(runtime.run_facts()["pools"][-1]["settings"]["weight_granularity"], "PER_TENSOR")
        before = left()
        table = self.act(runtime, "USE_BC", {"calibration_samples": 10})
        self.assertEqual(before - left(), lm_tools.BC_REUSE_SECONDS)       # the same native statistics
        self.assertTrue(self.worker.payloads[-1][1]["weight_per_tensor"])
        for action, args in (("USE_SQNR", {"calibration_samples": 10}),
                             ("USE_HAWQ", {"calibration_samples": 10, "hutchinson_probes": 50})):
            self.assertEqual(self.act(runtime, action, args)["status"], "SUCCESS", action)
            self.assertTrue(self.worker.payloads[-1][1]["weight_per_tensor"], action)
        solved = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table["table_id"]})
        self.act(runtime, "REQUEST_COMPILE", {"candidate_id": solved["candidate_id"]})
        self.assertTrue(self.worker.payloads[-1][1]["weight_per_tensor"])
        self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC", "weight_granularity": "PER_TENSOR"})
        self.assertTrue(self.worker.payloads[-1][1]["weight_per_tensor"])
        self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "ADAROUND", "weight_granularity": "PER_TENSOR"})
        self.assertEqual(self.worker.payloads[-1][0], "adaround")
        self.assertTrue(self.worker.payloads[-1][1]["weight_per_tensor"])

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_preview_pool_predicts_damage_per_window_and_reuses_its_table(self):
        runtime = self.gpu_runtime()
        self.assertNotIn("PREVIEW_POOL", lm_tools.lm_tools(self.context, self.root / "cpu", self.worker))  # SQNR: GPU
        tool = runtime.tools["PREVIEW_POOL"]
        per = lm_tools.PREVIEW_SECONDS_PER_WINDOW
        self.assertEqual((tool.seconds_fn({"arguments": {}}), tool.seconds_fn({"arguments": {"calibration_samples": 10}})),
                         (2 * per, 10 * per))
        pool = self.act(runtime, "PROPOSE_CANDIDATE", {"activation_formats": ["int8", "p8e1"]})["pool_id"]
        result = self.act(runtime, "PREVIEW_POOL")
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(self.worker.payloads[-1][1]["calibration_samples"], 2)
        preview = runtime.state["previews"][pool]
        table = runtime.state["cost_tables"][result["table_id"]]
        self.assertEqual(table["method"], "SQNR")
        self.assertIn("per calibration window", preview["unit"])
        calls = self.worker.calls.count("sqnr")
        again = self.act(runtime, "PREVIEW_POOL")
        self.assertEqual(again["status"], "SUCCESS", again)
        self.assertEqual(self.worker.calls.count("sqnr"), calls)                  # the same table, reused
        wider = self.act(runtime, "PROPOSE_CANDIDATE", {"activation_formats": ["int8", "p8e1", "f16"]})
        self.assertEqual(self.act(runtime, "PREVIEW_POOL")["status"], "SUCCESS")
        self.assertEqual(self.worker.calls.count("sqnr"), calls + 1)              # f16 candidates were not priced
        self.assertIn(wider["pool_id"], runtime.state["previews"])

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_rule_policy_previews_lm_quantizers_and_keeps_the_lowest(self):
        for variant in ("FOUR_AGENT", "SINGLE_AGENT"):
            with self.subTest(variant=variant):
                self.worker = FakeLMWorker()
                runtime = self.gpu_runtime(variant=variant, run=f"preview_{variant}")
                policy = RulePolicy(estimators=("BC",), min_candidates=1, preview_samples=2, preview_quantizers=[
                    {"rounding": "NEAREST", "weight_granularity": "PER_TENSOR"},
                    {"rounding": "NEAREST", "activation": {"symmetry": "SYMMETRIC"}}])
                report = runtime.run(policy)
                self.assertEqual(report["status"], "STOPPED", report)
                previews = [p for op, p in self.worker.payloads if op == "sqnr"]
                self.assertEqual({p["calibration_samples"] for p in previews}, {2})     # BC keeps its 10 windows
                self.assertEqual([p["calibration_samples"] for op, p in self.worker.payloads if op == "bc"], [10])
                objective = {pid: p["objective"] for pid, p in runtime.state["previews"].items()}
                self.assertEqual(len(objective), 2)
                chosen = runtime.state["pools"][policy.chosen_pool]
                self.assertEqual(chosen["quantizer"]["activation"]["symmetry"], "SYMMETRIC")   # per tensor costs 2x
                self.assertEqual(policy.chosen_pool, min(objective, key=objective.get))
                incumbent = runtime.state["candidates"][runtime.state["incumbent"]]
                self.assertEqual(incumbent["quantizer_id"], chosen["quantizer_id"])

    def test_runs_start_with_a_diagnosis_that_includes_activation_magnitudes(self):
        config = self.context.experiment_config(point="knee")
        self.assertEqual(config["auto_diagnose_arguments"], {"activation_samples": 2})
        self.assertIn("posit_vs_int", config["number_formats"])
        runtime = self.gpu_runtime(variant="FOUR_AGENT", run="diag_run")
        runtime._diagnose_at_start()
        event = next(e for e in runtime.state["events"] if e.get("status") == "RUNTIME_DIAGNOSIS")
        self.assertEqual(event["result"]["status"], "SUCCESS", event)
        self.assertEqual([op for op, _ in self.worker.payloads], ["diagnose", "activation_profile"])
        self.assertEqual(self.worker.payloads[-1][1]["calibration_samples"], 2)
        evidence = runtime.state["evidence"][event["result"]["evidence_name"]]
        record = runtime.store.get(evidence) if isinstance(evidence, str) else evidence
        text = json.dumps(record)
        self.assertIn("absmax_over_p999", text)
        self.assertIn("most_stretched_output_ranges", text)
        single = self.gpu_runtime(run="diag_single")
        bad = self.act(single, "DIAGNOSE_RISK", {"activation_samples": 3})
        self.assertEqual(bad["error"], "SCHEMA_INVALID")

    def test_run_facts_list_untried_format_families(self):
        runtime = self.runtime(variant="SINGLE_AGENT", run="family_run")
        self.act(runtime, "PROPOSE_CANDIDATE", {"activation_formats": ["int8"]})
        facts = runtime.run_facts()
        self.assertEqual(facts["pools"][0]["settings"]["weight_format_family"], ["INT"])
        self.assertEqual(facts["settings"]["weight_format_family"]["not_tried"], ["POSIT"])
        self.assertEqual(facts["settings"]["activation_format_family"]["not_tried"], ["POSIT", "FLOAT16"])
        self.act(runtime, "PROPOSE_CANDIDATE", {"weight_formats": ["int4", "p6e1"], "activation_formats": ["int8", "p8e1"]})
        facts = runtime.run_facts()
        self.assertEqual(facts["settings"]["weight_format_family"]["used"], ["INT", "POSIT"])
        self.assertEqual(facts["settings"]["weight_format_family"]["not_tried"], [])
        self.assertEqual(facts["settings"]["activation_format_family"]["not_tried"], ["FLOAT16"])

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_work_on_a_pool_previewed_far_worse_is_reviewed_once(self):
        runtime = self.gpu_runtime(run="preview_review_run")
        self.assertEqual(runtime.config["preview_review"], {"ratio": 3.0})
        good = self.act(runtime, "PROPOSE_CANDIDATE", {"activation_formats": ["int8"]})["pool_id"]
        self.act(runtime, "PREVIEW_POOL", {"pool_id": good})
        bad = self.act(runtime, "PROPOSE_CANDIDATE", {"activation_formats": ["int8"],
                                                      "weight_granularity": "PER_TENSOR"})["pool_id"]
        self.act(runtime, "PREVIEW_POOL", {"pool_id": bad})
        previews = runtime.state["previews"]
        self.assertGreaterEqual(previews[bad]["objective"], 3 * previews[good]["objective"])
        table = self.act(runtime, "USE_BC", {"calibration_samples": 10, "pool_id": bad})["table_id"]
        used = dict(runtime.budget.grants["global"]["used"])
        review = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table})
        self.assertEqual(review["status"], "PREVIEW_REVIEW", review)
        self.assertEqual((review["pool_id"], review["best_pool_id"]), (bad, good))
        self.assertIn("Send the same action again", review["message"])
        self.assertEqual(runtime.budget.grants["global"]["used"], used)            # nothing ran or was charged
        solved = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table})       # sent again: runs
        self.assertEqual(solved["status"], "OPTIMAL", solved)
        compiled = self.act(runtime, "REQUEST_COMPILE", {"candidate_id": solved["candidate_id"]})
        self.assertEqual(compiled["status"], "SUCCESS", compiled)                 # once per pool
        good_table = self.act(runtime, "USE_BC", {"calibration_samples": 10, "pool_id": good})["table_id"]
        other = self.act(runtime, "SOLVE_MILP", {"cost_table_id": good_table, "pool_id": good})
        self.assertEqual(other["status"], "OPTIMAL", other)                       # the best pool: never reviewed
        # delegations name their pool by a pool, cost-table or candidate reference
        spec = lambda kind, rid: {"input_refs": [{"kind": kind, "id": rid}], "expected_outputs": []}   # noqa: E731
        self.assertEqual(runtime._spec_pools(spec("cost_table", table)), [bad])
        self.assertEqual(runtime._spec_pools(spec("candidate", solved["candidate_id"])), [bad])
        runtime.state["preview_reviewed_pools"].clear()
        delegated = runtime._preview_review("REQUEST_FULL_EVAL", runtime._spec_pools(spec("candidate", solved["candidate_id"])))
        self.assertEqual((delegated["status"], delegated["action"]), ("PREVIEW_REVIEW", "REQUEST_FULL_EVAL"))
        self.assertIsNone(runtime._preview_review("RUN_SEARCH", runtime._spec_pools(spec("pool", good))))

    def test_adaround_needs_the_gpu_worker_stochastic_does_not(self):
        tool = lm_tools.lm_tools(self.context, self.root / "r", self.worker)["QUANTIZE_CANDIDATE"]
        self.assertIn("ADAROUND is unavailable (no GPU worker)", tool.description)
        self.assertEqual(tool.seconds_hint, lm_tools.STOCHASTIC_SECONDS + lm_tools.RANGE_SECONDS)
        runtime = self.runtime(variant="SINGLE_AGENT", run="cpu_run")
        refused = self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "ADAROUND"})
        self.assertEqual(refused["error"], "CAPABILITY_MISSING", refused)
        self.assertEqual(self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC"})["status"], "SUCCESS")
        self.assertEqual(self.worker.calls, ["stochastic_round"])

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_stochastic_pool_is_seeded_and_feeds_estimators_and_compile(self):
        runtime = self.gpu_runtime()
        for bad in ({"rounding": "STOCHASTIC", "calibration_samples": 10}, {"rounding": "STOCHASTIC", "seed": -1},
                    {"rounding": "STOCHASTIC", "weight_formats": ["int4", "p4e1"]}, {"rounding": "ADAROUND", "seed": 1},
                    {"rounding": "NEAREST"}):
            self.assertEqual(self.act(runtime, "QUANTIZE_CANDIDATE", bad)["error"], "SCHEMA_INVALID", bad)
        self.assertEqual(self.worker.calls, [])                              # refused before any work
        tool = runtime.tools["QUANTIZE_CANDIDATE"]
        self.assertEqual(tool.seconds_fn({"arguments": {"rounding": "STOCHASTIC"}}), lm_tools.STOCHASTIC_SECONDS)
        result = self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC", "seed": 3,
                                                          "activation_formats": ["int8"]})
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(self.worker.payloads[-1][1]["seed"], 3)
        self.assertEqual(self.worker.payloads[-1][1]["formats"], ["int4", "int6", "int8"])
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        weight = pool["quantizer"]["weight"]
        self.assertEqual((weight["rounding"], weight["rounding_config"]["seed"]), ("STOCHASTIC", 3))
        rounded = weight["rounded_weights"]
        result = self.act(runtime, "USE_BC", {"calibration_samples": 10, "pool_id": pool["pool_id"]})
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(self.worker.payloads[-1][1]["rounded_weights"], rounded["path"])
        solved = self.act(runtime, "SOLVE_MILP", {"cost_table_id": result["table_id"]})
        self.assertIn("candidate_id", solved, solved)
        self.assertEqual(self.act(runtime, "REQUEST_COMPILE", {"candidate_id": solved["candidate_id"]})["status"],
                         "SUCCESS")
        self.assertEqual(self.worker.payloads[-1][1]["rounded_weights_sha256"], rounded["sha256"])
        other = self.act(runtime, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC", "seed": 4,
                                                         "activation_formats": ["int8"]})
        self.assertNotEqual(runtime.state["pools"][other["pool_id"]]["quantizer_id"], pool["quantizer_id"])
        facts = runtime.run_facts()["settings"]["weight_rounding"]
        self.assertIn("STOCHASTIC", json.dumps(facts))

    def test_os_plus_creates_a_model_version_used_by_every_tool(self):
        runtime = self.gpu_runtime()
        self.act(runtime, "PROPOSE_CANDIDATE")
        old_pool = runtime.state["active_pool"]
        targets = ["site:L00:q_proj", "site:L01:down_proj"]
        result = runtime.execute("coordinator", proposal("OS_PLUS", targets=targets, action_id="os1",
                                                         arguments={"weight_format": "int4"}))
        self.assertEqual(result["status"], "SUCCESS", result)
        groups = [list(g) for g in self.worker.payloads[-2][1]["groups"]]
        self.assertEqual(groups, [[0, "qkv"], [1, "down"]])               # q_proj -> the shared q/k/v input
        version = runtime.state["versions"]["model"]
        self.assertTrue(version.startswith("m1:"))
        self.assertIsNone(runtime.state["active_pool"])
        self.assertEqual(self.act(runtime, "USE_BC", {"calibration_samples": 10, "pool_id": old_pool})["error"],
                         "STALE_ARTIFACT")
        self.act(runtime, "PROPOSE_CANDIDATE")
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        record = runtime.state["models"][version]
        self.assertEqual(pool["quantizer"]["model_version"], version)
        self.assertEqual(pool["quantizer"]["activation"]["ranges"]["path"], record["artifacts"]["ranges"])
        self.assertEqual(self.act(runtime, "USE_BC", {"calibration_samples": 10})["status"], "SUCCESS")
        self.assertEqual(self.worker.payloads[-1][1]["model_version"]["onnx"], record["artifacts"]["onnx"])
        again = runtime.execute("coordinator", proposal("OS_PLUS", targets=targets, action_id="os2"))
        self.assertEqual(again["error"], "INVALID_STATE")                   # no stacking

    def test_os_plus_without_gain_or_equivalence_keeps_the_model(self):
        for worker, code in ((FakeLMWorker(os_improves=False), "NO_IMPROVEMENT"),
                             (FakeLMWorker(os_equivalent=False), "FP_EQUIVALENCE_FAILED")):
            self.worker = worker
            runtime = self.gpu_runtime()
            result = runtime.execute("coordinator", proposal("OS_PLUS", targets=["site:L00:q_proj"], action_id="o"))
            self.assertEqual(result["error"], code)
            self.assertEqual(runtime.state["versions"]["model"], "m0")
            import shutil
            shutil.rmtree(self.root / "gpu_run")

    def test_lm_worker_runs_lm_worker_script(self):
        mixed = self.root / "mixed"
        mixed.mkdir()
        (mixed / "run_cnn_baselines.py").write_text("")
        worker = LMWorker(sys.executable, mixed, context_dir=self.context.root)
        self.assertEqual(worker.script.name, "lm_worker.py")
        response = None
        with self.assertRaises(ContractError) as caught:      # unknown op: the worker answers FAILED
            response = worker.call("no_such_op", self.root / "w", {}, 60)
        self.assertIsNone(response)
        self.assertIn("no_such_op", str(caught.exception))

    def test_disabling_unknown_tool_is_an_error(self):
        with self.assertRaises(ContractError):
            lm_tools.lm_tools(self.context, self.root / "r", self.worker, disabled_tools=("USE_HAWQ",))
        tools = lm_tools.lm_tools(self.context, self.root / "r", self.worker, disabled_tools=("DIAGNOSE_RISK",))
        self.assertNotIn("DIAGNOSE_RISK", tools)


if __name__ == "__main__":
    unittest.main()


class LMWorkerNumericsTests(unittest.TestCase):
    """lm_worker's stochastic rounding and range methods (numpy only)."""

    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        package = Path(lm_tools.__file__).parent
        mixed = Path(__file__).resolve().parents[2] / "mixed_precision"
        for path in (package, mixed):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        if str(mixed / "qwen35_assets" / "gpu_deps") not in sys.path:      # onnx for the CUDA venv (lm_worker._setup)
            sys.path.append(str(mixed / "qwen35_assets" / "gpu_deps"))
        import lm_worker
        self.lw = lm_worker

    def test_unbiased_on_the_nearest_grid_and_survives_requantization(self):
        import numpy as np
        try:
            from run_w8_per_channel_check import per_channel_int
        except ImportError:
            self.skipTest("mixed_precision not importable")
        w = np.random.default_rng(1).standard_normal((16, 4000)).astype(np.float32)
        for bits in (4, 6, 8):
            codes, scale = self.lw.stochastic_codes(w, bits, np.random.default_rng([0, 0, bits]))
            rounded = codes.astype(np.float32) * scale[:, None]
            qmax = (1 << (bits - 1)) - 1
            self.assertEqual(int(np.abs(codes).max()), qmax)
            np.testing.assert_array_equal(np.abs(codes).max(1), qmax)          # every channel's max kept exact
            np.testing.assert_array_equal(per_channel_int(rounded, bits), rounded)   # the pass keeps the rounding
            t = w / scale[:, None]
            self.assertTrue(np.all(np.abs(codes - t) < 1 + 1e-6))               # floor or ceil only
            self.assertLess(abs(float((rounded - w).mean() / scale.mean())), 0.01)  # unbiased
            nearest = ((per_channel_int(w, bits) - w) ** 2).sum()
            self.assertGreater(((rounded - w) ** 2).sum(), nearest)
        again, _ = self.lw.stochastic_codes(w, 4, np.random.default_rng([0, 0, 4]))
        other, _ = self.lw.stochastic_codes(w, 4, np.random.default_rng([1, 0, 4]))
        np.testing.assert_array_equal(again, self.lw.stochastic_codes(w, 4, np.random.default_rng([0, 0, 4]))[0])
        self.assertTrue((again != other).any())

    def test_range_methods_and_symmetric_qparams(self):
        import numpy as np
        try:
            import eval_random_mixed_precision as erm
        except ImportError:
            self.skipTest("mixed_precision not importable")
        self.assertEqual(erm.int_qparams_symmetric(-2.0, 3.0, 8), (3.0 / 127, 0))
        self.assertEqual(erm.int_qparams_symmetric(-3.0, 1.0, 4), (3.0 / 7, 0))
        x = np.random.default_rng(0).standard_normal(200_000) * 2 + 0.5
        x[:3] = [40.0, -25.0, 30.0]                                         # outliers
        lo, hi = float(x.min()), float(x.max())
        bins = self.lw.RANGE_BINS
        stats = {"lo": lo, "hi": hi, "absmax": max(-lo, hi), "e_abs": np.linspace(0, max(-lo, hi), bins + 1),
                 "e_val": np.linspace(lo, hi, bins + 1)}
        stats["h_abs"] = np.histogram(np.abs(x), stats["e_abs"])[0].astype(float)
        stats["h_val"] = np.histogram(x, stats["e_val"])[0].astype(float)
        r = lambda method, sym, bits=8, p=99.99: self.lw.lm_range(method, sym, stats, p, bits)   # noqa: E731
        self.assertEqual(r("MINMAX", False), [lo, hi])
        self.assertEqual(r("MINMAX", True), [-40.0, 40.0])
        p_lo, p_hi = r("PERCENTILE", False, p=99.9)
        self.assertTrue(lo < p_lo < -5 and 5 < p_hi < hi)
        for sym in (False, True):
            m8, m4 = r("MSE", sym, 8), r("MSE", sym, 4)
            self.assertLess(m4[1], m8[1])                                   # fewer levels: tighter clipping
            self.assertLess(m8[1], hi)
            k = r("KL", sym, 8)
            self.assertLess(k[1], hi)
            if sym:
                self.assertEqual(m4[0], -m4[1])

        def error(rng, bits, sym):
            return float(((self.lw._fake_quant(x, rng[0], rng[1], bits, sym) - x) ** 2).mean())
        self.assertLess(error(r("MSE", True, 4), 4, True), error(r("MINMAX", True, 4), 4, True))
        self.assertLess(error(r("MSE", False, 4), 4, False), error(r("MINMAX", False, 4), 4, False))

    def test_per_tensor_weight_quantizers_match_the_pass(self):
        import numpy as np
        try:
            import eval_random_mixed_precision as erm
        except ImportError:
            self.skipTest("mixed_precision not importable")
        w = np.random.default_rng(2).standard_normal((32, 300)).astype(np.float32)
        w[3, 7] = 9.0                                                       # one outlier sets the tensor's scale
        for bits in (4, 8):
            ref = erm.np_fake_quant_weight(w, f"int{bits}", None)
            np.testing.assert_array_equal(self.lw.int_weight(w, bits, True), ref)
            self.assertFalse(np.array_equal(self.lw.int_weight(w, bits, False), ref))
            codes, scale = self.lw.stochastic_codes(w, bits, np.random.default_rng([0, 0, bits]), per_tensor=True)
            self.assertEqual(len(set(scale.tolist())), 1)
            rounded = codes.astype(np.float32) * scale[:, None]
            np.testing.assert_array_equal(self.lw.int_weight(rounded, bits, True), rounded)
            try:
                import torch
            except ImportError:
                continue
            dq = self.lw.DeviceQuant(None, "cpu", [f"int{bits}"])
            np.testing.assert_array_equal(dq.weight(torch.from_numpy(w), f"int{bits}", True).numpy(), ref)
