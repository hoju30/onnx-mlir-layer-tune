"""Real-tool adapters and Runtime commits, with a fake numerical worker (no onnx-mlir, no model)."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest

from handoff import delegation_args, delegation_for, returning
from unittest.mock import patch

from agentic_mpq import cnn_tools
from agentic_mpq.cnn_tools import CNNContext, Worker, cnn_tools as make_tools, evaluate_test, make_pool
from agentic_mpq.contracts import ContractError, digest
from agentic_mpq.policies import RulePolicy
from agentic_mpq.runtime import ONE_CHANGE_PRINCIPLE, Runtime, Tool
from agentic_mpq.storage import ArtifactStore
from agentic_mpq.tools import solve_allocation, validate_allocation

try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

SITES = [("site:main:w0", "n0", 1000, 1e6, "int8"), ("site:main:w1", "n1", 4000, 2e6, None),
         ("site:main:w2", "n2", 8000, 2e6, None)]
BC = {"n0": {"int4": 9, "int5": 5, "int6": 3, "int8": 0.2}, "n1": {"int4": 5, "int5": 2, "int6": 1, "int8": 0.1},
      "n2": {"int4": 2, "int5": 1, "int6": 0.5, "int8": 0.05}}
SQNR = {"n0": {"int4": 4, "int6": 2, "int8": 0}, "n1": {"int4": 1, "int6": 0.9, "int8": 0},
        "n2": {"int4": 3, "int6": 2, "int8": 0}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_context(root: Path) -> CNNContext:
    root.mkdir(parents=True, exist_ok=True)
    sites = [{"site_id": s, "node": n, "op": "Conv", "weight": n + ".w", "elements": e, "macs": m, "fixed_format": f,
              "input_tensor": n + ".x", "output_tensor": n + ".y", "blocks": []} for s, n, e, m, f in SITES]
    graph = {"quantization_sites": [{"id": s[0]} for s in SITES],
             "nodes": [{"id": "op:n1", "kind": "OP", "name": "n1"}, {"id": "op:n2", "kind": "OP", "name": "n2"},
                       {"id": "op:add", "kind": "OP", "name": "add"},
                       {"id": "tensor:sum", "kind": "TENSOR", "value_name": "sum"}],
             "pattern_report": {"patterns": [{"id": "block:res", "pattern_type": "RESIDUAL", "match_status": "VERIFIED",
                                              "member_op_ids": ["op:n1", "op:n2", "op:add"],
                                              "exit_tensors": ["tensor:sum"]}]}}
    (root / "graph.json").write_text(json.dumps(graph))
    (root / "ranges.json").write_text(json.dumps({f"{n}.{k}": [-1.0 - i, 2.0 + i] for i, (_, n, *_) in enumerate(SITES)
                                                  for k in ("x", "y")}))
    (root / "baseline_reference.json").write_text(json.dumps({"hidden_from_agents": True, "configs": {
        "FP32": {"labels": ["FP32"], "test_top1": 0.7, "test_loss": 1.0, "validation_top1": 0.71}}}))
    files = {}
    for name in ["graph.json", "ranges.json", "baseline_reference.json"] + [
            f"{s}_{k}.npy" for s in ("calibration", "validation", "test") for k in ("inputs", "labels")]:
        if not (root / name).exists():
            (root / name).write_bytes(name.encode())
        files[name] = {"path": name, "sha256": sha(root / name)}
    datasets = {s: {"id": f"toy:{s}", "sample_ids": [f"{s}:{i}" for i in range(n)], "indices": list(range(n)), "size": n}
                for s, n in (("calibration", 64 + 1024), ("validation", 10), ("test", 10))}
    datasets["calibration"]["subsets"] = {"pool": [0, 64], "wide": [64, 64 + 1024]}
    context = {"schema_version": cnn_tools.CONTEXT_VERSION, "model": {"key": "toy", "onnx_sha256": "x"},
               "sites": sites, "datasets": datasets, "files": files,
               "resource_points": {"knee": {"R": 0.77, "max_weight_bytes": 10000, "max_bops": 3.2e8}},
               "int8_reference": {}, "R_min": 0.5, "activation_ranges_source": "toy",
               "weight_formats_offered": ["int4", "int5", "int6", "int7", "int8"],
               "default_weight_formats": ["int4", "int6", "int8"]}
    (root / "context.json").write_text(json.dumps(context))
    return CNNContext(root)


class FakeWorker:
    """Canned worker responses; evaluation quality follows the compiled formats."""

    def __init__(self, *, equivalent=True, improved=True):
        self.calls, self.payloads = [], []
        self.libraries = {}
        self.equivalent, self.improved = equivalent, improved

    def call(self, op, work_dir, payload, timeout):
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=False)
        self.calls.append(op)
        self.payloads.append((op, dict(payload)))
        if op == "calibrate_ranges" and payload.get("plan"):       # 0.41: per tensor, each with its method
            width = {"MINMAX": 1.0, "PERCENTILE": 0.5, "MSE": 0.7, "KL": 0.6}
            (work / "ranges.json").write_text(json.dumps({t: [-width[m], width[m]] for t, (m, _) in payload["plan"].items()}))
            return {"ranges_path": str(work / "ranges.json"), "ranges_sha256": sha(work / "ranges.json"),
                    "clipped_fraction": {"max": 0.0, "mean": 0.0}, "range_width_vs_minmax": {"median": 0.9},
                    "seconds": 0.0, "wall_seconds": 0.0}
        if op == "calibrate_ranges":
            (work / "ranges.json").write_text(json.dumps({"x": [-1.0, 1.0], "op": payload["range_method"]}))
            return {"ranges_path": str(work / "ranges.json"), "ranges_sha256": sha(work / "ranges.json"),
                    "clipped_fraction": {"max": 0.0, "mean": 0.0}, "range_width_vs_minmax": {"median": 0.9},
                    "seconds": 0.0, "wall_seconds": 0.0}
        if op == "adaround":                                     # node|format entries, tagged by this call
            import numpy as np
            np.savez(work / "rounded.npz", **{f"{n}|{f}": np.array([len(self.calls)], dtype=np.float32)
                                              for n in payload["nodes"] for f in payload["formats"]})
        if op == "stochastic_round":
            (work / "rounded.npz").write_bytes(op.encode())
        if op in ("stochastic_round", "adaround"):
            extra = {"config": {"iterations": 1, "max_bits": 6}, "note": "fake", "device": "cpu", "seconds": 0.0,
                     "layers": {"n1|int4": {"rounding": "ADAROUND", "reconstruction_nearest": 1.0,
                                            "reconstruction_adaround": 0.5}}} if op == "adaround" else {}
            return {"rounded_weights": str(work / "rounded.npz"), "rounded_weights_sha256": sha(work / "rounded.npz"),
                    "requant_max_steps": 0.0, **extra, "wall_seconds": 0.0}
        if op == "sqnr_pairs":
            singles = {n: {f: SQNR[n][f] for f in payload["formats"][n]} for pair in payload["pairs"] for n in pair}
            joint = {f"{a}|{b}": {f"{fa}|{fb}": singles[a][fa] + singles[b][fb] + 0.5 * (fa == fb == "int4")
                                  for fa in payload["formats"][a] for fb in payload["formats"][b]}
                     for a, b in payload["pairs"]}
            inter = {pair: {k: v - singles[pair.split("|")[0]][k.split("|")[0]] - singles[pair.split("|")[1]][k.split("|")[1]]
                            for k, v in terms.items()} for pair, terms in joint.items()}
            return {"singles": singles, "joint": joint, "interactions": inter, "wall_seconds": 0.0}
        if op == "sqnr_conditional":
            bg = payload["background"]
            return {"costs": {n: {f: 2.0 * SQNR[n][f] + (bg[n] == "int4") for f in payload["formats"][n]}
                              for n in payload["targets"]}, "wall_seconds": 0.0}
        if op == "block_eval":
            return {"blocks": {b["id"]: {"nodes": b["nodes"], "combos": {}} for b in payload["blocks"]},
                    "wall_seconds": 0.0}
        if op == "activation_profile":
            return {"sites": {n: {"zero_fraction": 0.5} for n in ("n0", "n1", "n2")}, "wall_seconds": 0.0}
        if op == "export_graph":
            return {"graph_export": str(work / "g.json"), "weights": str(work / "w.npz"), "wall_seconds": 0.0}
        if op == "os_plus_search":
            improved = payload["nodes"] if self.improved else []
            return {"parameters": str(work / "p.npz"), "parameters_sha256": "x", "improved": improved,
                    "targets": {n: {"chosen": "SCALE" if self.improved else "NONE", "relative_gain": 0.5}
                                for n in payload["nodes"]}, "objective": "fake", "wall_seconds": 0.0}
        if op == "apply_os_plus":
            (work / "model.onnx").write_bytes(b"transformed")
            return {"model_onnx": str(work / "model.onnx"), "model_sha256": sha(work / "model.onnx"),
                    "fp_equivalence": {"equivalent": self.equivalent, "max_abs_logit_diff": 0.0},
                    "transformed_nodes": payload["nodes"], "wall_seconds": 0.0}
        if op == "diagnose":
            return {"sites": {s[0]: {"weight_share": 0.3} for s in SITES}, "definitions": {}, "wall_seconds": 0.0}
        if op == "bc" and payload.get("activation_term"):            # B + C over weight x activation candidates
            key = lambda w, a: w if a == "int8" else f"{w}+{a}"            # noqa: E731
            act = {"int4": 0.3, "int6": 0.05, "int8": 0.01, "p8e1": 0.008, "p8e0": 0.009, "p8e2": 0.007}
            return {"costs": {n: {key(w, a): BC[n][w] + act[a] for w in payload["formats"] if w in BC[n]
                                  for a in payload["act_formats"]} for n in BC},
                    "definition": "B + C", "timing": {}, "wall_seconds": 0.0}
        if op in ("bc", "sqnr"):
            table = BC if op == "bc" else SQNR
            if op == "sqnr" and payload.get("candidate_specs"):       # weight x activation candidates
                specs = payload["candidate_specs"]
                return {"costs": {n: {c: table[n][w] * (1.5 if a != "int8" else 1.0) for c, (w, a) in specs.items()
                                      if w in table[n]} for n in table}, "timing": {}, "wall_seconds": 0.0}
            return {"costs": {n: {f: table[n][f] for f in payload["formats"] if f in table[n]} for n in table},
                    "timing": {}, "wall_seconds": 0.0}
        if op == "compile":
            library = f"/fake/{digest(payload['weight_formats'])[:8]}.so"
            self.libraries[library] = payload["weight_formats"]
            return {"verified": True, "library": library, "library_bytes": 1, "constants_bytes": 1,
                    "compile_seconds": 0.0, "pass_warnings": [], "smoke": {"finite_logits": True},
                    "prerounded_requant_max_steps": 0.0 if "rounded_weights" in payload else None,
                    "node_formats_env_sha256": "x", "weight_per_channel": True, "artifact_note": "fake",
                    "wall_seconds": 0.0}
        if op == "evaluate":
            formats = list(self.libraries[payload["library"]].values())
            top1 = 0.70 - 0.01 * formats.count("int4") - 0.002 * formats.count("int6")
            return {"split": payload["split"], "n": 10, "metrics": {"top1": top1, "top5": 0.9, "loss": 1.0},
                    "standard_errors": {"top1": 0.01, "loss": 0.01}, "per_image": "x", "wall_seconds": 0.0}
        raise AssertionError(op)


def proposal(action, *, arguments=None, targets=None, action_id=None, budget=None):
    return {"action_id": action_id or f"t:{action}", "action": action,
            "targets": [s[0] for s in SITES] if targets is None else targets, "arguments": arguments or {},
            "reason_codes": ["TEST"], "evidence_refs": [], "requested_budget": budget or {},
            "on_failure": "KEEP_INCUMBENT"}


class CNNHarness(unittest.TestCase):
    """Fixture and helpers only (no tests), so subclasses do not rerun another class's tests."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.context = make_context(self.root / "context")
        self.worker = FakeWorker()

    def runtime(self, budgets=None, tools=None, gpu=None, profile=None, rule=False):
        """profile "0.39": the H3 version's pool tools (PROPOSE_CANDIDATE nearest + QUANTIZE_CANDIDATE). rule: a
        rule policy's run config, as run_cnn builds it (without the 0.42 agent bookkeeping)."""
        config = self.context.experiment_config(point="knee", budgets=budgets, prompt_profile=profile)
        if rule:
            config = cnn_tools.rule_config(config)
        store = ArtifactStore(self.root / "run")
        store.write("context_ref.json", {"context_dir": str(self.context.root), "context_sha256": sha(self.context.root / "context.json")})
        return Runtime(config, store, tools or make_tools(self.context, store.root, self.worker, gpu_worker=gpu,
                                                          prompt_profile=profile),
                       set(self.context.allocation_sites), model={"model_id": "test"})

    def delegate(self, runtime, action, role, budget, arguments=None):
        if runtime.timed and "tool_seconds" not in budget:     # subtasks need tool time (unused time returns)
            budget = {**budget, "tool_seconds": runtime.budget.remaining(runtime.current_task["grant"])["tool_seconds"]}
        action_id = f"d:{action}:{runtime.state['steps']}"
        result = runtime.execute("coordinator", proposal(action, budget=budget, action_id=action_id,
                                                         arguments=arguments or delegation_for(runtime, action)))
        self.assertEqual(result["status"], "DELEGATED", result)
        self.assertEqual(runtime.current_task["role"], role)

    def use_paired_worker(self):
        """FULL_EVAL writes real per-image results (the first top1 x 200 images right), so evaluations pair."""
        np = __import__("numpy")

        class PairedWorker(type(self.worker)):
            def call(self, op, work_dir, payload, timeout):
                result = super().call(op, work_dir, payload, timeout)
                if op == "evaluate":
                    Path(work_dir).mkdir(parents=True, exist_ok=True)
                    right = round(result["metrics"]["top1"] * 200)
                    correct = np.r_[np.ones(right), np.zeros(200 - right)]
                    np.savez(Path(work_dir) / "per_image.npz", correct1=correct, loss=1 - correct)
                    result.update(per_image=str(Path(work_dir) / "per_image.npz"), n=200)
                return result
        self.worker.__class__ = PairedWorker

    def with_pool_and_bc(self, runtime):
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        self.assertEqual(runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE"))["status"], "SUCCESS")
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 2})
        result = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10}))
        self.assertEqual(result["status"], "SUCCESS", result)
        return result["table_id"]


class CNNToolTests(CNNHarness):
    def test_pool_resources_and_fixed_sites(self):
        pool = make_pool(self.context, ["int4", "int8"])
        self.assertEqual([c["id"] for c in pool["sites"]["site:main:w0"]], ["int8"])
        w2 = {c["id"]: c for c in pool["sites"]["site:main:w2"]}
        self.assertEqual(w2["int4"]["size_bytes"], 4000)
        self.assertEqual(w2["int4"]["bops"], 2e6 * 4 * 8)
        self.assertEqual(pool["pool_id"], make_pool(self.context, ["int4", "int8"])["pool_id"])

    def test_precheck_rejects_before_any_budget_is_charged(self):
        runtime = self.runtime()
        self.with_pool_and_bc(runtime)
        used = dict(runtime.budget.grants["global"]["used"])
        result = runtime.execute("evaluation", proposal("USE_SQNR", arguments={"calibration_samples": 7}))
        self.assertEqual(result["error"], "SCHEMA_INVALID")
        self.assertEqual(runtime.budget.grants["global"]["used"], used)
        self.assertEqual(self.worker.calls, ["bc"])

    def test_cost_table_is_committed_and_shown_by_role(self):
        runtime = self.runtime()
        table_id = self.with_pool_and_bc(runtime)
        table = runtime.state["cost_tables"][table_id]
        self.assertEqual(table["costs"]["site:main:w1"], {"int4": 5, "int6": 1, "int8": 0.1})
        self.assertEqual(table["calibration"]["samples"], 10)
        self.assertIn("costs", runtime.observation()["cost_tables"][table_id])        # evaluation sees numbers
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        self.assertNotIn("costs", runtime.observation()["cost_tables"][table_id])     # coordinator: summary only

    def test_missing_cost_for_a_new_pool_format(self):
        runtime = self.runtime()
        table_id = self.with_pool_and_bc(runtime)
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={"weight_formats": ["int6", "int7"]},
                                                        action_id="p2"))
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r3")))
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 1, "backend_calls": 1})
        result = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": table_id}))
        self.assertEqual(result["error"], "MISSING_COST")
        self.assertEqual(runtime.budget.remaining(runtime.current_task["grant"])["backend_calls"], 1)

    def test_select_candidate_pool_rules(self):
        runtime = self.runtime()
        self.with_pool_and_bc(runtime)
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 3, "backend_calls": 1})  # can still search
        bad = [({"site:main:w1": ["int4", "int6", "int8"]}, None, "EMPTY_SITE"),
               ({"site:main:w1": ["int4", "int6"], "site:main:w2": ["int4", "int6"]}, None, "INFEASIBLE_POOL"),
               ({"site:main:w1": ["int4"]}, ["site:main:w2"], "TARGET_OUT_OF_SCOPE"),
               ({"site:main:w1": ["int5"]}, None, "INVALID_TARGET")]
        for k, (remove, targets, code) in enumerate(bad):
            result = runtime.execute("search", proposal("SELECT_CANDIDATE_POOL", arguments={"remove": remove},
                                                        targets=targets, action_id=f"s{k}"))
            self.assertEqual(result["error"], code, result)
        result = runtime.execute("search", proposal("SELECT_CANDIDATE_POOL", arguments={"remove": {"site:main:w1": ["int4"]}},
                                                    action_id="ok"))
        self.assertEqual(result["status"], "SUCCESS", result)
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        self.assertEqual([c["id"] for c in pool["sites"]["site:main:w1"]], ["int6", "int8"])
        self.assertIsNotNone(pool["parent_pool_id"])

    def test_delegation_costs_show_held_seconds_and_a_grant_must_run_a_producer(self):
        runtime = self.runtime()
        _, contract, roles = runtime.compact_guides("coordinator")
        self.assertEqual(roles["evaluation"]["tool_costs"]["FULL_EVAL"],
                         {"tool_calls": 1, "full_evaluations": 1, "tool_seconds": 300})
        self.assertIn("tool_seconds a call holds", contract)
        self.assertIn("'tool_seconds': 300", runtime._guide("coordinator", "REQUEST_FULL_EVAL"))
        self.with_pool_and_bc(runtime)
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        short = runtime.execute("coordinator", proposal(
            "RUN_SEARCH", budget={"tool_calls": 3, "backend_calls": 1, "tool_seconds": 59}, action_id="d1",
            arguments=delegation_for(runtime, "RUN_SEARCH")))
        self.assertEqual(short["error"], "BUDGET_INSUFFICIENT", short)
        self.assertIn("SOLVE_MILP {'tool_calls': 1, 'backend_calls': 1, 'tool_seconds': 60}", short["message"])
        self.assertEqual(len(runtime.state["task_stack"]), 1)                     # nothing was split
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 3, "backend_calls": 1, "tool_seconds": 60})

    def test_quantize_holds_seconds_by_its_rounding(self):
        runtime = self.runtime(gpu=self.worker, profile="0.39")
        tool = runtime.tools["QUANTIZE_CANDIDATE"]
        seconds = lambda args: tool.seconds_fn({"arguments": args})
        self.assertEqual(seconds({"rounding": "STOCHASTIC"}), 60)
        self.assertEqual(seconds({"rounding": "ADAROUND"}), 2 * 210)                    # default int4 / int6 / int8
        self.assertEqual(seconds({"rounding": "ADAROUND", "weight_formats": ["int4", "int5", "int6", "int8"]}), 630)
        self.assertIn("Holds 60-630 tool_seconds", runtime._guide("quantization_policy", "QUANTIZE_CANDIDATE"))
        tune = runtime.delegation_examples("coordinator")["TUNE_QUANTIZER"]["requested_budget"]
        # one ADAROUND pool (630 s) and two cheap ones (60 s), one more call; the Runtime previews them itself
        self.assertEqual((tune["tool_calls"], tune.get("backend_calls", 0), tune["tool_seconds"]), (4, 0, 750))
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 2, "tool_seconds": 100})
        self.assertIn("QUANTIZE_CANDIDATE", runtime.allowed_actions())                 # STOCHASTIC fits
        result = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id="q1",
                                                                 arguments={"rounding": "ADAROUND"}))
        self.assertEqual(result["error"], "BUDGET_EXCEEDED", result)
        self.assertIn("holds 420 tool_seconds; 100 left", result["message"])
        self.assertEqual(runtime.budget.remaining(runtime.current_task["grant"])["tool_calls"], 2)   # nothing charged

    def test_preview_pool_predicts_the_best_allocation_in_one_unit(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 4, "backend_calls": 3})
        self.assertIn("PREVIEW_POOL", runtime.allowed_actions())
        pool = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE"))["pool_id"]
        first = runtime.execute("quantization_policy", proposal("PREVIEW_POOL", action_id="pv1", targets=[]))
        self.assertEqual(first["status"], "SUCCESS", first)
        table = runtime.state["cost_tables"][first["table_id"]]
        self.assertEqual((table["method"], table["quantizer_id"], first["pool_id"]),
                         ("SQNR", runtime.state["pools"][pool]["quantizer_id"], pool))
        best = solve_allocation(cnn_tools.build_problem(runtime.state["pools"][pool], table,
                                                        runtime.config["constraints"], backend="MILP_HIGHS",
                                                        time_limit_seconds=60))
        self.assertAlmostEqual(first["preview"]["objective_total"], best["objective"])
        self.assertAlmostEqual(first["preview"]["objective"],
                               best["objective"] / table["calibration"]["samples"])     # per calibration image
        self.assertEqual(sum(first["preview"]["choice_counts"].values()), len(runtime.state["pools"][pool]["sites"]))
        self.assertTrue(first["table_reused"])                                 # the Runtime's auto preview built it
        # 0.42: the preview's allocation is a candidate, registered already by the auto preview
        self.assertEqual(list(runtime.state["candidates"]), [first["candidate_id"]])
        self.assertFalse(first["new_candidate"])
        self.assertEqual(runtime.state["candidates"][first["candidate_id"]]["allocation"], best["allocation"])
        again = runtime.execute("quantization_policy", proposal("PREVIEW_POOL", action_id="pv2", targets=[]))
        self.assertTrue(again["table_reused"])
        self.assertEqual(again["preview"]["objective"], first["preview"]["objective"])

    def test_preview_requirement_and_then_the_lowest_preview_pool(self):
        runtime = self.runtime(profile="0.39")
        example = runtime.delegation_examples("coordinator")["TUNE_QUANTIZER"]
        self.assertIn("preview", example["output_templates"])                  # offered, not prescribed
        self.assertEqual(example["arguments"]["task_request"]["expected_outputs"], [])
        tune = {**example["arguments"]["task_request"], "objective": "Compare rounding methods: high int4 error.",
                "expected_outputs": [example["output_templates"]["pool"],
                                     {**example["output_templates"]["preview"], "min_count": 2}]}
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy",
                      {"tool_calls": 5, "backend_calls": 2, "tool_seconds": 1000}, arguments={"task_request": tune})
        first = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0"))["pool_id"]
        runtime.execute("quantization_policy", proposal("PREVIEW_POOL", action_id="v0", targets=[],
                                                        arguments={"pool_id": first}))
        early = runtime.observation()["return_example"]["arguments"]
        self.assertEqual(early["completion_status"], "PARTIAL")             # one quantizer previewed of two
        previews = {first: runtime.state["previews"][first]["objective"]}
        for i, args in enumerate(({"rounding": "STOCHASTIC", "weight_formats": ["int6", "int8"]},), 1):
            pool = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id=f"p{i}",
                                                                   arguments=args))["pool_id"]
            result = runtime.execute("quantization_policy", proposal("PREVIEW_POOL", action_id=f"v{i}", targets=[],
                                                                     arguments={"pool_id": pool}))
            previews[pool] = result["preview"]["objective"]
        best = min(previews, key=previews.get)
        self.assertEqual({k: v["objective"] for k, v in runtime.state["previews"].items()}, previews)
        self.assertEqual(runtime.best_previewed_pool(), best)
        shown = runtime.observation()["candidate_pools"]
        self.assertEqual({pid: shown[pid]["preview_objective"] for pid in previews}, previews)
        result = runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r")))
        self.assertEqual(result["completion_status"], "COMPLETED", result)
        estimate = runtime.delegation_examples("coordinator")["REQUEST_ESTIMATE"]["arguments"]["task_request"]
        self.assertEqual(estimate["input_refs"], [{"kind": "pool", "id": best}])

    def test_full_eval_pairs_candidates_and_accept_needs_a_gain_beyond_noise(self):
        self.use_paired_worker()
        runtime = self.runtime(rule=True)
        policy = RulePolicy(min_candidates=2, estimators=("BC",))
        while sum(bool(c.get("quality")) for c in runtime.state["candidates"].values()) < 2:
            task = runtime.current_task
            runtime.execute(task["role"], policy.propose(task["role"], runtime.observation()))
        a, b = [cid for cid, c in runtime.state["candidates"].items() if c.get("quality")]
        # the later evaluation pairs itself with the earlier one
        second = next(c for c in (a, b) if runtime.state["candidates"][c]["quality"]["paired"])
        first = b if second == a else a
        paired = runtime.state["candidates"][second]["quality"]["paired"]
        self.assertEqual(list(paired), [first])
        self.assertEqual(runtime.state["candidates"][first]["quality"]["paired"], {})
        q = {c: runtime.state["candidates"][c]["quality"]["value"] for c in (a, b)}
        self.assertAlmostEqual(paired[first]["diff"], round(q[second] * 200) / 200 - round(q[first] * 200) / 200)
        while len(runtime.state["task_stack"]) > 1:
            runtime.execute(runtime.current_task["role"], returning(runtime, proposal("RETURN", action_id=f"r{runtime.state['steps']}")))
        low, high = sorted((a, b), key=q.get)
        self.assertEqual(runtime.execute("coordinator", proposal("ACCEPT", targets=[], action_id="acc1",
                                                                 arguments={"candidate_id": low}))["status"], "ACCEPTED")
        shown = runtime.observation()["candidates"][high]["vs_incumbent"]
        self.assertEqual(shown["incumbent"], low)
        # ACCEPT needs a paired gain above accept_min_paired_sigmas (1); beyond_noise marks one above
        # noise_paired_sigmas (2), so a gain between the two is accepted but still shown as within noise
        self.assertEqual((runtime.config["accept_min_paired_sigmas"], runtime.config["noise_paired_sigmas"]), (1.0, 2.0))
        record = runtime.state["candidates"][second]["quality"]["paired"][first]
        record.update(diff=(1 if high == second else -1) * 0.002, se=0.003)
        refused = runtime.execute("coordinator", proposal("ACCEPT", targets=[], action_id="acc2",
                                                          arguments={"candidate_id": high}))
        self.assertEqual(refused["error"], "NO_IMPROVEMENT", refused)
        self.assertIn("within noise", refused["message"])
        record = runtime.state["candidates"][second]["quality"]["paired"][first]   # a refusal restores the state
        record.update(diff=(1 if high == second else -1) * 0.004)                  # 1.33 standard errors
        self.assertIs(runtime.observation()["candidates"][high]["vs_incumbent"]["beyond_noise"], False)
        self.assertEqual(runtime.execute("coordinator", proposal("ACCEPT", targets=[], action_id="acc3",
                                                                 arguments={"candidate_id": high}))["status"], "ACCEPTED")
        noise = runtime.objective_view()["noise"]
        self.assertIn("above 1 standard errors", noise)
        self.assertIn("beyond_noise marks a gain above 2", noise)

    def test_stop_needs_an_incumbent_once_a_candidate_is_validated(self):
        runtime = self.runtime()
        self.assertEqual(runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s0"))["status"],
                         "STOP_REVIEW")                                      # reviewed once (stop_review)
        self.assertEqual(runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s0b"))["status"],
                         "STOPPED")                                          # nothing validated: STOP is fine
        runtime = Runtime(cnn_tools.rule_config(runtime.config), ArtifactStore(self.root / "run2"),
                          make_tools(self.context, self.root / "run2", self.worker), set(self.context.allocation_sites),
                          model={"model_id": "test"})
        policy = RulePolicy(min_candidates=1, estimators=("BC",))
        while not any(c.get("quality") for c in runtime.state["candidates"].values()):
            task = runtime.current_task
            runtime.execute(task["role"], policy.propose(task["role"], runtime.observation()))
        while len(runtime.state["task_stack"]) > 1:
            runtime.execute(runtime.current_task["role"], returning(runtime, proposal("RETURN", action_id=f"r{runtime.state['steps']}")))
        cid = next(c for c, v in runtime.state["candidates"].items() if v.get("quality"))
        refused = runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s1"))
        self.assertEqual(refused["error"], "NO_INCUMBENT", refused)
        self.assertIn(cid, refused["message"])
        runtime.execute("coordinator", proposal("ACCEPT", targets=[], action_id="a1", arguments={"candidate_id": cid}))
        self.assertEqual(runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s2"))["status"], "STOP_REVIEW")
        self.assertEqual(runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s3"))["status"], "STOPPED")

    def test_run_facts_for_the_coordinator(self):
        runtime = self.runtime(profile="0.39")
        facts = runtime.observation()["run_facts"]
        self.assertEqual(set(facts["paths"]), {"new_pool_via_PROPOSE_CANDIDATE", "new_pool_via_QUANTIZE_CANDIDATE",
                                               "another_allocation_from_an_existing_pool"})
        path = facts["paths"]["new_pool_via_PROPOSE_CANDIDATE"]
        self.assertTrue(path["affordable"])
        # PROPOSE (60) + auto preview (150) + SOLVE_MILP (60) + compile (120) + FULL_EVAL (300) held seconds
        self.assertEqual(path["needs"]["tool_seconds"], 690)
        self.assertEqual(path["needs"]["full_evaluations"], 1)
        self.assertEqual(path["needs"]["steps"], 11)
        self.assertEqual(facts["pools"], [])
        rounding = facts["settings"]["weight_rounding"]
        self.assertEqual(rounding["default"], "NEAREST")
        self.assertEqual(rounding["used"], [])
        self.assertIn("ADAROUND", rounding["not_tried"])
        self.assertEqual(facts["settings"]["activation_symmetry"]["default"], "AFFINE")
        self.assertNotIn("weight_formats", facts["settings"])                 # per pool only
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1, "tool_seconds": 300})
        self.assertNotIn("run_facts", runtime.observation())                # subtasks do not get them
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0"))
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r0")))
        facts = runtime.observation()["run_facts"]
        (pool,) = facts["pools"]
        self.assertEqual(pool["pool_id"], result["pool_id"])
        self.assertEqual(pool["settings"]["weight_rounding"], "NEAREST")
        self.assertEqual(pool["settings"]["activation_formats"], ["int8"])
        self.assertEqual(pool["preview_objective"], result["auto_preview"]["preview"]["objective"])
        self.assertEqual(facts["settings"]["weight_rounding"]["used"], ["NEAREST"])
        self.assertNotIn("NEAREST", facts["settings"]["weight_rounding"]["not_tried"])
        self.assertNotIn("BASELINE_FIXED", facts["settings"]["activation_range_method"]["not_tried"])

    def test_preview_reference_from_the_context(self):
        self.assertNotIn("preview_reference", self.context.experiment_config(point="knee"))
        data = self.context.data
        entry = {"constraints": self.context.constraints("knee"), "preview_objective": 12.5, "calibration_samples": 10,
                 "unit": "per image", "source": "test"}
        reference = {"model_onnx_sha256": data["model"]["onnx_sha256"],
                     "calibration_dataset_id": self.context.dataset("calibration")["id"],
                     "ranges_sha256": data["files"]["ranges.json"]["sha256"],
                     "weight_formats": list(data["default_weight_formats"]), "points": {"knee": entry}}
        (self.context.root / "default_preview.json").write_text(json.dumps(reference))
        runtime = self.runtime()
        shown = runtime.observation()["run_facts"]["preview_reference"]
        self.assertEqual(shown["preview_objective"], 12.5)
        self.assertNotIn("source", shown)
        entry["constraints"] = {**entry["constraints"], "max_bops": 1.0}             # other caps: refused
        (self.context.root / "default_preview.json").write_text(json.dumps(reference))
        with self.assertRaises(ContractError) as caught:
            self.context.experiment_config(point="knee")
        self.assertEqual(caught.exception.code, "CONTEXT_MISMATCH")

    def test_search_review_when_every_validated_allocation_is_within_noise(self):
        self.use_paired_worker()
        runtime = self.runtime(rule=True)
        policy = RulePolicy(min_candidates=2, estimators=("BC",))
        while sum(bool(c.get("quality")) for c in runtime.state["candidates"].values()) < 2:
            task = runtime.current_task
            runtime.execute(task["role"], policy.propose(task["role"], runtime.observation()))
        while len(runtime.state["task_stack"]) > 1:
            runtime.execute(runtime.current_task["role"], returning(runtime, proposal("RETURN", action_id=f"r{runtime.state['steps']}")))
        a, b = [cid for cid, c in runtime.state["candidates"].items() if c.get("quality")]
        runtime.execute("coordinator", proposal("ACCEPT", targets=[], action_id="acc", arguments={"candidate_id": a}))
        paired = runtime.state["candidates"][b]["quality"]["paired"] or runtime.state["candidates"][a]["quality"]["paired"]
        for record in paired.values():
            record.update(diff=0.001, se=0.01)                                 # within noise
        search = proposal("RUN_SEARCH", targets=[], action_id="search1", budget={"tool_calls": 1, "backend_calls": 1,
                                                                                 "tool_seconds": 60},
                          arguments=delegation_for(runtime, "RUN_SEARCH"))
        # b moves to a second pool: one validated allocation per pool, two in the run (the earlier rule missed this)
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 2, "tool_seconds": 300})
        second = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p2",
                                                                 arguments={"weight_formats": ["int6", "int8"]}))["pool_id"]
        third = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p3",
                                                                arguments={"weight_formats": ["int5", "int8"]}))["pool_id"]
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="rq")))
        first = runtime.state["candidates"][a]["pool_id"]
        runtime.state["candidates"][b]["pool_id"] = second
        search = proposal("RUN_SEARCH", action_id="search1", budget={"tool_calls": 1, "backend_calls": 1,
                                                                     "tool_seconds": 60},
                          arguments=delegation_args("RUN_SEARCH", inputs=[{"kind": "pool", "id": first}]))
        review = runtime.execute("coordinator", search)
        self.assertEqual(review["status"], "SEARCH_REVIEW", review)
        self.assertEqual(review["target_pools"], [first])
        self.assertEqual({r["pool_id"] for r in review["validated"]}, {first, second})
        self.assertIn("new_pool_via_PROPOSE_CANDIDATE", review["affordable_paths"])
        self.assertEqual(len(runtime.state["task_stack"]), 1)                      # nothing delegated
        fresh = runtime.execute("coordinator", {**search, "action_id": "search3", "arguments": delegation_args(
            "RUN_SEARCH", inputs=[{"kind": "pool", "id": third}])})
        self.assertEqual(fresh["status"], "DELEGATED", fresh)                     # an unmeasured pool: no review
        runtime.execute("search", returning(runtime, proposal("RETURN", action_id="rs")))
        again = runtime.execute("coordinator", {**search, "action_id": "search2"})
        self.assertEqual(again["status"], "DELEGATED", again)                     # the same request runs

    def test_delegations_that_cannot_produce_their_outputs_are_refused(self):
        runtime = self.runtime()
        for action, kind in (("TUNE_QUANTIZER", "pool"), ("RUN_SEARCH", "candidate")):
            refused = runtime.execute("coordinator", proposal(action, targets=[], action_id=f"empty:{action}",
                                                              budget={"tool_calls": 1, "tool_seconds": 60},
                                                              arguments=delegation_args(action, kind=kind)))
            self.assertEqual(refused["error"], "INVALID_TARGET", refused)
            self.assertIn("target_scope_ref", refused["message"])
        self.assertEqual(len(runtime.state["task_stack"]), 1)
        self.assertEqual(runtime.budget.grants["global"]["reserved"]["tool_calls"], 0)   # nothing was split

    def test_evidence_refs_take_index_names_and_explain_bad_refs(self):
        runtime = self.runtime()
        runtime._diagnose_at_start()
        name = next(iter(runtime.state["evidence_index"]))
        ok = runtime.execute("coordinator", {**proposal("STOP", targets=[], action_id="s0"), "evidence_refs": [name]})
        self.assertEqual(ok["status"], "STOP_REVIEW", ok)                      # the name stands for its ref
        bad = runtime.execute("coordinator", {**proposal("STOP", targets=[], action_id="s1"),
                                              "evidence_refs": ["task_result:task:nope"]})
        self.assertEqual(bad["error"], "INVALID_ARTIFACT", bad)
        self.assertIn("evidence_index entry by its name or its ref", bad["message"])
        missing = runtime.execute("coordinator", {**proposal("STOP", targets=[], action_id="s2"),
                                                  "evidence_refs": ["sha256:" + "0" * 64]})
        self.assertEqual(missing["error"], "INVALID_ARTIFACT", missing)          # well-formed but not stored

    def test_stop_review_once_per_budget_state(self):
        runtime = self.runtime(profile="0.39")
        review = runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s0"))
        self.assertEqual(review["status"], "STOP_REVIEW", review)
        self.assertIn("new_pool_via_QUANTIZE_CANDIDATE", review["affordable_paths"])
        self.assertIn("ADAROUND", review["message"])
        self.assertIn("STOP_REVIEW", runtime.observation()["action_guide"]["STOP"])
        runtime.budget.consume("global", {"tool_calls": 1})                  # budget spent: reviewed again
        self.assertEqual(runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s1"))["status"],
                         "STOP_REVIEW")
        self.assertEqual(runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s2"))["status"],
                         "STOPPED")

    def test_no_stop_review_when_no_path_is_affordable(self):
        runtime = self.runtime(budgets={"max_agent_steps": 40, "max_local_steps": 8, "max_walltime_seconds": 7200,
                                        "resources": {"tool_calls": 24, "backend_calls": 8, "full_evaluations": 0,
                                                      "llm_micro_usd": 3_000_000, "tool_seconds": 5400}})
        facts = runtime.observation()["run_facts"]
        self.assertFalse(any(p["affordable"] for p in facts["paths"].values()))
        self.assertEqual(facts["paths"]["another_allocation_from_an_existing_pool"]["short_of"], {"full_evaluations": 1})
        self.assertEqual(runtime.execute("coordinator", proposal("STOP", targets=[], action_id="s0"))["status"], "STOPPED")

    def test_stop_review_needs_run_facts(self):
        config = self.context.experiment_config(point="knee")
        config.pop("run_facts")
        with self.assertRaises(ContractError) as caught:
            Runtime(config, ArtifactStore(self.root / "run3"), make_tools(self.context, self.root / "run3", self.worker),
                    set(self.context.allocation_sites), model={"model_id": "test"})
        self.assertEqual(caught.exception.code, "CONFIG_INVALID")

    def test_new_quantizer_pools_are_previewed_by_the_runtime(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy",
                      {"tool_calls": 1, "tool_seconds": 300})          # no backend_calls; the root keeps time
        before = dict(runtime.budget.grants["global"]["used"])
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0"))
        auto = result["auto_preview"]
        self.assertEqual(auto["status"], "SUCCESS", auto)
        self.assertEqual(runtime.state["previews"][result["pool_id"]]["objective"], auto["preview"]["objective"])
        preview = runtime.state["artifacts"]["preview:" + runtime.state["pools"][result["pool_id"]]["quantizer_id"]]
        self.assertEqual(preview["producers"][0]["task_id"], runtime.current_task["id"])     # counts for the QP
        used = runtime.budget.grants["global"]["used"]
        self.assertEqual(used["backend_calls"] - before.get("backend_calls", 0), 1)          # charged to the root
        self.assertEqual(runtime.budget.grants[runtime.current_task["grant"]]["used"]["backend_calls"], 0)

    def test_a_preview_names_the_settings_its_pool_changed(self):
        # the default quantizer previewed before the run, with its settings: the first pool is read against it
        data = self.context.data
        entry = {"constraints": self.context.constraints("knee"), "preview_objective": 12.5, "calibration_samples": 10,
                 "unit": "per image", "source": "test"}
        (self.context.root / "default_preview.json").write_text(json.dumps({
            "model_onnx_sha256": data["model"]["onnx_sha256"], "calibration_dataset_id": self.context.dataset("calibration")["id"],
            "ranges_sha256": data["files"]["ranges.json"]["sha256"], "weight_formats": list(data["default_weight_formats"]),
            "points": {"knee": entry}}))
        runtime = self.runtime()
        self.assertNotIn("settings", runtime.observation()["run_facts"]["preview_reference"])   # defaults are listed
        principle = runtime._texts(ONE_CHANGE_PRINCIPLE)                       # 0.40: names base_pool_id
        self.assertIn("base_pool_id", principle)
        self.assertIn(principle, runtime._guide("coordinator", "TUNE_QUANTIZER"))
        self.assertIn(principle, runtime._prompt("quantization_policy"))
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 3, "tool_seconds": 900})
        first = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0"))
        changes = first["auto_preview"]["changes_vs"]
        self.assertEqual((changes["against"], changes["settings_changed"]), ("preview_reference", {}))  # the default
        self.assertNotIn("note", changes)
        two = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p1", arguments={
            "activation": {"range_method": "MINMAX", "symmetry": "SYMMETRIC", "calibration_samples": 256}}))
        changes = two["auto_preview"]["changes_vs"]
        self.assertEqual(changes["against"], first["pool_id"])                 # the best pool previewed before it
        self.assertEqual(changes["settings_changed"], {
            "activation_range_method": {"from": "BASELINE_FIXED", "to": "MINMAX"},
            "activation_symmetry": {"from": "AFFINE", "to": "SYMMETRIC"}})
        self.assertIn("2 settings changed at once", changes["note"])
        self.assertIn("cannot tell which change", changes["note"])
        one = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p2",
                                                              arguments={"weight_granularity": "PER_TENSOR"}))
        best = min((first, two), key=lambda r: r["auto_preview"]["preview"]["objective"])
        changes = one["auto_preview"]["changes_vs"]
        self.assertEqual(changes["against"], best["pool_id"])
        if best is first:
            self.assertEqual(list(changes["settings_changed"]), ["weight_granularity"])
            self.assertIn("one setting changed", changes["note"])
        else:
            self.assertEqual(len(changes["settings_changed"]), 3)
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r0")))
        shown = {p["pool_id"]: p.get("changes_vs") for p in runtime.observation()["run_facts"]["pools"]}
        self.assertEqual(shown[two["pool_id"]], {"against": first["pool_id"],
                                                 "settings": ["activation_range_method", "activation_symmetry"]})

    def test_a_pool_that_cannot_reach_the_caps_is_refused_before_anything_runs(self):
        runtime = self.runtime(profile="0.39")
        lowest = {f: sum(min(c["size_bytes"] for c in options)
                         for options in make_pool(self.context, [f, "int8"])["sites"].values()) for f in ("int4", "int6")}
        caps = runtime.state["config"]["constraints"]
        caps.update(max_size_bytes=lowest["int4"] + 0.25 * (lowest["int6"] - lowest["int4"]), max_bops=1e30)
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 3, "tool_seconds": 900})
        before = runtime.budget.remaining(runtime.current_task["grant"])
        refused = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id="q0", arguments={
            "rounding": "STOCHASTIC", "weight_formats": ["int6", "int8"]}))
        self.assertEqual(refused["error"], "NO_FEASIBLE_ALLOCATION", refused)
        self.assertIn("Nothing ran or was charged", refused["message"])
        self.assertIn("size_bytes", refused["message"])
        self.assertIn("adding a 4-bit format (int4) lowers it to size_bytes", refused["message"])
        self.assertNotIn("5-bit", refused["message"])                                # int5 alone still misses the cap
        self.assertNotIn("p4e", refused["message"])                                  # STOCHASTIC needs INT formats
        self.assertEqual(runtime.budget.remaining(runtime.current_task["grant"]), before)
        self.assertFalse(runtime.state["pools"])
        nearest = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p9", arguments={
            "weight_formats": ["int6", "int8"]}))
        self.assertIn("adding a 4-bit format (int4, p4e0, p4e1, p4e2, p4e3) lowers it", nearest["message"])   # full names
        fits = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0",
                                                               arguments={"weight_formats": ["int4", "int6", "int8"]}))
        self.assertEqual(fits["status"], "SUCCESS", fits)

    def test_a_preview_says_which_tool_keeps_a_dropped_rounding(self):
        runtime = self.runtime(profile="0.39")
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 3, "tool_seconds": 900})
        rounded = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id="q0",
                                                                  arguments={"rounding": "STOCHASTIC"}))
        runtime.state["previews"][rounded["pool_id"]]["objective"] = -1.0          # make it the best previewed pool
        plain = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0"))
        changes = plain["auto_preview"]["changes_vs"]
        self.assertEqual(changes["against"], rounded["pool_id"])
        self.assertEqual(changes["settings_changed"], {"weight_rounding": {"from": "STOCHASTIC", "to": "NEAREST"}})
        self.assertIn("one setting changed", changes["note"])
        self.assertIn("weight_rounding went from STOCHASTIC back to the default NEAREST", changes["note"])
        self.assertIn("comes from QUANTIZE_CANDIDATE", changes["note"])

    def test_a_preview_requirement_needs_no_backend_calls_with_auto_preview(self):
        runtime = self.runtime()
        result = runtime.execute("coordinator", proposal("TUNE_QUANTIZER", action_id="tq",
                                                         budget={"tool_calls": 2, "tool_seconds": 300},
                                                         arguments=delegation_args("TUNE_QUANTIZER", kind="preview")))
        self.assertEqual(result["status"], "DELEGATED", result)              # the pool tool's auto preview delivers it
        runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0"))
        done = runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r0")))
        self.assertEqual(done["completion_status"], "COMPLETED", done)
        runtime.config["auto_preview_pools"] = False                          # without it only PREVIEW_POOL can
        refused = runtime.execute("coordinator", proposal("TUNE_QUANTIZER", action_id="tq2",
                                                          budget={"tool_calls": 2, "tool_seconds": 300},
                                                          arguments=delegation_args("TUNE_QUANTIZER", kind="preview")))
        self.assertEqual(refused["error"], "BUDGET_INSUFFICIENT", refused)

    def test_a_candidate_tool_ignores_its_own_id_in_targets(self):
        runtime = self.runtime(rule=True)
        policy = RulePolicy(min_candidates=1, estimators=("BC",))
        while not any(c.get("compile_report") for c in runtime.state["candidates"].values()):
            task = runtime.current_task
            runtime.execute(task["role"], policy.propose(task["role"], runtime.observation()))
        while len(runtime.state["task_stack"]) > 1:
            runtime.execute(runtime.current_task["role"], returning(runtime, proposal("RETURN", action_id=f"r{runtime.state['steps']}")))
        cid = next(c for c, v in runtime.state["candidates"].items() if v.get("compile_report"))
        result = runtime.execute("coordinator", proposal("REQUEST_COMPILE", targets=[cid], action_id="c1",
                                                         arguments={"candidate_id": cid}))
        self.assertEqual(result["error"], "ALREADY_COMPILED", result)          # not INVALID_TARGET

    def test_a_candidate_id_in_targets_gets_a_pointed_message(self):
        runtime = self.runtime()
        result = runtime.execute("coordinator", proposal("REQUEST_COMPILE", targets=["cfg:abc"], action_id="c1",
                                                         arguments={"candidate_id": "cfg:other"}))
        self.assertEqual(result["error"], "INVALID_TARGET")
        self.assertIn("cfg:abc is a candidate id: it belongs in arguments", result["message"])

    def test_objective_shows_the_unquantized_reference_when_known(self):
        self.assertNotIn("reference_quality", self.context.experiment_config(point="knee"))
        path = self.context.root / "fp32_validation.json"
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        reference = {"dataset_id": self.context.dataset("validation")["id"], "n": 1000,
                     "metrics": {"top1": 0.733, "top5": 0.89, "loss": 1.175}, "standard_errors": {"top1": 0.014},
                     "model_onnx_sha256": self.context.data["model"]["onnx_sha256"], "backend": "test"}
        path.write_text(json.dumps(reference))
        runtime = self.runtime()
        shown = runtime.observation()["objective"]["reference"]
        self.assertEqual((shown["model"], shown["metrics"]["top1"]), ("FP32 (unquantized)", 0.733))
        self.assertIn("not a target", shown["note"])
        path.write_text(json.dumps({**reference, "dataset_id": "other"}))
        with self.assertRaises(ContractError):
            self.context.experiment_config(point="knee")

    def test_the_run_starts_with_a_runtime_diagnosis(self):
        runtime = self.runtime()
        self.assertTrue(runtime.config["auto_diagnose_before_quantizer"])
        runtime._diagnose_at_start()
        runtime._diagnose_at_start()                                            # once per run
        done = [e for e in runtime.state["events"] if e.get("status") == "RUNTIME_DIAGNOSIS"]
        self.assertEqual([e["result"]["status"] for e in done], ["SUCCESS"])
        self.assertEqual([e["action"] for e in runtime.state["evidence_index"].values()], ["DIAGNOSE_RISK"])
        self.assertEqual(runtime.budget.grants["global"]["used"]["tool_calls"], 1)
        self.assertEqual(runtime.state["steps"], 0)                             # not an agent step

    def test_rule_policy_keeps_the_pool_with_the_lowest_preview(self):
        runtime = self.runtime(rule=True)
        policy = RulePolicy(estimators=("SQNR",), min_candidates=1,
                            preview_quantizers=[{"rounding": "NEAREST"}, {"rounding": "STOCHASTIC"}])
        report = runtime.run(policy)
        self.assertEqual(report["status"], "STOPPED", report)
        objective = {pid: p["objective"] for pid, p in runtime.state["previews"].items()}
        self.assertEqual(len(objective), 2)                                     # both pools, previewed by the Runtime
        self.assertEqual(policy.chosen_pool, min(objective, key=objective.get))
        incumbent = runtime.state["candidates"][runtime.state["incumbent"]]
        self.assertEqual(incumbent["quantizer_id"], runtime.state["pools"][policy.chosen_pool]["quantizer_id"])

    def test_single_agent_rule_policy_goes_on_with_the_previewed_pool(self):
        config = cnn_tools.rule_config(self.context.experiment_config(point="knee", variant="SINGLE_AGENT"))
        store = ArtifactStore(self.root / "single")
        store.write("context_ref.json", {"context_dir": str(self.context.root),
                                         "context_sha256": sha(self.context.root / "context.json")})
        runtime = Runtime(config, store, make_tools(self.context, store.root, self.worker),
                          set(self.context.allocation_sites), model={"model_id": "test"})
        policy = RulePolicy(estimators=("SQNR",), min_candidates=1,
                            preview_quantizers=[{"rounding": "NEAREST"}, {"rounding": "STOCHASTIC"}])
        report = runtime.run(policy)
        self.assertEqual(report["status"], "STOPPED", report)
        self.assertIsNotNone(runtime.state["incumbent"])
        incumbent = runtime.state["candidates"][runtime.state["incumbent"]]
        self.assertEqual(incumbent["quantizer_id"], runtime.state["pools"][policy.chosen_pool]["quantizer_id"])

    def test_a_wider_pool_of_the_same_quantizer_gets_its_own_preview_table(self):
        config = self.context.experiment_config(point="knee", variant="SINGLE_AGENT")
        store = ArtifactStore(self.root / "wider")
        store.write("context_ref.json", {"context_dir": str(self.context.root),
                                         "context_sha256": sha(self.context.root / "context.json")})
        runtime = Runtime(config, store, make_tools(self.context, store.root, self.worker),
                          set(self.context.allocation_sites), model={"model_id": "test"})
        first = runtime.execute("coordinator", proposal("PROPOSE_CANDIDATE", action_id="p1",
                                                        arguments={"weight_formats": ["int4", "int8"]}))
        self.assertEqual(first["auto_preview"]["status"], "SUCCESS", first)
        wider = runtime.execute("coordinator", proposal("PROPOSE_CANDIDATE", action_id="p2",
                                                        arguments={"weight_formats": ["int4", "int8"],
                                                                   "activation_formats": ["int6", "int8"]}))
        self.assertEqual(wider["auto_preview"]["status"], "SUCCESS", wider)       # not MISSING_COST
        self.assertIn(wider["pool_id"], runtime.state["previews"])

    def test_magnitude_stats_and_the_posit_note(self):
        np = __import__("numpy")
        from agentic_mpq import mpq_worker
        x = np.concatenate([np.zeros(5000), np.random.default_rng(0).normal(0, 1, 100_000)])
        x[:3] = [80.0, -60.0, 70.0]
        stats = mpq_worker.magnitude_stats(np.abs(x), 80.0)
        self.assertAlmostEqual(stats["nonzero_abs_median"], 0.674, delta=0.02)        # zeros left out
        self.assertAlmostEqual(stats["nonzero_abs_p999"], 3.29, delta=0.15)
        self.assertGreater(stats["absmax_over_p999"], 20)
        self.assertIsNone(mpq_worker.magnitude_stats(np.zeros(10), 0.0)["absmax_over_p999"])
        config = self.context.experiment_config(point="knee")
        self.assertIn("posit_vs_int", config["number_formats"])
        self.assertEqual(config["auto_diagnose_arguments"], {"activation_samples": 256})
        summary = cnn_tools.diagnosis_summary({"a": {"input_activation": {"absmax_over_p999": 9.0}},
                                               "b": {"input_activation": {"absmax_over_p999": 2.0}}})
        self.assertEqual(summary["most_stretched_input_ranges"][0][0], "a")
        from agentic_mpq.runtime import ROLE_PROMPTS
        self.assertIn("activation format family", ROLE_PROMPTS["quantization_policy"])

    def test_kl_ranges_are_not_pulled_to_zero_by_the_relu_spike(self):
        np = __import__("numpy")
        from agentic_mpq import mpq_worker
        rng = np.random.default_rng(0)
        x = np.where(rng.random(400_000) < 0.7, 0.0, rng.lognormal(-1.5, 1.0, 400_000))
        edges = np.linspace(0, x.max(), 2049)
        hist = np.histogram(x, edges)[0]
        threshold = mpq_worker._kl_threshold(hist, edges)
        self.assertGreater(threshold, 2 * edges[128])         # not the smallest candidate threshold (absmax / 16)
        self.assertLess(np.mean(x > threshold), 1e-3)
        self.assertGreater(hist[0], hist[1])                  # the caller's histogram is left as it was

    def test_quantizer_prompts_state_mechanisms_only(self):
        from agentic_mpq.runtime import ROLE_PROMPTS, VARIANT_PROMPTS
        for prompt in [ROLE_PROMPTS["coordinator"]] + [v["coordinator"] for v in VARIANT_PROMPTS.values()]:
            self.assertIn("The quantizer is a decision you can revisit", prompt)
        self.assertIn("ADAROUND fits each layer's rounding", ROLE_PROMPTS["quantization_policy"])
        self.assertIn("ADAROUND fits each layer's rounding", VARIANT_PROMPTS["SINGLE_AGENT"]["coordinator"])

    def test_return_example_is_what_the_checks_support(self):
        runtime = self.runtime()
        self.assertIsNone(runtime.return_example(runtime.current_task))          # the root task never RETURNs
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        self.assertEqual(runtime.observation()["return_example"]["arguments"]["completion_status"], "BLOCKED")
        self.assertEqual(runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE"))["status"], "SUCCESS")
        example = runtime.observation()["return_example"]["arguments"]
        self.assertEqual(example["completion_status"], "COMPLETED")
        self.assertEqual(example["output_refs"], [{"kind": "pool", "id": runtime.state["active_pool"]}])
        result = runtime.execute("quantization_policy", proposal("RETURN", arguments=example, targets=[],
                                                                 action_id="r1"))
        self.assertEqual((result["status"], result["completion_status"]), ("RETURNED", "COMPLETED"), result)
        self.assertNotIn("return_example", runtime.observation())

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_real_search_must_match_registered_pool_and_table(self):
        def tampered(result):
            result["problem"]["sites"][1]["candidates"][0]["cost"] += 1
            return result

        def unnamed(result):
            return {k: v for k, v in result.items() if k not in ("pool_id", "cost_table_id")}
        for change in (tampered, unnamed):
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            self.root = Path(temp.name)
            good = make_tools(self.context, self.root / "run", self.worker)
            tools = dict(good, SOLVE_MILP=Tool(lambda p, s, g=good["SOLVE_MILP"], c=change: c(g.function(p, s)),
                                               {"tool_calls": 1, "backend_calls": 1}, "REAL",
                                               good["SOLVE_MILP"].argument_keys))
            runtime = self.runtime(tools=tools)
            table_id = self.with_pool_and_bc(runtime)
            runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
            self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 1, "backend_calls": 1})
            result = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": table_id}))
            self.assertEqual(result["error"], "TOOL_RESULT_INVALID", result)
            self.assertEqual(runtime.state["candidates"], {})

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_rule_policy_end_to_end(self):
        runtime = self.runtime(rule=True)
        report = runtime.run(RulePolicy())
        self.assertEqual(report["status"], "STOPPED", report)
        state = runtime.state
        self.assertEqual(sorted(t["method"] for t in state["cost_tables"].values()), ["BC", "SQNR"])
        self.assertEqual(len(state["candidates"]), 2)          # BC = SQNR optimum, plus the next-best alternative
        found = {cid: [f["method"] for f in c["found_by"]] for cid, c in state["candidates"].items()}
        self.assertIn(["BC", "SQNR"], [sorted(v) for v in found.values()])   # one optimum found by both
        best = state["candidates"][state["incumbent"]]
        self.assertEqual(best["allocation"], {"site:main:w0": "int8", "site:main:w1": "int6", "site:main:w2": "int6"})
        self.assertAlmostEqual(best["quality"]["value"], 0.696)
        self.assertTrue(all(validate_allocation(c["problem"], c["allocation"])["valid"] for c in state["candidates"].values()))
        rejected = [e for e in state["events"] if e.get("status") == "REJECTED"]
        self.assertEqual(rejected, [])
        self.assertEqual(self.worker.calls.count("evaluate"), 2)
        self.assertTrue(any(k.startswith("diagnose_risk:") for k in state["evidence"]))
        with self.assertRaises(ContractError):            # a stopped run takes no further action
            runtime.execute("coordinator", proposal("REQUEST_COMPILE", arguments={"candidate_id": state["incumbent"]},
                                                    action_id="again"))

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_already_compiled_and_held_out_test_once(self):
        runtime = self.runtime(rule=True)
        policy = RulePolicy(min_candidates=1, estimators=("BC",))
        while runtime.state["status"] == "ACTIVE" and not any(c.get("compile_report") for c in runtime.state["candidates"].values()):
            task = runtime.current_task
            p = policy.propose(task["role"], runtime.observation())
            runtime.execute(task["role"], p)
        cid = next(iter(runtime.state["candidates"]))
        result = runtime.execute("coordinator", proposal("REQUEST_COMPILE", arguments={"candidate_id": cid}, action_id="x"))
        self.assertEqual(result["error"], "ALREADY_COMPILED")
        with self.assertRaises(ContractError):
            evaluate_test(self.context, runtime.store.root, self.worker)        # run still ACTIVE
        report = runtime.run(policy)
        self.assertEqual(report["status"], "STOPPED")
        test = evaluate_test(self.context, runtime.store.root, self.worker)
        self.assertEqual(test["n"], 10)
        self.assertIn("FP32", test["baseline_reference_test"])
        with self.assertRaises(ContractError):
            evaluate_test(self.context, runtime.store.root, self.worker)        # once only


    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_a_preview_registers_its_allocation_as_a_candidate(self):
        # 0.42 (cnn_pilot_041: every run stopped on backend_calls, two per pool): the auto preview's MILP allocation
        # is the pool's candidate, so a new pool reaches compile and validation for one backend call
        runtime = self.runtime()
        self.assertTrue(runtime.config["preview_candidates"])
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy",
                      {"tool_calls": 1, "tool_seconds": 300})          # the root keeps time for the preview
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0"))
        auto = result["auto_preview"]
        cid = auto["candidate_id"]
        self.assertTrue(auto["new_candidate"])
        candidate = runtime.state["candidates"][cid]
        self.assertEqual((candidate["pool_id"], candidate["found_by"][0]["via"], candidate["found_by"][0]["method"]),
                         (result["pool_id"], "PREVIEW_POOL", "SQNR"))
        self.assertEqual(runtime.budget.grants["global"]["used"]["backend_calls"], 1)
        self.assertEqual(runtime.state["artifacts"]["candidate:" + cid]["producers"][0]["role"], "quantization_policy")
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        compiled = runtime.execute("coordinator", proposal("REQUEST_COMPILE", arguments={"candidate_id": cid},
                                                           action_id="c1"))
        self.assertEqual(compiled["status"], "SUCCESS", compiled)
        # SOLVE_MILP on the same table finds the same candidate
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 1, "backend_calls": 1})
        solved = runtime.execute("search", proposal("SOLVE_MILP", action_id="s1",
                                                    arguments={"cost_table_id": auto["table_id"]}))
        self.assertEqual((solved["candidate_id"], solved["new_candidate"]), (cid, False))
        runtime.execute("search", returning(runtime, proposal("RETURN", action_id="r2")))
        path = runtime.run_facts()["paths"]["new_pool_via_PROPOSE_CANDIDATE"]
        self.assertEqual(path["needs"]["backend_calls"], 1)                      # the auto preview only
        self.assertIn("registers its MILP allocation as a candidate", runtime._prompt("coordinator"))
        self.assertIn("whose candidate_id", runtime._prompt("quantization_policy"))
        self.assertIn("registered as a candidate", runtime.tools["PREVIEW_POOL"].description)
        # 0.41 and a rule policy's run: no preview candidate, the old texts
        for name, config, profile in (
                ("old", self.context.experiment_config(point="knee", prompt_profile="0.41"), "0.41"),
                ("rule", cnn_tools.rule_config(self.context.experiment_config(point="knee")), None)):
            runtime = Runtime(config, ArtifactStore(self.root / name),
                              make_tools(self.context, self.root / name, self.worker, prompt_profile=profile),
                              set(self.context.allocation_sites), model={"model_id": "test"})
            self.assertNotIn("preview_candidates", runtime.config)
            self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1, "tool_seconds": 300})
            result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="p0"))
            self.assertEqual(result["auto_preview"]["status"], "SUCCESS")
            self.assertNotIn("candidate_id", result["auto_preview"])
            self.assertEqual(runtime.state["candidates"], {})
            self.assertNotIn("registers its MILP allocation", runtime._prompt("coordinator"))
        self.assertNotIn("registered as a candidate", make_tools(self.context, self.root / "y", self.worker,
                                                                 prompt_profile="0.41")["PREVIEW_POOL"].description)


class QuantizerToolTests(CNNHarness):
    """Activation quantizer, rounding and OS+ through the Runtime (fake worker)."""
    ROOMY = {"max_agent_steps": 80, "max_local_steps": 8, "max_walltime_seconds": 7200,
             "resources": {"tool_calls": 60, "backend_calls": 30, "full_evaluations": 6, "llm_micro_usd": 3_000_000,
                           "tool_seconds": 20000}}          # many pools, each previewed by the Runtime

    def single(self, profile=None):
        """A SINGLE_AGENT runtime (one role, every action; the Runtime previews each pool from the root grant) and
        a PROPOSE_CANDIDATE call on it."""
        config = self.context.experiment_config(point="knee", variant="SINGLE_AGENT", budgets=self.ROOMY,
                                                prompt_profile=profile)
        store = ArtifactStore(self.root / f"single{profile or ''}")
        store.write("context_ref.json", {"context_dir": str(self.context.root),
                                         "context_sha256": sha(self.context.root / "context.json")})
        runtime = Runtime(config, store, make_tools(self.context, store.root, self.worker, gpu_worker=self.worker,
                                                    prompt_profile=profile),
                          set(self.context.allocation_sites), model={"model_id": "test"})
        calls = iter(range(1000))
        return runtime, lambda arguments=None: runtime.execute("coordinator", proposal(
            "PROPOSE_CANDIDATE", action_id=f"p{next(calls)}", arguments=arguments or {}))

    def qp(self, runtime, action, arguments=None, targets=None):
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        result = runtime.execute("quantization_policy", proposal(action, arguments=arguments, targets=targets,
                                                                 action_id=f"q:{runtime.state['steps']}"))
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id=f"r:{runtime.state['steps']}")))
        return result

    def test_empty_or_null_target_scope_ref_means_none(self):
        # live agents send "target_scope_ref": "" (or null) beside explicit targets, meaning "no scope ref"
        from agentic_mpq.backend import _basic_action
        runtime = self.runtime(profile="0.39")
        for empty, action, arguments in (("", "PROPOSE_CANDIDATE", {}),
                                         (None, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC", "seed": 3})):
            self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
            sent = {**proposal(action, arguments=arguments, action_id=f"q:{runtime.state['steps']}"),
                    "target_scope_ref": empty}
            self.assertNotIn("target_scope_ref", _basic_action(dict(sent)))
            result = runtime.execute("quantization_policy", sent)
            self.assertEqual(result["status"], "SUCCESS", result)
            runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id=f"r:{runtime.state['steps']}")))
        bad = {**proposal("PROPOSE_CANDIDATE"), "target_scope_ref": 3}
        with self.assertRaises(Exception):
            _basic_action(bad)

    def test_activation_settings_are_checked_before_any_cost(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        bad = [{"range_method": "BASELINE_FIXED", "calibration_samples": 256},
               {"range_method": "PERCENTILE", "percentile": 90, "calibration_samples": 256},
               {"range_method": "MSE", "calibration_samples": 100},
               {"range_method": "MINMAX", "percentile": 99.9},
               {"symmetry": "PER_CHANNEL"}]
        for k, activation in enumerate(bad):
            result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={"activation": activation},
                                                                     action_id=f"bad{k}"))
            self.assertEqual(result["error"], "SCHEMA_INVALID", (activation, result))
        self.assertEqual(runtime.budget.grants["global"]["used"]["tool_calls"], 0)
        self.assertEqual(self.worker.calls, [])

    def test_one_pool_tool_changes_only_the_given_settings_of_a_base_pool(self):
        # 0.40 (51kxiz): an ADAROUND pool, then MINMAX ranges from it keep ADAROUND (PROPOSE_CANDIDATE was nearest-only)
        runtime, propose = self.single()
        self.assertNotIn("QUANTIZE_CANDIDATE", runtime.tools)
        self.assertIn("base_pool_id", runtime.tools["PROPOSE_CANDIDATE"].argument_keys)
        self.assertIn("base_pool_id", runtime._prompt("quantization_policy"))
        self.assertNotIn("QUANTIZE_CANDIDATE", runtime._prompt("quantization_policy"))
        self.assertEqual(propose()["status"], "SUCCESS")
        ada = propose({"rounding": "ADAROUND", "calibration_samples": 512})
        self.assertEqual(ada["status"], "SUCCESS", ada)
        base = ada["pool_id"]
        before = len(self.worker.payloads)
        derived = propose({"base_pool_id": base, "activation": {"range_method": "MINMAX"}})
        self.assertEqual(derived["status"], "SUCCESS", derived)
        pool = runtime.state["pools"][derived["pool_id"]]
        self.assertEqual(pool["quantizer"]["weight"]["rounding"], "ADAROUND")
        self.assertEqual(pool["quantizer"]["weight"]["rounding_config"]["calibration_samples"], 512)
        self.assertEqual(pool["quantizer"]["activation"]["range_method"], "MINMAX")
        self.assertEqual(derived["derived_from"], base)
        self.assertEqual(derived["changed"], {"activation.range_method": {"from": "BASELINE_FIXED", "to": "MINMAX"},
                                              "activation.calibration_samples": {"from": None, "to": 1024}})
        self.assertEqual(derived["reused"], [])
        self.assertIn("INT8 input range", derived["recomputed"]["rounded_weights"])
        ops = [op for op, _ in self.worker.payloads[before:]]
        self.assertLess(ops.index("calibrate_ranges"), ops.index("adaround"))      # AdaRound on the new ranges
        adaround = next(p for op, p in self.worker.payloads[before:] if op == "adaround")
        self.assertEqual(adaround["ranges_path"], pool["quantizer"]["activation"]["ranges"]["path"])
        changes = derived["auto_preview"]["changes_vs"]
        self.assertEqual((changes["against"], changes["against_is"]), (base, "base_pool_id"))
        self.assertEqual(list(changes["settings_changed"]), ["activation_range_method"])
        self.assertIn("one setting changed", changes["note"])
        self.assertNotIn("comes from", changes["note"])                             # no tool split to explain
        facts = {p["pool_id"]: p for p in runtime.run_facts()["pools"]}
        self.assertEqual(facts[derived["pool_id"]]["base_pool_id"], base)
        # the same settings without a base build the same quantizer (but compute everything)
        direct = propose({"rounding": "ADAROUND", "calibration_samples": 512,
                                                        "activation": {"range_method": "MINMAX"}})
        other = runtime.state["pools"][direct["pool_id"]]["quantizer"]
        strip = lambda q: {**q, "weight": {k: v for k, v in q["weight"].items() if k != "rounded_weights"},
                           "activation": {k: v for k, v in q["activation"].items() if k != "ranges"}}
        self.assertEqual(strip(other), strip(pool["quantizer"]))
        self.assertNotIn("derived_from", direct)
        # re-registering the base (no change) reuses everything and keeps what the base changed when it was built
        first = runtime.state["previews"][base]["changes_vs"]
        self.assertEqual(list(first["settings_changed"]), ["weight_rounding"])
        runtime.state["previews"][derived["pool_id"]]["objective"] = 1e-9   # now the best other pool (as in 51kxiz)
        again = propose({"base_pool_id": base})
        self.assertEqual((again["pool_id"], again["reused"]), (base, ["activation_ranges", "rounded_weights"]))
        self.assertEqual(runtime.state["previews"][base]["changes_vs"], first)
        self.assertEqual(again["auto_preview"]["changes_vs"], first)

    def test_a_base_pool_reuses_what_a_change_leaves_valid(self):
        runtime, propose = self.single()
        ada = propose({"rounding": "ADAROUND", "calibration_samples": 256,
                                                     "activation": {"range_method": "MSE", "calibration_samples": 256}})
        base = runtime.state["pools"][ada["pool_id"]]
        tool = runtime.tools["PROPOSE_CANDIDATE"]

        def hold(arguments):
            sent = proposal("PROPOSE_CANDIDATE", arguments=arguments, action_id=f"h:{len(arguments)}")
            tool.precheck(sent, runtime.state)
            return tool.seconds_fn(sent)
        self.assertEqual(hold({"rounding": "ADAROUND"}), 420)                          # no base: int4 + int6
        self.assertEqual(hold({"base_pool_id": ada["pool_id"], "activation_formats": ["int6", "int8"]}), 5)
        self.assertEqual(hold({"base_pool_id": ada["pool_id"], "activation": {"symmetry": "SYMMETRIC"}}), 420)
        self.assertEqual(hold({"base_pool_id": ada["pool_id"], "rounding": "NEAREST"}), 5)
        before = len(self.worker.payloads)
        same = propose({"base_pool_id": ada["pool_id"]})
        self.assertEqual((same["pool_id"], same["changed"], same["reused"]),
                         (ada["pool_id"], {}, ["activation_ranges", "rounded_weights"]))
        self.assertIn("already_registered", same)
        wider = propose({"base_pool_id": ada["pool_id"],
                                                       "activation_formats": ["int6", "int8"]})
        self.assertEqual(wider["changed"], {"activation_formats": {"from": ["int8"], "to": ["int6", "int8"]}})
        self.assertEqual(wider["recomputed"], {})
        self.assertEqual(runtime.state["pools"][wider["pool_id"]]["quantizer"], base["quantizer"])   # same quantizer
        self.assertEqual(wider["auto_preview"]["status"], "SUCCESS", wider)          # a table covering the new pool
        self.assertFalse({"calibrate_ranges", "adaround", "export_graph"} & {op for op, _ in self.worker.payloads[before:]})
        nearest = propose({"base_pool_id": ada["pool_id"], "rounding": "NEAREST"})
        self.assertEqual(nearest["changed"], {"rounding": {"from": "ADAROUND", "to": "NEAREST"},
                                              "seed": {"from": 0, "to": None},
                                              "calibration_samples": {"from": 256, "to": None}})
        quantizer = runtime.state["pools"][nearest["pool_id"]]["quantizer"]
        self.assertEqual((quantizer["weight"]["rounding"], quantizer["weight"]["rounded_weights"]), ("NEAREST", None))
        self.assertEqual(quantizer["activation"], base["quantizer"]["activation"])                  # MSE ranges kept
        percentile = propose({"base_pool_id": ada["pool_id"],
                                                            "activation": {"range_method": "PERCENTILE"}})
        self.assertEqual(runtime.state["pools"][percentile["pool_id"]]["quantizer"]["activation"]["calibration_samples"],
                         256)                                                       # kept from the base
        for arguments, code in (({"base_pool_id": "pool:none"}, "NO_POOL"),
                                ({"base_pool_id": ada["pool_id"], "rounding": "NEAREST", "calibration_samples": 256},
                                 "SCHEMA_INVALID"),
                                ({"base_pool_id": ada["pool_id"], "weight_formats": ["p6e1", "int8"]}, "SCHEMA_INVALID")):
            self.assertEqual(propose(arguments)["error"], code, arguments)

    def write_timing_profile(self, model_sha=None):
        holds = {"calibration": 200, "adaround_per_format": 300, "hawq_fixed": {"10": 10, "64": 20},
                 "hawq_per_probe": {"10": 1.0, "64": 6.0}}
        predicted = {"calibration": 170, "adaround_per_format": 250, "hawq_fixed": {"10": 8, "64": 16},
                     "hawq_per_probe": {"10": 0.8, "64": 5.0}}
        (self.context.root / "timing_profile.json").write_text(json.dumps({
            "schema": "agentic-mpq-timing/1", "model_onnx_sha256": model_sha or self.context.data["model"]["onnx_sha256"],
            "holds": holds, "predicted": predicted}))

    def test_a_timing_profile_sets_the_holds_of_the_dear_calls(self):
        """check-cnn-context's timing_profile.json: calibration and AdaRound holds add up, HAWQ by images and probes;
        the texts show this model's times (without a profile every hold and text stays as measured on ResNet18)."""
        self.write_timing_profile()
        runtime, propose = self.single()
        tool = runtime.tools["PROPOSE_CANDIDATE"]

        def hold(arguments):
            sent = proposal("PROPOSE_CANDIDATE", arguments=arguments, action_id=f"t:{len(arguments)}")
            tool.precheck(sent, runtime.state)
            return tool.seconds_fn(sent)
        self.assertEqual(hold({}), 60)                                                       # fixed ranges: no calibration
        self.assertEqual(hold({"activation": {"range_method": "KL"}}), 200)
        self.assertEqual(hold({"rounding": "ADAROUND"}), 600)                                # int4 + int6
        self.assertEqual(hold({"rounding": "ADAROUND", "activation": {"range_method": "KL"}}), 800)
        ada = propose({"rounding": "ADAROUND"})
        self.assertEqual(hold({"base_pool_id": ada["pool_id"], "activation_formats": ["int6", "int8"]}), 5)
        self.assertEqual(hold({"base_pool_id": ada["pool_id"], "activation": {"range_method": "KL"}}), 800)
        self.assertEqual(tool.seconds_hint, 3 * 300 + 200)
        self.assertIn("300 s per ADAROUND format, 60 s STOCHASTIC, 200 s a calibration", tool.description)
        self.assertIn("about 8 min for int4 + int6", tool.description)                       # 2 x 250 s predicted
        hawq = runtime.tools["USE_HAWQ"]
        at = lambda n, k: hawq.seconds_fn(proposal("USE_HAWQ", arguments={"calibration_samples": n,  # noqa: E731
                                                                           "hutchinson_probes": k}))
        self.assertEqual((at(10, 50), at(64, 100), at(32, 100)), (60, 620, 318))
        self.assertEqual(hawq.seconds_hint, 20 + 200 * 6)
        self.assertIn("About 48 s (10 samples, 50 probes) to 1016 s (64 samples, 200 probes) on this model",
                      hawq.description)

    def test_a_timing_profile_of_another_model_is_refused(self):
        self.write_timing_profile(model_sha="0" * 64)
        with self.assertRaises(ContractError) as caught:
            self.context.timing_profile()
        self.assertEqual(caught.exception.code, "CONTEXT_MISMATCH")

    def test_overrides_set_the_range_method_of_a_group_of_sites(self):
        # 0.41: from an ADAROUND pool, PERCENTILE on one site only: its tensors recalibrated, the rest copied, AdaRound
        # refitted on that site alone; the preview / compile read the one ranges file
        runtime, propose = self.single()
        ada = propose({"rounding": "ADAROUND", "calibration_samples": 512})
        base = runtime.state["pools"][ada["pool_id"]]
        base_ranges = json.loads(Path(base["quantizer"]["activation"]["ranges"]["path"]).read_text())
        tool = runtime.tools["PROPOSE_CANDIDATE"]
        change = {"base_pool_id": ada["pool_id"], "activation": {"overrides": [
            {"sites": ["site:main:w2"], "range_method": "PERCENTILE", "percentile": 99.9}]}}
        sent = proposal("PROPOSE_CANDIDATE", arguments=change, action_id="plan")
        tool.precheck(sent, runtime.state)
        self.assertEqual(tool.seconds_fn(sent), 140)                      # 420 s x 1 of 3 sites
        before = len(self.worker.payloads)
        layered = propose(change)
        self.assertEqual(layered["status"], "SUCCESS", layered)
        pool = runtime.state["pools"][layered["pool_id"]]
        activation = pool["quantizer"]["activation"]
        self.assertEqual(activation["overrides"], [{"sites": ["site:main:w2"], "tensor": "both",
                                                    "range_method": "PERCENTILE", "percentile": 99.9}])
        self.assertEqual(activation["range_method"], "BASELINE_FIXED")
        ranges = json.loads(Path(activation["ranges"]["path"]).read_text())
        self.assertEqual({t: v for t, v in ranges.items() if not t.startswith("n2.")},
                         {t: v for t, v in base_ranges.items() if not t.startswith("n2.") and t in ranges})
        self.assertEqual((ranges["n2.x"], ranges["n2.y"]), ([-0.5, 0.5], [-0.5, 0.5]))
        calls = [(op, p) for op, p in self.worker.payloads[before:]]
        calibrate = next(p for op, p in calls if op == "calibrate_ranges")
        self.assertEqual(calibrate["plan"], {"n2.x": ["PERCENTILE", 99.9], "n2.y": ["PERCENTILE", 99.9]})
        adaround = next(p for op, p in calls if op == "adaround")
        self.assertEqual(adaround["nodes"], ["n2"])                       # only the site whose input range changes
        self.assertEqual(adaround["ranges_path"], activation["ranges"]["path"])
        import numpy as np
        merged = np.load(pool["quantizer"]["weight"]["rounded_weights"]["path"])
        old = np.load(base["quantizer"]["weight"]["rounded_weights"]["path"])
        self.assertEqual(sorted(merged.files), sorted(old.files))
        self.assertTrue(all(np.array_equal(merged[k], old[k]) == (not k.startswith("n2|")) for k in old.files))
        self.assertEqual(layered["recomputed"]["activation_ranges"], "2 of 6 site tensors (the rest copied from the base pool)")
        self.assertIn("refitted on the 1 of 3 sites", layered["recomputed"]["rounded_weights"])
        self.assertEqual(layered["reused"], ["activation_ranges of 4 site tensors", "rounded_weights of 2 sites"])
        self.assertEqual(layered["details"]["ranges"]["overrides"], [{"sites": 1, "tensors": 2}])
        changes = layered["auto_preview"]["changes_vs"]
        self.assertEqual(list(changes["settings_changed"]), ["activation_range_overrides"])   # one setting
        preview = next(p for op, p in self.worker.payloads[before:] if op == "sqnr")
        self.assertEqual(preview["ranges_path"], activation["ranges"]["path"])
        # an output-only override leaves every input range, so AdaRound is reused whole
        output = propose({"base_pool_id": ada["pool_id"], "activation": {"overrides": [
            {"name_prefix": "w2", "tensor": "output", "range_method": "MINMAX"}]}})
        self.assertIn("rounded_weights", output["reused"])
        self.assertEqual(runtime.state["pools"][output["pool_id"]]["quantizer"]["weight"], base["quantizer"]["weight"])
        # from the layered pool, dropping the override recomputes only w2's tensors (back to the fixed ranges)
        back = propose({"base_pool_id": layered["pool_id"], "activation": {"overrides": []}})
        self.assertEqual(back["recomputed"]["activation_ranges"], "2 of 6 site tensors (the rest copied from the base pool)")
        back_ranges = json.loads(Path(runtime.state["pools"][back["pool_id"]]["quantizer"]["activation"]["ranges"]["path"]).read_text())
        self.assertEqual(back_ranges["n2.x"], base_ranges["n2.x"])

    def test_override_arguments_are_checked(self):
        runtime, propose = self.single()
        for overrides, code in (([{"name_prefix": "layer9", "range_method": "MINMAX"}], "INVALID_TARGET"),
                                ([{"sites": ["site:main:w9"], "range_method": "MINMAX"}], "INVALID_TARGET"),
                                ([{"sites": ["site:main:w1"], "name_prefix": "w", "range_method": "MINMAX"}], "SCHEMA_INVALID"),
                                ([{"sites": ["site:main:w1"]}], "SCHEMA_INVALID"),
                                ([{"sites": ["site:main:w1"], "range_method": "MSE", "percentile": 99.9}], "SCHEMA_INVALID"),
                                ([{"sites": ["site:main:w1"], "tensor": "weights", "range_method": "MSE"}], "SCHEMA_INVALID"),
                                ([{"name_prefix": "w", "range_method": "MINMAX"}] * 5, "SCHEMA_INVALID")):
            self.assertEqual(propose({"activation": {"overrides": overrides}})["error"], code, overrides)
        ok = propose({"activation": {"overrides": [{"name_prefix": "w1", "range_method": "KL"}]}})
        self.assertEqual(ok["status"], "SUCCESS", ok)
        activation = runtime.state["pools"][ok["pool_id"]]["quantizer"]["activation"]
        self.assertEqual((activation["calibration_samples"], activation["calibration_subset"]), (1024, "wide"))
        plain = propose({"activation": {"overrides": []}})                # no overrides: the 0.40 quantizer
        self.assertNotIn("overrides", runtime.state["pools"][plain["pool_id"]]["quantizer"]["activation"])
        old = self.runtime(gpu=self.worker, profile="0.40")
        self.assertNotIn("activation_range_overrides", old.config["run_facts"]["quantizer_settings"])
        self.assertEqual(self.qp(old, "PROPOSE_CANDIDATE", {"activation": {"overrides": []}})["error"], "SCHEMA_INVALID")

    def test_a_symmetric_change_from_a_stochastic_base_keeps_its_rounding(self):
        # 0.40 bug: the symmetric baseline ranges shadowed the base pool, so reusing its rounded weights failed
        runtime, propose = self.single()
        stochastic = propose({"rounding": "STOCHASTIC", "seed": 3})
        symmetric = propose({"base_pool_id": stochastic["pool_id"], "activation": {"symmetry": "SYMMETRIC"}})
        self.assertEqual(symmetric["status"], "SUCCESS", symmetric)
        self.assertIn("rounded_weights", symmetric["reused"])
        self.assertEqual(runtime.state["pools"][symmetric["pool_id"]]["quantizer"]["weight"],
                         runtime.state["pools"][stochastic["pool_id"]]["quantizer"]["weight"])

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_without_base_pool_id_the_incumbent_pool_is_the_base(self):
        # 0.42 (cnn_pilot_041 ResNet18: an ADAROUND pool without base dropped the incumbent's wide formats)
        runtime, propose = self.single()
        self.assertIn("base_pool_id null", runtime._prompt("coordinator"))
        self.assertIn("incumbent's pool is the base", runtime.tools["PROPOSE_CANDIDATE"].description)
        first = propose({"rounding": "STOCHASTIC"})                       # no incumbent yet: the defaults
        self.assertNotIn("derived_from", first)
        wide = propose({"activation_formats": ["int6", "int8"]})
        self.assertNotIn("derived_from", wide)
        cid = wide["auto_preview"]["candidate_id"]
        for action in ("REQUEST_COMPILE", "FULL_EVAL", "ACCEPT"):
            done = runtime.execute("coordinator", proposal(action, arguments={"candidate_id": cid}, action_id=f"x{action}"))
            self.assertIn(done["status"], ("SUCCESS", "ACCEPTED"), done)
        ada = propose({"rounding": "STOCHASTIC", "seed": 1})
        self.assertEqual((ada["derived_from"], ada["base_rule"]), (wide["pool_id"], cnn_tools.INCUMBENT_BASE_NOTE))
        pool = runtime.state["pools"][ada["pool_id"]]
        self.assertEqual(sorted({c["activation_format"] for o in pool["sites"].values() for c in o}), ["int6", "int8"])
        self.assertEqual(pool["quantizer"]["weight"]["rounding"], "STOCHASTIC")
        changes = ada["auto_preview"]["changes_vs"]
        self.assertEqual((changes["against"], list(changes["settings_changed"])), (wide["pool_id"], ["weight_rounding"]))
        fresh = propose({"base_pool_id": None, "rounding": "STOCHASTIC", "seed": 1})
        self.assertNotIn("derived_from", fresh)
        acts = {c["activation_format"] for o in runtime.state["pools"][fresh["pool_id"]]["sites"].values() for c in o}
        self.assertEqual(acts, {"int8"})
        explicit = propose({"base_pool_id": first["pool_id"], "seed": 2})
        self.assertEqual(explicit["derived_from"], first["pool_id"])
        self.assertNotIn("base_rule", explicit)
        # 0.41: without base_pool_id the defaults, also after an ACCEPT; null is no pool
        old, propose = self.single(profile="0.41")
        self.assertNotIn("incumbent_base", old.config)
        self.assertNotIn("base_pool_id null", old._prompt("coordinator"))
        wide = propose({"activation_formats": ["int6", "int8"]})
        self.assertNotIn("candidate_id", wide["auto_preview"])
        cid = old.execute("coordinator", proposal("SOLVE_MILP", action_id="s",
                                                  arguments={"cost_table_id": wide["auto_preview"]["table_id"]}))["candidate_id"]
        for action in ("REQUEST_COMPILE", "FULL_EVAL", "ACCEPT"):
            old.execute("coordinator", proposal(action, arguments={"candidate_id": cid}, action_id=f"x{action}"))
        self.assertEqual(old.state["incumbent"], cid)
        self.assertNotIn("derived_from", propose({"rounding": "STOCHASTIC", "seed": 1}))
        self.assertEqual(propose({"base_pool_id": None})["error"], "NO_POOL")

    def test_profile_039_keeps_the_two_pool_tools(self):
        runtime = self.runtime(gpu=self.worker, profile="0.39")
        self.assertIn("QUANTIZE_CANDIDATE", runtime.tools)
        self.assertNotIn("base_pool_id", runtime.tools["PROPOSE_CANDIDATE"].argument_keys)
        self.assertNotIn("base_pool_id", runtime._prompt("quantization_policy"))
        manifest = json.loads((runtime.store.root / "run_manifest.json").read_text())
        self.assertEqual(manifest["prompt_version"], "agentic-mpq-roles/0.39")
        self.assertNotIn("pool_base", runtime.config)
        self.assertIn("requires_tool", runtime.config["run_facts"]["quantizer_settings"]["weight_rounding"])
        self.assertEqual(self.qp(runtime, "PROPOSE_CANDIDATE", {"rounding": "ADAROUND"})["error"], "SCHEMA_INVALID")
        from agentic_mpq.runtime import prompt_version
        self.assertEqual(prompt_version(), "agentic-mpq-roles/0.42")
        self.assertTrue(self.context.experiment_config(point="knee", prompt_profile="0.40")["pool_base"])

    def test_rule_policy_rounds_through_the_one_pool_tool(self):
        runtime = self.runtime(gpu=self.worker, rule=True)
        policy = RulePolicy(estimators=("SQNR",), min_candidates=1, rounding="ADAROUND")
        report = runtime.run(policy)
        self.assertEqual(report["status"], "STOPPED", report)
        pools = list(runtime.state["pools"].values())
        self.assertEqual([p["quantizer"]["weight"]["rounding"] for p in pools], ["ADAROUND"])

    def test_quantizer_choices_change_pool_tables_and_candidates(self):
        runtime = self.runtime(gpu=self.worker, profile="0.39")
        self.assertEqual(self.qp(runtime, "PROPOSE_CANDIDATE")["status"], "SUCCESS")
        base = runtime.state["active_pool"]
        result = self.qp(runtime, "PROPOSE_CANDIDATE", {"activation": {"symmetry": "SYMMETRIC", "range_method": "MSE",
                                                                       "calibration_samples": 256}})
        self.assertEqual(result["status"], "SUCCESS", result)
        mse = runtime.state["pools"][runtime.state["active_pool"]]
        self.assertNotEqual(mse["quantizer_id"], runtime.state["pools"][base]["quantizer_id"])
        self.assertEqual(mse["quantizer"]["activation"]["range_method"], "MSE")
        result = self.qp(runtime, "QUANTIZE_CANDIDATE", {"rounding": "ADAROUND", "calibration_samples": 512})
        self.assertEqual(result["status"], "SUCCESS", result)
        ada = runtime.state["pools"][runtime.state["active_pool"]]
        self.assertEqual(ada["quantizer"]["weight"]["rounding"], "ADAROUND")
        self.assertEqual([op for op, _ in self.worker.payloads][-2:], ["export_graph", "adaround"])
        self.assertEqual(self.worker.payloads[-1][1]["calibration_samples"], 512)
        # a table of one quantizer cannot price another pool; the same formats under two quantizers are two candidates
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 2})
        bc_ada = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10}, action_id="e1"))
        bc_base = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10, "pool_id": base},
                                                         action_id="e2"))
        self.assertEqual(self.worker.payloads[-2][1]["rounded_weights"], ada["quantizer"]["weight"]["rounded_weights"]["path"])
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="e3")))
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 3, "backend_calls": 3})
        mismatch = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": bc_base["table_id"]},
                                                      action_id="s0"))
        self.assertEqual(mismatch["error"], "QUANTIZER_MISMATCH")
        if not HAVE_SCIPY:
            return
        a = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": bc_ada["table_id"]}, action_id="s1"))
        b = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": bc_base["table_id"], "pool_id": base},
                                               action_id="s2"))
        self.assertEqual(runtime.state["candidates"][a["candidate_id"]]["allocation"],
                         runtime.state["candidates"][b["candidate_id"]]["allocation"])
        self.assertNotEqual(a["candidate_id"], b["candidate_id"])
        runtime.execute("search", returning(runtime, proposal("RETURN", action_id="s3")))
        compiled = runtime.execute("coordinator", proposal("REQUEST_COMPILE", arguments={"candidate_id": a["candidate_id"]},
                                                           action_id="c1"))
        self.assertEqual(compiled["status"], "SUCCESS", compiled)
        self.assertIn("rounded_weights", self.worker.payloads[-1][1])

    def test_adaround_needs_the_gpu_worker(self):
        runtime = self.runtime(profile="0.39")
        result = self.qp(runtime, "QUANTIZE_CANDIDATE", {"rounding": "ADAROUND"})
        self.assertEqual(result["error"], "CAPABILITY_MISSING")        # STOCHASTIC still works without the GPU
        self.assertEqual(self.qp(runtime, "QUANTIZE_CANDIDATE", {"rounding": "STOCHASTIC", "seed": 3})["status"], "SUCCESS")
        self.assertNotIn("OS_PLUS", make_tools(self.context, self.root / "x", self.worker, prompt_profile="0.39"))

    def test_os_plus_versions_the_model(self):
        runtime = self.runtime(gpu=self.worker)
        self.qp(runtime, "PROPOSE_CANDIDATE")
        old_pool = runtime.state["active_pool"]
        bad = self.qp(runtime, "OS_PLUS", targets=["site:main:w0"])
        self.assertEqual(bad["error"], "INVALID_TARGET")                                   # the first convolution
        self.assertIn("site:main:w0", bad["message"])                                       # named, with the fix
        self.assertIn("explicit targets without it", bad["message"])
        bad = self.qp(runtime, "OS_PLUS", {"weight_format": "int3"}, targets=["site:main:w1"])
        self.assertEqual(bad["error"], "SCHEMA_INVALID")
        result = self.qp(runtime, "OS_PLUS", targets=["site:main:w1", "site:main:w2"])
        self.assertEqual(result["status"], "SUCCESS", result)
        version = runtime.state["versions"]["model"]
        self.assertTrue(version.startswith("m1:"))
        self.assertIsNone(runtime.state["active_pool"])
        self.assertTrue(runtime.observation()["model_versions"][version]["fp_equivalence"]["equivalent"])
        # no pool of the new model exists yet: the subtask is asked for a diagnosis, not a cost table
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 1},
                      delegation_args("REQUEST_ESTIMATE", kind="evidence", extra={"actions": ["DIAGNOSE_RISK"]}))
        stale = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10, "pool_id": old_pool},
                                                       action_id="e1"))
        self.assertEqual(stale["error"], "STALE_ARTIFACT")
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="e2")))
        baseline = self.qp(runtime, "PROPOSE_CANDIDATE")
        self.assertEqual(baseline["error"], "UNSUPPORTED_ACTION")                          # baseline ranges: m0 only
        calibrated = self.qp(runtime, "PROPOSE_CANDIDATE", {"activation": {"range_method": "MINMAX",
                                                                           "calibration_samples": 256}})
        self.assertEqual(calibrated["status"], "SUCCESS", calibrated)
        self.assertEqual(self.worker.payloads[-1][1]["model_onnx"], runtime.state["models"][version]["onnx_path"])
        reset = self.qp(runtime, "NONE")
        self.assertEqual(reset["model_version"], "m0")
        self.assertEqual(runtime.state["versions"]["model"], "m0")

    def test_os_plus_rejections(self):
        for worker, code in ((FakeWorker(equivalent=False), "FP_EQUIVALENCE_FAILED"), (FakeWorker(improved=False),
                                                                                        "NO_IMPROVEMENT")):
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            self.root, self.worker = Path(temp.name), worker
            runtime = self.runtime(gpu=worker)
            result = self.qp(runtime, "OS_PLUS", targets=["site:main:w1"])
            self.assertEqual(result["error"], code, result)
            self.assertEqual(runtime.state["versions"]["model"], "m0")


class SolverExclusionTests(unittest.TestCase):
    def problem(self, backend):
        return {"backend": backend, "cost_unit": "u", "time_limit_seconds": 5, "max_combinations": 10,
                "constraints": {"max_size_bytes": 10, "max_bops": 10},
                "sites": [{"id": s, "candidates": [{"id": "a", "cost": 1, "size_bytes": 1, "bops": 1},
                                                   {"id": "b", "cost": 2, "size_bytes": 1, "bops": 1}]}
                          for s in ("x", "y")]}

    def check(self, backend):
        problem = self.problem(backend)
        self.assertEqual(solve_allocation(problem)["allocation"], {"x": "a", "y": "a"})
        problem["exclude_allocations"] = [{"x": "a", "y": "a"}]
        second = solve_allocation(problem)
        self.assertEqual(second["objective"], 3)
        self.assertFalse(validate_allocation(problem, {"x": "a", "y": "a"})["valid"])
        problem["exclude_allocations"] = [{"x": "a"}]
        with self.assertRaises(ValueError):
            solve_allocation(problem)

    def test_exhaustive_exclusion(self):
        self.check("EXHAUSTIVE_REFERENCE")

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_milp_exclusion(self):
        self.check("MILP_HIGHS")


class WorkerProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "mixed").mkdir()
        (self.root / "mixed/run_cnn_baselines.py").write_text("")
        self.script = self.root / "worker.py"
        self.script.write_text(textwrap.dedent("""
            import json, sys, time
            request = json.load(open(sys.argv[1]))
            if request["op"] == "sleep":
                time.sleep(30)
            status = "SUCCESS" if request["op"] == "ok" else "FAILED"
            json.dump({"status": status, "echo": request["value"], "error": "Boom", "message": "bad input"},
                      open(sys.argv[2], "w"))
        """))

    def test_success_failure_timeout_and_no_rerun(self):
        worker = Worker(sys.executable, self.root / "mixed", context_dir=self.root)
        with patch.object(cnn_tools, "WORKER", self.script):
            self.assertEqual(worker.call("ok", self.root / "a", {"value": 3}, 10)["echo"], 3)
            with self.assertRaises(FileExistsError):
                worker.call("ok", self.root / "a", {"value": 3}, 10)
            with self.assertRaises(ContractError) as failed:
                worker.call("fail", self.root / "b", {"value": 1}, 10)
            self.assertEqual(failed.exception.code, "TOOL_FAILED")
            self.assertIn("bad input", str(failed.exception))
            with self.assertRaises(ContractError) as slow:
                worker.call("sleep", self.root / "c", {"value": 1}, 0.5)
            self.assertEqual(slow.exception.code, "TOOL_TIMEOUT")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
class SearchToolTests(CNNHarness):
    def searching(self, budget=None):
        runtime = self.runtime()
        self.with_pool_and_bc(runtime)
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        self.delegate(runtime, "RUN_SEARCH", "search", budget or {"tool_calls": 8, "backend_calls": 8})
        return runtime, next(iter(runtime.state["cost_tables"]))

    def test_heuristic_backends_register_checked_candidates(self):
        runtime, table = self.searching()
        milp = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": table}, action_id="m"))
        for backend, extra in (("LP_RELAXATION_REPAIR", {}), ("PARETO_BEAM", {"beam_width": 8})):
            result = runtime.execute("search", proposal("RUN_SEARCH_BACKEND", action_id=backend, arguments={
                "cost_table_id": table, "backend": backend, **extra}))
            self.assertEqual(result["status"], "FEASIBLE", result)
            self.assertEqual(result["candidate_id"], milp["candidate_id"])          # the toy optimum is easy
        found = runtime.state["candidates"][milp["candidate_id"]]["found_by"]
        self.assertEqual([f["backend"] for f in found], ["MILP_HIGHS", "LP_RELAXATION_REPAIR", "PARETO_BEAM"])
        bad = runtime.execute("search", proposal("RUN_SEARCH_BACKEND", action_id="bad", arguments={
            "cost_table_id": table, "backend": "LP_RELAXATION_REPAIR", "beam_width": 8}))
        self.assertEqual(bad["error"], "SCHEMA_INVALID")

    def test_validation_shortlist_is_diverse_and_charged_per_solve(self):
        runtime, table = self.searching()
        used = runtime.budget.grants["global"]["used"]["backend_calls"]
        result = runtime.execute("search", proposal("PROPOSE_VALIDATION_CANDIDATES", arguments={
            "cost_table_id": table, "k": 3}))
        self.assertEqual(result["status"], "SUCCESS", result)
        ids = [c["candidate_id"] for c in result["candidates"]]
        self.assertEqual(len(set(ids)), 3)
        objectives = [c["objective"] for c in result["candidates"]]
        self.assertEqual(objectives, sorted(objectives))
        self.assertEqual(runtime.budget.grants["global"]["used"]["backend_calls"] - used, 3)
        # (int6, int6), (int8, int4), (int6, int4) found: nothing feasible differs from all three in both free sites
        none = runtime.execute("search", proposal("PROPOSE_VALIDATION_CANDIDATES", action_id="none", arguments={
            "cost_table_id": table, "k": 2, "min_changed_sites": 2, "exclude_candidate_ids": ids}))
        self.assertEqual(none["error"], "NO_FEASIBLE_ALLOCATION")
        wide = runtime.execute("search", proposal("PROPOSE_VALIDATION_CANDIDATES", action_id="wide", arguments={
            "cost_table_id": table, "k": 2, "min_changed_sites": 2}))
        allocations = [runtime.state["candidates"][c["candidate_id"]]["allocation"] for c in wide["candidates"]]
        self.assertEqual(sum(allocations[0][s] != allocations[1][s] for s in allocations[0]), 2)

    def test_local_scope_keeps_the_other_sites(self):
        runtime, table = self.searching()
        base = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": table}, action_id="m"))
        allocation = runtime.state["candidates"][base["candidate_id"]]["allocation"]
        scope = runtime.execute("search", proposal("SELECT_SEARCH_SCOPE", targets=["site:main:w2"], arguments={
            "from_candidate_id": base["candidate_id"]}))
        self.assertEqual(scope["status"], "SUCCESS", scope)
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        self.assertEqual([c["id"] for c in pool["sites"]["site:main:w1"]], [allocation["site:main:w1"]])
        self.assertEqual(len(pool["sites"]["site:main:w2"]), 3)
        local = runtime.execute("search", proposal("SOLVE_MILP", action_id="local", arguments={
            "cost_table_id": table, "exclude_candidate_ids": [base["candidate_id"]]}))
        self.assertEqual(local["status"], "OPTIMAL", local)
        self.assertEqual(runtime.state["candidates"][local["candidate_id"]]["allocation"]["site:main:w1"],
                         allocation["site:main:w1"])


class EvaluationToolTests(CNNHarness):
    def with_sqnr(self, runtime):
        self.with_pool_and_bc(runtime)
        result = runtime.execute("evaluation", proposal("USE_SQNR", arguments={"calibration_samples": 10}, action_id="sq"))
        self.assertEqual(result["status"], "SUCCESS", result)
        return result["table_id"]

    def test_calibration_subsets(self):
        runtime = self.runtime()
        self.with_pool_and_bc(runtime)
        bad = runtime.execute("evaluation", proposal("USE_SQNR", arguments={"calibration_samples": 10,
                                                                            "calibration_subset": "wide"}, action_id="b"))
        self.assertEqual(bad["error"], "SCHEMA_INVALID")
        ok = runtime.execute("evaluation", proposal("USE_SQNR", arguments={"calibration_samples": 128,
                                                                           "calibration_subset": "wide"}, action_id="w"))
        self.assertEqual(ok["status"], "SUCCESS", ok)
        self.assertEqual(self.worker.payloads[-1][1]["calibration_subset"], "wide")
        self.assertEqual(runtime.state["cost_tables"][ok["table_id"]]["calibration"]["subset"], "wide")

    def test_pairwise_terms_reach_the_milp(self):
        runtime = self.runtime(budgets={"max_agent_steps": 40, "max_local_steps": 12, "max_walltime_seconds": 600,
                                        "resources": {"tool_calls": 24, "backend_calls": 8, "full_evaluations": 2}})
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE"))
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        self.delegate(runtime, "REQUEST_PAIRWISE", "evaluation", {"tool_calls": 3})
        self.assertEqual(runtime.current_task["delegated_action"], "REQUEST_PAIRWISE")
        base = runtime.execute("evaluation", proposal("USE_SQNR", arguments={"calibration_samples": 10}, action_id="sq"))
        bc = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10}, action_id="bc"))
        bad = runtime.execute("evaluation", proposal("ESTIMATE_PAIR", action_id="p0", arguments={
            "base_table_id": bc["table_id"], "pairs": [["site:main:w1", "site:main:w2"]]}))
        self.assertEqual(bad["error"], "NO_COST_TABLE")                           # SQNR tables only
        pair = runtime.execute("evaluation", proposal("ESTIMATE_PAIR", action_id="p1", arguments={
            "base_table_id": base["table_id"], "pairs": [["site:main:w2", "site:main:w1"]]}))
        self.assertEqual(pair["status"], "SUCCESS", pair)
        table = runtime.state["cost_tables"][pair["table_id"]]
        self.assertEqual(table["interactions"][0]["sites"], ["site:main:w1", "site:main:w2"])
        self.assertEqual(table["interactions"][0]["terms"]["int4|int4"], 0.5)
        self.assertEqual(table["costs"], runtime.state["cost_tables"][base["table_id"]]["costs"])
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 4, "backend_calls": 3})
        scoped = runtime.execute("search", proposal("SELECT_INTERACTION_SCOPE", action_id="s0", arguments={
            "cost_table_id": pair["table_id"], "keep_pairs": []}))
        self.assertEqual(scoped["status"], "SUCCESS", scoped)
        self.assertNotIn("interactions", runtime.state["cost_tables"][scoped["table_id"]])
        lp = runtime.execute("search", proposal("RUN_SEARCH_BACKEND", action_id="s1", arguments={
            "cost_table_id": pair["table_id"], "backend": "LP_RELAXATION_REPAIR"}))
        self.assertEqual(lp["error"], "SCHEMA_INVALID")
        if not HAVE_SCIPY:
            return
        solved = runtime.execute("search", proposal("SOLVE_MILP", action_id="s2", arguments={"cost_table_id": pair["table_id"]}))
        self.assertEqual(solved["status"], "OPTIMAL", solved)
        problem = runtime.store.get(solved["problem_ref"])     # (the candidate keeps the problem that found it first)
        self.assertEqual(problem["interactions"][0]["sites"], ["site:main:w1", "site:main:w2"])

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_conditional_tables_blocks_and_activation_profile(self):
        runtime = self.runtime()
        self.with_pool_and_bc(runtime)
        diag = runtime.execute("evaluation", proposal("DIAGNOSE_RISK", arguments={"activation_samples": 256}, action_id="d"))
        self.assertEqual(diag["status"], "SUCCESS", diag)
        self.assertEqual(diag["sites"]["site:main:w1"]["input_activation"], {"zero_fraction": 0.5})
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 2, "backend_calls": 2})
        table = next(iter(runtime.state["cost_tables"]))
        first = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": table}, action_id="m"))
        runtime.execute("search", returning(runtime, proposal("RETURN", action_id="r3")))
        self.delegate(runtime, "REQUEST_REFRESH", "evaluation", {"tool_calls": 3})
        refreshed = runtime.execute("evaluation", proposal("REFRESH_SENSITIVITY", action_id="f", arguments={
            "background_candidate_id": first["candidate_id"], "calibration_samples": 10}))
        self.assertEqual(refreshed["status"], "SUCCESS", refreshed)
        conditional = runtime.state["cost_tables"][refreshed["table_id"]]
        background = runtime.state["candidates"][first["candidate_id"]]["allocation"]
        expected = {s: {f: 2.0 * SQNR[n][f] + (background[s] == "int4") for f in conditional["costs"][s]}
                    for s, n in (("site:main:w0", "n0"), ("site:main:w1", "n1"), ("site:main:w2", "n2"))}
        self.assertEqual(conditional["costs"], expected)
        self.assertEqual(self.worker.payloads[-1][1]["background"], {"n0": "int8", **{
            n: background[s] for s, n in (("site:main:w1", "n1"), ("site:main:w2", "n2"))}})
        self.assertEqual(conditional["background_candidate_id"], first["candidate_id"])
        cond = runtime.execute("evaluation", proposal("CONDITIONAL_EVAL", targets=["site:main:w2"], action_id="c", arguments={
            "background_candidate_id": first["candidate_id"], "calibration_samples": 10}))
        self.assertEqual(set(cond["costs"]), {"site:main:w2"})
        block = runtime.execute("evaluation", proposal("ESTIMATE_BLOCK", action_id="b", arguments={
            "block_ids": ["block:res"], "calibration_samples": 10}))
        self.assertEqual(block["status"], "SUCCESS", block)
        self.assertEqual(self.worker.payloads[-1][1]["blocks"], [{"id": "block:res", "nodes": ["n1", "n2"], "output": "sum"}])
        self.assertTrue(any(k.startswith("estimate_block:") for k in runtime.state["evidence"]))


class ActivationChoiceTests(CNNHarness):
    def test_weight_by_activation_candidates(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        bad = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", action_id="bad",
                                                              arguments={"activation_formats": ["int5"]}))
        self.assertEqual(bad["error"], "SCHEMA_INVALID")
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={
            "weight_formats": ["int4", "int8"], "activation_formats": ["int6", "int8"]}))
        self.assertEqual(result["status"], "SUCCESS", result)
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        w2 = {c["id"]: c for c in pool["sites"]["site:main:w2"]}
        self.assertEqual(sorted(w2), ["int4", "int4+int6", "int8", "int8+int6"])
        self.assertEqual(w2["int4+int6"]["bops"], 2e6 * 4 * 6)
        self.assertEqual([c["id"] for c in pool["sites"]["site:main:w0"]], ["int8"])      # fixed site
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 3})
        bc = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10}))
        self.assertEqual(bc["status"], "SUCCESS", bc)                    # B + C prices activation choices
        self.assertTrue(self.worker.payloads[-1][1]["activation_term"])
        bc_table = runtime.state["cost_tables"][bc["table_id"]]
        self.assertEqual(bc_table["costs"]["site:main:w1"]["int4+int6"], BC["n1"]["int4"] + 0.05)
        self.assertTrue(bc_table["definition"].startswith("B + C"))
        sq = runtime.execute("evaluation", proposal("USE_SQNR", arguments={"calibration_samples": 10}))
        self.assertEqual(sq["status"], "SUCCESS", sq)
        table = runtime.state["cost_tables"][sq["table_id"]]
        self.assertEqual(table["costs"]["site:main:w1"]["int4+int6"], SQNR["n1"]["int4"] * 1.5)
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        if not HAVE_SCIPY:
            return
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 1, "backend_calls": 1})
        solved = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": sq["table_id"]}))
        self.assertEqual(solved["status"], "OPTIMAL", solved)
        runtime.execute("search", returning(runtime, proposal("RETURN", action_id="r3")))
        compiled = runtime.execute("coordinator", proposal("REQUEST_COMPILE", arguments={"candidate_id": solved["candidate_id"]}))
        self.assertEqual(compiled["status"], "SUCCESS", compiled)
        allocation = runtime.state["candidates"][solved["candidate_id"]]["allocation"]
        acts = self.worker.payloads[-1][1]["activation_formats"]
        self.assertEqual(acts["n0"], "int8")
        self.assertEqual(acts["n2"], "int6" if allocation["site:main:w2"].endswith("+int6") else "int8")


class WeightFormatTests(CNNHarness):
    def test_per_tensor_and_posit_weights(self):
        runtime = self.runtime(gpu=self.worker, profile="0.39")
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 2})
        ok = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id="pt", arguments={
            "rounding": "STOCHASTIC", "weight_granularity": "PER_TENSOR"}))
        self.assertEqual(ok["status"], "SUCCESS", ok)                     # per-tensor rounding is supported
        self.assertIs(self.worker.payloads[-1][1]["weight_per_channel"], False)
        bad = runtime.execute("quantization_policy", proposal("QUANTIZE_CANDIDATE", action_id="bad2", arguments={
            "rounding": "STOCHASTIC", "weight_formats": ["int4", "p6e1"]}))
        self.assertEqual(bad["error"], "SCHEMA_INVALID")
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={
            "weight_formats": ["int4", "p6e1", "int8"], "weight_granularity": "PER_TENSOR"}))
        self.assertEqual(result["status"], "SUCCESS", result)
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        self.assertEqual(pool["quantizer"]["weight"]["granularity"], "PER_TENSOR")
        w2 = {c["id"]: c for c in pool["sites"]["site:main:w2"]}
        self.assertEqual(w2["p6e1"]["size_bytes"], 8000 * 6 / 8)
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 2})
        hawq = runtime.execute("evaluation", proposal("USE_HAWQ", arguments={"calibration_samples": 10}))
        self.assertEqual(hawq["error"], "UNSUPPORTED_ACTION")
        runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10}, action_id="bc"))
        self.assertIs(self.worker.payloads[-1][1]["weight_per_channel"], False)
        self.assertIn("cache_dir", self.worker.payloads[-1][1])


class PositGridTests(CNNHarness):
    """posit p<N>e<ES>: the same bits with another ES is another candidate, scored and selected on its own."""

    def test_same_bit_posits_with_other_es_are_separate_candidates(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        formats = runtime.observation()["number_formats"]
        self.assertEqual(formats["weights"]["posit"], "p4e0-3, p5e0-3, p6e0-3, p7e0-3, p8e0-2, p9e0-3, p10e0-2, "
                                                      "p11e0-2, p12e0-2, p13e0-2, p14e0-2, p15e0-2, p16e0-2, p32e0-2")
        self.assertEqual(formats["scoring"]["posit_activations"], ["USE_BC"])
        self.assertNotIn("USE_HAWQ", formats["scoring"]["int_weights"])          # no GPU worker: not registered
        self.assertEqual(formats["tried"], {"weights": {}, "activations": {}})
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={
            "weight_formats": ["p4e0", "p4e2"], "activation_formats": ["int8", "p8e0", "p8e2"]}))
        self.assertEqual(result["status"], "SUCCESS", result)             # fixed sites keep int8
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        self.assertEqual(pool["quantizer"]["weight"]["posit"], "UNSCALED_POSIT_N_ES_NEAREST")
        w2 = {c["id"]: c for c in pool["sites"]["site:main:w2"]}
        self.assertIn("p4e0+p8e2", w2)
        self.assertEqual((w2["p4e0"]["size_bytes"], w2["p4e0"]["bops"]), (w2["p4e2"]["size_bytes"], w2["p4e2"]["bops"]))
        self.assertEqual(w2["p4e0+p8e0"]["bops"], w2["p4e0"]["bops"])                # 8-bit activations either way
        formats = runtime.observation()["number_formats"]
        self.assertEqual(formats["tried"]["weights"]["p4e2"], {"pools": 1, "scored_by": []})
        self.assertEqual(sorted(formats["tried"]["activations"]), ["int8", "p8e0", "p8e2"])
        self.assertTrue(formats["posit_not_tried"]["weights"].startswith("p4e1,3, p5e0-3"))
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 2})
        sqnr = runtime.execute("evaluation", proposal("USE_SQNR", arguments={"calibration_samples": 10}, action_id="s"))
        self.assertEqual(sqnr["error"], "UNSUPPORTED_ACTION")                       # posit activations: BC only
        with patch.dict(BC["n0"], {"p4e0": 9.0, "p4e2": 9.0}), patch.dict(BC["n1"], {"p4e0": 1.0, "p4e2": 4.0}), \
                patch.dict(BC["n2"], {"p4e0": 6.0, "p4e2": 0.5}):
            bc = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10}, action_id="bc"))
        self.assertEqual(bc["status"], "SUCCESS", bc)
        sent = self.worker.payloads[-1][1]
        self.assertEqual((sent["formats"], sent["act_formats"]), (["p4e0", "p4e2", "int8"], ["int8", "p8e0", "p8e2"]))
        costs = runtime.state["cost_tables"][bc["table_id"]]["costs"]["site:main:w2"]
        self.assertNotEqual(costs["p4e0"], costs["p4e2"])                          # each ES priced on its own
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        formats = runtime.observation()["number_formats"]
        self.assertEqual(formats["tried"]["weights"]["p4e0"]["scored_by"], ["BC"])
        self.assertEqual(formats["tried"]["activations"]["p8e2"]["scored_by"], ["BC"])
        if not HAVE_SCIPY:
            return
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 1, "backend_calls": 1})
        solved = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": bc["table_id"]}))
        self.assertEqual(solved["status"], "OPTIMAL", solved)
        allocation = runtime.state["candidates"][solved["candidate_id"]]["allocation"]
        self.assertEqual((allocation["site:main:w1"], allocation["site:main:w2"]), ("p4e0+p8e2", "p4e2+p8e2"))
        runtime.execute("search", returning(runtime, proposal("RETURN", action_id="r3")))
        runtime.execute("coordinator", proposal("REQUEST_COMPILE", arguments={"candidate_id": solved["candidate_id"]}))
        sent = self.worker.payloads[-1][1]
        self.assertEqual((sent["weight_formats"]["n1"], sent["weight_formats"]["n2"]), ("p4e0", "p4e2"))
        self.assertEqual((sent["activation_formats"]["n1"], sent["activation_formats"]["n2"]), ("p8e2", "p8e2"))

    def test_posit_formats_outside_the_native_grid_are_refused(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        for i, args in enumerate(({"weight_formats": ["p8e3", "int8"]},
                                  {"weight_formats": ["int8"], "activation_formats": ["p4e4"]})):
            refused = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments=args,
                                                                      action_id=f"bad{i}"))
            self.assertEqual(refused["error"], "SCHEMA_INVALID", refused)
            self.assertIn("p8e0-2", refused["message"])                             # the grid, not 47 names


class RuleActivationFormatTests(CNNHarness):
    def test_rule_policy_registers_its_activation_formats(self):
        runtime = self.runtime(rule=True)
        policy = RulePolicy(min_candidates=1, estimators=("SQNR",), weight_formats=["int4", "int6", "int8"],
                            activation_formats=["int6", "int8"])
        while not runtime.state["pools"]:
            task = runtime.current_task
            runtime.execute(task["role"], policy.propose(task["role"], runtime.observation()))
        pool = next(iter(runtime.state["pools"].values()))
        self.assertEqual({c["activation_format"] for c in pool["sites"]["site:main:w2"]}, {"int6", "int8"})
        self.assertEqual({c["activation_format"] for c in pool["sites"]["site:main:w0"]}, {"int8"})  # fixed site


class PositActivationTests(CNNHarness):
    def test_posit_activations_are_priced_by_bc_only(self):
        runtime = self.runtime()
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments={
            "weight_formats": ["int4", "int8"], "activation_formats": ["int8", "p8e1"]}))
        self.assertEqual(result["status"], "SUCCESS", result)
        pool = runtime.state["pools"][runtime.state["active_pool"]]
        self.assertIn("int4+p8e1", [c["id"] for c in pool["sites"]["site:main:w2"]])
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r1")))
        self.delegate(runtime, "REQUEST_ESTIMATE", "evaluation", {"tool_calls": 2})
        for action in ("USE_SQNR", "USE_OUTPUT_KL", "USE_RECON_MSE"):
            rejected = runtime.execute("evaluation", proposal(action, arguments={"calibration_samples": 10}, action_id=action))
            self.assertEqual(rejected["error"], "UNSUPPORTED_ACTION", (action, rejected))
        bc = runtime.execute("evaluation", proposal("USE_BC", arguments={"calibration_samples": 10}, action_id="bc"))
        self.assertEqual(bc["status"], "SUCCESS", bc)
        self.assertEqual(self.worker.payloads[-1][1]["act_formats"], ["int8", "p8e1"])
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        if not HAVE_SCIPY:
            return
        self.delegate(runtime, "RUN_SEARCH", "search", {"tool_calls": 1, "backend_calls": 1})
        solved = runtime.execute("search", proposal("SOLVE_MILP", arguments={"cost_table_id": bc["table_id"]}))
        self.assertEqual(solved["status"], "OPTIMAL", solved)
        runtime.execute("search", returning(runtime, proposal("RETURN", action_id="r3")))
        runtime.execute("coordinator", proposal("REQUEST_COMPILE", arguments={"candidate_id": solved["candidate_id"]}))
        allocation = runtime.state["candidates"][solved["candidate_id"]]["allocation"]
        acts = self.worker.payloads[-1][1]["activation_formats"]
        self.assertEqual(acts["n2"], "p8e1" if allocation["site:main:w2"].endswith("+p8e1") else "int8")
