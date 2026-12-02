"""Regressions for the four issues of reports/tool_integration_review_20261114.md."""
import json
from pathlib import Path
import tempfile
import unittest

from handoff import returning

try:
    import numpy as np
    from agentic_mpq import mpq_worker
except ImportError:                      # the system interpreter has no NumPy: the worker tests are skipped
    np = mpq_worker = None
from agentic_mpq.policies import RulePolicy
import test_cnn_tools as base
from test_cnn_tools import HAVE_SCIPY, proposal


@unittest.skipIf(np is None, "numpy not installed")
class CalibrationSubsetTests(unittest.TestCase):
    """1. Every estimator reads the calibration subset its table is labelled with."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        x = np.concatenate([np.zeros((64, 2), np.float32), np.ones((256, 2), np.float32)])    # pool 0s, wide 1s
        np.save(root / "calibration_inputs.npy", x)
        np.save(root / "calibration_labels.npy", np.concatenate([np.zeros(64, np.int64), np.ones(256, np.int64)]))
        (root / "ranges.json").write_text("{}")
        self.request = {"context_dir": str(root), "_context": {"datasets": {"calibration": {
            "subsets": {"pool": [0, 64], "wide": [64, 320]}}}}}

    def test_estimator_inputs_follow_the_requested_subset(self):
        for subset, n, value in (("pool", 10, 0.0), ("wide", 64, 1.0), ("wide", 128, 1.0)):
            x, y = mpq_worker._estimator_inputs({**self.request, "calibration_subset": subset}, n)
            self.assertEqual((len(x), float(x.min()), float(x.max()), int(y[0])), (n, value, value, int(value)))
        x, _ = mpq_worker._estimator_inputs(self.request, 10)              # tables without a subset: the pool
        self.assertEqual(float(x.max()), 0.0)

    def test_simulation_estimators_read_that_subset(self):
        seen = {}

        class Erm:
            @staticmethod
            def simulate_in_onnxruntime(graph, nodes, cfg, ranges, x, oracle):
                seen["x"] = x
                return x

        class Rcb:
            @staticmethod
            def graph_info():
                return None, [], [], {}, {}, {}
        original = mpq_worker._patch_weight_quant
        mpq_worker._patch_weight_quant = lambda request, rcb: Erm
        self.addCleanup(setattr, mpq_worker, "_patch_weight_quant", original)
        mpq_worker._simulator({**self.request, "calibration_subset": "wide"}, Rcb, 128)({})
        self.assertEqual((len(seen["x"]), float(seen["x"].min())), (128, 1.0))


class EvidenceTests(base.CNNHarness):
    """2. Diagnoses of one role are readable (summary + content, with their source) by the others."""

    def test_other_roles_see_the_summary_and_can_read_the_content(self):
        runtime = self.runtime()
        self.with_pool_and_bc(runtime)
        diag = runtime.execute("evaluation", proposal("DIAGNOSE_RISK", arguments={"activation_samples": 256}, action_id="dx"))
        self.assertEqual(diag["status"], "SUCCESS", diag)
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        observation = runtime.observation()
        name = diag["evidence_name"]
        entry = observation["evidence_index"][name]
        self.assertEqual((entry["action"], entry["role"]), ("DIAGNOSE_RISK", "evaluation"))
        self.assertEqual(entry["summary"]["sites"], 3)
        self.assertIn("sparsest_inputs", entry["summary"])
        self.assertLess(len(json.dumps(observation["evidence_index"])), 2000)
        self.assertIn("READ_EVIDENCE", observation["allowed_actions"])
        used = dict(runtime.budget.grants["global"]["used"])
        read = runtime.execute("quantization_policy", proposal("READ_EVIDENCE", targets=[], action_id="rd", arguments={
            "name": name, "sites": ["site:main:w1"], "fields": ["input_activation", "weight_share"]}))
        self.assertEqual(read["status"], "SUCCESS", read)
        self.assertEqual(set(read["content"]["sites"]), {"site:main:w1"})
        self.assertEqual(set(read["content"]["sites"]["site:main:w1"]), {"input_activation", "weight_share"})
        self.assertEqual(read["source"]["role"], "evaluation")
        self.assertEqual(runtime.budget.grants["global"]["used"], used)          # a step, no tool budget
        bad = runtime.execute("quantization_policy", proposal("READ_EVIDENCE", targets=[], action_id="rd2",
                                                              arguments={"name": "nope"}))
        self.assertEqual(bad["error"], "INVALID_TARGET")


class ModelVersionTests(base.CNNHarness):
    """3. After OS+ only the current model version's tables / candidates are offered; the rule policy completes."""

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_rule_policy_after_os_plus(self):
        runtime = self.runtime(gpu=self.worker, rule=True)
        policy = RulePolicy(estimators=("BC",), min_candidates=1)
        while not runtime.state["candidates"]:                       # m0: pool, BC table, one candidate
            task = runtime.current_task
            result = runtime.execute(task["role"], policy.propose(task["role"], runtime.observation()))
            policy.record_result(task["role"], {"action": "x", "arguments": {}}, result)
        while len(runtime.state["task_stack"]) > 1:
            runtime.execute(runtime.current_task["role"], returning(runtime, proposal("RETURN", action_id=f"ret{runtime.state['steps']}")))
        old_tables = set(runtime.state["cost_tables"])
        old_candidates = set(runtime.state["candidates"])
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        osp = runtime.execute("quantization_policy", proposal("OS_PLUS", targets=["site:main:w1"], action_id="osp"))
        self.assertEqual(osp["status"], "SUCCESS", osp)
        runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="r-osp")))
        observation = runtime.observation()
        self.assertFalse(set(observation["cost_tables"]) & old_tables)
        self.assertFalse(set(observation["candidates"]) & old_candidates)
        self.assertEqual(set(observation["history"]["stale_cost_tables"]), old_tables)
        report = runtime.run(policy)
        self.assertEqual(report["status"], "STOPPED", report)
        mismatches = [e for e in runtime.state["events"] if e.get("error") in ("QUANTIZER_MISMATCH", "STALE_ARTIFACT")]
        self.assertEqual(mismatches, [])
        incumbent = runtime.state["candidates"][runtime.state["incumbent"]]
        self.assertEqual(incumbent["versions"]["model"], runtime.state["versions"]["model"])
        self.assertTrue(runtime.state["versions"]["model"].startswith("m1:"))


class DisabledToolTests(base.CNNHarness):
    def test_disabled_tools_are_not_registered(self):
        from agentic_mpq.cnn_tools import cnn_tools
        from agentic_mpq.contracts import ContractError
        tools = cnn_tools(self.context, self.root / "x", self.worker, gpu_worker=self.worker, disabled_tools=("USE_HAWQ",))
        self.assertNotIn("USE_HAWQ", tools)
        self.assertIn("USE_BC", tools)
        with self.assertRaises(ContractError):
            cnn_tools(self.context, self.root / "y", self.worker, disabled_tools=("USE_NOTHING",))


class OsPlusFormatTests(base.CNNHarness):
    """4. OS+ objectives take INT weight formats only, rejected before any cost."""

    def test_posit_objective_is_rejected_before_any_cost(self):
        runtime = self.runtime(gpu=self.worker)
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        used = dict(runtime.budget.grants["global"]["used"])
        result = runtime.execute("quantization_policy", proposal("OS_PLUS", targets=["site:main:w1"],
                                                                 arguments={"weight_format": "p6e1"}))
        self.assertEqual(result["error"], "SCHEMA_INVALID")
        self.assertEqual(self.worker.calls, [])
        self.assertEqual(runtime.budget.grants["global"]["used"], used)


if __name__ == "__main__":
    unittest.main()


class QuantizerSwitchTests(base.CNNHarness):
    """Recheck P1: a new quantizer on the same model version is searched in every variant."""

    def run_switch(self, variant):
        from agentic_mpq.cnn_tools import cnn_tools, rule_config
        from agentic_mpq.runtime import Runtime
        from agentic_mpq.storage import ArtifactStore
        config = rule_config(self.context.experiment_config(point="knee", variant=variant))    # a rule's run
        store = ArtifactStore(self.root / f"run_{variant}")
        runtime = Runtime(config, store, cnn_tools(self.context, store.root, base.FakeWorker()),
                          set(self.context.allocation_sites), model={"model_id": "test"})
        policy = RulePolicy(estimators=("BC",), min_candidates=1)
        while not runtime.state["candidates"]:                              # quantizer A: table + candidate
            task = runtime.current_task
            runtime.execute(task["role"], policy.propose(task["role"], runtime.observation()))
        while len(runtime.state["task_stack"]) > 1:
            runtime.execute(runtime.current_task["role"], returning(runtime, proposal("RETURN", action_id=f"ret{runtime.state['steps']}")))
        symmetric = {"activation": {"symmetry": "SYMMETRIC", "range_method": "MINMAX", "calibration_samples": 256}}
        if variant == "SINGLE_AGENT":
            result = runtime.execute("coordinator", proposal("PROPOSE_CANDIDATE", arguments=symmetric, action_id="qb"))
        else:
            self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
            result = runtime.execute("quantization_policy", proposal("PROPOSE_CANDIDATE", arguments=symmetric, action_id="qb"))
            runtime.execute("quantization_policy", returning(runtime, proposal("RETURN", action_id="rb")))
        self.assertEqual(result["status"], "SUCCESS", result)
        quantizer_b = runtime.state["pools"][runtime.state["active_pool"]]["quantizer_id"]
        report = runtime.run(policy)
        self.assertEqual(report["status"], "STOPPED", (variant, report))
        searched_b = [c for c in runtime.state["candidates"].values() if c.get("quantizer_id") == quantizer_b]
        solves_b = [e for e in runtime.state["events"] if e.get("action") == "SOLVE_MILP" and e.get("status") == "SUCCESS"
                    and runtime.state["cost_tables"][e["result"]["cost_table_id"]]["quantizer_id"] == quantizer_b]
        return len(searched_b), len(solves_b)

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_every_variant_searches_the_new_quantizer(self):
        outcome = {v: self.run_switch(v) for v in ("FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT")}
        self.assertEqual(outcome["FOUR_AGENT"], (1, 1), outcome)
        self.assertEqual(outcome["THREE_AGENT"], outcome["FOUR_AGENT"], outcome)
        self.assertEqual(outcome["SINGLE_AGENT"], outcome["FOUR_AGENT"], outcome)


class EvidenceVersionTests(base.CNNHarness):
    """Recheck P2: evidence carries the versions / quantizer it was measured with and whether it is current."""

    def test_versions_and_validity(self):
        runtime = self.runtime(gpu=self.worker)
        self.with_pool_and_bc(runtime)
        diag = runtime.execute("evaluation", proposal("DIAGNOSE_RISK", action_id="dx"))
        runtime.execute("evaluation", returning(runtime, proposal("RETURN", action_id="r2")))
        entry = runtime.observation()["evidence_index"][diag["evidence_name"]]
        self.assertEqual(entry["versions"]["model"], "m0")
        self.assertTrue(entry["current"])
        self.delegate(runtime, "TUNE_QUANTIZER", "quantization_policy", {"tool_calls": 1})
        runtime.execute("quantization_policy", proposal("OS_PLUS", targets=["site:main:w1"], action_id="osp"))
        observation = runtime.observation()
        self.assertFalse(observation["evidence_index"][diag["evidence_name"]]["current"])
        read = runtime.execute("quantization_policy", proposal("READ_EVIDENCE", targets=[], action_id="rd",
                                                               arguments={"name": diag["evidence_name"], "fields": ["weight_share"]}))
        self.assertEqual(read["source"]["versions"]["model"], "m0")
        self.assertFalse(read["source"]["current"])


class EvidenceMigrationTests(base.CNNHarness):
    """Recheck P2 (compatibility): resuming a run written before evidence_index existed rebuilds the index."""

    def test_resume_rebuilds_the_index(self):
        from agentic_mpq.runtime import Runtime
        runtime = self.runtime()
        self.with_pool_and_bc(runtime)
        diag = runtime.execute("evaluation", proposal("DIAGNOSE_RISK", action_id="dx"))
        path = runtime.store.root / "state.json"
        state = json.loads(path.read_text())
        del state["evidence_index"]                                         # a state from before the index
        path.write_text(json.dumps(state))
        resumed = Runtime.resume(runtime.store, runtime.tools, runtime.targets)
        entry = resumed.state["evidence_index"][diag["evidence_name"]]
        self.assertEqual((entry["action"], entry["role"], entry["migrated"]), ("DIAGNOSE_RISK", "evaluation", True))
        self.assertIn("READ_EVIDENCE", resumed.allowed_actions())
