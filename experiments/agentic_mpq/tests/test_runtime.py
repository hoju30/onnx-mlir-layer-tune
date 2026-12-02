import json
from pathlib import Path
import tempfile
import unittest

from agentic_mpq.backend import MockBackend
from agentic_mpq.contracts import ContractError
from agentic_mpq.demo import action, demo_config, demo_tools, run_demo
from agentic_mpq.runtime import BudgetManager, Runtime
from agentic_mpq.storage import ArtifactStore
from handoff import returning, with_task


MODEL = {"model_id": "claude-sonnet-5-5", "source": "model_id", "live_api_called": False}
TARGETS = {"site:main:w1", "site:main:w2"}


class BudgetTests(unittest.TestCase):
    def test_nested_grants_charge_each_actual_call_once(self):
        budget = BudgetManager({"tool_calls": 10, "full_evaluations": 3})
        budget.split("global", "search", {"tool_calls": 6, "full_evaluations": 2})
        budget.split("search", "eval", {"tool_calls": 2, "full_evaluations": 1})
        budget.consume("eval", {"tool_calls": 1, "full_evaluations": 1})
        budget.close("eval")
        budget.close("search")
        self.assertEqual(budget.remaining()["tool_calls"], 9)
        self.assertEqual(budget.remaining()["full_evaluations"], 2)
        self.assertEqual(budget.grants["global"]["used"]["tool_calls"], 1)
        self.assertEqual(budget.grants["global"]["reserved"]["tool_calls"], 0)

    def test_child_cannot_increase_parent_budget(self):
        budget = BudgetManager({"tool_calls": 2})
        budget.split("global", "child", {"tool_calls": 2})
        with self.assertRaises(ContractError):
            budget.split("child", "grandchild", {"tool_calls": 3})
        self.assertEqual(budget.remaining()["tool_calls"], 0)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ArtifactStore(self.temp.name)
        self.runtime = Runtime(demo_config(), self.store, demo_tools(), TARGETS, model=MODEL)

    def search(self):
        self.runtime.execute("coordinator", with_task(action("delegate", "RUN_SEARCH", budget={"tool_calls": 2, "backend_calls": 2})))
        result = self.runtime.execute("search", action("solve", "RUN_SEARCH_BACKEND"))
        self.assertNotEqual(result["status"], "REJECTED", result)
        self.runtime.execute("search", returning(self.runtime, action("return", "RETURN")))
        return result["candidate_id"]

    def test_proxy_improvement_does_not_promote_unvalidated_candidate(self):
        candidate = self.search()
        result = self.runtime.execute("coordinator", action("accept", "ACCEPT", arguments={"candidate_id": candidate}))
        self.assertEqual(result["error"], "UNVALIDATED_CANDIDATE")
        self.assertIsNone(self.runtime.state["incumbent"])

    def test_only_current_versions_can_be_compiled(self):
        candidate = self.search()
        self.runtime.state["versions"]["calibration"] = "changed-calibration"
        result = self.runtime.execute("coordinator", action("compile", "REQUEST_COMPILE", arguments={"candidate_id": candidate}))
        self.assertEqual(result["error"], "STALE_ARTIFACT")

    def test_committed_tool_replay_does_not_execute_or_charge_twice(self):
        self.runtime.execute("coordinator", with_task(action("delegate", "RUN_SEARCH", budget={"tool_calls": 2, "backend_calls": 2})))
        proposal = action("solve", "RUN_SEARCH_BACKEND")
        first = self.runtime.execute("search", proposal)
        steps = self.runtime.state["steps"]
        self.assertEqual(first, self.runtime.execute("search", proposal))
        self.assertEqual(self.runtime.state["steps"], steps)
        self.assertEqual(self.runtime.budget.grants["global"]["used"]["backend_calls"], 1)

    def test_task_scope_and_role_are_enforced(self):
        result = self.runtime.execute("evaluation", action("bad-role", "ACCEPT"))
        self.assertEqual(result["error"], "ROLE_MISMATCH")
        self.runtime.execute("coordinator", with_task(action("delegate", "TUNE_QUANTIZER", targets=["site:main:w1"], budget={"tool_calls": 1})))
        result = self.runtime.execute("quantization_policy", action("bad-scope", "PROPOSE_CANDIDATE"))
        self.assertEqual(result["error"], "TARGET_OUT_OF_SCOPE")

    def test_partial_global_allocation_cannot_hide_resource_costs(self):
        from agentic_mpq.demo import demo_problem
        problem = demo_problem()
        problem["sites"] = problem["sites"][:1]
        def incomplete(proposal, state):
            return {"status": "SUCCESS", "problem": problem, "allocation": {"site:main:w1": "low"}}
        self.runtime.tools["RUN_SEARCH_BACKEND"].function = incomplete
        self.runtime.execute("coordinator", with_task(action("delegate", "RUN_SEARCH", budget={"tool_calls": 2, "backend_calls": 2})))
        result = self.runtime.execute("search", action("incomplete", "RUN_SEARCH_BACKEND"))
        self.assertEqual(result["error"], "INVALID_ALLOCATION")
        self.assertEqual(self.runtime.state["candidates"], {})

    def test_action_ids_cannot_be_reused_for_other_payloads(self):
        self.runtime.execute("coordinator", action("id", "ROLLBACK"))
        result = self.runtime.execute("coordinator", action("id", "STOP", targets=[]))
        self.assertEqual(result["error"], "ACTION_ID_CONFLICT")
        self.assertEqual(self.runtime.state["status"], "ACTIVE")

    def test_resume_preserves_state_and_refuses_pending_external_tool(self):
        self.runtime.execute("coordinator", with_task(action("delegate", "RUN_SEARCH", budget={"tool_calls": 2, "backend_calls": 2})))
        resumed = Runtime.resume(self.store, demo_tools(), TARGETS)
        self.assertEqual(resumed.current_task["role"], "search")
        self.assertEqual(resumed.budget.remaining()["tool_calls"], 14)
        resumed.state["pending_action"] = {"action_id": "interrupted"}
        resumed._save()
        with self.assertRaises(ContractError) as raised:
            Runtime.resume(self.store, demo_tools(), TARGETS)
        self.assertEqual(raised.exception.code, "PENDING_TOOL_RECONCILIATION")

    def test_global_limit_stops_without_another_backend_call(self):
        self.runtime.config["budgets"]["max_agent_steps"] = 1
        backend = MockBackend([{"role": "coordinator", "proposal": action("one", "ROLLBACK")}])
        result = self.runtime.run(backend)
        self.assertEqual(result["status"], "MAX_STEPS")
        self.assertEqual(backend.position, 1)

    def test_fixture_and_real_capabilities_cannot_be_mixed(self):
        tools = demo_tools()
        tools["FULL_EVAL"].execution_mode = "REAL"
        with self.assertRaises(ContractError):
            Runtime(demo_config(), ArtifactStore(Path(self.temp.name) / "other"), tools, TARGETS, model=MODEL)


class IntegrationTests(unittest.TestCase):
    def test_four_roles_nested_request_and_validation_before_accept(self):
        with tempfile.TemporaryDirectory() as out:
            result = run_demo(out, MODEL)
            state = json.loads((Path(out) / "state.json").read_text())
            self.assertEqual(result["status"], "STOPPED")
            self.assertEqual(result["execution_mode"], "SYNTHETIC_DEMO")
            self.assertEqual(result["quality"]["value"], 1.75)
            self.assertFalse(result["heldout_test_evaluated"])
            self.assertEqual(result["resources"], {"tool_calls": 8, "backend_calls": 2, "full_evaluations": 2,
                                               "llm_micro_usd": 0, "tool_seconds": 0})
            self.assertEqual({e["role"] for e in state["events"]}, {"coordinator", "quantization_policy", "evaluation", "search"})
            self.assertTrue(all(e["status"] == "SUCCESS" for e in state["events"]))
            self.assertEqual(state["grants"]["global"]["reserved"]["tool_calls"], 0)
            self.assertTrue((Path(out) / "best_config.json").exists())


if __name__ == "__main__":
    unittest.main()
