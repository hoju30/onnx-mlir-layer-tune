"""Regression cases found by independently reviewing the Runtime commit boundary."""
import copy
import json
import tempfile
import unittest

from agentic_mpq.contracts import ContractError
from agentic_mpq.demo import action, demo_config, demo_problem, demo_tools
from agentic_mpq.runtime import BudgetManager, Runtime, Tool
from agentic_mpq.storage import ArtifactStore
from handoff import eval_args, returning, with_task


SITES = {"site:main:w1", "site:main:w2"}


class RuntimeReviewTests(unittest.TestCase):
    def runtime(self, *, function=None, config=None, tools=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        adapters = demo_tools() if tools is None else tools
        if function is not None:
            adapters["RUN_SEARCH_BACKEND"] = Tool(
                function, {"tool_calls": 1, "backend_calls": 1}, "SYNTHETIC_DEMO")
        runtime = Runtime(config or demo_config(), ArtifactStore(directory.name), adapters,
                          SITES, model={"model_id": "claude-sonnet-5-5", "live_api_called": False})
        return runtime

    def search_task(self, runtime, *, targets=None, arguments=None):
        result = runtime.execute("coordinator", with_task(action(
            "delegate-search", "RUN_SEARCH", targets=targets, arguments=arguments,
            budget={"tool_calls": 6, "backend_calls": 2})))
        self.assertEqual(result["status"], "DELEGATED", result)

    @staticmethod
    def search_result(allocation=None, *, problem=None, **extra):
        return {"status": "SUCCESS", "problem": problem or demo_problem(),
                "allocation": allocation or {"site:main:w1": "low", "site:main:w2": "low"}, **extra}

    def test_nested_grants_charge_global_once_and_release_only_unused_reservations(self):
        budget = BudgetManager({"tool_calls": 10, "backend_calls": 5})
        budget.split("global", "search", {"tool_calls": 8, "backend_calls": 4})
        budget.split("search", "evaluation", {"tool_calls": 3})
        budget.consume("evaluation", {"tool_calls": 2})
        self.assertEqual(budget.grants["global"]["used"]["tool_calls"], 2)
        self.assertEqual(budget.grants["global"]["reserved"]["tool_calls"], 6)
        budget.close("evaluation")
        self.assertEqual(budget.remaining("search")["tool_calls"], 6)
        budget.consume("search", {"tool_calls": 1, "backend_calls": 1})
        budget.close("search")
        self.assertEqual(budget.remaining()["tool_calls"], 7)
        self.assertEqual(budget.remaining()["backend_calls"], 4)
        self.assertEqual(budget.grants["global"]["reserved"],
                         {"tool_calls": 0, "backend_calls": 0, "full_evaluations": 0, "llm_micro_usd": 0,
                          "tool_seconds": 0})
        budget.close("search")
        self.assertEqual(budget.remaining()["tool_calls"], 7)

    def test_infeasible_solver_result_cannot_create_a_candidate(self):
        runtime = self.runtime(function=lambda p, s: self.search_result(
            {"site:main:w1": "high", "site:main:w2": "high"}))
        self.search_task(runtime)
        result = runtime.execute("search", action("infeasible", "RUN_SEARCH_BACKEND"))
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(runtime.state["candidates"], {})
        self.assertIsNone(runtime.state["incumbent"])
        self.assertEqual(runtime.budget.grants["global"]["used"]["backend_calls"], 1)

    def test_search_cannot_relax_global_hard_constraints(self):
        problem = demo_problem()
        problem["constraints"] = {"max_size_bytes": 100, "max_bops": 100}
        runtime = self.runtime(function=lambda p, s: self.search_result(problem=problem))
        self.search_task(runtime)
        result = runtime.execute("search", action("relaxed", "RUN_SEARCH_BACKEND"))
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(runtime.state["candidates"], {})

    def test_returned_allocation_must_respect_delegated_scope(self):
        problem = demo_problem()
        problem["sites"] = [problem["sites"][1]]
        runtime = self.runtime(function=lambda p, s: self.search_result(
            {"site:main:w2": "low"}, problem=problem))
        # a candidate allocates every site: a search delegated on part of them is refused at once
        refused = runtime.execute("coordinator", with_task(action(
            "delegate-part", "RUN_SEARCH", targets=["site:main:w1"], budget={"tool_calls": 6, "backend_calls": 2})))
        self.assertEqual(refused["error"], "INVALID_TARGET", refused)
        self.assertIn("target_scope_ref", refused["message"])
        # and, should a search task's scope be narrower anyway, its allocations are still refused
        self.search_task(runtime)
        runtime.current_task["targets"] = ["site:main:w1"]
        result = runtime.execute("search", action(
            "out-of-scope", "RUN_SEARCH_BACKEND", targets=["site:main:w1"]))
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(runtime.state["candidates"], {})

    def test_nonfinite_tool_payload_is_rejected_before_candidate_commit(self):
        runtime = self.runtime(function=lambda p, s: self.search_result(diagnostic=float("nan")))
        self.search_task(runtime)
        result = runtime.execute("search", action("nonfinite-result", "RUN_SEARCH_BACKEND"))
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(runtime.state["candidates"], {})
        self.assertIsNone(runtime.state["pending_action"])
        persisted = json.loads((runtime.store.root / "state.json").read_text())
        self.assertEqual(persisted["candidates"], {})
        self.assertEqual(runtime.budget.grants["global"]["used"]["tool_calls"], 1)

    def test_failed_dispatched_action_replay_does_not_repeat_side_effect(self):
        calls = []

        def fail_after_effect(proposal, state):
            calls.append(proposal["action_id"])
            raise RuntimeError("failure after an external effect")

        runtime = self.runtime(function=fail_after_effect)
        self.search_task(runtime)
        proposal = action("failed-action", "RUN_SEARCH_BACKEND")
        first = runtime.execute("search", proposal)
        steps, usage = runtime.state["steps"], copy.deepcopy(runtime.budget.grants["global"]["used"])
        second = runtime.execute("search", copy.deepcopy(proposal))
        self.assertEqual(first["status"], "REJECTED")
        self.assertEqual(second, first)
        self.assertEqual(calls, ["failed-action"])
        self.assertEqual(runtime.state["steps"], steps)
        self.assertEqual(runtime.budget.grants["global"]["used"], usage)

    def test_success_replay_is_idempotent_and_changed_payload_is_rejected(self):
        runtime = self.runtime()
        self.search_task(runtime)
        proposal = action("search-once", "RUN_SEARCH_BACKEND")
        first = runtime.execute("search", proposal)
        steps, usage = runtime.state["steps"], copy.deepcopy(runtime.budget.grants["global"]["used"])
        self.assertEqual(runtime.execute("search", copy.deepcopy(proposal)), first)
        self.assertEqual(runtime.state["steps"], steps)
        self.assertEqual(runtime.budget.grants["global"]["used"], usage)
        changed = copy.deepcopy(proposal)
        changed["decision_summary"] = "different request under the same id"
        conflict = runtime.execute("search", changed)
        self.assertEqual(conflict["status"], "REJECTED")
        self.assertEqual(conflict["error"], "ACTION_ID_CONFLICT")
        self.assertEqual(runtime.state["steps"], steps + 1)
        self.assertEqual(runtime.budget.grants["global"]["used"], usage)

    def test_nonfinite_action_is_counted_and_recorded_without_dispatch(self):
        runtime = self.runtime()
        result = runtime.execute("coordinator", action(
            "bad-action", "RUN_SEARCH", arguments={"max_local_steps": float("nan")}))
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(runtime.state["steps"], 1)
        self.assertEqual(len(runtime.state["events"]), 1)
        self.assertEqual(runtime.budget.grants["global"]["used"]["tool_calls"], 0)

    def test_local_step_request_cannot_raise_configured_ceiling(self):
        config = demo_config()
        config["budgets"]["max_local_steps"] = 2
        runtime = self.runtime(config=config)
        self.search_task(runtime, arguments={"max_local_steps": 1000})
        self.assertLessEqual(runtime.current_task["max_steps"], 2)

    def test_direct_execute_enforces_local_step_limit(self):
        config = demo_config()
        config["budgets"]["max_local_steps"] = 1
        runtime = self.runtime(config=config)
        self.search_task(runtime)
        first = runtime.execute("search", action("first-search", "RUN_SEARCH_BACKEND"))
        self.assertNotEqual(first["status"], "REJECTED")
        used = runtime.budget.grants["global"]["used"]["backend_calls"]
        try:
            second = runtime.execute("search", action("excess-search", "RUN_SEARCH_BACKEND"))
        except ContractError:
            pass
        else:
            self.assertEqual(second["status"], "REJECTED")
        self.assertEqual(runtime.budget.grants["global"]["used"]["backend_calls"], used)

    def test_accept_requires_compilation_and_full_validation(self):
        runtime = self.runtime()
        self.search_task(runtime)
        found = runtime.execute("search", action("search", "RUN_SEARCH_BACKEND"))
        runtime.execute("search", returning(runtime, action("return-search", "RETURN")))
        candidate_id = found["candidate_id"]
        result = runtime.execute("coordinator", action(
            "early-accept", "ACCEPT", arguments={"candidate_id": candidate_id}))
        self.assertEqual(result["status"], "REJECTED")
        self.assertIsNone(runtime.state["incumbent"])
        runtime.execute("coordinator", action(
            "compile", "REQUEST_COMPILE", arguments={"candidate_id": candidate_id}))
        result = runtime.execute("coordinator", action(
            "still-early-accept", "ACCEPT", arguments={"candidate_id": candidate_id}))
        self.assertEqual(result["status"], "REJECTED")
        self.assertIsNone(runtime.state["incumbent"])

    def test_wrong_split_evaluation_never_attaches_quality(self):
        tools = demo_tools()
        tools["FULL_EVAL"] = Tool(
            lambda p, s: {"status": "SUCCESS", "value": 0.0, "metric": "synthetic_loss",
                          "dataset_id": "synthetic-test"},
            {"tool_calls": 1, "full_evaluations": 1}, "SYNTHETIC_DEMO")
        runtime = self.runtime(tools=tools)
        self.search_task(runtime)
        found = runtime.execute("search", action("search", "RUN_SEARCH_BACKEND"))
        runtime.execute("search", returning(runtime, action("return-search", "RETURN")))
        candidate_id = found["candidate_id"]
        runtime.execute("coordinator", action(
            "compile", "REQUEST_COMPILE", arguments={"candidate_id": candidate_id}))
        runtime.execute("coordinator", action(
            "delegate-eval", "REQUEST_FULL_EVAL", budget={"tool_calls": 1, "full_evaluations": 1},
            arguments=eval_args(candidate_id)))
        result = runtime.execute("evaluation", action(
            "wrong-split", "FULL_EVAL", arguments={"candidate_id": candidate_id}))
        self.assertEqual(result["status"], "REJECTED")
        self.assertNotIn("quality", runtime.state["candidates"][candidate_id])
        self.assertIsNone(runtime.state["incumbent"])

    def test_resume_preserves_budget_and_does_not_rerun_committed_tool(self):
        runtime = self.runtime()
        self.search_task(runtime)
        proposal = action("search-once", "RUN_SEARCH_BACKEND")
        first = runtime.execute("search", proposal)
        resumed = Runtime.resume(runtime.store, demo_tools(), SITES)
        self.assertEqual(resumed.budget.grants, runtime.budget.grants)
        self.assertEqual(resumed.state["steps"], runtime.state["steps"])
        self.assertEqual(resumed.execute("search", proposal), first)
        self.assertEqual(resumed.budget.grants["global"]["used"]["backend_calls"], 1)

    def test_resume_blocks_unreconciled_inflight_tool(self):
        runtime = self.runtime()
        runtime.state["pending_action"] = {"action_id": "interrupted", "role": "search",
                                           "action": "RUN_SEARCH_BACKEND"}
        runtime._save()
        with self.assertRaises(ContractError) as caught:
            Runtime.resume(runtime.store, demo_tools(), SITES)
        self.assertEqual(caught.exception.code, "PENDING_TOOL_RECONCILIATION")


if __name__ == "__main__":
    unittest.main()
