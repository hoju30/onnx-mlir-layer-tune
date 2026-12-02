"""Agent variants (FOUR / THREE / SINGLE) and LLM cost inside the Runtime budget."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from handoff import BLOCKED_REPORT, delegation_args, with_task

from agentic_mpq.backend import HTTPResponse, OpenRouterBackend
from agentic_mpq.contracts import ContractError, role_actions
from agentic_mpq.demo import action as demo_action, demo_config, demo_tools, run_live_demo
from agentic_mpq.live import LLMLedger
from agentic_mpq.policies import RulePolicy
from agentic_mpq.runtime import BudgetManager, Runtime
from agentic_mpq.storage import ArtifactStore
from test_backend import config as backend_config, response
from test_cnn_tools import FakeWorker, HAVE_SCIPY, make_context, proposal
from agentic_mpq.cnn_tools import cnn_tools

PRICING = {"input_usd_per_million": 2.0, "output_usd_per_million": 10.0, "source": "test"}


class BudgetHoldTests(unittest.TestCase):
    def test_hold_then_release_charges_the_actual_cost_up_the_tree(self):
        budget = BudgetManager({"llm_micro_usd": 1000})
        budget.split("global", "child", {"llm_micro_usd": 400})
        budget.hold("child", "r1", {"llm_micro_usd": 300})
        self.assertEqual(budget.remaining("child")["llm_micro_usd"], 100)
        with self.assertRaises(ContractError):
            budget.hold("child", "r2", {"llm_micro_usd": 200})
        budget.release("r1", {"llm_micro_usd": 50})
        self.assertEqual(budget.remaining("child")["llm_micro_usd"], 350)
        self.assertEqual(budget.grants["global"]["used"]["llm_micro_usd"], 50)
        budget.close("child")
        self.assertEqual(budget.remaining()["llm_micro_usd"], 950)

    def test_spent_money_is_recorded_even_past_the_limit(self):
        budget = BudgetManager({"llm_micro_usd": 100})
        budget.hold("global", "r1", {"llm_micro_usd": 100})
        budget.release("r1", {"llm_micro_usd": 130})        # reported above the estimate: still charged
        self.assertEqual(budget.grants["global"]["used"]["llm_micro_usd"], 130)
        self.assertLess(budget.remaining()["llm_micro_usd"], 0)


    def test_top_up_moves_the_parents_remaining_into_the_child(self):
        budget = BudgetManager({"llm_micro_usd": 1000})
        budget.split("global", "child", {"llm_micro_usd": 100})
        budget.top_up("child", {"llm_micro_usd": 300})
        self.assertEqual(budget.remaining("child")["llm_micro_usd"], 400)
        self.assertEqual(budget.remaining()["llm_micro_usd"], 600)
        with self.assertRaises(ContractError):
            budget.top_up("child", {"llm_micro_usd": 601})
        with self.assertRaises(ContractError):
            budget.top_up("global", {"llm_micro_usd": 1})
        budget.close("child")
        self.assertEqual(budget.remaining()["llm_micro_usd"], 1000)

    def test_a_refused_split_names_each_short_resource(self):
        budget = BudgetManager({"tool_calls": 10, "backend_calls": 4, "full_evaluations": 2})
        with self.assertRaises(ContractError) as caught:
            budget.split("global", "child", {"tool_calls": 3, "backend_calls": 5, "full_evaluations": 3})
        message = str(caught.exception)
        self.assertIn("backend_calls requested 5, remaining 4", message)
        self.assertIn("full_evaluations requested 3, remaining 2", message)
        self.assertNotIn("tool_calls requested", message)                  # resources that fit are not named
        with self.assertRaises(ContractError) as caught:
            budget.consume("global", {"tool_calls": 11})
        self.assertIn("tool_calls requested 11, remaining 10", str(caught.exception))


class EarlyRequestTopUpTests(unittest.TestCase):
    """Runtime.llm_reserve: each of a subtask's first three requests that its grant cannot hold is topped up by the
    deficit from what the parent has left; later requests and the root task are never topped up."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        config = demo_config()
        config["budgets"]["resources"]["llm_micro_usd"] = 10_000
        self.runtime = Runtime(config, ArtifactStore(Path(temp.name) / "run"), demo_tools(),
                               {"site:main:w1", "site:main:w2"}, model={"model_id": "test"})

    def delegate(self, llm_micro_usd):
        result = self.runtime.execute("coordinator", demo_action(
            "d1", "TUNE_QUANTIZER", budget={"tool_calls": 1, "llm_micro_usd": llm_micro_usd},
            arguments=delegation_args("TUNE_QUANTIZER")))
        self.assertEqual(result["status"], "DELEGATED", result)
        return result["task_id"]

    def top_ups(self):
        return [(e["result"]["request_number"], e["result"]["top_up_micro_usd"])
                for e in self.runtime.state["events"] if e.get("status") == "LLM_GRANT_TOP_UP"]

    def test_each_of_the_first_three_requests_is_topped_up_and_later_ones_are_not(self):
        task_id = self.delegate(100)
        self.assertFalse(self.runtime.llm_reserve("r0", 10_001, {}))       # more than the parent has left
        self.assertEqual(self.top_ups(), [])
        for n, size in ((1, 500), (2, 800), (3, 1_200)):                   # growing, each charged its whole bound
            self.assertTrue(self.runtime.llm_reserve(f"r{n}", size, {}))
            self.runtime.llm_settle(f"r{n}", size, {})
        self.assertEqual(self.top_ups(), [(1, 400), (2, 800), (3, 1_200)])
        self.assertEqual(self.runtime.budget.grants[task_id]["limits"]["llm_micro_usd"], 2_500)
        self.assertEqual(self.runtime.budget.remaining()["llm_micro_usd"], 7_500)
        self.assertFalse(self.runtime.llm_reserve("r4", 500, {}))          # a fourth request is not topped up
        self.assertEqual(len(self.top_ups()), 3)

    def test_a_grant_that_holds_the_request_is_not_topped_up(self):
        task_id = self.delegate(1_500)
        self.assertTrue(self.runtime.llm_reserve("r1", 500, {}))
        self.assertEqual(self.runtime.budget.grants[task_id]["limits"]["llm_micro_usd"], 1_500)
        self.assertEqual(self.top_ups(), [])

    def test_the_root_task_is_never_topped_up(self):
        self.assertFalse(self.runtime.llm_reserve("r1", 10_001, {}))
        self.assertEqual(self.runtime.budget.grants["global"]["limits"]["llm_micro_usd"], 10_000)
        self.assertEqual(self.top_ups(), [])


class RoleTransport:
    """A live-model stand-in: answers by the agent_role of the newest observation."""

    def __init__(self, plan, *, ledger=None, full_cost_roles=()):
        self.plan = {role: list(actions) for role, actions in plan.items()}
        self.roles = []
        self.ledger, self.full_cost_roles = ledger, set(full_cost_roles)

    def __call__(self, request, timeout):
        observation = json.loads(request["body"]["messages"][-1]["content"])
        role = observation["agent_role"]
        self.roles.append(role)
        action = self.plan[role].pop(0)
        body = copy.deepcopy(response(action).body)
        if role in self.full_cost_roles:          # the worst case: the request costs its whole reserved bound
            body["usage"]["cost"] = self.ledger._upper[f"llm-{self.ledger.count:05d}"]
        return HTTPResponse(200, body)


def act(name, *, budget=None, targets=None, arguments=None):
    if arguments is None and name == "TUNE_QUANTIZER":
        arguments = delegation_args(name)
    if arguments is None and name == "RETURN":          # the scripted QP only ran NONE: nothing to deliver
        arguments, targets = dict(BLOCKED_REPORT), []
    return {"action": name, "targets": ["site:main:w1", "site:main:w2"] if targets is None else targets,
            "arguments": arguments or {}, "reason_codes": ["T"], "evidence_refs": [], "requested_budget": budget or {},
            "on_failure": "KEEP_INCUMBENT", "decision_summary": name}


class LLMBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    def run_plan(self, plan, llm_micro_usd=1_000_000, full_cost_roles=()):
        ledger = LLMLedger(self.out / "ledger.jsonl", PRICING)
        transport = RoleTransport(plan, ledger=ledger, full_cost_roles=full_cost_roles)
        settings = backend_config()
        settings["budgets"]["max_llm_tokens"] = 10_000_000          # the Runtime grant is what is tested here
        backend = OpenRouterBackend(settings, transport=transport, before_attempt=ledger.before_attempt,
                                    after_attempt=ledger.after_attempt, environ={"OPENROUTER_API_KEY": "k"})
        report = run_live_demo(self.out / "run", backend, {"model_id": "x"}, llm_ledger=ledger, llm_micro_usd=llm_micro_usd)
        state = json.loads((self.out / "run/state.json").read_text())
        return report, state, transport, ledger

    def test_requests_are_charged_to_the_asking_task(self):
        report, state, transport, ledger = self.run_plan({
            "coordinator": [act("TUNE_QUANTIZER", budget={"tool_calls": 1, "llm_micro_usd": 200_000}),
                            act("STOP", targets=[])],
            "quantization_policy": [act("NONE"), act("RETURN")]})
        self.assertEqual(report["status"], "STOPPED")
        self.assertEqual(transport.roles, ["coordinator", "quantization_policy", "quantization_policy", "coordinator"])
        self.assertEqual(state["grants"]["global"]["used"]["llm_micro_usd"], 4 * 1000)     # reported cost 0.001 each
        child = next(g for k, g in state["grants"].items() if k.startswith("task:"))
        self.assertEqual(child["used"]["llm_micro_usd"], 2000)
        self.assertEqual(report["llm_by_role"]["quantization_policy"]["requests"], 2)
        self.assertEqual(state["llm_holds"], {})
        settled = [json.loads(l) for l in (self.out / "ledger.jsonl").read_text().splitlines() if '"settle"' in l]
        self.assertEqual(sum(e["charged_micro_usd"] for e in settled), 4000)

    def test_a_subtask_without_llm_budget_ends_and_the_run_continues(self):
        # no llm_micro_usd: each of the first three requests is topped up; when every request costs its whole
        # bound, the fourth one finds the grant empty and the subtask ends with a Runtime report
        report, state, transport, ledger = self.run_plan({
            "coordinator": [act("TUNE_QUANTIZER", budget={"tool_calls": 1}), act("STOP", targets=[])],
            "quantization_policy": [act("NONE")] * 3}, full_cost_roles={"quantization_policy"})
        self.assertEqual(report["status"], "STOPPED")
        self.assertEqual(transport.roles, ["coordinator"] + ["quantization_policy"] * 3 + ["coordinator"])
        ended = [e for e in state["events"] if e.get("status") == "LLM_BUDGET_EXHAUSTED"]
        self.assertEqual(len(ended), 1)
        self.assertEqual(ended[0]["result"]["role"], "quantization_policy")
        self.assertIn('"denied"', (self.out / "ledger.jsonl").read_text())

    def test_early_requests_of_a_subtask_are_topped_up(self):
        report, state, transport, ledger = self.run_plan({
            "coordinator": [act("TUNE_QUANTIZER", budget={"tool_calls": 1, "llm_micro_usd": 100}),
                            act("STOP", targets=[])],
            "quantization_policy": [act("NONE"), act("RETURN")]})
        self.assertEqual(report["status"], "STOPPED")
        self.assertEqual(transport.roles, ["coordinator", "quantization_policy", "quantization_policy", "coordinator"])
        task_id, grant = next((k, g) for k, g in state["grants"].items() if k.startswith("task:"))
        calls = [c for c in state["llm_calls"] if c["task_id"] == task_id]
        top_up = [e["result"] for e in state["events"] if e.get("status") == "LLM_GRANT_TOP_UP"]
        self.assertEqual([t["request_number"] for t in top_up], [1, 2])
        self.assertEqual(top_up[0]["top_up_micro_usd"], calls[0]["reserved_micro_usd"] - 100)
        # the second request needs its own bound on top of what the first one left (charged 1,000)
        self.assertEqual(top_up[1]["top_up_micro_usd"],
                         calls[1]["reserved_micro_usd"] - (calls[0]["reserved_micro_usd"] - 1000))
        total = sum(t["top_up_micro_usd"] for t in top_up)
        self.assertEqual(grant["limits"]["llm_micro_usd"], 100 + total)
        self.assertEqual(state["grants"]["global"]["reserved"]["llm_micro_usd"], 0)      # closed, returned
        result = json.loads((self.out / "run/artifacts" / (state["task_results"][task_id]["report_ref"]
                                                           .split(":")[1] + ".json")).read_text())
        self.assertEqual(result["llm_top_up_micro_usd"], total)
        self.assertEqual(result["report_source"], "AGENT")

    def test_the_global_llm_budget_stops_the_run(self):
        report, state, transport, ledger = self.run_plan({"coordinator": [act("STOP", targets=[])]}, llm_micro_usd=10)
        self.assertEqual(report["status"], "LLM_BUDGET_EXHAUSTED")
        self.assertEqual(transport.roles, [])


class VariantTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.context = make_context(self.root / "context")

    def runtime(self, variant, rule=False):
        worker = FakeWorker()
        config = self.context.experiment_config(point="knee", variant=variant)
        if rule:                                 # as run_cnn builds a rule policy's run
            from agentic_mpq.cnn_tools import rule_config
            config = rule_config(config)
        store = ArtifactStore(self.root / f"run_{variant}")
        return Runtime(config, store, cnn_tools(self.context, store.root, worker), set(self.context.allocation_sites),
                       model={"model_id": "test"})

    def test_role_actions(self):
        three, single = role_actions("THREE_AGENT"), role_actions("SINGLE_AGENT")
        self.assertNotIn("search", three)
        self.assertIn("SOLVE_MILP", three["coordinator"])
        self.assertNotIn("RUN_SEARCH", three["coordinator"])
        self.assertEqual(set(single), {"coordinator"})
        self.assertTrue({"PROPOSE_CANDIDATE", "USE_BC", "FULL_EVAL", "SOLVE_MILP", "ACCEPT"} <= single["coordinator"])
        self.assertFalse({"RETURN", "TUNE_QUANTIZER", "RUN_SEARCH", "REQUEST_ESTIMATE"} & single["coordinator"])
        with self.assertRaises(ContractError):
            role_actions("TWO_AGENT")

    def test_three_agent_coordinator_searches_and_sees_the_numbers(self):
        runtime = self.runtime("THREE_AGENT")
        observation = runtime.observation()
        self.assertNotIn("RUN_SEARCH", observation["allowed_actions"])
        self.assertIn("Search work yourself", observation["role_prompt"])
        self.assertNotRegex(observation["role_prompt"], r"\bRUN_SEARCH\b")
        result = runtime.execute("coordinator", proposal("RUN_SEARCH", budget={"tool_calls": 1}))
        self.assertEqual(result["error"], "UNSUPPORTED_ACTION")
        manifest = json.loads((runtime.store.root / "run_manifest.json").read_text())
        self.assertEqual(manifest["variant"], "THREE_AGENT")
        self.assertEqual(manifest["effective_roles"], ["coordinator", "evaluation", "quantization_policy"])

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_rule_policy_reaches_the_same_configuration_in_every_variant(self):
        outcome = {}
        for variant in ("FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"):
            runtime = self.runtime(variant, rule=True)
            report = runtime.run(RulePolicy())
            self.assertEqual(report["status"], "STOPPED", (variant, report))
            roles = {e["role"] for e in runtime.state["events"] if e.get("role")}
            outcome[variant] = (report["incumbent"], sorted(runtime.state["candidates"]), report["steps"], roles,
                                report["resources"]["tool_calls"])
            self.assertEqual([e for e in runtime.state["events"] if e.get("status") == "REJECTED"], [], variant)
        four, three, single = (outcome[v] for v in ("FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"))
        self.assertEqual(four[:2], three[:2])
        self.assertEqual(four[:2], single[:2])
        self.assertEqual(four[4], three[4])                # same tool work ...
        self.assertEqual(four[4], single[4])
        self.assertGreater(four[2], three[2])              # ... with fewer coordination steps
        self.assertGreater(three[2], single[2])
        self.assertEqual(single[3], {"coordinator"})
        self.assertNotIn("search", three[3])


class StopPromptTests(unittest.TestCase):
    def test_every_coordinator_prompt_says_later_steps_keep_the_incumbent(self):
        from agentic_mpq.runtime import ROLE_PROMPTS, VARIANT_PROMPTS
        prompts = [ROLE_PROMPTS["coordinator"]] + [v["coordinator"] for v in VARIANT_PROMPTS.values()]
        self.assertEqual(len(prompts), 3)
        for prompt in prompts:
            self.assertIn("Later steps never lose the incumbent", prompt)


if __name__ == "__main__":
    unittest.main()


class ToolSecondsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.context = make_context(self.root / "context")

    def runtime(self, seconds):
        from agentic_mpq.cnn_tools import rule_config
        config = rule_config(self.context.experiment_config(point="knee"))     # the rule policy's run
        config["budgets"]["resources"]["tool_seconds"] = seconds
        store = ArtifactStore(self.root / f"run{seconds}")
        return Runtime(config, store, cnn_tools(self.context, store.root, FakeWorker()), set(self.context.allocation_sites),
                       model={"model_id": "test"})

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_measured_time_is_charged_and_limits_what_is_offered(self):
        runtime = self.runtime(5400)
        report = runtime.run(RulePolicy())
        self.assertEqual(report["status"], "STOPPED", report)
        # the fake worker is instant; each call is charged its time rounded up to whole seconds
        self.assertLessEqual(report["resources"]["tool_seconds"], report["resources"]["tool_calls"])
        self.assertEqual(runtime.state["llm_holds"], {})
        tight = self.runtime(150)                       # USE_BC holds 300 s, USE_SQNR 120 s
        tight.execute("coordinator", with_task(proposal("REQUEST_ESTIMATE", budget={"tool_calls": 1, "tool_seconds": 150}),
                                               kind="evidence", extra={"actions": ["DIAGNOSE_RISK"]}))
        self.assertNotIn("USE_BC", tight.observation()["allowed_actions"])
        self.assertIn("USE_SQNR", tight.observation()["allowed_actions"])
        self.assertIn("Holds 120 tool_seconds", tight.observation()["action_guide"]["USE_SQNR"])

    def test_untimed_experiments_only_record_the_time(self):
        config = demo_config()
        store = ArtifactStore(self.root / "demo")
        runtime = Runtime(config, store, demo_tools(), {"site:main:w1", "site:main:w2"}, model={"model_id": "x"})
        self.assertFalse(runtime.timed)
        self.assertIn("USE_BC", role_actions()["evaluation"])

