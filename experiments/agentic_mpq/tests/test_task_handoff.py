"""agentic-mpq-task/1 acceptance (shared/task_handoff.md section 8): structured delegations, checked RETURNs,
Runtime-written reports for every other task end, provenance, versions, nesting, idempotency and persistence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from agentic_mpq.backend import MockBackend
from agentic_mpq.contracts import ContractError
from agentic_mpq.demo import action, demo_config, demo_tools
from agentic_mpq.policies import RulePolicy, return_report, task_request
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore
from agentic_mpq.taskflow import (OUTPUTS_BY_ACTION, TASK_SCHEMA, example_delegation,
                                  validate_delegation_arguments, validate_return_report, validate_task_spec)
from handoff import BLOCKED_REPORT, delegation_args, returning

try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

SITES = {"site:main:w1", "site:main:w2"}


def report(status, outputs=(), items=(), nxt=None, summary="test report"):
    return {"schema_version": TASK_SCHEMA, "completion_status": status, "output_refs": list(outputs),
            "decision_summary": summary, "unresolved_items": list(items), "suggested_next_action": nxt}


def item(code="NOT_DONE", severity="BLOCKING", refs=()):
    return {"code": code, "severity": severity, "message": "test", "refs": list(refs)}


class Harness(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.n = 0

    def runtime(self, config=None, name="run"):
        return Runtime(config or demo_config(), ArtifactStore(self.root / name), demo_tools(), SITES,
                       model={"model_id": "test"})

    def act(self, runtime, role, name, **kwargs):
        self.n += 1
        return runtime.execute(role, action(f"a{self.n}", name, **kwargs))

    def pool(self, runtime):
        """A finished TUNE_QUANTIZER subtask; returns the pool ref."""
        self.act(runtime, "coordinator", "TUNE_QUANTIZER", budget={"tool_calls": 1},
                 arguments=delegation_args("TUNE_QUANTIZER"))
        pid = self.act(runtime, "quantization_policy", "PROPOSE_CANDIDATE")["pool_id"]
        ref = {"kind": "pool", "id": pid}
        done = self.act(runtime, "quantization_policy", "RETURN", targets=[], arguments=report("COMPLETED", [ref]))
        self.assertEqual(done["status"], "RETURNED", done)
        return ref

    def search(self, runtime, pool, *, min_count=1, budget=None):
        """A RUN_SEARCH subtask that solved once (left open)."""
        result = self.act(runtime, "coordinator", "RUN_SEARCH", budget=budget or {"tool_calls": 4, "backend_calls": 2},
                          arguments=delegation_args("RUN_SEARCH", inputs=[pool], min_count=min_count))
        self.assertEqual(result["status"], "DELEGATED", result)
        found = self.act(runtime, "search", "RUN_SEARCH_BACKEND")
        return {"kind": "candidate", "id": found["candidate_id"]}


class DelegationTests(Harness):
    def test_task_request_is_bound_and_visible(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        result = self.act(runtime, "coordinator", "RUN_SEARCH", budget={"tool_calls": 2, "backend_calls": 1},
                          arguments=delegation_args("RUN_SEARCH", inputs=[pool]))
        request = runtime.store.get(result["task_request_ref"])
        self.assertEqual((request["issuer_role"], request["role"], request["parent_task_id"]),
                         ("coordinator", "search", "coordinator"))
        self.assertEqual(request["task_spec"]["input_refs"], [pool])
        self.assertEqual(request["granted_budget"]["tool_calls"], 2)
        self.assertEqual(request["versions_at_start"]["active_pool"], pool["id"])
        view = runtime.observation()["task"]
        self.assertEqual(view["request"]["task_spec"]["expected_outputs"][0]["kind"], "candidate")
        self.assertFalse(view["completion_preview"][0]["passed"])
        self.assertIn("task_request", runtime.observation()["action_guide"]["RETURN"] + "task_request")

    def test_invalid_task_requests_are_refused_before_any_grant(self):
        runtime = self.runtime()
        used = copy.deepcopy(runtime.budget.grants)
        cases = [
            ({}, "SCHEMA_INVALID"),                                                     # the old empty arguments
            ({"max_local_steps": 2}, "SCHEMA_INVALID"),
            (delegation_args("RUN_SEARCH", inputs=[{"kind": "pool", "id": "pool:none"}]), "INVALID_TASK_INPUT"),
            (delegation_args("RUN_SEARCH", kind="cost_table"), "SCHEMA_INVALID"),       # not a RUN_SEARCH output
            (delegation_args("RUN_SEARCH", transform=True), "SCHEMA_INVALID"),         # only TUNE_QUANTIZER
        ]
        for arguments, code in cases:
            result = self.act(runtime, "coordinator", "RUN_SEARCH", budget={"tool_calls": 1}, arguments=arguments)
            self.assertEqual(result["error"], code, arguments)
        result = self.act(runtime, "coordinator", "REQUEST_ESTIMATE", budget={"tool_calls": 1},
                          arguments=delegation_args("REQUEST_ESTIMATE", extra={"coverage_policy": "REQUIRE_KNOWN",
                                                                               "methods": ["HAWQ"]}))
        self.assertEqual(result["error"], "UNAVAILABLE_CAPABILITY")
        result = self.act(runtime, "coordinator", "REQUEST_ESTIMATE", budget={"tool_calls": 1},
                          arguments=delegation_args("REQUEST_ESTIMATE", kind="evidence", extra={"actions": ["USE_BC"]}))
        self.assertEqual(result["error"], "UNAVAILABLE_CAPABILITY")                 # USE_BC commits no evidence here
        self.assertEqual(runtime.budget.grants, used)
        self.assertEqual(len(runtime.state["task_stack"]), 1)

    def test_shape_validators(self):
        with self.assertRaises(ContractError):                       # validation needs its candidate
            validate_task_spec(task_request("x", [("v", "validation", 1, [], {})]), "REQUEST_FULL_EVAL")
        with self.assertRaises(ContractError):                       # subjects must be inputs
            validate_task_spec(task_request("x", [("p", "pool", 1, [{"kind": "model", "id": "m0"}], {})]),
                               "TUNE_QUANTIZER")
        with self.assertRaises(ContractError):
            validate_task_spec(task_request("x", [("t", "cost_table", 1, [], {})]), "REQUEST_ESTIMATE")
        with self.assertRaises(ContractError):                       # refresh names its background candidate
            validate_task_spec(task_request("x", [("t", "cost_table", 1, [], {"coverage_policy": "ALLOW_UNKNOWN"})]),
                               "REQUEST_REFRESH")
        for bad in ({**BLOCKED_REPORT, "schema_version": "old"}, {**BLOCKED_REPORT, "extra": 1},
                    {**BLOCKED_REPORT, "unresolved_items": [item(code="lower")]},
                    {**BLOCKED_REPORT, "decision_summary": "x" * 1001}, {}):
            with self.assertRaises(ContractError):
                validate_return_report(bad)


class DelegationHelpTests(Harness):
    """delegation_examples in the observation, and one rejection naming every shape problem."""

    @staticmethod
    def filled(example, objective="Why and what to try.", kinds=None, counts=None):
        """The arguments a delegating role writes from a format example: its own objective, chosen templates."""
        task = copy.deepcopy(example["arguments"]["task_request"])
        task["objective"] = objective
        kinds = kinds or list(example["output_templates"])[:1]
        task["expected_outputs"] = [{**example["output_templates"][k], "min_count": (counts or {}).get(k, 1)}
                                    for k in kinds]
        return {"task_request": task}

    def test_every_delegation_has_a_format_example(self):
        for name in OUTPUTS_BY_ACTION:
            for ids in ({}, {"pool": "p", "candidate": "c", "table": "t"}):
                example = example_delegation(name, evidence_actions=["DIAGNOSE_RISK"], **ids)
                for kind in example["output_templates"]:
                    validate_delegation_arguments(self.filled(example, kinds=[kind]), name)
                with self.assertRaises(ContractError) as caught:       # sent unchanged: both blanks are named
                    validate_delegation_arguments(example["arguments"], name)
                self.assertIn("placeholder", str(caught.exception))
                self.assertIn("output_templates", str(caught.exception))
        self.assertIsNone(example_delegation("PROFILE_MORE"))           # no evidence tool: no example
        compare = example_delegation("TUNE_QUANTIZER", compare_quantizers=True)
        self.assertEqual(sorted(compare["output_templates"]), ["model", "pool", "preview"])
        self.assertNotIn("PREVIEW_POOL", json.dumps(compare["arguments"]))      # the example plans nothing
        validate_delegation_arguments(self.filled(compare, kinds=["pool", "preview"], counts={"preview": 2}),
                                      "TUNE_QUANTIZER")

    def test_examples_use_current_ids_and_are_accepted_once_filled(self):
        runtime = self.runtime()
        observation = runtime.observation()
        tune = observation["delegation_examples"]["TUNE_QUANTIZER"]
        self.assertGreaterEqual(tune["requested_budget"]["tool_calls"], 2)      # a producing tool plus one more call
        result = runtime.execute("coordinator", action("ex0", "TUNE_QUANTIZER", budget=tune["requested_budget"],
                                                       arguments=tune["arguments"]))
        self.assertEqual(result["status"], "REJECTED", result)                  # the format example is not a plan
        result = runtime.execute("coordinator", action("ex1", "TUNE_QUANTIZER", budget=tune["requested_budget"],
                                                       arguments=self.filled(tune)))
        self.assertEqual(result["status"], "DELEGATED", result)
        pid = runtime.execute("quantization_policy", action("ex2", "PROPOSE_CANDIDATE"))["pool_id"]
        pool = {"kind": "pool", "id": pid}
        runtime.execute("quantization_policy", action("ex3", "RETURN", targets=[],
                                                      arguments=report("COMPLETED", [pool])))
        examples = runtime.delegation_examples("coordinator")
        estimate = examples["REQUEST_ESTIMATE"]
        self.assertEqual(estimate["arguments"]["task_request"]["input_refs"], [pool])
        result = runtime.execute("coordinator", action("ex4", "REQUEST_ESTIMATE", budget=estimate["requested_budget"],
                                                       arguments=self.filled(estimate)))
        self.assertEqual(result["status"], "DELEGATED", result)
        self.assertIsNone(runtime.delegation_examples("evaluation"))      # the Evaluation role delegates nothing

    def test_one_rejection_names_every_problem(self):
        bad = {"task_request": {"objective": "x", "input_refs": [{"kind": "pool", "id": "p1"}], "version_policy": "PINNED",
                                "expected_outputs": [{"key": "t", "kind": "cost_table", "min_count": 1,
                                                      "subject_refs": ["p1"]}]},
               "max_local_steps": 0}
        with self.assertRaises(ContractError) as caught:
            validate_delegation_arguments(bad, "REQUEST_ESTIMATE")
        message = str(caught.exception)
        self.assertTrue(message.startswith("3 problems: "), message)
        for part in ("missing ['coverage_policy', 'reuse_policy']", "subject_refs[0] must be an object",
                     "max_local_steps must be a positive integer"):
            self.assertIn(part, message)
        with self.assertRaises(ContractError) as caught:                 # one problem: its plain message
            validate_delegation_arguments({}, "RUN_SEARCH")
        self.assertEqual(str(caught.exception), "arguments: missing ['task_request'], unexpected []")


class ReturnTests(Harness):
    def test_normal_return_reaches_the_parent(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        obs = runtime.observation()
        child = obs["child_task_results"][-1]
        self.assertEqual((child["completion_status"], child["report_source"]), ("COMPLETED", "AGENT"))
        self.assertEqual(child["output_refs"], [{**pool, "current": True}])
        self.assertEqual(obs["child_task_result_index"][0]["report_ref"], child["report_ref"])
        result = runtime.store.get(child["report_ref"])
        self.assertTrue(result["completion_checks"][0]["passed"])
        self.assertEqual(result["output_provenance"][0]["producers"][0]["action"], "PROPOSE_CANDIDATE")
        self.assertEqual(result["resource_usage"]["tool_calls"], 1)
        self.assertEqual(result["termination_reason"], "AGENT_RETURN")
        read = self.act(runtime, "coordinator", "READ_EVIDENCE", targets=[],
                        arguments={"name": f"task_result:{child['task_id']}", "fields": ["completion_status"]})
        self.assertEqual(read["content"], {"completion_status": "COMPLETED"})

    def test_false_completion_is_refused_and_the_task_stays_open(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        candidate = self.search(runtime, pool, min_count=2)
        task, grant = runtime.current_task["id"], copy.deepcopy(runtime.budget.grants)
        for outputs in ([], [candidate]):                                   # none, then one of two
            steps = runtime.state["steps"]
            result = self.act(runtime, "search", "RETURN", targets=[], arguments=report("COMPLETED", outputs))
            self.assertEqual(result["error"], "TASK_INCOMPLETE", result)
            self.assertEqual(runtime.current_task["id"], task)
            self.assertEqual(runtime.state["steps"], steps + 1)             # the rejected RETURN used a step
            self.assertFalse(runtime.budget.grants[task]["closed"])
        self.assertEqual(runtime.budget.grants[task]["used"], grant[task]["used"])
        partial = self.act(runtime, "search", "RETURN", targets=[], arguments=report(
            "PARTIAL", [candidate], [item("NO_FEASIBLE_CANDIDATE")],
            {"action": "REQUEST_COMPILE", "reason": "compile the one found", "refs": [candidate]}))
        self.assertEqual(partial["completion_status"], "PARTIAL", partial)
        self.assertEqual(runtime.current_task["id"], "coordinator")
        self.assertFalse(runtime.state["candidates"][candidate["id"]].get("compile_report"))   # advice only

    def test_status_must_match_the_checks(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        candidate = self.search(runtime, pool)
        cases = [(report("PARTIAL", [candidate]), "TASK_STATUS_INVALID"),        # everything is met
                 (report("BLOCKED", [candidate], [item()]), "TASK_STATUS_INVALID"),
                 (report("BLOCKED", [], []), "TASK_STATUS_INVALID"),               # no BLOCKING reason
                 (report("COMPLETED", [candidate], [item()]), "TASK_INCOMPLETE"),  # a blocker remains
                 (report("COMPLETED", [candidate], nxt={"action": "FULL_EVAL", "reason": "r", "refs": []}),
                  "SCHEMA_INVALID")]                                               # not a Coordinator action
        for arguments, code in cases:
            result = self.act(runtime, "search", "RETURN", targets=[], arguments=arguments)
            self.assertEqual(result["error"], code, arguments)
        self.assertEqual(self.act(runtime, "search", "RETURN", targets=[],
                                  arguments=report("COMPLETED", [candidate]))["completion_status"], "COMPLETED")

    def test_references_and_provenance(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        first = self.search(runtime, pool)
        self.act(runtime, "search", "RETURN", targets=[], arguments=report("COMPLETED", [first]))
        self.act(runtime, "coordinator", "RUN_SEARCH", budget={"tool_calls": 2, "backend_calls": 1},
                 arguments=delegation_args("RUN_SEARCH", inputs=[pool]))
        cases = [({"kind": "candidate", "id": "cfg:none"}, "INVALID_TASK_OUTPUT"),
                 ({"kind": "cost_table", "id": first["id"]}, "INVALID_TASK_OUTPUT"),    # wrong kind
                 (first, "INVALID_TASK_OUTPUT"),                                         # another task's output
                 (pool, "INVALID_TASK_OUTPUT")]                                          # an input, no ALLOW_INPUT
        for ref, code in cases:
            result = self.act(runtime, "search", "RETURN", targets=[], arguments=report("BLOCKED", [ref], [item()]))
            self.assertEqual(result["error"], code, ref)
        result = self.act(runtime, "search", "RETURN", targets=[], arguments=report("BLOCKED", [], [item(refs=[first])]))
        self.assertEqual(result["completion_status"], "BLOCKED")                  # history may back an item

    def test_allow_input_reuse(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        spec = task_request("reuse", [("p", "pool", 1, [], {})], inputs=[pool])
        spec["expected_outputs"][0]["reuse_policy"] = "ALLOW_INPUT"
        self.act(runtime, "coordinator", "TUNE_QUANTIZER", budget={"tool_calls": 1}, arguments={"task_request": spec})
        self.assertTrue(runtime.observation()["task"]["completion_preview"][0]["passed"])
        result = self.act(runtime, "quantization_policy", "RETURN", targets=[], arguments=report("COMPLETED", [pool]))
        self.assertEqual(result["completion_status"], "COMPLETED", result)
        prov = runtime.store.get(result["task_result_ref"])["output_provenance"][0]
        self.assertTrue(prov["reused_input"])

    def test_replay_does_not_report_twice(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        candidate = self.search(runtime, pool)
        proposal = action("ret", "RETURN", targets=[], arguments=report("COMPLETED", [candidate]))
        first = runtime.execute("search", proposal)
        state = copy.deepcopy(runtime.state)
        self.assertEqual(runtime.execute("search", proposal), first)
        self.assertEqual(runtime.state["task_results"], state["task_results"])
        self.assertEqual(runtime.state["task_stack"], state["task_stack"])
        self.assertEqual(runtime.budget.grants, state["grants"])


class BindingTests(Harness):
    """reports/task_handoff_review_20261115.md: a cost table's completeness comes from a bound pool, and a refresh
    table from its one background candidate, both fixed in the TaskRequest before the subtask starts."""

    def setUp(self):
        super().setUp()
        self.mode = "full"
        self.pools = []

    def tools(self):
        from agentic_mpq.demo import demo_pool, demo_table
        from agentic_mpq.problems import pool_id, table_id
        tools = demo_tools()

        def pool(proposal, state):                       # the fixture pool, then a second quantizer's pool
            p = demo_pool()
            if self.pools:
                p["quantizer"] = {**p["quantizer"], "variant": len(self.pools)}
                from agentic_mpq.contracts import digest
                p["quantizer_id"] = "q:" + digest(p["quantizer"])[:16]
                p["pool_id"] = pool_id(p)
            self.pools.append(p["pool_id"])
            return {"status": "SUCCESS", "candidate_pool": p}

        def table(proposal, state):
            t = {k: v for k, v in demo_table().items() if k != "table_id"}
            if self.mode == "missing":                   # an option missing from the returned table altogether
                del t["costs"]["site:main:w2"]["high"]
            elif self.mode == "null":
                t["costs"]["site:main:w2"]["high"] = None
            elif self.mode.startswith("background:"):
                t["background_candidate_id"] = self.mode.split(":", 1)[1]
            t["table_id"] = table_id(t)
            return {"status": "SUCCESS", "cost_table": t}
        tools["PROPOSE_CANDIDATE"].function, tools["USE_BC"].function = pool, table
        return tools

    def runtime(self, config=None, name="run"):
        return Runtime(config or demo_config(), ArtifactStore(self.root / name), self.tools(), SITES,
                       model={"model_id": "test"})

    def table_task(self, runtime, action_name, arguments):
        result = self.act(runtime, "coordinator", action_name, budget={"tool_calls": 3}, arguments=arguments)
        self.assertEqual(result["status"], "DELEGATED", result)
        return runtime.store.get(result["task_request_ref"])

    def returns(self, runtime, table, status="COMPLETED", items=()):
        return self.act(runtime, "evaluation", "RETURN", targets=[], arguments=report(status, [table], items))

    def test_require_known_completeness_comes_from_the_bound_pool(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        request = self.table_task(runtime, "REQUEST_ESTIMATE", delegation_args(
            "REQUEST_ESTIMATE", inputs=[pool], extra={"coverage_policy": "REQUIRE_KNOWN"}))
        self.assertEqual(request["task_spec"]["expected_outputs"][0]["subject_refs"], [pool])
        self.assertEqual(request["runtime_bindings"], [{"key": "out", "ref": pool, "source": "input_refs"}])
        for mode in ("missing", "null"):                  # a vanished option and a null cost are both unknown
            self.mode = mode
            table = {"kind": "cost_table", "id": self.act(runtime, "evaluation", "USE_BC")["table_id"]}
            refused = self.returns(runtime, table)
            self.assertEqual(refused["error"], "TASK_INCOMPLETE", mode)
            self.assertIn("without known costs", refused["message"])
        self.mode = "full"
        table = {"kind": "cost_table", "id": self.act(runtime, "evaluation", "USE_BC")["table_id"]}
        self.assertEqual(self.returns(runtime, table)["completion_status"], "COMPLETED")

    def test_cost_tables_need_one_resolvable_pool(self):
        runtime = self.runtime()
        result = self.act(runtime, "coordinator", "REQUEST_ESTIMATE", budget={"tool_calls": 1},
                          arguments=delegation_args("REQUEST_ESTIMATE"))
        self.assertEqual(result["error"], "SCHEMA_INVALID")          # no pool registered or named
        first = self.pool(runtime)
        second = self.pool(runtime)
        self.assertNotEqual(first, second)
        result = self.act(runtime, "coordinator", "REQUEST_ESTIMATE", budget={"tool_calls": 1},
                          arguments=delegation_args("REQUEST_ESTIMATE", inputs=[first, second]))
        self.assertEqual(result["error"], "SCHEMA_INVALID")          # ambiguous
        request = self.table_task(runtime, "REQUEST_ESTIMATE", delegation_args("REQUEST_ESTIMATE"))
        self.assertEqual(request["runtime_bindings"][0]["source"], "active_pool")
        self.assertEqual(request["task_spec"]["expected_outputs"][0]["subject_refs"], [second])

    def test_refresh_tables_are_bound_to_their_background_candidate(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        first = self.search(runtime, pool, budget={"tool_calls": 6, "backend_calls": 2})
        self.act(runtime, "search", "REQUEST_ESTIMATE", budget={"tool_calls": 1},
                 arguments=delegation_args("REQUEST_ESTIMATE", inputs=[pool]))
        self.act(runtime, "evaluation", "USE_BC")              # the refreshed fixture costs: another allocation
        self.act(runtime, "evaluation", "RETURN", targets=[], arguments=return_report(runtime.observation()))
        other = {"kind": "candidate", "id": self.act(runtime, "search", "RUN_SEARCH_BACKEND")["candidate_id"]}
        self.act(runtime, "search", "RETURN", targets=[], arguments=return_report(runtime.observation()))
        self.assertNotEqual(first, other)
        result = self.act(runtime, "coordinator", "REQUEST_REFRESH", budget={"tool_calls": 1},
                          arguments=delegation_args("REQUEST_REFRESH", inputs=[first, other, pool]))
        self.assertEqual(result["error"], "SCHEMA_INVALID")          # which background?
        request = self.table_task(runtime, "REQUEST_REFRESH", delegation_args("REQUEST_REFRESH", inputs=[first, pool]))
        self.assertEqual(request["task_spec"]["expected_outputs"][0]["subject_refs"], [pool, first])
        for mode, code in (("full", "TASK_INCOMPLETE"),                       # a plain table
                           (f"background:{other['id']}", "TASK_INCOMPLETE"),  # another candidate's refresh
                           ):
            self.mode = mode
            table = {"kind": "cost_table", "id": self.act(runtime, "evaluation", "USE_BC")["table_id"]}
            refused = self.returns(runtime, table)
            self.assertEqual(refused["error"], code, mode)
            self.assertIn("background candidate", refused["message"])
        self.mode = f"background:{first['id']}"
        table = {"kind": "cost_table", "id": self.act(runtime, "evaluation", "USE_BC")["table_id"]}
        self.assertEqual(self.returns(runtime, table)["completion_status"], "COMPLETED")


class NestingAndBudgetTests(Harness):
    def test_nested_reports_go_to_the_direct_parent(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        self.search(runtime, pool, budget={"tool_calls": 6, "backend_calls": 2})
        self.act(runtime, "search", "REQUEST_ESTIMATE", budget={"tool_calls": 1},
                 arguments=delegation_args("REQUEST_ESTIMATE", inputs=[pool], subjects=[pool]))
        table = {"kind": "cost_table", "id": self.act(runtime, "evaluation", "USE_BC")["table_id"]}
        done = self.act(runtime, "evaluation", "RETURN", targets=[], arguments=report("COMPLETED", [table]))
        self.assertEqual(done["completion_status"], "COMPLETED")
        search_view = runtime.observation()
        self.assertEqual(search_view["agent_role"], "search")
        self.assertEqual(search_view["child_task_results"][-1]["output_refs"][0]["id"], table["id"])
        second = self.act(runtime, "search", "RUN_SEARCH_BACKEND")
        cand = {"kind": "candidate", "id": second["candidate_id"]}
        # the search task's outputs include its child's table (it may also deliver it, but RUN_SEARCH asks candidates)
        self.assertIn(table, [{k: r[k] for k in ("kind", "id")} for r in runtime.observation()["task"]["outputs"]])
        result = self.act(runtime, "search", "RETURN", targets=[], arguments=report("COMPLETED", [cand]))
        top = runtime.observation()
        self.assertEqual([r["delegated_action"] for r in top["child_task_results"]], ["TUNE_QUANTIZER", "RUN_SEARCH"])
        search_result = runtime.store.get(result["task_result_ref"])
        self.assertEqual(search_result["child_task_results"][0]["completion_status"], "COMPLETED")
        # the child's tool use is charged once, to every grant above it
        self.assertEqual(runtime.budget.grants["global"]["used"]["tool_calls"], 4)
        self.assertEqual(search_result["resource_usage"]["tool_calls"], 3)
        self.assertEqual(runtime.budget.grants["global"]["reserved"]["tool_calls"], 0)

    def test_tool_responses_stay_with_the_asking_task(self):
        script = []
        runtime = self.runtime()

        def step(role, proposal):
            script.append({"role": role, "proposal": proposal})
        step("coordinator", action("d", "TUNE_QUANTIZER", budget={"tool_calls": 1},
                                   arguments=delegation_args("TUNE_QUANTIZER")))
        step("quantization_policy", action("p", "PROPOSE_CANDIDATE"))
        step("quantization_policy", lambda obs: action("r", "RETURN", targets=[], arguments=return_report(obs)))
        step("coordinator", action("s", "STOP", targets=[]))

        class Recording(MockBackend):
            def record_result(self, role, proposal, result, *, task_id=None):
                super().record_result(role, proposal, result, task_id=task_id)
                self.results[-1]["task_id"] = task_id
        backend = Recording(script)
        runtime.run(backend)
        returned = next(r for r in backend.results if r["proposal"]["action"] == "RETURN")
        self.assertEqual((returned["role"], returned["task_id"]), ("quantization_policy", "task:d"))
        self.assertEqual(returned["result"]["completion_status"], "COMPLETED")


class TerminationTests(Harness):
    def test_local_step_limit_writes_the_report_without_the_agent(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        arguments = delegation_args("RUN_SEARCH", inputs=[pool], max_local_steps=1)
        self.act(runtime, "coordinator", "RUN_SEARCH", budget={"tool_calls": 2, "backend_calls": 1}, arguments=arguments)
        found = self.act(runtime, "search", "RUN_SEARCH_BACKEND")
        backend = MockBackend([{"role": "coordinator", "proposal": action("stop", "STOP", targets=[])}])
        runtime.run(backend)                       # the search task is at its limit: the Runtime ends it
        self.assertEqual(backend.position, 1)      # no proposal was asked of the search role
        result = next(iter(r for r in runtime.state["task_results"].values() if r["role"] == "search"))
        self.assertEqual((result["report_source"], result["termination_reason"], result["completion_status"]),
                         ("RUNTIME", "LOCAL_STEP_LIMIT", "COMPLETED"))
        self.assertEqual(result["output_refs"], [{"kind": "candidate", "id": found["candidate_id"]}])
        codes = [i["code"] for i in result["unresolved_items"]]
        self.assertIn("LOCAL_STEP_LIMIT", codes)

    def test_hard_stop_reports_every_open_task_innermost_first(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        self.search(runtime, pool, budget={"tool_calls": 6, "backend_calls": 2})
        self.act(runtime, "search", "REQUEST_ESTIMATE", budget={"tool_calls": 1},
                 arguments=delegation_args("REQUEST_ESTIMATE", inputs=[pool]))
        runtime.hard_stop("MAX_STEPS")
        self.assertEqual(runtime.state["status"], "MAX_STEPS")
        self.assertEqual(len(runtime.state["task_stack"]), 1)
        ended = sorted((r["finished_step"], r["role"], r["completion_status"], r["termination_reason"])
                       for r in runtime.state["task_results"].values() if r["report_source"] == "RUNTIME")
        self.assertEqual([e[1] for e in ended], ["evaluation", "search"])
        self.assertEqual(ended[0][2:], ("BLOCKED", "MAX_STEPS"))
        self.assertEqual(ended[1][2:], ("COMPLETED", "MAX_STEPS"))          # the search found its candidate
        search = runtime.store.get(next(r["report_ref"] for r in runtime.state["task_results"].values()
                                        if r["role"] == "search"))
        self.assertEqual(search["child_task_results"][0]["completion_status"], "BLOCKED")
        self.assertTrue(all(g["closed"] for k, g in runtime.budget.grants.items() if k != "global"))
        with self.assertRaises(ContractError):
            runtime.execute("coordinator", action("after", "STOP", targets=[]))

    def test_llm_budget_end_has_a_runtime_report(self):
        from test_variants_budget import LLMBudgetTests, act
        case = LLMBudgetTests("test_a_subtask_without_llm_budget_ends_and_the_run_continues")
        case.setUp()
        self.addCleanup(case.temp.cleanup)
        _, state, _, _ = case.run_plan({"coordinator": [act("TUNE_QUANTIZER", budget={"tool_calls": 1}),
                                                        act("STOP", targets=[])],
                                        "quantization_policy": [act("NONE")] * 3},
                                       full_cost_roles={"quantization_policy"})
        result = next(iter(state["task_results"].values()))
        self.assertEqual((result["report_source"], result["termination_reason"], result["completion_status"]),
                         ("RUNTIME", "LLM_BUDGET_EXHAUSTED", "BLOCKED"))


class PersistenceTests(Harness):
    def test_reports_survive_many_events_and_resume(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        for i in range(5):                                          # many later events
            self.act(runtime, "coordinator", "READ_EVIDENCE", targets=[], arguments={"name": "task_result:task:a1"})
        obs = runtime.observation()
        self.assertEqual(len(obs["child_task_result_index"]), 1)
        self.assertEqual(obs["child_task_results"][0]["output_refs"][0]["id"], pool["id"])
        self.search(runtime, pool)
        resumed = Runtime.resume(runtime.store, demo_tools(), SITES)
        result = resumed.execute("search", returning(resumed, action("r", "RETURN")))
        self.assertEqual(result["completion_status"], "COMPLETED", result)
        self.assertEqual(len(resumed.observation()["child_task_result_index"]), 2)

    def test_old_runs_need_an_explicit_migration(self):
        runtime = self.runtime()
        pool = self.pool(runtime)
        state = json.loads((runtime.store.root / "state.json").read_text())
        for key in ("task_protocol", "task_requests", "task_results", "artifacts", "task_lineage"):
            state.pop(key)
        runtime.store.write("state.json", state)
        with self.assertRaises(ContractError) as caught:
            Runtime.resume(runtime.store, demo_tools(), SITES)
        self.assertEqual(caught.exception.code, "LEGACY_RUN")
        migrated = Runtime.resume(runtime.store, demo_tools(), SITES, migrate_legacy_tasks=True)
        self.assertEqual(migrated.state["legacy_tasks"], {"task:a1": "LEGACY_UNSPECIFIED"})
        self.assertEqual(migrated.state["task_results"], {})               # no invented completion
        record = migrated.state["artifacts"][f"pool:{pool['id']}"]
        self.assertEqual((record["producers"], record["legacy"]), ([], True))
        # the legacy pool is usable as an input, never as a new task's output
        migrated.execute("coordinator", action("t", "TUNE_QUANTIZER", budget={"tool_calls": 1},
                                               arguments=delegation_args("TUNE_QUANTIZER", inputs=[pool])))
        result = migrated.execute("quantization_policy", action("r", "RETURN", targets=[],
                                                                arguments=report("BLOCKED", [pool], [item()])))
        self.assertEqual(result["error"], "INVALID_TASK_OUTPUT")

    def test_active_old_subtasks_are_not_continued(self):
        runtime = self.runtime()
        self.act(runtime, "coordinator", "TUNE_QUANTIZER", budget={"tool_calls": 1},
                 arguments=delegation_args("TUNE_QUANTIZER"))
        state = json.loads((runtime.store.root / "state.json").read_text())
        state.pop("task_protocol")
        runtime.store.write("state.json", state)
        with self.assertRaises(ContractError) as caught:
            Runtime.resume(runtime.store, demo_tools(), SITES, migrate_legacy_tasks=True)
        self.assertEqual(caught.exception.code, "LEGACY_TASKS_ACTIVE")


@unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
class VersionAndValidationTests(unittest.TestCase):
    """Real-tool adapters with fake workers: OS+ versions, null costs, validation binding."""

    def cnn(self):
        import test_cnn_tools as t
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        context = t.make_context(root / "context")
        worker = self.worker = t.FakeWorker()
        store = ArtifactStore(root / "run")
        runtime = Runtime(context.experiment_config(point="knee"), store,
                          t.make_tools(context, store.root, worker, gpu_worker=worker),
                          set(context.allocation_sites), model={"model_id": "test"})
        return runtime, t

    def test_pinned_tasks_cannot_transform_and_transforms_deliver_the_new_version(self):
        runtime, t = self.cnn()
        def run(role, name, i, budget=None, **kw):
            if budget is not None and runtime.timed:          # subtasks need tool time (unused time returns)
                budget = {**budget, "tool_seconds": runtime.budget.remaining(runtime.current_task["grant"])["tool_seconds"]}
            return runtime.execute(role, t.proposal(name, action_id=f"v{i}", budget=budget, **kw))
        run("coordinator", "TUNE_QUANTIZER", 1, budget={"tool_calls": 2}, arguments=delegation_args("TUNE_QUANTIZER"))
        old_pool = run("quantization_policy", "PROPOSE_CANDIDATE", 2)["pool_id"]
        self.assertNotIn("OS_PLUS", runtime.allowed_actions())                   # not offered while PINNED
        calls, left = len(self.worker.calls), runtime.budget.remaining(runtime.current_task["grant"])
        pinned = run("quantization_policy", "OS_PLUS", 3, targets=["site:main:w1"])
        self.assertEqual(pinned["error"], "VERSION_PINNED")
        self.assertIn("ALLOW_MODEL_TRANSFORM; nothing ran or was charged", pinned["message"])
        self.assertEqual(len(self.worker.calls), calls)                          # no export, search or apply
        self.assertEqual(runtime.budget.remaining(runtime.current_task["grant"]), left)
        self.assertEqual(runtime.state["versions"]["model"], "m0")
        run("quantization_policy", "RETURN", 4, targets=[], arguments=report("COMPLETED", [{"kind": "pool", "id": old_pool}]))
        old = {"kind": "pool", "id": old_pool}
        spec = task_request("OS+ and a pool of the new model", [("model", "model", 1, [], {}), ("pool", "pool", 1, [], {})],
                            version_policy="ALLOW_MODEL_TRANSFORM")
        run("coordinator", "TUNE_QUANTIZER", 5, budget={"tool_calls": 3}, arguments={"task_request": spec})
        self.assertIn("OS_PLUS", runtime.allowed_actions())
        transformed = run("quantization_policy", "OS_PLUS", 6, targets=["site:main:w1"])
        self.assertEqual(transformed["status"], "SUCCESS", transformed)
        version = transformed["model_version"]
        stale = run("quantization_policy", "RETURN", 7, targets=[], arguments=report("PARTIAL", [old], [item()]))
        self.assertEqual(stale["error"], "INVALID_TASK_OUTPUT")             # and an earlier model's pool
        new_pool = run("quantization_policy", "PROPOSE_CANDIDATE", 8, arguments={
            "activation": {"range_method": "MINMAX", "calibration_samples": 256}})["pool_id"]
        done = run("quantization_policy", "RETURN", 9, targets=[], arguments=report(
            "COMPLETED", [{"kind": "model", "id": version}, {"kind": "pool", "id": new_pool}]))
        self.assertEqual(done["completion_status"], "COMPLETED", done)
        result = runtime.store.get(done["task_result_ref"])
        self.assertEqual(result["versions_at_end"]["model"], version)
        self.assertNotEqual(result["versions_at_start"]["model"], version)

    def test_validation_must_be_the_requested_dynamic_measurement(self):
        import test_moe_tools as m
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        context = m.make_context(root / "context")
        worker = m.FakeMoEWorker(drop={"L0.E0.gate_proj"})
        store = ArtifactStore(root / "run")
        config = context.experiment_config(point="knee")
        runtime = Runtime(config, store, m.moe_tools.moe_tools(context, store.root, worker, max_solver_seconds=30),
                          set(context.allocation_sites), model={"model_id": "test"})
        n = [0]

        def run(role, name, budget=None, **kw):
            n[0] += 1
            p = m.proposal(name, action_id=f"m{n[0]}", **kw)
            if budget is not None:
                budget = {**budget, "tool_seconds": runtime.budget.remaining(runtime.current_task["grant"])["tool_seconds"]}
                p["requested_budget"] = budget
            return runtime.execute(role, p)
        run("coordinator", "TUNE_QUANTIZER", budget={"tool_calls": 1}, arguments=delegation_args("TUNE_QUANTIZER"))
        pool = {"kind": "pool", "id": run("quantization_policy", "PROPOSE_CANDIDATE")["pool_id"]}
        run("quantization_policy", "RETURN", targets=[], arguments=report("COMPLETED", [pool]))
        # null costs: REQUIRE_KNOWN is unmet, ALLOW_UNKNOWN is met but must be reported
        known = delegation_args("REQUEST_ESTIMATE", inputs=[pool], subjects=[pool],
                                extra={"coverage_policy": "REQUIRE_KNOWN"})
        run("coordinator", "REQUEST_ESTIMATE", budget={"tool_calls": 1}, arguments=known)
        table = {"kind": "cost_table", "id": run("evaluation", "USE_BC", arguments={"calibration_samples": 4})["table_id"]}
        self.assertEqual(run("evaluation", "RETURN", targets=[], arguments=report("COMPLETED", [table]))["error"],
                         "TASK_INCOMPLETE")
        self.assertEqual(run("evaluation", "RETURN", targets=[],
                             arguments=report("PARTIAL", [table], [item("MISSING_COST", refs=[table])]))["status"],
                         "RETURNED")
        unknown_ok = delegation_args("REQUEST_ESTIMATE", inputs=[pool], subjects=[pool])
        run("coordinator", "REQUEST_ESTIMATE", budget={"tool_calls": 1}, arguments=unknown_ok)
        again = {"kind": "cost_table", "id": run("evaluation", "USE_BC", arguments={"calibration_samples": 4})["table_id"]}
        self.assertEqual(run("evaluation", "RETURN", targets=[], arguments=report("COMPLETED", [again]))["error"],
                         "TASK_INCOMPLETE")                                  # the unknowns are not listed
        done = run("evaluation", "RETURN", targets=[], arguments=report(
            "COMPLETED", [again], [item("MISSING_COST", "LIMITATION", refs=[again])]))
        self.assertEqual(done["completion_status"], "COMPLETED", done)

    def test_fixed_route_diagnostics_never_count_as_validation(self):
        import test_moe_tools as m
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        context = m.make_context(root / "context")
        store = ArtifactStore(root / "run")
        runtime = Runtime(context.experiment_config(point="knee", variant="SINGLE_AGENT"), store,
                          m.moe_tools.moe_tools(context, store.root, m.FakeMoEWorker(), max_solver_seconds=30),
                          set(context.allocation_sites), model={"model_id": "test"})
        n = [0]

        def run(name, **kw):
            n[0] += 1
            return runtime.execute("coordinator", m.proposal(name, action_id=f"f{n[0]}", **kw))
        run("PROPOSE_CANDIDATE")
        table = run("USE_BC", arguments={"calibration_samples": 4})["table_id"]
        first = run("SOLVE_MILP", arguments={"cost_table_id": table})["candidate_id"]
        second = run("SOLVE_MILP", arguments={"cost_table_id": table, "exclude_candidate_ids": [first]})["candidate_id"]
        for cid in (first, second):
            run("REQUEST_COMPILE", arguments={"candidate_id": cid})
        diagnostic = run("CONDITIONAL_EVAL", arguments={"candidate_id": first})          # FIXED_REFERENCE
        run("FULL_EVAL", arguments={"candidate_id": second})                              # DYNAMIC_SELF
        evidence = {"kind": "evidence", "id": runtime.state["evidence"][diagnostic["evidence_name"]]}
        wrong = {"kind": "validation", "id": runtime.state["candidates"][second]["quality_ref"]}
        req = {"key": "v", "kind": "validation", "min_count": 1, "subject_refs": [{"kind": "candidate", "id": first}],
               "reuse_policy": "TASK_OUTPUT"}
        task = {"id": "coordinator", "targets": list(context.allocation_sites),
                "task_spec": {"input_refs": [{"kind": "candidate", "id": first}], "expected_outputs": [req]}}
        check = runtime._check_requirement(task, req, [evidence, wrong])
        self.assertFalse(check["passed"])            # the diagnostic is not a validation, the measurement is another's
        self.assertIn("measures another candidate", " ".join(check["reasons"]))
        run("FULL_EVAL", arguments={"candidate_id": first})
        right = {"kind": "validation", "id": runtime.state["candidates"][first]["quality_ref"]}
        self.assertTrue(runtime._check_requirement(task, req, [evidence, wrong, right])["passed"])


class RulePolicyVariantTests(Harness):
    def test_rule_reports_follow_the_checks_in_every_variant(self):
        for variant in ("FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"):
            with self.subTest(variant=variant):
                config = demo_config()
                config["variant"] = variant
                runtime = self.runtime(config, name=f"run_{variant}")
                runtime.run(RulePolicy(estimators=("SYNTHETIC_FIXTURE",), calibration_samples=4))
                results = runtime.state["task_results"]
                if variant == "SINGLE_AGENT":
                    self.assertEqual(results, {})                     # no local RETURN, no invented subtasks
                for result in results.values():
                    full = runtime.store.get(result["report_ref"])
                    passed = all(c["passed"] for c in full["completion_checks"])
                    self.assertEqual(result["completion_status"] == "COMPLETED", passed, full["completion_checks"])


if __name__ == "__main__":
    unittest.main()
