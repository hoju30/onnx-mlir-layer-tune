"""READ_CONTEXT and target scope refs (shared/context_budget.md sections 4, 5 and 10): every omitted item can be
read back, pages neither repeat nor lose items, null / left out / not expanded stay distinct, cursors go stale with
their index, and a scope ref expands to exactly the current task's targets."""
import json
from pathlib import Path
import tempfile
import unittest

from context_helpers import DemoRun, compact, gappy_table
from handoff import delegation_args

from agentic_mpq.backend import BackendError, OpenRouterBackend, _basic_action
from agentic_mpq.context import ContextReader
from agentic_mpq.contracts import ContractError
from agentic_mpq.runtime import Tool
from agentic_mpq.demo import demo_tools
from test_task_handoff import report


class Temp(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)


class ReadTests(Temp):
    def setUp(self):
        super().setUp()
        self.run = DemoRun(self.root, context=compact(), gaps=True)
        self.pool = self.run.pool()
        self.table = self.run.table_task(self.pool)

    def pages(self, role, **arguments):
        items, cursor, seen = [], None, 0
        while True:
            page = self.run.read(role, **arguments, **({"cursor": cursor} if cursor else {}))
            self.assertEqual(page["status"], "SUCCESS", page)
            items += page["items"]
            seen += 1
            if not page["has_more"]:
                self.assertIsNone(page["next_cursor"])
                return items, page, seen
            cursor = page["next_cursor"]

    def test_table_rows_page_back_exactly_with_null_and_missing_options_distinct(self):
        items, last, pages = self.pages("evaluation", resource="cost_tables", id=self.table,
                                        fields=["costs", "missing_options"], limit=1)
        self.assertEqual(pages, 2)
        self.assertEqual([i["site"] for i in items], ["site:main:w1", "site:main:w2"])   # no repeat, no loss
        stored = gappy_table()["costs"]
        self.assertEqual({i["site"]: i["costs"] for i in items}, stored)                # exact values
        rows = {i["site"]: i for i in items}
        self.assertEqual(rows["site:main:w1"]["missing_options"], ["high"])             # left out of the row
        self.assertIsNone(rows["site:main:w2"]["costs"]["high"])                        # stored null: unknown
        self.assertEqual(rows["site:main:w2"]["missing_options"], [])
        self.assertEqual(last["total_count"], 2)
        self.assertFalse(last["object"]["coverage"]["complete"])
        narrow = self.run.read("evaluation", resource="cost_tables", id=self.table, fields=["missing_options"])
        self.assertTrue(all("costs" not in i for i in narrow["items"]))                 # not expanded, not null
        self.assertEqual(narrow["object"]["expanded_fields"], ["missing_options"])
        one = self.run.read("evaluation", resource="cost_tables", id=self.table, sites=["site:main:w2"])
        self.assertEqual([i["site"] for i in one["items"]], ["site:main:w2"])

    def test_pools_candidates_indexes_and_targets_are_readable(self):
        pool = self.run.read("evaluation", resource="candidate_pools", id=self.pool["id"], fields=["options", "quantizer"])
        self.assertEqual(len(pool["items"]), 2)
        self.assertEqual([o["id"] for o in pool["items"][0]["options"]], ["low", "high"])
        self.assertIn("quantizer", pool["object"])
        index = self.run.read("evaluation", resource="cost_tables")
        self.assertEqual([i["table_id"] for i in index["items"]], [self.table])
        scope = self.run.runtime.observation()["target_scope"]["ref"]
        targets, _, pages = self.pages("evaluation", resource="targets", id=scope, limit=1)
        self.assertEqual((sorted(targets), pages), (sorted(self.run.runtime.current_task["targets"]), 2))
        results, _, _ = self.pages("evaluation", resource="task_results")
        self.assertEqual([r["completion_status"] for r in results], ["COMPLETED"])
        task_id = results[0]["task_id"]
        one = self.run.read("evaluation", resource="task_results", id=task_id, fields=["completion_status"])
        self.assertEqual(one["object"]["content"], {"completion_status": "COMPLETED"})
        evidence = self.run.read("evaluation", resource="evidence_index", fields=[])
        self.assertEqual([i["name"] for i in evidence["items"]], [f"task_result:{task_id}"])
        self.assertNotIn("summary", evidence["items"][0])

    def test_candidate_allocations_page_by_site(self):
        self.run.act("evaluation", "RETURN", targets=[], arguments=report(
            "COMPLETED", [{"kind": "cost_table", "id": self.table}], [
                {"code": "MISSING_COST", "severity": "LIMITATION", "message": "unknown",
                 "refs": [{"kind": "cost_table", "id": self.table}]}]))
        self.run.runtime.state["cost_tables"].clear()        # the demo search reads the latest table: use its own
        self.run.act("coordinator", "RUN_SEARCH", budget={"tool_calls": 2, "backend_calls": 1},
                     arguments=delegation_args("RUN_SEARCH", inputs=[self.pool]))
        candidate = self.run.act("search", "RUN_SEARCH_BACKEND")["candidate_id"]
        items, last, _ = self.pages("search", resource="candidates", id=candidate, limit=1)
        self.assertEqual({i["site"]: i["choice"] for i in items},
                         self.run.runtime.state["candidates"][candidate]["allocation"])
        index = self.run.read("search", resource="candidates")
        self.assertEqual(index["object"]["aggregates"]["uncompiled"], 1)
        self.assertNotIn("allocation", index["items"][0])

    def test_cursors_go_stale_when_the_index_changes(self):
        self.run.act("evaluation", "RETURN", targets=[], arguments=report("PARTIAL", [{"kind": "cost_table", "id": self.table}],
                                                                          [{"code": "MISSING_COST", "severity": "BLOCKING",
                                                                            "message": "unknown", "refs": []}]))
        first = self.run.read("coordinator", resource="evidence_index", limit=1)
        self.assertTrue(first["has_more"])
        self.run.pool()                                      # one more task result enters the index
        stale = self.run.read("coordinator", resource="evidence_index", limit=1, cursor=first["next_cursor"])
        self.assertEqual(stale["error"], "STALE_CURSOR")
        bad = self.run.read("coordinator", resource="evidence_index", cursor="cur:bm90LWEtY3Vyc29y")
        self.assertEqual(bad["error"], "SCHEMA_INVALID")
        other_query = self.run.read("coordinator", resource="task_results", cursor=first["next_cursor"])
        self.assertEqual(other_query["error"], "STALE_CURSOR")                        # bound to its own query

    def test_reads_use_a_step_but_no_tool_budget(self):
        runtime = self.run.runtime
        steps, used = runtime.state["steps"], dict(runtime.budget.grants["global"]["used"])
        self.assertEqual(self.run.read("evaluation", resource="cost_tables")["status"], "SUCCESS")
        self.assertEqual(runtime.state["steps"], steps + 1)
        self.assertEqual(runtime.budget.grants["global"]["used"], used)
        refused = self.run.act("evaluation", "READ_CONTEXT", arguments={"resource": "cost_tables"})   # targets set
        self.assertEqual(refused["error"], "SCHEMA_INVALID")
        self.run.act("evaluation", "RETURN", targets=[], arguments=report(
            "PARTIAL", [{"kind": "cost_table", "id": self.table}],
            [{"code": "MISSING_COST", "severity": "BLOCKING", "message": "unknown", "refs": []}]))
        for arguments, code in (({"resource": "graph"}, "SCHEMA_INVALID"), ({"resource": "targets"}, "SCHEMA_INVALID"),
                                ({"resource": "cost_tables", "id": "table:none"}, "INVALID_TARGET"),
                                ({"resource": "cost_tables", "id": self.table, "sites": ["site:none"]}, "INVALID_TARGET"),
                                ({"resource": "cost_tables", "id": self.table, "fields": ["sql"]}, "SCHEMA_INVALID"),
                                ({"resource": "cost_tables", "limit": 65}, "SCHEMA_INVALID")):
            self.assertEqual(self.run.read("coordinator", **arguments)["error"], code, arguments)


class LimitTests(Temp):
    def test_an_item_over_the_limit_is_refused_with_a_hint_never_cut(self):
        run = DemoRun(self.root, context=compact(max_tool_result_characters=900), gaps=True)
        pool = run.pool()
        table = run.table_task(pool)
        refused = run.read("evaluation", resource="cost_tables", id=table, fields=["costs", "interactions"])
        self.assertEqual(refused["error"], "CONTEXT_READ_TOO_LARGE")
        self.assertIn("restrict with sites or fields", refused["message"])
        evidence = run.act("evaluation", "READ_EVIDENCE", targets=[], arguments={
            "name": next(iter(run.runtime.state["evidence_index"]))})
        self.assertEqual(evidence["error"], "EVIDENCE_TOO_LARGE")                       # the same limit
        self.assertIn("over 900 characters", run.runtime.observation()["action_guide"]["READ_EVIDENCE"])

    def test_a_read_evidence_answer_is_checked_whole_and_never_projected(self):
        """Review 2026-11-16 item 3: content under the limit, content plus source over it: refused with a usable
        hint, never SUCCESS with the content replaced by omitted_characters."""
        limit, trace = 12_000, []
        tools = demo_tools()
        def diagnose(proposal, state):
            return {"status": "SUCCESS", "source": "SYNTHETIC_FIXTURE", "summary": {"note": "fixture"},
                    "sites": {"site:main:w1": {"trace": list(trace), "mean": 0.5},
                              "site:main:w2": {"trace": [0.25], "mean": 0.25}}}
        tools["DIAGNOSE_RISK"] = Tool(diagnose, {"tool_calls": 1}, "SYNTHETIC_DEMO", description="fixture evidence")
        tools["DIAGNOSE_RISK"].commit = "evidence"
        # a trace whose filtered content is just under the limit (about 989 values), as in the review
        while len(json.dumps({"sites": {"site:main:w1": {"trace": trace + [0.123456789]}}})) < limit - 60:
            trace.append(0.123456789)
        run = DemoRun(self.root, context=compact(max_tool_result_characters=limit), tools=tools, variant="SINGLE_AGENT")
        name = run.act("coordinator", "DIAGNOSE_RISK")["evidence_name"]
        arguments = {"name": name, "sites": ["site:main:w1"], "fields": ["trace"]}
        content = {"sites": {"site:main:w1": {"trace": trace}}}
        self.assertLess(len(json.dumps(content)), limit)                    # the content alone fits
        refused = run.act("coordinator", "READ_EVIDENCE", targets=[], arguments=arguments)
        self.assertEqual(refused["error"], "EVIDENCE_TOO_LARGE", refused)
        self.assertIn(f"content {len(json.dumps(content))}", refused["message"])
        self.assertIn("Not even one row fits", refused["message"])
        self.assertIn("evidence_index", refused["message"])                  # where the rows page
        small = run.act("coordinator", "READ_EVIDENCE", targets=[], arguments={**arguments, "fields": ["mean"]})
        self.assertEqual(small["content"]["sites"]["site:main:w1"], {"mean": 0.5})
        self.assertIs(run.runtime.tool_reply(small, None, "READ_EVIDENCE"), small)       # delivered as read
        both = run.act("coordinator", "READ_EVIDENCE", targets=[], arguments={"name": name, "fields": ["trace"]})
        self.assertEqual(both["error"], "EVIDENCE_TOO_LARGE")
        self.assertIn("2 site rows are selected", both["message"])
        self.assertIn("about 1 of the smallest fit", both["message"])
        over = {"status": "SUCCESS", "evidence_name": name, "content": content, "source": {"pad": "x" * 400}}
        with self.assertRaises(Exception) as caught:                         # a successful read is never cut
            run.runtime.tool_reply(over, None, "READ_EVIDENCE")
        self.assertEqual(getattr(caught.exception, "code", None), "CONTEXT_READ_TOO_LARGE")
        self.assertIn("omitted_characters", json.dumps(run.runtime.tool_reply(over, None, "USE_BC")))  # other tools

    def test_every_read_context_answer_fits_its_limit_exactly(self):
        run = DemoRun(self.root, context=compact(), gaps=True)
        table = run.table_task(run.pool())
        reader = ContextReader(run.runtime)
        for limit in range(700, 1300, 3):
            reader.settings = {**run.runtime.context, "max_tool_result_characters": limit}
            for page_size in (1, 2):
                try:
                    answer = reader.read({"resource": "cost_tables", "id": table, "limit": page_size,
                                          "fields": ["costs", "missing_options"]})
                except ContractError as error:
                    self.assertEqual(error.code, "CONTEXT_READ_TOO_LARGE")
                    continue
                self.assertLessEqual(len(json.dumps(answer)), limit, (limit, page_size))
                self.assertGreaterEqual(answer["returned"], 1)

    def test_full_mode_offers_the_same_reads(self):
        run = DemoRun(self.root, name="full")
        pool = run.pool()
        index = run.read("coordinator", resource="candidate_pools")
        self.assertEqual([i["pool_id"] for i in index["items"]], [pool["id"]])


class ScopeTests(Temp):
    def setUp(self):
        super().setUp()
        self.seen = []
        tools = demo_tools()
        original = tools["PROPOSE_CANDIDATE"].function

        def capture(proposal, state):
            self.seen.append(proposal["targets"])
            return original(proposal, state)
        tools["PROPOSE_CANDIDATE"].function = capture
        self.run = DemoRun(self.root, context=compact(), tools=tools)

    def proposal(self, name, ref, **fields):
        return {"action": name, "targets": [], "target_scope_ref": ref, "arguments": fields.pop("arguments", {}),
                "reason_codes": ["T"], "evidence_refs": [], "requested_budget": fields.pop("budget", {}),
                "on_failure": "KEEP_INCUMBENT", **fields}

    def test_a_scope_ref_expands_to_the_task_targets_before_tools_run(self):
        runtime = self.run.runtime
        ref = runtime.observation()["target_scope"]["ref"]
        delegated = self.run.raw("coordinator", self.proposal("TUNE_QUANTIZER", ref, budget={"tool_calls": 1},
                                                              arguments=delegation_args("TUNE_QUANTIZER")))
        self.assertEqual(delegated["status"], "DELEGATED", delegated)
        event = runtime.state["events"][-1]
        self.assertEqual((event["target_scope"]["ref"], event["target_scope"]["resolved_count"]), (ref, 2))
        self.assertEqual(runtime.store.get(event["target_scope"]["targets_ref"]), ["site:main:w1", "site:main:w2"])
        original = runtime.store.get(event["proposal_ref"])
        self.assertEqual((original["targets"], original["target_scope_ref"]), ([], ref))   # saved as proposed
        request = runtime.store.get(delegated["task_request_ref"])
        self.assertEqual(sorted(request["targets"]), ["site:main:w1", "site:main:w2"])  # explicit in the contract
        child = runtime.observation()["target_scope"]["ref"]
        self.assertNotEqual(child, ref)
        made = self.run.raw("quantization_policy", self.proposal("PROPOSE_CANDIDATE", child))
        self.assertEqual(made["status"], "SUCCESS", made)
        self.assertEqual(sorted(self.seen[-1]), ["site:main:w1", "site:main:w2"])      # the tool got explicit ids
        # the parent's scope is not the child's
        foreign = self.run.raw("quantization_policy", self.proposal("PROPOSE_CANDIDATE", ref))
        self.assertEqual(foreign["error"], "TARGET_OUT_OF_SCOPE")

    def test_replays_follow_the_original_proposal_and_bad_scopes_are_refused(self):
        runtime = self.run.runtime
        ref = runtime.observation()["target_scope"]["ref"]
        stop_like = self.proposal("READ_CONTEXT", ref, arguments={"resource": "cost_tables"})
        stop_like["action_id"] = "replayed"
        first = runtime.execute("coordinator", stop_like)
        self.assertEqual(first["error"], "SCHEMA_INVALID")       # READ_CONTEXT takes no targets: the expanded list
        steps = runtime.state["steps"]
        self.assertEqual(runtime.execute("coordinator", stop_like), first)          # replay: same answer, no step
        self.assertEqual(runtime.state["steps"], steps)
        listed = self.proposal("TUNE_QUANTIZER", ref, budget={"tool_calls": 1}, arguments=delegation_args("TUNE_QUANTIZER"))
        listed["targets"] = ["site:main:w1"]
        self.assertEqual(self.run.raw("coordinator", listed)["error"], "SCHEMA_INVALID")
        unknown = self.proposal("TUNE_QUANTIZER", "scope:unknown", budget={"tool_calls": 1},
                                arguments=delegation_args("TUNE_QUANTIZER"))
        self.assertEqual(self.run.raw("coordinator", unknown)["error"], "INVALID_TARGET")
        runtime.state["versions"]["calibration"] = "another-calibration"           # a version change
        stale = self.proposal("TUNE_QUANTIZER", ref, budget={"tool_calls": 1}, arguments=delegation_args("TUNE_QUANTIZER"))
        self.assertEqual(self.run.raw("coordinator", stale)["error"], "STALE_CONTEXT")
        # empty targets without a scope ref keep their meaning
        self.assertEqual(self.run.act("coordinator", "STOP", targets=[])["status"], "STOPPED")

    def test_backend_shape_check_and_schema(self):
        with self.assertRaises(BackendError):
            _basic_action({"action": "STOP", "targets": ["a"], "target_scope_ref": "scope:x", "arguments": {}})
        # "" (or null) means no scope ref: the explicit targets apply
        self.assertNotIn("target_scope_ref", _basic_action({"action": "STOP", "targets": [], "target_scope_ref": "",
                                                            "arguments": {}}))
        with self.assertRaises(BackendError):
            _basic_action({"action": "STOP", "targets": [], "target_scope_ref": 3, "arguments": {}})
        self.assertIn("target_scope_ref", OpenRouterBackend._schema(["STOP"])["properties"])
        self.assertNotIn("target_scope_ref", OpenRouterBackend._schema(["STOP"])["required"])


if __name__ == "__main__":
    unittest.main()
