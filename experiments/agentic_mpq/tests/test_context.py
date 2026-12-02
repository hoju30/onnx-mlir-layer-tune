"""agentic-mpq-context/1 (shared/context_budget.md): settings, request sizing (C0), the COMPACT view (C2), its
limits, and FULL / COMPACT rule closures with the same tools, data and budgets (C4)."""
import json
from pathlib import Path
import tempfile
import unittest

import test_task_handoff as handoff_tests
from context_helpers import DemoRun, compact
from test_backend import Harness as BackendHarness, observation
from test_cnn_tools import FakeWorker, HAVE_SCIPY, make_context

from agentic_mpq.backend import BackendError
from agentic_mpq.cnn_tools import cnn_tools, rule_config
from agentic_mpq.context import (COMPACT_DEFAULTS, LEGACY_FULL, WORK_RECORD_MARKER, TokenEstimator, measure_request,
                                 resolve_settings)
from agentic_mpq.contracts import ContractError, digest
from agentic_mpq.demo import action
from agentic_mpq.live import LLMLedger
from agentic_mpq.policies import RulePolicy, task_request
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore

PRICING = {"input_usd_per_million": 2.0, "output_usd_per_million": 10.0, "source": "test"}


class Temp(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)


class SettingsTests(unittest.TestCase):
    def test_no_section_is_the_earlier_full_mode(self):
        self.assertEqual(resolve_settings(None), LEGACY_FULL)
        self.assertEqual((LEGACY_FULL["mode"], LEGACY_FULL["history_mode"]), ("FULL", "APPEND_ONLY"))
        self.assertIsNone(LEGACY_FULL["max_request_characters"])

    def test_compact_defaults_and_invalid_settings(self):
        self.assertEqual(resolve_settings({"mode": "COMPACT"}), COMPACT_DEFAULTS)
        self.assertEqual(resolve_settings({"mode": "COMPACT", "history_mode": "APPEND_ONLY"})["history_mode"],
                         "APPEND_ONLY")
        for bad in ({"mode": "FULL", "history_mode": "BOUNDED"}, {"mode": "FULL", "max_request_characters": 9000},
                    {"mode": "COMPACT", "max_observation_characters": 96_000},
                    {"mode": "COMPACT", "max_catalog_items": 65}, {"mode": "COMPACT", "max_request_characters": 5000},
                    {"mode": "OTHER"}, {"mode": "COMPACT", "unknown": 1}, {"mode": "COMPACT", "version": "x"},
                    {"mode": "COMPACT", "max_completed_turns": 0}):
            with self.assertRaises(ContractError, msg=bad):
                resolve_settings(bad)


class SizerTests(unittest.TestCase):
    def test_blocks_add_up_to_the_backend_count(self):
        reasoning = [{"type": "reasoning.text", "text": "r" * 300, "signature": "s"}]
        messages = [{"role": "system", "content": "rules" + WORK_RECORD_MARKER + json.dumps({"turns": [1, 2]})},
                    {"role": "user", "content": json.dumps({"older": "x" * 50})},
                    {"role": "assistant", "content": None, "reasoning_details": reasoning, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "submit_action", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "name": "submit_action", "content": "{\"status\": \"OK\"}"},
                    {"role": "user", "content": json.dumps({"newest": "y" * 80})}]
        tools = [{"type": "function", "function": {"name": "submit_action", "parameters": {"type": "object"}}}]
        size = measure_request(messages, tools)
        self.assertEqual(size["total_characters"], len(json.dumps(messages)) + len(json.dumps(tools)))
        self.assertEqual(sum(size["blocks"].values()), size["total_characters"])
        self.assertEqual(size["blocks"]["observation"], len(json.dumps(messages[-1])))
        self.assertEqual(size["blocks"]["earlier_observations"], len(json.dumps(messages[1])))
        self.assertEqual(size["blocks"]["tools"], len(json.dumps(tools)))
        self.assertGreater(size["blocks"]["work_record"], 0)
        self.assertGreater(size["blocks"]["reasoning_details"], 300)
        self.assertEqual(size["estimated_tokens"], TokenEstimator().tokens(size["total_characters"]))

    def test_backend_reports_blocks_and_the_ledger_uses_the_same_estimator(self):
        harness = BackendHarness()
        backend = harness.backend()
        backend.propose("evaluation", observation())
        record = harness.records[0]
        # FULL / APPEND_ONLY: the request is unchanged, now with its size breakdown next to input_characters
        self.assertEqual([m["role"] for m in harness.requests[0]["body"]["messages"]], ["system", "user"])
        self.assertEqual(record["context_size"]["total_characters"], record["input_characters"])
        self.assertEqual(record["context_size"]["estimator"], TokenEstimator().version)
        self.assertEqual(record["context_mode"], "FULL")
        with tempfile.TemporaryDirectory() as folder:
            ledger = LLMLedger(Path(folder) / "ledger.jsonl", PRICING)
            grant = ledger.before_attempt(record)
            self.assertEqual(grant["estimated_prompt_tokens"],
                             TokenEstimator().prompt_upper_bound(record["input_characters"]))
            self.assertEqual(grant["estimator"], record["context_size"]["estimator"])
            ledger.after_attempt({**record, "reservation_id": grant["reservation_id"]})
            summary = ledger.summary()
            self.assertEqual(summary["estimator"], TokenEstimator().version)
            self.assertEqual(summary["estimated_prompt_tokens_of_reported"], grant["estimated_prompt_tokens"])
            self.assertAlmostEqual(summary["actual_to_estimated_prompt_tokens"], 10 / grant["estimated_prompt_tokens"])
            self.assertEqual(summary["request_characters_by_role"]["evaluation"]["max"], record["input_characters"])


class CompactViewTests(Temp):
    def test_compact_observation_lists_pages_and_coverage_not_full_data(self):
        run = DemoRun(self.root, context=compact(), gaps=True)
        pool = run.pool()
        table = run.table_task(pool)
        obs = run.runtime.observation()
        self.assertEqual(obs["context"]["mode"], "COMPACT")
        self.assertEqual(obs["allocation_sites"], {"total_count": 2, "all_in_target_scope": True})
        scope = obs["target_scope"]
        self.assertTrue(scope["ref"].startswith("scope:"))
        self.assertEqual((scope["total_count"], scope["has_more"]), (2, False))
        self.assertEqual(obs["task"]["request"]["authorized"]["targets"]["target_scope_ref"], scope["ref"])
        # the TaskRequest keeps the explicit targets; only the view uses the ref
        request = run.runtime.store.get(run.runtime.current_task["request_ref"])
        self.assertEqual(sorted(request["targets"]), ["site:main:w1", "site:main:w2"])
        self.assertEqual(obs["task"]["request"]["runtime_bindings"],
                         [{"key": "out", "ref": pool, "source": "input_refs"}])
        tables = obs["cost_tables"]
        self.assertEqual((tables["total_count"], tables["has_more"], tables["next_cursor"]), (1, False, None))
        summary = tables["items"][table]
        self.assertNotIn("costs", summary)                                   # not expanded, readable on demand
        self.assertEqual({k: summary["coverage"][k] for k in ("required_options", "known", "null", "absent")},
                         {"required_options": 4, "known": 2, "null": 1, "absent": 1})
        self.assertFalse(summary["coverage"]["complete"])
        self.assertEqual(summary["coverage"]["pool_id"], pool["id"])
        self.assertIn("READ_CONTEXT", obs["allowed_actions"])
        self.assertIn("null is an unknown value", obs["context"]["note"])

    def test_delegation_guides_state_the_shared_contract_once(self):
        run = DemoRun(self.root, context=compact())
        obs = run.runtime.observation()
        self.assertIn("task_contract", obs)
        for name in ("TUNE_QUANTIZER", "RUN_SEARCH", "REQUEST_ESTIMATE"):
            self.assertNotIn("ArtifactRef =", obs["action_guide"][name])
            self.assertIn("task_contract", obs["action_guide"][name])
        self.assertIn("ArtifactRef =", obs["task_contract"])
        self.assertIn("evaluation", obs["delegate_roles"])
        self.assertEqual(len(obs["context"]["guide_revision"]), 12)
        full = DemoRun(self.root, name="full").runtime.observation()
        self.assertNotIn("task_contract", full)
        self.assertIn("ArtifactRef =", full["action_guide"]["TUNE_QUANTIZER"])     # FULL: the earlier guides

    def test_the_full_observation_keeps_its_earlier_fields(self):
        obs = DemoRun(self.root).runtime.observation()
        self.assertEqual(obs["allocation_sites"], ["site:main:w1", "site:main:w2"])
        self.assertNotIn("context", obs)
        self.assertNotIn("target_scope", obs)
        self.assertIn("READ_CONTEXT", obs["allowed_actions"])                       # same tools in both modes

    def test_a_reserved_part_over_the_limit_stops_the_run_without_a_request(self):
        run = DemoRun(self.root, context=compact(max_observation_characters=600, max_request_characters=8000,
                                                    max_tool_result_characters=4000))
        report = run.runtime.run(RulePolicy())
        self.assertEqual(report["status"], "CONTEXT_BUDGET_EXCEEDED")
        self.assertEqual(report["steps"], 0)
        detail = run.runtime.state["events"][-1]["detail"]
        self.assertEqual((detail["stage"], detail["limit"]), ("observation", 600))
        self.assertEqual(len(detail["observation_characters"]), 3)             # every smaller view was tried

    def test_a_subtask_whose_request_cannot_fit_ends_with_a_runtime_report(self):
        class Backend:
            def __init__(self):
                self.coordinator = 0

            def propose(self, role, observation):
                if role != "coordinator":
                    raise BackendError("CONTEXT_BUDGET_EXCEEDED", "too large", detail={"stage": "request", "limit": 1})
                self.coordinator += 1
                if self.coordinator == 1:
                    return action("c1", "TUNE_QUANTIZER", budget={"tool_calls": 1}, arguments={
                        "task_request": task_request("Register the pool.", [("pool", "pool", 1, [], {})])})
                return action("c2", "STOP", targets=[])

        run = DemoRun(self.root, context=compact())
        report = run.runtime.run(Backend())
        self.assertEqual(report["status"], "STOPPED")
        results = list(run.runtime.state["task_results"].values())
        self.assertEqual([(r["termination_reason"], r["report_source"], r["completion_status"]) for r in results],
                         [("CONTEXT_BUDGET_EXCEEDED", "RUNTIME", "BLOCKED")])
        ended = [e for e in run.runtime.state["events"] if e.get("status") == "CONTEXT_BUDGET_EXCEEDED"]
        self.assertEqual(ended[0]["detail"], {"stage": "request", "limit": 1})
        self.assertEqual(run.runtime.state["llm_calls"], [])                  # nothing was sent or charged


@unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
class RuleClosureTests(Temp):
    """FULL and COMPACT (also with one-item catalogs, so that pages must be read) run the same tools, data and
    budgets; the rule policy reaches the same configuration, and READ_CONTEXT steps are counted."""

    def test_full_and_compact_reach_the_same_configuration_in_every_variant(self):
        context = make_context(self.root / "context")
        for variant in ("FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"):
            out = {}
            for label, settings in (("FULL", None), ("COMPACT", compact()), ("PAGED", compact(max_catalog_items=1))):
                config = rule_config(context.experiment_config(point="knee", variant=variant))   # a rule's run
                if settings:
                    config["context"] = settings
                store = ArtifactStore(self.root / f"{variant}_{label}")
                runtime = Runtime(config, store, cnn_tools(context, store.root, FakeWorker()),
                                  set(context.allocation_sites), model={"model_id": "test"})
                report = runtime.run(RulePolicy())
                events = runtime.state["events"]
                out[label] = {"status": report["status"], "incumbent": report["incumbent"], "steps": report["steps"],
                              "tools": report["resources"]["tool_calls"],
                              "reads": sum(e.get("action") == "READ_CONTEXT" for e in events),
                              "rejected": [e for e in events if e.get("status") == "REJECTED"],
                              "content": digest({"pools": runtime.state["pools"], "tables": runtime.state["cost_tables"],
                                                 "allocations": {c: v["allocation"] for c, v in
                                                                 runtime.state["candidates"].items()}})}
                self.assertEqual(out[label]["status"], "STOPPED", (variant, label))
                self.assertEqual(out[label]["rejected"], [], (variant, label))
            for label in ("COMPACT", "PAGED"):
                for key in ("incumbent", "tools", "content"):
                    self.assertEqual(out[label][key], out["FULL"][key], (variant, label, key))
            self.assertEqual(out["COMPACT"]["steps"], out["FULL"]["steps"])
            self.assertEqual(out["COMPACT"]["reads"], 0)
            self.assertGreater(out["PAGED"]["reads"], 0)                       # pages are read, not assumed
            self.assertEqual(out["PAGED"]["steps"], out["FULL"]["steps"] + out["PAGED"]["reads"])


class CompactBindingTests(handoff_tests.BindingTests):
    """The pool / background bindings of the task-handoff review, unchanged under the COMPACT view."""

    def runtime(self, config=None, name="run"):
        from agentic_mpq.demo import demo_config
        config = config or demo_config()
        config["context"] = compact()
        return super().runtime(config, name)


if __name__ == "__main__":
    unittest.main()
