"""Bounded history (shared/context_budget.md sections 6 and 7): complete turns are kept, requests carry a bounded
view, tool calls stay paired with their results, retained provider blocks are replayed unchanged, nothing is
reorganized while a result is pending, a request that cannot fit is never sent, retries resend the prepared
request, histories survive a resume, and the probe covers the mode it was run for."""
import json
from pathlib import Path
import tempfile
import unittest

from context_helpers import DemoRun, ScriptedProvider, bounded_backend_config, compact, proposal_of
from handoff import delegation_args
from test_backend import Harness as BackendHarness, config as backend_config, observation, response

from agentic_mpq.backend import BackendError, HTTPResponse, run_capability_probe
from agentic_mpq.context import (WORK_RECORD_MARKER, HistoryManager,
                                 measure_request)
from agentic_mpq.context_bench import (PolicyTransport, fixture_backend_config, fixture_config, fixture_tools,
                                       run_case)
from agentic_mpq.backend import OpenRouterBackend
from agentic_mpq.live import LLMLedger
from agentic_mpq.policies import RulePolicy
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore

try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

PRICING = {"input_usd_per_million": 2.0, "output_usd_per_million": 10.0, "source": "test"}
TIGHT = compact(max_completed_turns=2, max_request_characters=60_000, max_observation_characters=36_000)


class Temp(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)


@unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
class BoundedRunTests(Temp):
    """A rule-driven run through the real backend with a fake transport (no network): dense fixture, 196 sites."""

    def run_fixture(self, mode, context=None, variant="FOUR_AGENT", account=False):
        config = fixture_config("dense", mode, variant=variant, context=context)
        if account:
            config["budgets"]["resources"]["llm_micro_usd"] = 50_000_000
        runtime = Runtime(config, ArtifactStore(self.root / f"{mode}_{variant}"), fixture_tools("dense"),
                          set(config["allocation_sites"]), model={"model_id": "fixture"})
        transport = PolicyTransport(RulePolicy(estimators=("BC", "SQNR"), min_candidates=3, calibration_samples=4))
        ledger = LLMLedger(self.root / f"{mode}_{variant}.jsonl", PRICING)
        if account:
            ledger.account = runtime
        backend = OpenRouterBackend(fixture_backend_config(), transport=transport, before_attempt=ledger.before_attempt,
                                    after_attempt=ledger.after_attempt, environ={"FIXTURE_KEY": "offline"},
                                    estimator=ledger.estimator)
        return runtime, runtime.run(backend), backend, transport, ledger

    def test_every_request_fits_and_the_tool_protocol_holds(self):
        full_rt, full, *_ = self.run_fixture("FULL")
        runtime, result, backend, transport, ledger = self.run_fixture("COMPACT", TIGHT)
        self.assertEqual((result["status"], result["incumbent"], result["resources"]["tool_calls"]),
                         (full["status"], full["incumbent"], full["resources"]["tool_calls"]))
        sent = [a for a in backend.attempts if a["status"] == "SUCCESS"]
        self.assertTrue(sent)
        self.assertTrue(all(a["input_characters"] <= TIGHT["max_request_characters"] for a in sent))
        self.assertTrue(all(a["context_size"]["total_characters"] == a["input_characters"] for a in sent))
        checks = transport.checks
        self.assertEqual((checks["orphan_calls"], checks["missing_results"], checks["reasoning_changed"]), (0, 0, 0))
        self.assertGreater(checks["retained_replies"], 0)
        self.assertGreater(sum(h.compactions for h in backend._histories.values()), 0)
        # cost accounting: each reservation was made from the size actually sent
        reserves = [json.loads(line) for line in (self.root / "COMPACT_FOUR_AGENT.jsonl").read_text().splitlines()
                    if '"reserve"' in line]
        self.assertEqual([r["input_characters"] for r in reserves], [a["input_characters"] for a in backend.attempts])
        # the complete record is kept; the request view is smaller
        coordinator = backend._histories[("coordinator", "coordinator")]
        self.assertGreater(coordinator.first_kept, 0)
        self.assertEqual(len(coordinator.turns), sum(a["role"] == "coordinator" for a in sent))

    def test_the_work_record_carries_what_was_tried(self):
        _, _, backend, _, _ = self.run_fixture("COMPACT", TIGHT)
        history = backend._histories[("coordinator", "coordinator")]
        system = history._system(history.first_kept, history.record_entries)["content"]
        record = json.loads(system.split(WORK_RECORD_MARKER, 1)[1])
        self.assertEqual(record["turns_recorded"], history.first_kept)
        actions = [t.get("action") for t in record["turns"]]
        self.assertIn("TUNE_QUANTIZER", actions)
        first = record["turns"][0]
        self.assertEqual(first["result"]["status"], "DELEGATED")
        self.assertIn("stated_reason", first)
        self.assertIn("hypothesis, not evidence", record["note"])

    def test_single_agent_charges_the_reduced_requests_to_the_task_grant(self):
        runtime, result, backend, _, _ = self.run_fixture("COMPACT", TIGHT, variant="SINGLE_AGENT", account=True)
        self.assertEqual(result["status"], "STOPPED", result)
        calls = runtime.state["llm_calls"]
        self.assertEqual(len(calls), len(backend.attempts))
        self.assertTrue(all(c["input_characters"] <= TIGHT["max_request_characters"] for c in calls))
        self.assertTrue(all(sum(c["context_blocks"].values()) == c["input_characters"] for c in calls))
        self.assertIn("request_characters", result["llm_by_role"]["coordinator"])

    def test_run_case_reports_sizes_per_role(self):
        case = run_case(self.root / "bench", "dense", "COMPACT", context=TIGHT)
        self.assertTrue(case["max_request_within_limit"])
        self.assertEqual(case["context_limit_endings"], 0)
        self.assertEqual(set(case["request_characters"]), {"coordinator", "quantization_policy", "evaluation", "search"})
        self.assertAlmostEqual(sum(case["block_share"].values()), 1.0, places=2)


class HistoryUnitTests(Temp):
    def bounded(self, **settings):
        harness = BackendHarness([response(), response(), response(), response()])
        backend = harness.backend(bounded_backend_config())
        backend.bind_context(compact(**settings), store=ArtifactStore(self.root / "store"))
        return harness, backend

    def turn(self, backend, n, task="task-1"):
        obs = {**observation(task), "n": n, "filler": "f" * 400}
        made = backend.propose("evaluation", obs)
        backend.record_result("evaluation", made, {"status": "REJECTED", "error": "TEST", "turn": n}, task_id=task)

    def test_no_reorganization_while_a_result_is_pending(self):
        history = HistoryManager("rules", compact())
        history.commit({"role": "user", "content": "{}"}, {"compacted": False, "first_kept": 0, "stubbed": 0,
                                                            "entries": 24})
        history.add({"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "submit_action", "arguments": "{}"}}]})
        with self.assertRaises(Exception) as caught:
            history.prepare({"role": "user", "content": "{}"}, lambda m: measure_request(m, []))
        self.assertEqual(getattr(caught.exception, "code", None), "RESULT_REQUIRED")
        harness, backend = self.bounded()
        backend.propose("evaluation", observation())
        with self.assertRaises(BackendError) as refused:
            backend.propose("evaluation", observation())
        self.assertEqual(refused.exception.code, "RESULT_REQUIRED")

    def test_compaction_keeps_the_last_interaction_unchanged(self):
        harness, backend = self.bounded(max_completed_turns=1)
        for n in range(3):
            self.turn(backend, n)
        last = harness.requests[-1]["body"]["messages"]
        self.assertIn(WORK_RECORD_MARKER, last[0]["content"])
        roles = [m["role"] for m in last]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "user"])
        self.assertIn("superseded_observation", last[1]["content"])            # the old observation: a stub
        history = backend._histories[("evaluation", "task-1")]
        self.assertEqual(last[2], history.turns[1][1])                          # reply replayed as returned
        self.assertEqual(last[3], history.turns[1][2])
        self.assertEqual(json.loads(last[-1]["content"])["n"], 2)

    def test_a_request_that_cannot_fit_is_never_sent(self):
        harness, backend = self.bounded(max_request_characters=8000, max_observation_characters=4000,
                                        max_tool_result_characters=2000)
        big = {**observation(), "filler": "x" * 9000}
        with self.assertRaises(BackendError) as refused:
            backend.propose("evaluation", big)
        self.assertEqual(refused.exception.code, "CONTEXT_BUDGET_EXCEEDED")
        self.assertEqual(refused.exception.detail["stage"], "request")
        self.assertEqual((harness.events, backend.attempts), ([], []))          # no reservation, no transport
        self.assertEqual(backend._histories[("evaluation", "task-1")].turns, [])

    def test_append_only_compact_still_refuses_a_request_over_the_limit(self):
        """Review 2026-11-16 item 1: APPEND_ONLY keeps the history whole, but a COMPACT run's request limit holds."""
        def turns(backend, harness):
            sizes, refused = [], None
            for n in range(15):
                events = list(harness.events)
                try:
                    made = backend.propose("evaluation", {**observation(), "n": n, "filler": "f" * 600})
                except BackendError as error:
                    refused = (n, error, events == harness.events)
                    break
                sizes.append(backend.attempts[-1]["input_characters"])
                backend.record_result("evaluation", made, {"status": "SUCCESS", "turn": n}, task_id="task-1")
            return sizes, refused
        harness = BackendHarness([response() for _ in range(15)])
        backend = harness.backend()
        backend.bind_context(compact(history_mode="APPEND_ONLY", max_request_characters=8000,
                                     max_observation_characters=4000, max_tool_result_characters=2000))
        sizes, refused = turns(backend, harness)
        self.assertIsNotNone(refused)
        n, error, untouched = refused
        self.assertEqual(error.code, "CONTEXT_BUDGET_EXCEEDED")
        self.assertEqual((error.detail["stage"], error.detail["history_mode"]), ("request", "APPEND_ONLY"))
        self.assertGreater(error.detail["characters"], 8000)
        self.assertTrue(untouched)                                     # no authorization, transport or usage record
        self.assertEqual(len(backend.attempts), n)
        self.assertTrue(sizes and max(sizes) <= 8000)
        history = backend._histories[("evaluation", "task-1")]
        self.assertEqual((len(history.turns), history.compactions), (n, 0))   # unchanged, never reduced
        control = BackendHarness([response() for _ in range(15)])         # FULL (the control): no limit, as before
        full_sizes, full_refused = turns(control.backend(), control)
        self.assertIsNone(full_refused)
        self.assertEqual(len(full_sizes), 15)
        self.assertGreater(max(full_sizes), 8000)

    def test_retries_resend_the_same_prepared_request(self):
        harness = BackendHarness([HTTPResponse(429, {}), response()])
        settings = bounded_backend_config(max_attempts=2)
        backend = harness.backend(settings)
        backend.bind_context(compact())
        backend.propose("evaluation", observation())
        self.assertEqual(len(harness.requests), 2)
        self.assertEqual(harness.requests[0]["body"]["messages"], harness.requests[1]["body"]["messages"])
        self.assertEqual(len(backend._histories[("evaluation", "task-1")].turns), 1)    # one observation
        self.assertEqual(harness.records[0]["input_characters"], harness.records[1]["input_characters"])

    def test_a_rate_limited_attempt_is_not_billed(self):
        harness = BackendHarness([HTTPResponse(429, {}), HTTPResponse(429, {}), response()])
        backend = harness.backend(bounded_backend_config(max_attempts=3))
        backend.bind_context(compact())
        backend.propose("evaluation", observation())
        self.assertEqual([r["status"] for r in harness.records], ["HTTP_ERROR", "HTTP_ERROR", "SUCCESS"])
        self.assertEqual([r["usage_status"] for r in harness.records[:2]], ["REJECTED_NOT_BILLED"] * 2)
        self.assertEqual(harness.records[0]["usage"]["cost"], 0)
        from agentic_mpq.live import LLMLedger
        self.assertEqual(LLMLedger.charge_micro_usd(object.__new__(LLMLedger), harness.records[0]), 0)
        self.assertLess(backend._charged_usd, 0.1 + 1e-9)        # only the successful attempt's reservation is held

    def test_histories_are_saved_and_restored_on_resume(self):
        store = ArtifactStore(self.root / "store")
        harness, backend = BackendHarness([response() for _ in range(4)]), None
        backend = harness.backend(bounded_backend_config())
        backend.bind_context(compact(max_completed_turns=1), store=store)
        for n in range(3):
            self.turn(backend, n)
        before = backend._histories[("evaluation", "task-1")]
        saved = json.loads((store.root / "llm_histories.json").read_text())
        self.assertIn("evaluation\u0000task-1", saved)
        resumed_harness = BackendHarness([response()])
        resumed = resumed_harness.backend(bounded_backend_config())
        resumed.bind_context(compact(max_completed_turns=1), store=store)
        resumed.propose("evaluation", {**observation(), "n": 3})
        after = resumed._histories[("evaluation", "task-1")]
        self.assertEqual(after.turns[:3], before.turns)
        self.assertEqual(after.compactions, before.compactions + 1)
        sent = resumed_harness.requests[0]["body"]["messages"]
        self.assertIn(WORK_RECORD_MARKER, sent[0]["content"])
        record = json.loads(sent[0]["content"].split(WORK_RECORD_MARKER, 1)[1])
        self.assertEqual(record["turns_recorded"], 2)
        with self.assertRaises(Exception):                                     # another prompt: not this history
            HistoryManager.restore("other rules", compact(), saved["evaluation\u0000task-1"], store.get)

    def test_bounded_history_needs_a_probe_of_that_mode(self):
        harness = BackendHarness()
        backend = harness.backend()                                            # probe of the append-only history
        with self.assertRaises(BackendError) as refused:
            backend.bind_context(compact())
        self.assertEqual(refused.exception.code, "CAPABILITY_UNVERIFIED")
        backend.bind_context(compact(history_mode="APPEND_ONLY"))              # single-turn reduction: covered
        backend.bind_context(compact(history_mode="APPEND_ONLY"))
        backend.propose("evaluation", observation())
        with self.assertRaises(BackendError):                                  # no change once requests were made
            backend.bind_context(None)

    def test_the_bounded_probe_round_trips_after_a_compaction(self):
        stop = {"action": "STOP", "targets": [], "arguments": {}, "reason_codes": ["PROBE"], "evidence_refs": [],
                "requested_budget": {}, "on_failure": "KEEP_INCUMBENT", "decision_summary": "probe"}
        harness = BackendHarness([response(stop) for _ in range(3)])
        settings = backend_config()
        settings.pop("capability_probe")
        evidence = run_capability_probe(settings, before_attempt=harness.authorize, after_attempt=harness.record,
                                        transport=harness.transport, environ={"OPENROUTER_API_KEY": "k"},
                                        history_mode="BOUNDED")
        self.assertTrue(evidence["verified"], evidence)
        self.assertEqual((evidence["history_mode"], evidence["turns_completed"]), ("BOUNDED", 3))
        self.assertGreaterEqual(evidence["history_compactions"], 1)
        third = harness.requests[-1]["body"]["messages"]
        self.assertIn(WORK_RECORD_MARKER, third[0]["content"])
        old = BackendHarness([response(stop) for _ in range(2)])
        legacy = run_capability_probe(settings, before_attempt=old.authorize, after_attempt=old.record,
                                      transport=old.transport, environ={"OPENROUTER_API_KEY": "k"})
        self.assertEqual((legacy["verified"], legacy["history_mode"], legacy["turns_completed"]), (True, "APPEND_ONLY", 2))


class AppendOnlyRunTests(Temp):
    """COMPACT + APPEND_ONLY through Runtime.run: the turn over the request limit is never sent; a subtask ends with
    its Runtime report and its parent continues, the root task stops the run (demo requests grow ~10.8k/turn)."""
    SETTINGS = compact(history_mode="APPEND_ONLY", max_request_characters=44_000)

    def run_script(self, script, steps=64):
        run = DemoRun(self.root, context=self.SETTINGS, steps=steps)
        provider = ScriptedProvider([script] * 16)
        backend = provider.backend(backend_config())
        return run.runtime, run.runtime.run(backend), backend, provider

    def test_the_root_task_stops_before_sending_the_request_over_the_limit(self):
        runtime, result, backend, provider = self.run_script(
            lambda obs: proposal_of("READ_CONTEXT", arguments={"resource": "evidence_index"}))
        self.assertEqual(result["status"], "CONTEXT_BUDGET_EXCEEDED")
        sent = [a["input_characters"] for a in backend.attempts]
        self.assertEqual(len(sent), len(provider.requests))            # every authorized request was the one sent
        self.assertTrue(all(size <= 44_000 for size in sent))
        self.assertEqual(provider.events, ["authorize", "transport", "record"] * len(sent))
        ended = runtime.state["events"][-1]
        self.assertEqual((ended["result"]["status"], ended["detail"]["history_mode"]), ("RUN_ENDED", "APPEND_ONLY"))
        self.assertGreater(ended["detail"]["characters"], 44_000)

    def test_a_subtask_ends_with_its_runtime_report_and_the_parent_continues(self):
        def script(obs):
            if obs["agent_role"] == "coordinator":
                if obs["child_task_results"]["total_count"] == 0:
                    return proposal_of("TUNE_QUANTIZER", scope=True, budget={"tool_calls": 1},
                                       arguments=delegation_args("TUNE_QUANTIZER"))
                return proposal_of("STOP")
            return proposal_of("READ_CONTEXT", arguments={"resource": "evidence_index"})
        runtime, result, backend, provider = self.run_script(script)
        self.assertEqual(result["status"], "STOPPED")                  # the parent went on and stopped
        roles = [a["role"] for a in backend.attempts]
        # the subtask's history grows until a request no longer fits (the count depends on the observation size)
        self.assertEqual((roles[0], roles[-1]), ("coordinator", "coordinator"))
        self.assertGreaterEqual(len(roles), 4)
        self.assertEqual(set(roles[1:-1]), {"quantization_policy"})
        self.assertTrue(all(a["input_characters"] <= 44_000 for a in backend.attempts))
        ended = [e for e in runtime.state["events"] if e.get("status") == "CONTEXT_BUDGET_EXCEEDED"]
        self.assertEqual(len(ended), 1)
        self.assertEqual((ended[0]["role"], ended[0]["result"]["status"]), ("quantization_policy", "TASK_ENDED"))
        self.assertEqual(ended[0]["detail"]["history_mode"], "APPEND_ONLY")
        report = runtime.state["task_results"][ended[0]["task_id"]]
        self.assertEqual((report["report_source"], report["termination_reason"]), ("RUNTIME", "CONTEXT_BUDGET_EXCEEDED"))


class ToolReplyTests(Temp):
    def test_large_results_are_projected_from_the_stored_result(self):
        run = DemoRun(self.root, context=compact(max_tool_result_characters=600))
        result = {"status": "SUCCESS", "value": 1.2345678901234, "candidate_id": "cfg:x", "rows": list(range(500))}
        reply = run.runtime.tool_reply(result, "sha256:" + "0" * 64)
        self.assertLessEqual(len(json.dumps(reply)), 600)
        self.assertEqual((reply["status"], reply["value"], reply["candidate_id"]), ("SUCCESS", 1.2345678901234, "cfg:x"))
        self.assertEqual(reply["rows"], {"omitted_characters": len(json.dumps(result["rows"]))})
        self.assertEqual(reply["result_projection"]["full_result_ref"], "sha256:" + "0" * 64)
        small = {"status": "SUCCESS", "items": [1, 2]}
        self.assertIs(run.runtime.tool_reply(small), small)
        full = DemoRun(self.root, name="full").runtime
        self.assertIs(full.tool_reply(result), result)                          # FULL: unchanged


if __name__ == "__main__":
    unittest.main()
