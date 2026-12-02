"""Resume with LLM histories (context_budget.md section 6.2; review 2026-11-16 item 2): a resumed backend never
reuses a committed action id, a new request gets the current answer, and a tool call that the interruption left
without its recorded result gets it on resume: the committed result again (a replay, no step) or, when the
proposal was never executed, one execution. Real Runtime / ArtifactStore and backend, scripted provider."""
import json
from pathlib import Path
import tempfile
import unittest

from context_helpers import SITES, DemoRun, ScriptedProvider, compact, proposal_of, turn
from test_backend import config as backend_config

from agentic_mpq.demo import demo_tools
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore

READ_EVIDENCE_INDEX = proposal_of("READ_CONTEXT", arguments={"resource": "evidence_index"})
READ_POOLS = proposal_of("READ_CONTEXT", arguments={"resource": "candidate_pools"})
READ_TABLES = proposal_of("READ_CONTEXT", arguments={"resource": "cost_tables"})


class ResumeTests(unittest.TestCase):
    SETTINGS = compact(max_completed_turns=1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def start(self, script, settings=None, backend_settings=None):
        self.run = DemoRun(self.root, context=settings or self.SETTINGS)
        provider = ScriptedProvider(script, prefix="a")
        backend = provider.backend(backend_settings)
        self.run.runtime.attach(backend)
        return self.run.runtime, backend, provider

    def resume(self, script, backend_settings=None, prefix="b"):
        runtime = Runtime.resume(ArtifactStore(self.root / "run"), demo_tools(), SITES)
        provider = ScriptedProvider(script, prefix=prefix)
        backend = provider.backend(backend_settings)
        runtime.attach(backend)
        return runtime, backend, provider

    def test_a_resumed_backend_never_reuses_an_action_id(self):
        runtime, backend, _ = self.start([READ_EVIDENCE_INDEX])
        first, _ = turn(runtime, backend)
        self.assertEqual(first["action_id"], "llm:coordinator:0001")
        resumed, backend2, provider2 = self.resume([READ_TABLES])
        self.assertEqual(len(backend2._histories), 0)                  # nothing waited: histories load lazily
        second, result = turn(resumed, backend2)
        self.assertEqual(second["action_id"], "llm:coordinator:0002")  # continues after the committed ids
        self.assertEqual((result["status"], result["resource"]), ("SUCCESS", "cost_tables"))   # the new request
        self.assertEqual(resumed.state["steps"], 2)
        sent = provider2.requests[0]["body"]["messages"]
        self.assertIn("call-a1", json.dumps(sent))                     # the restored turn is in the request

    def test_the_append_only_history_is_not_saved_but_ids_still_continue(self):
        settings = compact(history_mode="APPEND_ONLY")
        runtime, backend, _ = self.start([READ_EVIDENCE_INDEX], settings, backend_config())
        turn(runtime, backend)
        self.assertFalse((self.root / "run" / "llm_histories.json").exists())
        resumed, backend2, _ = self.resume([READ_TABLES], backend_config())
        second, result = turn(resumed, backend2)
        self.assertEqual((second["action_id"], result["status"]), ("llm:coordinator:0002", "SUCCESS"))

    def test_a_committed_result_that_was_not_recorded_is_replayed_without_a_step(self):
        runtime, backend, _ = self.start([READ_EVIDENCE_INDEX, READ_POOLS])
        turn(runtime, backend)
        task = runtime.current_task
        cut = backend.propose(task["role"], runtime.observation())     # reply accepted and saved with its call
        committed = runtime.execute(task["role"], cut)                 # committed; the run stops before recording
        self.assertEqual(committed["status"], "SUCCESS")
        saved = json.loads((self.root / "run" / "llm_histories.json").read_text())
        self.assertIn("pending", saved["coordinator\u0000coordinator"])
        steps = runtime.state["steps"]

        resumed, backend2, provider2 = self.resume([READ_TABLES])
        self.assertEqual(resumed.state["steps"], steps)               # the replay used no step
        history = backend2._histories[("coordinator", "coordinator")]
        self.assertEqual(history.pending_calls(), [])
        replayed = json.loads(history.turns[-1][-1]["content"])
        self.assertEqual(replayed, committed)                          # the committed answer, as recorded
        self.assertEqual(history.turns[-1][-1]["tool_call_id"], "call-a2")
        third, result = turn(resumed, backend2)
        self.assertEqual(third["action_id"], "llm:coordinator:0003")
        self.assertEqual((result["status"], result["resource"]), ("SUCCESS", "cost_tables"))
        self.assertEqual(resumed.state["steps"], steps + 1)
        messages = provider2.requests[0]["body"]["messages"]
        calls = [c["id"] for m in messages if m["role"] == "assistant" for c in m["tool_calls"]]
        answered = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        self.assertEqual(calls, answered)                             # every call in the request has its result
        self.assertIn("call-a2", calls)

    def test_a_proposal_cut_off_before_execution_is_executed_once_on_resume(self):
        runtime, backend, _ = self.start([READ_EVIDENCE_INDEX, READ_POOLS])
        turn(runtime, backend)
        task = runtime.current_task
        cut = backend.propose(task["role"], runtime.observation())     # the run stops before executing it
        steps = runtime.state["steps"]
        resumed, backend2, _ = self.resume([READ_TABLES])
        self.assertEqual(resumed.state["steps"], steps + 1)           # executed once, now
        self.assertEqual(resumed.state["events"][-1]["action_id"], cut["action_id"])
        self.assertEqual(resumed.state["events"][-1]["status"], "SUCCESS")
        again, backend3, _ = self.resume([READ_TABLES], prefix="c")   # a second resume: nothing waits any more
        self.assertEqual((again.state["steps"], backend3.pending_proposals()), (steps + 1, []))
        third, result = turn(again, backend3)
        self.assertEqual((third["action_id"], result["status"]), ("llm:coordinator:0003", "SUCCESS"))


if __name__ == "__main__":
    unittest.main()
