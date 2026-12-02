"""Decision memory under a bounded history (context_budget.md section 6.1; review 2026-11-16 item 4): the
rejected actions of a task (what was asked, on which targets, the error and message, versions, whether it was
resolved later) stay in every COMPACT observation as task_failures, apart from the work record, and READ_CONTEXT
returns each of them in full, also after a resume. Real Runtime / backend, scripted provider, SINGLE_AGENT."""
import json
from pathlib import Path
import tempfile
import unittest

from context_helpers import SITES, DemoRun, ScriptedProvider, compact, proposal_of, turn

from agentic_mpq.context import WORK_RECORD_MARKER
from agentic_mpq.contracts import ContractError
from agentic_mpq.demo import demo_tools
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore

W1, W2 = "site:main:w1", "site:main:w2"
READS = 28


def failing_tools():
    """USE_BC fails with a different error on each call; RUN_SEARCH_BACKEND fails once, then works."""
    tools = demo_tools()
    calls = {"bc": 0, "search": 0}

    def use_bc(proposal, state):
        calls["bc"] += 1
        raise ContractError(f"UNRESOLVED_RANGE_{calls['bc']}",
                            f"calibration range of {sorted(proposal['targets'])} is unresolved (case {calls['bc']})")
    search = tools["RUN_SEARCH_BACKEND"].function

    def flaky_search(proposal, state):
        calls["search"] += 1
        if calls["search"] == 1:
            raise ContractError("TRANSIENT_SOLVER", "the solver process did not start")
        return search(proposal, state)
    tools["USE_BC"].function = use_bc
    tools["RUN_SEARCH_BACKEND"].function = flaky_search
    return tools


def script():
    steps = [proposal_of("PROPOSE_CANDIDATE", scope=True),
             proposal_of("USE_BC", targets=[W1]),
             proposal_of("USE_BC", targets=[W2]),
             proposal_of("USE_BC", scope=True),
             proposal_of("USE_BC", targets=[W1, W2]),
             proposal_of("RUN_SEARCH_BACKEND", scope=True),
             proposal_of("RUN_SEARCH_BACKEND", scope=True)]
    for n in range(READS):
        steps.append(proposal_of("READ_CONTEXT", arguments={"resource": ("evidence_index", "candidate_pools")[n % 2]}))
    return steps


class FailureMemoryTests(unittest.TestCase):
    SETTINGS = compact(max_completed_turns=1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = DemoRun(self.root, context=self.SETTINGS, tools=failing_tools(), variant="SINGLE_AGENT", steps=64)
        self.runtime = self.run.runtime
        self.provider = ScriptedProvider(script() + [self.read_first_failure], prefix="a")
        self.backend = self.provider.backend()
        self.runtime.attach(self.backend)
        self.results = [turn(self.runtime, self.backend)[1] for _ in range(7 + READS)]

    @staticmethod
    def read_first_failure(observation):
        items = observation["task_failures"]["items"]
        first = next(i for i, item in items.items() if item["error"] == "UNRESOLVED_RANGE_1")
        return proposal_of("READ_CONTEXT", arguments={"resource": "task_failures", "id": first})

    def check_failures(self, failures):
        self.assertEqual((failures["total_count"], failures["open_count"], failures["has_more"]), (5, 4, False))
        items = {item["error"]: item for item in failures["items"].values()}
        expected = {"UNRESOLVED_RANGE_1": ([W1], None), "UNRESOLVED_RANGE_2": ([W2], None),
                    "UNRESOLVED_RANGE_3": ([W1, W2], "scope:"), "UNRESOLVED_RANGE_4": ([W1, W2], None)}
        for case, (code, (targets, scope)) in enumerate(sorted(expected.items()), start=1):
            item = items[code]
            self.assertEqual((item["status"], item["action"], item["occurrences"]), ("OPEN", "USE_BC", 1))
            self.assertIn(f"(case {case})", item["message"])                         # the reason
            request = item["request"]
            if scope:                                                                 # the whole task scope
                self.assertTrue(request["target_scope_ref"].startswith(scope))
                self.assertEqual(request["targets_count"], 0)
            else:
                self.assertEqual(request["targets_sample"], targets)                 # the objects
            self.assertTrue(item["versions_current"])
        resolved = items["TRANSIENT_SOLVER"]
        self.assertEqual(resolved["status"], "RESOLVED")
        self.assertEqual(resolved["later_success_same_request_step"], resolved["last_step"] + 1)
        self.assertEqual(list(failures["items"].values())[-1]["error"], "TRANSIENT_SOLVER")   # OPEN listed first

    def test_every_unresolved_failure_stays_visible_after_the_work_record_drops_it(self):
        self.assertEqual([e["status"] for e in self.runtime.state["events"][1:7]], ["REJECTED"] * 5 + ["SUCCESS"])
        last = self.provider.requests[-1]["body"]["messages"]
        record = json.loads(last[0]["content"].split(WORK_RECORD_MARKER, 1)[1])
        self.assertGreater(record["turns_recorded"], 24)                             # more than 24 turns dropped
        shown = json.dumps(record["turns"])
        self.assertNotIn("UNRESOLVED_RANGE", shown)                                  # the failures left the record
        counted = {(c["action"], c.get("error")) for c in record["earlier_turns_by_action_status"]}
        self.assertIn(("USE_BC", "UNRESOLVED_RANGE_1"), counted)                    # counts keep the error code
        latest = json.loads(last[-1]["content"])
        self.check_failures(latest["task_failures"])                                 # but every one is in the request
        self.assertLessEqual(self.backend.attempts[-1]["input_characters"], self.SETTINGS["max_request_characters"])

    def test_read_context_returns_a_failure_in_full(self):
        proposal, answer = turn(self.runtime, self.backend)
        self.assertEqual(answer["status"], "SUCCESS", answer)
        header = answer["object"]
        self.assertEqual((header["error"], header["status"]), ("UNRESOLVED_RANGE_1", "OPEN"))
        self.assertEqual(header["proposal"]["targets"], [W1])                         # the submitted proposal
        self.assertEqual(header["proposal"]["action"], "USE_BC")
        self.assertEqual(header["versions"], self.runtime.state["versions"])
        self.assertEqual([o["error"] for o in answer["items"]], ["UNRESOLVED_RANGE_1"])
        self.assertIn("is unresolved (case 1)", answer["items"][0]["message"])
        refused = self.run.read("coordinator", resource="task_failures", id="step:1")    # step 1 succeeded
        self.assertEqual(refused["error"], "INVALID_TARGET")

    def test_the_failures_survive_a_resume(self):
        before = self.runtime.observation()["task_failures"]
        resumed = Runtime.resume(ArtifactStore(self.root / "run"), demo_tools(), SITES)
        self.assertEqual(resumed.observation()["task_failures"], before)
        provider = ScriptedProvider([proposal_of("READ_CONTEXT", arguments={"resource": "task_failures"})], prefix="b")
        backend = provider.backend()
        resumed.attach(backend)
        _, page = turn(resumed, backend)
        self.check_failures(json.loads(provider.requests[0]["body"]["messages"][-1]["content"])["task_failures"])
        self.assertEqual((page["total_count"], page["object"]["open_count"]), (5, 4))
        self.assertEqual([i["status"] for i in page["items"]], ["OPEN"] * 4 + ["RESOLVED"])


if __name__ == "__main__":
    unittest.main()
