"""Runtime + OpenRouter adapter end to end with an injected transport (no network)."""
import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_mpq.backend import HTTPResponse, OpenRouterBackend
from agentic_mpq.cli import main
from agentic_mpq.demo import demo_config, demo_model, demo_script, demo_tools, run_live_demo
from agentic_mpq.graph import build_graph
from agentic_mpq.live import LLMLedger, live_backend, load_probe, probe
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore
from test_backend import config as backend_config, response


PRICING = {"input_usd_per_million": 2.0, "output_usd_per_million": 10.0, "source": "test"}


def live_config():
    settings = backend_config()
    settings["budgets"]["max_llm_tokens"] = 10_000_000   # reservations grow with the task histories
    return settings


def reply(proposal, model="claude-sonnet-5-5"):
    body = response(proposal).body
    body["model"] = model
    return body


class ScriptedTransport:
    """Replays the scripted demo decisions as tool calls; an entry may instead be a raw reply body."""

    def __init__(self, entries):
        self.entries = list(entries)
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(copy.deepcopy(request["body"]))
        entry = self.entries.pop(0)
        if "choices" in entry:
            body = entry
        else:
            proposal = entry["proposal"]
            if callable(proposal):          # a step built from the observation (a RETURN stating its preview)
                content = request["body"]["messages"][-1]["content"]
                proposal = proposal(json.loads(content[content.index("{"):]))
            body = reply({k: v for k, v in proposal.items() if k != "action_id"})
        return HTTPResponse(200, copy.deepcopy(body))


class LiveLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.ledger = LLMLedger(self.out / "llm_ledger.jsonl", PRICING)

    def backend(self, transport, settings=None):
        return OpenRouterBackend(settings or live_config(), transport=transport,
                                 before_attempt=self.ledger.before_attempt, after_attempt=self.ledger.after_attempt,
                                 environ={"OPENROUTER_API_KEY": "test-secret-never-log"})

    def script(self):
        graph_ref = ArtifactStore(self.out / "run").put(build_graph(demo_model()))
        return demo_script(graph_ref)

    def test_delegated_tasks_get_their_results(self):
        # Regression: Runtime.run did not pass task_id, so the first specialist task failed with RESULT_MISMATCH.
        transport = ScriptedTransport(self.script())
        report = run_live_demo(self.out / "run", self.backend(transport), {"model_id": "fixture"})
        self.assertEqual(report["status"], "STOPPED")
        self.assertEqual(report["quality"]["value"], 1.75)
        state = json.loads((self.out / "run/state.json").read_text())
        self.assertEqual({e["role"] for e in state["events"]}, {"coordinator", "quantization_policy", "evaluation", "search"})
        self.assertTrue(all(e["status"] == "SUCCESS" for e in state["events"]))
        # each specialist task has its own history, ending with its tool results
        search_request = next(r for r in transport.requests if '"agent_role": "search"' in r["messages"][-1]["content"]
                              and len(r["messages"]) > 2)
        self.assertEqual(search_request["messages"][-2]["role"], "tool")
        ledger = [json.loads(line) for line in (self.out / "llm_ledger.jsonl").read_text().splitlines()]
        self.assertEqual(sum(e["event"] == "settle" for e in ledger), len(transport.requests))
        self.assertNotIn("test-secret-never-log", (self.out / "llm_ledger.jsonl").read_text())

    def test_invalid_reply_costs_a_step_and_the_run_continues(self):
        script = self.script()
        text = {"id": "r", "model": "claude-sonnet-5-5", "choices": [{"finish_reason": "stop",
                "message": {"role": "assistant", "content": "Let me think."}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.0}}
        transport = ScriptedTransport([text] + script)
        report = run_live_demo(self.out / "run", self.backend(transport), {"model_id": "fixture"})
        self.assertEqual(report["status"], "STOPPED")
        state = json.loads((self.out / "run/state.json").read_text())
        self.assertEqual(state["events"][0]["error"], "PROTOCOL_ERROR")
        self.assertEqual(report["steps"], len(script) + 1)
        self.assertIn("PROTOCOL_ERROR", json.dumps(state["events"][0]))

    def test_llm_budget_exhaustion_stops_cleanly(self):
        settings = live_config()
        settings["budgets"]["max_usd"] = 0.02         # ~0.014 reserved per request, 0.001 spent per reply
        transport = ScriptedTransport(self.script())
        report = run_live_demo(self.out / "run", self.backend(transport, settings), {"model_id": "fixture"})
        self.assertEqual(report["status"], "LLM_BUDGET_EXHAUSTED")
        self.assertLess(len(transport.requests), len(self.script()))

    def test_observation_explains_actions_and_shows_evidence(self):
        store = ArtifactStore(self.out / "obs")
        graph_ref = store.put(build_graph(demo_model()))
        runtime = Runtime(demo_config(), store, demo_tools(), {"site:main:w1", "site:main:w2"},
                          model={"model_id": "x"}, evidence={"graph": graph_ref})
        observation = runtime.observation()
        self.assertEqual(set(observation["action_guide"]), set(observation["allowed_actions"]))
        self.assertIn("candidate_id", observation["action_guide"]["ACCEPT"])
        self.assertIn("requested_budget", observation["action_guide"]["RUN_SEARCH"])
        self.assertEqual(observation["evidence"], {"graph": graph_ref})
        self.assertIn("Coordinator", observation["role_prompt"])
        result = runtime.execute("coordinator", {"action_id": "r1", "action": "ROLLBACK", "targets": [], "arguments": {},
                                                 "reason_codes": ["X"], "evidence_refs": [], "requested_budget": {},
                                                 "on_failure": "KEEP_INCUMBENT"})
        self.assertEqual(result["error"], "NO_PREVIOUS_INCUMBENT")


TIERED = {"input_usd_per_million": 0.038, "output_usd_per_million": 0.13, "source": "test",
          "tiers": [{"min_prompt_tokens": 32_000, "input_usd_per_million": 0.125, "output_usd_per_million": 0.4},
                    {"min_prompt_tokens": 256_000, "input_usd_per_million": 0.25, "output_usd_per_million": 0.8}]}


class TieredPricingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ledger = LLMLedger(Path(self.temp.name) / "l.jsonl", TIERED)

    def reserve(self, characters):
        return self.ledger.before_attempt({"input_characters": characters, "max_output_tokens": 1000})

    def test_a_reservation_uses_the_tier_of_its_prompt_bound(self):
        # bound = characters / 2 + 2,000 overhead tokens
        small = self.reserve(20_000)                                     # 12,000 tokens: base prices
        self.assertEqual(small["price_tier_min_prompt_tokens"], 0)
        self.assertAlmostEqual(small["usd_upper_bound"], 1.5 * (12_000 * 0.038 + 1000 * 0.13) / 1e6)
        edge = self.reserve(60_000)                                      # exactly 32,000: the higher tier
        self.assertEqual(edge["price_tier_min_prompt_tokens"], 32_000)
        self.assertAlmostEqual(edge["usd_upper_bound"], 1.5 * (32_000 * 0.125 + 1000 * 0.4) / 1e6)
        self.assertEqual(self.reserve(600_000)["price_tier_min_prompt_tokens"], 256_000)

    def test_unreported_cost_is_charged_at_the_tier_of_the_reported_prompt(self):
        charge = lambda prompt: self.ledger.charge_micro_usd(
            {"usage_status": "REPORTED", "usage": {"prompt_tokens": prompt, "completion_tokens": 100}})
        self.assertEqual(charge(31_999), math.ceil(31_999 * 0.038 + 100 * 0.13))
        self.assertEqual(charge(32_000), math.ceil(32_000 * 0.125 + 100 * 0.4))

    def test_flat_pricing_still_works(self):
        ledger = LLMLedger(Path(self.temp.name) / "flat.jsonl", PRICING)
        grant = ledger.before_attempt({"input_characters": 600_000, "max_output_tokens": 1000})
        self.assertEqual(grant["price_tier_min_prompt_tokens"], 0)
        self.assertAlmostEqual(grant["usd_upper_bound"], 1.5 * (302_000 * 2.0 + 1000 * 10.0) / 1e6)

    def test_tiers_must_rise_in_size_and_never_get_cheaper(self):
        bad = [[{"min_prompt_tokens": 0, "input_usd_per_million": 1, "output_usd_per_million": 1}],
               [{"min_prompt_tokens": 32_000, "input_usd_per_million": 0.01, "output_usd_per_million": 0.4}],
               [{"min_prompt_tokens": 32_000, "input_usd_per_million": 0.125}],
               [TIERED["tiers"][1], TIERED["tiers"][0]],
               {"min_prompt_tokens": 32_000}]
        for tiers in bad:
            with self.subTest(tiers=tiers), self.assertRaises(Exception) as caught:
                LLMLedger(Path(self.temp.name) / "x.jsonl", {**TIERED, "tiers": tiers})
            self.assertEqual(getattr(caught.exception, "code", None), "CONFIG_INVALID")


class ProbeAndCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    def settings(self):
        settings = live_config()
        settings.pop("capability_probe")
        settings["pricing"] = PRICING
        return settings

    def stop_replies(self, n):
        stop = {"action": "STOP", "targets": [], "arguments": {}, "reason_codes": ["PROBE"], "evidence_refs": [],
                "requested_budget": {}, "on_failure": "KEEP_INCUMBENT", "decision_summary": "probe"}
        return ScriptedTransport([reply(stop) for _ in range(n)])

    def test_probe_file_round_trip_and_tamper_check(self):
        evidence = probe(self.settings(), self.out / "probe", allow_live=False, transport=self.stop_replies(2),
                         environ={"OPENROUTER_API_KEY": "k"})
        self.assertTrue(evidence["verified"])
        loaded = load_probe(self.out / "probe/probe.json")
        ledger = LLMLedger(self.out / "l.jsonl", PRICING)
        live_backend(self.settings(), loaded, ledger, allow_live=False, transport=self.stop_replies(1),
                     environ={"OPENROUTER_API_KEY": "k"})
        tampered = json.loads((self.out / "probe/probe.json").read_text())
        tampered["model_id"] = "other"
        (self.out / "probe/probe.json").write_text(json.dumps(tampered))
        with self.assertRaises(Exception):
            load_probe(self.out / "probe/probe.json")

    def invoke(self, args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(args)
        return code, out.getvalue(), err.getvalue()

    def test_live_commands_need_allow_live(self):
        code, _, err = self.invoke(["probe", "--output", str(self.out / "p")])
        self.assertEqual(code, 2)
        self.assertIn("LIVE_DISABLED", err)
        self.assertFalse((self.out / "p").exists())

    def cli_probe_and_live_demo(self, probe_turns, probe_args, run_args):
        config_path = self.out / "live.json"
        config_path.write_text(json.dumps(self.settings()))
        graph_ref = ArtifactStore(self.out / "scratch").put(build_graph(demo_model()))
        transport = ScriptedTransport([e for e in self.stop_replies(probe_turns).entries] + demo_script(graph_ref))
        with patch.object(OpenRouterBackend, "_http_transport", lambda self, request, timeout: transport(request, timeout)), \
                patch.dict("os.environ", {"OPENROUTER_API_KEY": "k"}):
            code, out, err = self.invoke(["probe", "--backend-config", str(config_path), "--output",
                                          str(self.out / "p"), "--allow-live", *probe_args])
            self.assertEqual(code, 0, err)
            code, out, err = self.invoke(["live-demo", "--backend-config", str(config_path), "--probe",
                                          str(self.out / "p/probe.json"), "--output", str(self.out / "run"),
                                          "--allow-live", *run_args])
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual(result["status"], "STOPPED")
        self.assertEqual(result["llm_usage"]["statuses"], {"SUCCESS": len(demo_script(graph_ref))})
        self.assertTrue((self.out / "run/llm_usage.json").exists())
        manifest = json.loads((self.out / "run/run_manifest.json").read_text())
        self.assertTrue(manifest["model"]["live_api_called"])
        return manifest

    def test_cli_probe_and_live_demo_with_patched_http(self):
        """The two-turn probe of the append-only history and a FULL run (the control)."""
        manifest = self.cli_probe_and_live_demo(2, ["--history-mode", "APPEND_ONLY"], ["--context-mode", "FULL"])
        self.assertEqual((manifest["context"]["mode"], manifest["context"]["history_mode"]), ("FULL", "APPEND_ONLY"))

    def test_cli_defaults_probe_and_run_the_bounded_history(self):
        """The defaults (agentic-mpq-context/1): a three-turn probe with a history compaction, then a COMPACT run."""
        manifest = self.cli_probe_and_live_demo(3, [], [])
        self.assertEqual((manifest["context"]["mode"], manifest["context"]["history_mode"]), ("COMPACT", "BOUNDED"))
        self.assertTrue((self.out / "run/llm_histories.json").exists())
        probe_file = json.loads((self.out / "p/probe.json").read_text())
        self.assertEqual(probe_file["history_mode"], "BOUNDED")

    def test_a_run_mode_the_probe_did_not_cover_is_refused(self):
        config_path = self.out / "live.json"
        config_path.write_text(json.dumps(self.settings()))
        transport = self.stop_replies(2)
        with patch.object(OpenRouterBackend, "_http_transport", lambda self, request, timeout: transport(request, timeout)), \
                patch.dict("os.environ", {"OPENROUTER_API_KEY": "k"}):
            code, _, err = self.invoke(["probe", "--backend-config", str(config_path), "--output", str(self.out / "p"),
                                        "--allow-live", "--history-mode", "APPEND_ONLY"])
            self.assertEqual(code, 0, err)
            code, _, err = self.invoke(["live-demo", "--backend-config", str(config_path), "--probe",
                                        str(self.out / "p/probe.json"), "--output", str(self.out / "run"), "--allow-live"])
        self.assertEqual(code, 2)
        self.assertIn("CAPABILITY_UNVERIFIED", err)


class MILPCapTests(unittest.TestCase):
    def test_exact_cap_is_feasible_and_never_exceeded(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("scipy not installed")
        from agentic_mpq.tools import solve_allocation
        sites = [{"id": f"s{i}", "candidates": [{"id": "lo", "cost": 3.0, "size_bytes": 1.0000001, "bops": 1},
                                                {"id": "hi", "cost": 1.0, "size_bytes": 2.0000003, "bops": 1}]}
                 for i in range(3)]
        problem = {"backend": "MILP_HIGHS", "cost_unit": "u", "time_limit_seconds": 5,
                   "constraints": {"max_size_bytes": 4.0000005, "max_bops": 10}, "sites": sites}
        result = solve_allocation(problem)
        self.assertEqual(result["status"], "OPTIMAL", result)
        self.assertLessEqual(result["size_bytes"], 4.0000005)


if __name__ == "__main__":
    unittest.main()
