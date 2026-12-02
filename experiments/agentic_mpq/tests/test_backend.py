import copy
import json
import unittest

from handoff import BLOCKED_REPORT

from agentic_mpq.backend import BackendError, HTTPResponse, MockBackend, OpenRouterBackend


def config():
    return {
        "provider": "OPENROUTER", "model_id": "claude-sonnet-5-5",
        "model_env": "OPENROUTER_MODEL", "api_key_env": "OPENROUTER_API_KEY",
        "model_resolution": {"allow_role_model_override": False},
        "routing": {"provider_only": ["test-provider"], "allow_fallbacks": False, "require_parameters": True},
        "request": {"max_output_tokens": 100, "request_timeout_seconds": 1, "max_attempts": 1, "stream": False,
                    "reasoning_effort": None, "include_usage": True},
        "budgets": {"max_llm_tokens": 10000, "max_usd": 10},
        "retry_policy": {"backoff_seconds": 0.01},
        "tool_protocol": {"strict": False, "tool_choice": "auto", "preserve_reasoning_details": True},
        "capability_probe": {"verified": True, "evidence_ref": "fixture://probe",
                             "provider": "test-provider", "model_id": "claude-sonnet-5-5",
                             "supported_parameters": ["tools", "tool_choice", "max_tokens"],
                             "tool_choice": "auto", "reasoning_effort": None, "preserve_reasoning_details": True},
    }


def proposal(action_id="a1"):
    return {"action_id": action_id, "action": "RETURN", "targets": [], "arguments": dict(BLOCKED_REPORT)}


def without_id(action):
    return {k: v for k, v in action.items() if k != "action_id"}


def observation(task="task-1"):
    return {"task_id": task, "role_prompt": "Return one authorized action.", "allowed_actions": ["RETURN"]}


def response(action=None, *, usage=True):
    body = {"id": "request-fixture", "model": "claude-sonnet-5-5", "provider": "test-provider",
            "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
                {"id": "call-fixture", "type": "function", "function": {"name": "submit_action", "arguments": json.dumps(action or proposal())}}
            ]}}]}
    if usage:
        body["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.001}
    return HTTPResponse(200, body)


class Harness:
    def __init__(self, responses=None):
        self.responses = list(responses or [response()])
        self.requests = []
        self.records = []
        self.events = []
        self.grants = 0

    def authorize(self, metadata):
        self.events.append("authorize")
        self.grants += 1
        return {"authorized": True, "reservation_id": f"r{self.grants}", "token_upper_bound": 200, "usd_upper_bound": 0.1}

    def transport(self, request, timeout):
        self.events.append("transport")
        self.requests.append(copy.deepcopy(request))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def record(self, record):
        self.events.append("record")
        self.records.append(copy.deepcopy(record))

    def backend(self, settings=None, **kwargs):
        return OpenRouterBackend(settings or config(), transport=self.transport,
                                 before_attempt=self.authorize, after_attempt=self.record,
                                 environ={"OPENROUTER_API_KEY": "test-secret-never-log"}, sleeper=lambda delay: None, **kwargs)


class MockBackendTests(unittest.TestCase):
    def test_role_mismatch_does_not_consume_script(self):
        backend = MockBackend([{"role": "search", "proposal": proposal()}])
        with self.assertRaises(BackendError) as error:
            backend.propose("evaluation", observation())
        self.assertEqual(error.exception.code, "SCRIPT_ROLE_MISMATCH")
        self.assertEqual(backend.position, 0)
        self.assertEqual(backend.propose("search", observation()), proposal())

    def test_script_is_copied_and_actions_must_be_allowed(self):
        script = [{"role": "search", "proposal": proposal()}]
        backend = MockBackend(script)
        script[0]["proposal"]["action"] = "BAD"
        with self.assertRaises(BackendError):
            backend.propose("search", {"allowed_actions": ["SOLVE_MILP"]})
        self.assertEqual(backend.propose("search", observation())["action"], "RETURN")


class OpenRouterBackendTests(unittest.TestCase):
    def test_submit_action_request_and_accounting_order(self):
        harness = Harness()
        backend = harness.backend()
        action = backend.propose("search", observation())
        self.assertEqual(without_id(action), without_id(proposal()))
        self.assertEqual(action["action_id"], "llm:task-1:0001")   # assigned by the adapter, not the model
        body = harness.requests[0]["body"]
        self.assertEqual(body["model"], "claude-sonnet-5-5")
        self.assertEqual(body["tools"][0]["function"]["name"], "submit_action")
        self.assertEqual(body["tool_choice"], "auto")               # forced tool use is rejected by the model
        self.assertNotIn("parallel_tool_calls", body)               # no endpoint of the model supports it
        self.assertEqual(body["usage"], {"include": True})
        self.assertNotIn("reasoning", body)
        self.assertEqual(harness.events, ["authorize", "transport", "record"])
        self.assertEqual(harness.records[0]["usage"]["total_tokens"], 15)
        self.assertNotIn("test-secret-never-log", json.dumps(backend.attempts))

    def test_same_model_for_roles_and_correct_tool_result_history(self):
        harness = Harness([response(), response(proposal("a2")), response(proposal("a3"))])
        backend = harness.backend()
        action = backend.propose("search", observation())
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertEqual(error.exception.code, "RESULT_REQUIRED")
        backend.record_result("search", action, {"status": "SUCCESS"}, task_id="task-1")
        backend.propose("search", observation())
        backend.propose("evaluation", observation("eval-1"))
        messages = harness.requests[1]["body"]["messages"]
        self.assertEqual(messages[-2]["role"], "tool")
        self.assertEqual(messages[-2]["tool_call_id"], "call-fixture")
        self.assertEqual({request["body"]["model"] for request in harness.requests}, {"claude-sonnet-5-5"})
        self.assertNotIn("tool", [message["role"] for message in harness.requests[2]["body"]["messages"]])

    def test_environment_model_precedence_is_recorded_and_probe_must_match(self):
        settings = config()
        settings["capability_probe"]["model_id"] = "explicit-env-model"
        harness = Harness()
        backend = OpenRouterBackend(settings, transport=harness.transport, before_attempt=harness.authorize,
                                    after_attempt=harness.record,
                                    environ={"OPENROUTER_API_KEY": "secret", "OPENROUTER_MODEL": "explicit-env-model"})
        self.assertEqual(backend.model_id, "explicit-env-model")
        self.assertEqual(backend.model_source, "environment.OPENROUTER_MODEL")

    def test_missing_finite_limits_or_probe_rejects_before_transport(self):
        for path, value in [(('request', 'max_output_tokens'), None), (('request', 'max_attempts'), float('inf')),
                            (('budgets', 'max_usd'), 0), (('tool_protocol', 'strict'), None),
                            (('capability_probe', 'verified'), False)]:
            with self.subTest(path=path):
                settings = config()
                settings[path[0]][path[1]] = value
                harness = Harness()
                with self.assertRaises(BackendError):
                    harness.backend(settings)
                self.assertEqual(harness.requests, [])

    def test_no_network_is_default_even_when_key_exists(self):
        harness = Harness()
        with self.assertRaises(BackendError) as error:
            OpenRouterBackend(config(), before_attempt=harness.authorize, after_attempt=harness.record,
                              environ={"OPENROUTER_API_KEY": "secret"})
        self.assertEqual(error.exception.code, "LIVE_DISABLED")

    def test_denied_grant_makes_no_request(self):
        harness = Harness()
        backend = harness.backend()
        backend.before_attempt = lambda metadata: {"authorized": False}
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertEqual(error.exception.code, "BUDGET_DENIED")
        self.assertEqual(harness.requests, [])

    def test_strict_mode_needs_action_specific_schema_builder(self):
        settings = config()
        settings["tool_protocol"]["strict"] = True
        settings["capability_probe"]["strict_supported"] = True
        with self.assertRaises(BackendError) as error:
            Harness().backend(settings)
        self.assertEqual(error.exception.code, "SCHEMA_UNVERIFIED")

    def test_reported_usage_over_grant_does_not_return_an_action(self):
        result = response()
        result.body["usage"]["cost"] = 1.0
        harness = Harness([result])
        backend = harness.backend()
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertEqual(error.exception.code, "USAGE_BOUND_EXCEEDED")
        self.assertEqual(harness.records[0]["usage"]["cost"], 1.0)
        self.assertEqual(harness.records[0]["status"], "USAGE_BOUND_EXCEEDED")

    def test_different_returned_model_is_not_silently_accepted(self):
        result = response()
        result.body["model"] = "different-model"
        harness = Harness([result])
        backend = harness.backend()
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertEqual(error.exception.code, "MODEL_MISMATCH")
        self.assertEqual(harness.records[0]["actual_model"], "different-model")

    def test_http_200_error_missing_multiple_or_wrong_calls_rejected(self):
        bodies = []
        good = response().body
        bodies.append({"error": {"message": "sensitive-provider-error"}})
        missing = copy.deepcopy(good)
        missing["choices"][0]["message"]["tool_calls"] = []
        bodies.append(missing)
        multiple = copy.deepcopy(good)
        multiple["choices"][0]["message"]["tool_calls"] *= 2
        bodies.append(multiple)
        wrong = copy.deepcopy(good)
        wrong["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "shell"
        bodies.append(wrong)
        truncated = copy.deepcopy(good)
        truncated["choices"][0]["finish_reason"] = "length"
        bodies.append(truncated)
        for body in bodies:
            with self.subTest(body=body):
                harness = Harness([HTTPResponse(200, body)])
                backend = harness.backend()
                with self.assertRaises(BackendError):
                    backend.propose("search", observation())
                self.assertEqual(harness.records[0]["status"], "PROTOCOL_ERROR")
                self.assertEqual(len(harness.requests), 1)
                self.assertNotIn("test-secret-never-log", json.dumps(backend.attempts))

    def test_unknown_usage_is_not_zero_and_reservation_stays_charged(self):
        harness = Harness([response(usage=False)])
        backend = harness.backend()
        backend.propose("search", observation())
        record = harness.records[0]
        self.assertEqual(record["usage"]["cost"], "UNKNOWN")
        self.assertEqual(record["usage_status"], "PENDING_RECONCILIATION")
        self.assertEqual(backend._charged_tokens, 200)
        self.assertEqual(backend._charged_usd, 0.1)

    def test_timeout_is_not_retried_and_exception_is_sanitized(self):
        harness = Harness([TimeoutError("test-secret-never-log")])
        settings = config()
        settings["request"]["max_attempts"] = 3
        backend = harness.backend(settings)
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertTrue(error.exception.reconciliation_required)
        self.assertNotIn("test-secret-never-log", str(error.exception))
        self.assertEqual(len(harness.requests), 1)
        self.assertEqual(harness.records[0]["usage_status"], "PENDING_RECONCILIATION")

    def test_opt_in_transport_retry_keeps_the_failed_reservation(self):
        harness = Harness([TimeoutError("test-secret-never-log"), response()])
        settings = config()
        settings["request"]["max_attempts"] = 2
        settings["retry_policy"]["retry_transport_failures"] = True
        backend = harness.backend(settings)
        backend.propose("search", observation())
        self.assertEqual(harness.grants, 2)
        self.assertEqual([record["status"] for record in harness.records], ["TRANSPORT_FAILURE", "SUCCESS"])
        self.assertEqual(harness.records[0]["usage_status"], "PENDING_RECONCILIATION")
        self.assertEqual(backend._charged_tokens, 200 + 15)          # the failed attempt stays at its upper bound
        harness = Harness([TimeoutError(), TimeoutError()])            # bounded by max_attempts
        backend = harness.backend(settings)
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertEqual(error.exception.code, "TRANSPORT_FAILURE")
        self.assertEqual(len(harness.requests), 2)
        settings["retry_policy"]["retry_transport_failures"] = "yes"
        with self.assertRaises(BackendError):
            Harness().backend(settings)

    def test_retry_requires_new_grant_and_is_bounded(self):
        harness = Harness([HTTPResponse(503, {}), response()])
        settings = config()
        settings["request"]["max_attempts"] = 2
        backend = harness.backend(settings)
        backend.propose("search", observation())
        self.assertEqual(harness.grants, 2)
        self.assertEqual([record["status"] for record in harness.records], ["HTTP_ERROR", "SUCCESS"])
        self.assertEqual(backend._charged_tokens, 215)

    def test_action_validator_rejects_before_return(self):
        harness = Harness()
        def reject(action):
            raise ValueError("private validation details")
        backend = harness.backend(validator=reject)
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertEqual(error.exception.code, "ACTION_INVALID")
        self.assertNotIn("private validation details", str(error.exception))

    def test_wrong_role_and_shared_budget_limit_prevent_requests(self):
        harness = Harness()
        backend = harness.backend()
        with self.assertRaises(BackendError):
            backend.propose("compiler", observation())
        backend._charged_tokens = 9990
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertEqual(error.exception.code, "BUDGET_EXCEEDED")
        self.assertEqual(harness.requests, [])


class LiveProtocolTests(unittest.TestCase):
    """Request/response shapes needed by the shared model on OpenRouter (checked offline)."""

    def text_reply(self):
        return HTTPResponse(200, {"id": "r", "model": "claude-sonnet-5-5", "choices": [{"finish_reason": "stop",
                                  "message": {"role": "assistant", "content": "I would stop now."}}],
                                  "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.0}})

    def test_reply_without_tool_call_is_recorded_for_the_next_request(self):
        harness = Harness([self.text_reply(), response()])
        backend = harness.backend()
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertTrue(error.exception.observation_recorded)
        self.assertEqual(error.exception.code, "PROTOCOL_ERROR")
        backend.propose("search", observation())
        messages = harness.requests[1]["body"]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[2]["content"], "I would stop now.")

    def test_invalid_tool_call_gets_an_error_tool_result(self):
        bad = response({"action": "NOT_ALLOWED", "targets": [], "arguments": {}})
        harness = Harness([bad, response()])
        backend = harness.backend()
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertEqual(error.exception.code, "ACTION_NOT_ALLOWED")
        backend.propose("search", observation())
        messages = harness.requests[1]["body"]["messages"]
        self.assertEqual(messages[3]["role"], "tool")
        self.assertEqual(messages[3]["tool_call_id"], "call-fixture")
        self.assertIn("ACTION_NOT_ALLOWED", messages[3]["content"])

    def test_handoff_arguments_are_checked_locally_with_the_runtime_validators(self):
        # agentic-mpq-task/1: an empty RETURN, or a delegation without a task_request, is an invalid reply whose
        # error goes back to the model as the tool result; a valid report passes
        old_return = response({"action": "RETURN", "targets": [], "arguments": {}})
        bare_delegation = response({"action": "REQUEST_ESTIMATE", "targets": [], "arguments": {"max_local_steps": 2}})
        harness = Harness([old_return, bare_delegation, response()])
        backend = harness.backend()
        obs = {**observation(), "allowed_actions": ["RETURN", "REQUEST_ESTIMATE"]}
        for _ in range(2):
            with self.assertRaises(BackendError) as error:
                backend.propose("search", obs)
            self.assertEqual(error.exception.code, "ACTION_INVALID")
        self.assertEqual(backend.propose("search", obs)["arguments"]["completion_status"], "BLOCKED")
        messages = harness.requests[2]["body"]["messages"]
        self.assertIn("schema_version", [m for m in messages if m["role"] == "tool"][0]["content"])
        self.assertIn("task_request", [m for m in messages if m["role"] == "tool"][1]["content"])

    def test_history_is_append_only_and_keeps_reasoning_details(self):
        reply = response()
        reply.body["choices"][0]["message"].update(content="Returning.", reasoning_details=[{"type": "reasoning.text", "signature": "s"}])
        for preserve in (True, False):
            with self.subTest(preserve=preserve):
                settings = config()
                settings["tool_protocol"]["preserve_reasoning_details"] = preserve
                settings["capability_probe"]["preserve_reasoning_details"] = preserve
                harness = Harness([copy.deepcopy(reply), response()])
                backend = harness.backend(settings)
                action = backend.propose("search", observation())
                backend.record_result("search", action, {"status": "SUCCESS"}, task_id="task-1")
                backend.propose("search", observation())
                assistant = harness.requests[1]["body"]["messages"][2]
                self.assertEqual(assistant["content"], "Returning.")
                self.assertEqual("reasoning_details" in assistant, preserve)

    def test_http_error_detail_is_kept_without_the_key(self):
        body = {"error": {"code": 400, "message": "tool_choice is not supported test-secret-never-log",
                          "metadata": {"provider_name": "Anthropic"}}}
        harness = Harness([HTTPResponse(400, body)])
        backend = harness.backend()
        with self.assertRaises(BackendError) as error:
            backend.propose("search", observation())
        self.assertIn("tool_choice is not supported", str(error.exception))
        self.assertNotIn("test-secret-never-log", str(error.exception) + json.dumps(backend.attempts))
        self.assertEqual(harness.records[0]["error_detail"]["provider"], "Anthropic")

    def test_forced_tool_choice_and_unresolved_settings_are_rejected(self):
        for path, value in [(("tool_protocol", "tool_choice"), {"type": "function", "function": {"name": "submit_action"}}),
                            (("tool_protocol", "preserve_reasoning_details"), None),
                            (("request", "include_usage"), None), (("request", "reasoning_effort"), "extreme")]:
            with self.subTest(path=path):
                settings = config()
                settings[path[0]][path[1]] = value
                with self.assertRaises(BackendError):
                    Harness().backend(settings)

    def test_reasoning_effort_is_sent_and_must_be_probed(self):
        settings = config()
        settings["request"]["reasoning_effort"] = "low"
        with self.assertRaises(BackendError) as error:
            Harness().backend(settings)
        self.assertEqual(error.exception.code, "CAPABILITY_UNVERIFIED")
        settings["capability_probe"].update(reasoning_effort="low", supported_parameters=["tools", "tool_choice", "max_tokens", "reasoning"])
        harness = Harness()
        harness.backend(settings).propose("search", observation())
        self.assertEqual(harness.requests[0]["body"]["reasoning"], {"effort": "low"})

    def test_probed_canonical_model_slug_is_accepted(self):
        result = response()
        result.body["model"] = "claude-sonnet-5-5-20260928"
        settings = config()
        settings["capability_probe"]["response_model_ids"] = ["claude-sonnet-5-5-20260928"]
        harness = Harness([result])
        harness.backend(settings).propose("search", observation())
        self.assertEqual(harness.records[0]["status"], "SUCCESS")

    def test_probe_runs_two_turns_and_produces_matching_evidence(self):
        from agentic_mpq.backend import run_capability_probe
        stop = {"action": "STOP", "targets": [], "arguments": {}, "reason_codes": ["PROBE"], "evidence_refs": [],
                "requested_budget": {}, "on_failure": "KEEP_INCUMBENT", "decision_summary": "probe"}
        replies = [response(stop), response(stop)]
        for reply in replies:
            reply.body["model"] = "claude-sonnet-5-5-20260928"
        harness = Harness(replies)
        settings = config()
        settings.pop("capability_probe")
        evidence = run_capability_probe(settings, before_attempt=harness.authorize, after_attempt=harness.record,
                                        transport=harness.transport, environ={"OPENROUTER_API_KEY": "k"})
        self.assertTrue(evidence["verified"], evidence["error"])
        self.assertEqual(evidence["response_model_ids"], ["claude-sonnet-5-5-20260928"])
        self.assertEqual(len(harness.requests[1]["body"]["messages"]), 5)   # system, user, assistant, tool, user
        settings["capability_probe"] = evidence
        later = Harness([response(stop)])
        later.responses[0].body["model"] = "claude-sonnet-5-5-20260928"
        later.backend(settings).propose("coordinator", {"task_id": "c", "role_prompt": "p", "allowed_actions": ["STOP"]})

    def test_probe_rejects_a_substituted_model(self):
        from agentic_mpq.backend import run_capability_probe
        reply = response()
        reply.body["model"] = "another/model"
        harness = Harness([reply])
        settings = config()
        evidence = run_capability_probe(settings, before_attempt=harness.authorize, after_attempt=harness.record,
                                        transport=harness.transport, environ={"OPENROUTER_API_KEY": "k"})
        self.assertFalse(evidence["verified"])
        self.assertEqual(evidence["error"]["code"], "MODEL_MISMATCH")


if __name__ == "__main__":
    unittest.main()
