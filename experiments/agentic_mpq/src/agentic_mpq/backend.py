"""Shared model backend with explicit authorization and offline test transports.

The backend never executes the action it returns. Runtime remains responsible
for action-specific validation, task grants, and committing numerical results.
Network requests require ``allow_live=True`` plus per-attempt budget callbacks.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request


from .context import (CONTEXT_VERSION, ContextBudgetError, HistoryManager, TokenEstimator, measure_request,
                      resolve_settings)
from .contracts import ContractError, RESOURCES
from .taskflow import OUTPUTS_BY_ACTION, TASK_SCHEMA, validate_delegation_arguments, validate_return_report

ROLES = frozenset({"coordinator", "quantization_policy", "evaluation", "search"})
# No OpenRouter endpoint of the shared model accepts parallel_tool_calls, and the model rejects a
# forced tool_choice, so the request uses tool_choice "auto" and the Runtime checks the single call.
REQUIRED_PARAMETERS = {"tools", "tool_choice", "max_tokens"}
REASONING_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})


class BackendError(RuntimeError):
    """``observation_recorded``: the reply was invalid but is in the task history with an error tool
    result, so the Runtime records a rejected step and asks again instead of ending the run.
    ``detail``: e.g. the block sizes of a request that did not fit (CONTEXT_BUDGET_EXCEEDED)."""

    def __init__(self, code: str, message: str, *, reconciliation_required: bool = False,
                 observation_recorded: bool = False, detail: dict | None = None):
        super().__init__(message)
        self.code = code
        self.reconciliation_required = reconciliation_required
        self.observation_recorded = observation_recorded
        self.detail = detail


class _InvalidReply(Exception):
    def __init__(self, code: str, message: str, assistant: dict[str, Any] | None):
        super().__init__(message)
        self.code, self.assistant = code, assistant


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    body: dict[str, Any]
    headers: Mapping[str, str] | None = None


def _positive(value: Any, name: str, *, integer: bool = False) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackendError("CONFIG_INVALID", f"{name} must be a positive finite number")
    if not math.isfinite(value) or value <= 0 or (integer and int(value) != value):
        raise BackendError("CONFIG_INVALID", f"{name} must be a positive finite number")
    return int(value) if integer else value


def _role(role: str) -> None:
    if role not in ROLES:
        raise BackendError("INVALID_ROLE", "Only the four configured policy roles may call the backend")


def _basic_action(action: Any) -> dict[str, Any]:
    if not isinstance(action, dict) or not isinstance(action.get("action"), str):
        raise BackendError("ACTION_INVALID", "submit_action requires an action object")
    if not isinstance(action.get("targets", []), list) or not all(
        isinstance(target, str) for target in action.get("targets", [])
    ):
        raise BackendError("ACTION_INVALID", "Action targets must be a string list")
    if not isinstance(action.get("arguments", {}), dict):
        raise BackendError("ACTION_INVALID", "Action arguments must be an object")
    if action.get("target_scope_ref", 0) in (None, ""):     # "no scope ref": the explicit targets apply
        action = {k: v for k, v in action.items() if k != "target_scope_ref"}
    if "target_scope_ref" in action:              # agentic-mpq-action/0.2: all of the task's targets, by ref
        if not isinstance(action["target_scope_ref"], str) or not action["target_scope_ref"]:
            raise BackendError("ACTION_INVALID", "target_scope_ref must be a nonempty scope ref")
        if action.get("targets"):
            raise BackendError("ACTION_INVALID", "targets must be [] when target_scope_ref is given")
    return action


class MockBackend:
    """Return a predetermined policy trace, with role/order checking.

    Script entries are ``{"role": "search", "proposal": {...}}``. They model
    policy decisions, not results of real inference or quality measurements.
    """

    def __init__(self, script: list[dict[str, Any]]):
        self.script = copy.deepcopy(script)
        self.position = 0
        self.results: list[dict[str, Any]] = []
        self.mode = "SCRIPTED_MOCK"

    def propose(self, role: str, observation: dict[str, Any]) -> dict[str, Any]:
        _role(role)
        if self.position >= len(self.script):
            raise BackendError("SCRIPT_EXHAUSTED", "No scripted proposal remains")
        entry = self.script[self.position]
        if entry.get("role") != role:
            raise BackendError("SCRIPT_ROLE_MISMATCH", "Scripted role does not match the scheduled task")
        # a scripted step is a proposal, or a function of the observation (e.g. a RETURN that states the Runtime's
        # completion preview); either way it is a scripted decision, not a measurement
        scripted = entry["proposal"](observation) if callable(entry["proposal"]) else entry["proposal"]
        proposal = _basic_action(copy.deepcopy(scripted))
        allowed = observation.get("allowed_actions")
        if allowed is not None and proposal["action"] not in allowed:
            raise BackendError("ACTION_NOT_ALLOWED", "Scripted action is not allowed by this observation")
        self.position += 1
        return proposal

    def record_result(self, role: str, proposal: dict[str, Any], result: dict[str, Any], *,
                      task_id: str | None = None) -> None:
        _role(role)
        self.results.append({"role": role, "proposal": copy.deepcopy(proposal), "result": copy.deepcopy(result)})


class OpenRouterBackend:
    """One shared model, four isolated task histories, one submit_action call.

    ``transport`` accepts ``(request_dict, timeout)`` and returns HTTPResponse.
    The request dict contains headers (including the secret); it must not be
    logged by the transport. Only sanitized metadata enters ``attempts``.

    ``before_attempt(metadata)`` must return ``authorized=True``, a unique
    ``reservation_id``, and finite ``token_upper_bound`` / ``usd_upper_bound``.
    ``after_attempt(record)`` settles that reservation externally. Unknown usage
    retains its upper bound internally and is explicitly pending reconciliation.

    Assistant replies are kept as returned (with ``reasoning_details`` only when
    ``tool_protocol.preserve_reasoning_details``), because the shared model checks replayed history.
    Each (role, task) history is a context.HistoryManager: the request carries all of it (APPEND_ONLY, the
    default and FULL mode) or a bounded view (BOUNDED, set by ``bind_context``; needs a probe of that mode).
    ``probe_mode`` is used only by ``run_capability_probe`` to produce the evidence that normal
    construction requires.
    """

    def __init__(
        self, config: dict[str, Any], *,
        transport: Callable[[dict[str, Any], float], HTTPResponse] | None = None,
        before_attempt: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        after_attempt: Callable[[dict[str, Any]], None] | None = None,
        validator: Callable[[dict[str, Any]], Any] | None = None,
        schema_builder: Callable[[str, list[str]], dict[str, Any]] | None = None,
        environ: Mapping[str, str] | None = None,
        allow_live: bool = False,
        sleeper: Callable[[float], None] = time.sleep,
        probe_mode: bool = False,
        estimator: TokenEstimator | None = None,
    ):
        self.config = copy.deepcopy(config)
        env = os.environ if environ is None else environ
        model_env = config.get("model_env", "OPENROUTER_MODEL")
        from_env = env.get(model_env, "").strip()
        self.model_id = from_env or config.get("model_id")
        self.model_source = f"environment.{model_env}" if from_env else "model_id"
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise BackendError("CONFIG_INVALID", "A nonempty shared model_id is required")
        resolution = config.get("model_resolution", {})
        if resolution.get("allow_role_model_override", False) or config.get("role_models"):
            raise BackendError("CONFIG_INVALID", "Role model overrides are not supported")
        if config.get("provider") != "OPENROUTER":
            raise BackendError("CONFIG_INVALID", "This adapter requires provider OPENROUTER")
        self.model_id = self.model_id.strip()
        self._key = env.get(config.get("api_key_env", "OPENROUTER_API_KEY"), "")
        if not self._key:
            raise BackendError("CONFIG_INVALID", "The configured API key environment variable is missing")
        routing = config.get("routing", {})
        self.providers = routing.get("provider_only")
        if not isinstance(self.providers, list) or len(self.providers) != 1 or not isinstance(self.providers[0], str) or not self.providers[0].strip():
            raise BackendError("CONFIG_INVALID", "Exactly one verified provider slug is required")
        if routing.get("allow_fallbacks") is not False or routing.get("require_parameters") is not True:
            raise BackendError("CONFIG_INVALID", "Controlled routing requires parameters and disables fallback")
        protocol = config.get("tool_protocol", {})
        self.strict = protocol.get("strict")
        if not isinstance(self.strict, bool):
            raise BackendError("CONFIG_INVALID", "tool_protocol.strict must be explicitly resolved")
        if self.strict and schema_builder is None:
            raise BackendError("SCHEMA_UNVERIFIED", "Strict mode requires a verified action-specific schema builder")
        if protocol.get("tool_choice") != "auto":
            raise BackendError("CONFIG_INVALID", "tool_protocol.tool_choice must be \"auto\": the shared model rejects forced tool use")
        self.preserve_reasoning = protocol.get("preserve_reasoning_details")
        if not isinstance(self.preserve_reasoning, bool):
            raise BackendError("CONFIG_INVALID", "tool_protocol.preserve_reasoning_details must be explicitly resolved")
        request = config.get("request", {})
        self.max_output = _positive(request.get("max_output_tokens"), "request.max_output_tokens", integer=True)
        self.timeout = _positive(request.get("request_timeout_seconds"), "request.request_timeout_seconds")
        self.max_attempts = _positive(request.get("max_attempts"), "request.max_attempts", integer=True)
        if request.get("stream", False) is not False:
            raise BackendError("CONFIG_INVALID", "Streaming is not implemented")
        self.reasoning_effort = request.get("reasoning_effort")
        if self.reasoning_effort is not None and self.reasoning_effort not in REASONING_EFFORTS:
            raise BackendError("CONFIG_INVALID", f"request.reasoning_effort must be null or one of {sorted(REASONING_EFFORTS)}")
        self.include_usage = request.get("include_usage")
        if not isinstance(self.include_usage, bool):
            raise BackendError("CONFIG_INVALID", "request.include_usage must be explicitly resolved")
        self.sent_parameters = sorted(REQUIRED_PARAMETERS | ({"reasoning"} if self.reasoning_effort else set()))
        budgets = config.get("budgets", {})
        self.max_tokens = _positive(budgets.get("max_llm_tokens"), "budgets.max_llm_tokens", integer=True)
        self.max_usd = _positive(budgets.get("max_usd"), "budgets.max_usd")
        retry = config.get("retry_policy", {})
        self.backoff = _positive(retry.get("backoff_seconds"), "retry_policy.backoff_seconds")
        # opt-in: a transport failure (no response, e.g. a timeout) is sent again while attempts remain; the failed
        # attempt keeps its reserved upper bound as its charge (PENDING_RECONCILIATION), so a retry never hides cost
        self.retry_transport = retry.get("retry_transport_failures", False)
        if not isinstance(self.retry_transport, bool):
            raise BackendError("CONFIG_INVALID", "retry_policy.retry_transport_failures must be true or false")
        self.probe_mode = probe_mode
        self.accepted_models = {self.model_id}
        if not probe_mode:
            probe = config.get("capability_probe", {})
            if (probe.get("verified") is not True or not probe.get("evidence_ref")
                    or probe.get("provider") != self.providers[0]
                    or probe.get("model_id") != self.model_id
                    or not set(self.sent_parameters).issubset(set(probe.get("supported_parameters", [])))
                    or probe.get("tool_choice") != "auto"
                    or probe.get("reasoning_effort") != self.reasoning_effort
                    or probe.get("preserve_reasoning_details") is not self.preserve_reasoning
                    or (self.strict and probe.get("strict_supported") is not True)):
                raise BackendError("CAPABILITY_UNVERIFIED", "A matching tool-calling capability probe is required")
            self.accepted_models |= set(probe.get("response_model_ids", []))
        self.before_attempt = before_attempt
        self.after_attempt = after_attempt
        self.validator = validator
        self.schema_builder = schema_builder
        self.sleeper = sleeper
        self.attempts: list[dict[str, Any]] = []
        self.estimator = estimator or TokenEstimator()     # the ledger's estimator, so both count alike
        self.context = resolve_settings(None)               # FULL / APPEND_ONLY until bind_context
        self._store = None
        self._saved_histories: dict[str, Any] = {}
        self._histories: dict[tuple[str, str], HistoryManager] = {}
        self._pending: dict[tuple[str, str], tuple[str, str | None]] = {}
        self._proposed: dict[tuple[str, str], dict[str, Any]] = {}   # the proposal each pending call returned
        self._resumed: set[tuple[str, str]] = set()                    # pending calls restored from a saved history
        self._charged_tokens = 0
        self._charged_usd = 0.0
        self._reservation_ids: set[str] = set()
        self._proposals = 0
        if transport is None and not allow_live:
            raise BackendError("LIVE_DISABLED", "Live requests require explicit allow_live=True")
        if before_attempt is None or after_attempt is None:
            raise BackendError("AUTHORIZATION_REQUIRED", "Per-attempt authorization and usage callbacks are required")
        self.transport = transport or self._http_transport
        self.mode = "OPENROUTER" if transport is None else "INJECTED_TRANSPORT"
        self.url = config.get("base_url", "https://openrouter.ai/api/v1").rstrip("/") + config.get("endpoint", "/chat/completions")
        if transport is None and self.url != "https://openrouter.ai/api/v1/chat/completions":
            raise BackendError("CONFIG_INVALID", "Live transport is restricted to the configured OpenRouter endpoint")

    @staticmethod
    def _context(role: str, observation: dict[str, Any]) -> tuple[str, str]:
        return role, str(observation.get("task_id", role))

    def bind_context(self, settings: dict, *, store=None, committed_ids=(), prompts=None) -> None:
        """The run's agentic-mpq-context/1 settings (Runtime.attach calls this once). BOUNDED histories need a probe
        that verified a tool round trip after a history compaction; histories are then saved in ``store`` when a
        reply is accepted and when its result is recorded, and restored on resume.

        committed_ids: the action ids the Runtime has already committed; new ids continue after the highest one, so
        a resumed backend never reuses an id (a reused id would be refused, or replayed as the old request).
        prompts: role -> role prompt, to restore the histories whose last tool call still waits for its result
        (``pending_proposals``)."""
        self._seed_ids(committed_ids)
        settings = resolve_settings(settings)
        if self._histories and settings != self.context:
            raise BackendError("CONFIG_INVALID", "Context settings cannot change after requests were made")
        if settings["history_mode"] == "BOUNDED" and not self.probe_mode:
            probe = self.config.get("capability_probe", {})
            if probe.get("history_mode") != "BOUNDED" or probe.get("context_version") != CONTEXT_VERSION:
                raise BackendError("CAPABILITY_UNVERIFIED", "BOUNDED history needs a capability probe of that mode "
                                                            "(a probe of the append-only history does not cover it)")
        self.context = settings
        self._store = store if settings["history_mode"] == "BOUNDED" else None
        if self._store is not None and (self._store.root / "llm_histories.json").exists():
            self._saved_histories = json.loads((self._store.root / "llm_histories.json").read_text())
            for key, saved in self._saved_histories.items():
                if not saved.get("pending"):
                    continue
                context = tuple(key.split("\u0000", 1))
                if context in self._histories:
                    continue
                prompt = (prompts or {}).get(context[0])
                if prompt is None:
                    raise BackendError("CONTEXT_RESTORE_MISMATCH", f"the saved history of {context} waits for a tool "
                                                                   "result; its role prompt is needed to restore it")
                history = self._history(context, prompt)
                proposal = self._store.get(saved["pending"]["proposal_ref"])
                calls = history.pending_calls()
                if calls != [saved["pending"]["call_id"]]:
                    raise BackendError("CONTEXT_RESTORE_MISMATCH", "the saved pending call does not match its history")
                self._pending[context] = (calls[0], proposal.get("action_id"))
                self._proposed[context] = proposal
                self._resumed.add(context)
                self._seed_ids([proposal.get("action_id")])

    def _seed_ids(self, ids) -> None:
        for action_id in ids:
            match = re.fullmatch(r"llm:.+:(\d+)", action_id) if isinstance(action_id, str) else None
            if match:
                self._proposals = max(self._proposals, int(match.group(1)))

    def pending_proposals(self) -> list[tuple[str, str, dict[str, Any]]]:
        """(role, task_id, proposal) of each restored tool call that still waits for its result."""
        return [(role, task, copy.deepcopy(self._proposed[(role, task)])) for role, task in sorted(self._resumed)
                if (role, task) in self._pending]

    def _history(self, context: tuple[str, str], prompt: str) -> HistoryManager:
        history = self._histories.get(context)
        if history is not None and history.prompt != prompt:
            raise BackendError("CONTEXT_RESTORE_MISMATCH", "the role prompt differs from the one of this history")
        if history is None:
            saved = self._saved_histories.get("\u0000".join(context))
            history = (HistoryManager.restore(prompt, self.context, saved, self._store.get) if saved
                       else HistoryManager(prompt, self.context))
            self._histories[context] = history
        return history

    def _persist(self, context: tuple[str, str]) -> None:
        """Save the (role, task) history. With a call waiting for its result, the waiting turn is saved with the
        proposal it returned: a run interrupted before the result was recorded gives it its result on resume."""
        if self._store is None:
            return
        pending = self._pending.get(context)
        saved = self._histories[context].export(self._store.put, include_pending=pending is not None)
        if pending is not None:
            saved["pending"] = {"call_id": pending[0], "proposal_ref": self._store.put(self._proposed[context])}
        self._saved_histories["\u0000".join(context)] = saved
        self._store.write("llm_histories.json", self._saved_histories)

    def history_info(self) -> dict[str, Any]:
        return {f"{r}|{t}": h.info() for (r, t), h in self._histories.items()}

    def _http_transport(self, request: dict[str, Any], timeout: float) -> HTTPResponse:
        req = urllib.request.Request(request["url"], data=json.dumps(request["body"]).encode(), headers=request["headers"], method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return HTTPResponse(response.status, json.loads(response.read()), dict(response.headers))
        except urllib.error.HTTPError as error:
            # Keep the error object for diagnosis; _error_detail truncates it and redacts the key.
            try:
                body = json.loads(error.read(65536) or b"{}")
            except (ValueError, OSError):
                body = {}
            return HTTPResponse(error.code, body if isinstance(body, dict) else {}, dict(error.headers))

    def _error_detail(self, payload: Any) -> dict[str, Any] | None:
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, dict):
            return None
        def clean(value):
            text = str(value)[:500]
            return text.replace(self._key, "[REDACTED]") if self._key else text
        metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
        return {"code": clean(error.get("code")), "message": clean(error.get("message", "")),
                "provider": clean(metadata.get("provider_name")) if metadata.get("provider_name") else None}

    @staticmethod
    def _schema(allowed: list[str]) -> dict[str, Any]:
        budget = {"type": "object", "properties": {key: {"type": "integer", "minimum": 0} for key in RESOURCES},
                  "additionalProperties": False}
        strings = {"type": "array", "items": {"type": "string"}}
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": allowed},
                "targets": strings,
                "target_scope_ref": {"type": "string", "description": (
                    "Optional, instead of listing targets: the observation's target_scope.ref (all of the task's "
                    "targets); targets must then be [].")},
                "arguments": {"type": "object", "description": (
                    "The chosen action's arguments as its action_guide entry states them. A delegation takes "
                    "{task_request: {objective, input_refs, expected_outputs, version_policy}, max_local_steps?}; "
                    f"RETURN takes {{schema_version: {TASK_SCHEMA}, completion_status, output_refs, decision_summary, "
                    "unresolved_items, suggested_next_action}.")},
                "reason_codes": strings,
                "evidence_refs": strings,
                "decision_summary": {"type": "string"},
                "requested_budget": budget,
                "on_failure": {"type": "string", "enum": ["KEEP_INCUMBENT"]},
            },
            # action_id is assigned by this adapter, so a model cannot reuse or collide IDs.
            "required": ["action", "targets", "arguments", "reason_codes", "evidence_refs",
                         "decision_summary", "requested_budget", "on_failure"],
            "additionalProperties": False,
        }

    def _tools(self, schema: dict[str, Any]) -> list[dict[str, Any]]:
        function = {"name": "submit_action",
                    "description": "Submit exactly one ActionProposal. The Runtime validates and executes it; "
                                   "the observation's action_guide gives each action's arguments.",
                    "parameters": schema}
        if self.strict:
            function["strict"] = True
        return [{"type": "function", "function": function}]

    def _body(self, messages: list[dict[str, Any]], schema: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.model_id, "messages": copy.deepcopy(messages), "stream": False,
            "max_tokens": self.max_output,
            "tools": self._tools(schema),
            "tool_choice": "auto",
            "provider": {"require_parameters": True, "allow_fallbacks": False, "only": self.providers},
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.include_usage:
            body["usage"] = {"include": True}
        return body

    def _model_accepted(self, returned: Any) -> bool:
        if not returned or returned in self.accepted_models:
            return True
        # The probe may see the date-suffixed canonical slug of the requested model; it is recorded
        # in the evidence and accepted afterwards. Any other model is a silent substitution.
        return self.probe_mode and isinstance(returned, str) and returned.startswith(self.model_id + "-")

    def _assistant(self, message: Any) -> dict[str, Any]:
        message = message if isinstance(message, dict) else {}
        calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
        # null content stays null next to tool calls; an empty text block can be rejected after conversion
        content = message.get("content")
        kept = {"role": "assistant", "content": content if content is not None or calls else ""}
        if calls:
            kept["tool_calls"] = copy.deepcopy(calls)
        if self.preserve_reasoning and message.get("reasoning_details") is not None:
            kept["reasoning_details"] = copy.deepcopy(message["reasoning_details"])
        return kept

    def propose(self, role: str, observation: dict[str, Any]) -> dict[str, Any]:
        _role(role)
        allowed = observation.get("allowed_actions")
        if not isinstance(allowed, list) or not allowed or not all(isinstance(a, str) for a in allowed):
            raise BackendError("NO_ALLOWED_ACTION", "Runtime must provide a nonempty allowed_actions list")
        context = self._context(role, observation)
        if context in self._pending:
            raise BackendError("RESULT_REQUIRED", "Record the previous tool result before requesting another action")
        prompt = observation.get("role_prompt")
        if not isinstance(prompt, str) or not prompt:
            raise BackendError("CONFIG_INVALID", "A versioned role_prompt is required")
        history = self._history(context, prompt)
        public_observation = {k: v for k, v in observation.items() if k != "role_prompt"}
        user = {"role": "user", "content": json.dumps(public_observation, allow_nan=False)}
        schema = self.schema_builder(role, allowed) if self.schema_builder else self._schema(allowed)
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise BackendError("SCHEMA_INVALID", "The action schema builder must return an object schema")
        tools = self._tools(schema)
        try:
            # the request is assembled and sized before any authorization: a request that cannot fit is never sent
            messages, plan = history.prepare(user, lambda m: measure_request(m, tools, self.estimator))
        except ContextBudgetError as exc:
            raise BackendError("CONTEXT_BUDGET_EXCEEDED", str(exc), detail={**exc.detail, "role": role,
                                                                             "task_id": context[1]}) from None
        history.commit(user, plan)
        body = self._body(messages, schema)
        size = plan["size"]
        for attempt in range(1, self.max_attempts + 1):       # every retry sends this same prepared request
            metadata = {"role": role, "task_id": context[1], "model_id": self.model_id, "model_source": self.model_source,
                        "provider": self.providers[0], "attempt": attempt, "max_output_tokens": self.max_output,
                        "reasoning_effort": self.reasoning_effort,
                        "input_characters": len(json.dumps(body["messages"])) + len(json.dumps(body["tools"])),
                        "context_size": size, "context_mode": self.context["mode"],
                        "history": {**history.info(), "compacted": plan["compacted"]},
                        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
                        "schema_hash": hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()}
            grant = self.before_attempt(copy.deepcopy(metadata))
            if not isinstance(grant, dict) or grant.get("authorized") is not True:
                raise BackendError("BUDGET_DENIED", "The request was not authorized")
            tokens = _positive(grant.get("token_upper_bound"), "grant.token_upper_bound", integer=True)
            usd = _positive(grant.get("usd_upper_bound"), "grant.usd_upper_bound")
            reservation_id = grant.get("reservation_id")
            if not isinstance(reservation_id, str) or not reservation_id or reservation_id in self._reservation_ids:
                raise BackendError("GRANT_INVALID", "Each attempt requires a unique reservation ID")
            if self._charged_tokens + tokens > self.max_tokens or self._charged_usd + usd > self.max_usd:
                self._finish_attempt({**metadata, "reservation_id": reservation_id, "status": "NOT_SENT",
                                      "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": 0},
                                      "usage_status": "NOT_SENT"})
                raise BackendError("BUDGET_EXCEEDED", "The request exceeds shared LLM budget")
            self._reservation_ids.add(reservation_id)
            self._charged_tokens += tokens
            self._charged_usd += usd
            record = {**metadata, "reservation_id": reservation_id, "usage": {"prompt_tokens": "UNKNOWN", "completion_tokens": "UNKNOWN", "total_tokens": "UNKNOWN", "cost": "UNKNOWN"},
                      "usage_status": "PENDING_RECONCILIATION", "status": "UNKNOWN", "started_at": time.time()}
            request = {"url": self.url, "body": body,
                       "headers": {"Authorization": "Bearer " + self._key, "Content-Type": "application/json"}}
            try:
                response = self.transport(request, self.timeout)
            except Exception:
                record["status"] = "TRANSPORT_FAILURE"
                self._finish_attempt(record)
                if self.retry_transport and attempt < self.max_attempts:
                    self.sleeper(self.backoff * attempt)
                    continue
                raise BackendError("TRANSPORT_FAILURE", "Transport failed; usage requires reconciliation", reconciliation_required=True) from None
            record["http_status"] = response.status
            payload = response.body
            detail = self._error_detail(payload)
            if detail:
                record["error_detail"] = detail
            if isinstance(payload, dict):
                record["request_id"] = payload.get("id")
                record["actual_model"] = payload.get("model")
                record["actual_provider"] = payload.get("provider")
                choices = payload.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    record["finish_reason"] = choices[0].get("finish_reason")
                usage = payload.get("usage", {})
                for key in record["usage"]:
                    value = usage.get(key) if isinstance(usage, dict) else None
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                        record["usage"][key] = value
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens_details"), dict):
                    reasoning = usage["completion_tokens_details"].get("reasoning_tokens")
                    if isinstance(reasoning, int) and not isinstance(reasoning, bool):
                        record["reasoning_tokens"] = reasoning
                used_tokens = record["usage"]["total_tokens"]
                used_usd = record["usage"]["cost"]
                if used_tokens != "UNKNOWN":
                    self._charged_tokens += used_tokens - tokens
                if used_usd != "UNKNOWN":
                    self._charged_usd += used_usd - usd
                if all(value != "UNKNOWN" for value in record["usage"].values()):
                    record["usage_status"] = "REPORTED"
                if ((used_tokens != "UNKNOWN" and used_tokens > tokens)
                        or (used_usd != "UNKNOWN" and used_usd > usd)):
                    record["status"] = "USAGE_BOUND_EXCEEDED"
                    self._finish_attempt(record)
                    raise BackendError("USAGE_BOUND_EXCEEDED", "Reported usage exceeded its authorized upper bound", reconciliation_required=True)
            if response.status != 200:
                record["status"] = "HTTP_ERROR"
                if response.status == 429 and all(v == "UNKNOWN" for v in record["usage"].values()):
                    # rate limited before any generation (OpenRouter does not bill it): no usage, so the attempt's
                    # reservation is released instead of being charged as its upper bound
                    record["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": 0}
                    record["usage_status"] = "REJECTED_NOT_BILLED"
                    self._charged_tokens -= tokens
                    self._charged_usd -= usd
                self._finish_attempt(record)
                if response.status in {429, 502, 503} and attempt < self.max_attempts:
                    delay = self.backoff * attempt
                    retry_after = (response.headers or {}).get("Retry-After")
                    if retry_after:
                        try:
                            delay = max(delay, float(retry_after))
                        except ValueError:
                            raise BackendError("HTTP_ERROR", "Retry-After requires an explicit supported delay") from None
                    if not math.isfinite(delay) or delay > self.timeout:
                        raise BackendError("RETRY_LIMIT", "Retry delay exceeds configured request time limit")
                    self.sleeper(delay)
                    continue
                reason = f": {detail['message']}" if detail else ""
                raise BackendError("HTTP_ERROR", f"OpenRouter returned HTTP {response.status}{reason}",
                                   reconciliation_required=record["usage_status"] != "REPORTED")
            if detail or not isinstance(payload, dict):
                record["status"] = "PROTOCOL_ERROR"
                self._finish_attempt(record)
                reason = f": {detail['message']}" if detail else ""
                raise BackendError("PROTOCOL_ERROR", f"OpenRouter response contains an application error{reason}")
            if not self._model_accepted(payload.get("model")):
                record["status"] = "MODEL_MISMATCH"
                self._finish_attempt(record)
                raise BackendError("MODEL_MISMATCH", "The returned model differs from the requested shared model")
            try:
                assistant, proposal, call_id = self._parse_reply(payload, allowed)
                self._proposals += 1
                proposal["action_id"] = f"llm:{context[1]}:{self._proposals:04d}"
                if self.validator:
                    try:
                        self.validator(proposal)
                    except Exception:
                        raise _InvalidReply("ACTION_INVALID", "Local action validation rejected the proposal", assistant) from None
            except _InvalidReply as invalid:
                record["status"] = "PROTOCOL_ERROR" if invalid.code == "PROTOCOL_ERROR" else "ACTION_INVALID"
                record["protocol_error"] = invalid.code
                self._finish_attempt(record)
                recorded = invalid.assistant is not None
                if recorded:
                    # Append the reply and an error result for each of its calls, so the next request
                    # shows the model what was wrong (spec: record an error observation, no transport retry).
                    history.add(invalid.assistant)
                    error = json.dumps({"status": "REJECTED", "error": invalid.code, "message": str(invalid)})
                    for call in invalid.assistant.get("tool_calls", []):
                        if isinstance(call, dict) and isinstance(call.get("id"), str):
                            history.add({"role": "tool", "tool_call_id": call["id"], "name": "submit_action", "content": error})
                    self._persist(context)
                raise BackendError(invalid.code, str(invalid), observation_recorded=recorded) from None
            record["status"] = "SUCCESS"
            self._finish_attempt(record)
            history.add(assistant)
            self._pending[context] = (call_id, proposal["action_id"])
            self._proposed[context] = copy.deepcopy(proposal)
            self._persist(context)
            return proposal
        raise BackendError("RETRY_LIMIT", "No response was accepted")

    def _finish_attempt(self, record: dict[str, Any]) -> None:
        record["finished_at"] = time.time()
        if "started_at" in record:
            record["walltime_seconds"] = max(0.0, record["finished_at"] - record["started_at"])
        self.attempts.append(copy.deepcopy(record))
        self.after_attempt(copy.deepcopy(record))

    def _parse_reply(self, payload: dict[str, Any], allowed: list[str]) -> tuple[dict[str, Any], dict[str, Any], str]:
        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise _InvalidReply("PROTOCOL_ERROR", "Expected one response choice", None)
        choice = choices[0]
        if choice.get("error"):
            raise _InvalidReply("PROTOCOL_ERROR", "The response choice contains an error", None)
        assistant = self._assistant(choice.get("message"))
        if choice.get("finish_reason") != "tool_calls":
            raise _InvalidReply("PROTOCOL_ERROR", f"The reply ended with finish_reason {choice.get('finish_reason')!r} "
                                "instead of one complete submit_action call", assistant)
        calls = assistant.get("tool_calls", [])
        if len(calls) != 1:
            raise _InvalidReply("PROTOCOL_ERROR", "Expected exactly one submit_action tool call", assistant)
        call = calls[0]
        if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("id"), str) or not call["id"]:
            raise _InvalidReply("PROTOCOL_ERROR", "Tool call ID and function type are required", None)
        function = call.get("function", {})
        if function.get("name") != "submit_action" or not isinstance(function.get("arguments"), str):
            raise _InvalidReply("PROTOCOL_ERROR", "Only the submit_action function may be called", assistant)
        try:
            proposal = json.loads(function["arguments"], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (ValueError, TypeError):
            raise _InvalidReply("ACTION_INVALID", "Tool arguments must be complete finite JSON", assistant) from None
        try:
            proposal = _basic_action(proposal)
            # the nested handoff contracts, with the Runtime's own validators (a generic object schema cannot
            # guarantee them); references and completion are still checked by the Runtime
            if proposal["action"] in OUTPUTS_BY_ACTION:
                validate_delegation_arguments(proposal.get("arguments", {}), proposal["action"])
            elif proposal["action"] == "RETURN":
                validate_return_report(proposal.get("arguments", {}))
        except (BackendError, ContractError) as error:
            raise _InvalidReply("ACTION_INVALID", str(error), assistant) from None
        if proposal["action"] not in allowed:
            raise _InvalidReply("ACTION_NOT_ALLOWED", f"Action {proposal['action']!r} is not in allowed_actions", assistant)
        return assistant, proposal, call["id"]

    def record_result(self, role: str, proposal: dict[str, Any], result: dict[str, Any], *, task_id: str | None = None) -> None:
        _role(role)
        context = (role, str(task_id or role))
        pending = self._pending.get(context)
        if pending is None or pending[1] != proposal.get("action_id"):
            raise BackendError("RESULT_MISMATCH", "No matching tool call is awaiting this result")
        content = json.dumps(result, allow_nan=False)
        limit = self.context["max_tool_result_characters"]
        if limit is not None and len(content) > limit:
            raise BackendError("CONTEXT_BUDGET_EXCEEDED", f"A tool result of {len(content)} characters exceeds the "
                               f"{limit}-character limit; the Runtime projects results before recording them")
        self._histories[context].add({"role": "tool", "tool_call_id": pending[0], "name": "submit_action", "content": content})
        del self._pending[context]
        self._proposed.pop(context, None)
        self._resumed.discard(context)
        self._persist(context)


PROBE_VERSION = "agentic-mpq-probe/0.1"


def run_capability_probe(config: dict[str, Any], *, before_attempt, after_attempt,
                         transport=None, environ=None, allow_live=False, history_mode: str = "APPEND_ONLY",
                         estimator: TokenEstimator | None = None) -> dict[str, Any]:
    """Tool-calling turns with the exact request shape of a run (same body builder).

    APPEND_ONLY: two turns; the second replays the first reply and its tool result, so it checks that the
    configured history policy (``preserve_reasoning_details``) is accepted by the provider.
    BOUNDED (agentic-mpq-context/1): three turns with one retained turn, so the third request is assembled after a
    history compaction (work record, a stubbed observation, the retained reply with its reasoning_details and its
    tool result): it checks the provider accepts the bounded view. The returned evidence is what
    ``capability_probe`` must contain for a run, and it names the history mode it covers.
    """
    from .context import COMPACT_DEFAULTS
    from .contracts import digest

    if history_mode not in ("APPEND_ONLY", "BOUNDED"):
        raise BackendError("CONFIG_INVALID", "history_mode must be APPEND_ONLY or BOUNDED")
    backend = OpenRouterBackend(config, transport=transport, before_attempt=before_attempt,
                                after_attempt=after_attempt, environ=environ, allow_live=allow_live,
                                probe_mode=True, estimator=estimator)
    if history_mode == "BOUNDED":
        backend.bind_context({**COMPACT_DEFAULTS, "max_completed_turns": 1})
    rounds = 3 if history_mode == "BOUNDED" else 2
    prompt = ("Connectivity probe for a tool-calling runtime. Reply only by calling submit_action once, "
              "with action STOP, targets [], arguments {}, reason_codes [\"PROBE\"], evidence_refs [], "
              "requested_budget {}, on_failure KEEP_INCUMBENT and a one-sentence decision_summary.")
    turns, error = 0, None
    try:
        for turn in range(1, rounds + 1):
            observation = {"task_id": "probe", "role_prompt": prompt, "allowed_actions": ["STOP"], "probe_turn": turn}
            proposal = backend.propose("coordinator", observation)
            backend.record_result("coordinator", proposal, {"status": "PROBE_RECORDED", "turn": turn}, task_id="probe")
            turns = turn
    except BackendError as exc:
        error = {"code": exc.code, "message": str(exc)}
    successes = [a for a in backend.attempts if a.get("status") == "SUCCESS"]
    compactions = sum(h.compactions for h in backend._histories.values())
    evidence = {
        "probe_version": PROBE_VERSION, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "verified": error is None and turns == rounds and (history_mode == "APPEND_ONLY" or compactions >= 1),
        "error": error, "turns_completed": turns,
        "context_version": CONTEXT_VERSION, "history_mode": history_mode, "history_compactions": compactions,
        "model_id": backend.model_id, "provider": backend.providers[0],
        "response_model_ids": sorted({a["actual_model"] for a in successes if a.get("actual_model")}),
        "actual_providers": sorted({a["actual_provider"] for a in successes if a.get("actual_provider")}),
        "supported_parameters": backend.sent_parameters if error is None else [],
        "tool_choice": "auto", "reasoning_effort": backend.reasoning_effort,
        "preserve_reasoning_details": backend.preserve_reasoning, "include_usage": backend.include_usage,
        "usage_cost_reported": bool(successes) and all(a["usage_status"] == "REPORTED" for a in successes),
        "strict_supported": False, "attempts": backend.attempts,
    }
    if evidence["verified"] and len(evidence["actual_providers"]) > 1:
        evidence.update(verified=False, error={"code": "PROVIDER_VARIES", "message": "More than one provider answered"})
    evidence["evidence_ref"] = "sha256:" + digest({k: v for k, v in evidence.items() if k != "evidence_ref"})
    return evidence
