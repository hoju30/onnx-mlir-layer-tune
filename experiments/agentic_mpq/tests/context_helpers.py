"""Shared fixtures of the agentic-mpq-context/1 tests (not a test module)."""
import copy
import json

from agentic_mpq.backend import HTTPResponse, OpenRouterBackend
from agentic_mpq.context import COMPACT_DEFAULTS, CONTEXT_VERSION
from agentic_mpq.demo import action, demo_config, demo_table, demo_tools
from agentic_mpq.problems import table_id
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore
from handoff import delegation_args
from test_backend import config as backend_config

SITES = {"site:main:w1", "site:main:w2"}


def compact(**overrides):
    return {**COMPACT_DEFAULTS, **overrides}


def bounded_backend_config(**request):
    """test_backend's config with a probe that covered the BOUNDED history."""
    settings = backend_config()
    settings["capability_probe"].update(history_mode="BOUNDED", context_version=CONTEXT_VERSION)
    settings["request"].update(request)
    return settings


def gappy_table():
    """The fixture table with an unknown (null) cost on w2 and the 'high' option of w1 left out altogether."""
    table = {k: v for k, v in copy.deepcopy(demo_table()).items() if k != "table_id"}
    table["costs"]["site:main:w2"]["high"] = None
    del table["costs"]["site:main:w1"]["high"]
    table["table_id"] = table_id(table)
    return table


class DemoRun:
    """A demo-tool runtime driven by explicit actions (ids a1, a2, ...)."""

    def __init__(self, root, *, context=None, gaps=False, name="run", tools=None, variant=None, steps=None):
        config = demo_config()
        if context is not None:
            config["context"] = context
        if variant is not None:
            config["variant"] = variant
        if steps is not None:
            config["budgets"]["max_agent_steps"] = steps
        tools = tools or demo_tools()
        if gaps:
            tools["USE_BC"].function = lambda proposal, state: {"status": "SUCCESS", "cost_table": gappy_table()}
        self.runtime = Runtime(config, ArtifactStore(root / name), tools, SITES, model={"model_id": "test"})
        self.n = 0

    def act(self, role, name, **kwargs):
        self.n += 1
        return self.runtime.execute(role, action(f"a{self.n}", name, **kwargs))

    def raw(self, role, proposal):
        self.n += 1
        return self.runtime.execute(role, {"action_id": f"a{self.n}", **proposal})

    def read(self, role, **arguments):
        return self.act(role, "READ_CONTEXT", targets=[], arguments=arguments)

    def pool(self):
        """A finished TUNE_QUANTIZER subtask; returns the pool ref."""
        from test_task_handoff import report
        self.act("coordinator", "TUNE_QUANTIZER", budget={"tool_calls": 1}, arguments=delegation_args("TUNE_QUANTIZER"))
        pid = self.act("quantization_policy", "PROPOSE_CANDIDATE")["pool_id"]
        ref = {"kind": "pool", "id": pid}
        done = self.act("quantization_policy", "RETURN", targets=[], arguments=report("COMPLETED", [ref]))
        assert done["status"] == "RETURNED", done
        return ref

    def table_task(self, pool, coverage="ALLOW_UNKNOWN"):
        """An open REQUEST_ESTIMATE subtask that produced one table; returns the table id."""
        result = self.act("coordinator", "REQUEST_ESTIMATE", budget={"tool_calls": 2}, arguments=delegation_args(
            "REQUEST_ESTIMATE", inputs=[pool], extra={"coverage_policy": coverage}))
        assert result["status"] == "DELEGATED", result
        return self.act("evaluation", "USE_BC")["table_id"]


# ---------------------------------------------------------------------------------------------------------------
# a scripted provider for runs through the real OpenRouterBackend (no network)
# ---------------------------------------------------------------------------------------------------------------
def proposal_of(name, *, targets=(), arguments=None, scope=False, budget=None, summary=None):
    """A step of a ScriptedProvider: builds the model's submit_action arguments from the latest observation."""
    def build(observation):
        made = {"action": name, "targets": list(targets), "arguments": copy.deepcopy(arguments or {}),
                "reason_codes": ["SCRIPTED"], "evidence_refs": [], "requested_budget": budget or {},
                "on_failure": "KEEP_INCUMBENT", "decision_summary": summary or f"scripted {name}"}
        if scope:
            made["target_scope_ref"] = observation["target_scope"]["ref"]
        return made
    return build


class ScriptedProvider:
    """The transport: each request gets the next scripted step (a proposal_of builder, or a function of the
    observation that returns one); replies carry reasoning_details and unique tool-call ids."""

    def __init__(self, script, prefix="p"):
        self.script, self.prefix = list(script), prefix
        self.requests, self.events, self.grants = [], [], 0

    def __call__(self, request, timeout):
        self.events.append("transport")
        self.requests.append(copy.deepcopy(request))
        observation = json.loads(request["body"]["messages"][-1]["content"])
        step = self.script.pop(0)
        made = step(observation)
        if callable(made):
            made = made(observation)
        n = f"{self.prefix}{len(self.requests)}"
        return HTTPResponse(200, {
            "id": f"req-{n}", "model": "claude-sonnet-5-5", "provider": "test-provider",
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "reasoning_details": [{"type": "reasoning.text", "text": f"reasoning {n}", "signature": f"sig-{n}"}],
                "tool_calls": [{"id": f"call-{n}", "type": "function",
                                "function": {"name": "submit_action", "arguments": json.dumps(made)}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.0001}})

    def authorize(self, metadata):
        self.events.append("authorize")
        self.grants += 1
        return {"authorized": True, "reservation_id": f"{self.prefix}-r{self.grants}", "token_upper_bound": 200,
                "usd_upper_bound": 0.01}

    def record(self, record):
        self.events.append("record")

    def backend(self, settings=None):
        settings = settings or bounded_backend_config()
        settings["budgets"] = {"max_llm_tokens": 1_000_000, "max_usd": 100}
        return OpenRouterBackend(settings, transport=self, before_attempt=self.authorize, after_attempt=self.record,
                                 environ={"OPENROUTER_API_KEY": "test-key"}, sleeper=lambda delay: None)


def turn(runtime, backend):
    """One step of Runtime.run by hand (so a test can stop between its parts): propose, execute, record."""
    task = runtime.current_task
    proposal = backend.propose(task["role"], runtime.observation())
    result = runtime.execute(task["role"], proposal)
    backend.record_result(task["role"], proposal, runtime._reply(proposal, result), task_id=task["id"])
    return proposal, result
