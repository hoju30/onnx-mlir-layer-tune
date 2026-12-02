"""Offline context benchmark (context_budget.md section 10): FULL vs COMPACT request sizes, no model, no API.

``PolicyTransport`` stands in for the model behind OpenRouterBackend: the RulePolicy decides from the newest
observation in the request (exactly what a model would get) and every reply carries a synthetic
reasoning_details block, so the real request assembly, history handling and size accounting run end to end.
The fixtures (``dense``: 196 sites, ``moe``: 3072 sites) are synthetic: their costs and losses are not
quantization results, and the usage the transport reports (characters / 3.5) is not a measured token count.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import time

from .backend import HTTPResponse, OpenRouterBackend
from .common_tools import pool_from_sites, search_tools
from .context import COMPACT_DEFAULTS, CONTEXT_VERSION
from .contracts import digest
from .live import LLMLedger
from .policies import RulePolicy
from .problems import table_id
from .runtime import Runtime, Tool
from .storage import ArtifactStore

BENCH_VERSION = "agentic-mpq-context-bench/1"
SCALES = {"dense": {"layers": 28, "roles": ("q", "k", "v", "o", "gate", "up", "down"),
                    "formats": ("int4", "int6", "int8", "f16")},
          "moe": {"layers": 16, "roles": tuple(f"e{e:02d}.{p}" for e in range(64) for p in ("gate", "up", "down")),
                  "formats": ("int4", "p4e1", "int6", "p6e1", "int8", "p8e1")}}
BITS = {"int4": 4, "p4e1": 4, "int6": 6, "p6e1": 6, "int8": 8, "p8e1": 8, "f16": 16}
FIXTURE_MODEL, FIXTURE_PROVIDER = "fixture/no-model", "fixture-provider"


def _unit(*parts) -> float:
    """A deterministic number in [0, 1) from the parts (fixture values, not measurements)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16) / 16 ** 12


def fixture_sites(scale: str) -> list[dict]:
    spec = SCALES[scale]
    return [{"id": f"site:L{layer:02d}:{role}", "elements": 4096 * (1 + int(4 * _unit("e", layer, role))),
             "macs": 2 ** 20 * (1 + int(4 * _unit("m", layer, role)))}
            for layer in range(spec["layers"]) for role in spec["roles"]]


def fixture_config(scale: str, mode: str, *, variant="FOUR_AGENT", context: dict | None = None) -> dict:
    sites = fixture_sites(scale)
    bytes_at = lambda bits: sum(s["elements"] * bits / 8 for s in sites)
    bops_at = lambda bits: sum(s["macs"] * bits * 8 for s in sites)
    config = {
        "execution_mode": "SYNTHETIC_DEMO", "variant": variant, "metric": "synthetic_loss", "metric_direction": "min",
        "min_improvement": 0, "constraints": {"max_size_bytes": bytes_at(6), "max_bops": bops_at(6)},
        "allocation_sites": [s["id"] for s in sites],
        "budgets": {"max_agent_steps": 160, "max_local_steps": 40, "max_walltime_seconds": 3600,
                    "resources": {"tool_calls": 64, "backend_calls": 16, "full_evaluations": 8, "llm_micro_usd": 0}},
        "datasets": {s: {"id": f"fixture-{s}", "sample_ids": [f"fixture:{s}:{i}" for i in range(4)]}
                     for s in ("calibration", "validation", "test")},
        "experiment_context": {"model_family": f"synthetic {scale} fixture", "note": "fixture numbers, not results"},
    }
    if mode == "COMPACT":
        config["context"] = dict(context or COMPACT_DEFAULTS)
    return config


def fixture_tools(scale: str) -> dict[str, Tool]:
    sites = fixture_sites(scale)
    formats = SCALES[scale]["formats"]

    def tool(function, cost=None, commit=None, description="", methods=(), keys=()):
        return Tool(function, cost or {"tool_calls": 1}, "SYNTHETIC_DEMO", argument_keys=keys,
                    description=description, commit=commit, methods=methods)

    def propose(proposal, state):
        quantizer = {"fixture": scale, "model_version": state["versions"]["model"], "formats": list(formats)}
        pool = pool_from_sites(quantizer, {s["id"]: [
            {"id": f, "weight_format": f, "activation_format": "fixture", "size_bytes": s["elements"] * BITS[f] / 8,
             "bops": s["macs"] * BITS[f] * 8} for f in formats] for s in sites})
        return {"status": "SUCCESS", "source": "SYNTHETIC_FIXTURE", "candidate_pool": pool}

    def diagnose(proposal, state):
        rows = {s["id"]: {"weight_max_abs": round(1 + 9 * _unit("w", s["id"]), 4),
                          "act_kurtosis": round(3 + 40 * _unit("k", s["id"]) ** 3, 4),
                          "outlier_fraction": round(0.01 * _unit("o", s["id"]), 6)} for s in sites}
        risky = sorted(rows, key=lambda r: -rows[r]["act_kurtosis"])[:5]
        return {"status": "SUCCESS", "source": "SYNTHETIC_FIXTURE", "pool_id": state["active_pool"],
                "summary": {"sites": len(rows), "highest_kurtosis": risky, "note": "fixture statistics"},
                "definitions": {"act_kurtosis": "fixture value"}, "sites": rows}

    def estimator(method, factor):
        def estimate(proposal, state):
            pool = state["pools"][state["active_pool"]]
            costs = {s: {c["id"]: round(factor * (0.2 + _unit(method, s)) * 2.0 ** (4 - BITS[c["id"]])
                                        * (1.3 if c["id"].startswith("p") else 1.0), 8) for c in options}
                     for s, options in pool["sites"].items()}
            table = {"method": method, "cost_unit": f"fixture {method} proxy", "context_id": "fixture FP32 reference",
                     "quantizer_id": pool["quantizer_id"],
                     "calibration": {"dataset_id": state["config"]["datasets"]["calibration"]["id"],
                                     "samples": proposal["arguments"].get("calibration_samples", 4)},
                     "costs": costs}
            table["table_id"] = table_id(table)
            return {"status": "SUCCESS", "source": "SYNTHETIC_FIXTURE", "cost_table": table}
        return estimate

    def compile_fixture(proposal, state):
        return {"status": "SUCCESS", "verified": True, "source": "SYNTHETIC_FIXTURE",
                "verification_kind": "FIXTURE_ONLY", "native_compiler_executed": False}

    def evaluate(proposal, state):
        allocation = state["candidates"][proposal["arguments"]["candidate_id"]]["allocation"]
        value = 2.0 + sum(0.001 * 2.0 ** (4 - BITS[f]) * (0.5 + _unit("q", s)) for s, f in allocation.items())
        return {"status": "SUCCESS", "value": round(value, 9), "metric": "synthetic_loss",
                "dataset_id": state["config"]["datasets"]["validation"]["id"], "source": "SYNTHETIC_FIXTURE"}

    tools = {"PROPOSE_CANDIDATE": tool(propose, commit="pool", description="Register the fixture pool."),
             "DIAGNOSE_RISK": tool(diagnose, commit="evidence", description="Fixture per-site statistics."),
             "USE_BC": tool(estimator("BC", 1.0), commit="cost_table", methods=("BC",),
                            keys=("calibration_samples",), description="Fixture BC-like table."),
             "USE_SQNR": tool(estimator("SQNR", 3.0), commit="cost_table", methods=("SQNR",),
                              keys=("calibration_samples",), description="Fixture SQNR-like table."),
             "REQUEST_COMPILE": tool(compile_fixture),
             "FULL_EVAL": tool(evaluate, {"tool_calls": 1, "full_evaluations": 1})}
    for name, search in search_tools(n_sites=len(sites), max_solver_seconds=60).items():
        tools[name] = dataclasses.replace(search, execution_mode="SYNTHETIC_DEMO")
    return tools


def fixture_backend_config() -> dict:
    return {"provider": "OPENROUTER", "model_id": FIXTURE_MODEL, "api_key_env": "FIXTURE_KEY",
            "model_resolution": {"allow_role_model_override": False},
            "routing": {"provider_only": [FIXTURE_PROVIDER], "allow_fallbacks": False, "require_parameters": True},
            "request": {"max_output_tokens": 4096, "request_timeout_seconds": 60, "max_attempts": 1, "stream": False,
                        "reasoning_effort": "low", "include_usage": True},
            "budgets": {"max_llm_tokens": 10 ** 12, "max_usd": 10 ** 6}, "retry_policy": {"backoff_seconds": 1},
            "tool_protocol": {"strict": False, "tool_choice": "auto", "preserve_reasoning_details": True},
            "capability_probe": {"verified": True, "evidence_ref": "fixture://offline-bench", "provider": FIXTURE_PROVIDER,
                                 "model_id": FIXTURE_MODEL, "supported_parameters": ["max_tokens", "reasoning", "tool_choice",
                                                                                     "tools"],
                                 "tool_choice": "auto", "reasoning_effort": "low", "preserve_reasoning_details": True,
                                 "context_version": CONTEXT_VERSION, "history_mode": "BOUNDED"}}


class PolicyTransport:
    """A model stand-in: RulePolicy decides from the request's newest observation; replies carry synthetic
    reasoning_details. Checks the protocol on the way: the previous tool result of the same (role, task) must be in
    the request, and every retained reply must carry its reasoning_details unchanged."""

    def __init__(self, policy, *, reasoning_characters: int = 1200):
        self.policy, self.reasoning_characters = policy, reasoning_characters
        self.calls = 0
        self.pending: dict = {}
        self.sent: dict = {}             # call id -> the assistant message as returned
        self.checks = {"requests": 0, "retained_replies": 0, "reasoning_changed": 0, "orphan_calls": 0,
                       "missing_results": 0}

    def _check(self, messages):
        answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
        for message in messages:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls", []):
                self.checks["orphan_calls"] += call["id"] not in answered
                original = self.sent.get(call["id"])
                if original is not None:
                    self.checks["retained_replies"] += 1
                    self.checks["reasoning_changed"] += json.dumps(original.get("reasoning_details")) != \
                        json.dumps(message.get("reasoning_details"))

    def __call__(self, request, timeout):
        messages = request["body"]["messages"]
        self.checks["requests"] += 1
        self._check(messages)
        observation = json.loads(messages[-1]["content"])
        key = (observation["agent_role"], observation["task_id"])
        if key in self.pending:
            call_id, proposal = self.pending.pop(key)
            result = next((json.loads(m["content"]) for m in reversed(messages)
                           if m.get("role") == "tool" and m.get("tool_call_id") == call_id), None)
            if result is None:
                self.checks["missing_results"] += 1
            else:
                self.policy.record_result(key[0], proposal, result, task_id=key[1])
        proposal = self.policy.propose(key[0], observation)
        self.calls += 1
        call_id = f"call-{self.calls:05d}"
        message = {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function", "function": {
                "name": "submit_action", "arguments": json.dumps({k: v for k, v in proposal.items() if k != "action_id"})}}],
            "reasoning_details": [{"type": "reasoning.text", "format": "fixture", "index": 0, "signature": f"sig-{call_id}",
                                   "text": f"synthetic reasoning {self.calls} " + "r" * self.reasoning_characters}]}
        self.sent[call_id] = copy.deepcopy(message)
        self.pending[key] = (call_id, proposal)
        chars = len(json.dumps(request["body"]["messages"])) + len(json.dumps(request["body"]["tools"]))
        prompt = math.ceil(chars / 3.5)
        return HTTPResponse(200, {"id": f"fixture-{self.calls}", "model": FIXTURE_MODEL, "provider": FIXTURE_PROVIDER,
                                  "choices": [{"finish_reason": "tool_calls", "message": message}],
                                  "usage": {"prompt_tokens": prompt, "completion_tokens": 300,
                                            "total_tokens": prompt + 300,
                                            "cost": (prompt * 2.0 + 300 * 10.0) / 1e6}})


def _spread(values):
    values = sorted(values)
    if not values:
        return None
    return {"n": len(values), "median": values[len(values) // 2],
            "p90": values[min(len(values) - 1, math.ceil(0.9 * len(values)) - 1)], "max": values[-1]}


def run_case(out: Path, scale: str, mode: str, *, variant="FOUR_AGENT", context: dict | None = None,
             min_candidates: int = 3) -> dict:
    """One rule-driven run through OpenRouterBackend with the fixture transport; returns its size statistics."""
    out.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(out / "run")
    config = fixture_config(scale, mode, variant=variant, context=context)
    runtime = Runtime(config, store, fixture_tools(scale), set(config["allocation_sites"]),
                      model={"model_id": FIXTURE_MODEL, "live_api_called": False})
    policy = RulePolicy(estimators=("BC", "SQNR"), min_candidates=min_candidates, calibration_samples=4)
    transport = PolicyTransport(policy)
    ledger = LLMLedger(out / "llm_ledger.jsonl", {"input_usd_per_million": 2.0, "output_usd_per_million": 10.0,
                                                  "source": "fixture prices"})
    backend = OpenRouterBackend(fixture_backend_config(), transport=transport, before_attempt=ledger.before_attempt,
                                after_attempt=ledger.after_attempt, environ={"FIXTURE_KEY": "offline"},
                                estimator=ledger.estimator)
    started = time.monotonic()
    report = runtime.run(backend)
    seconds = time.monotonic() - started
    attempts = [a for a in backend.attempts if a.get("status") == "SUCCESS"]
    by_role: dict = {}
    for attempt in attempts:
        by_role.setdefault(attempt["role"], []).append(attempt)
    blocks_total: dict = {}
    for attempt in attempts:
        for name, value in attempt["context_size"]["blocks"].items():
            blocks_total[name] = blocks_total.get(name, 0) + value
    total_chars = sum(blocks_total.values()) or 1
    events = runtime.state["events"]
    limit = runtime.context["max_request_characters"]
    return {
        "scale": scale, "mode": mode, "variant": variant, "history_mode": runtime.context["history_mode"],
        "context": runtime.context, "status": report["status"], "incumbent": report["incumbent"],
        "steps": report["steps"], "tool_calls": report["resources"]["tool_calls"], "llm_calls": len(attempts),
        "read_context_steps": sum(e.get("action") == "READ_CONTEXT" for e in events),
        "rejected_actions": sum(e.get("status") == "REJECTED" for e in events),
        "context_limit_endings": sum(e.get("status") == "CONTEXT_BUDGET_EXCEEDED" for e in events),
        "history_compactions": sum(h["compactions"] for h in backend.history_info().values()),
        "request_characters": {role: _spread([a["input_characters"] for a in rows]) for role, rows in sorted(by_role.items())},
        "estimated_tokens": {role: _spread([a["context_size"]["estimated_tokens"] for a in rows])
                             for role, rows in sorted(by_role.items())},
        "all_requests": _spread([a["input_characters"] for a in attempts]),
        "total_request_characters": sum(a["input_characters"] for a in attempts),
        "block_share": {k: round(v / total_chars, 4) for k, v in blocks_total.items()},
        "max_request_within_limit": None if limit is None else all(a["input_characters"] <= limit for a in attempts),
        "protocol_checks": transport.checks,
        "artifacts": {"pools": sorted(runtime.state["pools"]), "cost_tables": sorted(runtime.state["cost_tables"]),
                      "candidates": sorted(runtime.state["candidates"]),
                      "content_sha256": {"pools": digest(runtime.state["pools"]),
                                         "cost_tables": digest(runtime.state["cost_tables"]),
                                         "allocations": digest({c: v["allocation"] for c, v in
                                                                runtime.state["candidates"].items()})}},
        "walltime_seconds": round(seconds, 2),
    }


def run_benchmark(output, *, scales=("dense", "moe"), modes=("FULL", "COMPACT"), variant="FOUR_AGENT") -> dict:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("output must be a new or empty directory")
    cases = []
    for scale in scales:
        for mode in modes:
            cases.append(run_case(output / f"{scale}_{mode.lower()}", scale, mode, variant=variant))
    comparisons = {}
    for scale in scales:
        by_mode = {c["mode"]: c for c in cases if c["scale"] == scale}
        if {"FULL", "COMPACT"} <= set(by_mode):
            full, compact = by_mode["FULL"], by_mode["COMPACT"]
            comparisons[scale] = {
                "same_outcome": (full["status"], full["incumbent"], full["tool_calls"]) ==
                                (compact["status"], compact["incumbent"], compact["tool_calls"]),
                "same_artifacts": full["artifacts"]["content_sha256"] == compact["artifacts"]["content_sha256"],
                "total_request_characters": {"FULL": full["total_request_characters"],
                                             "COMPACT": compact["total_request_characters"]},
                "max_request_characters": {"FULL": full["all_requests"]["max"], "COMPACT": compact["all_requests"]["max"]},
                "median_request_characters": {"FULL": full["all_requests"]["median"],
                                              "COMPACT": compact["all_requests"]["median"]},
                "llm_calls": {"FULL": full["llm_calls"], "COMPACT": compact["llm_calls"]}}
    report = {"bench_version": BENCH_VERSION, "context_version": CONTEXT_VERSION,
              "fixture": {scale: {"sites": len(fixture_sites(scale)), "options_per_site": len(SCALES[scale]["formats"]),
                                  "estimators": ["BC", "SQNR"], "min_candidates": 3} for scale in scales},
              "note": "synthetic fixtures and a rule policy behind a fake transport: no model, no API; sizes are "
                      "characters as sent; token figures are the character-ratio estimate, not measured tokens; the "
                      "fixture costs / losses are not quantization results",
              "cases": cases, "comparisons": comparisons}
    output.mkdir(parents=True, exist_ok=True)
    (output / "context_benchmark.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return report
