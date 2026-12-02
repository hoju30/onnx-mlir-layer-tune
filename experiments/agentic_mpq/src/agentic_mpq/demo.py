"""Explicitly synthetic integration fixture; its numbers are not model results."""
from __future__ import annotations

from pathlib import Path

from .backend import MockBackend
from .contracts import digest
from .graph import build_graph
from .policies import return_report, task_request
from .problems import pool_id, table_id
from .runtime import Runtime, Tool
from .storage import ArtifactStore
from .tools import solve_allocation, validate_allocation

SITES = ("site:main:w1", "site:main:w2")


def demo_config():
    return {
        "execution_mode": "SYNTHETIC_DEMO", "variant": "FOUR_AGENT",
        "metric": "synthetic_loss", "metric_direction": "min", "min_improvement": 0,
        "constraints": {"max_size_bytes": 3, "max_bops": 5},
        "allocation_sites": ["site:main:w1", "site:main:w2"],
        "budgets": {"max_agent_steps": 32, "max_local_steps": 8, "max_walltime_seconds": 60,
                    "resources": {"tool_calls": 16, "backend_calls": 4, "full_evaluations": 4,
                                  "llm_micro_usd": 2_000_000}},
        "datasets": {s: {"id": f"synthetic-{s}", "sample_ids": [f"synthetic:{s}:1"]}
                     for s in ("calibration", "validation", "test")},
    }


def demo_model():
    return {
        "model_id": "synthetic-residual", "inputs": [{"name": "x", "shape": [1, 2]}],
        "initializers": [{"name": name, "shape": [2, 2]} for name in ("w1", "w2")],
        "nodes": [
            {"op_type": "MatMul", "input": ["x", "w1"], "output": ["h"]},
            {"op_type": "Relu", "input": ["h"], "output": ["a"]},
            {"op_type": "MatMul", "input": ["a", "w2"], "output": ["b"]},
            {"op_type": "Add", "input": ["b", "x"], "output": ["y"]}],
        "value_info": [{"name": name, "shape": [1, 2]} for name in ("h", "a", "b")],
        "outputs": [{"name": "y", "shape": [1, 2]}],
    }


def demo_problem(*, refreshed=False, backend="EXHAUSTIVE_REFERENCE"):
    costs = [(7, 1), (3, 2)] if refreshed else [(5, 1), (7, 2)]
    return {
        "backend": backend, "cost_unit": "synthetic_proxy", "context_id": "synthetic-fp-reference",
        "time_limit_seconds": 2, "max_combinations": 16,
        "constraints": demo_config()["constraints"],
        "sites": [{"id": site, "candidates": [
            {"id": "low", "cost": low, "size_bytes": 1, "bops": 1},
            {"id": "high", "cost": high, "size_bytes": 2, "bops": 4}]}
            for site, (low, high) in zip(("site:main:w1", "site:main:w2"), costs)],
    }


def demo_pool():
    """The fixture's candidate pool ('low' and 'high' for every site), registered like a real pool."""
    quantizer = {"synthetic_fixture": True, "model_version": "m0"}
    sites = {site: [{"id": "low", "weight_format": "low", "activation_format": "fixture", "size_bytes": 1, "bops": 1},
                    {"id": "high", "weight_format": "high", "activation_format": "fixture", "size_bytes": 2, "bops": 4}]
             for site in SITES}
    pool = {"quantizer": quantizer, "quantizer_id": "q:" + digest(quantizer)[:16], "sites": sites,
            "parent_pool_id": None}
    pool["pool_id"] = pool_id(pool)
    return pool


def demo_table():
    """The fixture's refreshed costs as a registered cost table (method SYNTHETIC_FIXTURE, not a BC run)."""
    problem = demo_problem(refreshed=True)
    table = {"method": "SYNTHETIC_FIXTURE", "cost_unit": "synthetic_proxy", "context_id": "synthetic-fp-reference",
             "quantizer_id": demo_pool()["quantizer_id"], "calibration": {"dataset_id": "synthetic-calibration"},
             "costs": {site["id"]: {c["id"]: c["cost"] for c in site["candidates"]} for site in problem["sites"]}}
    table["table_id"] = table_id(table)
    return table


def demo_tools(backend="EXHAUSTIVE_REFERENCE"):
    def propose(proposal, state):
        return {"status": "SUCCESS", "source": "SYNTHETIC_FIXTURE", "candidate_pool": demo_pool(),
                "transformation": "NONE"}

    def estimate(proposal, state):
        return {"status": "SUCCESS", "source": "SYNTHETIC_FIXTURE", "cost_table": demo_table()}

    def search(proposal, state):
        problem = demo_problem(backend=backend)
        tables = list(state.get("cost_tables", {}).values())
        if tables:                                       # the latest committed fixture table
            for site in problem["sites"]:
                for c in site["candidates"]:
                    c["cost"] = tables[-1]["costs"][site["id"]][c["id"]]
        return {**solve_allocation(problem), "problem": problem, "source": "SYNTHETIC_FIXTURE"}

    def compile_fixture(proposal, state):
        candidate = state["candidates"][proposal["arguments"]["candidate_id"]]
        valid = validate_allocation(candidate["problem"], candidate["allocation"])["valid"]
        return {"status": "SUCCESS", "verified": valid, "source": "SYNTHETIC_FIXTURE",
                "verification_kind": "FIXTURE_CONSTRAINT_CHECK_ONLY", "native_compiler_executed": False}

    def evaluate_fixture(proposal, state):
        candidate = state["candidates"][proposal["arguments"]["candidate_id"]]
        value = 1.75 if candidate["allocation"]["site:main:w1"] == "high" else 2.0
        return {"status": "SUCCESS", "value": value, "metric": "synthetic_loss",
                "dataset_id": "synthetic-validation", "source": "SYNTHETIC_FIXTURE",
                "model_inference_executed": False}

    def tool(function, cost=None, description=""):
        return Tool(function, cost or {"tool_calls": 1}, "SYNTHETIC_DEMO", description=description)

    pool_tool = tool(propose, description="Register the per-site quantization candidates "
                     "(synthetic fixture: 'low' and 'high' for every site).")
    pool_tool.commit = "pool"
    table_tool = tool(estimate, description="Produce a refreshed cost table for the search "
                      "(synthetic fixture table, not a real BC run).")
    table_tool.commit, table_tool.methods = "cost_table", ("SYNTHETIC_FIXTURE",)
    return {
        "PROPOSE_CANDIDATE": pool_tool,
        "USE_BC": table_tool,
        "RUN_SEARCH_BACKEND": tool(search, {"tool_calls": 1, "backend_calls": 1},
                                   "Solve the allocation on the latest cost table under the hard constraints; "
                                   "the result becomes a candidate."),
        "REQUEST_COMPILE": tool(compile_fixture),
        "FULL_EVAL": tool(evaluate_fixture, {"tool_calls": 1, "full_evaluations": 1}),
    }


def action(action_id, name, *, arguments=None, budget=None, targets=None, evidence=None):
    return {"action_id": action_id, "action": name,
            "targets": targets if targets is not None else ["site:main:w1", "site:main:w2"],
            "arguments": arguments or {}, "reason_codes": ["SYNTHETIC_INTEGRATION_TEST"],
            "evidence_refs": evidence or [], "requested_budget": budget or {}, "on_failure": "KEEP_INCUMBENT"}


def demo_script(evidence_ref):
    versions = {"model": "m0", "graph": "g0", "calibration": "synthetic-calibration"}
    initial = {"site:main:w1": "low", "site:main:w2": "high"}
    updated = {"site:main:w1": "high", "site:main:w2": "low"}
    def config_id(allocation):
        return f"cfg:{digest({'allocation': allocation, 'versions': versions})[:20]}"
    script = []
    def add(role, name, **kwargs):
        script.append({"role": role, "proposal": action(f"demo-{len(script)+1:03}", name,
                                                      evidence=[evidence_ref], **kwargs)})
    def later(role, name, build, **kwargs):          # a step built from the observation it is proposed in
        action_id = f"demo-{len(script)+1:03}"
        script.append({"role": role, "proposal": lambda observation: action(
            action_id, name, evidence=[evidence_ref], arguments=build(observation), **kwargs)})

    def returned(role):
        later(role, "RETURN", return_report, targets=[])
    pool_ref = {"kind": "pool", "id": demo_pool()["pool_id"]}
    llm = {"llm_micro_usd": 300_000}            # each subtask's own LLM requests (unused by the scripted mock)
    add("coordinator", "TUNE_QUANTIZER", budget={"tool_calls": 1, **llm}, arguments={"task_request": task_request(
        "Register the fixture's candidate pool.", [("pool", "pool", 1, [], {})])})
    add("quantization_policy", "NONE")
    add("quantization_policy", "PROPOSE_CANDIDATE")
    returned("quantization_policy")
    add("coordinator", "RUN_SEARCH", budget={"tool_calls": 6, "backend_calls": 2, **llm},
        arguments={"task_request": task_request("Find two allocations: before and after a refreshed table.",
                                                [("candidates", "candidate", 2, [], {})], inputs=[pool_ref])})
    add("search", "RUN_SEARCH_BACKEND")
    add("search", "REQUEST_ESTIMATE", budget={"tool_calls": 1, "llm_micro_usd": 100_000},
        arguments={"task_request": task_request("Refresh the costs of the pool.", [
            ("table", "cost_table", 1, [pool_ref], {"coverage_policy": "REQUIRE_KNOWN"})], inputs=[pool_ref])})
    add("evaluation", "USE_BC")
    returned("evaluation")
    add("search", "RUN_SEARCH_BACKEND")
    returned("search")
    for allocation in (initial, updated):
        args = {"candidate_id": config_id(allocation)}
        ref = {"kind": "candidate", "id": args["candidate_id"]}
        add("coordinator", "REQUEST_COMPILE", arguments=args)
        add("coordinator", "REQUEST_FULL_EVAL", budget={"tool_calls": 1, "full_evaluations": 1, **llm},
            arguments={"task_request": task_request("Validate the candidate.", [("validation", "validation", 1, [ref], {})],
                                                    inputs=[ref])})
        add("evaluation", "FULL_EVAL", arguments=args)
        returned("evaluation")
        add("coordinator", "ACCEPT", arguments=args)
    add("coordinator", "STOP", targets=[])
    return script


def run_demo(output, model, *, backend="EXHAUSTIVE_REFERENCE"):
    if (Path(output) / "state.json").exists():
        raise ValueError("Demo run already exists; use a new output directory")
    store = ArtifactStore(output)
    graph = build_graph(demo_model())
    graph_ref = store.put(graph)
    store.write("graph.json", graph)
    runtime = Runtime(demo_config(), store, demo_tools(backend),
                      {s["id"] for s in graph["quantization_sites"]}, model=model, evidence={"graph": graph_ref})
    report = runtime.run(MockBackend(demo_script(graph_ref)))
    if report["status"] != "STOPPED" or not report["incumbent"]:
        raise RuntimeError("Synthetic integration scenario did not finish")
    return report


def run_live_demo(output, policy_backend, model, *, solver="EXHAUSTIVE_REFERENCE", llm_ledger=None, llm_micro_usd=None,
                  context_settings=None):
    """The same synthetic tools and problem, with every decision made by ``policy_backend``.

    This tests the agent loop against a real model; its numbers are still fixtures, not results.
    Unlike the scripted demo it may end in any state (STOPPED, MAX_STEPS, LLM_BUDGET_EXHAUSTED, ...).
    """
    if (Path(output) / "state.json").exists():
        raise ValueError("Run already exists; use a new output directory")
    store = ArtifactStore(output)
    graph = build_graph(demo_model())
    graph_ref = store.put(graph)
    store.write("graph.json", graph)
    config = demo_config()
    if llm_micro_usd is not None:
        config["budgets"]["resources"]["llm_micro_usd"] = llm_micro_usd
    if context_settings is not None:                  # agentic-mpq-context/1 (None: FULL, as before)
        config["context"] = dict(context_settings)
    runtime = Runtime(config, store, demo_tools(solver),
                      {s["id"] for s in graph["quantization_sites"]}, model=model, evidence={"graph": graph_ref})
    if llm_ledger is not None:
        llm_ledger.account = runtime
    return runtime.run(policy_backend)
