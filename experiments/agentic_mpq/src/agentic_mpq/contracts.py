"""Local validation for the implemented subset of split.3 typed actions."""
from __future__ import annotations

import hashlib
import json
import math

ROLES = frozenset({"coordinator", "quantization_policy", "evaluation", "search"})
ROLE_ACTIONS = {
    "coordinator": {"TUNE_QUANTIZER", "REQUEST_ESTIMATE", "RUN_SEARCH", "REQUEST_PAIRWISE", "REQUEST_REFRESH",
                    "PROFILE_MORE", "EXTEND_CALIBRATION", "REQUEST_COMPILE", "REQUEST_FULL_EVAL", "ACCEPT",
                    "ROLLBACK", "STOP"},
    "quantization_policy": {"NONE", "PROPOSE_CANDIDATE", "QUANTIZE_CANDIDATE", "OS_PLUS", "PREVIEW_POOL",
                            "REQUEST_MEASUREMENT", "RETURN"},
    "evaluation": {"DIAGNOSE_RISK", "USE_BC", "USE_SQNR", "USE_OUTPUT_KL", "USE_RECON_MSE", "USE_HAWQ",
                   "ESTIMATE_PAIR", "ESTIMATE_BLOCK", "CONDITIONAL_EVAL", "REFRESH_SENSITIVITY", "FULL_EVAL", "RETURN"},
    "search": {"SELECT_CANDIDATE_POOL", "SELECT_SEARCH_SCOPE", "SELECT_INTERACTION_SCOPE", "REQUEST_ESTIMATE",
               "RUN_SEARCH_BACKEND", "SOLVE_MILP", "PROPOSE_VALIDATION_CANDIDATES", "RETURN"},
}
for _actions in ROLE_ACTIONS.values():          # every role can read the evidence and registered context
    _actions.update({"READ_EVIDENCE", "READ_CONTEXT"})
# ActionProposal fields: 0.2 adds the optional target_scope_ref (agentic-mpq-context/1)
ACTION_SCHEMA_VERSION = "agentic-mpq-action/0.2"
# llm_micro_usd: LLM cost in millionths of a US dollar (input and output tokens weighted by their prices);
# tool_seconds: measured wall time of tool calls (enforced only when the experiment budgets it)
RESOURCES = ("tool_calls", "backend_calls", "full_evaluations", "llm_micro_usd", "tool_seconds")

VARIANTS = ("FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT")
SEARCH_TOOLS = frozenset({"SELECT_CANDIDATE_POOL", "SELECT_SEARCH_SCOPE", "SELECT_INTERACTION_SCOPE",
                          "RUN_SEARCH_BACKEND", "SOLVE_MILP", "PROPOSE_VALIDATION_CANDIDATES"})
DELEGATING = frozenset({"TUNE_QUANTIZER", "REQUEST_ESTIMATE", "RUN_SEARCH", "REQUEST_FULL_EVAL", "REQUEST_MEASUREMENT",
                        "REQUEST_PAIRWISE", "REQUEST_REFRESH", "PROFILE_MORE", "EXTEND_CALIBRATION"})


def role_actions(variant: str = "FOUR_AGENT") -> dict:
    """Actions per policy role. THREE_AGENT folds Search into the Coordinator (the spec's main ablation);
    SINGLE_AGENT gives every tool action to the Coordinator and has no delegation."""
    if variant == "FOUR_AGENT":
        return {role: set(actions) for role, actions in ROLE_ACTIONS.items()}
    if variant == "THREE_AGENT":
        return {"coordinator": (ROLE_ACTIONS["coordinator"] - {"RUN_SEARCH"}) | SEARCH_TOOLS,
                "quantization_policy": set(ROLE_ACTIONS["quantization_policy"]),
                "evaluation": set(ROLE_ACTIONS["evaluation"])}
    if variant == "SINGLE_AGENT":
        tools = set().union(*ROLE_ACTIONS.values()) - DELEGATING - {"RETURN"}
        return {"coordinator": tools}
    raise ContractError("UNSUPPORTED_VARIANT", f"variant must be one of {VARIANTS}")


class ContractError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def finite_number(value, name: str, *, positive=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ContractError("SCHEMA_INVALID", f"{name} must be a finite number")
    if value < 0 or (positive and value <= 0) or (integer and not isinstance(value, int)):
        raise ContractError("SCHEMA_INVALID", f"{name} has an invalid bound or type")
    return value


def resource_limits(values: dict) -> dict:
    if not isinstance(values, dict) or set(values) - set(RESOURCES):
        raise ContractError("SCHEMA_INVALID", f"resource keys must be {RESOURCES}")
    return {key: finite_number(values.get(key, 0), key, integer=True) for key in RESOURCES}


def validate_action(role: str, proposal: dict, known_targets: set[str], actions: dict | None = None) -> dict:
    actions = ROLE_ACTIONS if actions is None else actions
    if role not in ROLES or role not in actions:
        raise ContractError("UNSUPPORTED_ROLE", f"Unknown policy role: {role}")
    if not isinstance(proposal, dict):
        raise ContractError("SCHEMA_INVALID", "ActionProposal must be an object")
    required = {"action_id", "action", "targets", "arguments", "reason_codes", "evidence_refs", "requested_budget", "on_failure"}
    if required - proposal.keys() or proposal.keys() - required - {"decision_summary", "target_scope_ref"}:
        raise ContractError("SCHEMA_INVALID", "Unexpected or missing ActionProposal fields")
    if proposal.get("target_scope_ref") not in (None, ""):   # absent, null or "": the explicit targets apply;
        # a scope ref is expanded by the Runtime into explicit targets before tools run
        if not isinstance(proposal["target_scope_ref"], str) or not proposal["target_scope_ref"]:
            raise ContractError("SCHEMA_INVALID", "target_scope_ref must be a nonempty scope ref")
        if proposal.get("targets"):
            raise ContractError("SCHEMA_INVALID", "targets must be [] when target_scope_ref is given")
    for key in ("action_id", "action", "on_failure"):
        if not isinstance(proposal[key], str) or not proposal[key]:
            raise ContractError("SCHEMA_INVALID", f"{key} must be nonempty")
    if proposal["on_failure"] != "KEEP_INCUMBENT":
        raise ContractError("SCHEMA_INVALID", "Only KEEP_INCUMBENT is implemented")
    if proposal["action"] not in actions[role]:
        raise ContractError("UNSUPPORTED_ACTION", f"{role} cannot perform {proposal['action']}")
    for key in ("targets", "reason_codes", "evidence_refs"):
        if not isinstance(proposal[key], list) or not all(isinstance(v, str) and v for v in proposal[key]):
            raise ContractError("SCHEMA_INVALID", f"{key} must contain nonempty strings")
    unknown = sorted(set(proposal["targets"]) - known_targets)
    if unknown:
        kinds = {"cfg:": "candidate", "pool:": "pool", "table:": "cost table", "sha256:": "artifact", "scope:": "scope"}
        named = [(t, next((k for p, k in kinds.items() if t.startswith(p)), None)) for t in unknown[:3]]
        if any(kind for _, kind in named):
            raise ContractError("INVALID_TARGET", "targets lists site ids only (or [] with target_scope_ref); "
                                + "; ".join(f"{t} is a {kind} id: it belongs in arguments (e.g. candidate_id)"
                                            if kind == "candidate" else f"{t} is a {kind} id, not a site"
                                            for t, kind in named if kind))
        raise ContractError("INVALID_TARGET", f"Action references an unknown site or block: {unknown[:3]}")
    if not isinstance(proposal["arguments"], dict):
        raise ContractError("SCHEMA_INVALID", "arguments must be an object")
    resource_limits(proposal["requested_budget"])
    if "decision_summary" in proposal and not isinstance(proposal["decision_summary"], str):
        raise ContractError("SCHEMA_INVALID", "decision_summary must be text")
    canonical_json(proposal)  # Reject nonfinite / nonserializable payloads before executing anything.
    return proposal
