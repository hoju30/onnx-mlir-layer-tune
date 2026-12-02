"""Structured task handoff (agentic-mpq-task/1): TaskSpec for delegations, ReturnReport for RETURN.

Shape validation only; references, provenance, versions and completion are checked by the Runtime against its
committed state (shared/task_handoff.md). The Runtime, the backends' local checks and RulePolicy use these same
functions, so the action guide, the local validation and the Runtime agree.
"""
from __future__ import annotations

import copy
import re

from .contracts import ContractError, canonical_json

TASK_SCHEMA = "agentic-mpq-task/1"
# preview: a PREVIEW_POOL result, one per quantizer (its id is the quantizer_id)
ARTIFACT_KINDS = ("model", "pool", "cost_table", "candidate", "validation", "evidence", "preview")
VERSION_POLICIES = ("PINNED", "ALLOW_MODEL_TRANSFORM")
REUSE_POLICIES = ("TASK_OUTPUT", "ALLOW_INPUT")
COVERAGE_POLICIES = ("REQUIRE_KNOWN", "ALLOW_UNKNOWN")
COMPLETION_STATUSES = ("COMPLETED", "PARTIAL", "BLOCKED")
SEVERITIES = ("BLOCKING", "LIMITATION")
MAX_REFS, MAX_OUTPUTS, MAX_ITEMS, MAX_TEXT = 64, 16, 32, 1000
MAX_LISTED_PROBLEMS = 12           # problems one rejection names; the rest are counted
# what each delegation may ask for (task_handoff.md section 2)
OUTPUTS_BY_ACTION = {
    "TUNE_QUANTIZER": ("pool", "model", "preview"),
    "REQUEST_ESTIMATE": ("cost_table", "evidence"),
    "RUN_SEARCH": ("candidate",),
    "REQUEST_FULL_EVAL": ("validation",),
    "REQUEST_PAIRWISE": ("cost_table", "evidence"),
    "REQUEST_REFRESH": ("cost_table",),
    "PROFILE_MORE": ("evidence",),
    "EXTEND_CALIBRATION": ("evidence",),
    "REQUEST_MEASUREMENT": ("cost_table", "validation", "evidence"),
}
_CODE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def _text(value, name, limit=MAX_TEXT):
    if not isinstance(value, str) or not 1 <= len(value) <= limit:
        raise ContractError("SCHEMA_INVALID", f"{name} must be a string of 1-{limit} characters")
    return value


def _fields(value, name, required, optional=()):
    if not isinstance(value, dict):
        raise ContractError("SCHEMA_INVALID", f"{name} must be an object")
    missing, extra = set(required) - set(value), set(value) - set(required) - set(optional)
    if missing or extra:
        raise ContractError("SCHEMA_INVALID", f"{name}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def ref_key(ref: dict) -> str:
    return f"{ref['kind']}:{ref['id']}"


def validate_ref(ref, name="ref") -> dict:
    _fields(ref, name, ("kind", "id"))
    if ref["kind"] not in ARTIFACT_KINDS:
        raise ContractError("SCHEMA_INVALID", f"{name}.kind must be one of {list(ARTIFACT_KINDS)}")
    _text(ref["id"], f"{name}.id", 256)
    return {"kind": ref["kind"], "id": ref["id"]}


def validate_refs(refs, name, limit=MAX_REFS) -> list[dict]:
    if not isinstance(refs, list) or len(refs) > limit:
        raise ContractError("SCHEMA_INVALID", f"{name} must be a list of at most {limit} ArtifactRefs")
    out = [validate_ref(r, f"{name}[{i}]") for i, r in enumerate(refs)]
    if len({ref_key(r) for r in out}) != len(out):
        raise ContractError("SCHEMA_INVALID", f"{name} lists a reference twice")
    return out


class _Problems:
    """Every shape problem of one delegation, so that one rejection names them all (a weaker model otherwise fixes
    them one rejected step at a time). One problem keeps its plain message."""

    def __init__(self):
        self.messages: list[str] = []

    def add(self, message: str):
        self.messages.append(message)

    def check(self, fn, *args) -> bool:
        try:
            fn(*args)
            return True
        except ContractError as error:
            self.messages.append(str(error))
            return False

    def raise_if_any(self):
        if not self.messages:
            return
        shown = self.messages[:MAX_LISTED_PROBLEMS]
        text = "; ".join(shown) + (f"; and {len(self.messages) - len(shown)} more" if len(self.messages) > len(shown)
                                   else "")
        raise ContractError("SCHEMA_INVALID", text if len(self.messages) == 1 else
                            f"{len(self.messages)} problems: {text}")


def _collect_refs(refs, name, problems: _Problems) -> tuple[list[dict], bool]:
    """validate_refs, recording each bad ref instead of stopping at the first one; returns (valid refs, all valid)."""
    if not isinstance(refs, list) or len(refs) > MAX_REFS:
        problems.add(f"{name} must be a list of at most {MAX_REFS} ArtifactRefs")
        return [], False
    out, ok = [], True
    for i, ref in enumerate(refs):
        try:
            out.append(validate_ref(ref, f"{name}[{i}]"))
        except ContractError as error:
            problems.add(str(error))
            ok = False
    if len({ref_key(r) for r in out}) != len(out):
        problems.add(f"{name} lists a reference twice")
        ok = False
    return out, ok


def _requirement(req, i, delegated_action, inputs, problems: _Problems, keys: set) -> dict | None:
    name = f"expected_outputs[{i}]"
    if not isinstance(req, dict):
        problems.add(f"{name} must be an object")
        return None
    kind = req.get("kind")
    extra = {"cost_table": (("coverage_policy",), ("methods",)), "evidence": (("actions",), ())}.get(kind, ((), ()))
    problems.check(_fields, req, name, ("key", "kind", "min_count", "subject_refs", "reuse_policy") + extra[0], extra[1])
    if "key" in req and problems.check(_text, req["key"], f"{name}.key", 64):
        if req["key"] in keys:
            problems.add(f"expected_outputs key {req['key']!r} is repeated")
        keys.add(req["key"])
    allowed = OUTPUTS_BY_ACTION[delegated_action]
    if kind not in allowed:
        problems.add(f"{delegated_action} can require {list(allowed)}, not {kind!r}")
    count = req.get("min_count")
    if "min_count" in req and (isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_REFS):
        problems.add(f"{name}.min_count must be an integer 1-{MAX_REFS}")
    subjects, subjects_ok = [], False
    if "subject_refs" in req:
        subjects, subjects_ok = _collect_refs(req["subject_refs"], f"{name}.subject_refs", problems)
        if subjects_ok and inputs is not None and {ref_key(r) for r in subjects} - {ref_key(r) for r in inputs}:
            problems.add(f"{name}.subject_refs must be listed in input_refs")
    if "reuse_policy" in req and req["reuse_policy"] not in REUSE_POLICIES:
        problems.add(f"{name}.reuse_policy must be one of {list(REUSE_POLICIES)}")
    item = {"key": req.get("key"), "kind": kind, "min_count": count, "subject_refs": subjects,
            "reuse_policy": req.get("reuse_policy")}
    if kind == "cost_table":
        if "coverage_policy" in req and req["coverage_policy"] not in COVERAGE_POLICIES:
            problems.add(f"{name}.coverage_policy must be one of {list(COVERAGE_POLICIES)}")
        item["coverage_policy"] = req.get("coverage_policy")
        if "methods" in req and problems.check(_names, req["methods"], f"{name}.methods"):
            item["methods"] = list(req["methods"])
    if kind == "evidence" and "actions" in req and problems.check(_names, req["actions"], f"{name}.actions"):
        item["actions"] = list(req["actions"])
    if kind == "validation" and delegated_action == "REQUEST_FULL_EVAL" and subjects_ok and \
            not any(r["kind"] == "candidate" for r in subjects):
        problems.add(f"{name}: a validation names its candidate in subject_refs")
    return item


def _task_spec(spec, delegated_action: str, problems: _Problems) -> dict | None:
    if not isinstance(spec, dict):
        problems.add("task_request must be an object")
        return None
    problems.check(_fields, spec, "task_request", ("objective", "input_refs", "expected_outputs", "version_policy"))
    if "objective" in spec:
        problems.check(_text, spec["objective"], "task_request.objective")
        if isinstance(spec["objective"], str) and OBJECTIVE_PLACEHOLDER[:30] in spec["objective"]:
            problems.add("task_request.objective is the example's placeholder: write your own (what the subtask "
                         "should try and why, from the evidence)")
    inputs = None                                   # None: unknown, so subject_refs are not compared with it
    if "input_refs" in spec:
        refs, ok = _collect_refs(spec["input_refs"], "task_request.input_refs", problems)
        inputs = refs if ok else None
    policy = spec.get("version_policy")
    if "version_policy" in spec:
        if policy not in VERSION_POLICIES:
            problems.add(f"version_policy must be one of {list(VERSION_POLICIES)}")
        elif policy == "ALLOW_MODEL_TRANSFORM" and delegated_action != "TUNE_QUANTIZER":
            problems.add("ALLOW_MODEL_TRANSFORM is only for TUNE_QUANTIZER")
    normalized = []
    if "expected_outputs" in spec:
        outputs = spec["expected_outputs"]
        if not isinstance(outputs, list) or not 1 <= len(outputs) <= MAX_OUTPUTS:
            problems.add(f"expected_outputs must list 1-{MAX_OUTPUTS} requirements (take them from the example's "
                         f"output_templates, with the min_count you need)")
        else:
            keys: set = set()
            normalized = [_requirement(req, i, delegated_action, inputs, problems, keys) for i, req in enumerate(outputs)]
            counts = [r["min_count"] for r in normalized if r and isinstance(r["min_count"], int)]
            if sum(counts) > MAX_REFS:
                problems.add(f"the min_count values add up to more than {MAX_REFS}")
    if delegated_action == "REQUEST_REFRESH" and inputs is not None and not any(r["kind"] == "candidate" for r in inputs):
        problems.add("REQUEST_REFRESH names its background candidate in input_refs")
    return {"objective": spec.get("objective"), "input_refs": inputs, "expected_outputs": normalized,
            "version_policy": policy}


def validate_task_spec(spec, delegated_action: str) -> dict:
    """The agent-written part of a delegation (objective, input_refs, expected_outputs, version_policy). Every shape
    problem is reported in one SCHEMA_INVALID."""
    if delegated_action not in OUTPUTS_BY_ACTION:
        raise ContractError("UNSUPPORTED_ACTION", f"{delegated_action} is not a delegation")
    problems = _Problems()
    out = _task_spec(spec, delegated_action, problems)
    problems.raise_if_any()
    canonical_json(spec)
    return out


def _names(values, name):
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values) \
            or len(set(values)) != len(values):
        raise ContractError("SCHEMA_INVALID", f"{name} must be a nonempty list of distinct names")
    return list(values)


def validate_delegation_arguments(args, delegated_action: str) -> dict:
    """Delegation arguments: task_request (required) and max_local_steps (optional); nothing else. Every shape
    problem, of the arguments and of the task_request, is reported in one SCHEMA_INVALID."""
    if delegated_action not in OUTPUTS_BY_ACTION:
        raise ContractError("UNSUPPORTED_ACTION", f"{delegated_action} is not a delegation")
    if not isinstance(args, dict):
        raise ContractError("SCHEMA_INVALID", "arguments must be an object")
    problems = _Problems()
    problems.check(_fields, args, "arguments", ("task_request",), ("max_local_steps",))
    out = {}
    if "task_request" in args:
        out["task_request"] = _task_spec(args["task_request"], delegated_action, problems)
    if "max_local_steps" in args:
        steps = args["max_local_steps"]
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
            problems.add("max_local_steps must be a positive integer")
        out["max_local_steps"] = steps
    problems.raise_if_any()
    canonical_json(args["task_request"])
    return out


def validate_return_report(args) -> dict:
    """RETURN arguments: exactly the six report fields."""
    _fields(args, "RETURN arguments", ("schema_version", "completion_status", "output_refs", "decision_summary",
                                       "unresolved_items", "suggested_next_action"))
    if args["schema_version"] != TASK_SCHEMA:
        raise ContractError("SCHEMA_INVALID", f"schema_version must be {TASK_SCHEMA!r}")
    if args["completion_status"] not in COMPLETION_STATUSES:
        raise ContractError("SCHEMA_INVALID", f"completion_status must be one of {list(COMPLETION_STATUSES)}")
    outputs = validate_refs(args["output_refs"], "output_refs")
    _text(args["decision_summary"], "decision_summary")
    items = args["unresolved_items"]
    if not isinstance(items, list) or len(items) > MAX_ITEMS:
        raise ContractError("SCHEMA_INVALID", f"unresolved_items must list at most {MAX_ITEMS} items")
    clean_items = []
    for i, item in enumerate(items):
        _fields(item, f"unresolved_items[{i}]", ("code", "severity", "message", "refs"))
        if not isinstance(item["code"], str) or not _CODE.match(item["code"]):
            raise ContractError("SCHEMA_INVALID", f"unresolved_items[{i}].code must be an UPPER_CASE code (1-64)")
        if item["severity"] not in SEVERITIES:
            raise ContractError("SCHEMA_INVALID", f"unresolved_items[{i}].severity must be one of {list(SEVERITIES)}")
        clean_items.append({"code": item["code"], "severity": item["severity"],
                            "message": _text(item["message"], f"unresolved_items[{i}].message"),
                            "refs": validate_refs(item["refs"], f"unresolved_items[{i}].refs")})
    nxt = args["suggested_next_action"]
    if nxt is not None:
        _fields(nxt, "suggested_next_action", ("action", "reason", "refs"))
        _text(nxt["action"], "suggested_next_action.action", 64)
        nxt = {"action": nxt["action"], "reason": _text(nxt["reason"], "suggested_next_action.reason"),
               "refs": validate_refs(nxt["refs"], "suggested_next_action.refs")}
    canonical_json(args)
    return {"schema_version": TASK_SCHEMA, "completion_status": args["completion_status"], "output_refs": outputs,
            "decision_summary": args["decision_summary"], "unresolved_items": clean_items,
            "suggested_next_action": nxt}


FAILURE_CODES = {"cost_table": "MISSING_COST", "candidate": "NO_FEASIBLE_CANDIDATE", "validation": "NOT_VALIDATED",
                 "pool": "NO_POOL", "model": "NO_MODEL", "evidence": "NO_EVIDENCE", "preview": "NO_PREVIEW"}


def report_from_checks(checks: list[dict], *, termination: str | None = None, extra_items=(),
                       summary_prefix: str = "") -> dict:
    """A RETURN report that states exactly what the completion checks found: COMPLETED when every requirement
    passed and nothing blocks, PARTIAL when some required output exists, else BLOCKED. Used by the Runtime for the
    reports it writes itself and by RulePolicy for its RETURN."""
    matched = []
    for check in checks:                          # complete outputs first, then partial (incomplete) ones
        for ref in check["matched_refs"] + check.get("partial_refs", []):
            if ref not in matched:
                matched.append(ref)
    all_passed = all(c["passed"] for c in checks)
    items = []
    for check in checks:
        if not check["passed"]:
            why = "; ".join(check["reasons"][:3]) or "no matching output"
            items.append({"code": FAILURE_CODES.get(check["kind"], "REQUIREMENT_UNMET"), "severity": "BLOCKING",
                          "message": f"{check['key']}: {len(check['matched_refs'])} of {check['required']} {check['kind']} "
                                     f"output(s) meet the requirement ({why})"[:MAX_TEXT],
                          "refs": copy.deepcopy(check["subject_refs"])[:MAX_REFS]})
        if check.get("unknown_refs"):
            items.append({"code": "MISSING_COST", "severity": "LIMITATION",
                          "message": f"{check['key']}: unknown (null) costs remain; they are not zero"[:MAX_TEXT],
                          "refs": copy.deepcopy(check["unknown_refs"])[:MAX_REFS]})
    for item in extra_items:
        items.append(copy.deepcopy(item))
    if termination is not None:
        items.append({"code": termination, "severity": "LIMITATION" if all_passed else "BLOCKING",
                      "message": f"the Runtime ended the task: {termination}", "refs": []})
    blocking = any(i["severity"] == "BLOCKING" for i in items)
    status = "COMPLETED" if all_passed and not blocking else ("PARTIAL" if matched else "BLOCKED")
    if status == "BLOCKED" and not blocking:
        items.append({"code": "REQUIREMENT_UNMET", "severity": "BLOCKING", "message": "no required output exists",
                      "refs": []})
    passed = ", ".join(f"{c['key']} {'ok' if c['passed'] else 'unmet'}" for c in checks)
    summary = f"{summary_prefix}{status}: {len(matched)} output(s); requirements: {passed}"[:MAX_TEXT]
    return {"schema_version": TASK_SCHEMA, "completion_status": status, "output_refs": matched[:MAX_REFS],
            "decision_summary": summary, "unresolved_items": items[:MAX_ITEMS], "suggested_next_action": None}


def guide_task_request(delegated_action: str, max_local_steps: int) -> str:
    """The delegation arguments as the action guide shows them (the same rules validate_task_spec applies)."""
    kinds = OUTPUTS_BY_ACTION[delegated_action]
    extra = []
    if "cost_table" in kinds:
        extra.append('cost_table also needs "coverage_policy": REQUIRE_KNOWN | ALLOW_UNKNOWN and may give '
                     '"methods": [table methods, e.g. "BC"]; it is bound to one pool whose options (on the '
                     "targets) it must price: name it in subject_refs, or the Runtime binds the only pool of "
                     "input_refs (else the active pool) and refuses an ambiguous request; a missing option is unknown "
                     "like a null cost" + ("; the refreshed table is bound to one background candidate (subject_refs, "
                                           "or the only candidate of input_refs)" if delegated_action == "REQUEST_REFRESH"
                                           else ""))
    if "evidence" in kinds:
        extra.append('evidence also needs "actions": [tool actions whose successful evidence counts]')
    if "validation" in kinds and delegated_action == "REQUEST_FULL_EVAL":
        extra.append("a validation names its candidate in subject_refs")
    return (f'arguments: {{"task_request": {{"objective": <1-1000 chars>, "input_refs": [ArtifactRef, <= {MAX_REFS}], '
            f'"expected_outputs": [OutputRequirement, 1-{MAX_OUTPUTS}], "version_policy": '
            f'{"PINNED | ALLOW_MODEL_TRANSFORM" if delegated_action == "TUNE_QUANTIZER" else "PINNED"}}}, '
            f'"max_local_steps": <int <= {max_local_steps}, optional>}}. ArtifactRef = {{"kind": one of '
            f'{list(ARTIFACT_KINDS)}, "id": <id from the observation: model version, pool_id, table_id, candidate '
            f'id, a candidate\'s validation_ref, an evidence ref>}}. OutputRequirement = {{"key": <unique name>, '
            f'"kind": one of {list(kinds)}, "min_count": <1-64>, "subject_refs": [refs from input_refs the output '
            f'must belong to], "reuse_policy": TASK_OUTPUT | ALLOW_INPUT}}' + ("; " + "; ".join(extra) if extra else "")
            + ". The Runtime checks the outputs; the objective grants no tools or budget.")


EXAMPLE_PLACEHOLDERS = {"pool": "<pool_id from candidate_pools>", "candidate": "<candidate id from candidates>",
                        "cost_table": "<table_id from cost_tables>"}
OBJECTIVE_PLACEHOLDER = "<write the objective yourself: what the subtask should try and why, citing the evidence>"
EXAMPLE_NOTE = ("delegation_examples: format help per delegation you may send, not a plan. arguments shows the shape "
                "with this run's current ids (<...> marks an id that does not exist yet); its objective is a placeholder "
                "and its expected_outputs is empty on purpose: write the objective yourself from what you know "
                "(evidence_index summaries, objective.reference, child_task_results): what the subtask should try and "
                "why; and put in expected_outputs the requirements you need back, taken from output_templates with the "
                "min_count you want (task_contract says what each kind means). requested_budget lets the subtask run, "
                "for the example's main output, any producing tool (held tool_seconds included) plus one more call, "
                "capped by your remaining budget; size it to what you ask. llm_micro_usd may be added: a subtask's "
                "first three requests are topped up anyway.")


def example_delegation(delegated_action: str, *, pool: str | None = None, candidate: str | None = None,
                       table: str | None = None, evidence_actions=(), compare_quantizers: bool = False) -> dict | None:
    """Format help for one delegation: arguments with the run's registered ids (EXAMPLE_PLACEHOLDERS otherwise), the
    objective left to the delegating role (OBJECTIVE_PLACEHOLDER, refused if sent unchanged) and expected_outputs
    left empty; output_templates: one valid requirement per output kind the action offers (min_count 1, to be set);
    main_outputs: the requirements the example budget is sized for. None for an evidence-only delegation without an
    evidence-producing tool. compare_quantizers (PREVIEW_POOL offered): TUNE_QUANTIZER also offers a preview
    template."""
    def ref(kind, value):
        return {"kind": kind, "id": value or EXAMPLE_PLACEHOLDERS[kind]}

    def output(key, kind, subjects, min_count=1, **extra):
        return {"key": key, "kind": kind, "min_count": min_count, "subject_refs": subjects,
                "reuse_policy": "TASK_OUTPUT", **extra}
    p = ref("pool", pool)
    c = ref("candidate", candidate)
    table_output = output("table", "cost_table", [p], coverage_policy="REQUIRE_KNOWN")
    evidence = ({"evidence": output("evidence", "evidence", [], actions=[evidence_actions[0]])}
                if evidence_actions else {})
    examples = {        # action: (input_refs, output_templates, main output kind)
        "TUNE_QUANTIZER": ([], {"pool": output("pool", "pool", []), "model": output("model", "model", []),
                                **({"preview": output("previews", "preview", [])} if compare_quantizers else {})},
                           "pool"),
        "REQUEST_ESTIMATE": ([p], {"cost_table": table_output, **evidence}, "cost_table"),
        "REQUEST_MEASUREMENT": ([p], {"cost_table": table_output, **evidence}, "cost_table"),
        "REQUEST_PAIRWISE": ([p], {"cost_table": table_output, **evidence}, "cost_table"),
        "REQUEST_REFRESH": ([p, c], {"cost_table": output("table", "cost_table", [p, c],
                                                          coverage_policy="REQUIRE_KNOWN")}, "cost_table"),
        "RUN_SEARCH": ([p, ref("cost_table", table)], {"candidate": output("candidates", "candidate", [p])},
                       "candidate"),
        "REQUEST_FULL_EVAL": ([c], {"validation": output("validation", "validation", [c])}, "validation"),
    }
    if delegated_action in ("PROFILE_MORE", "EXTEND_CALIBRATION"):
        if not evidence_actions:
            return None
        examples[delegated_action] = ([], evidence, "evidence")
    inputs, templates, main = examples[delegated_action]
    return {"arguments": {"task_request": {"objective": OBJECTIVE_PLACEHOLDER, "input_refs": inputs,
                                           "expected_outputs": [], "version_policy": "PINNED"}},
            "output_templates": templates, "main_outputs": [templates[main]]}


def guide_task_common(max_local_steps: int) -> str:
    """COMPACT observations: the TaskRequest format every delegation shares, stated once (task_contract)."""
    return (f'A delegation\'s arguments: {{"task_request": {{"objective": <1-1000 chars>, "input_refs": [ArtifactRef, '
            f'<= {MAX_REFS}], "expected_outputs": [OutputRequirement, 1-{MAX_OUTPUTS}], "version_policy": PINNED (or '
            f'ALLOW_MODEL_TRANSFORM where the action allows it)}}, "max_local_steps": <int <= {max_local_steps}, '
            f'optional>}}. ArtifactRef = {{"kind": one of {list(ARTIFACT_KINDS)}, "id": <id from the observation: model '
            f'version, pool_id, table_id, candidate id, a candidate\'s validation_ref, an evidence ref>}}. '
            f'OutputRequirement = {{"key": <unique name>, "kind": one of the action\'s output kinds, "min_count": '
            f'<1-64>, "subject_refs": [refs from input_refs the output must belong to], "reuse_policy": TASK_OUTPUT | '
            f'ALLOW_INPUT}}; a cost_table requirement also needs "coverage_policy": REQUIRE_KNOWN | ALLOW_UNKNOWN and '
            f'may give "methods": [table methods, e.g. "BC"]; it is bound to one pool whose options (on the targets) '
            f'it must price: name it in subject_refs, or the Runtime binds the only pool of input_refs (else the active '
            f'pool) and refuses an ambiguous request; a missing option is unknown like a null cost; an evidence '
            f'requirement also needs "actions": [tool actions whose successful evidence counts]; a preview '
            f'requirement counts PREVIEW_POOL results of distinct quantizers (min_count 2 = two quantizers compared). The Runtime checks '
            f'the outputs; the objective grants no tools or budget. requested_budget: the resources split from your '
            f'remaining_budget for the subtask (the unused part returns when it RETURNs); it must cover the tools you '
            f'expect the role to run (delegate_roles lists their costs) and, as llm_micro_usd, the role\'s own LLM '
            f'requests. targets: the sites the subtask may act on (or [] with target_scope_ref for all of yours).')


def guide_task_specific(delegated_action: str, target_role: str) -> str:
    """COMPACT observations: what one delegation action adds to task_contract."""
    kinds = OUTPUTS_BY_ACTION[delegated_action]
    extra = []
    if delegated_action == "TUNE_QUANTIZER":
        extra.append("version_policy may be ALLOW_MODEL_TRANSFORM")
    if delegated_action == "REQUEST_REFRESH":
        extra.append("the refreshed table is bound to one background candidate (subject_refs, or the only "
                     "candidate of input_refs)")
    if "validation" in kinds and delegated_action == "REQUEST_FULL_EVAL":
        extra.append("a validation names its candidate in subject_refs")
    return (f"Delegate a bounded subtask to the {target_role} role (task_contract; tool costs in "
            f"delegate_roles.{target_role}). Output kinds: {list(kinds)}" + ("; " + "; ".join(extra) if extra else "")
            + ".")


GUIDE_RETURN = (f'arguments: {{"schema_version": "{TASK_SCHEMA}", "completion_status": COMPLETED | PARTIAL | BLOCKED, '
                f'"output_refs": [ArtifactRef of outputs this task (or its subtasks) committed, <= {MAX_REFS}], '
                f'"decision_summary": <1-1000 chars: what was done, results, limits; no full reasoning>, '
                f'"unresolved_items": [{{"code": <UPPER_CASE>, "severity": BLOCKING | LIMITATION, "message": <text>, '
                f'"refs": [ArtifactRef]}}, <= {MAX_ITEMS}], "suggested_next_action": null or {{"action": <an action of '
                f'the parent role>, "reason": <text>, "refs": [ArtifactRef]}}}}. COMPLETED only when every '
                f'expected output passes (task.completion_preview) and nothing blocks; PARTIAL when some required '
                f'output exists; BLOCKED with at least one BLOCKING item otherwise. Unknown costs under ALLOW_UNKNOWN '
                f'must be listed as a LIMITATION citing the table. Finish this subtask and hand control back.')
