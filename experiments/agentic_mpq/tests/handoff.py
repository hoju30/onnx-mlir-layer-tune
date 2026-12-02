"""Test helpers for agentic-mpq-task/1: delegation arguments and RETURN reports, built the way RulePolicy builds
them (the Runtime still checks everything)."""
from agentic_mpq.policies import return_report, task_request
from agentic_mpq.taskflow import OUTPUTS_BY_ACTION, TASK_SCHEMA

# the deliverable a test's delegation asks for when it does not say otherwise
DEFAULT_OUTPUT = {
    "TUNE_QUANTIZER": ("pool", {}),
    "REQUEST_ESTIMATE": ("cost_table", {"coverage_policy": "ALLOW_UNKNOWN"}),
    "RUN_SEARCH": ("candidate", {}),
    "REQUEST_FULL_EVAL": ("validation", {}),
    "REQUEST_PAIRWISE": ("cost_table", {"coverage_policy": "ALLOW_UNKNOWN"}),
    "REQUEST_REFRESH": ("cost_table", {"coverage_policy": "ALLOW_UNKNOWN"}),
    "REQUEST_MEASUREMENT": ("cost_table", {"coverage_policy": "ALLOW_UNKNOWN"}),
}

BLOCKED_REPORT = {"schema_version": TASK_SCHEMA, "completion_status": "BLOCKED", "output_refs": [],
                  "decision_summary": "Nothing could be delivered.", "suggested_next_action": None,
                  "unresolved_items": [{"code": "TEST_BLOCKED", "severity": "BLOCKING", "message": "test", "refs": []}]}


def delegation_args(action, *, inputs=(), subjects=(), kind=None, extra=None, min_count=1, transform=False,
                    max_local_steps=None):
    default_kind, default_extra = DEFAULT_OUTPUT[action]
    spec = task_request(f"Test {action}.", [("out", kind or default_kind, min_count, list(subjects),
                                             default_extra if extra is None else extra)],
                        inputs=list(inputs), version_policy="ALLOW_MODEL_TRANSFORM" if transform else "PINNED")
    args = {"task_request": spec}
    if max_local_steps is not None:
        args["max_local_steps"] = max_local_steps
    return args


def eval_args(candidate_id):
    ref = {"kind": "candidate", "id": candidate_id}
    return delegation_args("REQUEST_FULL_EVAL", inputs=[ref], subjects=[ref])


def with_task(proposal, **options):
    """A delegation proposal without a task_request gets the default one."""
    if proposal["action"] in OUTPUTS_BY_ACTION and "task_request" not in proposal["arguments"]:
        extra = {k: v for k, v in proposal["arguments"].items() if k == "max_local_steps"}
        proposal = {**proposal, "arguments": {**delegation_args(proposal["action"], **options), **extra}}
    return proposal


def return_args(runtime):
    """RETURN arguments stating the Runtime's completion preview of the current task."""
    return return_report(runtime.observation(), prefix="Test. ")


def returning(runtime, proposal):
    """A RETURN proposal with its report filled from the current task's preview."""
    if proposal["action"] == "RETURN" and not proposal["arguments"]:
        proposal = {**proposal, "targets": [], "arguments": return_args(runtime)}
    return proposal


def delegation_for(runtime, action, *, transform=True):
    """Default delegation arguments for a test harness: REQUEST_REFRESH / REQUEST_FULL_EVAL name the latest
    current candidate; TUNE_QUANTIZER may transform the model (OS+ tests) unless transform=False."""
    current = [cid for cid, c in runtime.state["candidates"].items() if c["versions"] == runtime.state["versions"]]
    if action in ("REQUEST_REFRESH", "REQUEST_FULL_EVAL") and current:
        ref = {"kind": "candidate", "id": current[-1]}
        if action == "REQUEST_FULL_EVAL":
            return delegation_args(action, inputs=[ref], subjects=[ref])
        return delegation_args(action, inputs=[ref])
    return delegation_args(action, transform=transform and action == "TUNE_QUANTIZER")
