"""Serial hierarchical task runner with shared budgets and fail-closed commits.

Only registered, bounded Python adapters execute tools. LLM values cannot set
quality measurements, enable capabilities, or promote an unvalidated candidate.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass, field
from typing import Callable

from .config import EXECUTION_BACKENDS, validate_experiment
from .formats import FORMAT_BITS, grid_text, is_posit
from .context import (CONTEXT_VERSION, NUMBER_FORMAT_ROLES, ContextReader, project, request_brief, request_key,
                      resolve_settings)
from .contracts import (ACTION_SCHEMA_VERSION, ContractError, RESOURCES, digest, finite_number, resource_limits,
                        role_actions, validate_action)
from .problems import SOLVER_OPTIONS, build_problem, summarize_pool, summarize_table, validate_pool, validate_table
from .storage import ArtifactStore
from .taskflow import (ARTIFACT_KINDS, EXAMPLE_NOTE, GUIDE_RETURN, TASK_SCHEMA, example_delegation,
                       guide_task_common,
                       guide_task_request, guide_task_specific, ref_key, report_from_checks,
                       validate_delegation_arguments, validate_return_report)
from .tools import validate_allocation


class BudgetManager:
    """Child reservations split a parent's grant instead of reserving twice. A hold reserves an upper bound
    inside one grant (an LLM request in flight) and is released into the actual charge."""
    def __init__(self, limits: dict):
        self.grants = {"global": self._grant(resource_limits(limits), None)}
        self.holds: dict[str, dict] = {}

    @staticmethod
    def _grant(limits, parent):
        return {"limits": limits, "parent": parent,
                "used": dict.fromkeys(RESOURCES, 0),
                "reserved": dict.fromkeys(RESOURCES, 0), "closed": False}

    def remaining(self, grant_id="global"):
        grant = self.grants[grant_id]
        if grant["closed"]:
            return dict.fromkeys(RESOURCES, 0)
        return {k: grant["limits"][k] - grant["used"][k] - grant["reserved"][k] for k in RESOURCES}

    @staticmethod
    def shortfall(need: dict, available: dict) -> str:
        """Each resource a request exceeds, as 'name requested X, remaining Y' (the others fit)."""
        def num(v):
            return f"{v:g}" if isinstance(v, float) else str(v)
        return "; ".join(f"{k} requested {num(need[k])}, remaining {num(max(available[k], 0))}"
                         for k in RESOURCES if need.get(k, 0) > available.get(k, 0))

    def split(self, parent_id: str, child_id: str, limits: dict):
        limits = resource_limits(limits)
        if child_id in self.grants:
            raise ContractError("GRANT_INVALID", "Grant id already exists")
        available = self.remaining(parent_id)
        if any(limits[k] > available[k] for k in RESOURCES):
            raise ContractError("BUDGET_EXCEEDED", "Child request exceeds its parent grant: "
                                f"{self.shortfall(limits, available)} (request at most what remains of each "
                                "resource; the resources not named fit)")
        for key in RESOURCES:
            self.grants[parent_id]["reserved"][key] += limits[key]
        self.grants[child_id] = self._grant(limits, parent_id)

    def top_up(self, grant_id: str, usage: dict):
        """Raise an open child grant's limits by usage, split from its parent's remaining budget."""
        usage = resource_limits(usage)
        grant = self.grants[grant_id]
        parent = grant["parent"]
        if parent is None or grant["closed"]:
            raise ContractError("GRANT_INVALID", "Only an open child grant can be topped up")
        if any(usage[k] > self.remaining(parent)[k] for k in RESOURCES):
            raise ContractError("BUDGET_EXCEEDED", "The top-up exceeds the parent's remaining grant: "
                                + self.shortfall(usage, self.remaining(parent)))
        for key in RESOURCES:
            self.grants[parent]["reserved"][key] += usage[key]
            grant["limits"][key] += usage[key]

    def consume(self, grant_id: str, usage: dict, *, force: bool = False):
        """force records money already spent even past the limit (the grant then has nothing left)."""
        usage = resource_limits(usage)
        if not force and any(usage[k] > self.remaining(grant_id)[k] for k in RESOURCES):
            raise ContractError("BUDGET_EXCEEDED", "Tool cost exceeds available grant: "
                                + self.shortfall(usage, self.remaining(grant_id)))
        grant = self.grants[grant_id]
        for key in RESOURCES:
            grant["used"][key] += usage[key]
        parent = grant["parent"]
        while parent is not None:
            grant = self.grants[parent]
            for key in RESOURCES:
                grant["used"][key] += usage[key]
                grant["reserved"][key] -= usage[key]
            parent = grant["parent"]

    def hold(self, grant_id: str, hold_id: str, usage: dict):
        usage = resource_limits(usage)
        if hold_id in self.holds:
            raise ContractError("GRANT_INVALID", "Hold id already exists")
        if any(usage[k] > self.remaining(grant_id)[k] for k in RESOURCES):
            raise ContractError("BUDGET_EXCEEDED", "The upper bound exceeds the remaining grant: "
                                + self.shortfall(usage, self.remaining(grant_id)))
        for key in RESOURCES:
            self.grants[grant_id]["reserved"][key] += usage[key]
        self.holds[hold_id] = {"grant": grant_id, "usage": usage}

    def release(self, hold_id: str, actual: dict):
        held = self.holds.pop(hold_id)
        for key in RESOURCES:
            self.grants[held["grant"]]["reserved"][key] -= held["usage"][key]
        self.consume(held["grant"], actual, force=True)

    def close(self, grant_id: str):
        grant = self.grants[grant_id]
        if grant["closed"]:
            return
        if any(grant["reserved"].values()):
            raise ContractError("GRANT_INVALID", "Close child grants first")
        if grant["parent"] is not None:
            parent = self.grants[grant["parent"]]
            for key in RESOURCES:
                parent["reserved"][key] -= grant["limits"][key] - grant["used"][key]
        grant["closed"] = True


@dataclass
class Tool:
    function: Callable[[dict, dict], dict]
    cost: dict = field(default_factory=lambda: {"tool_calls": 1})
    execution_mode: str = "REAL"
    argument_keys: tuple[str, ...] = ()
    description: str = ""     # shown to the policy in action_guide; not part of the capability record
    # Checks the arguments against the committed state before any budget is charged; raises ContractError.
    precheck: Callable[[dict, dict], None] | None = None
    # What the Runtime commits from a successful result: "pool" (candidate_pool), "cost_table"
    # (cost_table), "model" (a transformed model version) or "evidence" (the whole result, citable from
    # then on). None: nothing extra.
    commit: str | None = None
    # The cost of one call from its arguments; never above ``cost``, which is the upper bound the policy sees.
    cost_fn: Callable[[dict], dict] | None = None
    # The cheapest call (default ``cost``): the action is offered while this much is left.
    min_cost: dict | None = None
    # Seconds held from the task's tool_seconds before a call (a typical upper estimate); the call is then
    # charged its measured wall time. Only used when the experiment budgets tool_seconds.
    seconds_hint: int = 60
    # Seconds a call with these arguments holds (never above seconds_hint, the upper bound the policy sees);
    # min_seconds is the cheapest call's hold: the action is offered while that much is left.
    seconds_fn: Callable[[dict], int] | None = None
    min_seconds: int | None = None
    # A fixed charge instead of the measured time, from the call's arguments and the run's own state (proposal,
    # state): for a tool whose time depends on a cache shared across runs, so that what earlier runs computed
    # changes neither this run's budget nor what its agents see. The call holds and is charged exactly this.
    nominal_seconds: Callable[[dict, dict], int] | None = None
    # Cost-table methods a commit="cost_table" tool produces (USE_<M> produces M when empty); checked against a
    # TaskSpec's "methods" so that a task cannot ask for a method the experiment does not offer.
    methods: tuple[str, ...] = ()


SEARCH_ACTIONS = {"SOLVE_MILP", "RUN_SEARCH_BACKEND", "PROPOSE_VALIDATION_CANDIDATES"}
TOOL_SECONDS_NOTE = (" Tool costs include the tool_seconds a call holds while it runs: a subtask is offered a tool "
                     "only while its grant still covers that whole cost, and a delegation whose requested_budget "
                     "covers no tool producing a required output is refused.")
RETURN_EXAMPLE_NOTE = ("RETURN arguments that the completion checks support right now (what the Runtime would report "
                       "for you): send them as they are, or rewrite decision_summary and add unresolved_items in the "
                       "same shape. Every ref is an object {\"kind\": ..., \"id\": ...}.")
PARTIAL_PREFIX = "incomplete: "      # a requirement's reason for a relevant, current output that is only partial


DELEGATIONS = {
    ("coordinator", "TUNE_QUANTIZER"): "quantization_policy",
    ("coordinator", "REQUEST_ESTIMATE"): "evaluation",
    ("coordinator", "RUN_SEARCH"): "search",
    ("coordinator", "REQUEST_FULL_EVAL"): "evaluation",
    # the same Evaluation subtask with a stated purpose (spec names): the request text says what is needed
    ("coordinator", "REQUEST_PAIRWISE"): "evaluation",
    ("coordinator", "REQUEST_REFRESH"): "evaluation",
    ("coordinator", "PROFILE_MORE"): "evaluation",
    ("coordinator", "EXTEND_CALIBRATION"): "evaluation",
    ("search", "REQUEST_ESTIMATE"): "evaluation",
    ("quantization_policy", "REQUEST_MEASUREMENT"): "evaluation",
}
CONTROLS = {"ACCEPT", "STOP", "ROLLBACK", "RETURN", "NONE", "READ_EVIDENCE", "READ_CONTEXT"}
EVIDENCE_READ_LIMIT = 20_000          # characters of one READ_EVIDENCE answer; larger answers must be filtered

PROMPT_VERSION = "agentic-mpq-roles/0.42"
# config prompt_profile "0.36": the frozen 0.36 texts (an ablation of 0.37-0.39), reproduced from the current ones
PROFILE_PROMPT_EDITS = {"0.36": (
    ("; activation magnitudes and how far the largest values stretch a tensor's range bear on the activation format "
     "family too (INT shares one range per tensor, an unscaled posit has none: number_formats.posit_vs_int)", ""),
    (", and work on a pool previewed far worse than the best returns PREVIEW_REVIEW (once per pool)", ""))}


# config pool_base (0.40, CNN): PROPOSE_CANDIDATE builds every quantizer, optionally from a registered base pool
POOL_BASE_EDITS = (
    ("PROPOSE_CANDIDATE registers a candidate pool (weight formats; activation quantizer settings, as offered) with "
     "nearest weight rounding; QUANTIZE_CANDIDATE, when offered, does the same with optimized weight rounding; ",
     "PROPOSE_CANDIDATE registers a candidate pool (weight formats, activation quantizer settings and weight "
     "rounding, as offered); with base_pool_id it starts from that registered pool's settings and changes only the "
     "arguments given, reusing what the change leaves valid (its result lists changed, reused and recomputed); "),
    ("result of PROPOSE_CANDIDATE / QUANTIZE_CANDIDATE carries auto_preview.", "result of PROPOSE_CANDIDATE carries "
                                                                             "auto_preview."),
    ("change one setting at a time from the best-previewed pool (changes_vs lists what a pool changed), since",
     "change one setting at a time from the best-previewed pool (PROPOSE_CANDIDATE with that pool as base_pool_id "
     "and only that argument; changes_vs lists what a pool changed from its base pool), since"),
    ("(changes_vs: the settings it changed from the best pool previewed before it, or from the experiment default)",
     "(changes_vs: the settings it changed from its base pool, else from the best pool previewed before it, or "
     "from the experiment default)"))


# config preview_candidates / incumbent_base (0.42, CNN agents): the auto preview's candidate, and the incumbent's pool
# as PROPOSE_CANDIDATE's default base (applied after POOL_BASE_EDITS)
PREVIEW_CANDIDATE_EDITS = (
    ("result of PROPOSE_CANDIDATE carries auto_preview.",
     "result of PROPOSE_CANDIDATE carries auto_preview, whose candidate_id is the preview's MILP allocation at the hard "
     "constraints, registered as a candidate (the one SOLVE_MILP on that table finds)."),
    ("compile candidates; ACCEPT a candidate only after",
     "compile candidates (a new pool's auto preview registers its MILP allocation as a candidate, so it can be compiled "
     "and validated without a search; a search is for other allocations: other cost tables, backends or excluded "
     "candidates); ACCEPT a candidate only after"))
INCUMBENT_BASE_EDITS = (
    ("reusing what the change leaves valid (its result lists changed, reused and recomputed); ",
     "reusing what the change leaves valid (its result lists changed, reused and recomputed); without base_pool_id, "
     "once there is an incumbent, its pool is the base (base_pool_id null starts from the experiment defaults); "),
    ("the experiment's default (what a pool gets when the setting is not given)",
     "the experiment's default (what a pool gets when neither the call nor its base pool sets it)"))


def prompt_version(profile=None):
    return f"agentic-mpq-roles/{profile}" if profile else PROMPT_VERSION
COVERED_NOTE = ("every candidate of this pool is also offered by {pid} under the same quantizer: a cost table prices "
                "them alike in both, so under the same caps an MILP over this pool cannot reach a lower objective than "
                "one over {pid}, and its allocations are ones a search over {pid} can already pick. New allocations "
                "need formats {pid} does not offer, or another quantizer.")
# a subtask's first requests (one action, one follow-up on its result, RETURN) are topped up from the parent when
# its grant cannot hold them: later prompts are longer and may reserve at a higher price tier
SUBTASK_MIN_LLM_REQUESTS = 3
QUANTIZER_EXAMPLE_POOLS = 3     # the TUNE_QUANTIZER example budget: pools (one of the dearest kind) and their previews
RUN_FACTS_COMPARED = 6          # run_facts: validated candidates listed against the incumbent (best first)
RUN_FACTS_NOTE = ("Computed exactly by the Runtime from the run state; facts, not instructions. paths: what each next "
                  "path needs (upper-bound tool costs with held tool_seconds, and agent steps; LLM cost not included) "
                  "and whether the run's remaining budget covers it now. pools: the quantizer settings each pool used "
                  "and what was measured from it (changes_vs: the settings it changed from the best pool previewed before it, "
                  "or from the experiment default). settings: per quantizer setting, the experiment's default (what a "
                  "pool gets when the setting is not given), the values pools have used and the values no pool has "
                  "used yet among those a registered tool offers; a value not tried is not a recommendation, previews "
                  "and validations tell how a value does. validated_vs_incumbent: paired gains in standard errors.")
PREVIEW_REFERENCE_NOTE = ("the experiment's default quantizer previewed at these caps before the run (no pool is "
                          "registered for it): a scale for every pool's preview_objective (same unit, lower is better)")
TRANSFORM_NOTE = ("model_transform {values} needs a TUNE_QUANTIZER delegation with version_policy ALLOW_MODEL_TRANSFORM: "
                  "under PINNED (the delegation examples' value) {tools} is not offered")
SEARCH_REVIEW_NOTE = ("Send the same delegation again to run it anyway (the review is shown once per pool and budget "
                      "state); any other action continues the run.")
PREVIEW_REVIEW_NOTE = ("Send the same action again to run it anyway (the review is shown once per pool); any other "
                       "action continues the run.")
ONE_CHANGE_PRINCIPLE = ("A pool's preview measures all of its settings together: change one setting at a time from "
                        "the best-previewed pool (changes_vs lists what a pool changed), since a pool that changes "
                        "several cannot tell which one helped or hurt.")
RUN_FACTS_PROMPT = (
    "run_facts, when given: Runtime facts on each next path's needs and affordability, each pool's quantizer "
    "settings, each setting's default and untried values (untried is no recommendation), the default "
    "quantizer's preview_reference (a scale for previews) and validated candidates vs the incumbent. While a "
    "path is affordable, a first STOP returns STOP_REVIEW, and a search on a measured pool when all validated "
    "allocations are within noise returns SEARCH_REVIEW, and work on a pool previewed far worse than the best "
    "returns PREVIEW_REVIEW (once per pool); sending it again proceeds.")
COMMON_PROMPT = (
    "You act as one role in a budgeted mixed-precision post-training quantization experiment that a "
    "deterministic Runtime executes. Each turn you receive a JSON observation and must call the "
    "submit_action tool exactly once with one ActionProposal. Use only actions in allowed_actions, the "
    "argument format given in action_guide, and targets from targets. Numeric values (costs, quality, "
    "sizes) come only from tool results in the observation; never invent them, and never use held-out "
    "test data. Every proposal, including a rejected one, uses one step of a shared step budget, so check "
    "preconditions before proposing. decision_summary states in one or two sentences why this action is "
    "the next step; reason_codes are short uppercase labels; evidence_refs may only cite refs listed in "
    "the observation. Your own LLM requests are charged to your task's llm_micro_usd (millionths of a US "
    "dollar; see llm_usage); a task whose llm_micro_usd cannot cover the next request ends. Evidence that "
    "any role produced (diagnoses, conditional measurements, block errors) is listed in evidence_index with "
    "its source and key findings; READ_EVIDENCE returns its content (one step, no tool budget). Only the "
    "current model version's pools, cost tables and candidates are listed; earlier ones are under history. "
    "The experiment field describes the model family, task, execution backend, quality metric and data; tool "
    "descriptions in action_guide give each tool's model-specific details. For mixture-of-experts models the "
    "experiment also names the quality route mode and the reference routes: measurements made with other "
    "routing (e.g. FIXED_REFERENCE diagnostics) or in another route context are evidence only, and a cost a "
    "table leaves unknown (null, e.g. an expert without calibration coverage) is never zero. Subtasks follow "
    "agentic-mpq-task/1: a delegation carries a task_request (objective, input_refs, checkable expected_outputs, "
    "version_policy) and a subtask ends with RETURN carrying a structured report (completion_status, output_refs, "
    "decision_summary, unresolved_items, suggested_next_action, schema_version). Read your task.request; cite "
    "only artifacts registered in the observation, as {kind, id}; keep summaries short, never the full "
    "reasoning. The Runtime checks every claim (task.completion_preview shows its current check): a "
    "statement does not make a requirement met, so report PARTIAL or BLOCKED with the reasons when it is not. "
    "Long lists may be shown in part (total_count, has_more): what is not shown still exists, and READ_CONTEXT "
    "returns any registered pool, cost table, candidate, evidence, task result or target list, and your task's "
    "rejected actions (task_failures), page by page (one step, no tool budget); read what a decision needs "
    "instead of assuming. null is an unknown value, never zero. "
    "Tools and solvers always use the complete data. To act on all of your task's targets, send targets [] with "
    "target_scope_ref set to target_scope.ref. Do not resend an action the Runtime rejected unchanged while the "
    "versions are the same.")
ROLE_PROMPTS = {
    "coordinator": (
        "You are the Coordinator. You own global decisions: delegate bounded subtasks (TUNE_QUANTIZER to the "
        "Quantization Policy; REQUEST_ESTIMATE, REQUEST_PAIRWISE, REQUEST_REFRESH, PROFILE_MORE, "
        "EXTEND_CALIBRATION or REQUEST_FULL_EVAL to the Evaluation Policy, named by purpose; RUN_SEARCH to "
        "Search), each with a requested_budget split from your remaining budget and a task_request naming its "
        "inputs and the outputs you need; decide the next step from child_task_results (re-request, measure, "
        "compile, accept or stop; a COMPLETED subtask is not an ACCEPT); compile candidates; ACCEPT a "
        "candidate only after it has a compile report and a validation measurement that improves on the "
        "incumbent (in the experiment's quality route mode, when it names one); STOP when no affordable step can "
        "improve the incumbent. " + RUN_FACTS_PROMPT + " Later steps never lose the incumbent: only an ACCEPT of a candidate measured better (or a ROLLBACK) changes it, so a good result is no reason to STOP. The quantizer is a decision you can revisit: a pool fixes how every site is quantized (weight rounding, activation ranges, OS+), so after a validated candidate, a TUNE_QUANTIZER for a different quantizer and a comparison of its best candidate by validation at the same caps is a legitimate next step; evidence from PROFILE_MORE (DIAGNOSE_RISK) before TUNE_QUANTIZER gives the Quantization Policy the model's statistics to choose from. objective.reference, when given, is the unquantized (FP32) model's quality on the same validation split: a scale, not a target. Quantized candidates are expected to fall below it; the gap shows how much the quantization costs and how much room may be left. Write each delegation's task_request yourself from what you know (evidence_index summaries, objective.reference, child_task_results): its objective says what the subtask should try and why, and its expected_outputs say what you need back (output kinds in task_contract; a preview requirement makes the Quantization Policy compare that many quantizers); delegation_examples show only the format. A subtask needs llm_micro_usd in its "
        "requested_budget for its own LLM requests (a few times llm_usage.per_request_cost_micro_usd per step, "
        "and at least one per_request_reserved_micro_usd at any time); each of the subtask's first three requests that "
        "its grant cannot hold is topped up from your remaining llm_micro_usd; later requests are not."),
    "quantization_policy": (
        "You are the Quantization Policy. You decide how weights and activations are quantized and which "
        "candidates each site may use. PROPOSE_CANDIDATE registers a candidate pool (weight formats; activation "
        "quantizer settings, as offered) with nearest weight rounding; QUANTIZE_CANDIDATE, when offered, does the "
        "same with optimized weight rounding; OS_PLUS, when offered, applies an FP32-equivalent per-channel "
        "shift/scale to the inputs of the target layers and creates a new model version, after which earlier "
        "pools, cost tables and candidates no longer apply (only a task_request with ALLOW_MODEL_TRANSFORM permits "
        "it; NONE returns to the untransformed model). Sites the experiment fixes keep their single candidate. "
        "Evidence in evidence_index (DIAGNOSE_RISK; READ_EVIDENCE reads it, REQUEST_MEASUREMENT asks for more) "
        "shows which settings may matter: activation ranges and their per-channel spread bear on the activation "
        "range method and symmetry, and on OS_PLUS, which moves per-channel shifts and scales of a layer's input "
        "into its weights; activation magnitudes and how far the largest values stretch a tensor's range bear on the "
        "activation format family too (INT shares one range per tensor, an unscaled posit has none: "
        "number_formats.posit_vs_int); the relative weight error per format at low bit widths bears on the weight rounding "
        "(ADAROUND fits each layer's rounding to calibration data, STOCHASTIC rounds randomly with a seed). The "
        "quantizer applies to every site of the pool, except where a tool's arguments limit a setting to groups "
        "of sites (as its description says). When the experiment previews pools automatically, the "
        "result of PROPOSE_CANDIDATE / QUANTIZE_CANDIDATE carries auto_preview. " + ONE_CHANGE_PRINCIPLE + " PREVIEW_POOL, when offered, gives a pool's predicted damage "
        "at the hard constraints in one unit for every pool, so quantizers can be compared before any search or "
        "validation (the validation measurement decides in the end). "
        "Every new pool needs new cost tables. RETURN to your parent task when done, reporting the pool / model "
        "you delivered (after OS+, those of the new model version and its ranges) and its limits."),
    "evaluation": (
        "You are the Evaluation Policy. You choose which evidence to produce: DIAGNOSE_RISK for per-site risk "
        "statistics; an estimator (USE_BC and the others offered) for a per-site, per-candidate cost table on the "
        "calibration data its arguments select; and, when offered, ESTIMATE_PAIR for measured pairwise "
        "interaction terms, REFRESH_SENSITIVITY / CONDITIONAL_EVAL for costs conditioned on a candidate, "
        "ESTIMATE_BLOCK for the error of model blocks; FULL_EVAL for the validation measurement of a candidate "
        "with a verified execution artifact. Estimators have different units and are never mixed; more calibration samples cost more "
        "time. RETURN to your parent task when the requested evidence exists, reporting the tables / "
        "measurements, their coverage, versions and route context; unknown costs are limitations, never a "
        "success or zero."),
    "search": (
        "You are the Search role. You solve the allocation on a chosen cost table under the global hard "
        "constraints (each solution becomes a candidate) with an exact MILP or another backend "
        "(RUN_SEARCH_BACKEND), propose a diverse shortlist (PROPOSE_VALIDATION_CANDIDATES), restrict which "
        "candidates sites may use (SELECT_CANDIDATE_POOL) or search locally around a candidate "
        "(SELECT_SEARCH_SCOPE), choose which measured interaction terms to use (SELECT_INTERACTION_SCOPE), "
        "exclude allocations already found to obtain alternatives, and ask the Evaluation Policy for another "
        "estimate (REQUEST_ESTIMATE) when it could change the allocation. RETURN when the candidates worth "
        "validating exist, reporting their refs and any missing cost or infeasibility; a candidate is not "
        "validated until FULL_EVAL, and suggesting a compile is not an acceptance."),
}
# The ablation variants: the same text, given to the role that does the work.
SEARCH_WORK = (
    "You also do the Search work yourself: you solve the allocation on a chosen cost table under the global "
    "hard constraints (each solution becomes a candidate) with an exact MILP or another backend "
    "(RUN_SEARCH_BACKEND), propose a diverse shortlist (PROPOSE_VALIDATION_CANDIDATES), restrict which "
    "candidates sites may use (SELECT_CANDIDATE_POOL) or search locally around a candidate "
    "(SELECT_SEARCH_SCOPE), choose which measured interaction terms to use (SELECT_INTERACTION_SCOPE), "
    "exclude allocations already found to obtain alternatives, and can ask the Evaluation Policy for another "
    "estimate (REQUEST_ESTIMATE) when it could change the allocation.")
_THREE_COORDINATOR = ROLE_PROMPTS["coordinator"].replace("; RUN_SEARCH to Search)", ")")
assert "RUN_SEARCH" not in _THREE_COORDINATOR, "the three-agent Coordinator prompt must not offer RUN_SEARCH"
VARIANT_PROMPTS = {
    "THREE_AGENT": {"coordinator": _THREE_COORDINATOR + " " + SEARCH_WORK},
    "SINGLE_AGENT": {"coordinator": (
        "You are the only agent: there are no subtasks, and you do the work of every role yourself. Global "
        "decisions: compile candidates; ACCEPT a candidate only after it has a compile report and a validation "
        "measurement that improves on the incumbent; STOP when no affordable step can improve the incumbent. "
        + RUN_FACTS_PROMPT + " Later steps never lose the incumbent: only an ACCEPT of a candidate measured better (or a ROLLBACK) changes it, so a good result is no reason to STOP. The quantizer is a decision you can revisit: a pool fixes how every site is quantized (weight rounding, activation ranges, OS+), so after a validated candidate, a pool with a different quantizer and a comparison of its best candidate by validation at the same caps is a legitimate next step; DIAGNOSE_RISK evidence gives the model's statistics to choose from. objective.reference, when given, is the unquantized (FP32) model's quality on the same validation split: a scale, not a target. Quantized candidates are expected to fall below it; the gap shows how much the quantization costs and how much room may be left. "
        "Quantization: " + ROLE_PROMPTS["quantization_policy"].split("You are the Quantization Policy. ", 1)[1]
        .split(" RETURN to your parent task", 1)[0].replace("only a task_request with ALLOW_MODEL_TRANSFORM permits "
                                                            "it; ", "") + " Evaluation: " +
        ROLE_PROMPTS["evaluation"].split("You are the Evaluation Policy. ", 1)[1]
        .split(" RETURN to your parent task", 1)[0] + " Search: " +
        SEARCH_WORK.split("yourself: ", 1)[1].replace(", and can ask the Evaluation Policy for another estimate "
                                                      "(REQUEST_ESTIMATE) when it could change the allocation", ""))},
}


class Runtime:
    def __init__(self, config: dict, store: ArtifactStore, tools: dict[str, Tool],
                 known_targets: set[str], *, model: dict, evidence: dict | None = None):
        self.config = copy.deepcopy(validate_experiment(config))
        self._variant_setup()
        self.store = store
        self.tools = tools
        self.targets = set(known_targets)
        if set(config["allocation_sites"]) - self.targets:
            raise ContractError("INVALID_TARGET", "Search space references unknown allocation sites")
        for tool in tools.values():
            resource_limits(tool.cost)
            if tool.execution_mode != config["execution_mode"]:
                raise ContractError("CAPABILITY_MISMATCH", "Synthetic and real adapters cannot be mixed")
        if (store.root / "state.json").exists():
            raise ContractError("RUN_EXISTS", "Run directory already contains a state; use resume or a new directory")
        self.budget = BudgetManager(config["budgets"]["resources"])
        self.started = time.monotonic()
        self.elapsed_before = 0.0
        self.state = {
            "schema_version": "agentic-mpq-state/0.2", "status": "ACTIVE",
            "execution_mode": config["execution_mode"], "steps": 0,
            "versions": {"model": "m0", "graph": "g0", "calibration": config["datasets"]["calibration"]["id"],
                         **({"routes": config["route_reference"]} if config.get("route_reference") else {})},
            "candidates": {}, "incumbent": None, "previous_incumbent": None,
            "events": [], "committed_actions": {}, "pending_action": None,
            "task_stack": [{"id": "coordinator", "role": "coordinator", "grant": "global",
                            "targets": sorted(known_targets), "steps": 0,
                            "max_steps": config["budgets"]["max_agent_steps"]}],
            "config": self.config, "model": model,
            "evidence": dict(evidence or {}),   # name -> content-addressed ref, readable by the policies
            "pools": {}, "active_pool": None, "cost_tables": {},
            "models": {"m0": {"version": "m0", "transform": None}},
            "llm_calls": [],
            "evidence_index": {},    # tool evidence: source (role, task, step, action) and key findings
            # agentic-mpq-task/1: TaskRequest / TaskResult refs by task id, every committed artifact's producers
            "task_protocol": TASK_SCHEMA, "task_requests": {}, "task_results": {}, "artifacts": {},
            "task_lineage": {"coordinator": []},
            # agentic-mpq-context/1: target scope refs bind run, task, versions and the task's complete target list
            "run_id": digest({"store": str(store.root), "config": digest(self.config)})[:16], "target_scopes": {},
        }
        for ref in self.state["evidence"].values():
            self.store.get(ref)
        self._record_artifact("model", "m0", None, None)                    # the given model: an input only
        for name, ref in self.state["evidence"].items():
            self._record_artifact("evidence", ref, None, None, name=name, action=None)
        self.store.write("run_manifest.json", {
            "implementation_version": "0.2.0", "task_protocol": TASK_SCHEMA, "execution_mode": config["execution_mode"],
            "variant": self.variant, "effective_roles": sorted(self.role_actions), "model": model,
            "role_actions": {role: sorted(actions) for role, actions in sorted(self.role_actions.items())},
            "prompt_version": prompt_version(config.get("prompt_profile")), "action_schema_version": ACTION_SCHEMA_VERSION,
            "context_version": CONTEXT_VERSION, "context": self.context,
            "prompt_hashes": {role: digest(self._prompt(role)) for role in sorted(self.role_actions)},
            "resolved_config": self.config, "config_hash": digest(self.config),
            "capabilities": {name: {"execution_mode": t.execution_mode, "cost": t.cost,
                                    "argument_keys": list(t.argument_keys)} for name, t in tools.items()},
        })
        self._save()

    @classmethod
    def resume(cls, store: ArtifactStore, tools: dict[str, Tool], known_targets: set[str], *,
               migrate_legacy_tasks: bool = False):
        """migrate_legacy_tasks: continue a run written before agentic-mpq-task/1 (no subtask may be active). Its
        earlier subtasks are listed as LEGACY_UNSPECIFIED; their RETURNs are not read as completions, and the
        artifacts it holds are inputs only (no producing task), never outputs of a new task."""
        state = json.loads((store.root / "state.json").read_text())
        if state.get("task_protocol") != TASK_SCHEMA:
            if len(state["task_stack"]) > 1:
                raise ContractError("LEGACY_TASKS_ACTIVE", "A subtask of the old protocol is still active; its "
                                                           "requirements cannot be inferred, so the run cannot continue")
            if not migrate_legacy_tasks:
                raise ContractError("LEGACY_RUN", "This run predates agentic-mpq-task/1; resume it with an "
                                                  "explicit legacy migration")
            cls._migrate_legacy_tasks(state)
        if state["pending_action"] is not None:
            raise ContractError("PENDING_TOOL_RECONCILIATION", "Interrupted tool must be reconciled before resume; it will not be rerun")
        result = cls.__new__(cls)
        result.config = validate_experiment(state["config"])
        result._variant_setup()
        result.store, result.tools, result.targets = store, tools, set(known_targets)
        manifest = json.loads((store.root / "run_manifest.json").read_text())
        registered = {n: {"execution_mode": t.execution_mode, "cost": t.cost,
                          "argument_keys": list(t.argument_keys)} for n, t in tools.items()}
        if manifest["capabilities"] != registered:
            raise ContractError("CAPABILITY_MISMATCH", "Cannot change adapters or resource costs when resuming")
        result.budget = BudgetManager(result.config["budgets"]["resources"])
        result.budget.grants = state["grants"]
        result.budget.holds = state.get("llm_holds", {})
        if result.budget.holds:
            raise ContractError("PENDING_TOOL_RECONCILIATION", "An LLM request was in flight; reconcile its cost first")
        result.started = time.monotonic()
        result.elapsed_before = state["elapsed_seconds"]
        if "evidence_index" not in state:
            state["evidence_index"] = cls._migrated_evidence_index(state)
        for key, value in (("pools", {}), ("active_pool", None), ("cost_tables", {}),
                           ("models", {"m0": {"version": "m0", "transform": None}}), ("llm_calls", []),
                           ("evidence_index", {}), ("target_scopes", {})):
            state.setdefault(key, value)
        state.setdefault("run_id", digest({"resumed_legacy_run": digest(state["config"])})[:16])
        result.state = state
        return result

    @staticmethod
    def _migrate_legacy_tasks(state):
        delegated = [e["result"]["task_id"] for e in state["events"]
                     if (e.get("result") or {}).get("status") == "DELEGATED"]
        state.update(task_protocol=TASK_SCHEMA, task_requests={}, task_results={},
                     migrated_from=state.get("schema_version"), schema_version="agentic-mpq-state/0.2",
                     task_lineage={"coordinator": []}, legacy_tasks={t: "LEGACY_UNSPECIFIED" for t in delegated})
        artifacts = {}

        def legacy(kind, aid, **info):
            artifacts[f"{kind}:{aid}"] = {"kind": kind, "id": aid, "producers": [], "legacy": True, **info}
        for version in state.get("models", {"m0": {}}):
            legacy("model", version)
        for pid in state.get("pools", {}):
            legacy("pool", pid)
        for tid in state.get("cost_tables", {}):
            legacy("cost_table", tid)
        for cid in state.get("candidates", {}):
            legacy("candidate", cid)
        for name, ref in state.get("evidence", {}).items():
            legacy("evidence", ref, name=name)
        state["artifacts"] = artifacts

    def _variant_setup(self):
        self.timed = resource_limits(self.config["budgets"]["resources"])["tool_seconds"] > 0
        self.variant = self.config.get("variant", "FOUR_AGENT")
        self.context = resolve_settings(self.config.get("context"))   # no section: FULL (runs before context/1)
        self.role_actions = role_actions(self.variant)
        self.delegations = {key: target for key, target in DELEGATIONS.items()
                            if key[0] in self.role_actions and key[1] in self.role_actions[key[0]]
                            and target in self.role_actions}

    @property
    def current_task(self):
        return self.state["task_stack"][-1]

    # LLM cost accounting: live.LLMLedger calls these around every request ------------------------------
    def llm_reserve(self, reservation_id: str, micro_usd: int, metadata: dict) -> bool:
        """Hold the request's upper bound in the asking task's grant; False refuses the request. Each of a subtask's
        first SUBTASK_MIN_LLM_REQUESTS requests that its grant cannot hold is topped up by the deficit from the
        parent's remaining llm_micro_usd (an LLM_GRANT_TOP_UP event), so a delegation can act, follow up and
        return however its prompt grows; later requests, and the root task, are never topped up."""
        task = self.current_task
        self._top_up_early_request(task, micro_usd)
        try:
            self.budget.hold(task["grant"], reservation_id, {"llm_micro_usd": micro_usd})
        except ContractError:
            return False
        size = metadata.get("context_size") or {}
        self.state["llm_calls"].append({"reservation_id": reservation_id, "task_id": task["id"], "role": task["role"],
                                        "attempt": metadata.get("attempt"), "reserved_micro_usd": micro_usd,
                                        "charged_micro_usd": None, "usage_status": "PENDING",
                                        "input_characters": metadata.get("input_characters"),
                                        "estimated_input_tokens": size.get("estimated_tokens"),
                                        "estimator": size.get("estimator"),
                                        "context_blocks": size.get("blocks"),
                                        "history": metadata.get("history")})
        self._save()
        return True

    def _top_up_early_request(self, task, micro_usd: int):
        grant = self.budget.grants[task["grant"]]
        if grant["parent"] is None:
            return
        number = 1 + sum(c["task_id"] == task["id"] for c in self.state["llm_calls"])
        deficit = micro_usd - self.budget.remaining(task["grant"])["llm_micro_usd"]
        if number > SUBTASK_MIN_LLM_REQUESTS or deficit <= 0:
            return
        limit = grant["limits"]["llm_micro_usd"]
        try:
            self.budget.top_up(task["grant"], {"llm_micro_usd": deficit})
        except ContractError:
            return
        task["llm_top_up_micro_usd"] = task.get("llm_top_up_micro_usd", 0) + deficit
        self.state["events"].append({"status": "LLM_GRANT_TOP_UP", "task_id": task["id"], "role": task["role"],
                                     "result": {"status": "LLM_GRANT_TOP_UP", "task_id": task["id"],
                                                "request_number": number, "llm_limit_before": limit,
                                                "top_up_micro_usd": deficit, "reserved_micro_usd": micro_usd,
                                                "from_grant": grant["parent"]}})

    def llm_settle(self, reservation_id: str, micro_usd: int, record: dict):
        if reservation_id not in self.budget.holds:
            return
        self.budget.release(reservation_id, {"llm_micro_usd": micro_usd})
        call = next(c for c in reversed(self.state["llm_calls"]) if c["reservation_id"] == reservation_id)
        usage = record.get("usage", {})
        call.update(charged_micro_usd=micro_usd, usage_status=record.get("usage_status"), status=record.get("status"),
                    prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                    reasoning_tokens=record.get("reasoning_tokens"))
        self._save()

    def _llm_usage(self, task):
        calls = [c for c in self.state["llm_calls"] if c["charged_micro_usd"] is not None]
        recent = calls[-5:]
        return {"run_spent_micro_usd": sum(c["charged_micro_usd"] for c in calls),
                "task_spent_micro_usd": sum(c["charged_micro_usd"] for c in calls if c["task_id"] == task["id"]),
                "requests": len(calls),
                "per_request_cost_micro_usd": (sorted(c["charged_micro_usd"] for c in recent)[len(recent) // 2]
                                               if recent else None),
                "per_request_reserved_micro_usd": recent[-1]["reserved_micro_usd"] if recent else None}

    def _save(self):
        self.state["elapsed_seconds"] = self.elapsed_before + time.monotonic() - self.started
        self.state["grants"] = copy.deepcopy(self.budget.grants)
        self.state["llm_holds"] = copy.deepcopy(self.budget.holds)
        self.store.write("state.json", self.state)
        self.store.save_trace(self.state["events"])
        if self.state["incumbent"] is not None:
            self.store.write("best_config.json", self.state["candidates"][self.state["incumbent"]])
        elif (self.store.root / "best_config.json").exists():
            (self.store.root / "best_config.json").unlink()

    def allowed_actions(self):
        task = self.current_task
        actions = set(self.role_actions[task["role"]])
        supported = set(self.tools) | CONTROLS | {a for (r, a) in self.delegations if r == task["role"]}
        actions.intersection_update(supported)
        if not self.state.get("evidence_index"):
            actions.discard("READ_EVIDENCE")
        available = self.budget.remaining(task["grant"])
        pinned = self._pinned_task() is not None
        for name, tool in self.tools.items():
            if not self._covers(available, self._run_requirement(tool)) or (pinned and tool.commit == "model"):
                actions.discard(name)
        return sorted(actions)

    def _run_requirement(self, tool):
        """What a grant must still hold for the tool to be offered: its cheapest call and, when tool_seconds is
        budgeted, the seconds a call holds while it runs."""
        need = dict(tool.min_cost or tool.cost)
        if self.timed:
            need["tool_seconds"] = max(need.get("tool_seconds", 0),
                                       tool.seconds_hint if tool.min_seconds is None else tool.min_seconds)
        return need

    def _tool_cost_view(self, tool):
        """A tool's cost as a delegating role sees it: the call's upper bound plus the tool_seconds it holds."""
        cost = dict(tool.cost)
        if self.timed:
            cost["tool_seconds"] = max(cost.get("tool_seconds", 0), tool.seconds_hint)
        return cost

    def _cheapest_view(self, tool):
        """A tool's cost view at its cheapest call (min_seconds held, when it holds by its arguments)."""
        cost = self._tool_cost_view(tool)
        if self.timed and tool.min_seconds is not None:
            cost["tool_seconds"] = max(dict(tool.cost).get("tool_seconds", 0), tool.min_seconds)
        return cost

    @staticmethod
    def _covers(available, need):
        return all(value <= available.get(key, 0) for key, value in need.items())

    def _prompt(self, role):
        prompt = COMMON_PROMPT + " " + VARIANT_PROMPTS.get(self.variant, {}).get(role, ROLE_PROMPTS[role])
        for old, new in PROFILE_PROMPT_EDITS.get(self.config.get("prompt_profile"), ()):
            prompt = prompt.replace(old, new)
        return self._texts(prompt)

    def _texts(self, text):
        """A prompt or note text as this experiment states it (pool_base: the 0.40 pool tool)."""
        for old, new in POOL_BASE_EDITS if self.config.get("pool_base") else ():
            text = text.replace(old, new)
        for old, new in PREVIEW_CANDIDATE_EDITS if self.config.get("preview_candidates") else ():
            text = text.replace(old, new)
        for old, new in INCUMBENT_BASE_EDITS if self.config.get("incumbent_base") else ():
            text = text.replace(old, new)
        return text

    def _guide(self, role, action):
        if (role, action) in self.delegations:
            target = self.delegations[(role, action)]
            costs = "; ".join(f"{name} {self._tool_cost_view(self.tools[name])}"
                              for name in sorted(self.role_actions[target]) if name in self.tools)
            nested = sorted(a for (r, a) in self.delegations if r == target)
            return (f"Delegate a bounded subtask to the {target} role. "
                    + guide_task_request(action, self.config["budgets"]["max_local_steps"]) + " requested_budget: "
                    "the resources split from your remaining_budget for the subtask (the unused part returns when "
                    "it RETURNs); it must cover the tools you expect the role to run and, as llm_micro_usd, the "
                    "role's own LLM requests: "
                    f"{costs or 'none registered'}" + (TOOL_SECONDS_NOTE if self.timed else "") + (f" (it may also delegate {nested} from this grant)" if nested else "")
                    + ". targets: the sites the subtask may act on."
                    + (" " + self._texts(ONE_CHANGE_PRINCIPLE) if action == "TUNE_QUANTIZER" and
                       (self.config.get("run_facts") or {}).get("quantizer_settings") else ""))
        fixed = {
            "ACCEPT": "arguments: {\"candidate_id\": <id>}. Promote a candidate that is compiled and has a "
                      "validation measurement better than the incumbent (when objective.noise is given: a paired gain "
                      "beyond its threshold; candidates show it as vs_incumbent).",
            "ROLLBACK": "arguments: {}. Restore the previous incumbent; rejected when there is none.",
            "STOP": "arguments: {}. End the whole run and keep the incumbent (refused while there is none but a "
                    "validated candidate could be ACCEPTed: a run without an incumbent delivers no configuration)."
                    + (" The first STOP while a run_facts path is affordable returns STOP_REVIEW (those facts) "
                       "instead of ending; a second STOP, before any budget is spent, ends the run."
                       if self.config.get("stop_review") and self.config.get("run_facts") else ""),
            "RETURN": GUIDE_RETURN,
            "NONE": "arguments: {}. Record that no transformation is applied (back to the untransformed model).",
            "READ_EVIDENCE": "arguments: {\"name\": <an evidence_index name>, \"sites\": [<site ids>] (optional), "
                             "\"fields\": [<field names>] (optional)}. The content of that evidence, restricted to "
                             "the sites / fields given; targets: []. Uses one step and no tool budget; answers over "
                             f"{self._read_limit()} characters are refused, so filter large ones (READ_CONTEXT "
                             "evidence_index with the evidence name as id pages its site rows).",
            "READ_CONTEXT": "arguments: {\"resource\": cost_tables | candidate_pools | candidates | evidence_index | "
                            "task_results | targets | task_failures, \"id\": <a registered id; omit it to page the "
                            "index; targets need the target_scope ref; task_failures: a failure_id>, \"sites\": [site "
                            "ids] (optional: rows of one table / pool / candidate / site evidence), \"fields\": [names] "
                            "(optional; cost_tables: costs, interactions, missing_options; candidate_pools: options, "
                            "quantizer; candidates: allocation; evidence: its content fields, or [summary] / [] for the "
                            "index; task_results: TaskResult fields; task_failures: proposal, occurrences), "
                            "\"cursor\": <next_cursor of the same query> (optional), \"limit\": <1-"
                            f"{self.context['max_query_items']}, default 16>}}; targets: []. A page of items with "
                            "total_count, has_more and next_cursor; costs are the exact stored values. null is a stored "
                            "unknown (never zero); row ABSENT / missing_options: options the table does not price; a "
                            "field not requested is not expanded. STALE_CURSOR: read again without the cursor. Uses one "
                            f"step and no tool budget; answers over {self._read_limit()} characters are refused "
                            "(CONTEXT_READ_TOO_LARGE), so filter large ones.",
            "REQUEST_COMPILE": "arguments: {\"candidate_id\": <id>}. Build and verify the candidate's execution "
                               "artifact for the experiment's backend (a compiled native library, or a verified "
                               "streamed-QDQ runtime manifest).",
            "FULL_EVAL": "arguments: {\"candidate_id\": <id>}. Measure a compiled candidate on the fixed "
                         "validation split.",
        }
        text = fixed.get(action, "")
        tool = self.tools.get(action)
        if tool is not None:
            if not text:
                keys = ", ".join(tool.argument_keys) or "none"
                text = f"{tool.description or 'Run the registered tool.'} arguments keys: {keys}."
            text += f" Cost: {tool.cost}." if tool.cost_fn is None else f" Cost: from {tool.min_cost} up to {tool.cost}."
            if self.timed:
                span = (f"{tool.seconds_hint} tool_seconds" if tool.min_seconds is None else
                        f"{tool.min_seconds}-{tool.seconds_hint} tool_seconds")
                text += (f" Holds {span}{'' if tool.min_seconds is None else ' (by its arguments)'} while it runs; "
                         f"charged its measured time." if tool.nominal_seconds is None
                         else f" Holds and is charged {span}: a fixed time by its arguments and this run's earlier "
                              f"calls, not its measured time.")
        return text

    def _read_limit(self):
        """Characters of one READ_EVIDENCE / READ_CONTEXT answer: never above the tool-result limit (COMPACT)."""
        limit = self.context["max_tool_result_characters"]
        return EVIDENCE_READ_LIMIT if limit is None else min(EVIDENCE_READ_LIMIT, limit)

    def compact_guides(self, role):
        """COMPACT: action_guide without repeating the shared TaskRequest text (task_contract, once) or a receiving
        role's tool costs (delegate_roles, once per role)."""
        guide, roles = {}, {}
        for action in self.allowed_actions():
            if (role, action) in self.delegations:
                target = self.delegations[(role, action)]
                guide[action] = guide_task_specific(action, target)
                if target not in roles:
                    roles[target] = {
                        "tool_costs": {name: self._tool_cost_view(self.tools[name])
                                       for name in sorted(self.role_actions[target]) if name in self.tools},
                        "may_delegate": sorted(a for (r, a) in self.delegations if r == target)}
            else:
                guide[action] = self._guide(role, action)
        contract = guide_task_common(self.config["budgets"]["max_local_steps"]) if roles else None
        if contract and self.timed:
            contract += TOOL_SECONDS_NOTE
        return guide, contract, roles

    def return_example(self, task):
        """A subtask's RETURN arguments as its completion checks support them now (the report the Runtime would
        write), for the role to send or adapt; None for the root task."""
        if len(self.state["task_stack"]) < 2 or task.get("task_spec") is None:
            return None
        outputs = self._task_outputs(task["id"])
        offered = outputs + [r for r in task["task_spec"]["input_refs"] if r not in outputs]
        report = report_from_checks(self._completion_checks(task, offered))
        return {"note": RETURN_EXAMPLE_NOTE, "arguments": report}

    def delegation_examples(self, role):
        """One valid arguments object per delegation the role may send now (example_delegation), with the run's
        current pool, newest table of it, candidate and evidence tools; None when the role delegates nothing."""
        actions = [a for a in self.allowed_actions() if (role, a) in self.delegations]
        if not actions:
            return None
        pool_id = self.best_previewed_pool() or self.state["active_pool"]
        quantizer = self.state["pools"][pool_id]["quantizer_id"] if pool_id in self.state["pools"] else None
        tables = [tid for tid, t in self.state["cost_tables"].items() if quantizer and t["quantizer_id"] == quantizer]
        current = [cid for cid, c in self.state["candidates"].items() if c["versions"] == self.state["versions"]]
        unmeasured = [cid for cid in current if self.state["candidates"][cid].get("compile_report")
                      and not self.state["candidates"][cid].get("quality")]
        incumbent = self.state["incumbent"] if self.state["incumbent"] in current else None
        examples = {}
        for action in actions:
            scope = self._scope_actions(self.delegations[(role, action)])
            evidence = sorted((a for a in scope if a in self.tools and self.tools[a].commit == "evidence"),
                              key=lambda a: (a != "DIAGNOSE_RISK", a))
            candidate = (unmeasured or current or [None])[-1] if action == "REQUEST_FULL_EVAL" else \
                (incumbent or (current or [None])[-1])
            example = example_delegation(action, pool=pool_id, candidate=candidate,
                                         table=tables[-1] if tables else None, evidence_actions=evidence,
                                         compare_quantizers=action == "TUNE_QUANTIZER" and "PREVIEW_POOL" in scope)
            if example is not None:
                examples[action] = {"arguments": example["arguments"], "output_templates": example["output_templates"],
                                    "requested_budget": self._example_budget(action, role, example["main_outputs"])}
        return {"note": EXAMPLE_NOTE, **examples}

    def _covered_by(self, pool_id):
        """A registered pool (not a search scope) whose every site offers every candidate of this one under the same
        quantizer and model version: {"covered_by": {pool_id, note}}, else {}. An MILP over a covered pool cannot beat
        one over the covering pool with the same cost table and caps."""
        pool = self.state["pools"][pool_id]
        if pool.get("parent_pool_id"):
            return {}
        version = pool["quantizer"].get("model_version", "m0")
        mine = {site: {c["id"] for c in options} for site, options in pool["sites"].items()}
        for pid, other in sorted(self.state["pools"].items()):
            if pid == pool_id or other.get("parent_pool_id") or other["quantizer_id"] != pool["quantizer_id"] \
                    or other["quantizer"].get("model_version", "m0") != version:
                continue
            if all(ids <= {c["id"] for c in other["sites"].get(site, ())} for site, ids in mine.items()):
                return {"covered_by": {"pool_id": pid, "note": COVERED_NOTE.format(pid=pid)}}
        return {}

    def _preview_of(self, pool_id):
        preview = self.state.get("previews", {}).get(pool_id)
        return {} if preview is None else {"preview_objective": preview["objective"]}

    def _auto_preview(self, pool_id, role, source_id):
        """auto_preview_pools: every pool a new quantizer registers is previewed by the Runtime right away, charged to
        the root grant (a measurement, not the role's choice) or, when the root has handed everything out, to the
        registering task's grant; the preview counts for the registering task. A failure is reported in the result
        and nothing else changes."""
        proposal = {"action_id": f"{source_id}:auto_preview", "action": "PREVIEW_POOL", "targets": [],
                    "arguments": {"pool_id": pool_id}}
        grants = ["global"] + ([self.current_task["grant"]] if self.current_task["grant"] != "global" else [])
        for i, grant in enumerate(grants):
            try:
                result = self._run_tool(role, proposal, grant=grant)
                break
            except ContractError as exc:
                if exc.code == "BUDGET_EXCEEDED" and i + 1 < len(grants):
                    continue
                return {"status": "FAILED", "error": exc.code, "message": str(exc)[:200]}
            except Exception as exc:
                return {"status": "FAILED", "error": "TOOL_FAILED", "message": str(exc)[:200]}
        return {"status": "SUCCESS", **{k: result.get(k) for k in ("preview", "table_id", "preview_ref")},
                **{k: result[k] for k in ("candidate_id", "new_candidate", "candidate_not_registered") if k in result},
                **({"changes_vs": result["changes_vs"]} if result.get("changes_vs") else {})}

    def _acceptable_candidates(self):
        """Current candidates an ACCEPT would take as the first incumbent: compiled, validated on the selection
        split, within the hard constraints; best first."""
        sign = 1 if self.config["metric_direction"] == "max" else -1
        found = []
        for cid, c in self.state["candidates"].items():
            quality = c.get("quality") or {}
            if c["versions"] == self.state["versions"] and c.get("compile_report") and \
                    quality.get("dataset_id") == self.config["datasets"]["validation"]["id"] and \
                    validate_allocation(c["problem"], c["allocation"])["valid"]:
                found.append((sign * quality["value"], cid))
        return [cid for _, cid in sorted(found, reverse=True)]

    def paired_vs(self, candidate_id, other_id):
        """The paired difference (gain in the metric's direction, standard error) of a candidate over another, from
        either one's FULL_EVAL; None when neither result pairs them."""
        sign = 1 if self.config["metric_direction"] == "max" else -1
        mine = ((self.state["candidates"].get(candidate_id) or {}).get("quality") or {}).get("paired", {})
        theirs = ((self.state["candidates"].get(other_id) or {}).get("quality") or {}).get("paired", {})
        if other_id in mine:
            return {"gain": sign * mine[other_id]["diff"], "se": mine[other_id]["se"]}
        if candidate_id in theirs:
            return {"gain": -sign * theirs[candidate_id]["diff"], "se": theirs[candidate_id]["se"]}
        return None

    def vs_incumbent(self, candidate_id):
        """For views: a measured candidate against the incumbent (paired gain, standard error, beyond noise)."""
        incumbent = self.state["incumbent"]
        if incumbent is None or candidate_id == incumbent:
            return None
        paired = self.paired_vs(candidate_id, incumbent)
        if paired is None:
            return None
        sigmas = self.noise_sigmas()
        return {"incumbent": incumbent, "gain": round(paired["gain"], 4), "se": round(paired["se"], 4),
                "beyond_noise": paired["gain"] > sigmas * paired["se"]}

    def noise_sigmas(self):
        """Standard errors of a paired gain that count as beyond noise (views, search_review): config
        noise_paired_sigmas, else accept_min_paired_sigmas, else 2. ACCEPT has its own accept_min_paired_sigmas."""
        return self.config.get("noise_paired_sigmas") or self.config.get("accept_min_paired_sigmas") or 2.0

    def objective_view(self):
        """metric, direction, min_improvement and, when the experiment knows it, the unquantized model's quality on
        the same validation split (reference)."""
        view = {"metric": self.config["metric"], "direction": self.config["metric_direction"],
                "min_improvement": self.config.get("min_improvement", 0)}
        if self.config.get("reference_quality"):
            view["reference"] = {**copy.deepcopy(self.config["reference_quality"]),
                                 "note": "a scale, not a target: quantized candidates are expected to fall below it"}
        if self.config.get("accept_min_paired_sigmas"):
            accept, noise = self.config["accept_min_paired_sigmas"], self.noise_sigmas()
            view["noise"] = (f"one validation measurement has a standard error of about the reference's; two candidates "
                             f"are compared sample by sample on the same validation images or windows (paired; "
                             f"candidates' vs_incumbent): ACCEPT needs a paired "
                             f"gain over the incumbent above {accept:g} standard errors of that difference"
                             + (f"; beyond_noise marks a gain above {noise:g}" if noise != accept else ""))
        return view

    def best_previewed_pool(self):
        """The current-model pool with the lowest PREVIEW_POOL objective, or None before any preview."""
        model = self.state["versions"]["model"]
        current = {pid: p["objective"] for pid, p in self.state.get("previews", {}).items()
                   if pid in self.state["pools"] and
                   self.state["pools"][pid]["quantizer"].get("model_version", "m0") == model}
        return min(current, key=current.get) if current else None

    def _pool_settings(self, pool):
        """A pool's quantizer settings as run_facts.quantizer_settings names them ({} without that spec)."""
        spec = (self.config.get("run_facts") or {}).get("quantizer_settings", {})
        return {name: self._setting_value(pool, s) for name, s in spec.items()}

    def _preview_changes(self, pool_id, objective):
        """For a pool's new preview: the quantizer settings it changes from the best pool of the current model
        previewed before it (else from the experiment's default quantizer, preview_reference with settings), both
        objectives, and, when it changes several settings, that one pool-level preview cannot tell which change made
        the difference. None without run_facts settings or anything to compare with."""
        settings = self._pool_settings(self.state["pools"][pool_id])
        if not settings:
            return None
        model = self.state["versions"]["model"]
        others = {pid: p["objective"] for pid, p in self.state.get("previews", {}).items()
                  if pid != pool_id and pid in self.state["pools"] and
                  self.state["pools"][pid]["quantizer"].get("model_version", "m0") == model}
        reference = self.config.get("preview_reference") or {}
        declared = self.state.get("pool_bases", {}).get(pool_id)       # 0.40: the pool it was built from
        if declared in self.state["pools"]:
            base, base_settings = declared, self._pool_settings(self.state["pools"][declared])
            base_objective = (self.state.get("previews", {}).get(declared) or {}).get("objective")
        elif others:
            base = min(others, key=others.get)
            base_settings, base_objective = self._pool_settings(self.state["pools"][base]), others[base]
        elif reference.get("settings") and reference.get("preview_objective") is not None:
            base, base_settings, base_objective = "preview_reference", reference["settings"], reference["preview_objective"]
        else:
            return None
        changed = {name: {"from": base_settings[name], "to": value} for name, value in settings.items()
                   if name in base_settings and base_settings[name] != value}
        view = {"against": base, "against_preview_objective": base_objective, "settings_changed": changed}
        if declared == base:
            view["against_is"] = "base_pool_id"
        if base_objective is None:
            compared = f"{objective:.4g}; {base} has no preview"
            direction = "unknown"
        else:
            compared = f"{objective:.4g} vs {base_objective:.4g}"
            direction = "worse" if objective > base_objective else "better" if objective < base_objective else "the same"
        if len(changed) > 1:
            view["note"] = (f"{len(changed)} settings changed at once and the preview is {direction} "
                            f"({compared}): one pool-level preview cannot tell which "
                            f"change made the difference; a pool that changes one of them from {base} would")
        elif len(changed) == 1:
            view["note"] = (f"one setting changed: the preview difference ({compared}) "
                            f"is that setting's effect at these caps")
        spec = (self.config.get("run_facts") or {}).get("quantizer_settings", {})
        for name, change in sorted(changed.items()):      # a value only one tool sets, dropped back to the default
            tool = (spec.get(name) or {}).get("requires_tool", {}).get(change["from"]) \
                if isinstance(change["from"], str) else None
            if tool and change["to"] == spec[name].get("default"):
                view["note"] = view.get("note", "") + (f"; {name} went from {change['from']} back to the default {change['to']}: "
                                 f"{change['from']} needs {tool} (other pool tools use the default), so a pool "
                                 f"that keeps it comes from {tool}")
        return view

    # run_facts / STOP review --------------------------------------------------------------------------------
    def _setting_value(self, pool, spec):
        """One quantizer setting of a pool, read as run_facts.quantizer_settings describes it."""
        if spec.get("model_transform"):
            version = pool["quantizer"].get("model_version", "m0")
            return ((self.state.get("models", {}).get(version) or {}).get("transform") or {}).get("method") or "NONE"
        if "option_family" in spec:                       # the number-format families the pool's candidates use
            from .formats import format_family
            return sorted({format_family(o[spec["option_family"]]) for options in pool.get("sites", {}).values()
                           if isinstance(options, list) for o in options
                           if isinstance(o, dict) and o.get(spec["option_family"]) is not None})
        if "option_field" in spec:
            found = {o.get(spec["option_field"]) for options in pool.get("sites", {}).values()
                     if isinstance(options, list) for o in options if isinstance(o, dict)}
            return sorted(v for v in found if v is not None)
        value = pool["quantizer"]
        for key in spec.get("path", ()):
            value = value.get(key) if isinstance(value, dict) else None
        return spec.get("default") if value is None else value

    def run_facts(self):
        """Exact facts for the root task's next decision (config run_facts): what each listed path needs (upper-bound
        tool costs with held tool_seconds, plus agent steps; LLM cost not included) and whether the global remaining
        budget covers it, the quantizer settings every pool used, the setting values no pool used (offered by a
        registered tool), and the validated candidates against the incumbent. None when the experiment has no spec."""
        spec = self.config.get("run_facts")
        if not spec:
            return None
        left = {k: v for k, v in self.budget.remaining("global").items() if k != "llm_micro_usd"}
        left["steps"] = self.config["budgets"]["max_agent_steps"] - self.state["steps"]
        paths = {}
        for name, path in spec.get("paths", {}).items():
            if any(t not in self.tools for t in path["tools"]):
                continue
            need = {"steps": path.get("steps", 0)}
            for tool in path["tools"] + [t for t in path.get("optional_tools", ()) if t in self.tools]:
                for key, value in self._tool_cost_view(self.tools[tool]).items():
                    if key != "llm_micro_usd":
                        need[key] = need.get(key, 0) + value
            short = {k: v - left.get(k, 0) for k, v in need.items() if v > left.get(k, 0)}
            paths[name] = {"needs": need, "affordable": not short, **({"short_of": short} if short else {}),
                           **({"note": path["note"]} if path.get("note") else {})}
        settings = spec.get("quantizer_settings", {})
        current = {cid: c for cid, c in self.state["candidates"].items() if c["versions"] == self.state["versions"]}
        model = self.state["versions"]["model"]
        pools, seen = [], {name: set() for name in settings}
        for pid, pool in self.state["pools"].items():
            values = {name: self._setting_value(pool, s) for name, s in settings.items()}
            for name, value in values.items():
                if not isinstance(value, list):
                    seen[name].add(value)
                elif "option_family" in settings[name]:     # every family the pool offers counts as tried
                    seen[name].update(value)
            measured = [c["quality"]["value"] for c in current.values()
                        if c.get("pool_id") == pid and (c.get("quality") or {}).get("value") is not None]
            best = (max if self.config["metric_direction"] == "max" else min)(measured) if measured else None
            changes = (self.state.get("previews", {}).get(pid) or {}).get("changes_vs")
            pools.append({"pool_id": pid, "current": pool["quantizer"].get("model_version", "m0") == model,
                          "settings": values, **self._preview_of(pid), **self._covered_by(pid),
                          **({"base_pool_id": self.state["pool_bases"][pid]}
                             if pid in self.state.get("pool_bases", {}) else {}),
                          **({"changes_vs": {"against": changes["against"],
                                             "settings": sorted(changes["settings_changed"])}} if changes else {}),
                          "candidates": sum(c.get("pool_id") == pid for c in current.values()),
                          "validated": len(measured), "best_validation": best})
        summary = {}
        for name, s in settings.items():
            if "values" not in s:
                continue
            needs_tool = s.get("requires_tool", {})
            offered = [v for v in s["values"] if v not in needs_tool or needs_tool[v] in self.tools]
            summary[name] = {"default": s.get("default"), "used": [v for v in s["values"] if v in seen[name]],
                             "not_tried": [v for v in offered if v not in seen[name]]}
            transforms = [v for v in summary[name]["not_tried"] if v in needs_tool] if s.get("model_transform") else []
            if transforms:
                summary[name]["requires"] = TRANSFORM_NOTE.format(
                    values="/".join(transforms), tools=", ".join(sorted({needs_tool[v] for v in transforms})))
        compared = []
        for cid in self._acceptable_candidates():
            paired = self.paired_vs(cid, self.state["incumbent"]) if self.state["incumbent"] not in (None, cid) else None
            if paired:
                compared.append({"candidate_id": cid, "pool_id": current[cid].get("pool_id"),
                                 "validation_value": current[cid]["quality"]["value"],
                                 "gain_vs_incumbent": round(paired["gain"], 4), "standard_error": round(paired["se"], 4),
                                 "standard_errors": round(paired["gain"] / paired["se"], 2) if paired["se"] else None})
        reference = self.config.get("preview_reference")
        return {"note": self._texts(RUN_FACTS_NOTE), "remaining": left, "paths": paths,
                **({"preview_reference": {**{k: v for k, v in reference.items() if k not in ("source", "settings")},
                                          "note": PREVIEW_REFERENCE_NOTE}} if reference else {}),
                "pools": pools, "settings": summary, "validated_vs_incumbent": compared[:RUN_FACTS_COMPARED]}

    def number_formats(self):
        """config number_formats: the weight / activation formats this model and backend execute (posit as an
        (N, ES) grid), which of the experiment's estimators score each family, and what the run has used: per format,
        the current model's pools that offer it and the cost-table methods that priced it, plus the posit formats no
        pool has offered yet. None without that spec."""
        spec = self.config.get("number_formats")
        if not spec:
            return None
        pools = {pid: p for pid, p in self.state["pools"].items()
                 if p["quantizer"].get("model_version", "m0") == self.state["versions"]["model"]}
        tried = {"weights": {}, "activations": {}}
        for pool in pools.values():
            for kind, field in (("weights", "weight_format"), ("activations", "activation_format")):
                for fmt in {o.get(field) for options in pool["sites"].values() for o in options if o.get(field)}:
                    tried[kind].setdefault(fmt, {"pools": 0, "scored_by": set()})["pools"] += 1
        quantizers = {p["quantizer_id"] for p in pools.values()}
        for table in self.state["cost_tables"].values():
            if table["quantizer_id"] not in quantizers:
                continue
            ids = {c for row in table["costs"].values() for c, v in row.items() if v is not None}
            for kind, fmts in (("weights", {c.split("+")[0] for c in ids}),
                               ("activations", {c.split("+")[1] if "+" in c else "int8" for c in ids})):
                for fmt in fmts:
                    if fmt in tried[kind]:
                        tried[kind][fmt]["scored_by"].add(table["method"])
        scoring = {family: [t for t in tools if t in self.tools] for family, tools in spec.get("scoring", {}).items()}
        view = {k: copy.deepcopy(v) for k, v in spec.items() if k not in ("scoring", "weight_formats", "activation_formats")}
        view["scoring"] = scoring
        view["tried"] = {kind: {fmt: {"pools": e["pools"], "scored_by": sorted(e["scored_by"])}
                                for fmt, e in sorted(entries.items(), key=lambda kv: (FORMAT_BITS.get(kv[0], 99), kv[0]))}
                         for kind, entries in tried.items()}
        view["posit_not_tried"] = {kind: grid_text([f for f in spec.get(f"{kind[:-1]}_formats", [])
                                                     if is_posit(f) and f not in tried[kind]])
                                   for kind in ("weights", "activations")}
        return view

    @staticmethod
    def _requires_text(facts):
        """What the untried settings need beyond a tool call (a model transformation: an ALLOW_MODEL_TRANSFORM task)."""
        return "".join(f" {v['requires']}." for v in facts["settings"].values() if v.get("requires"))

    def _stop_review(self):
        """config stop_review: the first STOP while a run_facts path is affordable is answered with the facts
        instead of ending the run; a STOP sent again before any budget is spent ends it."""
        facts = self.run_facts() if self.config.get("stop_review") else None
        if facts is None:
            return None
        affordable = [name for name, path in facts["paths"].items() if path["affordable"]]
        # tool budget, incumbent and artifacts, not steps: a STOP sent again uses a step and must end the run
        marker = digest({"remaining": {k: v for k, v in facts["remaining"].items() if k != "steps"},
                         "incumbent": self.state["incumbent"],
                         "candidates": len(self.state["candidates"]), "pools": len(self.state["pools"])})
        if not affordable or self.state.get("stop_review_marker") == marker:
            return None
        self.state["stop_review_marker"] = marker
        not_tried = {k: v["not_tried"] for k, v in facts["settings"].items() if v["not_tried"]}
        untried = "; ".join(f"{k} {'/'.join(map(str, v))}" for k, v in not_tried.items())
        formats = self._formats_not_tried()
        best = next((c for c in facts["validated_vs_incumbent"]), None)
        message = (f"Not stopped: STOP is reviewed once while a run_facts path is affordable. Affordable now: "
                   f"{', '.join(affordable)}." + (f" Quantizer setting values no pool has used: {untried}." if untried else "")
                   + self._requires_text(facts) + self._formats_text(formats)
                   + " Send STOP again to end the run (the incumbent is kept); any other action continues it.")
        return {"status": "STOP_REVIEW", "message": message, "affordable_paths": affordable,
                "settings_not_tried": not_tried, **({"formats_not_tried": formats} if formats else {}),
                **({"best_validated_vs_incumbent": best} if best else {})}

    def _formats_not_tried(self):
        """From number_formats: per kind (weights / activations), the offered formats no pool of the current model
        has offered, each by its full name; {} without that spec or when every format was offered."""
        spec, view = self.config.get("number_formats"), self.number_formats()
        if not spec or view is None:
            return {}
        return {kind: missing for kind in ("weights", "activations")
                if (missing := [f for f in spec.get(f"{kind[:-1]}_formats", []) if f not in view["tried"][kind]])}

    @staticmethod
    def _formats_text(formats):
        if not formats:
            return ""
        return (" Formats no pool has offered: " + "; ".join(f"{kind} {', '.join(names)}" for kind, names in formats.items())
                + " (not tried is no recommendation).")

    def _validated_record(self):
        """The run's validated current candidates against the incumbent: pool, value, and paired gain in standard
        errors (None where no FULL_EVAL pairs the two)."""
        sigmas = self.noise_sigmas()
        incumbent = self.state["incumbent"]
        rows = []
        for cid in self._acceptable_candidates():
            c = self.state["candidates"][cid]
            paired = None if cid == incumbent or incumbent is None else self.paired_vs(cid, incumbent)
            rows.append({"candidate_id": cid, "pool_id": c.get("pool_id"), "validation_value": c["quality"]["value"],
                         "incumbent": cid == incumbent,
                         "standard_errors": None if not paired or not paired["se"] else round(paired["gain"] / paired["se"], 2),
                         "beyond_noise": None if not paired else paired["gain"] > sigmas * paired["se"]})
        return rows

    def _table_pools(self, table_id):
        table = self.state["cost_tables"].get(table_id)
        return [pid for pid, p in self.state["pools"].items() if table and p["quantizer_id"] == table["quantizer_id"]
                and p["quantizer"].get("model_version", "m0") == self.state["versions"]["model"]]

    def _spec_pools(self, spec):
        """The pools a task_request works on: named pools, the pools of named cost tables and of named candidates,
        else the active pool."""
        refs = list(spec["input_refs"]) + [r for req in spec["expected_outputs"] for r in req.get("subject_refs", [])]
        named = [r["id"] for r in refs if r["kind"] == "pool"]
        named += [pid for r in refs if r["kind"] == "cost_table" for pid in self._table_pools(r["id"])]
        named += [self.state["candidates"][r["id"]].get("pool_id") for r in refs
                  if r["kind"] == "candidate" and r["id"] in self.state["candidates"]]
        named = [pid for pid in named if pid]
        return sorted(set(named)) or ([self.state["active_pool"]] if self.state["active_pool"] else [])

    def _action_pools(self, action, args):
        """The pool a search / compile / validation tool call works on."""
        if action in {"REQUEST_COMPILE", "FULL_EVAL"}:
            candidate = self.state["candidates"].get(args.get("candidate_id"), {})
            return [candidate["pool_id"]] if candidate.get("pool_id") else []
        if args.get("pool_id"):
            return [args["pool_id"]]
        if args.get("cost_table_id"):
            return self._table_pools(args["cost_table_id"])
        return [self.state["active_pool"]] if self.state["active_pool"] else []

    def _preview_review(self, action, pools):
        """config preview_review {ratio}: a search (RUN_SEARCH or a search tool), compile or validation (REQUEST_FULL_EVAL
        or FULL_EVAL) of a pool whose preview objective is at least ratio x the lowest preview of the current model's
        other previewed pools is answered once per pool with those facts instead of running; the same action sent
        again (or any later one on that pool) runs. Pools without a preview are never reviewed."""
        config = self.config.get("preview_review")
        if not config:
            return None
        model = self.state["versions"]["model"]
        previews = {pid: p["objective"] for pid, p in self.state.get("previews", {}).items()
                    if pid in self.state["pools"] and isinstance(p.get("objective"), (int, float))
                    and self.state["pools"][pid]["quantizer"].get("model_version", "m0") == model}
        reviewed = self.state.setdefault("preview_reviewed_pools", [])
        for pid in pools:
            others = {k: v for k, v in previews.items() if k != pid}
            if pid in reviewed or pid not in previews or not others:
                continue
            best = min(others, key=others.get)
            if not others[best] > 0 or previews[pid] < config.get("ratio", 3.0) * others[best]:
                continue
            reviewed.append(pid)
            left = self.budget.remaining("global")
            ratio = previews[pid] / others[best]
            unit = (self.state["previews"][pid].get("unit") or "the preview unit")
            message = (f"Not run yet: {action} works on pool {pid}, whose preview_objective {previews[pid]:.4g} is "
                       f"{ratio:.1f}x that of the best previewed pool {best} ({others[best]:.4g}; {unit}). A preview "
                       f"predicts the damage of a pool's best allocation at the hard caps; a validation measures one "
                       f"allocation and costs a compile and a full evaluation ({left['full_evaluations']} full "
                       f"evaluations and {left['backend_calls']} backend calls are left in the run). "
                       + PREVIEW_REVIEW_NOTE)
            return {"status": "PREVIEW_REVIEW", "message": message, "action": action, "pool_id": pid,
                    "preview_objective": previews[pid], "best_pool_id": best, "best_preview_objective": others[best],
                    "ratio": round(ratio, 2), "remaining": {k: left[k] for k in ("full_evaluations", "backend_calls")}}
        return None

    def _search_review(self, action, spec):
        """config search_review: a RUN_SEARCH on pools (named in the task_request, else the active pool) that each
        already have a validated allocation, while the run has at least search_review_min_validated (2) validated
        allocations, none beyond the noise threshold over the incumbent, and a path to a new quantizer (run_facts
        paths of kind new_quantizer) is affordable, is answered once with the run's record instead of being
        delegated; the same delegation sent again before the record or budget changes runs. A pool without a
        validated allocation is searched without review (its first allocation tests its quantizer)."""
        if not self.config.get("search_review") or action != "RUN_SEARCH" or self.state["incumbent"] is None:
            return None
        facts = self.run_facts()
        if facts is None:
            return None
        quantizer_paths = [name for name, path in facts["paths"].items()
                           if path["affordable"] and self.config["run_facts"]["paths"][name].get("kind") == "new_quantizer"]
        if not quantizer_paths:
            return None
        pools = self._spec_pools(spec)
        validated = self._validated_record()
        measured = {r["pool_id"] for r in validated}
        if not pools or any(pid not in measured for pid in pools) or \
                len(validated) < self.config.get("search_review_min_validated", 2) or \
                any(r["beyond_noise"] is not False for r in validated if not r["incumbent"]):
            return None
        marker = digest({"validated": validated, "pools": pools, "incumbent": self.state["incumbent"],
                         "remaining": {k: v for k, v in facts["remaining"].items() if k != "steps"}})
        if self.state.get("search_review_marker") == marker:
            return None
        self.state["search_review_marker"] = marker
        not_tried = {k: v["not_tried"] for k, v in facts["settings"].items() if v["not_tried"]}
        formats = self._formats_not_tried()
        gains = ", ".join(f"{r['validation_value']} ({'incumbent' if r['incumbent'] else str(r['standard_errors']) + ' SE'})"
                          for r in validated)
        message = (f"Not delegated: the run has {len(validated)} validated allocations in "
                   f"{len({r['pool_id'] for r in validated})} pool(s), none beyond the noise threshold over the incumbent "
                   f"({gains}), and {', '.join(pools)} already has a validated allocation. Another allocation of an "
                   f"already measured quantizer is likely within noise too. Affordable paths to a new quantizer: "
                   f"{', '.join(quantizer_paths)}."
                   + (" Quantizer setting values no pool has used: "
                      + "; ".join(f"{k} {'/'.join(map(str, v))}" for k, v in not_tried.items()) + "." if not_tried else "")
                   + self._requires_text(facts) + self._formats_text(formats) + " " + SEARCH_REVIEW_NOTE)
        return {"status": "SEARCH_REVIEW", "message": message, "target_pools": pools, "validated": validated,
                "affordable_paths": quantizer_paths, "settings_not_tried": not_tried,
                **({"formats_not_tried": formats} if formats else {})}

    def _example_budget(self, action, role, outputs):
        """Enough for the subtask to run, for each requested output, any one tool that produces it (upper-bound cost,
        held tool_seconds included) plus one more call, capped by what the delegating task has left."""
        scope = self._scope_actions(self.delegations[(role, action)])
        budget = {}
        compare = action == "TUNE_QUANTIZER" and "PREVIEW_POOL" in scope
        for req in outputs:
            need = {}
            for name in self._producers(req, scope):
                for key, value in self._tool_cost_view(self.tools[name]).items():
                    need[key] = max(need.get(key, 0), value)
            for key, value in need.items():
                budget[key] = budget.get(key, 0) + value
        if compare:
            # room to compare quantizers: two more of the cheapest pools, and a preview of each of the three
            cheapest = min((self._cheapest_view(self.tools[n]) for n in self._producers({"kind": "pool"}, scope)),
                           key=lambda c: sum(c.values()))
            for key, value in cheapest.items():
                budget[key] = budget.get(key, 0) + (QUANTIZER_EXAMPLE_POOLS - 1) * value
            if not self.config.get("auto_preview_pools"):
                for key, value in self._tool_cost_view(self.tools["PREVIEW_POOL"]).items():
                    budget[key] = budget.get(key, 0) + QUANTIZER_EXAMPLE_POOLS * value
        budget["tool_calls"] = budget.get("tool_calls", 0) + 1
        left = self.budget.remaining(self.current_task["grant"])
        return {key: min(value, max(left.get(key, 0), 0)) for key, value in sorted(budget.items())
                if key != "llm_micro_usd"}

    # agentic-mpq-context/1: target scope refs ------------------------------------------------------------
    def task_scope(self, task):
        """The task's whole target list as one ref, bound to run, task, versions and the sorted list."""
        targets = sorted(task["targets"])
        ref = "scope:" + digest({"run": self.state["run_id"], "task": task["id"], "versions": self.state["versions"],
                                 "targets": targets})[:20]
        self.state.setdefault("target_scopes", {}).setdefault(ref, {
            "task_id": task["id"], "versions": copy.deepcopy(self.state["versions"]), "count": len(targets)})
        return {"ref": ref, "total_count": len(targets), "sample_ids": targets[:8], "has_more": len(targets) > 8}

    def check_scope_ref(self, ref):
        """Raise why a scope ref is not the current task's current scope (else return it)."""
        scope = self.task_scope(self.current_task)
        if ref == scope["ref"]:
            return scope
        known = self.state.get("target_scopes", {}).get(ref)
        if known is None:
            raise ContractError("INVALID_TARGET", f"{ref} is not a target scope of this run; use target_scope.ref")
        if known["task_id"] != self.current_task["id"]:
            raise ContractError("TARGET_OUT_OF_SCOPE", f"{ref} is the target scope of {known['task_id']}, not of the "
                                                       "current task")
        raise ContractError("STALE_CONTEXT", f"{ref} was issued for earlier versions {known['versions']}; use the "
                                             "current target_scope.ref")

    def _expand_scope(self, proposal):
        """A proposal with target_scope_ref: the same proposal with the task's explicit targets (tools never see the
        ref); None when it has no scope ref."""
        if not isinstance(proposal, dict) or "target_scope_ref" not in proposal:
            return proposal, None
        ref = proposal["target_scope_ref"]
        if ref is None or ref == "":                     # "no scope ref": the explicit targets apply
            return {k: v for k, v in proposal.items() if k != "target_scope_ref"}, None
        if not isinstance(ref, str) or not ref:
            raise ContractError("SCHEMA_INVALID", "target_scope_ref must be a nonempty scope ref")
        if proposal.get("targets"):
            raise ContractError("SCHEMA_INVALID", "targets must be [] when target_scope_ref is given")
        scope = self.check_scope_ref(ref)
        expanded = {k: v for k, v in proposal.items() if k != "target_scope_ref"}
        expanded["targets"] = list(self.current_task["targets"])
        return expanded, {"ref": ref, "resolved_count": scope["total_count"],
                          "targets_ref": self.store.put(sorted(expanded["targets"]))}

    READS = ("READ_CONTEXT", "READ_EVIDENCE")

    def tool_reply(self, result, result_ref=None, action=None):
        """COMPACT: what the backend sends back as the tool result. The complete result is in the store (result_ref);
        a larger one keeps its scalar fields (values unchanged) and names what was left out. A READ_CONTEXT /
        READ_EVIDENCE answer is checked against the limit as a whole before it is committed, so it arrives as read:
        the data a read asked for is never replaced by a reference (section 6.3)."""
        limit = self.context["max_tool_result_characters"]
        size = len(json.dumps(result))
        if limit is None or not isinstance(result, dict) or size <= limit:
            return result
        if action in self.READS and result.get("status") == "SUCCESS":
            raise ContractError("CONTEXT_READ_TOO_LARGE", f"internal: a successful {action} answer of {size} characters "
                                                          f"exceeds the {limit}-character tool-result limit")
        reply = {}
        for key, value in result.items():
            width = len(json.dumps(value))
            reply[key] = value if width <= 600 else {"omitted_characters": width}
        reply["result_projection"] = {"full_result_ref": result_ref, "characters": size,
                                      "note": "large fields omitted from this reply; registered pools, tables, "
                                              "candidates and evidence are readable with READ_CONTEXT / READ_EVIDENCE"}
        if len(json.dumps(reply)) > limit:          # still too large: identifiers, status and the stored ref only
            keep = ("status", "error", "candidate_id", "pool_id", "table_id", "task_id", "evidence_name", "value",
                    "metric", "verified", "completion_status", "model_version", "task_result_ref")
            reply = {**{k: result[k] for k in keep if k in result and len(json.dumps(result[k])) <= 200},
                     "result_projection": reply["result_projection"]}
        return reply

    def _candidate_summary(self, candidate, *, full_allocation=True):
        report = candidate.get("search_report", {})
        quality = candidate.get("quality")
        if full_allocation:
            allocation = candidate["allocation"]
        else:                      # counts per candidate id: enough for global decisions, much shorter
            allocation = {"counts": {}}
            for choice in candidate["allocation"].values():
                allocation["counts"][choice] = allocation["counts"].get(choice, 0) + 1
        summary = {"allocation": allocation, "objective": report.get("objective"),
                   "cost_unit": report.get("cost_unit"), "size_bytes": report.get("size_bytes"),
                   "bops": report.get("bops"), "compiled": bool(candidate.get("compile_report")),
                   "validation_value": quality.get("value") if quality else None,
                   "validation_ref": candidate.get("quality_ref")}
        if candidate.get("found_by"):
            summary["found_by"] = candidate["found_by"]
        return summary

    @staticmethod
    def _brief(result):
        """Recent results in the observation: status and identifiers only; full results are in the task history."""
        if not isinstance(result, dict):
            return result
        keep = ("status", "error", "message", "candidate_id", "pool_id", "table_id", "task_id", "role",
                "value", "metric", "verified", "objective", "incumbent", "evidence_name", "model_version")
        return {k: result[k] for k in keep if k in result}

    def observation(self):
        task = self.current_task
        if self.context["mode"] == "COMPACT":
            return project(self, task)
        # Whoever does the search or estimates sees the full tables / allocations; the others see summaries.
        searcher = task["role"] == "search" or (task["role"] == "coordinator" and self.variant != "FOUR_AGENT")
        detail = searcher or task["role"] == "evaluation"
        # Only the current model version's pools, tables and candidates can be used; the rest is history.
        current = self.state["versions"]["model"]
        pools = {pid: p for pid, p in self.state["pools"].items() if p["quantizer"].get("model_version", "m0") == current}
        quantizers = {p["quantizer_id"] for p in pools.values()}
        tables = {tid: t for tid, t in self.state["cost_tables"].items() if t["quantizer_id"] in quantizers}
        candidates = {cid: c for cid, c in self.state["candidates"].items() if c["versions"] == self.state["versions"]}
        incumbent = self.state["candidates"].get(self.state["incumbent"])
        return {
            "agent_role": task["role"], "task_id": task["id"],
            "experiment": {**copy.deepcopy(self.config.get("experiment_context", {})),
                           "execution_backend": self.config.get("execution_backend", "ONNX_MLIR_NATIVE")},
            "task": self._task_view(task),
            "child_task_results": self._child_results(task["id"])[-16:],
            "child_task_result_index": [{k: r[k] for k in ("task_id", "completion_status", "report_ref")}
                                        for r in self._child_results(task["id"])],
            "targets": task["targets"], "allowed_actions": self.allowed_actions(),
            "action_guide": {a: self._guide(task["role"], a) for a in self.allowed_actions()},
            **({"delegation_examples": examples} if (examples := self.delegation_examples(task["role"])) else {}),
            **({"return_example": ret} if (ret := self.return_example(task)) else {}),
            "objective": self.objective_view(),
            **({"run_facts": facts} if task.get("parent_task_id") is None and (facts := self.run_facts()) else {}),
            **({"number_formats": formats} if task["role"] in NUMBER_FORMAT_ROLES and
               (formats := self.number_formats()) else {}),
            "constraints": copy.deepcopy(self.config["constraints"]),
            "allocation_sites": list(self.config["allocation_sites"]),
            "versions": copy.deepcopy(self.state["versions"]),
            "model_versions": {v: {"transform": (m.get("transform") or {}).get("method"),
                                   "targets": (m.get("transform") or {}).get("targets"),
                                   "fp_equivalence": m.get("fp_equivalence")}
                               for v, m in sorted(self.state.get("models", {}).items())},
            "remaining_budget": self.budget.remaining(task["grant"]),
            "llm_usage": self._llm_usage(task),
            "remaining_global_steps": self.config["budgets"]["max_agent_steps"] - self.state["steps"],
            "incumbent": self.state["incumbent"],
            "incumbent_summary": None if incumbent is None else {
                "validation_value": (incumbent.get("quality") or {}).get("value"),
                "model_version": incumbent["versions"]["model"], "quantizer_id": incumbent.get("quantizer_id")},
            "candidates": {cid: {**self._candidate_summary(c, full_allocation=searcher),
                                 **({"vs_incumbent": vs} if (vs := self.vs_incumbent(cid)) else {})}
                           for cid, c in sorted(candidates.items())},
            "candidate_pools": {pid: {**summarize_pool(p), **self._preview_of(pid), **self._covered_by(pid)}
                                for pid, p in sorted(pools.items())},
            "active_pool": self.state["active_pool"],
            "cost_tables": {tid: summarize_table(t, with_costs=detail) for tid, t in sorted(tables.items())},
            "history": {"note": "earlier model versions: kept for the record, not usable now",
                        "stale_pools": sorted(set(self.state["pools"]) - set(pools)),
                        "stale_cost_tables": sorted(set(self.state["cost_tables"]) - set(tables)),
                        "stale_candidates": sorted(set(self.state["candidates"]) - set(candidates))},
            "evidence": copy.deepcopy(self.state.get("evidence", {})),
            "evidence_index": {name: {**{k: e.get(k) for k in ("ref", "action", "role", "task_id", "step", "summary",
                                                                "versions", "quantizer_id")},
                                      "current": self._evidence_current(e)}
                               for name, e in sorted(self.state.get("evidence_index", {}).items())},
            "artifact_refs": [e["result_ref"] for e in self.state["events"][-5:] if e.get("result_ref")],
            "recent_results": [self._brief(e.get("result", {"error": e.get("error")})) for e in self.state["events"][-3:]],
            "execution_mode": self.state["execution_mode"],
            "role_prompt": self._prompt(task["role"]),
        }

    def _candidate(self, arguments: dict):
        candidate_id = arguments.get("candidate_id")
        if candidate_id not in self.state["candidates"]:
            raise ContractError("INVALID_TARGET", "Unknown candidate_id")
        candidate = self.state["candidates"][candidate_id]
        if candidate["versions"] != self.state["versions"]:
            raise ContractError("STALE_ARTIFACT", "Candidate was produced with outdated model/graph/calibration")
        return candidate_id, candidate

    def _control(self, action, proposal):
        args = proposal["arguments"]
        if action == "RETURN":
            if len(self.state["task_stack"]) == 1:
                raise ContractError("UNSUPPORTED_ACTION", "Global task cannot RETURN")
            report = validate_return_report(args)
            ref, result = self._finalize(self.current_task, report, source="AGENT", termination="AGENT_RETURN")
            return {"status": "RETURNED", "task_id": result["task_id"], "completion_status": result["completion_status"],
                    "task_result_ref": ref}
        if action == "STOP":
            if args:
                raise ContractError("SCHEMA_INVALID", "STOP takes no tool arguments")
            if self.state["incumbent"] is None:
                acceptable = self._acceptable_candidates()
                if acceptable:
                    raise ContractError("NO_INCUMBENT", "STOP without an incumbent delivers no configuration: ACCEPT the "
                                        f"best validated candidate first (validated: {', '.join(acceptable[:4])})")
            review = self._stop_review()
            if review is not None:
                return review
            self.state["status"] = "STOPPED"
            return {"status": "STOPPED"}
        if action == "NONE":
            if args:
                raise ContractError("SCHEMA_INVALID", "NONE does not accept a transformation payload")
            if self.state["versions"]["model"] != "m0":      # back to the untransformed model
                self._check_version_change()
                self.state["versions"]["model"] = "m0"
                self.state["active_pool"] = None
            return {"status": "IDENTITY_TRANSFORM", "transformation": "NONE", "model_version": "m0"}
        if action == "READ_EVIDENCE":
            return self._read_evidence(args)
        if action == "READ_CONTEXT":
            if proposal["targets"]:
                raise ContractError("SCHEMA_INVALID", "READ_CONTEXT takes targets []")
            return ContextReader(self).read(args)
        if action == "ROLLBACK":
            if args:
                raise ContractError("SCHEMA_INVALID", "ROLLBACK takes no tool arguments")
            if self.state["previous_incumbent"] is None:
                raise ContractError("NO_PREVIOUS_INCUMBENT", "There is no previous incumbent to restore")
            old = self.state["incumbent"]
            self.state["incumbent"] = self.state["previous_incumbent"]
            self.state["previous_incumbent"] = old
            return {"status": "ROLLED_BACK", "incumbent": self.state["incumbent"]}
        candidate_id, candidate = self._candidate(args)
        if set(args) != {"candidate_id"}:
            raise ContractError("SCHEMA_INVALID", "ACCEPT only takes candidate_id")
        quality = candidate.get("quality")
        if not candidate.get("compile_report") or not quality:
            raise ContractError("UNVALIDATED_CANDIDATE", "Compiler and full validation must succeed before ACCEPT")
        if not validate_allocation(candidate["problem"], candidate["allocation"])["valid"]:
            raise ContractError("INVALID_ALLOCATION", "Candidate violates hard constraints")
        if quality["dataset_id"] != self.config["datasets"]["validation"]["id"]:
            raise ContractError("DATASET_MISMATCH", "Only fixed selection validation can select the incumbent")
        incumbent_id = self.state["incumbent"]
        if incumbent_id is not None:
            old_value = self.state["candidates"][incumbent_id]["quality"]["value"]
            gain = old_value - quality["value"]
            if self.config["metric_direction"] == "max":
                gain = -gain
            if gain <= self.config.get("min_improvement", 0):
                raise ContractError("NO_IMPROVEMENT", "Candidate does not meet the configured improvement threshold")
            paired, sigmas = self.paired_vs(candidate_id, incumbent_id), self.config.get("accept_min_paired_sigmas")
            if sigmas and paired is not None and paired["gain"] <= sigmas * paired["se"]:
                raise ContractError("NO_IMPROVEMENT", f"The paired improvement over the incumbent, {paired['gain']:+.4f} "
                                    f"(standard error {paired['se']:.4f}), is within noise: ACCEPT needs more than "
                                    f"{sigmas:g} standard errors ({sigmas * paired['se']:.4f})")
        self.state["previous_incumbent"] = incumbent_id
        self.state["incumbent"] = candidate_id
        return {"status": "ACCEPTED", "candidate_id": candidate_id}

    def _evidence_refs(self, refs):
        """evidence_refs as stored refs: an evidence_index name stands for its entry's ref; anything else must be a
        stored content-addressed ref, or the proposal is refused saying what the field takes."""
        index = self.state.get("evidence_index", {})
        resolved = []
        for i, ref in enumerate(refs):
            if ref in index:
                ref = index[ref]["ref"]
            try:
                self.store.get(ref)
            except (ContractError, OSError, ValueError):
                raise ContractError("INVALID_ARTIFACT", f"evidence_refs[{i}] {ref[:60]!r} is not a stored artifact: cite "
                                    "an evidence_index entry by its name or its ref (sha256:<64 hex>), or a ref listed "
                                    "in artifact_refs") from None
            resolved.append(ref)
        return resolved

    def _check_delegated_targets(self, spec, targets):
        """A delegation whose targets make its required outputs impossible is refused before any budget moves: a
        candidate allocates every allocation site, and a pool, cost table or model needs at least one site."""
        kinds = {req["kind"] for req in spec["expected_outputs"]}
        how = ("to pass your task's whole scope, send targets [] with target_scope_ref set to target_scope.ref "
               "(targets [] without it means no site)")
        missing = set(self.config["allocation_sites"]) - set(targets)
        if "candidate" in kinds and missing:
            raise ContractError("INVALID_TARGET", f"a candidate allocates every allocation site, so a delegation that "
                                f"asks for candidates needs all {len(self.config['allocation_sites'])} in targets "
                                f"({len(missing)} missing); {how}")
        if not targets and kinds & {"pool", "cost_table", "model"}:
            raise ContractError("INVALID_TARGET", f"targets is empty, so the subtask could act on no site; {how}")

    def _delegate(self, role, proposal):
        args = validate_delegation_arguments(proposal["arguments"], proposal["action"])
        spec = args["task_request"]
        self._check_delegated_targets(spec, proposal["targets"])
        max_steps = args.get("max_local_steps", self.config["budgets"]["max_local_steps"])
        finite_number(max_steps, "max_local_steps", positive=True, integer=True)
        target_role = self.delegations[(role, proposal["action"])]
        parent = self.current_task
        self._check_task_inputs(spec, target_role, parent)
        spec, bindings = self._bind_task_subjects(spec, proposal["action"])
        review = self._search_review(proposal["action"], spec)
        if review is None and proposal["action"] in ("RUN_SEARCH", "REQUEST_FULL_EVAL"):
            review = self._preview_review(proposal["action"], self._spec_pools(spec))
        if review is not None:
            return review
        task_id = f"task:{proposal['action_id']}"
        granted = resource_limits(proposal["requested_budget"])
        self._check_grant_produces(spec, target_role, granted)
        self.budget.split(parent["grant"], task_id, granted)
        task = {"id": task_id, "role": target_role, "grant": task_id, "parent_task_id": parent["id"],
                "runtime_bindings": bindings,
                "targets": proposal["targets"], "delegated_action": proposal["action"],
                "steps": 0, "max_steps": min(max_steps, self.config["budgets"]["max_local_steps"],
                                               self.config["budgets"]["max_agent_steps"] - self.state["steps"]),
                "task_spec": spec, "version_policy": spec["version_policy"],
                "versions_at_start": self._context_versions()}
        request = {"schema_version": TASK_SCHEMA, "task_id": task_id, "parent_task_id": parent["id"],
                   "issuer_role": role, "role": target_role, "delegated_action": proposal["action"],
                   "targets": list(proposal["targets"]), "grant_id": task_id, "granted_budget": granted,
                   "max_steps": task["max_steps"], "versions_at_start": task["versions_at_start"], "task_spec": spec,
                   "runtime_bindings": bindings}
        task["request_ref"] = self.store.put(request)
        self.state["task_requests"][task_id] = {"ref": task["request_ref"], "role": target_role,
                                                "parent_task_id": parent["id"], "delegated_action": proposal["action"]}
        self.state["task_lineage"][task_id] = self.state["task_lineage"].get(parent["id"], []) + [parent["id"]]
        self.state["task_stack"].append(task)
        return {"status": "DELEGATED", "task_id": task_id, "role": target_role, "task_request_ref": task["request_ref"]}

    def _run_tool(self, role, proposal, grant=None):
        """grant: the grant charged (default the current task's; the Runtime's own measurements use the root)."""
        grant = grant or self.current_task["grant"]
        action, args = proposal["action"], proposal["arguments"]
        candidate_id = None
        if action in {"REQUEST_COMPILE", "FULL_EVAL"}:
            candidate_id, candidate = self._candidate(args)
            if set(args) != {"candidate_id"}:
                raise ContractError("SCHEMA_INVALID", "Compile/evaluation take only candidate_id; split is Runtime-owned")
            if action == "FULL_EVAL" and not candidate.get("compile_report"):
                raise ContractError("UNCOMPILED_CANDIDATE", "Compile candidate before full evaluation")
            if action == "REQUEST_COMPILE" and candidate.get("compile_report"):
                raise ContractError("ALREADY_COMPILED", "Candidate already has a verified compile report")
            if action == "FULL_EVAL" and candidate.get("quality"):
                raise ContractError("ALREADY_EVALUATED", "Candidate already has a validation measurement")
        tool = self.tools[action]
        if action in SEARCH_ACTIONS or action in {"REQUEST_COMPILE", "FULL_EVAL"}:
            review = self._preview_review(action, self._action_pools(action, args))
            if review is not None:                           # nothing ran or was charged
                return review
        if tool.commit == "model":
            self._check_version_change(before_run=True)         # before any precheck, charge or worker call
        allowed_keys = {"candidate_id"} if action in {"REQUEST_COMPILE", "FULL_EVAL"} else set(tool.argument_keys)
        if set(args) - allowed_keys:
            raise ContractError("SCHEMA_INVALID", "Unexpected tool arguments")
        if tool.precheck is not None:
            tool.precheck(copy.deepcopy(proposal), copy.deepcopy(self.state))   # nothing charged yet
        if action in SEARCH_ACTIONS and args.get("cost_table_id") in self.state["cost_tables"]:
            self._check_route_context(self.state["cost_tables"][args["cost_table_id"]])     # before any solver time
        cost = resource_limits(tool.cost_fn(copy.deepcopy(proposal)) if tool.cost_fn else tool.cost)
        if any(cost[k] > resource_limits(tool.cost)[k] for k in RESOURCES):
            raise ContractError("TOOL_RESULT_INVALID", "A call cost exceeds the tool's declared upper bound")
        nominal = tool.nominal_seconds(copy.deepcopy(proposal), copy.deepcopy(self.state)) if tool.nominal_seconds else None
        held = nominal if nominal is not None else \
            min(tool.seconds_hint, tool.seconds_fn(copy.deepcopy(proposal))) if tool.seconds_fn else tool.seconds_hint
        if self.timed and held > self.budget.remaining(grant)["tool_seconds"]:
            raise ContractError("BUDGET_EXCEEDED", f"{action} with these arguments holds {held} tool_seconds; "
                                f"{self.budget.remaining(grant)['tool_seconds']} left")
        self.budget.consume(grant, cost)
        hold = f"tool:{proposal['action_id']}"
        if self.timed:
            self.budget.hold(grant, hold, {"tool_seconds": held})
        self.state["pending_action"] = {"action_id": proposal["action_id"], "role": role, "action": action}
        self._save()  # A crash after dispatch must never blindly repeat the external tool.
        snapshot = copy.deepcopy(self.state)
        started = time.monotonic()
        try:
            result = tool.function(copy.deepcopy(proposal), snapshot)
        finally:
            seconds = math.ceil(time.monotonic() - started)
            self.state["tool_seconds_total"] = self.state.get("tool_seconds_total", 0) + seconds
            if self.timed:                          # failed calls are charged too: the time was spent
                self.budget.release(hold, {"tool_seconds": seconds if nominal is None else nominal})
        digest(result)  # Validate the complete result before mutating committed state.
        if not isinstance(result, dict) or result.get("status") not in {"SUCCESS", "OPTIMAL", "FEASIBLE"}:
            raise ContractError("TOOL_FAILED", "Adapter did not return a successful typed result")
        if action in SEARCH_ACTIONS:
            problem = result.get("problem")
            solutions = result.get("solutions") if action == "PROPOSE_VALIDATION_CANDIDATES" else [result]
            if not isinstance(problem, dict) or not isinstance(solutions, list) or not solutions or \
                    not all(isinstance(s, dict) and isinstance(s.get("allocation"), dict) for s in solutions):
                raise ContractError("TOOL_RESULT_INVALID", "Search must return problem and allocation(s)")
            if problem["constraints"] != self.config["constraints"]:
                raise ContractError("INVALID_ALLOCATION", "Search changed global hard constraints")
            origin = self._check_search_problem(result, problem)
            registered = [self._register_allocation(solution, problem, origin, action) for solution in solutions]
            for cid, _ in registered:
                self._record_artifact("candidate", cid, proposal, role)
            result = {**{k: v for k, v in result.items() if k not in ("problem", "solutions")},
                      "problem_ref": self.store.put(problem)}
            if action == "PROPOSE_VALIDATION_CANDIDATES":
                result["candidates"] = [{"candidate_id": cid, "new_candidate": new, "objective": s.get("objective")}
                                        for (cid, new), s in zip(registered, solutions)]
            else:
                result.update(candidate_id=registered[0][0], new_candidate=registered[0][1])
        elif action == "REQUEST_COMPILE":
            if result.get("verified") is not True:
                raise ContractError("COMPILATION_FAILED", "Execution artifact verification did not pass")
            if self.state["execution_mode"] == "REAL":           # an artifact of the configured backend only
                backend = self.config.get("execution_backend", "ONNX_MLIR_NATIVE")
                if result.get("backend") != backend or result.get("artifact_kind") != EXECUTION_BACKENDS[backend]:
                    raise ContractError("BACKEND_MISMATCH", f"The experiment needs a {EXECUTION_BACKENDS[backend]} of "
                                                            f"{backend}, not {result.get('artifact_kind')} of {result.get('backend')}")
            self.state["candidates"][candidate_id]["compile_report"] = result
        elif action == "FULL_EVAL":
            value = result.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ContractError("TOOL_RESULT_INVALID", "Quality must be a finite measured number")
            if result.get("dataset_id") != self.config["datasets"]["validation"]["id"]:
                raise ContractError("DATASET_MISMATCH", "Evaluation must use fixed validation")
            if result.get("metric") != self.config["metric"]:
                raise ContractError("METRIC_MISMATCH", "Evaluation metric differs from the configured objective")
            if self.config.get("quality_route_mode") and result.get("route_mode") != self.config["quality_route_mode"]:
                raise ContractError("ROUTE_MODE_MISMATCH", f"The formal quality must be measured with "
                                    f"{self.config['quality_route_mode']} routing")
            self.state["candidates"][candidate_id]["quality"] = result
            quality_ref = self.store.put(result)
            self.state["candidates"][candidate_id]["quality_ref"] = quality_ref
            self._record_artifact("validation", quality_ref, proposal, role, candidate_id=candidate_id)
        if tool.commit == "pool":
            pool = validate_pool(result.get("candidate_pool"), self.config["allocation_sites"])
            if pool["quantizer"].get("model_version", self.state["versions"]["model"]) != self.state["versions"]["model"]:
                raise ContractError("STALE_ARTIFACT", "Pool was built for another model version")
            known = pool["pool_id"] in self.state["pools"]
            self.state["pools"][pool["pool_id"]] = pool
            if result.get("derived_from") and result["derived_from"] != pool["pool_id"]:    # 0.40 base_pool_id
                self.state.setdefault("pool_bases", {})[pool["pool_id"]] = result["derived_from"]
            self.state["active_pool"] = pool["pool_id"]
            self._record_artifact("pool", pool["pool_id"], proposal, role)
            result = {**{k: v for k, v in result.items() if k != "candidate_pool"}, "pool_id": pool["pool_id"],
                      "pool": summarize_pool(pool), **self._covered_by(pool["pool_id"])}
            if known:
                result["already_registered"] = ("an identical pool (same quantizer, same candidates) was registered "
                                                "before under this id: it adds nothing to search")
            if self.config.get("auto_preview_pools") and action in ("PROPOSE_CANDIDATE", "QUANTIZE_CANDIDATE") \
                    and "PREVIEW_POOL" in self.tools:
                result["auto_preview"] = self._auto_preview(pool["pool_id"], role, proposal["action_id"])
        elif tool.commit == "cost_table":
            table = validate_table(result.get("cost_table"), self.state["pools"])
            self._check_route_context(table)
            solution = result.get("preview_solution") if action == "PREVIEW_POOL" else None
            self.state["cost_tables"][table["table_id"]] = table
            self._record_artifact("cost_table", table["table_id"], proposal, role)
            result = {**{k: v for k, v in result.items() if k not in ("cost_table", "preview_solution")},
                      "table_id": table["table_id"], "table": summarize_table(table)}
            if solution is not None and self.config.get("preview_candidates"):
                result.update(self._register_preview_candidate(solution, result, proposal, role))
        elif tool.commit == "model":
            model = result.get("model")
            if not isinstance(model, dict) or not isinstance(model.get("version"), str) or model["version"] == "m0" \
                    or not isinstance(model.get("transform"), dict) or (model.get("fp_equivalence") or {}).get("equivalent") is not True:
                raise ContractError("TOOL_RESULT_INVALID", "A transformation must return a new, FP32-equivalent model version")
            self._check_version_change()
            self.state["models"][model["version"]] = model
            self.state["versions"]["model"] = model["version"]
            self.state["active_pool"] = None
            self._record_artifact("model", model["version"], proposal, role)
            result = {**{k: v for k, v in result.items() if k != "model"}, "model_version": model["version"],
                      "transform": model["transform"]["method"], "fp_equivalence": model["fp_equivalence"]}
        elif tool.commit == "evidence":
            name = f"{action.lower()}:{proposal['action_id']}"
            ref = self.store.put(result)
            self.state["evidence"][name] = ref
            summary = result.get("summary")
            if summary is not None and len(json.dumps(summary)) > 2000:
                raise ContractError("TOOL_RESULT_INVALID", "An evidence summary must stay under 2000 characters")
            self.state["evidence_index"][name] = {
                "ref": ref, "action": action, "role": role, "task_id": self.current_task["id"],
                "step": self.state["steps"], "summary": summary, "fields": sorted(result),
                # the context it was measured in: valid for the current model only while the versions match
                "versions": copy.deepcopy(self.state["versions"]),
                "pool_id": result.get("pool_id"), "quantizer_id": result.get("quantizer_id")}
            self._record_artifact("evidence", ref, proposal, role, name=name, action=action,
                                  pool_id=result.get("pool_id"),
                                  candidate_ids=sorted({c for c in (result.get("candidate_id"),
                                                                    result.get("background_candidate_id")) if c}))
            result = {**result, "evidence_name": name}
        if isinstance(result.get("preview"), dict) and result.get("pool_id") in self.state["pools"]:
            previous = (self.state.get("previews", {}).get(result["pool_id"]) or {}).get("changes_vs")
            changes = self._preview_changes(result["pool_id"], result["preview"]["objective"])
            if previous and self.config.get("pool_base"):
                changes = previous         # 0.40: a re-registered / re-previewed pool keeps what it changed when built
            self.state.setdefault("previews", {})[result["pool_id"]] = {
                "objective": result["preview"]["objective"], "unit": result["preview"].get("unit"),
                "table_id": result.get("table_id"), "step": self.state["steps"],
                **({"changes_vs": changes} if changes else {})}
            if changes:
                result = {**result, "changes_vs": changes}
            quantizer = self.state["pools"][result["pool_id"]]["quantizer_id"]
            self._record_artifact("preview", quantizer, proposal, role, pool_id=result["pool_id"])
            result = {**result, "preview_ref": {"kind": "preview", "id": quantizer}}
        return result

    # -------------------------------------------------------------------------------------------------------
    # agentic-mpq-task/1: provenance, task inputs, completion checks and the finalization every task end shares
    # -------------------------------------------------------------------------------------------------------
    def _record_artifact(self, kind, aid, proposal, role, **info):
        """A committed artifact and the task / action that produced it (proposal None: given by the Runtime)."""
        record = self.state["artifacts"].setdefault(f"{kind}:{aid}", {
            "kind": kind, "id": aid, "producers": [], "versions": copy.deepcopy(self.state["versions"]), **info})
        if proposal is not None:
            record["producers"].append({"task_id": self.current_task["id"], "action_id": proposal["action_id"],
                                        "action": proposal["action"], "role": role, "step": self.state["steps"]})

    def _owned(self, record, task_id):
        """Produced by this task or one of its subtasks."""
        lineage = self.state["task_lineage"]
        return any(p["task_id"] == task_id or task_id in lineage.get(p["task_id"], []) for p in record["producers"])

    def _artifact_current(self, record):
        """Usable in the current context (model version, quantizer, route reference, validation binding)."""
        kind, aid, current = record["kind"], record["id"], self.state["versions"]["model"]
        if kind == "model":
            return aid == current
        if kind == "pool":
            pool = self.state["pools"].get(aid)
            return pool is not None and pool["quantizer"].get("model_version", "m0") == current
        if kind == "cost_table":
            table = self.state["cost_tables"].get(aid)
            quantizers = {p["quantizer_id"] for p in self.state["pools"].values()
                          if p["quantizer"].get("model_version", "m0") == current}
            if table is None or table["quantizer_id"] not in quantizers:
                return False
            try:
                self._check_route_context(table)
            except ContractError:
                return False
            return True
        if kind == "candidate":
            candidate = self.state["candidates"].get(aid)
            return candidate is not None and candidate["versions"] == self.state["versions"]
        if kind == "validation":
            candidate = self.state["candidates"].get(record.get("candidate_id"))
            return candidate is not None and candidate["versions"] == self.state["versions"] and \
                candidate.get("quality_ref") == aid
        if kind == "evidence":
            return record.get("action") is None or record.get("versions") == self.state["versions"]
        if kind == "preview":
            return any(p["quantizer_id"] == aid and p["quantizer"].get("model_version", "m0") == current
                       for p in self.state["pools"].values())
        return False

    def _context_versions(self):
        pool = self.state["pools"].get(self.state["active_pool"])
        ranges = ((pool or {}).get("quantizer", {}).get("activation") or {}).get("ranges")
        return {**copy.deepcopy(self.state["versions"]), "active_pool": self.state["active_pool"],
                "quantizer_id": pool["quantizer_id"] if pool else None,
                "ranges_sha256": ranges.get("sha256") if isinstance(ranges, dict) else None,
                "execution_backend": self.config.get("execution_backend", "ONNX_MLIR_NATIVE"),
                "validation_split": self.config["datasets"]["validation"]["id"]}

    def _pinned_task(self):
        """The first delegated task on the stack whose task_request is PINNED (no model transformation), or None."""
        return next((t for t in self.state["task_stack"][1:] if t.get("version_policy") == "PINNED"), None)

    def _check_version_change(self, before_run=False):
        """A model transformation (or NONE back to m0) inside a PINNED task is refused."""
        task = self._pinned_task()
        if task is not None:
            tools = ", ".join(sorted(n for n, t in self.tools.items() if t.commit == "model")) or "a model transformation"
            raise ContractError("VERSION_PINNED", f"{task['id']} is PINNED: its task_request does not allow a model "
                                f"transformation. {tools} runs only in a TUNE_QUANTIZER task delegated with "
                                f"version_policy ALLOW_MODEL_TRANSFORM"
                                + ("; nothing ran or was charged" if before_run else ""))

    def _scope_actions(self, role):
        """Tool actions a role can run itself or through the subtasks it may delegate."""
        actions, seen, todo = set(), set(), [role]
        while todo:
            r = todo.pop()
            if r in seen:
                continue
            seen.add(r)
            actions |= self.role_actions.get(r, set())
            todo += [t for (src, _), t in self.delegations.items() if src == r]
        return actions & set(self.tools)

    def _tool_methods(self, name):
        tool = self.tools[name]
        if tool.commit != "cost_table":
            return ()
        return tool.methods or ((name[4:],) if name.startswith("USE_") else ())

    def _producible(self, kind, scope):
        if kind == "candidate":
            return bool(scope & SEARCH_ACTIONS)
        if kind == "validation":
            return "FULL_EVAL" in scope
        if kind == "preview":
            return "PREVIEW_POOL" in scope
        return any(self.tools[name].commit == kind for name in scope)

    def _diagnose_at_start(self):
        """With auto_diagnose_before_quantizer, a run that has taken no step yet starts with one DIAGNOSE_RISK of the
        untransformed model, run by the Runtime before any agent decides and charged to the global grant (so the
        first observation's remaining_budget already shows it): an evidence_index entry every role can read before
        the first quantizer is chosen. A failure is recorded and the run goes on."""
        if not self.config.get("auto_diagnose_before_quantizer") or "DIAGNOSE_RISK" not in self.tools or \
                self.state["steps"] or any(e.get("status") == "RUNTIME_DIAGNOSIS" for e in self.state["events"]):
            return
        proposal = {"action_id": "runtime:diagnose:1", "action": "DIAGNOSE_RISK",
                    "targets": list(self.config["allocation_sites"]),
                    "arguments": dict(self.config.get("auto_diagnose_arguments") or {})}
        try:
            result = self._run_tool("evaluation", proposal)
            outcome = {"status": "SUCCESS", "evidence_name": result.get("evidence_name")}
        except Exception as exc:                  # the tool time and call stay charged: they were spent
            outcome = {"status": "FAILED", "error": getattr(exc, "code", "TOOL_FAILED"), "message": str(exc)[:300]}
        self.state["pending_action"] = None
        self.state["events"].append({"status": "RUNTIME_DIAGNOSIS", "task_id": "coordinator", "role": "coordinator",
                                     "action": "DIAGNOSE_RISK", "result": outcome})
        self._save()

    def _producers(self, req, scope):
        """The tools in scope that can deliver a requirement themselves."""
        if req["kind"] == "candidate":
            return sorted(scope & SEARCH_ACTIONS)
        if req["kind"] == "validation":
            return sorted(scope & {"FULL_EVAL"})
        if req["kind"] == "preview":
            names = scope & {"PREVIEW_POOL"}
            if self.config.get("auto_preview_pools") and "PREVIEW_POOL" in self.tools:
                # a new quantizer's pool is previewed by the Runtime, charged to the root grant first
                names |= scope & {"PROPOSE_CANDIDATE", "QUANTIZE_CANDIDATE"}
            return sorted(names)
        if req["kind"] == "evidence":
            return sorted(set(req["actions"]) & scope)
        names = [n for n in scope if self.tools[n].commit == req["kind"]]
        if req["kind"] == "cost_table" and req.get("methods"):
            names = [n for n in names if set(self._tool_methods(n)) & set(req["methods"])]
        return sorted(names)

    def _check_grant_produces(self, spec, target_role, granted):
        """Delegation: for every output the subtask must produce itself, requested_budget covers at least one tool
        that produces it (as allowed_actions offers it: cheapest call plus held tool_seconds); a subtask that could
        never run one is refused here, naming what each producing tool needs."""
        scope = self._scope_actions(target_role)
        problems = []
        for req in spec["expected_outputs"]:
            names = self._producers(req, scope) if req["reuse_policy"] == "TASK_OUTPUT" else []
            needs = {name: self._run_requirement(self.tools[name]) for name in names}
            if needs and not any(self._covers(granted, need) for need in needs.values()):
                shown = sorted(needs.items(), key=lambda item: sum(item[1].values()))[:3]
                problems.append(f"{req['key']} ({req['kind']}): it covers none of "
                                + ", ".join(f"{name} {need}" for name, need in shown))
        if problems:
            raise ContractError("BUDGET_INSUFFICIENT", "requested_budget " + "; ".join(problems) + f" (requested "
                                f"{ {k: v for k, v in granted.items() if v} })")

    def _check_task_inputs(self, spec, target_role, parent):
        """Delegation: every input is a registered (and, for model / pool / table / candidate, current) artifact;
        every required output can be produced with the tools the receiving role may use; no loosening of the
        parent's version policy."""
        for ref in spec["input_refs"]:
            record = self.state["artifacts"].get(ref_key(ref))
            if record is None:
                raise ContractError("INVALID_TASK_INPUT", f"{ref_key(ref)} is not a registered artifact")
            if ref["kind"] in ("model", "pool", "cost_table", "candidate") and not self._artifact_current(record):
                raise ContractError("STALE_CONTEXT", f"{ref_key(ref)} belongs to an earlier model or context")
        if parent.get("version_policy") == "PINNED" and spec["version_policy"] != "PINNED":
            raise ContractError("SCHEMA_INVALID", "A subtask cannot loosen its parent's PINNED version policy")
        scope = self._scope_actions(target_role)
        methods = {m for name in scope for m in self._tool_methods(name)}
        for req in spec["expected_outputs"]:
            if req["reuse_policy"] == "TASK_OUTPUT" and not self._producible(req["kind"], scope):
                raise ContractError("UNAVAILABLE_CAPABILITY", f"{target_role} cannot produce a {req['kind']} with the "
                                                              "tools this experiment offers")
            if req["kind"] == "cost_table" and set(req.get("methods", ())) - methods:
                raise ContractError("UNAVAILABLE_CAPABILITY", f"methods {sorted(set(req['methods']) - methods)} are not "
                                                              f"offered to {target_role} (available: {sorted(methods)})")
            if req["kind"] == "evidence":
                bad = [a for a in req["actions"] if a not in scope or self.tools[a].commit != "evidence"]
                if bad:
                    raise ContractError("UNAVAILABLE_CAPABILITY", f"{bad} produce no evidence {target_role} can commit")

    def _bind_task_subjects(self, spec, action):
        """The bindings the Runtime resolves before a delegation becomes a contract (written into the TaskRequest,
        with runtime_bindings saying which): a cost-table requirement names the pool whose options (on the task's
        targets) define completeness, so a returned table cannot define its own completeness; a REQUEST_REFRESH
        table names its one background candidate. Ambiguous or missing bindings refuse the delegation."""
        spec = copy.deepcopy(spec)
        bindings = []
        inputs = spec["input_refs"]
        for req in spec["expected_outputs"]:
            if req["kind"] != "cost_table":
                continue
            if not any(r["kind"] == "pool" for r in req["subject_refs"]):
                pools, source = [r for r in inputs if r["kind"] == "pool"], "input_refs"
                if len(pools) > 1:
                    raise ContractError("SCHEMA_INVALID", f"{req['key']}: input_refs list several pools; name the one "
                                                          "whose options the table must price in subject_refs")
                if not pools:
                    if self.state["active_pool"] is None:
                        raise ContractError("SCHEMA_INVALID", f"{req['key']}: a cost table needs a pool whose options it "
                                                              "prices, and none is registered or named")
                    if len(inputs) >= 64:
                        raise ContractError("SCHEMA_INVALID", "input_refs is full; name the pool explicitly")
                    pools, source = [{"kind": "pool", "id": self.state["active_pool"]}], "active_pool"
                    inputs.append(pools[0])
                req["subject_refs"].append(pools[0])
                bindings.append({"key": req["key"], "ref": pools[0], "source": source})
            if action == "REQUEST_REFRESH":
                chosen = [r for r in req["subject_refs"] if r["kind"] == "candidate"]
                if len(chosen) > 1:
                    raise ContractError("SCHEMA_INVALID", f"{req['key']}: a refreshed table has one background candidate")
                if not chosen:
                    candidates = [r for r in inputs if r["kind"] == "candidate"]
                    if len(candidates) != 1:
                        raise ContractError("SCHEMA_INVALID", f"{req['key']}: name the background candidate of the "
                                                              "refresh in subject_refs (input_refs list "
                                                              f"{len(candidates)})")
                    req["subject_refs"].append(candidates[0])
                    bindings.append({"key": req["key"], "ref": candidates[0], "source": "input_refs"})
        return spec, bindings

    def _check_requirement(self, task, req, offered):
        """One expected output against the offered refs: which of them count, and why the others do not."""
        inputs = {ref_key(r) for r in task["task_spec"]["input_refs"]}
        subjects = {kind: {r["id"] for r in req["subject_refs"] if r["kind"] == kind} for kind in ARTIFACT_KINDS}
        matched, reasons, unknown, partial = [], [], [], []
        targets = set(task["targets"])
        for ref in offered:
            key = ref_key(ref)
            record = self.state["artifacts"].get(key)
            if record is None or record["kind"] != req["kind"]:
                continue
            if not self._owned(record, task["id"]) and not (req["reuse_policy"] == "ALLOW_INPUT" and key in inputs):
                reasons.append(f"{key} was not produced by this task")
                continue
            if not self._artifact_current(record):
                reasons.append(f"{key} is stale")
                continue
            why = self._artifact_fails(req, record, subjects, targets, unknown)
            if why:
                reasons.append(f"{key}: {why}")
                if why.startswith(PARTIAL_PREFIX):        # a relevant, current but incomplete output
                    partial.append({"kind": record["kind"], "id": record["id"]})
                continue
            matched.append({"kind": record["kind"], "id": record["id"]})
        return {"key": req["key"], "kind": req["kind"], "required": req["min_count"], "subject_refs": req["subject_refs"],
                "passed": len(matched) >= req["min_count"], "matched_refs": matched, "partial_refs": partial,
                "reasons": reasons, "unknown_refs": unknown}

    def _artifact_fails(self, req, record, subjects, targets, unknown):
        """The kind-specific conditions of task_handoff.md section 2 (None: the artifact meets them)."""
        kind, aid = record["kind"], record["id"]
        if kind == "model":
            model = self.state["models"].get(aid, {})
            if aid != "m0" and (model.get("fp_equivalence") or {}).get("equivalent") is not True:
                return "no FP32-equivalence record"
            return None
        if kind == "pool":
            pool = self.state["pools"][aid]
            if subjects["model"] and pool["quantizer"].get("model_version", "m0") not in subjects["model"]:
                return "built for another model version"
            if (targets & set(self.config["allocation_sites"])) - set(pool["sites"]):
                return "does not cover the task's targets"
            return None
        if kind == "cost_table":
            table = self.state["cost_tables"][aid]
            if req.get("methods") and table["method"] not in req["methods"]:
                return f"method {table['method']} not in {req['methods']}"
            if subjects["candidate"] and table.get("background_candidate_id") not in subjects["candidate"]:
                return "not conditioned on the requested background candidate"
            pools = [self.state["pools"][p] for p in subjects["pool"] if p in self.state["pools"]]
            if not pools:                    # completeness is defined by a pool, never by the returned table
                return "no pool defines the options it must price"
            if any(p["quantizer_id"] != table["quantizer_id"] for p in pools):
                return "measured for another quantizer than the requested pool"
            rows = {s: [c["id"] for c in p["sites"][s]] for p in pools for s in p["sites"] if s in targets}
            missing = sorted(s for s, ids in rows.items()
                             if s not in table["costs"] or any(table["costs"][s].get(i) is None for i in ids))
            if missing:
                if req["coverage_policy"] == "REQUIRE_KNOWN":
                    return f"{PARTIAL_PREFIX}{len(missing)} site(s) without known costs, e.g. {missing[:2]}"
                unknown.append({"kind": "cost_table", "id": aid})
            return None
        if kind == "candidate":
            candidate = self.state["candidates"][aid]
            found = candidate.get("found_by", [])
            if subjects["pool"] and candidate.get("pool_id") not in subjects["pool"] and \
                    not any(f.get("pool_id") in subjects["pool"] for f in found):
                return "not found with the requested pool"
            if subjects["cost_table"] and not any(f.get("cost_table_id") in subjects["cost_table"] for f in found):
                return "not found with the requested cost table"
            if not validate_allocation(candidate["problem"], candidate["allocation"])["valid"]:
                return "violates the hard constraints"
            return None
        if kind == "validation":
            candidate = self.state["candidates"].get(record.get("candidate_id"), {})
            quality = candidate.get("quality") or {}
            if subjects["candidate"] and record.get("candidate_id") not in subjects["candidate"]:
                return "measures another candidate"
            report = candidate.get("compile_report") or {}
            if report.get("verified") is not True:
                return "the candidate has no verified execution artifact"
            if self.state["execution_mode"] == "REAL" and \
                    report.get("backend") != self.config.get("execution_backend", "ONNX_MLIR_NATIVE"):
                return "compiled for another backend"
            if quality.get("dataset_id") != self.config["datasets"]["validation"]["id"] or \
                    quality.get("metric") != self.config["metric"]:
                return "not the fixed validation split / metric"
            if self.config.get("quality_route_mode") and quality.get("route_mode") != self.config["quality_route_mode"]:
                return "measured with another route mode"
            return None
        if kind == "preview":
            if subjects["pool"] and not any(self.state["pools"].get(p, {}).get("quantizer_id") == aid
                                            for p in subjects["pool"]):
                return "a preview of another quantizer than the requested pools"
            return None
        if kind == "evidence":
            if record.get("action") not in req["actions"]:
                return f"produced by {record.get('action')}, not {req['actions']}"
            if subjects["pool"] and record.get("pool_id") not in subjects["pool"]:
                return "not bound to the requested pool"
            if subjects["candidate"] and not set(record.get("candidate_ids", ())) & subjects["candidate"]:
                return "not bound to the requested candidate"
            return None
        return "unknown kind"

    def _completion_checks(self, task, offered):
        return [self._check_requirement(task, req, offered) for req in task["task_spec"]["expected_outputs"]]

    def _task_outputs(self, task_id):
        """Every artifact this task or its subtasks committed, in commit order."""
        owned = [r for r in self.state["artifacts"].values() if self._owned(r, task_id)]
        owned.sort(key=lambda r: min(p["step"] for p in r["producers"]))
        return [{"kind": r["kind"], "id": r["id"]} for r in owned]

    def _task_view(self, task):
        view = {"parent_task_id": task.get("parent_task_id"), "steps_used": task["steps"], "max_steps": task["max_steps"],
                "delegated_action": task.get("delegated_action"), "request": None}
        if task.get("task_spec") is None:
            return view
        outputs = self._task_outputs(task["id"])
        offered = outputs + [r for r in task["task_spec"]["input_refs"] if r not in outputs]
        view.update(
            request={"task_spec": task["task_spec"], "authorized": {
                "targets": task["targets"], "granted_budget": self.budget.grants[task["grant"]]["limits"],
                "max_steps": task["max_steps"], "version_policy": task["version_policy"],
                "versions_at_start": task["versions_at_start"], "request_ref": task["request_ref"]}},
            outputs=[{**r, "current": self._artifact_current(self.state["artifacts"][ref_key(r)])} for r in outputs[-64:]],
            completion_preview=[{k: c[k] for k in ("key", "kind", "passed", "required", "matched_refs", "partial_refs",
                                                   "unknown_refs")}
                                | {"reasons": c["reasons"][:3]} for c in self._completion_checks(task, offered)])
        return view

    def _child_results(self, task_id):
        out = []
        for result in self.state.get("task_results", {}).values():
            if result["parent_task_id"] != task_id:
                continue
            refs = [{**r, "current": self._artifact_current(self.state["artifacts"][ref_key(r)])
                     if ref_key(r) in self.state["artifacts"] else None} for r in result["output_refs"]]
            out.append({**{k: result[k] for k in ("task_id", "role", "delegated_action", "completion_status",
                                                  "termination_reason", "report_source", "unresolved_items",
                                                  "suggested_next_action", "report_ref", "finished_step")},
                        "output_refs": refs})
        return sorted(out, key=lambda r: r["finished_step"])

    def _check_report(self, task, report, checks):
        """An agent's RETURN: refs it delivers must be its own (or allowed inputs) and current; the status must
        be what the checks support."""
        spec = task["task_spec"]
        inputs = {ref_key(r) for r in spec["input_refs"]}
        reuse = {r["kind"] for r in spec["expected_outputs"] if r["reuse_policy"] == "ALLOW_INPUT"}
        for ref in report["output_refs"]:
            key = ref_key(ref)
            record = self.state["artifacts"].get(key)
            if record is None:
                raise ContractError("INVALID_TASK_OUTPUT", f"{key} is not a registered artifact")
            if not self._owned(record, task["id"]) and not (key in inputs and ref["kind"] in reuse):
                raise ContractError("INVALID_TASK_OUTPUT", f"{key} was not produced by this task or its subtasks")
            if not self._artifact_current(record):
                raise ContractError("STALE_CONTEXT", f"{key} belongs to an earlier model or context")
        for ref in [r for item in report["unresolved_items"] for r in item["refs"]] + \
                ((report["suggested_next_action"] or {}).get("refs") or []):
            if ref_key(ref) not in self.state["artifacts"]:
                raise ContractError("INVALID_TASK_OUTPUT", f"{ref_key(ref)} is not a registered artifact")
        nxt = report["suggested_next_action"]
        parent_role = self.state["task_stack"][-2]["role"]
        if nxt is not None and nxt["action"] not in self.role_actions.get(parent_role, set()):
            raise ContractError("SCHEMA_INVALID", f"{nxt['action']} is not an action of the parent role {parent_role}")
        matched = any(c["matched_refs"] or c.get("partial_refs") for c in checks)    # complete or partial
        all_passed = all(c["passed"] for c in checks)
        blocking = any(i["severity"] == "BLOCKING" for i in report["unresolved_items"])
        status = report["completion_status"]
        if status == "COMPLETED":
            failing = [f"{c['key']} ({len(c['matched_refs'])}/{c['required']}: {'; '.join(c['reasons'][:2]) or 'no matching output'})"
                       for c in checks if not c["passed"]]
            if failing:
                raise ContractError("TASK_INCOMPLETE", f"Requirements not met: {', '.join(failing)}")
            if blocking:
                raise ContractError("TASK_INCOMPLETE", "A BLOCKING unresolved item contradicts COMPLETED")
            cited = {ref_key(r) for item in report["unresolved_items"] for r in item["refs"]}
            silent = [ref_key(r) for c in checks for r in c["unknown_refs"] if ref_key(r) not in cited]
            if silent:
                raise ContractError("TASK_INCOMPLETE", f"Unknown costs in {silent} must be listed as a LIMITATION")
        elif status == "PARTIAL":
            if all_passed and not blocking:
                raise ContractError("TASK_STATUS_INVALID", "Every requirement is met: report COMPLETED")
            if not matched:
                raise ContractError("TASK_STATUS_INVALID", "No required output is delivered: report BLOCKED")
        else:
            if matched:
                raise ContractError("TASK_STATUS_INVALID", "A required output is delivered: report PARTIAL")
            if not blocking:
                raise ContractError("TASK_STATUS_INVALID", "BLOCKED needs at least one BLOCKING unresolved item")

    def _task_errors(self, task):
        """Rejected actions of the task, as LIMITATION items of a Runtime-written report (distinct codes)."""
        items, seen = [], set()
        for event in self.state["events"]:
            if event.get("task_id") != task["id"] or event.get("status") != "REJECTED" or not event.get("action"):
                continue
            code = str(event.get("error") or "TOOL_FAILED")
            code = code if code.replace("_", "").isalnum() and code.isupper() and code[0].isalpha() else "TOOL_FAILED"
            if code in seen:
                continue
            seen.add(code)
            message = f"{event['action']} was rejected: {(event.get('result') or {}).get('message', '')}"
            items.append({"code": code[:64], "severity": "LIMITATION", "message": message[:1000], "refs": []})
        return items[-5:]

    def _finalize(self, task, report, *, source, termination):
        """The one end of every subtask (RETURN, local limit, LLM budget, hard stop): completion checks, the
        immutable TaskResult, its indexes, the grant's settlement and the pop. Agent reports are checked;
        Runtime reports are written from the same checks, without any LLM call."""
        if task is not self.current_task or len(self.state["task_stack"]) < 2:
            raise ContractError("UNSUPPORTED_ACTION", "Only the innermost subtask can be finalized")
        spec = task.get("task_spec") or {"input_refs": [], "expected_outputs": []}
        task = {**task, "task_spec": spec}
        # an unsettled request (a hold in this grant, or a child grant left open) keeps the grant open
        held = bool(self.budget.holds and any(v["grant"] == task["grant"] for v in self.budget.holds.values())) or \
            any(self.budget.grants[task["grant"]]["reserved"].values())
        if source == "AGENT":
            if held:
                raise ContractError("PENDING_TOOL_RECONCILIATION", "A request of this task is still in flight")
            checks = self._completion_checks(task, report["output_refs"])
            self._check_report(task, report, checks)
        else:
            outputs = self._task_outputs(task["id"])
            offered = outputs + [r for r in spec["input_refs"] if r not in outputs]
            checks = self._completion_checks(task, offered)
            report = report_from_checks(checks, termination=termination, extra_items=self._task_errors(task),
                                        summary_prefix=f"Runtime report ({termination}). ")
        provenance = []
        for ref in report["output_refs"]:
            record = self.state["artifacts"][ref_key(ref)]
            own = [p for p in record["producers"]
                   if p["task_id"] == task["id"] or task["id"] in self.state["task_lineage"].get(p["task_id"], [])]
            provenance.append({"ref": ref, "producers": own, "reused_input": not own, "versions": record.get("versions"),
                               "content_ref": ref["id"] if ref["kind"] in ("validation", "evidence") else None})
        children = [{k: r[k] for k in ("task_id", "report_ref", "completion_status")} for r in self._child_results(task["id"])]
        result = {**report, "task_id": task["id"], "parent_task_id": task.get("parent_task_id"), "role": task["role"],
                  "delegated_action": task.get("delegated_action"), "request_ref": task.get("request_ref"),
                  "report_source": source, "termination_reason": termination, "completion_checks": checks,
                  "output_provenance": provenance, "versions_at_start": task.get("versions_at_start"),
                  "versions_at_end": self._context_versions(),
                  "resource_usage": copy.deepcopy(self.budget.grants[task["grant"]]["used"]),
                  "usage_uncertain": held, "steps_used": task["steps"], "child_task_results": children}
        if task.get("llm_top_up_micro_usd"):
            result["llm_top_up_micro_usd"] = task["llm_top_up_micro_usd"]
        ref = self.store.put(result)
        self.state["task_results"][task["id"]] = {
            **{k: result[k] for k in ("task_id", "parent_task_id", "role", "delegated_action", "completion_status",
                                      "termination_reason", "report_source", "output_refs", "unresolved_items",
                                      "suggested_next_action")},
            "report_ref": ref, "finished_step": self.state["steps"]}
        self.state["evidence_index"][f"task_result:{task['id']}"] = {
            "ref": ref, "action": "TASK_RESULT", "role": task["role"], "task_id": task["id"], "step": self.state["steps"],
            "summary": {"completion_status": result["completion_status"], "termination_reason": termination,
                        "outputs": len(result["output_refs"]),
                        "unresolved": [i["code"] for i in result["unresolved_items"]][:8]},
            "fields": sorted(result), "versions": copy.deepcopy(self.state["versions"]),
            "pool_id": None, "quantizer_id": None}
        if not held:                       # an unsettled request keeps its grant open (usage_uncertain)
            self.budget.close(task["grant"])
        self.state["task_stack"].pop()
        return ref, result

    def _register_preview_candidate(self, solution, result, proposal, role):
        """0.42 preview_candidates: a preview's MILP allocation (its pool and SQNR table at the hard constraints) is
        registered as a candidate, checked like a SOLVE_MILP result: compile and validate it without a search."""
        problem = solution.get("problem")
        if not isinstance(problem, dict) or not isinstance((solution.get("solution") or {}).get("allocation"), dict):
            raise ContractError("TOOL_RESULT_INVALID", "A preview solution needs its problem and allocation")
        if problem["constraints"] != self.config["constraints"]:
            raise ContractError("INVALID_ALLOCATION", "The preview changed the global hard constraints")
        origin = self._check_search_problem({"pool_id": result.get("pool_id"), "cost_table_id": result["table_id"]},
                                            problem)
        try:
            candidate_id, new = self._register_allocation(solution["solution"], problem, {**origin, "via": "PREVIEW_POOL"},
                                                          "PREVIEW_POOL")
        except ContractError as exc:           # e.g. a task scoped to fewer sites: the preview stands, no candidate
            return {"candidate_not_registered": f"{exc.code}: {exc}"[:200]}
        self._record_artifact("candidate", candidate_id, proposal, role)
        return {"candidate_id": candidate_id, "new_candidate": new}

    def _register_allocation(self, solution, problem, origin, action):
        allocation = solution["allocation"]
        if not validate_allocation(problem, allocation)["valid"]:
            raise ContractError("INVALID_ALLOCATION", "Search returned an infeasible allocation")
        if set(allocation) != set(self.config["allocation_sites"]):
            raise ContractError("INVALID_ALLOCATION", "Global allocation must cover every configured site")
        if set(allocation) - set(self.current_task["targets"]):
            raise ContractError("TARGET_OUT_OF_SCOPE", "Search returned sites outside the task scope")
        identity = {"allocation": allocation, "versions": self.state["versions"]}
        if origin:                    # the same formats under another quantizer are another configuration
            identity["quantizer_id"] = origin["quantizer_id"]
        candidate_id = f"cfg:{digest(identity)[:20]}"
        existing = self.state["candidates"].get(candidate_id)
        is_new = existing is None
        if is_new:
            existing = self.state["candidates"][candidate_id] = {
                "allocation": allocation, "problem": problem,
                "versions": copy.deepcopy(self.state["versions"]),
                "search_report": {**{k: v for k, v in solution.items() if k not in ("problem", "solutions")},
                                  "backend": problem.get("backend"), "action": action},
                "execution_mode": self.state["execution_mode"],
            }
            if origin:
                existing.update(pool_id=origin["pool_id"], quantizer_id=origin["quantizer_id"])
        if origin:
            existing.setdefault("found_by", []).append({**origin, "backend": problem.get("backend")})
        return candidate_id, is_new

    def _read_evidence(self, args):
        """The content of one tool evidence, optionally restricted to some sites / fields, with its source."""
        name = args.get("name")
        if set(args) - {"name", "sites", "fields"} or not isinstance(name, str):
            raise ContractError("SCHEMA_INVALID", "READ_EVIDENCE takes name, sites and fields")
        entry = self.state.get("evidence_index", {}).get(name)
        if entry is None:
            raise ContractError("INVALID_TARGET", f"No evidence named {name}; see evidence_index")
        content = self.store.get(entry["ref"])
        sites, fields = args.get("sites"), args.get("fields")
        for value, label in ((sites, "sites"), (fields, "fields")):
            if value is not None and (not isinstance(value, list) or not all(isinstance(v, str) for v in value)):
                raise ContractError("SCHEMA_INVALID", f"{label} must be a list of strings")
        if isinstance(content.get("sites"), dict):
            rows = {s: r for s, r in content["sites"].items() if sites is None or s in sites}
            if fields is not None:
                rows = {s: {k: v for k, v in r.items() if k in fields} for s, r in rows.items()}
            content = {**{k: v for k, v in content.items()
                          if k != "sites" and (fields is None or k in fields or k == "definitions")}, "sites": rows}
        elif fields is not None:
            content = {k: v for k, v in content.items() if k in fields}
        source = {**{k: entry.get(k) for k in ("action", "role", "task_id", "step", "versions", "pool_id",
                                               "quantizer_id")}, "current": self._evidence_current(entry)}
        answer = {"status": "SUCCESS", "evidence_name": name, "source": source, "content": content}
        # the content alone within EVIDENCE_READ_LIMIT (as before); with a tool-result limit (COMPACT) the whole
        # answer as sent, so that a successful read always delivers the content it reports
        size, total = len(json.dumps(content)), len(json.dumps(answer))
        tool_limit = self.context["max_tool_result_characters"]
        if size > EVIDENCE_READ_LIMIT or (tool_limit is not None and total > tool_limit):
            limit = EVIDENCE_READ_LIMIT if size > EVIDENCE_READ_LIMIT else tool_limit
            raise ContractError("EVIDENCE_TOO_LARGE", self._evidence_too_large(name, entry, content, size, total, limit))
        return answer

    @staticmethod
    def _evidence_too_large(name, entry, content, size, total, limit):
        """A refusal the agent can act on: how far over, which rows are selected and about how many fit."""
        text = (f"the answer would be {total} characters (content {size}, source and envelope {total - size}); "
                f"the limit is {limit}. ")
        rows = content.get("sites") if isinstance(content.get("sites"), dict) else None
        if rows:
            widths = sorted(len(json.dumps(k)) + len(json.dumps(r)) + 4 for k, r in rows.items())
            room, fit = limit - (total - sum(widths)), 0
            for width in widths:
                if room < width:
                    break
                room, fit = room - width, fit + 1
            text += (f"{len(rows)} site rows are selected (largest {widths[-1]} characters); about {fit} of the "
                     "smallest fit: pass fewer sites or fields, or page the rows with READ_CONTEXT {resource: "
                     f"evidence_index, id: {name}}}. ")
            if fit == 0:
                text += "Not even one row fits with these fields: select fewer fields. "
        else:
            text += "Select fewer fields. "
        return text + f"Available fields: {entry.get('fields')}. The complete evidence stays in the store ({entry['ref']})."

    def _evidence_current(self, entry):
        """True / False: measured on the current model, graph and calibration versions; None: unknown (migrated)."""
        return None if entry.get("versions") is None else entry["versions"] == self.state["versions"]

    @staticmethod
    def _migrated_evidence_index(state):
        """States written before evidence_index: rebuild it from the events that produced the evidence."""
        index = {}
        for event in state["events"]:
            result = event.get("result") or {}
            name = result.get("evidence_name")
            if event.get("status") == "SUCCESS" and name in state.get("evidence", {}):
                index[name] = {"ref": state["evidence"][name], "action": event.get("action"), "role": event.get("role"),
                               "task_id": event.get("task_id"), "step": event.get("step_id"),
                               "summary": result.get("summary"), "fields": sorted(result), "versions": None,
                               "pool_id": result.get("pool_id"), "quantizer_id": result.get("quantizer_id"),
                               "migrated": True}
        return index

    def _check_route_context(self, table):
        """MoE: a table measured against other FP32 reference routes than the experiment's is stale."""
        reference = self.config.get("route_reference")
        if reference and (table.get("route_context") or {}).get("reference_routes_sha256") != reference:
            raise ContractError("ROUTE_CONTEXT_MISMATCH", "The cost table was measured against other reference routes "
                                                          "than the experiment's; rebuild it")

    def _check_search_problem(self, result, problem):
        """A search over a registered pool and table must have solved exactly the problem they define."""
        if "cost_table_id" not in result and "pool_id" not in result:
            if self.state["execution_mode"] == "REAL":
                raise ContractError("TOOL_RESULT_INVALID", "Real searches must name their pool and cost table")
            return None
        pool = self.state["pools"].get(result.get("pool_id"))
        table = self.state["cost_tables"].get(result.get("cost_table_id"))
        if pool is None or table is None:
            raise ContractError("TOOL_RESULT_INVALID", "Search used an unregistered pool or cost table")
        self._check_route_context(table)
        expected = build_problem(pool, table, self.config["constraints"], backend=problem.get("backend"),
                                 time_limit_seconds=problem.get("time_limit_seconds"),
                                 exclude_allocations=problem.get("exclude_allocations", []),
                                 options={k: problem[k] for k in SOLVER_OPTIONS if k in problem})
        if digest(expected) != digest(problem):
            raise ContractError("TOOL_RESULT_INVALID", "Search problem differs from the registered pool and cost table")
        return {"pool_id": pool["pool_id"], "cost_table_id": table["table_id"], "method": table["method"],
                "quantizer_id": pool["quantizer_id"]}

    def execute(self, role: str, proposal: dict) -> dict:
        # Replay only identical committed requests, before charging another step.
        try:
            proposal_hash = digest({"role": role, "proposal": proposal})
        except (ValueError, TypeError):
            proposal_hash = None
        action_id = proposal.get("action_id") if isinstance(proposal, dict) else None
        previous = self.state["committed_actions"].get(action_id) if isinstance(action_id, str) else None
        if previous is not None and proposal_hash is not None and previous["proposal_hash"] == proposal_hash:
            return copy.deepcopy(previous["result"])
        if self.state["status"] != "ACTIVE":
            raise ContractError("RUN_STOPPED", "Run has ended")
        if self.state["steps"] >= self.config["budgets"]["max_agent_steps"]:
            self.hard_stop("MAX_STEPS")
            raise ContractError("BUDGET_EXCEEDED", "Global proposal budget exhausted")
        if self.elapsed_before + time.monotonic() - self.started >= self.config["budgets"]["max_walltime_seconds"]:
            self.hard_stop("WALLTIME")
            raise ContractError("BUDGET_EXCEEDED", "Experiment wall-clock budget exhausted")
        self.state["steps"] += 1
        self.current_task["steps"] += 1
        event = {"step_id": self.state["steps"], "role": role, "task_id": self.current_task["id"],
                 "action_id": action_id, "action": proposal.get("action") if isinstance(proposal, dict) else None,
                 "proposal_ref": None, "state_hash_before": digest(self.state)}
        if isinstance(proposal, dict):
            event["request_key"] = request_key(proposal)      # a later success of the same request resolves a failure
        before = copy.deepcopy(self.state)
        grants_before = copy.deepcopy(self.budget.grants)
        original = proposal
        try:
            if previous is not None:
                raise ContractError("ACTION_ID_CONFLICT", "Cannot reuse an action id for another request")
            if role != self.current_task["role"]:
                raise ContractError("ROLE_MISMATCH", "Action role differs from the scheduled task")
            proposal, scope = self._expand_scope(proposal)     # the original proposal stays the replay key
            if isinstance(proposal, dict) and proposal.get("action") in ("REQUEST_COMPILE", "FULL_EVAL") and \
                    proposal.get("targets") and isinstance(proposal.get("arguments"), dict) and \
                    set(proposal["targets"]) == {proposal["arguments"].get("candidate_id")}:
                proposal = {**proposal, "targets": []}    # these tools act on the candidate, never on sites
            validate_action(role, proposal, self.targets, self.role_actions)
            event["proposal_ref"] = self.store.put(original)
            if scope is not None:
                event["target_scope"] = scope
            if self.current_task["steps"] > self.current_task["max_steps"] and proposal["action"] != "RETURN":
                raise ContractError("LOCAL_STEP_LIMIT", "Local proposal budget exhausted")
            if set(proposal["targets"]) - set(self.current_task["targets"]):
                raise ContractError("TARGET_OUT_OF_SCOPE", "Action exceeds the delegated task's targets")
            proposal = {**proposal, "evidence_refs": self._evidence_refs(proposal["evidence_refs"])}
            if proposal["action"] not in self.allowed_actions():
                if getattr(self.tools.get(proposal["action"]), "commit", None) == "model":
                    self._check_version_change(before_run=True)
                raise ContractError("UNSUPPORTED_ACTION", "Action is unavailable with current capabilities or budget")
            if (role, proposal["action"]) in self.delegations:
                result = self._delegate(role, proposal)
            elif proposal["action"] in CONTROLS:
                result = self._control(proposal["action"], proposal)
            else:
                result = self._run_tool(role, proposal)
            result_ref = self.store.put(result)
            event.update(status="SUCCESS", result=result, result_ref=result_ref)
            self.state["committed_actions"][action_id] = {"proposal_hash": proposal_hash, "result": result}
        except Exception as exc:
            dispatched = self.state["pending_action"] is not None
            self.state = before
            if not dispatched:
                self.budget.grants = grants_before
            result = {"status": "REJECTED", "error": getattr(exc, "code", "TOOL_FAILED"), "message": str(exc)}
            event.update(status="REJECTED", error=result["error"], result=result,
                         versions=copy.deepcopy(self.state["versions"]), request=request_brief(original))
            if event["proposal_ref"] is None and isinstance(original, dict):
                try:                                     # rejected before validation: still kept for task_failures
                    event["proposal_ref"] = self.store.put(original)
                except Exception:
                    pass
            if previous is None and isinstance(action_id, str) and proposal_hash is not None:
                self.state["committed_actions"][action_id] = {"proposal_hash": proposal_hash, "result": result}
        self.state["pending_action"] = None
        event["resource_usage_total"] = copy.deepcopy(self.budget.grants["global"]["used"])
        event["tool_seconds_total"] = self.state.get("tool_seconds_total", 0)
        self.state["events"].append(event)
        self._save()
        return result

    def hard_stop(self, reason, detail=None):
        """Innermost subtask first: each gets its Runtime-written TaskResult (no LLM call), so that a parent's
        report can cite its children's; no parent agent is resumed. detail: e.g. the sizes of a request that did
        not fit (CONTEXT_BUDGET_EXCEEDED)."""
        while len(self.state["task_stack"]) > 1:
            task = self.current_task
            ref, result = self._finalize(task, None, source="RUNTIME", termination=reason)
            self.state["events"].append({"status": reason, "task_id": task["id"], "role": task["role"],
                                         "result": {"status": "TASK_ENDED", "error": reason, "task_id": task["id"],
                                                    "role": task["role"], "task_result_ref": ref,
                                                    "completion_status": result["completion_status"]}})
        if detail is not None:
            self.state["events"].append({"status": reason, "task_id": "coordinator", "role": "coordinator",
                                         "result": {"status": "RUN_ENDED", "error": reason}, "detail": detail})
        self.state["status"] = reason
        self._save()

    def attach(self, backend):
        """Bind a backend to this run (Runtime.run does it first): its context settings, the action ids already
        committed (a resumed backend never reuses one) and the role prompts; then every tool call that a resumed
        history still waits on gets its result: the committed one again (a replay, no step), or, for the current
        task's proposal that the interruption kept from executing, its execution now."""
        if not hasattr(backend, "bind_context"):
            return
        try:
            backend.bind_context(self.context, store=self.store, committed_ids=list(self.state["committed_actions"]),
                                 prompts={role: self._prompt(role) for role in self.role_actions})
            for role, task_id, proposal in backend.pending_proposals():
                self._settle_pending(backend, role, task_id, proposal)
        except Exception:
            self.hard_stop("BACKEND_FAILED")
            raise

    def _settle_pending(self, backend, role, task_id, proposal):
        previous = self.state["committed_actions"].get(proposal.get("action_id"))
        task = self.current_task
        if previous is not None and previous["proposal_hash"] == digest({"role": role, "proposal": proposal}):
            result = self.execute(role, proposal)                # the committed result, no step
        elif (previous is None and self.state["status"] == "ACTIVE" and task["id"] == task_id
              and task["role"] == role):
            result = self.execute(role, proposal)                # proposed, never executed: executed now
        else:
            result = {"status": "NOT_EXECUTED", "error": "INTERRUPTED",
                      "message": "the run was interrupted after this action was proposed; it was not executed. "
                                 "The latest observation is current."}
        backend.record_result(role, proposal, self._reply(proposal, result), task_id=task_id)

    def _reply(self, proposal, result):
        """The tool result the backend records: tool_reply of the result, citing its stored copy."""
        action_id = proposal.get("action_id")
        ref = None if action_id is None else next(
            (e.get("result_ref") for e in reversed(self.state["events"]) if e.get("action_id") == action_id), None)
        return self.tool_reply(result, ref, proposal.get("action"))

    def run(self, backend):
        self.attach(backend)             # the backend assembles requests with the run's context settings
        self._diagnose_at_start()
        while self.state["status"] == "ACTIVE":
            if self.state["steps"] >= self.config["budgets"]["max_agent_steps"]:
                self.hard_stop("MAX_STEPS")
                break
            if self.elapsed_before + time.monotonic() - self.started >= self.config["budgets"]["max_walltime_seconds"]:
                self.hard_stop("WALLTIME")
                break
            task = self.current_task
            if task["steps"] >= task["max_steps"] and len(self.state["task_stack"]) > 1:
                self._end_task(task, "LOCAL_STEP_LIMIT")
                continue
            try:
                observation = self.observation()
            except ContractError as exc:
                if exc.code != "CONTEXT_BUDGET_EXCEEDED":
                    raise
                if not self._context_exceeded(task, exc):
                    break
                continue
            try:
                proposal = backend.propose(task["role"], observation)
            except Exception as exc:
                if getattr(exc, "code", None) == "CONTEXT_BUDGET_EXCEEDED":    # nothing was sent or charged
                    if not self._context_exceeded(task, exc):
                        break
                    continue
                if getattr(exc, "observation_recorded", False):
                    self._record_invalid_reply(exc)
                    continue
                if getattr(exc, "code", None) == "BUDGET_DENIED" and len(self.state["task_stack"]) > 1:
                    self._end_task(task, "LLM_BUDGET_EXHAUSTED")      # the subtask's own LLM grant ran out
                    continue
                if getattr(exc, "code", None) in {"BUDGET_EXCEEDED", "BUDGET_DENIED"}:
                    self.hard_stop("LLM_BUDGET_EXHAUSTED")
                    break
                self.hard_stop("BACKEND_FAILED")
                raise
            result = self.execute(task["role"], proposal)
            if hasattr(backend, "record_result"):
                try:
                    # The backend keeps one history per (role, task); the result goes to the task that asked.
                    backend.record_result(task["role"], proposal, self._reply(proposal, result), task_id=task["id"])
                except Exception:
                    self.hard_stop("BACKEND_FAILED")
                    raise
        return self.report()

    def _end_task(self, task, reason, detail=None):
        """A subtask that cannot continue returns to its parent with a Runtime-written TaskResult (the same
        completion checks as a RETURN, no LLM call); the parent sees it in child_task_results."""
        ref, result = self._finalize(task, None, source="RUNTIME", termination=reason)
        event = {"status": reason, "task_id": task["id"], "role": task["role"],
                 "result": {"status": "TASK_ENDED", "error": reason, "task_id": task["id"], "role": task["role"],
                            "task_result_ref": ref, "completion_status": result["completion_status"]}}
        if detail is not None:
            event["detail"] = detail
        self.state["events"].append(event)
        self._save()

    def _context_exceeded(self, task, exc):
        """CONTEXT_BUDGET_EXCEEDED (observation or request): a subtask ends with its Runtime report, the root task
        stops the run; nothing is sent. Returns whether the run continues."""
        detail = getattr(exc, "detail", None)
        if len(self.state["task_stack"]) > 1:
            self._end_task(task, "CONTEXT_BUDGET_EXCEEDED", detail)
            return True
        self.hard_stop("CONTEXT_BUDGET_EXCEEDED", detail)
        return False

    def _record_invalid_reply(self, exc):
        """A reply without one valid submit_action call is a rejected proposal: it uses a step."""
        self.state["steps"] += 1
        self.current_task["steps"] += 1
        result = {"status": "REJECTED", "error": getattr(exc, "code", "PROTOCOL_ERROR"), "message": str(exc)}
        self.state["events"].append({"step_id": self.state["steps"], "role": self.current_task["role"],
                                     "task_id": self.current_task["id"], "action_id": None, "action": None,
                                     "status": "REJECTED", "error": result["error"], "result": result,
                                     "resource_usage_total": copy.deepcopy(self.budget.grants["global"]["used"])})
        self._save()

    def _llm_by_role(self):
        out = {}
        for call in self.state.get("llm_calls", []):
            row = out.setdefault(call["role"], {"requests": 0, "charged_micro_usd": 0, "prompt_tokens": 0,
                                                "completion_tokens": 0, "unreported": 0})
            row["requests"] += 1
            row["charged_micro_usd"] += call["charged_micro_usd"] or 0
            for key in ("prompt_tokens", "completion_tokens"):
                if isinstance(call.get(key), int):
                    row[key] += call[key]
            row["unreported"] += call.get("usage_status") != "REPORTED"
            if isinstance(call.get("input_characters"), int):
                row.setdefault("input_characters", []).append(call["input_characters"])
        for row in out.values():                # request sizes as sent (after any context reduction)
            sizes = sorted(row.pop("input_characters", []))
            if sizes:
                row["request_characters"] = {"median": sizes[len(sizes) // 2],
                                             "p90": sizes[min(len(sizes) - 1, math.ceil(0.9 * len(sizes)) - 1)],
                                             "max": sizes[-1]}
        return out

    def report(self):
        candidate = self.state["candidates"].get(self.state["incumbent"])
        report = {"status": self.state["status"], "execution_mode": self.state["execution_mode"],
                  "model": self.state["model"], "incumbent": self.state["incumbent"],
                  "quality": candidate.get("quality") if candidate else None,
                  "steps": self.state["steps"], "resources": self.budget.grants["global"]["used"],
                  "variant": self.variant, "llm_by_role": self._llm_by_role(),
                  "context": {"version": CONTEXT_VERSION, "mode": self.context["mode"],
                              "history_mode": self.context["history_mode"]},
                  "heldout_test_evaluated": False, "elapsed_seconds": self.state["elapsed_seconds"]}
        self.store.write("evaluation_report.json", report)
        return report
