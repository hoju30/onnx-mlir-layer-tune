"""agentic-mpq-context/1: what the LLM sees, bounded (shared/context_budget.md).

* ``resolve_settings``: FULL (the earlier observation and append-only history, the control) or COMPACT.
* ``TokenEstimator`` / ``measure_request`` (ContextSizer): the final request's characters per block, with the
  character-based token estimate that ``live.LLMLedger`` reserves with (same estimator, same version).
* ``ContextReader``: READ_CONTEXT, paged and filtered reads of registered pools, cost tables, candidates, the
  evidence index, task results, target scopes and the task's rejected actions (task_failures), with cursors bound
  to the query and the index / object; an answer is never larger than the tool-result limit.
* ``project`` (ContextProjector): the COMPACT observation: catalog pages with total_count / has_more /
  next_cursor, coverage summaries, a target scope ref instead of long site lists, and the task's failures
  (decision memory that does not depend on the bounded history).
* ``HistoryManager``: one (role, task) conversation; the request view is the whole history (APPEND_ONLY, still
  refused over a COMPACT request limit) or a bounded view (BOUNDED: role rules, a program-generated work record,
  recent complete turns, latest observation).

Only what the LLM sees is reduced. Solvers and tools read the complete committed state; nothing here writes a
measurement or changes a task's scope.
"""
from __future__ import annotations

import base64
import collections
import copy
from dataclasses import dataclass
import json
import math

from .contracts import ContractError, digest

NUMBER_FORMAT_ROLES = ("coordinator", "quantization_policy")    # who sees number_formats (who picks formats)

CONTEXT_VERSION = "agentic-mpq-context/1"
MODES = ("FULL", "COMPACT")
HISTORY_MODES = ("APPEND_ONLY", "BOUNDED")
LIMITS = ("max_request_characters", "max_observation_characters", "max_tool_result_characters",
          "max_completed_turns", "max_catalog_items", "max_query_items")
# first engineering values (context_budget.md section 7), not a model's context window
COMPACT_DEFAULTS = {"version": CONTEXT_VERSION, "mode": "COMPACT", "history_mode": "BOUNDED",
                    "max_request_characters": 96_000, "max_observation_characters": 36_000,
                    "max_tool_result_characters": 12_000, "max_completed_turns": 6, "max_catalog_items": 16,
                    "max_query_items": 64}
# runs without a context section (all runs before agentic-mpq-context/1): the earlier observation and history
LEGACY_FULL = {"version": CONTEXT_VERSION, "mode": "FULL", "history_mode": "APPEND_ONLY",
               "max_request_characters": None, "max_observation_characters": None, "max_tool_result_characters": None,
               "max_completed_turns": None, "max_catalog_items": 16, "max_query_items": 64}
FULL_READ_LIMIT = 20_000        # characters of one read answer without a tool-result limit (= EVIDENCE_READ_LIMIT)
READ_RESOURCES = ("cost_tables", "candidate_pools", "candidates", "evidence_index", "task_results", "targets",
                  "task_failures")
FAILURE_CATALOG_ITEMS = 8       # task_failures shown in a COMPACT observation (the rest: READ_CONTEXT)
WORK_RECORD_MARKER = "\n\n[WORK RECORD agentic-mpq-context/1]\n"


class ContextBudgetError(ContractError):
    """CONTEXT_BUDGET_EXCEEDED with the block sizes and limits that did not fit."""

    def __init__(self, message: str, detail: dict):
        super().__init__("CONTEXT_BUDGET_EXCEEDED", message)
        self.detail = detail


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError("CONFIG_INVALID", f"context.{name} must be a positive integer")
    return value


def resolve_settings(raw) -> dict:
    """The run's context settings. None (no context section): FULL, as every run before this version."""
    if raw is None:
        return dict(LEGACY_FULL)
    if not isinstance(raw, dict):
        raise ContractError("CONFIG_INVALID", "context must be an object")
    unknown = set(raw) - {"version", "mode", "history_mode", *LIMITS}
    if unknown:
        raise ContractError("CONFIG_INVALID", f"unknown context settings {sorted(unknown)}")
    if raw.get("version", CONTEXT_VERSION) != CONTEXT_VERSION:
        raise ContractError("CONFIG_INVALID", f"context.version must be {CONTEXT_VERSION}")
    mode = raw.get("mode")
    if mode not in MODES:
        raise ContractError("CONFIG_INVALID", f"context.mode must be one of {list(MODES)}")
    if mode == "FULL":
        if raw.get("history_mode", "APPEND_ONLY") != "APPEND_ONLY":
            raise ContractError("CONFIG_INVALID", "FULL keeps the append-only history (the control)")
        sized = [k for k in LIMITS[:4] if raw.get(k) is not None]
        if sized:
            raise ContractError("CONFIG_INVALID", f"FULL has no size limits; {sized} need COMPACT")
        out = dict(LEGACY_FULL)
        for key in ("max_catalog_items", "max_query_items"):
            if key in raw:
                out[key] = _positive_int(raw[key], key)
    else:
        out = {**COMPACT_DEFAULTS, **raw, "version": CONTEXT_VERSION}
        if out["history_mode"] not in HISTORY_MODES:
            raise ContractError("CONFIG_INVALID", f"context.history_mode must be one of {list(HISTORY_MODES)}")
        for key in LIMITS:
            _positive_int(out[key], key)
        if out["max_request_characters"] < 8_000:
            raise ContractError("CONFIG_INVALID", "context.max_request_characters below 8000 cannot hold the guides")
        for key in ("max_observation_characters", "max_tool_result_characters"):
            if out[key] >= out["max_request_characters"]:
                raise ContractError("CONFIG_INVALID", f"context.{key} must be below max_request_characters")
    if out["max_catalog_items"] > out["max_query_items"]:
        raise ContractError("CONFIG_INVALID", "context.max_catalog_items must not exceed max_query_items")
    return out


# ---------------------------------------------------------------------------------------------------------------
# ContextSizer
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenEstimator:
    """Characters / chars_per_token, plus a fixed protocol overhead for the reservation. Not a tokenizer: the
    ratio over-counts English JSON on purpose, and it is no estimate of the token saving of fewer characters."""
    chars_per_token: float = 2.0
    overhead_tokens: int = 2000

    @property
    def version(self) -> str:
        return f"char-ratio/1 chars_per_token={self.chars_per_token:g} overhead_tokens={self.overhead_tokens}"

    def tokens(self, characters: int) -> int:
        return math.ceil(characters / self.chars_per_token)

    def prompt_upper_bound(self, characters: int) -> int:
        return self.tokens(characters) + self.overhead_tokens


BLOCKS = ("system", "work_record", "earlier_observations", "observation", "assistant", "reasoning_details",
          "tool_results", "tools", "framing")


def measure_request(messages: list, tools: list, estimator: TokenEstimator | None = None) -> dict:
    """The size of a request exactly as the backend counts it: len(json.dumps(messages)) + len(json.dumps(tools)),
    split into blocks that add up to that total (framing: the separators and brackets of the lists)."""
    estimator = estimator or TokenEstimator()
    total = len(json.dumps(messages)) + len(json.dumps(tools))
    blocks = dict.fromkeys(BLOCKS, 0)
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=None)
    for i, message in enumerate(messages):
        size = len(json.dumps(message))
        role = message.get("role")
        if role == "system":
            content = message.get("content")
            if isinstance(content, str) and WORK_RECORD_MARKER in content:
                record = len(json.dumps(content)) - len(json.dumps(content.split(WORK_RECORD_MARKER, 1)[0]))
                blocks["work_record"] += record
                size -= record
            blocks["system"] += size
        elif role == "user":
            blocks["observation" if i == last_user else "earlier_observations"] += size
        elif role == "assistant":
            reasoning = 0
            if "reasoning_details" in message:
                reasoning = size - len(json.dumps({k: v for k, v in message.items() if k != "reasoning_details"}))
            blocks["reasoning_details"] += reasoning
            blocks["assistant"] += size - reasoning
        else:
            blocks["tool_results"] += size
    blocks["tools"] = len(json.dumps(tools))
    blocks["framing"] = total - sum(v for k, v in blocks.items() if k != "framing")
    return {"estimator": estimator.version, "total_characters": total, "estimated_tokens": estimator.tokens(total),
            "messages": len(messages), "blocks": blocks,
            "block_tokens": {k: estimator.tokens(v) for k, v in blocks.items()}}


# ---------------------------------------------------------------------------------------------------------------
# summaries shared by the COMPACT view and READ_CONTEXT
# ---------------------------------------------------------------------------------------------------------------
def current_objects(rt):
    """The current model version's pools, cost tables and candidates (the ones tools can use)."""
    state = rt.state
    current = state["versions"]["model"]
    pools = {pid: p for pid, p in state["pools"].items() if p["quantizer"].get("model_version", "m0") == current}
    quantizers = {p["quantizer_id"] for p in pools.values()}
    tables = {tid: t for tid, t in state["cost_tables"].items() if t["quantizer_id"] in quantizers}
    candidates = {cid: c for cid, c in state["candidates"].items() if c["versions"] == state["versions"]}
    return pools, tables, candidates


def _task_pool_subjects(task):
    spec = task.get("task_spec") or {}
    return [r["id"] for req in spec.get("expected_outputs", []) if req["kind"] == "cost_table"
            for r in req["subject_refs"] if r["kind"] == "pool"]


def coverage_pool(rt, table, pools):
    """The pool a table's coverage is counted against: one the task binds, else the active pool, else the first
    current pool of the table's quantizer (None: no current pool prices it)."""
    same = {pid: p for pid, p in pools.items() if p["quantizer_id"] == table["quantizer_id"]}
    for pid in _task_pool_subjects(rt.current_task) + [rt.state["active_pool"]] + sorted(same):
        if pid in same:
            return same[pid]
    return None


def table_coverage(table, pool, targets):
    """Options of the pool's sites on the task's targets: known values, stored nulls, options the row leaves out
    and rows the table does not have. Never counts an unknown as known."""
    sites = sorted(s for s in pool["sites"] if s in targets)
    required = known = nulls = absent = rows_absent = 0
    for site in sites:
        row = table["costs"].get(site)
        rows_absent += row is None
        for option in pool["sites"][site]:
            required += 1
            if row is None or option["id"] not in row:
                absent += 1
            elif row[option["id"]] is None:
                nulls += 1
            else:
                known += 1
    return {"pool_id": pool["pool_id"], "sites": len(sites), "required_options": required, "known": known,
            "null": nulls, "absent": absent, "rows_absent": rows_absent, "complete": known == required}


def table_brief(rt, table, pools, candidates):
    out = {"method": table["method"], "cost_unit": table["cost_unit"], "context_id": table["context_id"],
           "quantizer_id": table["quantizer_id"], "calibration": copy.deepcopy(table["calibration"])}
    if table.get("background_candidate_id"):
        out["background_candidate_id"] = table["background_candidate_id"]
    if table.get("route_context"):
        out["route_context"] = {k: v for k, v in table["route_context"].items() if k != "policy"}
    if table.get("interactions"):
        out["interaction_pairs"] = len(table["interactions"])
    pool = coverage_pool(rt, table, pools)
    out["coverage"] = (table_coverage(table, pool, set(rt.current_task["targets"])) if pool is not None
                       else {"pool_id": None, "note": "no current pool of this quantizer"})
    out["found_candidates"] = sum(any(f.get("cost_table_id") == table["table_id"] for f in c.get("found_by", []))
                                  for c in candidates.values())
    return out


def pool_brief(pool, max_sets=8):
    groups: dict[str, list[str]] = {}
    for site in sorted(pool["sites"]):
        groups.setdefault(",".join(c["id"] for c in pool["sites"][site]), []).append(site)
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    return {"quantizer_id": pool["quantizer_id"], "parent_pool_id": pool.get("parent_pool_id"),
            "model_version": pool["quantizer"].get("model_version", "m0"), "site_count": len(pool["sites"]),
            "option_count": sum(len(v) for v in pool["sites"].values()), "option_set_count": len(groups),
            "option_sets": [{"options": key.split(","), "site_count": len(sites), "sample_sites": sites[:2]}
                            for key, sites in ordered[:max_sets]]}


def candidate_brief(candidate):
    report = candidate.get("search_report", {})
    quality = candidate.get("quality")
    found = candidate.get("found_by", [])
    out = {"model_version": candidate["versions"]["model"], "objective": report.get("objective"),
           "cost_unit": report.get("cost_unit"), "size_bytes": report.get("size_bytes"), "bops": report.get("bops"),
           "compiled": bool(candidate.get("compile_report")),
           "validation_value": quality.get("value") if quality else None,
           "validation_ref": candidate.get("quality_ref"),
           "format_counts": dict(sorted(collections.Counter(candidate["allocation"].values()).items())),
           "pool_id": candidate.get("pool_id"), "quantizer_id": candidate.get("quantizer_id"),
           "found_quantizers": sorted({f.get("quantizer_id") for f in found if f.get("quantizer_id")}),
           "found_by_count": len(found)}
    if found:
        out["found_by"] = [{k: f.get(k) for k in ("cost_table_id", "method", "pool_id", "backend")} for f in found[:4]]
    return out


def _candidate_rank(candidate):
    """Fixed catalog order: compiled but unvalidated, then uncompiled, then validated; by id within each."""
    if candidate.get("quality"):
        return 2
    return 0 if candidate.get("compile_report") else 1


def candidate_aggregates(candidates, direction):
    counts = collections.Counter(("validated", "compiled_unvalidated", "uncompiled")[
        {2: 0, 0: 1, 1: 2}[_candidate_rank(c)]] for c in candidates.values())
    validated = [(cid, c) for cid, c in candidates.items() if c.get("quality")]
    best = None
    if validated:
        sign = 1 if direction == "max" else -1
        cid, c = max(validated, key=lambda kv: (sign * kv[1]["quality"]["value"], kv[0]))
        report = c.get("search_report", {})
        best = {"candidate_id": cid, "validation_value": c["quality"]["value"], "size_bytes": report.get("size_bytes"),
                "bops": report.get("bops")}
    return {"total": len(candidates), **{k: counts.get(k, 0) for k in ("uncompiled", "compiled_unvalidated",
                                                                       "validated")}, "best_validated": best}


def evidence_brief(rt, name, entry, *, summary=True):
    out = {"ref": entry.get("ref"), "action": entry.get("action"), "role": entry.get("role"),
           "task_id": entry.get("task_id"), "step": entry.get("step"), "current": rt._evidence_current(entry)}
    for key in ("pool_id", "quantizer_id"):
        if entry.get(key) is not None:
            out[key] = entry[key]
    if summary:
        out["summary"] = entry.get("summary")
    return out


def task_result_brief(result):
    return {**{k: result.get(k) for k in ("task_id", "parent_task_id", "role", "delegated_action",
                                          "completion_status", "termination_reason", "report_source", "report_ref",
                                          "finished_step")},
            "outputs": len(result.get("output_refs", [])),
            "unresolved": [i["code"] for i in result.get("unresolved_items", [])][:8]}


# ---------------------------------------------------------------------------------------------------------------
# task failures: the rejected actions of a task, kept apart from the bounded history (decision memory)
# ---------------------------------------------------------------------------------------------------------------
def request_key(proposal):
    """The request an action makes (action, targets / scope ref, arguments), without its id or stated reasons:
    a later success of the same request resolves an earlier failure of it (targets in any order). None when it
    cannot be hashed."""
    try:
        targets = proposal.get("targets")
        if isinstance(targets, list) and all(isinstance(t, str) for t in targets):
            targets = sorted(targets)
        return digest({"action": proposal.get("action"), "targets": targets,
                       "target_scope_ref": proposal.get("target_scope_ref"),
                       "arguments": proposal.get("arguments")})[:16]
    except (ValueError, TypeError, AttributeError):
        return None


def _scalar(value):
    return (isinstance(value, (str, int, bool)) or (isinstance(value, float) and math.isfinite(value))) \
        and len(str(value)) <= 120


def request_brief(proposal):
    """What a rejected action asked for, small enough to keep in its event: the targets (count and first ids), the
    scope ref, scalar arguments and the agent's stated reason (its own statement, not evidence)."""
    if not isinstance(proposal, dict):
        return {"unparseable": True}
    targets = proposal.get("targets") if isinstance(proposal.get("targets"), list) else []
    arguments = proposal.get("arguments") if isinstance(proposal.get("arguments"), dict) else {}
    brief = {"targets_count": len(targets), "targets_sample": [t for t in targets[:4] if isinstance(t, str)],
             "arguments": {k: v for k, v in sorted(arguments.items(), key=lambda kv: str(kv[0]))[:12]
                           if isinstance(k, str) and _scalar(v)}}
    omitted = sorted(str(k) for k, v in arguments.items() if str(k) not in brief["arguments"])
    if omitted:
        brief["arguments_not_shown"] = omitted[:16]
    if isinstance(proposal.get("target_scope_ref"), str):
        brief["target_scope_ref"] = proposal["target_scope_ref"][:40]
    if isinstance(proposal.get("decision_summary"), str):
        brief["stated_reason"] = proposal["decision_summary"][:200]
    return brief


def _event_request(rt, event):
    """(request_key, brief) of an event; events written before both were recorded: from the stored proposal."""
    if "request_key" in event or "request" in event:
        return event.get("request_key"), event.get("request")
    if event.get("proposal_ref"):
        try:
            proposal = rt.store.get(event["proposal_ref"])
            return request_key(proposal), request_brief(proposal)
        except Exception:
            pass
    return None, None


def failure_groups(rt, task):
    """The task's rejected actions (protocol errors without an action are left out: their reply is in the
    history), grouped by (request, error), in first-failure order, each with whether it was resolved later."""
    groups, successes = {}, []
    for event in rt.state["events"]:
        if event.get("task_id") != task["id"] or event.get("step_id") is None:
            continue
        key, brief = _event_request(rt, event)
        if event.get("status") == "SUCCESS":
            successes.append((event["step_id"], event.get("action"), key))
        elif event.get("status") == "REJECTED" and event.get("action"):
            group = groups.setdefault((key or f"step:{event['step_id']}", event.get("error")),
                                      {"key": key, "events": []})
            group["events"].append(event)
            group["request"] = brief
    out = []
    for (_, error), group in groups.items():
        last = group["events"][-1]
        step = last["step_id"]
        group.update(error=error, last=last, steps=[e["step_id"] for e in group["events"]],
                     same=next((s for s, _, k in successes if s > step and group["key"] and k == group["key"]), None),
                     other=next((s for s, a, _ in successes if s > step and a == last.get("action")), None))
        out.append(group)
    return out


def failure_item(rt, group):
    versions = group["last"].get("versions")
    return {"status": "RESOLVED" if group["same"] else "OPEN", "action": group["last"].get("action"),
            "error": group["error"], "message": str((group["last"].get("result") or {}).get("message", ""))[:300],
            "occurrences": len(group["steps"]), "first_step": group["steps"][0], "last_step": group["steps"][-1],
            "request": group["request"] or {"not_recorded": True},
            "later_success_same_request_step": group["same"], "later_success_same_action_step": group["other"],
            "versions_current": None if versions is None else versions == rt.state["versions"]}


# ---------------------------------------------------------------------------------------------------------------
# cursors and pages
# ---------------------------------------------------------------------------------------------------------------
def query_hash(resource, oid, sites, fields, snapshot):
    return digest({"r": resource, "id": oid, "sites": None if sites is None else sorted(sites),
                   "fields": None if fields is None else sorted(fields), "s": snapshot})[:16]


def make_cursor(offset: int, qhash: str) -> str:
    return "cur:" + base64.urlsafe_b64encode(f"{offset}:{qhash}".encode()).decode().rstrip("=")


def parse_cursor(cursor):
    try:
        if not isinstance(cursor, str) or not cursor.startswith("cur:"):
            raise ValueError
        raw = cursor[4:]
        offset, qhash = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode().split(":")
        offset = int(offset)
        if offset < 0 or len(qhash) != 16:
            raise ValueError
        return offset, qhash
    except (ValueError, UnicodeDecodeError):
        raise ContractError("SCHEMA_INVALID", "cursor must be a next_cursor returned by READ_CONTEXT") from None


def snapshot_of(ordered) -> str:
    """An index snapshot: its items in order, with their content, so a cursor (and any cache of pages) is stale as
    soon as an item is added, removed, reordered or changed."""
    return "idx:" + digest([[i, item] for i, item in ordered])[:16]


def index_entries(rt, resource):
    """(ordered [(id, item)], header) of one READ_CONTEXT index; the COMPACT catalogs show its first page."""
    state = rt.state
    if resource in ("cost_tables", "candidate_pools", "candidates"):
        pools, tables, candidates = current_objects(rt)
    if resource == "cost_tables":
        ordered = [(tid, table_brief(rt, tables[tid], pools, candidates)) for tid in sorted(tables)]
        header = {"model_version": state["versions"]["model"], "stale_count": len(state["cost_tables"]) - len(tables)}
    elif resource == "candidate_pools":
        ordered = [(pid, {**pool_brief(pools[pid]), **rt._preview_of(pid), **rt._covered_by(pid)}) for pid in sorted(pools)]
        header = {"active_pool": state["active_pool"], "lowest_preview_pool": rt.best_previewed_pool(),
                  "stale_count": len(state["pools"]) - len(pools)}
    elif resource == "candidates":
        ordered = [(cid, {**candidate_brief(candidates[cid]),
                          **({"vs_incumbent": vs} if (vs := rt.vs_incumbent(cid)) else {})})
                   for cid in sorted(candidates, key=lambda c: (_candidate_rank(candidates[c]), c))]
        header = {"order": "compiled-unvalidated, uncompiled, validated; by id",
                  "aggregates": candidate_aggregates(candidates, rt.config["metric_direction"]),
                  "incumbent": state["incumbent"], "stale_count": len(state["candidates"]) - len(candidates)}
    elif resource == "evidence_index":
        index = state.get("evidence_index", {})
        ordered = [(n, evidence_brief(rt, n, index[n])) for n in sorted(index, key=lambda n: (-(index[n].get("step") or 0), n))]
        header = {"order": "newest step first",
                  "by_action": dict(sorted(collections.Counter(e.get("action") for e in index.values()).items()))}
    elif resource == "task_results":
        results = state.get("task_results", {})
        ordered = [(t, task_result_brief(results[t])) for t in sorted(results, key=lambda t: (-results[t]["finished_step"], t))]
        header = {"order": "latest first"}
    elif resource == "task_failures":
        task = rt.current_task
        items = [failure_item(rt, g) for g in failure_groups(rt, task)]
        ordered = [(f"step:{i['last_step']}", i)
                   for i in sorted(items, key=lambda i: (i["status"] != "OPEN", -i["last_step"]))]
        header = {"task_id": task["id"], "order": "OPEN first, then newest first",
                  "open_count": sum(i["status"] == "OPEN" for i in items),
                  "note": "this task's rejected actions, one item per (request, error). OPEN: the same request has "
                          "not succeeded later in this task (a later success of the same action with another "
                          "request is shown, not assumed to resolve it). READ_CONTEXT with id gives every "
                          "occurrence, the full messages and the submitted proposal."}
    else:
        raise ContractError("SCHEMA_INVALID", f"{resource} has no index")
    return ordered, header


class ContextReader:
    """READ_CONTEXT: one page of one registered object or index. Read-only; no tool budget (one agent step)."""

    OBJECT_FIELDS = {"cost_tables": ("costs", "interactions", "missing_options"),
                     "candidate_pools": ("options", "quantizer"), "candidates": ("allocation",),
                     "targets": ()}
    DEFAULT_FIELDS = {"cost_tables": ["costs"], "candidate_pools": ["options"], "candidates": ["allocation"]}
    INDEX_FIELDS = {"evidence_index": ("summary",)}

    def __init__(self, rt):
        self.rt = rt
        self.settings = rt.context

    @property
    def char_limit(self) -> int:
        return self.settings["max_tool_result_characters"] or FULL_READ_LIMIT

    def read(self, args: dict) -> dict:
        if not isinstance(args, dict) or set(args) - {"resource", "id", "sites", "fields", "cursor", "limit"}:
            raise ContractError("SCHEMA_INVALID", "READ_CONTEXT takes resource, id, sites, fields, cursor and limit")
        resource, oid = args.get("resource"), args.get("id")
        if resource not in READ_RESOURCES:
            raise ContractError("SCHEMA_INVALID", f"resource must be one of {list(READ_RESOURCES)}")
        if oid is not None and (not isinstance(oid, str) or not oid):
            raise ContractError("SCHEMA_INVALID", "id must be a registered id")
        sites, fields = args.get("sites"), args.get("fields")
        for value, label in ((sites, "sites"), (fields, "fields")):
            if value is not None and (not isinstance(value, list) or not all(isinstance(v, str) and v for v in value)
                                      or len(value) != len(set(value))):
                raise ContractError("SCHEMA_INVALID", f"{label} must be a list of distinct strings")
        if sites is not None:
            unknown = sorted(set(sites) - self.rt.targets)
            if unknown:
                raise ContractError("INVALID_TARGET", f"unknown sites {unknown[:3]}")
            if oid is None or resource in ("task_results", "targets", "task_failures"):
                raise ContractError("SCHEMA_INVALID", "sites filter the rows of one cost table, pool, candidate or "
                                                      "site evidence")
        limit = args.get("limit", min(16, self.settings["max_query_items"]))
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self.settings["max_query_items"]:
            raise ContractError("SCHEMA_INVALID", f"limit must be an integer from 1 to {self.settings['max_query_items']}")
        if resource == "targets" and oid is None:
            raise ContractError("SCHEMA_INVALID", "targets needs id: the task's target_scope ref")
        build = getattr(self, f"_{resource}_index" if oid is None else f"_{resource}_object")
        header, items, snapshot, hint = build(oid, sites, fields)
        return self._page(resource, oid, sites, fields, args.get("cursor"), limit, header, items, snapshot, hint)

    def _fields(self, resource, fields):
        allowed = self.OBJECT_FIELDS[resource]
        if fields is None:
            return list(self.DEFAULT_FIELDS.get(resource, []))
        if set(fields) - set(allowed):
            raise ContractError("SCHEMA_INVALID", f"{resource} fields are {list(allowed)}")
        return list(fields)

    def _page(self, resource, oid, sites, fields, cursor, limit, header, items, snapshot, hint):
        qhash = query_hash(resource, oid, sites, fields, snapshot)
        offset = 0
        if cursor is not None:
            offset, expected = parse_cursor(cursor)
            if expected != qhash or offset > len(items):
                raise ContractError("STALE_CURSOR", "The index or object changed since this cursor was issued (or the "
                                                    "query differs); read again from the first page without a cursor")
        base = {"status": "SUCCESS", "resource": resource, "id": oid,
                "filter": {"sites": sites, "fields": fields}, "object": header, "snapshot": snapshot,
                "total_count": len(items), "offset": offset}
        limit_chars = self.char_limit
        empty = {**base, "items": [], "returned": 0, "has_more": True, "next_cursor": make_cursor(offset, qhash)}
        size = len(json.dumps(empty))
        if size > limit_chars:
            raise ContractError("CONTEXT_READ_TOO_LARGE", f"the object header alone is {size} characters (limit "
                                                          f"{limit_chars}); {hint}")
        page = []
        for item in items[offset:offset + limit]:
            size += len(json.dumps(item)) + 2
            if size > limit_chars:
                break
            page.append(item)

        def answer(count):
            end = offset + count
            more = end < len(items)
            return {**base, "items": page[:count], "returned": count, "has_more": more,
                    "next_cursor": make_cursor(end, qhash) if more else None}
        count = len(page)
        while count and len(json.dumps(answer(count))) > limit_chars:      # the exact size of the answer sent
            count -= 1
        if not count and offset < len(items) and limit:
            raise ContractError("CONTEXT_READ_TOO_LARGE", f"one item is over the {limit_chars}-character limit; {hint}")
        return answer(count)

    def _index(self, resource, key, fields, hint, *, transform=None):
        ordered, header = index_entries(self.rt, resource)
        items = [{key: i, **(transform(item) if transform else item)} for i, item in ordered]
        return {"index": resource, **header}, items, snapshot_of(ordered), hint

    # --- cost tables -------------------------------------------------------------------------------------
    def _cost_tables_index(self, oid, sites, fields):
        if fields is not None:
            raise ContractError("SCHEMA_INVALID", "the cost_tables index takes no fields; read one table by id")
        return self._index("cost_tables", "table_id", fields, "read one table by id with sites / fields")

    def _cost_tables_object(self, oid, sites, fields):
        table = self.rt.state["cost_tables"].get(oid)
        if table is None:
            raise ContractError("INVALID_TARGET", f"no cost table {oid}; the cost_tables index lists them")
        fields = self._fields("cost_tables", fields)
        pools, _, candidates = current_objects(self.rt)
        pool = coverage_pool(self.rt, table, pools)
        header = {"table_id": oid, "current": self.rt._artifact_current({"kind": "cost_table", "id": oid}),
                  **table_brief(self.rt, table, pools, candidates), "expanded_fields": fields}
        rows = sorted(set(table["costs"]) | (set(pool["sites"]) if pool else set())) if sites is None else sorted(sites)
        interactions = collections.defaultdict(list)
        for term in table.get("interactions", []):
            interactions[term["sites"][0]].append(term)
        items = []
        for site in rows:
            row = table["costs"].get(site)
            item = {"site": site}
            if row is None:
                item["row"] = "ABSENT"
            elif "costs" in fields:
                item["costs"] = copy.deepcopy(row)            # exact stored values; null = unknown, never zero
            if "missing_options" in fields and pool is not None and site in pool["sites"]:
                item["missing_options"] = [c["id"] for c in pool["sites"][site] if row is None or c["id"] not in row]
            if "interactions" in fields:
                item["interactions"] = copy.deepcopy(interactions.get(site, []))
            items.append(item)
        return header, items, oid, "restrict with sites or fields (costs, interactions, missing_options)"

    # --- candidate pools ---------------------------------------------------------------------------------
    def _candidate_pools_index(self, oid, sites, fields):
        if fields is not None:
            raise ContractError("SCHEMA_INVALID", "the candidate_pools index takes no fields; read one pool by id")
        return self._index("candidate_pools", "pool_id", fields, "read one pool by id with sites")

    def _candidate_pools_object(self, oid, sites, fields):
        pool = self.rt.state["pools"].get(oid)
        if pool is None:
            raise ContractError("INVALID_TARGET", f"no candidate pool {oid}; the candidate_pools index lists them")
        fields = self._fields("candidate_pools", fields)
        header = {"pool_id": oid, "current": self.rt._artifact_current({"kind": "pool", "id": oid}),
                  **pool_brief(pool), "expanded_fields": fields}
        if "quantizer" in fields:
            header["quantizer"] = copy.deepcopy(pool["quantizer"])
        rows = sorted(pool["sites"]) if sites is None else sorted(sites)
        items = []
        for site in rows:
            item = {"site": site}
            if site not in pool["sites"]:
                item["row"] = "ABSENT"
            elif "options" in fields:
                item["options"] = copy.deepcopy(pool["sites"][site])
            items.append(item)
        return header, items, oid, "restrict with sites, or fields [quantizer] for the header only"

    # --- candidates --------------------------------------------------------------------------------------
    def _candidates_index(self, oid, sites, fields):
        if fields is not None:
            raise ContractError("SCHEMA_INVALID", "the candidates index takes no fields; read one candidate by id")
        return self._index("candidates", "candidate_id", fields, "read one candidate by id with sites")

    def _candidates_object(self, oid, sites, fields):
        candidate = self.rt.state["candidates"].get(oid)
        if candidate is None:
            raise ContractError("INVALID_TARGET", f"no candidate {oid}; the candidates index lists them")
        fields = self._fields("candidates", fields)
        problem = candidate.get("problem", {})
        header = {"candidate_id": oid, "current": self.rt._artifact_current({"kind": "candidate", "id": oid}),
                  **candidate_brief(candidate), "expanded_fields": fields,
                  "problem": {"backend": problem.get("backend"), "cost_unit": problem.get("cost_unit"),
                              "context_id": problem.get("context_id"),
                              "excluded_allocations": len(problem.get("exclude_allocations", []))}}
        rows = sorted(candidate["allocation"]) if sites is None else sorted(sites)
        items = [{"site": s, **({"choice": candidate["allocation"][s]} if s in candidate["allocation"]
                                else {"row": "ABSENT"})} for s in rows] if "allocation" in fields else []
        return header, items, digest(candidate["allocation"])[:16], "restrict with sites"

    # --- evidence ----------------------------------------------------------------------------------------
    def _evidence_index_index(self, oid, sites, fields):
        if fields is not None and set(fields) - {"summary"}:
            raise ContractError("SCHEMA_INVALID", "evidence_index index fields: [summary] or []")
        keep = fields is None or "summary" in fields
        return self._index("evidence_index", "name", fields, "use fields [] to list names only",
                           transform=lambda item: item if keep else {k: v for k, v in item.items() if k != "summary"})

    def _evidence_index_object(self, oid, sites, fields):
        entry = self.rt.state.get("evidence_index", {}).get(oid)
        if entry is None:
            raise ContractError("INVALID_TARGET", f"no evidence named {oid}; see the evidence_index")
        content = self.rt.store.get(entry["ref"])
        source = {"name": oid, **evidence_brief(self.rt, oid, entry, summary=False),
                  "versions": entry.get("versions"), "available_fields": entry.get("fields")}
        if isinstance(content.get("sites"), dict):
            header = {**source, "content": {k: v for k, v in content.items()
                                            if k != "sites" and (fields is None or k in fields or k == "definitions")}}
            rows = sorted(content["sites"]) if sites is None else sorted(sites)
            items = [{"site": s, **({"row": {k: v for k, v in content["sites"][s].items()
                                             if fields is None or k in fields}}
                                    if s in content["sites"] else {"row": "ABSENT"})} for s in rows]
        else:
            if sites is not None:
                raise ContractError("SCHEMA_INVALID", "this evidence has no per-site rows")
            header = {**source, "content": {k: v for k, v in content.items() if fields is None or k in fields}}
            items = []
        return header, items, entry["ref"], f"restrict with sites / fields (available: {entry.get('fields')})"

    # --- task results ------------------------------------------------------------------------------------
    def _task_results_index(self, oid, sites, fields):
        if fields is not None:
            raise ContractError("SCHEMA_INVALID", "the task_results index takes no fields; read one result by id")
        ordered, header = index_entries(self.rt, "task_results")
        return {"index": "task_results", **header}, [item for _, item in ordered], snapshot_of(ordered), \
            "read one result by id"

    def _task_results_object(self, oid, sites, fields):
        result = self.rt.state.get("task_results", {}).get(oid)
        if result is None:
            raise ContractError("INVALID_TARGET", f"no task result of {oid}; the task_results index lists them")
        content = self.rt.store.get(result["report_ref"])
        header = {"task_id": oid, "report_ref": result["report_ref"], "available_fields": sorted(content),
                  "content": {k: v for k, v in content.items() if fields is None or k in fields}}
        return header, [], result["report_ref"], f"restrict with fields (available: {sorted(content)})"

    # --- task failures -----------------------------------------------------------------------------------
    def _task_failures_index(self, oid, sites, fields):
        if fields is not None:
            raise ContractError("SCHEMA_INVALID", "the task_failures index takes no fields; read one failure by id")
        ordered, header = index_entries(self.rt, "task_failures")
        return {"index": "task_failures", **header}, [{"failure_id": i, **item} for i, item in ordered], \
            snapshot_of(ordered), "read one failure by id"

    def _task_failures_object(self, oid, sites, fields):
        if fields is not None and set(fields) - {"proposal", "occurrences"}:
            raise ContractError("SCHEMA_INVALID", "task_failures fields: proposal, occurrences")
        fields = ["proposal", "occurrences"] if fields is None else list(fields)
        try:
            step = int(oid.split(":", 1)[1]) if oid.startswith("step:") else None
        except ValueError:
            step = None
        group = next((g for g in failure_groups(self.rt, self.rt.current_task) if step in g["steps"]), None)
        if group is None:
            raise ContractError("INVALID_TARGET", f"{oid} is not a rejected action of this task; the task_failures "
                                                  "index lists them")
        header = {"failure_id": f"step:{group['steps'][-1]}", **failure_item(self.rt, group),
                  "message": str((group["last"].get("result") or {}).get("message", "")),
                  "versions": group["last"].get("versions"), "proposal_ref": group["last"].get("proposal_ref"),
                  "expanded_fields": fields}
        if "proposal" in fields:
            ref = group["last"].get("proposal_ref")
            header["proposal"] = self.rt.store.get(ref) if ref else None
        items = [{"step": e["step_id"], "action_id": e.get("action_id"), "error": e.get("error"),
                  "message": str((e.get("result") or {}).get("message", "")),
                  "versions_current": None if e.get("versions") is None else e["versions"] == self.rt.state["versions"]}
                 for e in group["events"]] if "occurrences" in fields else []
        return header, items, digest([group["steps"], group["same"], group["other"]])[:16], \
            "restrict with fields (proposal, occurrences)"

    # --- targets -----------------------------------------------------------------------------------------
    def _targets_object(self, oid, sites, fields):
        if fields is not None:
            raise ContractError("SCHEMA_INVALID", "targets take no fields")
        task = self.rt.current_task
        scope = self.rt.task_scope(task)
        if oid != scope["ref"]:
            self.rt.check_scope_ref(oid)             # raises the precise reason
        header = {"ref": oid, "task_id": task["id"], "versions": copy.deepcopy(self.rt.state["versions"])}
        return header, list(task["targets"]), oid, "page with cursor / limit"


# ---------------------------------------------------------------------------------------------------------------
# ContextProjector: the COMPACT observation
# ---------------------------------------------------------------------------------------------------------------
READ_NOTE = ("Lists show one page: total_count / has_more / next_cursor; omitted items exist and READ_CONTEXT returns "
             "them. null is an unknown value, never zero; an ABSENT row or a missing option is unknown too; a field "
             "that is not shown is not expanded, not empty. Tools and solvers always use the complete data.")


def catalog(resource, rt, *, limit, pinned=(), header_keys=(), transform=None):
    """One page of a READ_CONTEXT index in its fixed order, plus pinned items (task inputs / required outputs /
    incumbent) that the page leaves out; next_cursor continues the same index query (READ_CONTEXT with resource
    and cursor). transform: a smaller display of each item (the snapshot stays that of the complete items)."""
    full, index_header = index_entries(rt, resource)
    snapshot = snapshot_of(full)
    ordered = [(i, transform(item) if transform else item) for i, item in full]
    page = ordered[:limit]
    shown = {i for i, _ in page}
    extra = [(i, item) for i, item in ordered if i in set(pinned) and i not in shown]
    more = len(ordered) > limit
    out = {"items": dict(page + extra), "total_count": len(ordered), "page_count": len(page),
           "pinned_outside_page": [i for i, _ in extra], "has_more": more,
           "next_cursor": make_cursor(limit, query_hash(resource, None, None, None, snapshot)) if more else None,
           "snapshot": snapshot, "read": {"resource": resource}}
    out.update({k: index_header[k] for k in header_keys})
    return out


def _brief_failure(item):
    request = {k: v for k, v in item["request"].items() if k != "stated_reason"}
    return {**item, "message": item["message"][:160], "request": request}


def _pinned(task, kind):
    spec = task.get("task_spec") or {}
    refs = list(spec.get("input_refs", [])) + [r for req in spec.get("expected_outputs", []) for r in req["subject_refs"]]
    return [r["id"] for r in refs if r["kind"] == kind]


def _compact_task(rt, task, limit):
    view = rt._task_view(task)
    if view.get("request") is not None:
        scope = rt.task_scope(task)
        authorized = view["request"]["authorized"]
        authorized["targets"] = {"target_scope_ref": scope["ref"], "total_count": scope["total_count"]}
        if task.get("runtime_bindings"):
            view["request"]["runtime_bindings"] = copy.deepcopy(task["runtime_bindings"])
        outputs = view.get("outputs", [])
        view["outputs"] = {"latest": outputs[-limit:], "total_count": len(rt._task_outputs(task["id"])),
                           "has_more": len(rt._task_outputs(task["id"])) > limit}
        preview = []
        for check in view.get("completion_preview", []):
            keep = max(check["required"], limit)
            preview.append({**check, "matched_refs": check["matched_refs"][:keep],
                            "matched_count": len(check["matched_refs"]),
                            "matched_refs_complete": len(check["matched_refs"]) <= keep,
                            "partial_refs": check["partial_refs"][:keep]})
        view["completion_preview"] = preview
    return view


def project(rt, task) -> dict:
    """The COMPACT observation for the task, smaller views first dropping queryable detail; a view whose reserved
    part (task contract, versions, limits, guides) cannot fit raises CONTEXT_BUDGET_EXCEEDED."""
    settings = rt.context
    limit = settings["max_catalog_items"]
    levels = ({"catalog": limit, "summaries": True, "children": 4},
              {"catalog": max(1, limit // 2), "summaries": False, "children": 2},
              {"catalog": 1, "summaries": False, "children": 1})
    sizes = []
    for number, level in enumerate(levels):
        observation = _compact(rt, task, level, number)
        size = len(json.dumps({k: v for k, v in observation.items() if k != "role_prompt"}, allow_nan=False))
        sizes.append(size)
        if size <= settings["max_observation_characters"]:
            return observation
    blocks = {k: len(json.dumps(v)) for k, v in observation.items() if k != "role_prompt"}
    raise ContextBudgetError(
        f"the smallest COMPACT observation is {sizes[-1]} characters (limit "
        f"{settings['max_observation_characters']})",
        {"stage": "observation", "observation_characters": sizes, "limit": settings["max_observation_characters"],
         "largest_blocks": dict(sorted(blocks.items(), key=lambda kv: -kv[1])[:6])})


def _compact(rt, task, level, number):
    state = rt.state
    pools, tables, candidates = current_objects(rt)
    n = level["catalog"]
    incumbent = state["candidates"].get(state["incumbent"])
    aggregates = candidate_aggregates(candidates, rt.config["metric_direction"])
    pinned_candidates = _pinned(task, "candidate") + [state["incumbent"]] + \
        ([aggregates["best_validated"]["candidate_id"]] if aggregates["best_validated"] else [])
    index = state.get("evidence_index", {})
    evidence_refs = set(_pinned(task, "evidence"))
    brief_evidence = None if level["summaries"] else (lambda item: {k: v for k, v in item.items() if k != "summary"})
    children = rt._child_results(task["id"])
    scope = rt.task_scope(task)
    sites = list(rt.config["allocation_sites"])
    action_guide, contract, roles = rt.compact_guides(task["role"])
    obs = {
        "agent_role": task["role"], "task_id": task["id"],
        "context": {"version": CONTEXT_VERSION, "mode": "COMPACT", "view_level": number,
                    "guide_revision": digest({"guide": action_guide, "contract": contract, "roles": roles})[:12],
                    "note": READ_NOTE},
        "experiment": {**copy.deepcopy(rt.config.get("experiment_context", {})),
                       "execution_backend": rt.config.get("execution_backend", "ONNX_MLIR_NATIVE")},
        "task": _compact_task(rt, task, n),
        "target_scope": scope,
        "child_task_results": {"latest": children[-level["children"]:], "total_count": len(children),
                               "has_more": len(children) > level["children"], "read": {"resource": "task_results"}},
        "allowed_actions": rt.allowed_actions(), "action_guide": action_guide,
        "objective": rt.objective_view(),
        "constraints": copy.deepcopy(rt.config["constraints"]),
        "allocation_sites": {"total_count": len(sites), "all_in_target_scope": set(sites) <= set(task["targets"])},
        "versions": copy.deepcopy(state["versions"]),
        "model_versions": {v: {"transform": (m.get("transform") or {}).get("method"),
                               "targets": len((m.get("transform") or {}).get("targets") or []),
                               "fp_equivalence": m.get("fp_equivalence")}
                           for v, m in sorted(state.get("models", {}).items())},
        "remaining_budget": rt.budget.remaining(task["grant"]),
        "llm_usage": rt._llm_usage(task),
        "remaining_global_steps": rt.config["budgets"]["max_agent_steps"] - state["steps"],
        "incumbent": state["incumbent"],
        "incumbent_summary": None if incumbent is None else {
            "validation_value": (incumbent.get("quality") or {}).get("value"),
            "model_version": incumbent["versions"]["model"], "quantizer_id": incumbent.get("quantizer_id"),
            "size_bytes": incumbent.get("search_report", {}).get("size_bytes"),
            "bops": incumbent.get("search_report", {}).get("bops"),
            "current": incumbent["versions"] == state["versions"]},
        "candidates": catalog("candidates", rt, limit=n, pinned=pinned_candidates, header_keys=("aggregates",)),
        "candidate_pools": catalog("candidate_pools", rt, limit=n,
                                   pinned=_pinned(task, "pool") + [state["active_pool"], rt.best_previewed_pool()],
                                   header_keys=("lowest_preview_pool",)),
        "active_pool": state["active_pool"],
        "cost_tables": catalog("cost_tables", rt, limit=n, pinned=_pinned(task, "cost_table")),
        "evidence_index": catalog("evidence_index", rt, limit=n, transform=brief_evidence,
                                  pinned=[k for k, e in index.items() if e.get("ref") in evidence_refs],
                                  header_keys=("by_action",)),
        "history": {"note": "earlier model versions: not usable now; READ_CONTEXT reads them by id",
                    **{f"stale_{kind}": {"total_count": len(ids), "sample_ids": sorted(ids)[:4]}
                       for kind, ids in (("pools", set(state["pools"]) - set(pools)),
                                         ("cost_tables", set(state["cost_tables"]) - set(tables)),
                                         ("candidates", set(state["candidates"]) - set(candidates)))}},
        "artifact_refs": [e["result_ref"] for e in state["events"][-5:] if e.get("result_ref")],
        "recent_results": [rt._brief(e.get("result", {"error": e.get("error")})) for e in state["events"][-3:]],
        # decision memory: every rejected action of this task (OPEN first), independent of the bounded history
        "task_failures": catalog("task_failures", rt, limit=min(n, FAILURE_CATALOG_ITEMS), header_keys=("open_count",),
                                 transform=None if level["summaries"] else _brief_failure),
        "execution_mode": state["execution_mode"],
        "role_prompt": rt._prompt(task["role"]),
    }
    if task.get("parent_task_id") is None and (facts := rt.run_facts()) is not None:
        obs["run_facts"] = facts
    if task["role"] in NUMBER_FORMAT_ROLES and (formats := rt.number_formats()) is not None:
        obs["number_formats"] = formats
    if contract:
        obs["task_contract"] = contract
        obs["delegate_roles"] = roles
        examples = rt.delegation_examples(task["role"])
        if examples:
            obs["delegation_examples"] = examples
    ret = rt.return_example(task)
    if ret:
        obs["return_example"] = ret
    return obs


# ---------------------------------------------------------------------------------------------------------------
# HistoryManager
# ---------------------------------------------------------------------------------------------------------------
def _tool_calls(message):
    return [c["id"] for c in message.get("tool_calls", []) if isinstance(c, dict) and isinstance(c.get("id"), str)]


def _turn_entry(number, turn):
    """The work-record line of a completed turn, from the messages themselves: the action the agent submitted (its
    decision_summary is its own statement, not evidence) and what the Runtime answered."""
    entry = {"turn": number}
    observation = turn[0] if turn and turn[0].get("role") == "user" else None
    if observation is not None:
        try:
            seen = json.loads(observation["content"])
            entry["task_steps_used"] = (seen.get("task") or {}).get("steps_used")
        except (ValueError, TypeError, AttributeError):
            pass
    for message in turn:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls", []):
                try:
                    action = json.loads(call["function"]["arguments"])
                except (KeyError, TypeError, ValueError):
                    entry["action"] = "UNPARSEABLE"
                    continue
                if not isinstance(action, dict):
                    continue
                arguments = action.get("arguments") if isinstance(action.get("arguments"), dict) else {}
                entry.update(action=action.get("action"), targets=len(action.get("targets") or []),
                             arguments={k: v for k, v in arguments.items()
                                        if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 120},
                             stated_reason=str(action.get("decision_summary", ""))[:300])
                if action.get("target_scope_ref"):
                    entry["target_scope_ref"] = action["target_scope_ref"]
        elif message.get("role") == "tool":
            try:
                result = json.loads(message["content"])
            except (KeyError, TypeError, ValueError):
                continue
            if isinstance(result, dict):
                entry["result"] = {k: (str(v)[:240] if k == "message" else v) for k, v in result.items()
                                   if k in ("status", "error", "message", "candidate_id", "pool_id", "table_id",
                                            "task_id", "evidence_name", "value", "metric", "completion_status",
                                            "model_version", "returned", "total_count")}
    return entry


class HistoryManager:
    """One (role, task) conversation. ``turns`` keep every message (the complete record). The request view is all
    of it (APPEND_ONLY), or (BOUNDED) the role rules plus a work record of the dropped turns, the recent complete
    turns (their observations replaced by a stub, assistant and tool messages copied unchanged) and the latest
    observation. The view only changes at a compaction, between them it is append-only; a compaction happens only
    when no tool call is pending (``prepare`` is called by propose after the previous result was recorded)."""

    MAX_RECORD_ENTRIES = 24

    def __init__(self, prompt: str, settings: dict):
        self.prompt, self.settings = prompt, settings
        self.turns: list[list[dict]] = []
        self.first_kept = 0              # turns before it are in the work record only
        self.stubbed = 0                 # turns before this index have their observation replaced in the view
        self.record_entries = self.MAX_RECORD_ENTRIES
        self.compactions = 0

    @property
    def bounded(self):
        return self.settings.get("history_mode") == "BOUNDED"

    # ----- the complete record --------------------------------------------------------------------------
    def messages(self) -> list[dict]:
        return [{"role": "system", "content": self.prompt}] + [m for turn in self.turns for m in turn]

    def pending_calls(self):
        """Tool calls without a result in the latest turn."""
        if not self.turns:
            return []
        calls = [c for m in self.turns[-1] if m.get("role") == "assistant" for c in _tool_calls(m)]
        answered = {m.get("tool_call_id") for m in self.turns[-1] if m.get("role") == "tool"}
        return [c for c in calls if c not in answered]

    def add(self, message: dict):
        self.turns[-1].append(copy.deepcopy(message))

    # ----- the request view -----------------------------------------------------------------------------
    def _system(self, first_kept, entries):
        if first_kept == 0:
            return {"role": "system", "content": self.prompt}
        dropped = [_turn_entry(i + 1, t) for i, t in enumerate(self.turns[:first_kept])]
        shown = dropped[len(dropped) - min(entries, len(dropped)):]
        older = collections.Counter((e.get("action"), (e.get("result") or {}).get("status"),
                                     (e.get("result") or {}).get("error"))
                                    for e in dropped[:len(dropped) - len(shown)])
        record = {"note": "Runtime-generated record of this task's earlier turns (not an LLM summary): what was "
                          "submitted and what the Runtime answered. stated_reason is the agent's own statement, a "
                          "hypothesis, not evidence; current numbers are in the latest observation. Every rejected "
                          "action of this task, with its error, message and targets, stays in the observation's "
                          "task_failures (READ_CONTEXT resource task_failures).",
                  "turns_recorded": len(dropped), "turns": shown,
                  "earlier_turns_by_action_status": [{"action": a, "status": s, **({"error": e} if e else {}),
                                                      "count": c}
                                                     for (a, s, e), c in sorted(older.items(), key=str)]}
        return {"role": "system", "content": self.prompt + WORK_RECORD_MARKER + json.dumps(record, allow_nan=False)}

    @staticmethod
    def _stub(observation, number):
        return {"role": "user", "content": json.dumps({"superseded_observation": {
            "turn": number, "characters": len(observation["content"]),
            "note": "an earlier observation of this task; the latest observation below is current"}})}

    def _view(self, first_kept, stubbed, entries, new_turn):
        messages = [self._system(first_kept, entries)]
        for index in range(first_kept, len(self.turns)):
            turn = self.turns[index]
            for position, message in enumerate(turn):
                if position == 0 and message.get("role") == "user" and index < stubbed:
                    messages.append(self._stub(message, index + 1))
                else:
                    messages.append(message)
        return messages + new_turn

    def prepare(self, observation: dict, measure) -> tuple[list[dict], dict]:
        """The messages of the next request with ``observation`` as the latest turn, and what was done to fit.
        ``measure(messages)`` returns the request's measure_request() (messages + tools). Nothing changes until
        ``commit``."""
        if self.pending_calls():
            raise ContractError("RESULT_REQUIRED", "a tool call of this task is still waiting for its result")
        new = [copy.deepcopy(observation)]
        limit = self.settings["max_request_characters"]
        if not self.bounded:
            # APPEND_ONLY keeps the whole history; COMPACT still has a request limit, so a request over it is
            # refused before any authorization (FULL, the control, has no limit)
            messages = self._view(0, 0, self.record_entries, new)
            size = measure(messages)
            if limit is not None and size["total_characters"] > limit:
                raise ContextBudgetError(
                    f"the request is {size['total_characters']} characters (limit {limit}); the APPEND_ONLY "
                    "history is never reduced",
                    {"stage": "request", "limit": limit, "history_mode": "APPEND_ONLY",
                     "characters": size["total_characters"], "completed_turns": len(self.turns),
                     "blocks": size["blocks"]})
            return messages, {"compacted": False, "first_kept": 0, "stubbed": 0, "entries": self.record_entries,
                              "size": size}
        completed = len(self.turns)
        # 1. the current view, extended (append-only), when it fits both limits
        messages = self._view(self.first_kept, self.stubbed, self.record_entries, new)
        size = measure(messages)
        if completed - self.first_kept <= self.settings["max_completed_turns"] and size["total_characters"] <= limit:
            return messages, {"compacted": False, "first_kept": self.first_kept, "stubbed": self.stubbed,
                              "entries": self.record_entries, "size": size}
        # 2. a compaction: keep up to half the turn limit (so that the next turns append again), fewer when needed,
        # and at least the last complete interaction; then a shorter work record. A kept message is never cut.
        keep_most = min(max(1, self.settings["max_completed_turns"] // 2), completed)
        tried = []
        for entries in (self.MAX_RECORD_ENTRIES, 8, 0):
            for keep in range(keep_most, 0, -1) if completed else (0,):
                first = completed - keep
                messages = self._view(first, completed, entries, new)
                size = measure(messages)
                tried.append({"kept_turns": keep, "record_entries": entries,
                              "characters": size["total_characters"], "blocks": size["blocks"]})
                if size["total_characters"] <= limit:
                    return messages, {"compacted": first != self.first_kept or completed != self.stubbed,
                                      "first_kept": first, "stubbed": completed, "entries": entries, "size": size}
        smallest = min(tried, key=lambda t: t["characters"])
        raise ContextBudgetError(
            f"the smallest legal request is {smallest['characters']} characters (limit {limit})",
            {"stage": "request", "limit": limit, "smallest": smallest,
             "tried": [{k: t[k] for k in ("kept_turns", "record_entries", "characters")} for t in tried]})

    def commit(self, observation: dict, plan: dict):
        if plan["compacted"]:
            self.compactions += 1
        self.first_kept, self.stubbed, self.record_entries = plan["first_kept"], plan["stubbed"], plan["entries"]
        self.turns.append([copy.deepcopy(observation)])

    def info(self) -> dict:
        return {"history_mode": self.settings.get("history_mode"), "turns": len(self.turns),
                "turns_in_view": len(self.turns) - self.first_kept, "turns_recorded_only": self.first_kept,
                "compactions": self.compactions}

    # ----- persistence ----------------------------------------------------------------------------------
    def export(self, put, *, include_pending: bool = False) -> dict:
        """Turns as content-addressed artifacts (each stored once) and the view parameters. A turn whose tool call
        still waits for its result is left out, unless ``include_pending`` (the backend saves it with the proposal
        it returned, so a resumed run can give that call its result: the committed one, or a fresh execution)."""
        complete = self.turns if include_pending or not self.pending_calls() else self.turns[:-1]
        return {"prompt_sha256": digest(self.prompt), "turn_refs": [put(t) for t in complete],
                "first_kept": min(self.first_kept, len(complete)), "stubbed": min(self.stubbed, len(complete)),
                "record_entries": self.record_entries, "compactions": self.compactions}

    @classmethod
    def restore(cls, prompt, settings, data, get):
        if data.get("prompt_sha256") != digest(prompt):
            raise ContractError("CONTEXT_RESTORE_MISMATCH", "the saved history belongs to another role prompt")
        history = cls(prompt, settings)
        history.turns = [get(ref) for ref in data["turn_refs"]]
        history.first_kept, history.stubbed = data["first_kept"], data["stubbed"]
        history.record_entries, history.compactions = data["record_entries"], data["compactions"]
        return history
