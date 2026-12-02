"""A deterministic, rule-based policy (no LLM) for every agent variant.

It reads only the observation, like a model would, so it drives the real tools end to end without
API cost, and it is the "rule" control of the spec's comparisons. With a COMPACT observation
(agentic-mpq-context/1) it reads the same view the model gets: a catalog page with has_more is completed
with READ_CONTEXT pages (each a step, cached per index snapshot) before it is used as the full set, and it
acts on all targets through the task's target_scope ref. Its plan is fixed and the same in
every variant; only who does each step differs (FOUR_AGENT delegates the search, THREE_AGENT lets the
Coordinator search, SINGLE_AGENT does everything in one task):

  quantization: register the pool of ``weight_formats`` (with ``rounding`` / ``activation``)
  estimation:   DIAGNOSE_RISK, then the first estimator's cost table
  search:       MILP on every table; the next estimator's table; while fewer than ``min_candidates``
                distinct allocations exist, the next-best one of the first table (excluding those found)
  validation:   compile, validate (FULL_EVAL) and ACCEPT the best candidate; STOP
"""
from __future__ import annotations

from .backend import _basic_action
from .taskflow import report_from_checks


def task_request(objective, outputs, *, inputs=(), version_policy="PINNED"):
    """A TaskSpec (agentic-mpq-task/1). outputs: (key, kind, min_count, subject_refs, extra fields) tuples."""
    return {"objective": objective, "input_refs": [dict(r) for r in inputs], "version_policy": version_policy,
            "expected_outputs": [{"key": key, "kind": kind, "min_count": count, "subject_refs": [dict(r) for r in subjects],
                                  "reuse_policy": "TASK_OUTPUT", **extra}
                                 for key, kind, count, subjects, extra in outputs]}


def return_report(observation, *, extra_items=(), prefix="Rule policy. "):
    """RETURN arguments that state what the Runtime's completion preview shows: never a blanket COMPLETED."""
    task = observation["task"]
    subjects = {r["key"]: r["subject_refs"] for r in task["request"]["task_spec"]["expected_outputs"]}
    checks = [{**c, "subject_refs": subjects[c["key"]]} for c in task["completion_preview"]]
    return report_from_checks(checks, extra_items=extra_items, summary_prefix=prefix)


class RulePolicy:
    def __init__(self, *, weight_formats: list[str] | None = None, estimators: tuple[str, ...] = ("BC", "SQNR"),
                 calibration_samples: int = 10, min_candidates: int = 2, rounding: str = "NEAREST",
                 activation: dict | None = None, preview_quantizers: list[dict] | None = None,
                 activation_formats: list[str] | None = None, weight_granularity: str | None = None,
                 preview_samples: int | None = None):
        self.weight_formats = weight_formats
        self.activation_formats = activation_formats     # every registered pool's activation candidates (default int8)
        self.rounding, self.activation = rounding, activation
        self.weight_granularity = weight_granularity       # None: the tool's default (PER_CHANNEL)
        self.min_candidates = min_candidates
        self.estimators = estimators
        self.samples = calibration_samples
        self.preview_samples = preview_samples or calibration_samples   # PREVIEW_POOL's calibration samples
        self.count = 0
        self.failed: set[str] = set()       # candidates whose compile / evaluation was rejected: never retried
        self.refused: set[tuple] = set()    # (task, action) rejected once: not proposed again in that task
        self.search_delegated: set = set()  # quantizers already handed to a Search subtask (FOUR_AGENT)
        self.pages: dict = {}               # COMPACT: (resource, snapshot) -> READ_CONTEXT pages read so far
        self.reads = 0                      # READ_CONTEXT steps taken
        # preview_quantizers: [{"rounding": ..., "activation": {...}, "weight_granularity": ...}, ...] registered and
        # previewed (PREVIEW_POOL) in
        # order; the pool with the lowest preview is used from then on (chosen_pool), whichever pool is active
        self.preview_quantizers = list(preview_quantizers) if preview_quantizers else None
        self.next_quantizer, self.proposed_pools, self.previews, self.chosen_pool = 0, [], {}, None
        self.tuned = set()                  # model versions whose quantizers were previewed in a TUNE_QUANTIZER
        self.no_gain: set[str] = set()      # candidates whose ACCEPT was refused (within noise)
        self.preview_model = None           # the model version the previews belong to
        self.mode = "RULE_POLICY"

    def _action(self, observation, name, *, arguments=None, budget=None, targets=None, summary=""):
        self.count += 1
        if budget and observation["remaining_budget"].get("tool_seconds", 0) > 0:
            budget = {**budget, "tool_seconds": observation["remaining_budget"]["tool_seconds"]}   # unused returns
        action = {"action_id": f"rule:{self.count:04d}", "action": name,
                  "targets": targets if targets is not None else
                  ([] if self._compact(observation) else observation["allocation_sites"]),
                  "arguments": arguments or {}, "reason_codes": ["RULE_POLICY"], "evidence_refs": [],
                  "requested_budget": budget or {}, "on_failure": "KEEP_INCUMBENT",
                  "decision_summary": summary or name}
        if targets is None and self._compact(observation):      # all of the task's targets, by its scope ref
            action["target_scope_ref"] = observation["target_scope"]["ref"]
        return _basic_action(action)

    # the observation, normalized: FULL lists everything; COMPACT catalogs are completed from READ_CONTEXT pages --
    @staticmethod
    def _compact(observation):
        return (observation.get("context") or {}).get("mode") == "COMPACT"

    def _complete(self, observation, resource):
        """All items of a COMPACT catalog, or a READ_CONTEXT action for its next page (never the first page as the
        full set)."""
        catalog = observation[resource]
        if not catalog["has_more"]:
            return catalog["items"], None
        cached = self.pages.setdefault((resource, catalog["snapshot"]), {"items": {}, "next_cursor": catalog["next_cursor"],
                                                                         "done": False})
        if cached["done"]:
            return {**catalog["items"], **cached["items"]}, None
        self.reads += 1
        return None, self._action(observation, "READ_CONTEXT", targets=[], summary=f"Read the rest of {resource}.",
                                  arguments={"resource": resource, "cursor": cached["next_cursor"],
                                             })

    def _normalize(self, observation):
        """(view, None), or (None, a READ_CONTEXT step) while a needed catalog is incomplete."""
        if not self._compact(observation):
            candidates = observation["candidates"]
            self.view = {
                "pools": observation["candidate_pools"], "tables": observation["cost_tables"],
                "solved": {f["cost_table_id"] for c in candidates.values() for f in c.get("found_by", [])},
                "candidates": {cid: {"compiled": c["compiled"], "validation_value": c["validation_value"],
                                     "quantizers": {f.get("quantizer_id") for f in c.get("found_by", [])}}
                               for cid, c in candidates.items()},
                "diagnosed": any(k.startswith("diagnose_risk:") for k in observation["evidence"])}
            return self.view, None
        complete = {}
        for resource in ("candidate_pools", "cost_tables", "candidates"):
            items, step = self._complete(observation, resource)
            if step is not None:
                return None, step
            complete[resource] = items
        self.view = {
            "pools": complete["candidate_pools"], "tables": complete["cost_tables"],
            "solved": {tid for tid, t in complete["cost_tables"].items() if t["found_candidates"]},
            "candidates": {cid: {"compiled": c["compiled"], "validation_value": c["validation_value"],
                                 "quantizers": set(c["found_quantizers"])}
                           for cid, c in sorted(complete["candidates"].items())},
            "diagnosed": "DIAGNOSE_RISK" in observation["evidence_index"]["by_action"]}
        return self.view, None

    @staticmethod
    def _better(observation, value, reference):
        gain = value - reference if observation["objective"]["direction"] == "max" else reference - value
        return gain > observation["objective"]["min_improvement"]

    def _pool_id(self, observation):
        """The chosen pool after previews (of the current model version), else the active pool."""
        if self.chosen_pool is not None and self.preview_model == observation["versions"]["model"]:
            return self.chosen_pool
        return observation["active_pool"]

    def _active_quantizer(self, observation):
        pool = self.view["pools"].get(self._pool_id(observation))
        return None if pool is None else pool["quantizer_id"]

    def _active_candidates(self, observation):
        """Candidates found with the active pool's quantizer (others of the same model stay for comparison)."""
        quantizer = self._active_quantizer(observation)
        return {cid: c for cid, c in self.view["candidates"].items() if quantizer in c["quantizers"]}

    def _search_pending(self, observation):
        tables = self._tables(observation)
        return bool(tables) and (any(t not in self.view["solved"] for t in tables.values()) or
                                 len(tables) < len(self.estimators) or
                                 len(self._active_candidates(observation)) < self.min_candidates)

    def _tables(self, observation):
        """Tables of the active pool's quantizer by the rule's estimators (the observation lists only the current
        model version's; a PREVIEW_POOL table of another method is not one of the rule's)."""
        pool = self.view["pools"].get(self._pool_id(observation))
        if pool is None:
            return {}
        return {t["method"]: tid for tid, t in self.view["tables"].items()
                if t["quantizer_id"] == pool["quantizer_id"] and t["method"] in self.estimators}

    # one step of each phase, by whoever is allowed to do it; None when the phase has nothing left ------------
    def _quantizer_step(self, observation, allowed, rounding, activation, granularity=None):
        action = "PROPOSE_CANDIDATE" if rounding == "NEAREST" else "QUANTIZE_CANDIDATE"
        if action not in allowed and "base_pool_id" in (observation.get("action_guide") or {}).get(
                "PROPOSE_CANDIDATE", ""):
            action = "PROPOSE_CANDIDATE"          # 0.40 (CNN): one pool tool for every weight rounding
        if action not in allowed or (observation["task_id"], action) in self.refused:
            return None
        args = {"weight_formats": self.weight_formats} if self.weight_formats else {}
        if granularity:
            args["weight_granularity"] = granularity
        if self.activation_formats:
            args["activation_formats"] = list(self.activation_formats)
        if activation:
            args["activation"] = activation
        elif observation["versions"]["model"] != "m0":   # the baseline ranges do not cover a transformed model
            args["activation"] = {"range_method": "MINMAX", "calibration_samples": 256}
        if rounding != "NEAREST":
            args["rounding"] = rounding
        return self._action(observation, action, arguments=args)

    def _quantize(self, observation, allowed):
        if self.preview_quantizers is not None:
            return self._quantize_with_previews(observation, allowed)
        if observation["active_pool"] is None:
            return self._quantizer_step(observation, allowed, self.rounding, self.activation, self.weight_granularity)
        return None

    def _quantize_with_previews(self, observation, allowed):
        """Register and preview every listed quantizer, then keep the pool with the lowest preview (again for a new
        model version)."""
        model = observation["versions"]["model"]
        if self.preview_model != model:
            self.preview_model = model
            self.next_quantizer, self.proposed_pools, self.previews, self.chosen_pool = 0, [], {}, None
        if self.chosen_pool is not None:
            return None
        pending = [p for p in self.proposed_pools if p not in self.previews]
        if pending and "PREVIEW_POOL" in allowed and (observation["task_id"], "PREVIEW_POOL") not in self.refused:
            return self._action(observation, "PREVIEW_POOL",
                                arguments={"pool_id": pending[0], "calibration_samples": self.preview_samples})
        while self.next_quantizer < len(self.preview_quantizers):
            spec = self.preview_quantizers[self.next_quantizer]
            self.next_quantizer += 1
            step = self._quantizer_step(observation, allowed, spec.get("rounding", "NEAREST"), spec.get("activation"),
                                        spec.get("weight_granularity", self.weight_granularity))
            if step:
                return step
        if self.previews:
            self.chosen_pool = min(self.previews, key=self.previews.get)
        elif self.proposed_pools:
            self.chosen_pool = self.proposed_pools[-1]
        return None

    def _estimate(self, observation, allowed, *, diagnose=True, first_only=False):
        if diagnose and not self.view["diagnosed"] and "DIAGNOSE_RISK" in allowed:
            return self._action(observation, "DIAGNOSE_RISK")
        tables = self._tables(observation)
        for method in self.estimators[:1] if first_only else self.estimators:
            if method not in tables and f"USE_{method}" in allowed and \
                    (observation["task_id"], f"USE_{method}") not in self.refused:
                return self._action(observation, f"USE_{method}",
                                    arguments={"calibration_samples": self.samples, **self._pool_arg(observation)})
        return None

    def _search(self, observation, allowed, *, delegate_estimate):
        for tid in self._tables(observation).values():
            if tid not in self.view["solved"] and "SOLVE_MILP" in allowed:
                return self._action(observation, "SOLVE_MILP", arguments={"cost_table_id": tid, **self._pool_arg(observation)})
        if len(self._tables(observation)) < len(self.estimators):
            if delegate_estimate and "REQUEST_ESTIMATE" in allowed and observation["remaining_budget"]["tool_calls"] >= 2:
                method = next(m for m in self.estimators if m not in self._tables(observation))
                return self._action(observation, "REQUEST_ESTIMATE", budget={"tool_calls": 1},
                                    arguments={"task_request": self._estimate_request(observation, method)},
                                    summary="Compute the next estimator's cost table for a second allocation.")
            if not delegate_estimate:
                step = self._estimate(observation, allowed, diagnose=False)
                if step:
                    return step
        tables = self._tables(observation)
        found = self._active_candidates(observation)
        if tables and len(found) < self.min_candidates and "SOLVE_MILP" in allowed:
            first = tables.get(self.estimators[0], next(iter(tables.values())))
            return self._action(observation, "SOLVE_MILP", arguments={
                "cost_table_id": first, "exclude_candidate_ids": sorted(found), **self._pool_arg(observation)},
                summary="Next-best allocation of the first table, excluding those found so far.")
        return None

    def _validate(self, observation, allowed):
        candidates = self.view["candidates"]
        request = (observation["task"].get("request") or {}).get("task_spec") or {}
        asked = [r["id"] for r in request.get("input_refs", []) if r["kind"] == "candidate"]
        order = asked + sorted(c for c in candidates if c not in asked) if asked else sorted(candidates)
        for cid, c in ((c, candidates[c]) for c in order if c in candidates):
            if c["compiled"] and c["validation_value"] is None and cid not in self.failed and "FULL_EVAL" in allowed:
                return self._action(observation, "FULL_EVAL", arguments={"candidate_id": cid})
        return None

    # roles ----------------------------------------------------------------------------------------------
    def propose(self, role, observation):
        allowed = set(observation["allowed_actions"])
        view, step = self._normalize(observation)
        if step is not None:
            return step
        if role == "quantization_policy":
            return self._quantize(observation, allowed) or self._return(observation)
        if role == "evaluation":
            if observation["task"]["delegated_action"] == "REQUEST_FULL_EVAL":
                return self._validate(observation, allowed) or self._return(observation)
            return self._estimate(observation, allowed) or self._return(observation)
        if role == "search":
            return self._search(observation, allowed, delegate_estimate=True) or self._return(observation)
        return self._coordinate(observation, allowed)

    def _return(self, observation):
        return self._action(observation, "RETURN", targets=[], arguments=return_report(observation))

    def _pool_arg(self, observation):
        """pool_id of the chosen pool when previews chose one for the current model (tools default to the active)."""
        if self.preview_quantizers is not None and self.chosen_pool is not None and \
                self.preview_model == observation["versions"]["model"]:
            return {"pool_id": self.chosen_pool}
        return {}

    def _pool_ref(self, observation):
        return {"kind": "pool", "id": self._pool_id(observation)}

    def _estimate_request(self, observation, method):
        pool = self._pool_ref(observation)
        return task_request(f"Compute the {method} cost table of the active candidate pool.",
                            [("table", "cost_table", 1, [pool], {"coverage_policy": "REQUIRE_KNOWN",
                                                                  "methods": [method]})], inputs=[pool])

    def _coordinate(self, observation, allowed):
        candidates = self.view["candidates"]
        alone = "TUNE_QUANTIZER" not in allowed and "REQUEST_ESTIMATE" not in allowed   # SINGLE_AGENT
        model = observation["versions"]["model"]
        if self.preview_quantizers is not None and model in self.tuned and self.chosen_pool is None and \
                self.previews and self.preview_model == model:     # the task ended (e.g. its step limit) mid-list
            self.chosen_pool = min(self.previews, key=self.previews.get)
        previewing = self.preview_quantizers is not None and (self.chosen_pool is None or self.preview_model != model)
        if (self._pool_id(observation) is None or previewing) and alone:
            step = self._quantize(observation, allowed)
            if step is not None:
                return step
            if self._pool_id(observation) is None:
                return self._action(observation, "STOP", targets=[], summary="No candidate pool was registered.")
            # the previews chose a pool: go on with it
        elif self._pool_id(observation) is None or previewing:
            if self.preview_quantizers is not None and model in self.tuned:   # its one quantizer task has ended
                return self._action(observation, "STOP", targets=[], summary="No candidate pool was registered.")
            self.tuned.add(model)
            n = len(self.preview_quantizers or [None])
            budget = ({"tool_calls": 2 * n, "backend_calls": n} if self.preview_quantizers is not None
                      else {"tool_calls": 1})
            return self._action(
                observation, "TUNE_QUANTIZER", budget=budget, summary="Register the candidate pool.",
                arguments={"task_request": task_request("Register the candidate pool of the planned formats.",
                                                        [("pool", "pool", 1, [], {})])})
        if not self._tables(observation):
            if alone:
                return self._estimate(observation, allowed, first_only=True) or self._action(
                    observation, "STOP", targets=[], summary="No cost table could be built.")
            return self._action(observation, "REQUEST_ESTIMATE", budget={"tool_calls": 2},
                                arguments={"task_request": self._estimate_request(observation, self.estimators[0])},
                                summary=f"Diagnose the sites and compute the {self.estimators[0]} cost table.")
        if "RUN_SEARCH" in allowed:                                                     # FOUR_AGENT
            quantizer = self._active_quantizer(observation)
            if self._search_pending(observation) and quantizer not in self.search_delegated:
                self.search_delegated.add(quantizer)              # once per quantizer: no endless retries
                n, extra = len(self.estimators), max(self.min_candidates - 1, 0)
                pool = self._pool_ref(observation)
                tables = [{"kind": "cost_table", "id": t} for t in self._tables(observation).values()]
                spec = task_request("Find the allocations of every estimator's table under the hard constraints.",
                                    [("candidates", "candidate", self.min_candidates, [pool], {})],
                                    inputs=[pool] + tables)
                return self._action(observation, "RUN_SEARCH",
                                    budget={"tool_calls": 2 * n - 1 + extra, "backend_calls": n + extra},
                                    arguments={"task_request": spec},
                                    summary="Solve the allocation on every estimator's table.")
        else:                                                                           # the Coordinator searches
            step = self._search(observation, allowed, delegate_estimate=not alone)
            if step:
                return step
        usable = {cid: c for cid, c in candidates.items() if cid not in self.failed}
        for cid, c in usable.items():
            if not c["compiled"]:
                return self._action(observation, "REQUEST_COMPILE", arguments={"candidate_id": cid})
        if any(c["validation_value"] is None for c in usable.values()):
            if alone:
                step = self._validate(observation, allowed)
                if step:
                    return step
            else:
                cid = next(c for c in sorted(usable) if usable[c]["validation_value"] is None)
                ref = {"kind": "candidate", "id": cid}
                spec = task_request(f"Measure candidate {cid} on the fixed validation split.",
                                    [("validation", "validation", 1, [ref], {})], inputs=[ref])
                return self._action(observation, "REQUEST_FULL_EVAL", budget={"tool_calls": 1, "full_evaluations": 1},
                                    arguments={"task_request": spec},
                                    summary="Measure the compiled, unvalidated candidate on validation.")
        measured = [cid for cid, c in usable.items() if c["validation_value"] is not None]
        if not measured:
            return self._action(observation, "STOP", targets=[], summary="No candidate could be validated.")
        best = max(measured, key=lambda cid: candidates[cid]["validation_value"] *
                   (1 if observation["objective"]["direction"] == "max" else -1))
        incumbent = observation["incumbent"]
        reference = (observation.get("incumbent_summary") or {}).get("validation_value")   # also of an earlier model
        if best != incumbent and best not in self.no_gain and (incumbent is None or self._better(
                observation, candidates[best]["validation_value"], reference)):
            return self._action(observation, "ACCEPT", arguments={"candidate_id": best})
        return self._action(observation, "STOP", targets=[], summary="Every candidate is validated.")

    def record_result(self, role, proposal, result, *, task_id=None):
        if isinstance(proposal, dict) and proposal.get("action") == "READ_CONTEXT":
            resource = proposal["arguments"].get("resource")
            entry = next((v for (r, snap), v in self.pages.items() if r == resource and
                          v["next_cursor"] == proposal["arguments"].get("cursor")), None)
            if entry is not None and result.get("status") == "SUCCESS" and result.get("snapshot") in {
                    snap for (r, snap) in self.pages if r == resource}:
                key = {"cost_tables": "table_id", "candidate_pools": "pool_id", "candidates": "candidate_id"}[resource]
                entry["items"].update({item[key]: {k: v for k, v in item.items() if k != key} for item in result["items"]})
                entry["next_cursor"], entry["done"] = result["next_cursor"], not result["has_more"]
            elif entry is not None:              # STALE_CURSOR etc.: the next observation has a fresh catalog
                for key in [k for k, v in self.pages.items() if v is entry]:
                    del self.pages[key]
            return
        if isinstance(proposal, dict) and result.get("status") == "SUCCESS":
            if proposal.get("action") in ("PROPOSE_CANDIDATE", "QUANTIZE_CANDIDATE") and result.get("pool_id"):
                self.proposed_pools.append(result["pool_id"])
                auto = result.get("auto_preview") or {}
                if auto.get("status") == "SUCCESS":             # the Runtime previewed it already
                    self.previews[result["pool_id"]] = auto["preview"]["objective"]
            if proposal.get("action") == "PREVIEW_POOL" and isinstance(result.get("preview"), dict):
                self.previews[result["pool_id"]] = result["preview"]["objective"]
        if not isinstance(proposal, dict) or result.get("status") != "REJECTED":
            return
        if proposal["action"] in ("REQUEST_COMPILE", "FULL_EVAL"):
            self.failed.add(proposal["arguments"].get("candidate_id"))
        if proposal["action"] == "ACCEPT":
            self.no_gain.add(proposal["arguments"].get("candidate_id"))
        self.refused.add((task_id, proposal["action"]))
