"""MoE tool adapter, route semantics and the streamed-QDQ execution artifact, with a fake worker (no model)."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from agentic_mpq import moe_tools
from agentic_mpq.contracts import ContractError, digest
from agentic_mpq.moe_tools import MoEContext, MoEWorker, full_config, make_moe_pool, moe_evaluate_test
from agentic_mpq.policies import RulePolicy
from agentic_mpq.problems import build_problem
from agentic_mpq.runtime import Runtime
from agentic_mpq.storage import ArtifactStore
from agentic_mpq.tools import validate_allocation

try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

ROUTES = "a" * 64
PROJ = ("gate_proj", "up_proj", "down_proj")
UNKNOWN = {(1, 1)}                         # expert L1.E1: no calibration coverage
NO_RANGES = {"L0.E1.down_proj"}
PENALTY = {"int4": 0.05, "int6": 0.01, "int8": 0.0, "p8e1": 0.002, "f16": 0.0, "bf16": 0.0, "fp32": 0.0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def site_rows():
    rows = []
    for l in range(2):
        for e in range(2):
            for p in PROJ:
                observed = (l, e) not in UNKNOWN
                name = f"L{l}.E{e}.{p}"
                rows.append({"site_id": f"site:L{l:02d}:E{e:02d}:{p}", "name": name, "layer": l, "expert": e, "role": p,
                             "router": f"model.layers.{l}.mlp.gate.weight", "elements": 1000,
                             "routed_rows": 50 if observed else 0, "windows": 4 if observed else 0,
                             "macs_proxy": 1000.0 * (50 if observed else 0), "coverage": "OBSERVED" if observed else "UNKNOWN",
                             "has_ranges": observed and name not in NO_RANGES, "searched": observed})
    return rows


def make_context(root: Path) -> MoEContext:
    root.mkdir(parents=True, exist_ok=True)
    sites = site_rows()
    (root / "graph.json").write_text(json.dumps(moe_tools._structure(sites, {
        "num_hidden_layers": 2, "num_experts_per_tok": 1, "norm_topk_prob": False})))
    (root / "ranges.json").write_text("{}")
    files = {}
    for name in ["graph.json", "ranges.json"] + [f"{s}_{k}" for s in ("calibration", "validation", "test")
                                                 for k in ("tokens.npy", "routes_fp32.npz")]:
        if not (root / name).exists():
            (root / name).write_bytes(name.encode())
        files[name] = {"path": name, "sha256": sha(root / name)}
    datasets = {s: {"id": f"toy:{s}", "sample_ids": [f"{s}:{i}" for i in range(n)], "size": n}
                for s, n in (("calibration", 4), ("validation", 4), ("test", 6))}
    searched = [s for s in sites if s["searched"]]
    ref = {"weight_bytes": sum(s["elements"] for s in searched), "bops": sum(64 * s["macs_proxy"] for s in searched)}
    context = {"schema_version": moe_tools.CONTEXT_VERSION, "model_family": "moe_transformer",
               "model": {"key": "toy-moe", "sequence_length": 8, "num_hidden_layers": 2, "num_experts": 2,
                         "num_experts_per_tok": 1, "norm_topk_prob": False},
               "sites": sites, "datasets": datasets, "files": files, "int8_reference": ref,
               "resource_points": {"knee": {"R": 0.75, "max_weight_bytes": 0.75 * ref["weight_bytes"],
                                            "max_bops": 0.75 * ref["bops"]}},
               "fixed_outside_scope": {"unknown_sites": 3, "unknown_weight_bytes": 6000.0},
               "route_reference": {"calibration_routes_sha256": ROUTES}, "coverage": {}}
    (root / "context.json").write_text(json.dumps(context))
    return MoEContext(root)


class FakeMoEWorker:
    """Canned moe_worker responses; the DYNAMIC_SELF NLL follows the manifest's formats."""

    def __init__(self, *, routes=ROUTES, route_mode="DYNAMIC_SELF", drop=(), refresh_drop=()):
        self.calls, self.payloads, self.manifests = [], [], {}
        self.routes, self.route_mode, self.drop, self.refresh_drop = routes, route_mode, set(drop), set(refresh_drop)

    def call(self, op, work_dir, payload, timeout):
        Path(work_dir).mkdir(parents=True, exist_ok=False)
        self.calls.append(op)
        self.payloads.append((op, dict(payload)))
        dropped = self.drop | (self.refresh_drop if op == "refresh" else set())
        names = [s["name"] for s in site_rows() if s["searched"] and s["name"] not in dropped]
        if op == "diagnose":
            return {"sites": {s["name"]: {"routed_rows": s["routed_rows"], "weight_share": 0.1} for s in site_rows()},
                    "definitions": {}, "wall_seconds": 0.0}
        if op in ("bc", "refresh"):
            scale = 1.0 if op == "bc" else 1.5
            B = {n: {"int4": scale * (5 + k), "int6": 1.0, "int8": 0.1, "p8e1": 0.3} for k, n in enumerate(names)}
            C = {n: {"int8": 0.5, "p8e1": 0.2, "f16": 0.0} for n in names}
            route = {"mode": "FIXED_REFERENCE" if op == "bc" else "DYNAMIC_SELF_FORWARD_FIXED_BACKWARD",
                     "reference_routes_sha256": self.routes, "routes_sha256": "r" * 64, "policy": "test policy"}
            unknown = sorted(s["name"] for s in site_rows() if s["searched"] and s["name"] in dropped)
            return {"B": B, "C": C, "meta": {}, "unknown_coverage": unknown, "route_context": route,
                    "checks": {"grads_finite": True}, "timing": {}, "wall_seconds": 0.0}
        if op == "compile":
            path = f"/fake/{digest(payload['formats'])[:8]}.json"
            self.manifests[path] = payload["formats"]
            return {"verified": True, "manifest": path, "manifest_sha256": "m" * 64,
                    "config_checks": {"pass": True, "missing": 0}, "smoke": {"finite_nll": True},
                    "artifact_note": "fake", "wall_seconds": 0.0}
        if op in ("evaluate", "fixed_route_eval"):
            fm = self.manifests[payload["manifest"]]
            nll = 3.0 + sum(PENALTY[f["w"]] + PENALTY[f["a"]] for f in fm.values())
            if op == "fixed_route_eval":
                return {"metrics": {"nll": nll - 0.01, "ppl": 1.0}, "standard_errors": {"nll": 0.01},
                        "routes_sha256": ROUTES, "wall_seconds": 0.0}
            n = 4 if payload["split"] == "validation" else 6
            layer = {"layer": 0, "positions_with_changed_set": 0.1, "mean_overlap": 0.95}
            return {"split": payload["split"], "n": n, "targets": 7 * n, "metrics": {"nll": nll, "ppl": 1.0},
                    "standard_errors": {"nll": 0.01}, "route_mode": self.route_mode,
                    "routing_audit": {"per_layer": [layer], "positions_with_changed_set_mean": 0.1, "mean_overlap": 0.95},
                    "dispatch": {"bops_actual_dispatch": 1.0}, "per_window": "x", "wall_seconds": 0.0}
        raise AssertionError(op)


def proposal(action, *, arguments=None, action_id=None, targets=None):
    return {"action_id": action_id or f"t:{action}", "action": action,
            "targets": targets if targets is not None else [s["site_id"] for s in site_rows() if s["searched"]],
            "arguments": arguments or {}, "reason_codes": ["TEST"], "evidence_refs": [], "requested_budget": {},
            "on_failure": "KEEP_INCUMBENT"}


class MoEToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.context = make_context(self.root / "context")
        self.worker = FakeMoEWorker()

    def runtime(self, *, variant="SINGLE_AGENT", config=None, run="run", worker=None):
        config = config or self.context.experiment_config(point="knee", variant=variant)
        store = ArtifactStore(self.root / run)
        store.write("context_ref.json", {"context_dir": str(self.context.root), "context_sha256": sha(self.context.root / "context.json")})
        return Runtime(config, store, moe_tools.moe_tools(self.context, store.root, worker or self.worker,
                                                          max_solver_seconds=30),
                       set(self.context.allocation_sites), model={"model_id": "test"})

    def act(self, runtime, action, arguments=None):
        n = runtime.state["steps"]
        return runtime.execute("coordinator", proposal(action, arguments=arguments, action_id=f"a{n}:{action}"))

    def test_unknown_coverage_outside_search_and_protected(self):
        self.assertEqual(len(self.context.allocation_sites), 9)              # 12 projections, 3 UNKNOWN
        pool = make_moe_pool(self.context, ["int4", "int8"], ["int8", "p8e1"])
        self.assertNotIn("site:L01:E01:gate_proj", pool["sites"])
        no_ranges = [c["id"] for c in pool["sites"]["site:L00:E01:down_proj"]]
        self.assertEqual(no_ranges, ["int4+p8e1", "int8+p8e1"])              # no INT activation without ranges
        c = {x["id"]: x for x in pool["sites"]["site:L00:E00:up_proj"]}["int4+p8e1"]
        self.assertEqual((c["size_bytes"], c["bops"]), (500, 1000 * 50 * 4 * 8))
        candidate = {"allocation": {s: "int8" if s != "site:L00:E01:down_proj" else "int8+p8e1" for s in pool["sites"]},
                     "problem": {"sites": [{"id": s, "candidates": v} for s, v in pool["sites"].items()]}}
        fm = full_config(self.context, candidate)
        self.assertEqual(len(fm), 12)
        self.assertEqual(fm["L1.E1.down_proj"], {"w": "bf16", "a": "fp32"})
        self.assertEqual(fm["L0.E1.down_proj"], {"w": "int8", "a": "p8e1"})

    def test_experiment_semantics(self):
        config = self.context.experiment_config(point="knee")
        self.assertEqual(config["execution_backend"], "TORCH_STREAMED_QDQ")
        self.assertEqual(config["quality_route_mode"], "DYNAMIC_SELF")
        self.assertEqual(config["route_reference"], ROUTES)
        runtime = self.runtime()
        self.assertEqual(runtime.state["versions"]["routes"], ROUTES)
        self.assertEqual(runtime.observation()["experiment"]["model_family"], "moe_transformer")

    def test_missing_coverage_in_a_table_is_not_zero(self):
        runtime = self.runtime(worker=FakeMoEWorker(drop={"L0.E0.gate_proj"}))
        self.act(runtime, "PROPOSE_CANDIDATE")
        table = self.act(runtime, "USE_BC", {"calibration_samples": 4})
        self.assertEqual(table["status"], "SUCCESS", table)
        costs = runtime.state["cost_tables"][table["table_id"]]["costs"]["site:L00:E00:gate_proj"]
        self.assertTrue(all(v is None for v in costs.values()))
        result = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table["table_id"]})
        self.assertEqual(result["error"], "MISSING_COST")

    def test_table_of_other_reference_routes_is_rejected(self):
        runtime = self.runtime(worker=FakeMoEWorker(routes="b" * 64))
        self.act(runtime, "PROPOSE_CANDIDATE")
        result = self.act(runtime, "USE_BC", {"calibration_samples": 4})
        self.assertEqual(result["error"], "ROUTE_CONTEXT_MISMATCH")
        self.assertEqual(runtime.state["cost_tables"], {})

    def test_route_change_makes_committed_tables_stale(self):
        runtime = self.runtime()
        self.act(runtime, "PROPOSE_CANDIDATE")
        table = self.act(runtime, "USE_BC", {"calibration_samples": 4})["table_id"]
        runtime.config["route_reference"] = "c" * 64       # e.g. the context's reference routes were recomputed
        result = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table})
        self.assertEqual(result["error"], "ROUTE_CONTEXT_MISMATCH")

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_quality_must_be_dynamic_and_artifact_must_be_qdq(self):
        runtime = self.runtime(worker=FakeMoEWorker(route_mode="FIXED_REFERENCE"))
        self.act(runtime, "PROPOSE_CANDIDATE")
        table = self.act(runtime, "USE_BC", {"calibration_samples": 4})["table_id"]
        cid = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table})["candidate_id"]
        self.assertEqual(self.act(runtime, "REQUEST_COMPILE", {"candidate_id": cid})["status"], "SUCCESS")
        self.assertEqual(runtime.state["candidates"][cid]["compile_report"]["artifact_kind"], "qdq_manifest")
        result = self.act(runtime, "FULL_EVAL", {"candidate_id": cid})
        self.assertEqual(result["error"], "ROUTE_MODE_MISMATCH")
        self.assertIsNone(runtime.state["candidates"][cid].get("quality"))
        native = self.context.experiment_config(point="knee", variant="SINGLE_AGENT")
        native["execution_backend"] = "ONNX_MLIR_NATIVE"
        other = self.runtime(config=native, run="run_native")
        self.act(other, "PROPOSE_CANDIDATE")
        table = self.act(other, "USE_BC", {"calibration_samples": 4})["table_id"]
        cid = self.act(other, "SOLVE_MILP", {"cost_table_id": table})["candidate_id"]
        self.assertEqual(self.act(other, "REQUEST_COMPILE", {"candidate_id": cid})["error"], "BACKEND_MISMATCH")

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_refresh_and_fixed_route_diagnostic(self):
        runtime = self.runtime()
        self.act(runtime, "PROPOSE_CANDIDATE")
        table = self.act(runtime, "USE_BC", {"calibration_samples": 4})["table_id"]
        cid = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table})["candidate_id"]
        early = self.act(runtime, "REFRESH_SENSITIVITY", {"background_candidate_id": cid, "calibration_samples": 4})
        self.assertEqual(early["error"], "NOT_COMPILED")
        self.act(runtime, "REQUEST_COMPILE", {"candidate_id": cid})
        self.act(runtime, "FULL_EVAL", {"candidate_id": cid})
        refreshed = self.act(runtime, "REFRESH_SENSITIVITY", {"background_candidate_id": cid, "calibration_samples": 4})
        self.assertEqual(refreshed["status"], "SUCCESS", refreshed)
        t = runtime.state["cost_tables"][refreshed["table_id"]]
        self.assertEqual((t["method"], t["background_candidate_id"]), ("BC_REFRESH", cid))
        self.assertEqual(t["route_context"]["mode"], "DYNAMIC_SELF_FORWARD_FIXED_BACKWARD")
        self.assertIn("test policy", t["definition"])
        manifest = self.worker.payloads[-1][1]
        self.assertEqual(manifest["manifest"], runtime.state["candidates"][cid]["compile_report"]["manifest"])
        diag = self.act(runtime, "CONDITIONAL_EVAL", {"candidate_id": cid})
        self.assertEqual(diag["status"], "SUCCESS", diag)
        self.assertEqual(diag["summary"]["route_mode"], "FIXED_REFERENCE")
        self.assertAlmostEqual(diag["summary"]["route_shift_effect"], 0.01)
        index = runtime.state["evidence_index"][diag["evidence_name"]]
        self.assertEqual(index["versions"]["routes"], ROUTES)
        self.assertEqual(runtime.state["candidates"][cid]["quality"]["route_mode"], "DYNAMIC_SELF")

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_rule_policy_end_to_end_each_variant(self):
        for variant in ("FOUR_AGENT", "THREE_AGENT", "SINGLE_AGENT"):
            with self.subTest(variant=variant):
                self.worker = FakeMoEWorker()
                runtime = self.runtime(variant=variant, run=f"run_{variant}")
                report = runtime.run(RulePolicy(estimators=("BC",), calibration_samples=4))
                self.assertEqual(report["status"], "STOPPED", report)
                state = runtime.state
                best = state["candidates"][state["incumbent"]]
                self.assertEqual(best["quality"]["route_mode"], "DYNAMIC_SELF")
                self.assertEqual(best["compile_report"]["backend"], "TORCH_STREAMED_QDQ")
                self.assertTrue(validate_allocation(best["problem"], best["allocation"])["valid"])
                self.assertEqual([e for e in state["events"] if e.get("status") == "REJECTED"], [])
                compiled = [p for op, p in self.worker.payloads if op == "compile"]
                self.assertTrue(all(len(p["formats"]) == 12 for p in compiled))     # explicit, UNKNOWN protected
                values = [c["quality"]["value"] for c in state["candidates"].values() if c.get("quality")]
                self.assertEqual(best["quality"]["value"], min(values))
        test = moe_evaluate_test(self.context, runtime.store.root, self.worker)
        self.assertEqual((test["n"], test["route_mode"]), (6, "DYNAMIC_SELF"))
        with self.assertRaises(ContractError):
            moe_evaluate_test(self.context, runtime.store.root, self.worker)

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_refresh_uncovered_sites_are_kept_not_priced(self):
        worker = FakeMoEWorker(refresh_drop={"L0.E0.down_proj"})
        runtime = self.runtime(worker=worker)
        self.act(runtime, "PROPOSE_CANDIDATE")
        table = self.act(runtime, "USE_BC", {"calibration_samples": 4})["table_id"]
        cid = self.act(runtime, "SOLVE_MILP", {"cost_table_id": table})["candidate_id"]
        self.act(runtime, "REQUEST_COMPILE", {"candidate_id": cid})
        refreshed = self.act(runtime, "REFRESH_SENSITIVITY", {"background_candidate_id": cid, "calibration_samples": 4})
        self.assertEqual(refreshed["unknown_coverage_sites"], ["site:L00:E00:down_proj"])
        self.assertIn("SELECT_SEARCH_SCOPE", refreshed["search_note"])
        self.assertEqual(self.act(runtime, "SOLVE_MILP", {"cost_table_id": refreshed["table_id"]})["error"], "MISSING_COST")
        free = [s for s in self.context.allocation_sites if s != "site:L00:E00:down_proj"]
        n = runtime.state["steps"]
        scoped = runtime.execute("coordinator", proposal("SELECT_SEARCH_SCOPE", targets=free, action_id=f"s{n}", arguments={
            "base_pool_id": runtime.state["active_pool"], "from_candidate_id": cid}))
        self.assertEqual(scoped["status"], "SUCCESS", scoped)
        result = self.act(runtime, "SOLVE_MILP", {"cost_table_id": refreshed["table_id"], "pool_id": scoped["pool_id"]})
        self.assertIn(result["status"], ("OPTIMAL", "FEASIBLE"), result)
        new = runtime.state["candidates"][result["candidate_id"]]
        self.assertEqual(new["allocation"]["site:L00:E00:down_proj"],
                         runtime.state["candidates"][cid]["allocation"]["site:L00:E00:down_proj"])
        self.assertTrue(any(f["method"] == "BC_REFRESH" for f in new["found_by"]))
        problem = build_problem(runtime.state["pools"][scoped["pool_id"]], runtime.state["cost_tables"][refreshed["table_id"]],
                                runtime.config["constraints"], backend="MILP_HIGHS", time_limit_seconds=30)
        self.assertEqual(problem["forced_sites_without_cost"], ["site:L00:E00:down_proj"])
        forced = next(s for s in problem["sites"] if s["id"] == "site:L00:E00:down_proj")["candidates"]
        self.assertEqual(len(forced), 1)
        self.assertTrue(forced[0]["cost_unknown"])

    def test_bc_offers_only_full_calibration(self):
        runtime = self.runtime()
        self.act(runtime, "PROPOSE_CANDIDATE")
        self.assertEqual(self.act(runtime, "USE_BC", {"calibration_samples": 2})["error"], "SCHEMA_INVALID")

    def test_moe_worker_script(self):
        mixed = self.root / "mixed"
        mixed.mkdir()
        (mixed / "run_cnn_baselines.py").write_text("")
        worker = MoEWorker(sys.executable, mixed, context_dir=self.context.root)
        self.assertEqual(worker.script.name, "moe_worker.py")
        with self.assertRaises(ContractError):
            worker.call("no_such_op", self.root / "w", {}, 60)


if __name__ == "__main__":
    unittest.main()
