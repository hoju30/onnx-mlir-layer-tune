"""Constraint and isolation tests use only the standard library."""

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

from agentic_mpq.tools import LegacyBaselineAdapter, solve_allocation, validate_allocation


def problem():
    return {"cost_unit": "bc_proxy", "context_id": "fp_reference",
            "backend": "EXHAUSTIVE_REFERENCE", "max_combinations": 10,
            "time_limit_seconds": 1,
            "constraints": {"max_size_bytes": 3, "max_bops": 5},
            "sites": [
                {"id": "left", "candidates": [
                    {"id": "low", "cost": 5, "size_bytes": 1, "bops": 1},
                    {"id": "high", "cost": 1, "size_bytes": 2, "bops": 4}]},
                {"id": "right", "candidates": [
                    {"id": "low", "cost": 7, "size_bytes": 1, "bops": 1},
                    {"id": "high", "cost": 2, "size_bytes": 2, "bops": 4}]}]}


class AllocationTests(unittest.TestCase):
    def test_resource_tradeoff_selects_actual_feasible_optimum(self):
        result = solve_allocation(problem())
        self.assertEqual(result["allocation"], {"left": "low", "right": "high"})
        self.assertEqual(result["objective"], 7)
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["backend"], "EXHAUSTIVE_REFERENCE")

    def test_rejects_extra_sites_and_exact_budget_overshoot(self):
        p = problem()
        self.assertFalse(validate_allocation(p, {"left": "low", "right": "low", "extra": "low"})["valid"])
        self.assertFalse(validate_allocation(p, {"left": "high", "right": "high"})["valid"])
        p["constraints"]["max_size_bytes"] = 3 - 1e-10
        self.assertFalse(validate_allocation(p, {"left": "low", "right": "high"})["valid"])

    def test_unknown_costs_units_contexts_and_dependencies_never_become_zero(self):
        for field, value in [("cost", None), ("cost", float("nan")),
                             ("cost_unit", "delta_nll"), ("context_id", "other"),
                             ("requires", {"other": "int4"})]:
            with self.subTest(field=field, value=value):
                p = problem()
                p["sites"][0]["candidates"][0][field] = value
                with self.assertRaises(ValueError):
                    solve_allocation(p)

    def test_no_unbounded_or_unlabelled_reference_fallback(self):
        p = problem()
        p["max_combinations"] = 3
        with self.assertRaises(ValueError):
            solve_allocation(p)
        p = problem()
        p["backend"] = None
        with self.assertRaises(ValueError):
            solve_allocation(p)
        p = problem()
        p["time_limit_seconds"] = float("inf")
        with self.assertRaises(ValueError):
            solve_allocation(p)

    def test_infeasible_and_unavailable_options(self):
        p = problem()
        for candidate in p["sites"][1]["candidates"]:
            candidate["supported"] = False
        self.assertEqual(solve_allocation(p)["status"], "INFEASIBLE")
        self.assertFalse(validate_allocation(p, {"left": "low", "right": "low"})["valid"])

    def test_pairwise_terms_are_not_silently_discarded(self):
        p = problem()
        p["pairwise_terms"] = [{"cost": .5}]
        with self.assertRaisesRegex(ValueError, "additive"):
            solve_allocation(p)

    def test_false_boolean_is_not_a_numeric_cost(self):
        p = problem()
        p["sites"][0]["candidates"][0]["cost"] = False
        with self.assertRaises(ValueError):
            solve_allocation(p)

    @unittest.skipUnless(importlib.util.find_spec("scipy") and importlib.util.find_spec("numpy"),
                         "SciPy MILP optional dependencies unavailable")
    def test_real_highs_matches_exhaustive_reference_under_both_constraints(self):
        p = problem()
        reference = solve_allocation(p)
        p["backend"] = "MILP_HIGHS"
        p["time_limit_seconds"] = 10
        result = solve_allocation(p)
        self.assertEqual(result["backend"], "MILP_HIGHS")
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["allocation"], reference["allocation"])
        self.assertEqual(result["objective"], reference["objective"])
        p["constraints"]["max_size_bytes"] = .5
        infeasible = solve_allocation(p)
        self.assertEqual(infeasible["status"], "INFEASIBLE")
        self.assertIsNone(infeasible["allocation"])


class LegacyAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = self.root / "repo"
        self.script = self.repo / "experiments/mixed_precision/run_native_auto.py"
        self.script.parent.mkdir(parents=True)

    def stub(self, body):
        self.script.write_text(body)
        return LegacyBaselineAdapter(self.repo)

    def test_plan_preserves_legacy_semantics_and_process_environment(self):
        adapter = self.stub("pass\n")
        before = dict(os.environ)
        run = self.root / "run"
        plan = adapter.plan(model="resnet18", run_dir=run, timeout_seconds=1)
        self.assertEqual(plan["cwd"], str(run))
        self.assertEqual(plan["quantization_semantics"]["activation"], "SIGNED_AFFINE_STATIC_MINMAX")
        self.assertFalse(plan["usable_for_agent_selection"])
        self.assertFalse(run.exists())
        self.assertEqual(before, dict(os.environ))

    def test_interpreter_symlink_is_preserved_in_subprocess_command(self):
        self.stub("pass\n")
        interpreter_link = self.root / "venv/bin/python"
        interpreter_link.parent.mkdir(parents=True)
        interpreter_link.symlink_to(Path(sys.executable).resolve())
        adapter = LegacyBaselineAdapter(self.repo, interpreter_link)
        plan = adapter.plan(model="resnet18", run_dir=self.root / "run", timeout_seconds=1)
        self.assertEqual(plan["command"][0], str(interpreter_link))
        self.assertNotEqual(plan["command"][0], str(interpreter_link.resolve()))

    def test_invoke_is_isolated_and_does_not_overwrite_previous_run(self):
        adapter = self.stub(
            "import json, os, pathlib, sys\n"
            "out=pathlib.Path(sys.argv[sys.argv.index('--out-dir')+1])\n"
            "out.mkdir()\n"
            "(out/'summary.json').write_text(json.dumps({'cwd':os.getcwd()}))\n")
        run = self.root / "run"
        result = adapter.invoke(model="resnet18", run_dir=run, timeout_seconds=2)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["legacy_results"]["cwd"], str(run))
        self.assertTrue((run / "legacy_report.json").is_file())
        with self.assertRaises(ValueError):
            adapter.invoke(model="resnet18", run_dir=run, timeout_seconds=2)

    def test_timeout_and_nonfinite_output_are_recorded_as_failures(self):
        adapter = self.stub("import time\ntime.sleep(5)\n")
        result = adapter.invoke(model="resnet18", run_dir=self.root / "timeout", timeout_seconds=.05)
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertTrue(result["timed_out"])
        adapter = self.stub(
            "import pathlib, sys\n"
            "out=pathlib.Path(sys.argv[sys.argv.index('--out-dir')+1])\n"
            "out.mkdir()\n(out/'summary.json').write_text('{\"loss\":NaN}')\n")
        result = adapter.invoke(model="resnet18", run_dir=self.root / "nonfinite", timeout_seconds=2)
        self.assertEqual(result["status"], "INVALID_RESULT")

    def test_missing_summary_is_not_success(self):
        result = self.stub("pass\n").invoke(model="resnet18", run_dir=self.root / "empty", timeout_seconds=2)
        self.assertEqual(result["status"], "INVALID_RESULT")


if __name__ == "__main__":
    unittest.main()
