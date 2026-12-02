"""H3 evaluation matrix, launcher bookkeeping and analysis (synthetic runs; no workers)."""
import json
import math
from pathlib import Path
import stat
import tempfile
import unittest

from agentic_mpq import h3_eval

try:
    import numpy as np
except ImportError:                                   # pragma: no cover
    np = None


class MatrixTests(unittest.TestCase):
    def test_grid_has_one_default_cell_then_search_then_agents(self):
        for setting in h3_eval.SETTINGS:
            runs = h3_eval.matrix(setting)
            ids = [r["id"] for r in runs]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual([r["kind"] for r in runs], ["grid"] * 8 + ["search"] + ["agent"] * 3)
            self.assertEqual([r["id"] for r in runs if r.get("default")], ["grid_wdefault_adefault_nearest"])

    def test_commands_follow_the_spec(self):
        root = Path("/r")
        lm = {r["id"]: r for r in h3_eval.matrix("qwen3_aggressive")}
        cmd = h3_eval.command(root, "qwen3_aggressive", lm["grid_wwide_awide_adaround"])
        self.assertIn("lm-run", cmd)
        self.assertEqual(cmd[cmd.index("--rule-rounding") + 1], "ADAROUND")
        self.assertEqual(cmd[cmd.index("--rule-activation-formats") + 1], "int4,int5,int6,int7,int8")
        self.assertEqual(cmd[cmd.index("--point") + 1], "aggressive")
        default = h3_eval.command(root, "qwen3_aggressive", lm["grid_wdefault_adefault_nearest"])
        self.assertNotIn("--rule-weight-formats", default)
        search = h3_eval.command(root, "qwen3_aggressive", lm["search"])
        self.assertEqual(search[search.index("--variant") + 1], "SINGLE_AGENT")
        self.assertEqual(search[search.index("--rule-preview-samples") + 1], "2")
        self.assertEqual(json.loads(search[search.index("--rule-preview-quantizers") + 1]), h3_eval.PREVIEW_LIST)
        self.assertEqual(search[search.index("--rule-activation-formats") + 1], "int4,int5,int6,int7,int8,p8e1,f16")
        self.assertTrue(search[search.index("--budgets") + 1].endswith("budgets_lm.json"))
        cnn = {r["id"]: r for r in h3_eval.matrix("resnet18_aggressive")}
        agent = h3_eval.command(root, "resnet18_aggressive", cnn["agent_2"])
        self.assertIn("cnn-run", agent)
        self.assertEqual(agent[agent.index("--probe") + 1], "/r/resnet18_aggressive/agent_2/probe/probe.json")
        self.assertNotIn("--rule-preview-samples", h3_eval.command(root, "resnet18_aggressive", cnn["search"]))

    def test_extra_agent_runs_interleave_profiles(self):
        specs = h3_eval.extra_agents([4, 5], ["0.39", "0.36"])
        self.assertEqual([s["id"] for s in specs], ["agent_4", "agent_4.prompt036", "agent_5", "agent_5.prompt036"])
        cmd = h3_eval.command(Path("/r"), "resnet18_aggressive", specs[1])
        self.assertEqual(cmd[cmd.index("--prompt-profile") + 1], "0.36")
        # H3's main agent runs are pinned to its frozen version (0.39) now that the default tools are 0.40
        main = h3_eval.command(Path("/r"), "resnet18_aggressive", specs[0])
        self.assertEqual(main[main.index("--prompt-profile") + 1], "0.39")
        self.assertEqual([s["id"] for s in h3_eval.extra_agents([6], ["0.40"])], ["agent_6.prompt040"])
        planned = [r for r in h3_eval.matrix("resnet18_aggressive") if r["kind"] == "agent"]
        self.assertEqual({r["profile"] for r in planned}, {"0.39"})
        lm = next(r for r in h3_eval.matrix("qwen3_aggressive") if r["kind"] == "agent")
        self.assertNotIn("--prompt-profile", h3_eval.command(Path("/r"), "qwen3_aggressive", lm))   # one LM version

    def test_rule_budgets_do_not_bind(self):
        for family in ("cnn", "lm"):
            rule, agent = h3_eval.rule_budgets(family), h3_eval.BUDGETS[family]
            self.assertEqual(rule["resources"]["tool_seconds"], 2 * agent["resources"]["tool_seconds"])
            self.assertEqual(rule["resources"]["llm_micro_usd"], 0)
            self.assertEqual(agent["resources"]["llm_micro_usd"], 300_000)


class LauncherTests(unittest.TestCase):
    def test_interrupted_run_is_moved_aside_and_failures_are_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub = root / "python"
            stub.write_text("#!/bin/sh\nexit 3\n")
            stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
            spec = h3_eval.matrix("resnet18_aggressive")[0]
            d = root / "resnet18_aggressive" / spec["id"]
            (d / "run").mkdir(parents=True)                         # a run that never reached its test
            entry = h3_eval.run_one(root, "resnet18_aggressive", spec, python=stub)
            self.assertEqual((entry["status"], entry["exit"]), ("RUN_FAILED", 3))
            aside = [p for p in (root / "resnet18_aggressive").iterdir() if ".aborted-" in p.name]
            self.assertEqual(len(aside), 1)
            self.assertTrue((aside[0] / "ABORTED.txt").exists())
            self.assertTrue(h3_eval.finished(d))                     # not retried
            self.assertEqual(h3_eval.run_one(root, "resnet18_aggressive", spec, python=stub)["status"],
                             "SKIPPED_DONE")

    def test_prune_removes_only_large_compiled_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "tool_runs" / "c1" / "lib").mkdir(parents=True)
            big = run / "tool_runs" / "c1" / "lib" / "model.constants.bin"
            with open(big, "wb") as f:
                f.truncate(h3_eval.PRUNE_MIN_BYTES)
            (run / "tool_runs" / "c1" / "lib" / "small.so").write_bytes(b"x")
            (run / "test_report.json").write_text("{}")
            self.assertEqual(h3_eval.prune(run), h3_eval.PRUNE_MIN_BYTES)
            self.assertFalse(big.exists())
            self.assertTrue((run / "tool_runs" / "c1" / "lib" / "small.so").exists())
            self.assertTrue((run / "test_report.json").exists())
            listed = json.loads((run / "pruned.json").read_text())["files"]
            self.assertEqual([f["path"] for f in listed], ["tool_runs/c1/lib/model.constants.bin"])

    def test_a_failed_probe_is_retried_then_left_unfinished(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub = root / "python"
            stub.write_text("#!/bin/sh\necho probe >> \"$(dirname \"$0\")/calls\"\nexit 2\n")
            stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
            spec = h3_eval.matrix("resnet18_aggressive")[-1]
            entry = h3_eval.run_one(root, "resnet18_aggressive", spec, python=stub,
                                    env={"OPENROUTER_API_KEY": "x"}, retry_seconds=(0, 0))
            self.assertEqual(entry["status"], "PROBE_FAILED")
            self.assertEqual(len((root / "calls").read_text().split()), 3)      # the first try and two retries
            d = root / "resnet18_aggressive" / spec["id"]
            self.assertFalse(h3_eval.finished(d))                              # a later run tries again
            self.assertTrue(Path(entry["moved_to"], "ABORTED.txt").exists())

    def test_agent_runs_need_the_key_in_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = h3_eval.matrix("qwen3_aggressive")[-1]
            with self.assertRaises(SystemExit):
                h3_eval.run_one(Path(tmp), "qwen3_aggressive", spec, env={})


@unittest.skipIf(np is None, "numpy not installed")
class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_run(self, setting, rid, *, shift, validation, family="lm", llm=None, incumbent=True):
        d = self.root / setting / rid / "run"
        d.mkdir(parents=True)
        rng = np.random.default_rng(sum(map(ord, rid)))
        if family == "lm":
            count = np.full(64, 127)
            base = np.random.default_rng(7).normal(3.4, 0.4, 64) * count
            ce = base + shift * count + rng.normal(0, 0.002, 64) * count
            np.savez(d / "pw.npz", ce=ce, count=count, top1=np.zeros(64))
            report = {"per_window": str(d / "pw.npz"), "metrics": {"nll": float(ce.sum() / count.sum())},
                      "validation_quality": {"value": validation, "per_window": str(d / "pw.npz")}}
        else:
            base = np.random.default_rng(7).random(2000) < 0.7
            flip = rng.random(2000) < abs(shift)
            correct = np.where(flip, shift < 0, base)
            np.savez(d / "pi.npz", correct1=correct, loss=1.0 - correct + 0.1, pred=np.zeros(2000),
                     correct5=correct)
            report = {"per_image": str(d / "pi.npz"), "metrics": {"top1": float(correct.mean())},
                      "validation_quality": {"value": validation}}
        if incumbent:
            (d / "test_report.json").write_text(json.dumps(report))
        else:
            (d.parent / "NO_TEST.json").write_text(json.dumps({"status": "NO_INCUMBENT"}))
        state = {"grants": {"global": {"used": {"tool_seconds": 100, "full_evaluations": 2}}},
                 "tool_seconds_total": 90, "elapsed_seconds": 120, "steps": 10, "pools": {}, "candidates": {}}
        (d / "state.json").write_text(json.dumps(state))
        if llm is not None:
            (d / "llm_usage.json").write_text(json.dumps({"cost_usd_reported": llm}))

    def lm_setting(self, agents, *, tuned_shift=-0.05, failed=()):
        s = "qwen3_aggressive"
        for spec in h3_eval.matrix(s):
            if spec["kind"] == "grid":
                shift = 0.0 if spec["default"] else (tuned_shift if spec["id"] == "grid_wwide_adefault_nearest" else 0.01)
                val = 3.0 + shift
                self.make_run(s, spec["id"], shift=shift, validation=val)
        self.make_run(s, "search", shift=tuned_shift / 2, validation=3.0)
        for i, shift in enumerate(agents, 1):
            self.make_run(s, f"agent_{i}", shift=shift, validation=3.0, llm=0.01,
                          incumbent=f"agent_{i}" not in failed)
        return h3_eval.analyze_setting(self.root, s)

    def test_lm_gap_closure_and_pass(self):
        r = self.lm_setting([-0.04, -0.03, -0.01])
        self.assertEqual(r["tuned"]["id"], "grid_wwide_adefault_nearest")
        self.assertTrue(r["gap"]["nll"]["measurable"])
        gs = [r["runs"][f"agent_{i}"]["nll"]["G"] for i in (1, 2, 3)]
        for g, want in zip(gs, (0.8, 0.6, 0.2)):
            self.assertAlmostEqual(g, want, delta=0.08)
        self.assertEqual(r["status"], "PASS")
        self.assertAlmostEqual(r["G_median"], 0.6, delta=0.08)
        self.assertAlmostEqual(r["runs"]["search"]["nll"]["G"], 0.5, delta=0.08)
        self.assertEqual(r["tuning_cost"]["runs"], 8)

    def test_a_significantly_worse_agent_fails_the_setting(self):
        r = self.lm_setting([-0.05, -0.05, 0.03])
        self.assertIn("agent_3", r["agents_significantly_worse"])
        self.assertEqual(r["status"], "FAIL")

    def test_further_agent_runs_join_the_median(self):
        r = self.lm_setting([-0.04, -0.03, 0.0])
        self.assertAlmostEqual(r["G_median"], 0.6, delta=0.08)
        for i, shift in ((4, 0.0), (5, 0.0)):
            self.make_run("qwen3_aggressive", f"agent_{i}", shift=shift, validation=3.0, llm=0.01)
        self.make_run("qwen3_aggressive", "agent_4.prompt036", shift=-0.05, validation=3.0, llm=0.01)
        r = h3_eval.analyze_setting(self.root, "qwen3_aggressive")
        self.assertEqual(sorted(r["agent_runs"]["tested"]), ["agent_1", "agent_2", "agent_3", "agent_4", "agent_5"])
        self.assertAlmostEqual(r["G_median"], 0.0, delta=0.08)                 # 5 runs: 80%, 60%, 0, 0, 0
        self.assertEqual(r["status"], "FAIL")

    def test_an_agent_without_a_configuration_counts_as_failing(self):
        r = self.lm_setting([-0.05, -0.05, -0.05], failed=("agent_2",))
        self.assertEqual(r["agent_runs"]["without_test"], ["agent_2"])
        self.assertEqual(r["status"], "FAIL")

    def test_unmeasurable_gap_is_scored_as_not_inferior(self):
        r = self.lm_setting([0.0, 0.0, 0.0], tuned_shift=0.0)
        self.assertFalse(r["gap"]["nll"]["measurable"])
        self.assertIsNone(r["runs"]["agent_1"]["nll"]["G"])
        self.assertEqual(r["status"], "NOT_INFERIOR")
        summary = h3_eval.overall([r, {**r, "setting": "resnet18_aggressive", "status": "PASS"}])
        self.assertEqual(summary["conclusion"], "PARTIAL")
        self.assertEqual(summary["unscored"], {"qwen3_aggressive": "NOT_INFERIOR"})

    def test_a_moved_run_reads_its_own_per_sample_file(self):
        self.lm_setting([-0.04, -0.03, -0.01])
        s = self.root / "qwen3_aggressive"
        (s / "agent_1").rename(s / "agent_1.old")                     # moved aside after it finished
        self.make_run("qwen3_aggressive", "agent_1", shift=0.05, validation=3.0, llm=0.01)
        old = h3_eval.load_test(s / "agent_1.old" / "run", "lm")
        new = h3_eval.load_test(s / "agent_1" / "run", "lm")
        self.assertNotAlmostEqual(h3_eval.quality(old["test"], "nll"), h3_eval.quality(new["test"], "nll"), places=3)
        self.assertLess(h3_eval.quality(old["test"], "nll"), h3_eval.quality(new["test"], "nll"))

    def test_paired_matches_the_lm_tool_ratio_estimator(self):
        from agentic_mpq.lm_tools import paired_window_differences
        rng = np.random.default_rng(1)
        count = rng.integers(100, 128, 32)
        a, b = rng.normal(3, 0.3, 32) * count, rng.normal(3.1, 0.3, 32) * count
        np.savez(self.root / "a.npz", ce=a, count=count)
        np.savez(self.root / "b.npz", ce=b, count=count)
        tool = paired_window_differences(self.root / "a.npz", "v", {"b": {"quality": {
            "dataset_id": "v", "per_window": str(self.root / "b.npz")}}})["b"]
        diff, se = h3_eval.paired({"ce": a, "count": count}, {"ce": b, "count": count}, "nll")
        self.assertAlmostEqual(diff, tool["diff"], places=12)
        self.assertAlmostEqual(se, tool["se"], places=12)

    def test_overall_needs_both_settings(self):
        a, b = list(h3_eval.SETTINGS)
        self.assertEqual(h3_eval.overall([{"setting": a, "status": "PASS"}])["conclusion"], "INCOMPLETE")
        both = [{"setting": a, "status": "PASS"}, {"setting": b, "status": "PASS"}]
        self.assertEqual(h3_eval.overall(both)["conclusion"], "SUPPORTED")
        self.assertEqual(h3_eval.overall([both[0], {"setting": b, "status": "FAIL"}])["conclusion"], "PARTIAL")
        self.assertEqual(h3_eval.overall([{"setting": a, "status": "FAIL"}, {"setting": b, "status": "FAIL"}])
                         ["conclusion"], "NOT_SUPPORTED")
        self.assertEqual(h3_eval.overall([both[0], {"setting": b, "status": "INCOMPLETE"}])["conclusion"],
                         "INCOMPLETE")

    def test_cnn_uses_the_error_rate_and_loss(self):
        s = "resnet18_aggressive"
        for spec in h3_eval.matrix(s):
            if spec["kind"] == "grid":
                shift = 0.0 if spec["default"] else (-0.1 if spec["id"] == "grid_wwide_adefault_adaround" else 0.0)
                self.make_run(s, spec["id"], shift=shift, validation=0.7 - shift, family="cnn")
        r = h3_eval.analyze_setting(self.root, s)
        self.assertEqual(r["tuned"]["id"], "grid_wwide_adefault_adaround")
        self.assertEqual(set(r["gap"]), {"err", "loss"})
        self.assertLess(r["runs"]["grid_wwide_adefault_adaround"]["err"]["vs_default"], 0)
        self.assertEqual(r["status"], "INCOMPLETE")                    # no agent runs yet
        self.assertTrue(math.isclose(r["runs"]["grid_wwide_adefault_adaround"]["err"]["G"], 1.0))


if __name__ == "__main__":
    unittest.main()
