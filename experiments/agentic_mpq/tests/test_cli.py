from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_mpq.cli import main
from agentic_mpq.demo import demo_model


class CLITests(unittest.TestCase):
    def invoke(self, args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(args)
        return code, out.getvalue(), err.getvalue()

    def test_graph_cli_writes_source_mapped_validated_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "model.json", Path(directory) / "profile/graph.json"
            source.write_text(json.dumps(demo_model()))
            code, _, err = self.invoke(["graph", str(source), "--output", str(output)])
            self.assertEqual(code, 0, err)
            graph = json.loads(output.read_text())
            self.assertEqual(graph["schema_version"], "qhhg/0.2")
            self.assertTrue(graph["source_mapping"])

    def test_failed_baseline_start_is_nonzero(self):
        with patch("agentic_mpq.cli.LegacyBaselineAdapter") as adapter:
            adapter.return_value.invoke.return_value = {"status": "FAILED_TO_START"}
            code, _, _ = self.invoke(["baseline-run", "--model", "resnet18", "--run-dir", "/tmp/unused", "--timeout-seconds", "1"])
            self.assertEqual(code, 1)

    def test_live_runs_need_allow_live_for_every_family(self):
        for command in ("cnn-run", "lm-run", "moe-run"):
            with self.subTest(command=command):
                code, _, err = self.invoke([command, "--context", "/nonexistent", "--output", "/tmp/unused",
                                            "--policy", "live"])
                self.assertEqual(code, 2)
                self.assertEqual(json.loads(err)["code"], "LIVE_DISABLED")

    def test_unbounded_solver_is_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.json"
            path.write_text("{}")
            with patch("agentic_mpq.cli.solve_allocation", return_value={"status": "UNBOUNDED"}):
                self.assertEqual(self.invoke(["solve", str(path)])[0], 1)


if __name__ == "__main__":
    unittest.main()
