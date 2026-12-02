"""Regressions for reports/transformer_moe_review_20261114.md (each failed before its fix)."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from agentic_mpq.common_tools import _feasible
from agentic_mpq.contracts import ContractError

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

PKG = Path(__file__).resolve().parents[1] / "src" / "agentic_mpq"
MIXED = Path(__file__).resolve().parents[2] / "mixed_precision"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker_module(name):
    """lm_worker / moe_worker as plain modules (the workers' own import path)."""
    if str(PKG) not in sys.path:
        sys.path.insert(0, str(PKG))
    return __import__(name)


class TempDir(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)


# 1. the C term must use the quantizer's fixed ranges, not the calibration prefix's
@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class FixedRangeInjectionTests(TempDir):
    def test_site_ranges_are_replaced_and_others_kept(self):
        lw = worker_module("lm_worker")
        sites = [{"node": "n0", "input_tensor": "x0", "output_tensor": "y0"},
                 {"node": "n1", "input_tensor": "x1", "output_tensor": "y1"}]
        fixed = {"x0": [-2.0, 2.0], "y0": [-4.0, 4.0], "x1": [-1.0, 1.0], "y1": [-3.0, 3.0]}
        measured = {"n0": {"x": [-1.0, 1.0], "y": [-4.0, 4.0]}, "n1": {"x": [-1.0, 1.0], "y": [-3.0, 3.0]},
                    "add": {"a": [0.0, 1.0], "b": [0.0, 1.0], "y": [0.0, 2.0]}}
        path = self.root / "ranges_by_point.json"
        path.write_text(json.dumps(measured))
        worst = lw.inject_ranges(path, lw.fixed_points(sites, fixed))
        after = json.loads(path.read_text())
        self.assertEqual(after["n0"], {"x": [-2.0, 2.0], "y": [-4.0, 4.0]})
        self.assertEqual(after["add"], measured["add"])
        self.assertAlmostEqual(worst, 0.5)                     # prefix x0 range was half the fixed one

    def test_native_bc_wires_the_injection_into_the_errors_builds(self):
        source = (PKG / "lm_worker.py").read_text()
        body = source[source.index("def _native_bc"):source.index("def _onnx_weights")]
        self.assertIn("nbp.stats_build = stats_runs, stats_build", body.replace("nbp.stats_runs, ", ""))
        self.assertIn('env.get("MIXEDP_STATS_RANGES")', body)
        self.assertIn("fixed-ranges-v1", body)                # pre-fix caches are not reused


# 2. pool feasibility: independent lower bounds, not the smallest-size configuration
class FeasibilityTests(unittest.TestCase):
    def test_trade_off_between_size_and_bops_is_not_rejected(self):
        sites = {"s": [{"id": "int4+f16", "size_bytes": 50, "bops": 64}, {"id": "int6", "size_bytes": 75, "bops": 48}]}
        _feasible(sites, {"max_size_bytes": 75, "max_bops": 56}, "x")       # int6 meets both caps

    def test_a_violated_lower_bound_is_still_rejected(self):
        sites = {"s": [{"id": "a", "size_bytes": 50, "bops": 64}, {"id": "b", "size_bytes": 75, "bops": 60}]}
        with self.assertRaises(ContractError):
            _feasible(sites, {"max_size_bytes": 100, "max_bops": 56}, "x")    # no candidate has BOPs <= 56
        with self.assertRaises(ContractError):
            _feasible(sites, {"max_size_bytes": 40, "max_bops": 100}, "x")


# 3. model / artifact identity
@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class ModelIdentityTests(TempDir):
    def version(self):
        folder = self.root / "m1"
        folder.mkdir()
        for name, text in (("model.onnx", "proto"), ("model.onnx.data", "weights"), ("ranges.json", "{}"),
                           ("scales.npz", "s")):
            (folder / name).write_text(text)
        return {"onnx": str(folder / "model.onnx"), "onnx_sha256": sha(folder / "model.onnx"),
                "onnx_data_sha256": sha(folder / "model.onnx.data"), "ranges": str(folder / "ranges.json"),
                "ranges_sha256": sha(folder / "ranges.json"), "scales": str(folder / "scales.npz"),
                "scales_sha256": sha(folder / "scales.npz")}

    def test_changed_external_weights_of_a_version_are_rejected(self):
        lw = worker_module("lm_worker")
        v = self.version()
        lw._version({"model_version": v})
        (self.root / "m1" / "model.onnx.data").write_text("other weights")
        with self.assertRaises(RuntimeError):
            lw._version({"model_version": v})

    def test_model_key_covers_the_external_weights(self):
        lw = worker_module("lm_worker")
        v = self.version()
        a = lw._model_key({"model_version": v})
        (self.root / "m1" / "model.onnx.data").write_text("other weights")
        b = lw._model_key({"model_version": {**v, "onnx_data_sha256": sha(self.root / "m1" / "model.onnx.data")}})
        self.assertNotEqual(a, b)
        ctx = {"model": {"onnx_hashes": {"model.onnx": "p" * 64, "model.onnx.data": "d" * 64}}}
        c = lw._model_key({"_context": ctx})
        d = lw._model_key({"_context": {"model": {"onnx_hashes": {"model.onnx": "p" * 64, "model.onnx.data": "e" * 64}}}})
        self.assertNotEqual(c, d)

    def test_verified_file_stamp_does_not_hide_a_change(self):
        lw = worker_module("lm_worker")
        f = self.root / "weights.bin"
        f.write_bytes(b"abc")
        digest = sha(f)
        lw._verify_file(f, digest, self.root / "cache")
        lw._verify_file(f, digest, self.root / "cache")             # stamp hit
        f.write_bytes(b"abd")
        with self.assertRaises(RuntimeError):
            lw._verify_file(f, digest, self.root / "cache")

    def test_compiled_artifact_digest_detects_changed_constants(self):
        lw = worker_module("lm_worker")
        lib = self.root / "lib"
        lib.mkdir()
        (lib / "candidate.so").write_bytes(b"so")
        (lib / "candidate.constants.bin").write_bytes(b"w1")
        before = lw.artifact_digest(lib / "candidate.so")
        (lib / "candidate.constants.bin").write_bytes(b"w2")
        self.assertNotEqual(before, lw.artifact_digest(lib / "candidate.so"))


@unittest.skipUnless(HAVE_NUMPY and (MIXED / "olmoe_common.py").exists(), "numpy / research code missing")
class ManifestBindingTests(TempDir):
    def setUp(self):
        super().setUp()
        self.mw = worker_module("moe_worker")
        ctx, model = self.root / "ctx", self.root / "model"
        ctx.mkdir()
        model.mkdir()
        (model / "shard.safetensors").write_bytes(b"weights")
        self.context = {"model": {"model_dir": str(model), "checkpoint_hashes": {"shard.safetensors": sha(model / "shard.safetensors")}}}
        (ctx / "context.json").write_text(json.dumps(self.context))
        (ctx / "ranges.json").write_text(json.dumps({"L0.E0.gate_proj": {"x": [-1, 1], "y": [-1, 1]}}))
        manifest = {"context_sha256": sha(ctx / "context.json"), "route_policy": "DYNAMIC_SELF",
                    "checkpoint": {"model_dir": str(model), "hashes": self.context["model"]["checkpoint_hashes"]},
                    "ranges": {"path": str(ctx / "ranges.json"), "sha256": sha(ctx / "ranges.json")},
                    "code_sha256": self.mw._code_hashes(MIXED)}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        self.ctx, self.model = ctx, model

    def request(self):
        return {"manifest": str(self.root / "manifest.json"), "manifest_sha256": sha(self.root / "manifest.json"),
                "context_dir": str(self.ctx), "_context": json.loads((self.ctx / "context.json").read_text()),
                "cache_dir": str(self.root / "cache")}

    def test_manifest_holds_while_its_inputs_hold(self):
        self.mw._manifest(self.request(), MIXED)

    def test_changed_ranges_or_context_are_rejected(self):
        (self.ctx / "ranges.json").write_text(json.dumps({"L0.E0.gate_proj": {"x": [-2, 2], "y": [-1, 1]}}))
        with self.assertRaisesRegex(RuntimeError, "ranges"):
            self.mw._manifest(self.request(), MIXED)

    def test_changed_checkpoint_bytes_are_rejected_before_any_op(self):
        request = {**self.request(), "_context": self.context}
        self.mw._verify_checkpoint(request)
        (self.model / "shard.safetensors").write_bytes(b"other weights")
        with self.assertRaises(RuntimeError):
            self.mw._verify_checkpoint(request)

    def test_manifest_without_context_binding_is_rejected(self):
        m = json.loads((self.root / "manifest.json").read_text())
        del m["context_sha256"]
        (self.root / "manifest.json").write_text(json.dumps(m))
        with self.assertRaisesRegex(RuntimeError, "context"):
            self.mw._manifest(self.request(), MIXED)


# 4. a run's held-out test only with the run's own context
@unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
class HeldOutContextTests(TempDir):
    def finished_lm_run(self):
        import test_lm_tools as t
        from agentic_mpq.policies import RulePolicy
        from agentic_mpq.runtime import Runtime
        from agentic_mpq.storage import ArtifactStore
        from agentic_mpq import lm_tools
        context = t.make_context(self.root / "ctx")
        store = ArtifactStore(self.root / "run")
        store.write("context_ref.json", {"context_dir": str(context.root),
                                         "context_sha256": sha(context.root / "context.json")})
        worker = t.FakeLMWorker()
        runtime = Runtime(context.experiment_config(point="knee"), store,
                          lm_tools.lm_tools(context, store.root, worker), set(context.allocation_sites),
                          model={"model_id": "test"})
        runtime.run(RulePolicy(estimators=("BC",), min_candidates=1))
        return t, context, store.root, worker

    def test_another_context_is_rejected(self):
        t, context, run, worker = self.finished_lm_run()
        other = t.make_context(self.root / "other")
        data = json.loads((other.root / "context.json").read_text())
        data["datasets"]["test"]["sample_ids"] = ["DIFFERENT-CONTEXT:test:0"]
        data["datasets"]["test"]["id"] = "DIFFERENT-CONTEXT:test"
        (other.root / "context.json").write_text(json.dumps(data))
        from agentic_mpq.lm_tools import LMContext, lm_evaluate_test
        with self.assertRaises(ContractError) as caught:
            lm_evaluate_test(LMContext(other.root), run, worker)
        self.assertEqual(caught.exception.code, "CONTEXT_MISMATCH")
        self.assertFalse((run / "test_report.json").exists())
        lm_evaluate_test(context, run, worker)                     # the run's own context still works

    def test_unrecorded_context_is_rejected(self):
        _, context, run, worker = self.finished_lm_run()
        (run / "context_ref.json").unlink()
        from agentic_mpq.lm_tools import lm_evaluate_test
        with self.assertRaises(ContractError):
            lm_evaluate_test(context, run, worker)


# 5. posit / half activations need no INT ranges
@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class MissingRangeTests(unittest.TestCase):
    def test_posit_and_half_need_no_ranges_int_does(self):
        mw = worker_module("moe_worker")
        fm = {"L0.E0.gate_proj": {"w": "int4", "a": "p8e1"}, "L0.E0.up_proj": {"w": "int4", "a": "f16"},
              "L0.E0.down_proj": {"w": "int4", "a": "fp32"}}
        out = mw._ranges_for(fm, {})
        self.assertEqual(out["L0.E0.gate_proj"], {"x": None, "y": None})
        self.assertNotIn("L0.E0.down_proj", out)
        with self.assertRaises(ValueError):
            mw._ranges_for({"L0.E0.gate_proj": {"w": "int4", "a": "int8"}}, {})

    @unittest.skipUnless((MIXED / "run_olmoe_search_final.py").exists(), "research code missing")
    def test_quantized_layer_builds_posit_hooks_without_ranges(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        mw = worker_module("moe_worker")
        sys.path.insert(0, str(MIXED))
        from run_olmoe_search_final import quantized_layer

        class Identity:
            def weight(self, w, f):
                return w

            def act(self, t, f, r):
                return t
        w = {p: torch.zeros(1, 2, 2) for p in ("gate_proj", "up_proj", "down_proj")}
        fm = {f"L0.E0.{p}": {"w": "int4", "a": a} for p, a in (("gate_proj", "p8e1"), ("up_proj", "f16"),
                                                              ("down_proj", "p8e1"))}
        with self.assertRaises(KeyError):                     # the research function itself needs entries
            quantized_layer(w, fm, 0, Identity(), {}, 1)
        _, hooks = quantized_layer(w, fm, 0, Identity(), mw._ranges_for(fm, {}), 1)
        self.assertEqual(len(hooks.act), 6)


if __name__ == "__main__":
    unittest.main()
