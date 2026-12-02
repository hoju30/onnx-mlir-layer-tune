#!/usr/bin/env python3
"""Every native posit (nbits, es) format through the compiled path, bit for bit against Universal.

For each format of eval_random_mixed_precision.NATIVE_POSIT_FORMATS (or --formats), two tiny models are compiled
through --convert-onnx-to-mixed-precision and run (eval_random_mixed_precision.build_so / run_so, a fresh process each):

- weight: Y = MatMul(X, W) with w=<fmt> and FP32 activations. X holds one-hot rows, so Y's rows are the quantized
  weight rows exactly; they must equal Universal's float -> posit<N,ES> -> float of W (the pass folds the weight with
  its rounding table up to 8 bits, with Universal's conversion above).
- activation: Y = Relu(X) with a=<fmt> (QDQ on the input and the output): Y must equal Q(relu(Q(x))), Q = Universal's
  rounding. Up to 8 bits this is posit.round_f32 (an inlined table); the model is compiled a second time with
  MIXEDP_POSIT_ACTIVATION=runtime (posit.from_f32 / to_f32 in the posit runtime), which must give the same bits.
  Wider formats only have the runtime path.

The inputs cover random magnitudes from 1e-12 to 1e6 of both signs, zero, and values past maxpos. Writes
<out-dir>/posit_grid_check.json and exits 1 on any mismatch.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

import eval_random_mixed_precision as erm  # noqa: E402

K = 64            # weight rows (one-hot inputs) and activation width


def corpus(rng, n):
    mag = 10.0 ** rng.uniform(-12, 6, n)
    x = (rng.choice([-1.0, 1.0], n) * mag).astype(np.float32)
    x[:6] = [0.0, 0.75, -0.75, 5.0, 3.0e38, -3.0e38]
    return x


def save_model(path, nodes, inputs, outputs, inits=()):
    graph = helper.make_graph(nodes, "g", inputs, outputs, list(inits))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def import_model(tools, onnx_path, work):
    erm.run([tools.onnx_mlir, "--EmitONNXBasic", "-o", work / erm.SYMBOL_POSTFIX,
             "--mlir-elide-resource-strings-if-larger=1000000000",
             "--mlir-elide-elementsattrs-if-larger=1000000000", onnx_path])
    return work / f"{erm.SYMBOL_POSTFIX}.onnx.mlir"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formats", default=",".join(erm.NATIVE_POSIT_FORMATS))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    formats = args.formats.split(",")
    bad = [f for f in formats if erm.posit_spec(f) is None]
    if bad:
        sys.exit(f"not native posit formats: {bad}")
    work = args.out_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    tools = erm.Tools()
    oracle = erm.PositOracle(tools, work / "oracle")
    rng = np.random.default_rng(0)
    W = corpus(rng, K * K).reshape(K, K)
    xw = np.eye(K, dtype=np.float32)                                   # one-hot rows; run_so feeds x[i:i+1]: [1, K]
    xa = corpus(rng, 32 * K).reshape(32, K)
    np.save(work / "x_weight.npy", xw)
    np.save(work / "x_act.npy", xa)

    (work / "weight").mkdir(exist_ok=True)
    (work / "act").mkdir(exist_ok=True)
    save_model(work / "weight/model.onnx", [helper.make_node("MatMul", ["X", "W"], ["Y"], name="MM")],
               [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, K])],
               [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, K])], [numpy_helper.from_array(W, "W")])
    save_model(work / "act/model.onnx", [helper.make_node("Relu", ["X"], ["Y"], name="R")],
               [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, K])],
               [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, K])])
    bases = {kind: import_model(tools, work / kind / "model.onnx", work / kind) for kind in ("weight", "act")}
    # one posit runtime object for every format the runtime path is checked with
    posit_obj = erm.build_posit_runtime(tools, work, formats)
    log(f"posit runtime built for {len(formats)} formats")

    def compiled(kind, fmt, path):
        d = work / kind / f"{fmt}_{path}"
        d.mkdir(exist_ok=True)
        env = f"MM:w={fmt}:a=fp32" if kind == "weight" else f"R:a={fmt}"
        so, info = erm.build_so(tools, d, f"{kind}_{fmt}", bases[kind], env, posit_obj,
                                pass_env={"MIXEDP_POSIT_ACTIVATION": path})
        x = work / ("x_weight.npy" if kind == "weight" else "x_act.npy")
        y, _ = erm.run_so(tools, so, x, d / "y.npy", 600)
        return y.reshape(-1, K), info

    def check(fmt):
        n, _ = erm.posit_spec(fmt)
        row = {"nbits": n, "lut": n <= erm.POSIT_LUT_MAX_BITS}
        yw, info = compiled("weight", fmt, "lut")
        ref_w = oracle(W, fmt)
        row["weight_mismatches"] = int(np.sum(yw.view(np.uint32) != ref_w.view(np.uint32)))
        row["weight_warnings"] = info["warnings"]
        q = oracle(xa.reshape(-1, K), fmt)
        ref_a = oracle(np.maximum(q, 0).astype(np.float32), fmt)
        paths = ("lut", "runtime") if row["lut"] else ("runtime",)
        for path in paths:
            ya, info = compiled("act", fmt, path)
            row[f"act_{path}_mismatches"] = int(np.sum(ya.view(np.uint32) != ref_a.view(np.uint32)))
            row[f"act_{path}_ir"] = {k: v for k, v in (info.get("ir_after_pass") or {}).items() if "posit" in k and v}
        row["distinct_weight_values"] = int(len(np.unique(ref_w)))
        row["ok"] = all(v == 0 for k, v in row.items() if k.endswith("_mismatches")) and not row["weight_warnings"]
        log(f"{fmt}: {'ok' if row['ok'] else 'MISMATCH'} {json.dumps({k: v for k, v in row.items() if 'mismatch' in k})}")
        return fmt, row

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(pool.map(check, formats))
    # same bits, other es: the quantized weights must differ (each es is its own value set)
    same_bits = {}
    for fmt in formats:
        same_bits.setdefault(erm.posit_spec(fmt)[0], []).append(fmt)
    distinct = {}
    for n, fs in same_bits.items():
        if len(fs) > 1:
            q = {f: oracle(W, f).view(np.uint32) for f in fs}
            distinct[f"p{n}"] = all(not np.array_equal(q[a], q[b]) for i, a in enumerate(fs) for b in fs[i + 1:])
    report = {"formats": results, "same_bits_es_give_distinct_weights": distinct,
              "all_ok": all(r["ok"] for r in results.values()) and all(distinct.values()),
              "seconds": time.time() - t0}
    (work / "posit_grid_check.json").write_text(json.dumps(report, indent=1) + "\n")
    log(f"all_ok={report['all_ok']} ({sum(r['ok'] for r in results.values())}/{len(results)} formats); "
        f"same-bits distinct: {distinct}")
    sys.exit(0 if report["all_ok"] else 1)


if __name__ == "__main__":
    main()
