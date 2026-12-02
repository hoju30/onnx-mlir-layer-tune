"""One numerical operation of the CNN tools, run in its own process.

    <venv>/bin/python mpq_worker.py request.json response.json

The agent process never imports the onnx-mlir pipeline or PyTorch: a crash, a hung compiler step or
a changed environment variable (MIXEDP_WEIGHT_PER_CHANNEL, ...) stays in this process. The request
names the op and its inputs; the response is {"status": "SUCCESS", ...} or {"status": "FAILED",
"error", "message", "traceback"}. Ops reuse the CNN baseline code (run_cnn_baselines.py) so the
quantizer, resources, BC / SQNR tables, compiler and evaluation match the baseline comparison.

onnx-mlir venv (onnx, onnxruntime, native toolchain):
  prepare_context    data splits, sites, activation ranges, QHHG graph, baseline reference (hidden)
  diagnose           static per-site risk statistics (weights, activation ranges, resource shares)
  bc / sqnr          one estimator's cost table on a calibration prefix (any rounding / ranges / model)
  compile            native build of one allocation (pre-rounded weights optional) + smoke check
  evaluate           native inference on the validation (or, after a run, test) split
  export_graph       node list + weights of the current model for the PyTorch executor
  calibrate_ranges   activation ranges of every weight node's input / output (MINMAX, PERCENTILE, MSE, KL)
  stochastic_round   seeded stochastic rounding of every weight at every format
  apply_os_plus      OS+ rewrite of the current model + FP32 equivalence check
GPU venv (PyTorch, CUDA):
  adaround           AdaRound (Nagel et al. 2020) of every weight at every format, layer-local
  os_plus_search     OS+ shift / scale per target convolution (Wei et al. 2023), grid search

Pre-rounded weights stay on the per-output-channel grid with the same max |w|, so the pass's
nearest re-quantization at the same format leaves them unchanged (checked at compile time).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

BITS = {"int4": 4, "int5": 5, "int6": 6, "int7": 7, "int8": 8}
# unscaled posit<N,ES> of the values (the pass's posit): every (N, ES) of the native posit runtime (agentic_mpq.formats,
# eval_random_mixed_precision.NATIVE_POSIT_FORMATS)
POSIT_BITS = {f"p{n}e{es}": n for n in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32)
              for es in range(4 if n in (4, 5, 6, 7, 9) else 3)}


def _per_channel(request):
    return request.get("weight_per_channel", True)


def _oracle(request):
    """Universal's posit rounding (compiled once into the run's cache folder)."""
    import eval_random_mixed_precision as erm
    folder = Path(request.get("cache_dir") or request["work_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    return erm.PositOracle(erm.Tools(), folder)


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _setup(request):
    mixed = Path(request["mixed_precision_dir"]).resolve()
    sys.path.insert(0, str(mixed))
    os.environ.setdefault("ONNX_MLIR_ROOT", str(mixed.parents[1]))
    import run_cnn_baselines as rcb
    rcb.configure(request["model"])
    if request["op"] != "prepare_context":
        context = _read(Path(request["context_dir"]) / "context.json")
        if request.get("model_onnx"):                  # a transformed model version (model.onnx in its own folder)
            path = Path(request["model_onnx"])
            if _sha(path) != request["model_sha256"]:
                raise RuntimeError("transformed model differs from its registered version")
            rcb.MODEL_DIR = path.parent
        elif _sha(rcb.MODEL_DIR / "model.onnx") != context["model"]["onnx_sha256"]:
            raise RuntimeError("model.onnx differs from the one the context was prepared with")
        request["_context"] = context
    return rcb


def _checked(request, key):
    path = Path(request[key])
    if request.get(key + "_sha256") and _sha(path) != request[key + "_sha256"]:
        raise RuntimeError(f"{key} changed after it was registered: {path}")
    return path


def _ranges(request):
    path = _checked(request, "ranges_path") if request.get("ranges_path") else Path(request["context_dir"]) / "ranges.json"
    return {t: tuple(r) for t, r in _read(path).items()}


def _rounded(request):
    if not request.get("rounded_weights"):
        return None
    data = np.load(_checked(request, "rounded_weights"))
    return {k: data[k] for k in data.files}


def _calibration(request, n, subset="pool"):
    """First n images of a calibration subset ("pool": the baselines' pool prefix, "wide": many classes)."""
    folder = Path(request["context_dir"])
    start, end = request["_context"]["datasets"]["calibration"].get("subsets", {}).get(subset, (0, None))
    x = np.load(folder / "calibration_inputs.npy", mmap_mode="r")
    y = np.load(folder / "calibration_labels.npy")
    end = len(x) if end is None else end
    if not 0 < n <= end - start:
        raise ValueError(f"calibration_samples must be in 1..{end - start} for subset {subset}")
    return np.ascontiguousarray(x[start:start + n]), y[start:start + n]


def _estimator_inputs(request, n):
    """The calibration images of an estimator call: the subset its cost table is labelled with (default pool)."""
    return _calibration(request, n, request.get("calibration_subset", "pool"))


def _weights(rcb):
    import onnx
    from onnx import numpy_helper
    model = onnx.load(str(rcb.MODEL_DIR / "model.onnx"))
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    by_name = {n.name: n for n in model.graph.node}
    return model, inits, by_name


def _channel_scale(w, bits, per_channel=True):
    """The pass's symmetric scale (max |w| / qmax, float32): per output channel, or one per tensor (repeated per
    row), with the weight flattened per output channel."""
    qmax = (1 << (bits - 1)) - 1
    flat = np.asarray(w, np.float32).reshape(w.shape[0], -1)
    maxabs = np.abs(flat).max(1).astype(np.float32) if per_channel else np.full(
        flat.shape[0], np.abs(flat).max(), np.float32)
    return flat, np.where(maxabs > 0, maxabs / np.float32(qmax), np.float32(1)).astype(np.float32), qmax


def _requant_error(rounded, bits, per_channel=True):
    """Max |nearest re-quantization - value| in units of the step: ~0 when the pass leaves it unchanged."""
    from run_w8_per_channel_check import per_channel_int
    import eval_random_mixed_precision as erm
    flat, scale, _ = _channel_scale(rounded, bits, per_channel)
    again = (per_channel_int(rounded, bits) if per_channel else erm.np_fake_quant_weight(rounded, f"int{bits}", None))
    return float((np.abs(again.reshape(flat.shape) - flat) / scale[:, None]).max())


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #
def op_prepare_context(request, rcb):
    import eval_random_mixed_precision as erm
    sys.path.insert(0, request["agentic_src"])
    from agentic_mpq.graph import load_onnx_graph

    out = Path(request["context_dir"])
    run = rcb.RUN
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    by_name = {n.name: n for n in graph.graph.node}
    ranges = rcb.tensor_ranges(nodes)
    node_info = {n["name"]: n for n in nodes}

    qhhg = load_onnx_graph(rcb.MODEL_DIR / "model.onnx")
    weight_site = {s["value_name"]: s["id"] for s in qhhg["quantization_sites"] if s["tensor_role"] == "weight"}
    op_blocks = {n.get("name"): n.get("block_ids", []) for n in qhhg["nodes"] if n.get("kind") == "OP"}
    sites = []
    for name in names:
        onnx_node = by_name[name]
        x_t, y_t = node_info[name]["act_tensors"][0], node_info[name]["act_tensors"][-1]
        sites.append({"site_id": weight_site[onnx_node.input[1]], "node": name, "op": onnx_node.op_type,
                      "weight": onnx_node.input[1], "elements": int(elems[name]), "macs": float(macs[name]),
                      "fixed_format": "int8" if name in rcb.FIXED else None,
                      "input_tensor": x_t, "output_tensor": y_t, "blocks": op_blocks.get(name, [])})
    (out / "graph.json").write_text(json.dumps(qhhg, sort_keys=True, allow_nan=False) + "\n")
    _write(out / "ranges.json", {t: list(r) for t, r in sorted(ranges.items())})

    # validation / test: one fixed permutation of the never-used ImageNet validation shard of the baselines
    meta = _read(rcb.MODEL_DIR / "metadata.json")
    vdir = run / "assets/eval_images"
    manifest = _read(vdir / "manifest.json")
    x = erm.preprocess_by_source(vdir, manifest, meta)
    full = out / "eval_all.npy"
    np.save(full, x)
    freeze = _read(run / "assets/assets_freeze.json")
    if _sha(full) != freeze["eval_inputs_sha256"]:
        raise RuntimeError("re-preprocessed evaluation images differ from the frozen baseline inputs")
    full.unlink()
    labels = np.load(run / "assets/eval_labels.npy")
    n_val = int(request["validation_images"])
    perm = np.random.default_rng(int(request["split_seed"])).permutation(len(x))
    split = {"validation": np.sort(perm[:n_val]), "test": np.sort(perm[n_val:])}
    datasets = {}
    for name, idx in split.items():
        np.save(out / f"{name}_inputs.npy", x[idx])
        np.save(out / f"{name}_labels.npy", labels[idx])
        datasets[name] = {"indices": idx.tolist(),
                          "sample_ids": [f"imagenet-val1:{manifest['images'][i]['file']}" for i in idx]}
    del x

    # calibration "pool": prefix of the baselines' calibration pool (10 classes; BC / SQNR used its first 10)
    n_cal = int(request["calibration_images"])
    pool_x = np.load(run / "assets/pool_inputs.npy", mmap_mode="r")
    pool_y = np.load(run / "assets/pool_labels.npy")
    pool_manifest = _read(run / "assets/pool_images/manifest.json")
    cal_x, cal_y = [np.ascontiguousarray(pool_x[:n_cal])], [pool_y[:n_cal]]
    cal_ids = [f"imagenet-train-pool:{e['file']}" for e in pool_manifest["images"][:n_cal]]
    subsets = {"pool": [0, n_cal]}
    # calibration "wide": random training images of the locally available train shards (many classes), not in
    # the pool; for activation ranges, AdaRound and OS+
    n_wide = int(request.get("wide_calibration_images", 0))
    if n_wide:
        import pyarrow.parquet as pq
        # the training shards are model independent (raw images; preprocessing follows the model's metadata): the
        # later baseline runs share the first run's pool and evaluation images and did not copy its shards
        train_run = run if (run / "assets/hf256_train_footer.json").exists() else rcb.R18_RUN
        footer = _read(train_run / "assets/hf256_train_footer.json")
        offsets = np.cumsum([0] + [s["num_rows"] for s in footer["shards"]])
        shard_files = {s["shard"]: train_run / f"assets/hf256_train/data/train-{s['shard']:05d}-of-00040.parquet"
                       for s in footer["shards"]}
        present = sorted(k for k, p in shard_files.items() if p.exists())
        taken = {int(e["global_index"]) for e in pool_manifest["images"]}
        rows = np.concatenate([np.arange(offsets[k], offsets[k + 1]) for k in present])
        rows = rows[~np.isin(rows, list(taken))]
        pick = np.random.default_rng(int(request["split_seed"]) + 1).choice(rows, n_wide, replace=False)
        wdir = out / "wide_images"
        wdir.mkdir()
        entries = [None] * n_wide
        for k in present:
            positions = [p for p, g in enumerate(pick) if offsets[k] <= g < offsets[k + 1]]
            if not positions:
                continue
            table = pq.ParquetFile(shard_files[k]).read()
            images, labels_k = table.column("image"), table.column("label").to_numpy()
            for p in positions:
                r = int(pick[p] - offsets[k])
                data = images[r].as_py()["bytes"]
                ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".JPEG"
                name = f"wide_{p:04d}{ext}"
                (wdir / name).write_bytes(data)
                entries[p] = {"file": name, "label": int(labels_k[r]), "global_index": int(pick[p]), "shard": k,
                              "row": r, "sha256": hashlib.sha256(data).hexdigest()}
        wide_manifest = {"source": "benjamin-paine/imagenet-1k-256x256 train (locally available shards)",
                         "shards": present, "seed": int(request["split_seed"]) + 1, "images": entries}
        wx = erm.preprocess_by_source(wdir, wide_manifest, meta)
        shutil.rmtree(wdir)                         # the manifest keeps shard / row / sha256 of every image
        _write(out / "wide_calibration_manifest.json", wide_manifest)
        cal_x.append(wx)
        cal_y.append(np.array([e["label"] for e in entries], np.int64))
        cal_ids += [f"imagenet-train:{e['global_index']}" for e in entries]
        subsets["wide"] = [n_cal, n_cal + n_wide]
    np.save(out / "calibration_inputs.npy", np.concatenate(cal_x))
    np.save(out / "calibration_labels.npy", np.concatenate(cal_y))
    datasets["calibration"] = {"indices": list(range(len(cal_ids))), "sample_ids": cal_ids, "subsets": subsets}
    if n_wide:
        datasets["calibration"]["wide_classes"] = len({e["label"] for e in entries})

    # baseline configurations on the same splits, from their saved per-image results: for the report, hidden
    # from the agents (never part of an observation)
    rows = _read(run / "configs.json")["rows"] if (run / "configs.json").exists() else []   # MobileNetV2: none
    labels_of = {}
    for row in rows:
        labels_of.setdefault(row["config_id"], []).append(f"{row['method']}:{row['group']}:{row['point']}")
    reference = {}
    for folder in sorted((run / "eval").iterdir()) if rows else []:
        per_image = folder / "per_image.npz"
        if not per_image.exists():
            continue
        data = np.load(per_image)
        reference[folder.name] = {"labels": labels_of.get(folder.name, [folder.name]),
                                  **{f"{name}_{metric}": float(data[key][idx].mean())
                                     for name, idx in split.items()
                                     for metric, key in (("top1", "correct1"), ("loss", "loss"))}}
    _write(out / "baseline_reference.json", {"hidden_from_agents": True, "source": str(run / "eval"),
                                             "configs": reference})
    caps = _read(Path(request["caps_path"]) if request.get("caps_path") else run / "caps.json")
    return {"model": {"key": request["model"], "onnx_path": str(rcb.MODEL_DIR / "model.onnx"),
                      "onnx_sha256": _sha(rcb.MODEL_DIR / "model.onnx"), "graph_version": qhhg["graph_version"]},
            "baseline_run": str(run), "sites": sites, "datasets": datasets,
            "resource_points": caps["points"], "int8_reference": caps["int8_reference"], "R_min": caps["R_min"],
            "activation_ranges_source": str(rcb.NATIVE_REF / "ranges_by_point.json"),
            "eval_manifest_sha256": freeze["eval_manifest_sha256"], "pool_manifest_sha256": freeze["pool_manifest_sha256"]}


# --------------------------------------------------------------------------- #
# diagnosis and estimators
# --------------------------------------------------------------------------- #
def op_diagnose(request, rcb):
    from run_w8_per_channel_check import per_channel_int
    context = request["_context"]
    _, weights, by_name = _weights(rcb)
    ranges = _ranges(request)
    total_elements = sum(s["elements"] for s in context["sites"])
    total_macs = sum(s["macs"] for s in context["sites"])
    out = {}
    for site in context["sites"]:
        node = by_name[site["node"]]
        w = weights[node.input[1]].astype(np.float32)
        absmax = np.abs(w.reshape(w.shape[0], -1)).max(1)
        centered = w - w.mean()
        kurtosis = float((centered ** 4).mean() / max((centered ** 2).mean() ** 2, 1e-30) - 3)
        energy = float((w.astype(np.float64) ** 2).sum())
        rel = {f: float(((per_channel_int(w, BITS[f]) - w).astype(np.float64) ** 2).sum() / energy)
               for f in request["formats"] if f in BITS}
        (xl, xh), (yl, yh) = ranges.get(node.input[0], (None, None)), ranges.get(node.output[0], (None, None))

        def step(lo, hi):
            return None if lo is None else (max(hi, 0.0) - min(lo, 0.0)) / 255
        out[site["site_id"]] = {
            "node": site["node"], "op": site["op"], "fixed_format": site["fixed_format"], "blocks": site["blocks"],
            "weight_share": site["elements"] / total_elements, "mac_share": site["macs"] / total_macs,
            "output_channels": int(w.shape[0]),
            "channel_absmax_max_over_median": float(absmax.max() / max(np.median(absmax), 1e-30)),
            "weight_excess_kurtosis": kurtosis,
            "weight_relative_quant_error": rel,
            "input_range": [xl, xh], "output_range": [yl, yh],
            "input_int8_step": step(xl, xh), "output_int8_step": step(yl, yh)}
    return {"sites": out, "definitions": {
        "weight_relative_quant_error": "||Q_b(W) - W||^2 / ||W||^2, symmetric per-output-channel INT b, nearest",
        "channel_absmax_max_over_median": "outlier channels: max over output channels of max|W_c|, over the median",
        "input_range / output_range": "the activation ranges given (default: the baseline's fixed INT8 ranges)",
        "blocks": "QHHG pattern blocks (e.g. RESIDUAL) the node belongs to"}}


def _native_gradients(rcb, work, inputs, labels):
    """The gradient half of run_cnn_baselines.native_b_table: G[node] = per-channel mean(g^2) summed over inputs."""
    from concurrent.futures import ThreadPoolExecutor
    import run_native_bc_pipeline as nbp
    erm = nbp.erm
    tools = erm.Tools()
    sys.path.insert(0, str(tools.lib))
    work.mkdir(parents=True, exist_ok=True)
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    budget = nbp.MemoryBudget(0.8 * nbp.mem_available_gb())
    text, base = work / f"{erm.SYMBOL_POSTFIX}.onnx.mlir", work / f"{erm.SYMBOL_POSTFIX}.mlirbc"
    t0 = time.perf_counter()
    erm.run([tools.onnx_mlir, "--EmitONNXBasic", "-o", work / erm.SYMBOL_POSTFIX,
             "--mlir-elide-resource-strings-if-larger=1000000000", "--mlir-elide-elementsattrs-if-larger=1000000000",
             rcb.MODEL_DIR / "model.onnx"])
    erm.run([tools.opt, text, "--emit-bytecode", "-o", base])
    text.unlink()
    inputs_path = work / "calib_inputs.npy"
    np.save(inputs_path, inputs)
    onehot = work / "stats_grads" / "onehot"
    onehot.mkdir(parents=True, exist_ok=True)
    for i, y in enumerate(labels):
        np.save(onehot / f"{i}.npy", np.eye(1000, dtype=np.float32)[[int(y)]])
    so, lay, _ = nbp.stats_build(tools, work, base, "grads", {"MIXEDP_STATS_MODE": "grads",
                                                              "MIXEDP_STATS_NODES": ",".join(names)},
                                 nbp.STATS_LEVELS["conv"]["grads"], budget)
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as runs:
        vg, info = nbp.stats_runs(runs, tools, so, lay, inputs_path, len(inputs), budget, onehot)
    G = {w["node"]: vg[:, w["offset"]:w["offset"] + w["channels"]].sum(0) / w["elements_per_channel"]
         for w in lay["weights"]}
    return G, {"gradients_s": time.perf_counter() - t0}


def _native_criterion(rcb, work, inputs, labels, act_formats, ranges):
    """The native B + C statistics of run_native_bc_pipeline.native_tables with the given activation ranges (the
    pool's quantizer) instead of ranges measured here: G (per-channel weight curvature, as for B) and C[node][a] =
    the activation term of the node's input and output points for each activation format."""
    from concurrent.futures import ThreadPoolExecutor
    import run_native_bc_pipeline as nbp
    erm = nbp.erm
    tools = erm.Tools()
    sys.path.insert(0, str(tools.lib))
    work.mkdir(parents=True, exist_ok=True)
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    info = {n["name"]: n for n in nodes}
    budget = nbp.MemoryBudget(0.8 * nbp.mem_available_gb())
    t0 = time.perf_counter()
    text, base = work / f"{erm.SYMBOL_POSTFIX}.onnx.mlir", work / f"{erm.SYMBOL_POSTFIX}.mlirbc"
    erm.run([tools.onnx_mlir, "--EmitONNXBasic", "-o", work / erm.SYMBOL_POSTFIX,
             "--mlir-elide-resource-strings-if-larger=1000000000", "--mlir-elide-elementsattrs-if-larger=1000000000",
             rcb.MODEL_DIR / "model.onnx"])
    erm.run([tools.opt, text, "--emit-bytecode", "-o", base])
    text.unlink()
    inputs_path = work / "calib_inputs.npy"
    np.save(inputs_path, inputs)
    onehot = work / "stats_grads" / "onehot"
    onehot.mkdir(parents=True, exist_ok=True)
    for i, y in enumerate(labels):
        np.save(onehot / f"{i}.npy", np.eye(1000, dtype=np.float32)[[int(y)]])
    points = {n: {"x": list(ranges[info[n]["act_tensors"][0]]), "y": list(ranges[info[n]["act_tensors"][-1]])}
              for n in names}
    ranges_path = work / "ranges_by_point.json"
    ranges_path.write_text(json.dumps(points) + "\n")
    levels = nbp.STATS_LEVELS["conv"]
    k = -(-len(names) // 8)
    shards = [names[j::k] for j in range(k)]

    def grads():
        so, lay, _ = nbp.stats_build(tools, work, base, "grads", {"MIXEDP_STATS_MODE": "grads",
                                                                  "MIXEDP_STATS_NODES": ",".join(names)},
                                     levels["grads"], budget)
        v, _ = nbp.stats_runs(runs, tools, so, lay, inputs_path, len(inputs), budget, onehot)
        return lay, v

    def errors(j):
        so, lay, _ = nbp.stats_build(tools, work, base, f"errors{j}", {
            "MIXEDP_STATS_MODE": "errors", "MIXEDP_STATS_FORMATS": ",".join(act_formats),
            "MIXEDP_STATS_RANGES": str(ranges_path), "MIXEDP_STATS_NODES": ",".join(shards[j])}, levels["errors"], budget)
        v, _ = nbp.stats_runs(runs, tools, so, lay, inputs_path, len(inputs), budget)
        return lay, v
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as runs, ThreadPoolExecutor(max_workers=k + 1) as chains:
        fg = chains.submit(grads)
        fe = [chains.submit(errors, j) for j in range(k)]
        lay_g, vg = fg.result()
        errs = [f.result() for f in fe]
    n_cal = len(inputs)
    g2, gc, pos, s1, s2 = {}, {}, {}, {}, {}
    taps = {t["tap"]: t for t in lay_g["taps"]}
    for p in lay_g["points"]:
        t, key = taps[p["tap"]], (p["node"], p["slot"])
        o, c = t["offset"], t["channels"]
        g2[key], gc[key], pos[key] = vg[:, o:o + c].sum(0), (vg[:, o + c:o + 2 * c] ** 2).sum(0), t["positions"]
    for lay_e, ve in errs:
        taps = {t["tap"]: t for t in lay_e["taps"]}
        for p in lay_e["points"]:
            t, key = taps[p["tap"]], (p["node"], p["slot"])
            c = t["channels"]
            assert c == len(g2[key]) and t["positions"] == pos[key], ("grads / errors tap mismatch", key)
            s1[key] = {f: ve[:, t["errors"][f]:t["errors"][f] + c].sum(0) for f in act_formats}
            s2[key] = {f: ve[:, t["errors"][f] + c:t["errors"][f] + 2 * c].sum(0) for f in act_formats}

    def a_cost(key, f):                         # run_native_bc_pipeline.native_tables, per point
        cnt = n_cal * pos[key]
        mu = s1[key][f] / cnt
        return float((g2[key] / cnt * (s2[key][f] - cnt * mu ** 2)).sum() + (gc[key] * mu ** 2).sum())
    C = {n: {f: a_cost((n, "x"), f) + a_cost((n, "y"), f) for f in act_formats} for n in names}
    G = {w["node"]: vg[:, w["offset"]:w["offset"] + w["channels"]].sum(0) / w["elements_per_channel"]
         for w in lay_g["weights"]}
    return G, C, {"criterion_s": time.perf_counter() - t0, "errors_shards": k}


def op_bc(request, rcb):
    from run_w8_per_channel_check import per_channel_int
    formats = tuple(request["formats"])
    x, y = _estimator_inputs(request, int(request["calibration_samples"]))
    work = Path(request["work_dir"]) / "bc"
    rounded = _rounded(request)
    acts = request.get("act_formats") or ["int8"]
    with_c = bool(request.get("activation_term"))
    C = None
    numpy_errors = rounded is not None or request.get("weight_error_from_numpy") or not _per_channel(request) or with_c
    if with_c:                                # B + C: one grads build gives both the weight and activation curvature
        G, C, timing = _native_criterion(rcb, work, x, y, acts, _ranges(request))
    if not numpy_errors:
        rcb.WFMT = formats                    # the baseline path: weight errors from the pass's weights statistics
        B, timing = rcb.native_b_table(work, x, y)
    else:                                     # rounded / per-tensor weights: ||dW_c||^2 of the quantized tensor (numpy)
        import eval_random_mixed_precision as erm
        oracle = _oracle(request) if any(f in POSIT_BITS for f in formats) else None
        if not with_c:
            G, timing = _native_gradients(rcb, work, x, y)
        _, weights, by_name = _weights(rcb)
        B = {}
        for node, g in G.items():
            w = weights[by_name[node].input[1]].astype(np.float32)
            B[node] = {}
            for f in formats:
                if rounded is not None:
                    q = rounded[f"{node}|{f}"]
                elif f in BITS and _per_channel(request):
                    q = per_channel_int(w, BITS[f])
                else:                         # per-tensor INT, or posit (both the pass's own arithmetic)
                    q = erm.np_fake_quant_weight(w, f, oracle)
                err2 = ((q.astype(np.float64) - w) ** 2).reshape(w.shape[0], -1).sum(1)
                B[node][f] = float((g * err2).sum())
    shutil.rmtree(work)                       # stats builds, imports and gradients: ~100 MB per table
    if C is not None:                         # candidate ids: weight format (+ activation format unless int8)
        key = lambda w, a: w if a == "int8" else f"{w}+{a}"             # noqa: E731
        return {"costs": {n: {key(w, a): _finite_or_none(B[n][w] + C[n][a]) for w in formats for a in acts}
                          for n in B}, "activation_term": {n: {a: _finite_or_none(v) for a, v in row.items()}
                                                           for n, row in C.items()},
                "timing": timing, "weight_error_source": "numpy", "definition": "B + C"}
    return {"costs": {node: {f: _finite_or_none(v) for f, v in row.items()} for node, row in B.items()},
            "timing": timing, "weight_error_source": "numpy" if numpy_errors else "pass", "definition": "B"}


def _patch_weight_quant(request, rcb):
    """onnxruntime simulation with the pool's weights: per-channel nearest, or the pre-rounded tensors."""
    import eval_random_mixed_precision as erm
    from run_w8_per_channel_check import per_channel_int
    rounded = _rounded(request)
    lookup = {}
    if rounded is not None:                   # simulate_in_onnxruntime hands over the weight array only
        _, weights, by_name = _weights(rcb)
        for key, value in rounded.items():
            node, fmt = key.split("|")
            w = np.ascontiguousarray(weights[by_name[node].input[1]], np.float32)
            lookup[(fmt, hashlib.sha256(w.tobytes()).hexdigest())] = value
    original = erm.np_fake_quant_weight

    per_channel = _per_channel(request)

    def fake_quant(w, fmt, oracle):
        if not fmt.startswith("int"):
            return original(w, fmt, oracle)
        if rounded is None:
            return per_channel_int(w, int(fmt[3:])) if per_channel else original(w, fmt, oracle)
        return lookup[(fmt, hashlib.sha256(np.ascontiguousarray(w, np.float32).tobytes()).hexdigest())]
    erm.np_fake_quant_weight = fake_quant
    return erm


def _spec(request, candidate):
    """(weight format, activation format) of a candidate id; a bare weight format means INT8 activations."""
    spec = request.get("candidate_specs", {}).get(candidate)
    return tuple(spec) if spec else (candidate, "int8")


def _simulator(request, rcb, samples, output=None):
    """sim(cfg) -> outputs of the model (or of tensor ``output``) with the weight nodes in cfg quantized
    ({node: candidate id}, activations with the given ranges), every other node FP32."""
    erm = _patch_weight_quant(request, rcb)
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    if output is not None:
        import onnx
        model = onnx.ModelProto()
        model.CopyFrom(graph)
        del model.graph.output[:]
        model.graph.output.append(onnx.helper.make_tensor_value_info(output, onnx.TensorProto.FLOAT, None))
        graph = model
    ranges = _ranges(request)
    x, _ = _estimator_inputs(request, samples)
    oracle = _oracle(request) if any(_spec(request, c)[0] in POSIT_BITS for c in request.get(
        "candidate_specs", {})) or any(f in POSIT_BITS for f in request.get("formats", []) if isinstance(f, str)) else None

    def sim(cfg):
        quantized = {n: dict(zip(("w", "a"), _spec(request, c))) for n, c in cfg.items()}
        return erm.simulate_in_onnxruntime(graph, nodes, quantized, ranges, x, oracle).astype(np.float64)
    return sim


def op_sqnr(request, rcb):
    from sqnr_tables import sqnr_table
    formats = tuple(request["formats"])
    _patch_weight_quant(request, rcb)
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    x, _ = _estimator_inputs(request, int(request["calibration_samples"]))
    acts = tuple(request.get("act_formats", ["int8"]))
    oracle = _oracle(request) if any(f in POSIT_BITS for f in formats) else None
    t0 = time.perf_counter()
    table = sqnr_table(graph, nodes, formats, acts, _ranges(request), x, oracle, log=lambda m: None)
    key = lambda w, a: w if a == "int8" else f"{w}+{a}"                     # noqa: E731  (candidate ids)
    return {"costs": {n: {key(w, a): (None if table[n][f"{w}|{a}"] is None else _finite_or_none(table[n][f"{w}|{a}"]))
                          for w in formats for a in acts} for n in names},
            "timing": {"table_s": time.perf_counter() - t0, "ort_runs": 1 + len(names) * len(formats) * len(acts)}}


# --------------------------------------------------------------------------- #
# compile and evaluate
# --------------------------------------------------------------------------- #
def op_compile(request, rcb):
    import onnx
    from onnx import numpy_helper
    import run_native_bc_pipeline as nbp
    erm = nbp.erm
    tools = erm.Tools()
    sys.path.insert(0, str(tools.lib))
    work = Path(request["work_dir"])
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    formats = request["weight_formats"]             # node -> weight format; activations of weight nodes: int8
    if set(formats) != set(names) or any(f not in BITS and f not in POSIT_BITS for f in formats.values()):
        raise ValueError("weight_formats must give a supported INT or posit format for every weight node")
    source = rcb.MODEL_DIR / "model.onnx"
    rounded = _rounded(request)
    requant = None
    if rounded is not None:                         # the chosen format's pre-rounded weight of every node
        model = onnx.load(str(source))
        by_name = {n.name: n for n in model.graph.node}
        inits = {i.name: i for i in model.graph.initializer}
        requant = {}
        for node, fmt in formats.items():
            value = rounded[f"{node}|{fmt}"].astype(np.float32)
            requant[node] = _requant_error(value, BITS[fmt], _per_channel(request))
            name = by_name[node].input[1]
            inits[name].CopyFrom(numpy_helper.from_array(value, name))
        source = work / "rounded.onnx"
        onnx.save(model, str(source))
    imported = work / "import"
    imported.mkdir()
    t0 = time.perf_counter()
    erm.run([tools.onnx_mlir, "--EmitONNXBasic", "-o", imported / erm.SYMBOL_POSTFIX,
             "--mlir-elide-resource-strings-if-larger=1000000000", "--mlir-elide-elementsattrs-if-larger=1000000000",
             source])
    erm.run([tools.opt, imported / f"{erm.SYMBOL_POSTFIX}.onnx.mlir", "--emit-bytecode", "-o",
             imported / f"{erm.SYMBOL_POSTFIX}.mlirbc"])
    acts = request.get("activation_formats", {})          # node -> activation format (default int8)
    cfg = {n["name"]: ({"w": formats[n["name"]], "a": acts.get(n["name"], "int8")} if n["name"] in formats
                       else {"w": None, "a": "fp32"}) for n in nodes}
    env = erm.node_formats_env(cfg, nodes, _ranges(request))
    (work / "node_formats_env.txt").write_text(env + "\n")
    if _per_channel(request):
        os.environ["MIXEDP_WEIGHT_PER_CHANNEL"] = "1"
    else:
        os.environ.pop("MIXEDP_WEIGHT_PER_CHANNEL", None)
    posit_obj = None
    if any(f in POSIT_BITS for f in formats.values()) or any(a in POSIT_BITS for a in acts.values()):
        cache = Path(request.get("cache_dir") or work)
        cache.mkdir(parents=True, exist_ok=True)
        # built once per run (per set of runtime formats: activations wider than a rounding table), reused later
        posit_obj = erm.build_posit_runtime(tools, cache, erm.posit_runtime_formats(acts.values()))
    lib = work / "lib"
    lib.mkdir()
    so, info = erm.build_so(tools, lib, "candidate", imported / f"{erm.SYMBOL_POSTFIX}.mlirbc", env, posit_obj,
                            opt="O3", krnl_opt="O3", constants_to_file=True, bytecode=True)
    compile_s = time.perf_counter() - t0
    for p in lib.iterdir():
        if p.suffix in (".mlir", ".mlirbc", ".ll", ".bc"):
            p.unlink()
    shutil.rmtree(imported)
    if rounded is not None:
        (work / "rounded.onnx").unlink()
    x, _ = _calibration(request, 2)
    np.save(work / "smoke_inputs.npy", x)
    z, smoke = erm.run_so(tools, so, work / "smoke_inputs.npy", work / "smoke_logits.npy", 600)
    finite = bool(np.isfinite(z).all())
    (work / "smoke_inputs.npy").unlink()
    (work / "smoke_logits.npy").unlink()
    requant_ok = requant is None or max(requant.values()) < 1e-3
    return {"verified": bool(finite and not info["warnings"] and requant_ok), "library": str(so.resolve()),
            "library_bytes": so.stat().st_size,
            "constants_bytes": sum(p.stat().st_size for p in lib.glob("*.constants.bin")),
            "compile_seconds": compile_s, "steps_s": info["steps"], "pass_warnings": info["warnings"],
            "smoke": {"inputs": 2, "finite_logits": finite, "seconds": smoke["seconds"]},
            "prerounded_requant_max_steps": None if requant is None else max(requant.values()),
            "node_formats_env_sha256": hashlib.sha256(env.encode()).hexdigest(),
            "weight_per_channel": _per_channel(request),
            "artifact_note": "FP32 + QDQ library with FP32 constants; not a packed low-bit model"}


def op_evaluate(request, rcb):
    import run_native_bc_pipeline as nbp
    from evaluate_native_search_chunked import chunked_run_so
    erm = nbp.erm
    tools = erm.Tools()
    sys.path.insert(0, str(tools.lib))
    split = request["split"]
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    folder, work = Path(request["context_dir"]), Path(request["work_dir"])
    labels = np.load(folder / f"{split}_labels.npy")
    z, run = chunked_run_so(int(request["chunks"]))(tools, Path(request["library"]), folder / f"{split}_inputs.npy",
                                                    work / "logits.npy", int(request["timeout_seconds"]))
    (work / "logits.npy").unlink()
    if not np.isfinite(z).all():
        raise RuntimeError("non-finite logits")
    loss = nbp.cross_entropy(z, labels)
    top5 = np.argsort(-z, 1)[:, :5]
    correct1, correct5 = z.argmax(1) == labels, (top5 == labels[:, None]).any(1)
    np.savez_compressed(work / "per_image.npz", loss=loss, pred=z.argmax(1), correct1=correct1, correct5=correct5)
    return {"split": split, "n": int(len(labels)),
            "metrics": {"top1": float(correct1.mean()), "top5": float(correct5.mean()), "loss": float(loss.mean())},
            "standard_errors": {"top1": float(correct1.std(ddof=1) / np.sqrt(len(labels))),
                                "loss": float(loss.std(ddof=1) / np.sqrt(len(labels)))},
            "run": run, "per_image": str(work / "per_image.npz")}


# --------------------------------------------------------------------------- #
# quantizer tools: graph export, activation ranges, rounding
# --------------------------------------------------------------------------- #
def op_export_graph(request, rcb):
    import onnx
    from onnx import numpy_helper
    model = onnx.load(str(rcb.MODEL_DIR / "model.onnx"))
    work = Path(request["work_dir"])
    names, arrays = [], {}
    for k, t in enumerate(model.graph.initializer):
        names.append(t.name)
        arrays[f"a{k}"] = numpy_helper.to_array(t)

    def attribute(a):
        value = onnx.helper.get_attribute_value(a)
        if isinstance(value, bytes):
            return value.decode()
        if isinstance(value, (int, float, str)):
            return value
        return [v.decode() if isinstance(v, bytes) else v for v in value]
    nodes = [{"name": n.name, "op": n.op_type, "inputs": list(n.input), "outputs": list(n.output),
              "attrs": {a.name: attribute(a) for a in n.attribute}} for n in model.graph.node]
    np.savez(work / "weights.npz", **arrays)
    _write(work / "graph_export.json", {"initializers": names, "nodes": nodes, "input": model.graph.input[0].name,
                                        "outputs": [o.name for o in model.graph.output]})
    return {"graph_export": str(work / "graph_export.json"), "weights": str(work / "weights.npz")}


RANGE_METHODS = ("MINMAX", "PERCENTILE", "MSE", "KL")


def _fq_symmetric(c, threshold):
    scale = threshold / 127
    return np.clip(np.round(c / scale), -128, 127) * scale


def _fq_affine(c, lo, hi):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = (hi - lo) / 255 if hi > lo else 1.0
    zp = np.clip(np.round(-128 - lo / scale), -128, 127)
    return (np.clip(np.round(c / scale) + zp, -128, 127) - zp) * scale


def _kl_threshold(hist, edges, levels=128, step=4):
    """TensorRT entropy calibration on a |x| histogram: the threshold whose `levels`-level copy loses least (KL).

    The zero bin is first set to its neighbour's count: ReLU outputs put most of their mass at exactly 0, which every
    quantizer represents exactly, and that spike otherwise dominates the divergence of the merged bins so the search
    always settles on the smallest threshold (absmax / 16 here), clipping the large activations (ResNet18 top-1
    0.09 with every range so chosen)."""
    hist = np.asarray(hist, dtype=np.float64).copy()
    if len(hist) > 1:
        hist[0] = hist[1]
    best, best_i = np.inf, len(hist)
    for i in range(levels, len(hist) + 1, step):
        p = hist[:i].astype(np.float64).copy()
        p[-1] += hist[i:].sum()
        if p.sum() == 0:
            continue
        idx = np.arange(i) * levels // i
        nonzero = hist[:i] > 0
        sums = np.bincount(idx, weights=hist[:i], minlength=levels)
        counts = np.bincount(idx, weights=nonzero, minlength=levels)
        q = np.where(nonzero, sums[idx] / np.maximum(counts[idx], 1), 0.0)
        p, q = p / p.sum(), q / max(q.sum(), 1e-300)
        mask = p > 0
        kl = float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q[mask], 1e-12))))
        if kl < best:
            best, best_i = kl, i
    return float(edges[best_i])


def _range(method, symmetric, stats, percentile):
    """Encoded [lo, hi]: affine as is; symmetric threshold T as [-128 T / 127, T], which int_qparams turns into
    scale T / 127 and zero point 0 (the symmetric INT8 quantizer)."""
    lo, hi, absmax = stats["lo"], stats["hi"], max(stats["absmax"], 1e-12)
    h_abs, e_abs, h_val, e_val = stats["h_abs"], stats["e_abs"], stats["h_val"], stats["e_val"]
    c_abs, c_val = (e_abs[:-1] + e_abs[1:]) / 2, (e_val[:-1] + e_val[1:]) / 2
    if symmetric:
        if method == "MINMAX":
            t = absmax
        elif method == "PERCENTILE":
            cum = np.cumsum(h_abs) / max(h_abs.sum(), 1)
            t = float(e_abs[min(np.searchsorted(cum, percentile / 100) + 1, len(e_abs) - 1)])
        elif method == "MSE":
            grid = absmax * np.arange(20, 201) / 200
            t = float(grid[np.argmin([(h_abs * (c_abs - _fq_symmetric(c_abs, g)) ** 2).sum() for g in grid])])
        else:
            t = _kl_threshold(h_abs, e_abs)
        t = max(t, 1e-12)
        return [-128 * t / 127, t]
    if method == "MINMAX":
        return [lo, hi]
    if method == "PERCENTILE":
        cum = np.cumsum(h_val) / max(h_val.sum(), 1)
        return [float(e_val[np.searchsorted(cum, 1 - percentile / 100)]),
                float(e_val[min(np.searchsorted(cum, percentile / 100) + 1, len(e_val) - 1)])]
    if method == "MSE":
        grid = np.linspace(0.1, 1.0, 91)
        errors = [(h_val * (c_val - _fq_affine(c_val, a * lo, a * hi)) ** 2).sum() for a in grid]
        a = float(grid[int(np.argmin(errors))])
        return [a * lo, a * hi]
    t = _kl_threshold(h_abs, e_abs, levels=256 if lo >= 0 else 128)   # a non-negative tensor gets all 256 affine levels
    return [max(lo, -t), min(hi, t)]


def op_calibrate_ranges(request, rcb):
    import onnx
    import onnxruntime as ort
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    info = {n["name"]: n for n in nodes}
    tensors = sorted({t for nm in names for t in (info[nm]["act_tensors"][0], info[nm]["act_tensors"][-1])})
    plan = request.get("plan")             # {tensor: [method, percentile]}: only these tensors, each with its method
    if plan:
        unknown = set(plan) - set(tensors)
        if unknown:
            raise ValueError(f"plan names tensors no weight node reads or writes: {sorted(unknown)[:5]}")
        tensors = sorted(plan)
    x, _ = _calibration(request, int(request["calibration_samples"]), "wide")
    model = onnx.ModelProto()
    model.CopyFrom(graph)
    graph_input = model.graph.input[0].name
    have = {o.name for o in model.graph.output}
    for t in tensors:
        if t != graph_input and t not in have:
            model.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
    options = ort.SessionOptions()
    options.intra_op_num_threads = os.cpu_count()
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in session.get_outputs()]

    def taps(image):
        values = dict(zip(out_names, session.run(None, {graph_input: image[None]})))
        values[graph_input] = image
        return values
    t0 = time.perf_counter()
    stats = {t: {"lo": np.inf, "hi": -np.inf} for t in tensors}
    for image in x:
        values = taps(image)
        for t in tensors:
            stats[t]["lo"] = min(stats[t]["lo"], float(values[t].min()))
            stats[t]["hi"] = max(stats[t]["hi"], float(values[t].max()))
    bins = 2048
    for t, s in stats.items():
        s["absmax"] = max(abs(s["lo"]), abs(s["hi"]))
        s["e_abs"] = np.linspace(0, max(s["absmax"], 1e-12), bins + 1)
        s["e_val"] = np.linspace(s["lo"], max(s["hi"], s["lo"] + 1e-12), bins + 1)
        s["h_abs"], s["h_val"] = np.zeros(bins), np.zeros(bins)
    for image in x:
        values = taps(image)
        for t in tensors:
            v = values[t].ravel()
            stats[t]["h_abs"] += np.histogram(np.abs(v), stats[t]["e_abs"])[0]
            stats[t]["h_val"] += np.histogram(v, stats[t]["e_val"])[0]
    symmetric = request["symmetry"] == "SYMMETRIC"
    ranges, clipped = {}, {}
    for t in tensors:
        if plan:
            method, percentile = plan[t][0], float(plan[t][1] if plan[t][1] is not None else 99.99)
        else:
            method, percentile = request["range_method"], float(request.get("percentile", 99.99))
        lo, hi = _range(method, symmetric, stats[t], percentile)
        ranges[t] = [float(lo), float(hi)]
        s = stats[t]
        c_val = (s["e_val"][:-1] + s["e_val"][1:]) / 2
        clipped[t] = float(s["h_val"][(c_val < min(lo, 0)) | (c_val > max(hi, 0))].sum() / max(s["h_val"].sum(), 1))
    work = Path(request["work_dir"])
    _write(work / "ranges.json", ranges)
    return {"ranges_path": str(work / "ranges.json"), "ranges_sha256": _sha(work / "ranges.json"),
            "tensors": len(tensors), "calibration_samples": len(x), "seconds": time.perf_counter() - t0,
            "clipped_fraction": {"max": max(clipped.values()), "mean": float(np.mean(list(clipped.values())))},
            "range_width_vs_minmax": {"median": float(np.median([
                (ranges[t][1] - min(ranges[t][0], 0)) / max(stats[t]["hi"] - min(stats[t]["lo"], 0), 1e-12)
                for t in tensors]))}}


def _round_stochastic(w, bits, rng, per_channel=True):
    flat, scale, qmax = _channel_scale(w, bits, per_channel)
    t = flat.astype(np.float64) / scale[:, None]
    floor = np.floor(t)
    q = floor + (rng.random(t.shape) < (t - floor))
    edge = np.abs(t) >= qmax - 1e-6                   # max |w| (per channel / tensor) stays exact: the pass recomputes it
    q = np.where(edge, np.sign(t) * np.floor(np.abs(t) + 0.5), q)
    q = np.clip(q, -(qmax + 1), qmax)
    return (q.astype(np.float32) * scale[:, None]).astype(np.float32).reshape(w.shape)


def op_stochastic_round(request, rcb):
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    _, weights, by_name = _weights(rcb)
    rng = np.random.default_rng(int(request["seed"]))
    out, requant = {}, {}
    for node in names:
        w = weights[by_name[node].input[1]].astype(np.float32)
        for f in request["formats"]:
            out[f"{node}|{f}"] = _round_stochastic(w, BITS[f], rng, _per_channel(request))
            requant[f"{node}|{f}"] = _requant_error(out[f"{node}|{f}"], BITS[f], _per_channel(request))
    work = Path(request["work_dir"])
    np.savez(work / "rounded.npz", **out)
    return {"rounded_weights": str(work / "rounded.npz"), "rounded_weights_sha256": _sha(work / "rounded.npz"),
            "requant_max_steps": max(requant.values()), "tensors": len(out)}


# --------------------------------------------------------------------------- #
# PyTorch (GPU venv): a small executor of the exported graph, AdaRound and the OS+ search
# --------------------------------------------------------------------------- #
class _Executor:
    def __init__(self, export_path, weights_path, device):
        import torch
        export = _read(export_path)
        data = np.load(weights_path)
        self.torch, self.device = torch, device
        self.inits = {name: torch.from_numpy(np.ascontiguousarray(data[f"a{k}"])).to(device)
                      for k, name in enumerate(export["initializers"])}
        self.nodes, self.input = export["nodes"], export["input"]

    def node(self, name):
        return next(n for n in self.nodes if n["name"] == name)

    def apply(self, n, args):
        import torch.nn.functional as F
        torch, op, a = self.torch, n["op"], n["attrs"]
        if op == "Conv":
            pads = a.get("pads", [0, 0, 0, 0])
            x = args[0]
            if pads[:2] != pads[2:]:
                x, pads = F.pad(x, (pads[1], pads[3], pads[0], pads[2])), [0, 0, 0, 0]
            return F.conv2d(x, args[1], args[2] if len(args) > 2 else None, a.get("strides", [1, 1]),
                            (pads[0], pads[1]), a.get("dilations", [1, 1]), a.get("group", 1))
        if op == "Relu":
            return torch.relu(args[0])
        if op == "Clip":                                              # MobileNetV2 ReLU6: min / max as inputs
            if len(n["inputs"]) != 3 or not all(n["inputs"]):
                raise NotImplementedError("PyTorch executor: Clip needs both min and max inputs")
            return torch.clamp(args[0], float(args[1]), float(args[2]))
        if op == "Sigmoid":                                           # EfficientNet SiLU and squeeze-excitation
            return torch.sigmoid(args[0])
        if op in ("Add", "Sub", "Mul", "Div"):
            return {"Add": torch.add, "Sub": torch.sub, "Mul": torch.mul, "Div": torch.div}[op](args[0], args[1])
        if op == "MaxPool":
            pads = a.get("pads", [0, 0, 0, 0])
            x = args[0]
            if pads[:2] != pads[2:]:
                x, pads = F.pad(x, (pads[1], pads[3], pads[0], pads[2]), value=float("-inf")), [0, 0, 0, 0]
            return F.max_pool2d(x, a["kernel_shape"], a.get("strides", a["kernel_shape"]), (pads[0], pads[1]),
                                a.get("dilations", [1, 1]), bool(a.get("ceil_mode", 0)))
        if op == "ReduceMean":
            axes = args[1].tolist() if len(args) > 1 else a["axes"]
            return args[0].mean(dim=tuple(int(v) for v in axes), keepdim=bool(a.get("keepdims", 1)))
        if op == "GlobalAveragePool":
            return args[0].mean(dim=(2, 3), keepdim=True)
        if op == "Reshape":
            shape = [int(v) for v in args[1].tolist()]
            if shape and shape[0] == 1 and args[0].shape[0] != 1:     # the export's batch of one
                shape[0] = args[0].shape[0]
            return args[0].reshape(shape)
        if op == "Flatten":
            return args[0].flatten(int(a.get("axis", 1)))
        if op == "Gemm":
            x, w = args[0], args[1]
            x = x.t() if a.get("transA", 0) else x
            w = w.t() if a.get("transB", 0) else w
            y = a.get("alpha", 1.0) * x @ w
            return y + a.get("beta", 1.0) * args[2] if len(args) > 2 else y
        if op == "Pad":
            p = [int(v) for v in args[1].tolist()]
            half = len(p) // 2
            torch_pads = []
            for d in reversed(range(half)):
                torch_pads += [p[d], p[d + half]]
            return F.pad(args[0], torch_pads, value=float(args[2]) if len(args) > 2 else 0.0)
        raise NotImplementedError(f"PyTorch executor: unsupported op {op}")

    def run(self, x, stop):
        """The FP32 value of tensor ``stop`` for a batch ``x``."""
        if stop == self.input:
            return x
        env = {self.input: x}
        for n in self.nodes:
            args = [env[i] if i in env else self.inits[i] for i in n["inputs"] if i]
            env[n["outputs"][0]] = self.apply(n, args)
            if stop in n["outputs"]:
                return env[stop]
        raise KeyError(stop)

    def collect(self, images, stop, batch=64):
        torch = self.torch
        with torch.no_grad():
            return torch.cat([self.run(torch.from_numpy(np.ascontiguousarray(images[i:i + batch])).to(self.device), stop)
                              for i in range(0, len(images), batch)])


def _torch_fake_quant(torch, x, lo, hi):
    """The pass's INT8 activation quantizer with int_qparams on the (encoded) range [lo, hi]."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = (hi - lo) / 255 if hi > lo else 1.0
    zp = float(np.clip(np.round(-128 - lo / scale), -128, 127))
    return (torch.clamp(torch.round(x / scale) + zp, -128, 127) - zp) * scale


def _layer(torch, executor, n):
    import torch.nn.functional as F
    if n["op"] == "Gemm":
        if n["attrs"].get("transA", 0) or not n["attrs"].get("transB", 0):
            raise NotImplementedError("Gemm weights must be [out, in] (transB=1)")
        return lambda x, w, b: F.linear(x, w, b)
    return lambda x, w, b: executor.apply({"op": "Conv", "attrs": n["attrs"]}, [x, w, b] if b is not None else [x, w])


def op_adaround(request, rcb):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(int(request["seed"]))
    executor = _Executor(request["graph_export"], request["graph_weights"], device)
    ranges = _ranges(request)
    x, _ = _calibration(request, int(request["calibration_samples"]), "wide")
    # 1000 iterations keep most of the 2000-iteration gain on ResNet18 (int4 reconstruction 0.84 -> 0.127 vs 0.094 at
    # layer1.0.conv1) at half the time; formats above max_bits keep nearest rounding (no measurable gain at int7/8)
    cfg = {"iterations": 1000, "batch": 32, "lr": 1e-3, "reg_weight": 0.01, "beta": (20.0, 2.0), "warmup": 0.2,
           "zeta": 1.1, "gamma": -0.1, "max_bits": 6, **request.get("config", {})}
    zeta, gamma = cfg["zeta"], cfg["gamma"]
    out, report = {}, {}
    t_all = time.perf_counter()
    for node_name in request["nodes"]:
        n = executor.node(node_name)
        w = executor.inits[n["inputs"][1]]
        b = executor.inits[n["inputs"][2]] if len(n["inputs"]) > 2 and n["inputs"][2] else None
        layer = _layer(torch, executor, n)
        X = executor.collect(x, n["inputs"][0])
        lo, hi = ranges[n["inputs"][0]]
        for fmt in request["formats"]:
            t0 = time.perf_counter()
            bits = BITS[fmt]
            qmax, qmin = (1 << (bits - 1)) - 1, -(1 << (bits - 1))
            flat = w.reshape(w.shape[0], -1)
            scale = (flat.abs().amax(1) if _per_channel(request) else flat.abs().max().expand(flat.shape[0])) / qmax
            scale = torch.where(scale > 0, scale, torch.ones_like(scale)).reshape(-1, *([1] * (w.dim() - 1)))
            t = w / scale
            floor = torch.floor(t)
            edge = t.abs() >= qmax - 1e-6                       # max |w| of a channel stays exact
            nearest = torch.sign(t) * torch.floor(t.abs() + 0.5)
            if bits > cfg["max_bits"]:
                out[f"{node_name}|{fmt}"] = (torch.clamp(nearest, qmin, qmax) * scale).cpu().numpy().astype(np.float32)
                report[f"{node_name}|{fmt}"] = {"rounding": "NEAREST", "seconds": time.perf_counter() - t0}
                continue
            rest = (t - floor).clamp(1e-4, 1 - 1e-4)
            V = (-torch.log((zeta - gamma) / (rest - gamma) - 1)).detach().requires_grad_(True)
            optimizer = torch.optim.Adam([V], lr=cfg["lr"])

            def soft(hard=False):
                h = torch.clamp(torch.sigmoid(V) * (zeta - gamma) + gamma, 0, 1)
                q = torch.clamp(floor + ((h >= 0.5).float() if hard else h), qmin, qmax)
                return torch.where(edge, nearest, q) * scale, h

            # Every call runs before the layer's inputs are released by `del X` below.
            def reconstruction(weight, idx):
                xb = X[idx]  # noqa: F821
                with torch.no_grad():
                    target = layer(xb, w, b)
                return (layer(_torch_fake_quant(torch, xb, lo, hi), weight, b) - target).pow(2).sum(1).mean()
            check = torch.arange(min(len(X), 256), device=device)
            with torch.no_grad():
                before = float(reconstruction(torch.where(edge, nearest, torch.clamp(nearest, qmin, qmax)) * scale, check))
            warm = int(cfg["warmup"] * cfg["iterations"])
            for it in range(cfg["iterations"]):
                idx = torch.randint(0, len(X), (cfg["batch"],), device=device)
                weight, h = soft()
                loss = reconstruction(weight, idx)
                if it >= warm:
                    progress = (it - warm) / max(cfg["iterations"] - warm, 1)
                    beta = cfg["beta"][1] + (cfg["beta"][0] - cfg["beta"][1]) * (1 - progress)
                    loss = loss + cfg["reg_weight"] * (1 - (2 * h[~edge] - 1).abs().pow(beta)).sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                final, h = soft(hard=True)
                after = float(reconstruction(final, check))
                flipped = float(((final / scale).round() != torch.where(edge, nearest, torch.clamp(nearest, qmin, qmax)))
                                .float().mean())
                undecided = float(((h > 0.01) & (h < 0.99)).float().mean())
            out[f"{node_name}|{fmt}"] = final.detach().cpu().numpy().astype(np.float32)
            report[f"{node_name}|{fmt}"] = {"rounding": "ADAROUND", "reconstruction_nearest": before,
                                            "reconstruction_adaround": after,
                                            "changed_vs_nearest": flipped, "soft_undecided": undecided,
                                            "seconds": time.perf_counter() - t0}
        del X
        if device == "cuda":
            torch.cuda.empty_cache()
    work = Path(request["work_dir"])
    np.savez(work / "rounded.npz", **out)
    return {"rounded_weights": str(work / "rounded.npz"), "rounded_weights_sha256": _sha(work / "rounded.npz"),
            "device": device, "config": cfg, "seconds": time.perf_counter() - t_all, "layers": report,
            "granularity": "PER_CHANNEL" if _per_channel(request) else "PER_TENSOR",
            "note": "layer-local AdaRound: FP32 inputs of the layer, its INT8 input quantizer, FP32 target output"}


def _per_weight_channel(xp, w, groups):
    """A per-input-channel vector v laid out like a conv weight [C_out, C_in / groups, 1, 1]: entry (o, j) is v at
    input channel (o // (C_out / groups)) * (C_in / groups) + j. groups == 1 keeps the plain broadcast (ResNet18
    unchanged); depthwise / grouped convs (MobileNetV2, EfficientNet) need the gather. xp: torch or numpy."""
    if groups == 1:
        return lambda v: v.reshape(1, -1, 1, 1)
    cout, cin_g = w.shape[0], w.shape[1]
    if xp.__name__ == "torch":
        o, j = xp.arange(cout, device=w.device).view(-1, 1), xp.arange(cin_g, device=w.device).view(1, -1)
    else:
        o, j = xp.arange(cout).reshape(-1, 1), xp.arange(cin_g).reshape(1, -1)
    index = (o // (cout // groups)) * cin_g + j
    return lambda v: v[index].reshape(cout, cin_g, 1, 1)


def op_os_plus_search(request, rcb):
    """Per target convolution, the transformation of its input with the least output error: no change, channel
    shift z = (max + min) / 2 only, channel scale s = max(1, half-range / t) only, or shift and scale (Wei et al.
    2023), t over quantiles of the half-ranges. The error uses INT8 inputs (the requested symmetry, min/max range)
    and INT8 per-channel weights; no change is kept when nothing beats it (sparse ReLU inputs: zeros stop being
    exact once shifted)."""
    import torch
    import torch.nn.functional as F
    device = "cuda" if torch.cuda.is_available() else "cpu"
    executor = _Executor(request["graph_export"], request["graph_weights"], device)
    x, _ = _calibration(request, int(request["calibration_samples"]), "wide")
    grid = [float(q) for q in request.get("quantiles", [0.5, 0.75, 0.9, 0.95, 0.99])]
    symmetric = request.get("symmetry", "SYMMETRIC") == "SYMMETRIC"
    # the weight format of the objective: folding s into W raises per-channel max |W|, which costs most at low bits
    objective_bits = BITS[request.get("weight_format", "int8")]
    report_formats = [f for f in ("int4", "int6", "int8")]
    out, report = {}, {}
    for name in request["nodes"]:
        n = executor.node(name)
        if n["op"] != "Conv":
            raise ValueError(f"OS+ supports convolutions only: {name}")
        w, b = executor.inits[n["inputs"][1]], executor.inits[n["inputs"][2]]
        pads = n["attrs"].get("pads", [0, 0, 0, 0])
        attrs = {**n["attrs"], "pads": [0, 0, 0, 0]}
        per_weight = _per_weight_channel(torch, w, int(n["attrs"].get("group", 1)))
        X = F.pad(executor.collect(x, n["inputs"][0]), (pads[1], pads[3], pads[0], pads[2]))
        with torch.no_grad():
            target = executor.apply({"op": "Conv", "attrs": attrs}, [X, w, b])
            lo, hi = X.amin(dim=(0, 2, 3)), X.amax(dim=(0, 2, 3))
            shift = (hi + lo) / 2
            ones, zeros = torch.ones_like(shift), torch.zeros_like(shift)

            # Every call runs before the inputs and reference output are released below.
            def error(zc, sc, bits=objective_bits):
                xs = (X - zc.view(1, -1, 1, 1)) / sc.view(1, -1, 1, 1)  # noqa: F821
                if symmetric:
                    t = xs.abs().max()
                    xq = torch.clamp(torch.round(xs / (t / 127)), -128, 127) * (t / 127)
                else:
                    xq = _torch_fake_quant(torch, xs, float(xs.min()), float(xs.max()))
                w2 = w * per_weight(sc)
                qmax = (1 << (bits - 1)) - 1
                s_w = (w2.reshape(w2.shape[0], -1).abs().amax(1) / qmax).clamp_min(1e-12).view(-1, 1, 1, 1)
                wq = torch.clamp(torch.round(w2 / s_w), -qmax - 1, qmax) * s_w
                b2 = b + (w * per_weight(zc)).sum(dim=(1, 2, 3))
                return float((executor.apply({"op": "Conv", "attrs": attrs}, [xq, wq, b2]) - target).pow(2).mean())  # noqa: F821
            trials = [(error(zeros, ones), "NONE", None, zeros, ones), (error(shift, ones), "SHIFT", None, shift, ones)]
            for zc, kind in ((zeros, "SCALE"), (shift, "SHIFT_SCALE")):
                half = torch.maximum((hi - zc).abs(), (lo - zc).abs()).clamp_min(1e-12)
                for q in grid:
                    sc = torch.clamp(half / torch.quantile(half, q), min=1.0)
                    trials.append((error(zc, sc), kind, q, zc, sc))
            best = min(trials, key=lambda r: r[0])
            by_format = {f: {"identity": error(zeros, ones, BITS[f]), "chosen": error(best[3], best[4], BITS[f])}
                         for f in report_formats}
        identity = trials[0][0]
        if best[1] != "NONE":
            out[f"{name}|shift"] = best[3].cpu().numpy().astype(np.float32)
            out[f"{name}|scale"] = best[4].cpu().numpy().astype(np.float32)
        report[name] = {"chosen": best[1], "quantile": best[2], "error_identity": identity,
                        "error_shift_only": trials[1][0], "error_chosen": best[0],
                        "max_scale": float(best[4].max()), "relative_gain": 1 - best[0] / max(identity, 1e-30),
                        "input_nonzero_fraction": float((X != 0).float().mean()),
                        "error_by_weight_format": by_format}
        del X, target
    work = Path(request["work_dir"])
    np.savez(work / "os_plus.npz", **out)
    return {"parameters": str(work / "os_plus.npz"), "parameters_sha256": _sha(work / "os_plus.npz"),
            "targets": report, "improved": sorted(k for k, v in report.items() if v["chosen"] != "NONE"),
            "device": device, "objective": (f"mean squared conv output error, {'symmetric' if symmetric else 'affine'} "
                                            f"INT8 input (min/max) and {request.get('weight_format', 'int8')} "
                                            f"per-channel weights")}


def op_apply_os_plus(request, rcb):
    """Rewrite each target conv: explicit zero Pad -> Sub z -> Div s -> conv(W * s, b + sum W z, pads 0)."""
    import onnx
    import onnxruntime as ort
    from onnx import helper, numpy_helper
    source = rcb.MODEL_DIR / "model.onnx"
    model = onnx.load(str(source))
    params = np.load(_checked(request, "parameters"))
    inits = {i.name: i for i in model.graph.initializer}
    new_nodes, done = [], []
    for node in model.graph.node:
        if node.name not in request["nodes"]:
            new_nodes.append(node)
            continue
        if node.op_type != "Conv" or len(node.input) < 3:
            raise ValueError(f"{node.name}: OS+ needs a convolution with a bias")
        z, s = params[f"{node.name}|shift"], params[f"{node.name}|scale"]
        w = numpy_helper.to_array(inits[node.input[1]]).astype(np.float32)
        b = numpy_helper.to_array(inits[node.input[2]]).astype(np.float32)
        attrs = {a.name: a for a in node.attribute}
        pads = list(onnx.helper.get_attribute_value(attrs["pads"])) if "pads" in attrs else [0, 0, 0, 0]
        x = node.input[0]
        tag = f"osp_{node.name}"
        chain = []
        if any(pads):
            pad_const = f"{tag}_pads"
            model.graph.initializer.append(numpy_helper.from_array(
                np.array([0, 0, pads[0], pads[1], 0, 0, pads[2], pads[3]], np.int64), pad_const))
            chain.append(helper.make_node("Pad", [x, pad_const], [f"{tag}_padded"], name=f"{tag}_pad", mode="constant"))
            x = f"{tag}_padded"
        for op, value in (("Sub", z), ("Div", s)):
            const = f"{tag}_{op.lower()}_c"
            model.graph.initializer.append(numpy_helper.from_array(value.reshape(1, -1, 1, 1).astype(np.float32), const))
            chain.append(helper.make_node(op, [x, const], [f"{tag}_{op.lower()}"], name=f"{tag}_{op.lower()}"))
            x = f"{tag}_{op.lower()}"
        group = int(onnx.helper.get_attribute_value(attrs["group"])) if "group" in attrs else 1
        per_weight = _per_weight_channel(np, w, group)
        inits[node.input[1]].CopyFrom(numpy_helper.from_array((w * per_weight(s)).astype(np.float32), node.input[1]))
        inits[node.input[2]].CopyFrom(numpy_helper.from_array(
            (b + (w.astype(np.float64) * per_weight(z)).sum(axis=(1, 2, 3))).astype(np.float32), node.input[2]))
        node.input[0] = x
        if "pads" in attrs:
            attrs["pads"].CopyFrom(helper.make_attribute("pads", [0, 0, 0, 0]))
        new_nodes += chain + [node]
        done.append(node.name)
    if sorted(done) != sorted(request["nodes"]):
        raise ValueError("some OS+ targets are not nodes of the model")
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    work = Path(request["work_dir"])
    folder = work / "model"
    folder.mkdir()
    onnx.save(model, str(folder / "model.onnx"))
    shutil.copy(rcb.MODEL_DIR / "metadata.json", folder / "metadata.json")
    # FP32 equivalence on calibration images of both subsets
    xs = np.concatenate([_calibration(request, 8, "pool")[0], _calibration(request, 8, "wide")[0]])

    def logits(path):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return np.stack([sess.run(None, {name: v[None]})[0][0] for v in xs])
    a, b2 = logits(source), logits(folder / "model.onnx")
    diff = float(np.abs(a - b2).max())
    scale = float(np.abs(a).max())
    equivalent = bool(diff <= 1e-3 * max(scale, 1.0) and (a.argmax(1) == b2.argmax(1)).all())
    return {"model_onnx": str(folder / "model.onnx"), "model_sha256": _sha(folder / "model.onnx"),
            "fp_equivalence": {"images": len(xs), "max_abs_logit_diff": diff, "max_abs_logit": scale,
                               "top1_agreement": float((a.argmax(1) == b2.argmax(1)).mean()), "equivalent": equivalent},
            "transformed_nodes": done}


def op_sqnr_pairs(request, rcb):
    """Joint single-pair logit noise; the interaction of a pair is joint - single_a - single_b (same images)."""
    sim = _simulator(request, rcb, int(request["calibration_samples"]))
    reference = sim({})
    noise = lambda z: float(((z - reference) ** 2).sum())                  # noqa: E731
    singles, joint = {}, {}
    t0 = time.perf_counter()
    for a, b in request["pairs"]:
        for node in (a, b):
            for f in request["formats"][node]:
                if f not in singles.setdefault(node, {}):
                    singles[node][f] = noise(sim({node: f}))
        joint[f"{a}|{b}"] = {f"{fa}|{fb}": noise(sim({a: fa, b: fb}))
                             for fa in request["formats"][a] for fb in request["formats"][b]}
    return {"singles": singles, "joint": joint, "seconds": time.perf_counter() - t0,
            "interactions": {pair: {k: v - singles[pair.split("|")[0]][k.split("|")[0]]
                                    - singles[pair.split("|")[1]][k.split("|")[1]] for k, v in terms.items()}
                             for pair, terms in joint.items()}}


def op_sqnr_conditional(request, rcb):
    """Conditional SQNR: the logit noise a target site adds at each format while every other site is quantized
    as in the background configuration; the reference is the background with the target itself FP32 (so FP32
    costs 0 and coarser formats cost more, as in the single-site table, whose background is all FP32)."""
    sim = _simulator(request, rcb, int(request["calibration_samples"]))
    background = request["background"]
    t0 = time.perf_counter()
    costs, runs = {}, 0
    for node in request["targets"]:
        rest = {k: v for k, v in background.items() if k != node}
        reference = sim(rest)
        costs[node] = {f: float(((sim({**rest, node: f}) - reference) ** 2).sum()) for f in request["formats"][node]}
        runs += 1 + len(request["formats"][node])
    return {"costs": costs, "seconds": time.perf_counter() - t0, "runs": runs}


def op_block_eval(request, rcb):
    """Error of a block's output tensor with its weight sites quantized (each alone and jointly), every other
    node FP32; the gap between the joint error and the sum of the single errors is the non-additivity."""
    import itertools
    out = {}
    t0 = time.perf_counter()
    for block in request["blocks"]:
        sim = _simulator(request, rcb, int(request["calibration_samples"]), output=block["output"])
        reference = sim({})
        err = lambda cfg: float(((sim(cfg) - reference) ** 2).sum())          # noqa: E731
        singles = {n: {f: err({n: f}) for f in request["formats"][n]} for n in block["nodes"]}
        combos = {}
        for choice in itertools.product(*(request["formats"][n] for n in block["nodes"])):
            cfg = dict(zip(block["nodes"], choice))
            joint = err(cfg)
            additive = sum(singles[n][f] for n, f in cfg.items())
            combos["|".join(choice)] = {"joint": joint, "sum_of_singles": additive,
                                        "non_additivity": joint - additive}
        out[block["id"]] = {"nodes": block["nodes"], "output": block["output"], "singles": singles, "combos": combos,
                            "reference_energy": float((reference ** 2).sum())}
    return {"blocks": out, "seconds": time.perf_counter() - t0}


MAGNITUDE_SAMPLE = 8192         # |x| values kept per image and tensor for the magnitude quantiles


def magnitude_stats(sample, absmax):
    """Magnitudes of the nonzero values (zero is exact in INT with a zero point and in posit): median and 99.9th
    percentile of |x|, and how far the largest value stretches a range beyond 99.9% of them."""
    sample = np.asarray(sample, np.float64)
    sample = sample[sample > 0]
    if sample.size == 0:
        return {"nonzero_abs_median": 0.0, "nonzero_abs_p999": 0.0, "absmax_over_p999": None}
    p999 = float(np.quantile(sample, 0.999))
    return {"nonzero_abs_median": float(np.median(sample)), "nonzero_abs_p999": p999,
            "absmax_over_p999": float(absmax / p999) if p999 > 0 else None}


def op_activation_profile(request, rcb):
    """Per weight node: input (slot "input", default) or output (slot "output") activation statistics on wide
    calibration images (FP32 model): per-channel max |x| and max - min spread, zero fraction, and the magnitudes of
    the nonzero values (magnitude_stats, on a seeded sample of MAGNITUDE_SAMPLE values per image)."""
    import onnx
    import onnxruntime as ort
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    info = {n["name"]: n for n in nodes}
    slot = request.get("slot", "input")
    if slot not in ("input", "output"):
        raise ValueError("slot must be input or output")
    pick = 0 if slot == "input" else -1
    tensors = sorted({info[n]["act_tensors"][pick] for n in names})
    x, _ = _calibration(request, int(request["calibration_samples"]), "wide")
    model = onnx.ModelProto()
    model.CopyFrom(graph)
    graph_input = model.graph.input[0].name
    for t in tensors:
        if t != graph_input:
            model.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in session.get_outputs()]
    channel_max, channel_hi, channel_lo, zeros, count = {}, {}, {}, {}, {}
    samples, rng = {t: [] for t in tensors}, np.random.default_rng(0)
    for image in x:
        values = dict(zip(out_names, session.run(None, {graph_input: image[None]})))
        values[graph_input] = image[None]
        for t in tensors:
            v = values[t]
            axes = (0,) + tuple(range(2, v.ndim))
            m = np.abs(v).max(axis=axes)
            channel_max[t] = np.maximum(channel_max.get(t, 0), m)
            channel_hi[t] = np.maximum(channel_hi.get(t, -np.inf), v.max(axis=axes))
            channel_lo[t] = np.minimum(channel_lo.get(t, np.inf), v.min(axis=axes))
            zeros[t] = zeros.get(t, 0) + int((v == 0).sum())
            count[t] = count.get(t, 0) + v.size
            flat = np.abs(v).ravel()
            samples[t].append(flat[rng.choice(flat.size, min(MAGNITUDE_SAMPLE, flat.size), replace=False)])
    out = {}
    for n in names:
        t = info[n]["act_tensors"][pick]
        m, spread = channel_max[t], channel_hi[t] - channel_lo[t]
        out[n] = {"tensor": t, "channels": int(m.size), "absmax": float(m.max()),
                  "channel_absmax_max_over_median": float(m.max() / max(np.median(m), 1e-12)),
                  "channels_over_4x_median": int((m > 4 * np.median(m)).sum()),
                  # affine (min..max) ranges: the per-tensor span over the median channel's own span
                  "tensor_span_over_median_channel_span": float((channel_hi[t].max() - channel_lo[t].min())
                                                                / max(np.median(spread), 1e-12)),
                  "channels_span_over_4x_median": int((spread > 4 * np.median(spread)).sum()),
                  "min": float(channel_lo[t].min()), "zero_fraction": zeros[t] / count[t],
                  **magnitude_stats(np.concatenate(samples[t]), float(m.max()))}
    return {"sites": out, "calibration_samples": len(x), "slot": slot}


def op_output_kl(request, rcb):
    """Single-site KL(softmax(z_FP32) || softmax(z_q)) summed over calibration images, rest FP32."""
    n = int(request["calibration_samples"])
    sim = _simulator(request, rcb, n)
    graph, nodes, names, elems, macs, module = rcb.graph_info()

    def log_softmax(z):
        z = z - z.max(-1, keepdims=True)
        return z - np.log(np.exp(z).sum(-1, keepdims=True))
    reference = log_softmax(sim({}))
    p = np.exp(reference)
    t0 = time.perf_counter()
    candidates = request.get("candidates", request["formats"])
    costs = {node: {c: float((p * (reference - log_softmax(sim({node: c})))).sum()) for c in candidates}
             for node in names}
    return {"costs": costs, "timing": {"table_s": time.perf_counter() - t0}}


def op_recon_mse(request, rcb):
    """Single-site local error: the squared error of the site's own (INT8-quantized) output tensor against FP32,
    summed over calibration images, every other node FP32. Ignores how the error propagates downstream."""
    graph, nodes, names, elems, macs, module = rcb.graph_info()
    info = {n["name"]: n for n in nodes}
    n = int(request["calibration_samples"])
    t0 = time.perf_counter()
    costs = {}
    for node in names:
        sim = _simulator(request, rcb, n, output=info[node]["act_tensors"][-1])
        reference = sim({})
        costs[node] = {c: float(((sim({node: c}) - reference) ** 2).sum())
                       for c in request.get("candidates", request["formats"])}
    return {"costs": costs, "timing": {"table_s": time.perf_counter() - t0}}


def op_hawq(request, rcb):
    """HAWQ-style cost (GPU): mean Hutchinson trace of the loss Hessian per weight tensor / #params x ||dW||^2,
    with the pool's rounding; cross-entropy on the labelled calibration images."""
    import torch
    import torch.nn.functional as F
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(int(request.get("seed", 0)))
    executor = _Executor(request["graph_export"], request["graph_weights"], device)
    x, y = _estimator_inputs(request, int(request["calibration_samples"]))
    nodes = request["nodes"]
    names = [executor.node(n)["inputs"][1] for n in nodes]
    params = [executor.inits[name].clone().requires_grad_(True) for name in names]
    for name, param in zip(names, params):
        executor.inits[name] = param
    xb, yb = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    output = executor.nodes[-1]["outputs"][0]
    iterations = int(request.get("iterations", 50))
    traces = torch.zeros(len(params), device=device)
    # micro-batches: the baselines' per-model HAWQ batch (EfficientNet-B0 16: one batch of 64 with create_graph exceeds
    # the 12 GB GPU); the same Hessian of the mean cross-entropy, each micro-batch weighted by its share, the graph
    # rebuilt per probe. Without one (ResNet18, MobileNetV2) the single-batch path below is unchanged.
    batch = int(request.get("batch") or (getattr(rcb, "SPEC", None) or {}).get("hawq_batch") or len(x))
    t0 = time.perf_counter()
    if batch >= len(x):
        loss = F.cross_entropy(executor.run(xb, output), yb)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        for _ in range(iterations):
            vs = [torch.randint_like(p, 2) * 2 - 1 for p in params]
            hv = torch.autograd.grad(grads, params, grad_outputs=vs, retain_graph=True)
            traces += torch.stack([(h * v).sum() for h, v in zip(hv, vs)]).detach()
    else:
        chunks = [(xb[i:i + batch], yb[i:i + batch]) for i in range(0, len(x), batch)]
        for _ in range(iterations):
            vs = [torch.randint_like(p, 2) * 2 - 1 for p in params]
            for xc, yc in chunks:
                loss = F.cross_entropy(executor.run(xc, output), yc) * (len(xc) / len(x))
                grads = torch.autograd.grad(loss, params, create_graph=True)
                hv = torch.autograd.grad(grads, params, grad_outputs=vs)
                traces += torch.stack([(h * v).sum() for h, v in zip(hv, vs)]).detach()
                del loss, grads, hv
    traces = (traces / iterations).cpu().numpy()
    rounded = _rounded(request)
    costs = {}
    for k, node in enumerate(nodes):
        w = params[k].detach().cpu().numpy().astype(np.float32)
        costs[node] = {}
        for f in request["formats"]:
            if rounded is not None:
                q = rounded[f"{node}|{f}"]
            else:
                flat, scale, qmax = _channel_scale(w, BITS[f])
                q = (np.clip(np.sign(flat / scale[:, None]) * np.floor(np.abs(flat / scale[:, None]) + 0.5),
                             -qmax - 1, qmax) * scale[:, None]).reshape(w.shape)
            costs[node][f] = float(traces[k] / w.size * ((q.astype(np.float64) - w) ** 2).sum())
    return {"costs": costs, "traces": {n: float(t) for n, t in zip(nodes, traces)},
            "timing": {"table_s": time.perf_counter() - t0, "iterations": iterations, "device": device, "batch": batch}}


OPS = {"prepare_context": op_prepare_context, "output_kl": op_output_kl, "recon_mse": op_recon_mse, "hawq": op_hawq, "sqnr_pairs": op_sqnr_pairs, "sqnr_conditional": op_sqnr_conditional,
       "block_eval": op_block_eval, "activation_profile": op_activation_profile, "diagnose": op_diagnose, "bc": op_bc, "sqnr": op_sqnr,
       "compile": op_compile, "evaluate": op_evaluate, "export_graph": op_export_graph,
       "calibrate_ranges": op_calibrate_ranges, "stochastic_round": op_stochastic_round, "adaround": op_adaround,
       "os_plus_search": op_os_plus_search, "apply_os_plus": op_apply_os_plus}


def main():
    request_path, response_path = sys.argv[1:3]
    request = _read(request_path)
    started = time.perf_counter()
    try:
        rcb = _setup(request)
        response = {"status": "SUCCESS", **OPS[request["op"]](request, rcb)}
        code = 0
    except BaseException as error:        # SystemExit from the baseline helpers included
        response = {"status": "FAILED", "error": type(error).__name__, "message": str(error)[-2000:],
                    "traceback": traceback.format_exc()[-4000:]}
        code = 1
    response["worker_seconds"] = time.perf_counter() - started
    _write(response_path, response)
    sys.exit(code)


if __name__ == "__main__":
    main()
