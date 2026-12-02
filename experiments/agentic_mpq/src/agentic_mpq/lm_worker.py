"""One numerical operation of the causal-LM (dense Transformer) tools, in its own process (onnx-mlir venv).

    <onnx-mlir venv>/bin/python lm_worker.py request.json response.json

Same request / response protocol as mpq_worker.py. The model is a causal-LM ONNX export of
qwen3_prepare.py (input_ids [1, L] -> logits [1, L, vocab], constant causal mask, external weight
data), the sites are its weight MatMuls listed in node_mapping.json, and every op reuses the
mixed-precision research pipeline (run_native_bc_pipeline.native_tables, eval_random_mixed_precision
.build_so) so that costs, quantizer and compiled models match the earlier Qwen3 work.

  prepare_lm_context  sites, article-isolated validation / test windows, calibration, ranges, hashes
  diagnose            per-site weight statistics, activation ranges, SwiGLU block membership
  bc                  native B + C table (weights x activations) on calibration windows
  compile             native build of one allocation + finite-output smoke window
  stochastic_round    seeded stochastic rounding of every projection's weight at each INT format
  calibrate_ranges    activation ranges by MINMAX / PERCENTILE / MSE / KL (affine or symmetric) per tensor
  activation_profile  input / output activation magnitudes and spread per projection (PyTorch)
  evaluate            streamed next-token NLL on a split: per-window CE sums, no batch of logits kept
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

PROJECTION = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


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


def _setup(request):
    mixed = Path(request["mixed_precision_dir"]).resolve()
    sys.path.insert(0, str(mixed))
    sys.path.insert(0, str(mixed / "gpt2_assets" / "python_deps"))       # transformers / tokenizers
    sys.path.append(str(mixed / "qwen35_assets" / "gpu_deps"))           # onnx, only for the CUDA venv (GPU ops)
    os.environ.setdefault("ONNX_MLIR_ROOT", str(mixed.parents[1]))
    if request["op"] != "prepare_lm_context":
        request["_context"] = _read(Path(request["context_dir"]) / "context.json")
    return mixed


def _verify_file(path, expected, cache_dir=None):
    """The file's sha256 must be the recorded one. A full hash is skipped only when this exact file (size, mtime,
    inode) was already verified against the same digest (a stamp book in cache_dir)."""
    import tempfile
    path = Path(path).resolve()
    st = path.stat()
    stamp = [st.st_size, st.st_mtime_ns, st.st_ino]
    book = Path(cache_dir) / "verified_files.json" if cache_dir else None
    known = {}
    if book is not None and book.exists():
        try:
            known = _read(book)
        except ValueError:                             # a concurrent writer: just hash again
            known = {}
    rec = known.get(str(path))
    if rec and rec["stamp"] == stamp and rec["sha256"] == expected:
        return
    actual = _sha(path)
    if actual != expected:
        raise RuntimeError(f"{path} changed since it was recorded (sha256 {actual[:12]}, recorded {expected[:12]})")
    if book is not None:
        book.parent.mkdir(parents=True, exist_ok=True)
        known[str(path)] = {"stamp": stamp, "sha256": actual}
        fd, tmp = tempfile.mkstemp(dir=book.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(known, f)
        os.replace(tmp, book)


def _version(request):
    """The model version a tool works on: {} for the context's model (m0), else the transformed model's artifacts
    (onnx, onnx_sha256, onnx_data_sha256, ranges, ranges_sha256, scales, scales_sha256) as the OS+ tool recorded
    them; every one of them is checked."""
    v = request.get("model_version") or {}
    if v and "_checked" not in request:
        cache = request.get("cache_dir")
        for key in ("onnx", "ranges", "scales"):
            if v.get(key):
                _verify_file(v[key], v[f"{key}_sha256"], cache)
        if v.get("onnx"):
            _verify_file(Path(v["onnx"]).parent / "model.onnx.data", v["onnx_data_sha256"], cache)
        request["_checked"] = True
    return v


def _model_path(request):
    return Path(_version(request).get("onnx") or request["_context"]["model"]["onnx_path"])


def _model_key(request):
    """Identity of the model the ONNX ops read: the protobuf and its external weights together."""
    v = _version(request)
    hashes = ([v["onnx_sha256"], v["onnx_data_sha256"]] if v.get("onnx") else
              [request["_context"]["model"]["onnx_hashes"][k] for k in sorted(request["_context"]["model"]["onnx_hashes"])])
    return hashlib.sha256(json.dumps(hashes).encode()).hexdigest()[:16]


ONNX_OPS = {"diagnose", "bc", "compile", "evaluator_check", "apply_os_plus", "stochastic_round"}
TORCH_OPS = {"evaluator_check", "sqnr", "hawq", "hawq_check", "adaround", "os_plus_search", "apply_os_plus",
             "calibrate_ranges", "activation_profile"}


def _verify_model(request):
    """Before a tool reads the model: the ONNX protobuf and its external data (the context's or the version's), and
    for the PyTorch ops the HF checkpoint files, against the recorded hashes."""
    model, cache = request["_context"]["model"], request.get("cache_dir")
    if request["op"] in ONNX_OPS:
        if _version(request).get("onnx"):
            pass                                        # checked by _version
        else:
            onnx_dir = Path(model["onnx_path"]).parent
            for name, digest in model["onnx_hashes"].items():
                _verify_file(onnx_dir / name, digest, cache)
    if request["op"] in TORCH_OPS:
        _version(request)
        for name, digest in model["hf_hashes"].items():
            _verify_file(Path(model["hf_dir"]) / name, digest, cache)


def _ranges_file(request):
    """The activation ranges the tool prices and compiles with ({tensor: [lo, hi]}): the pool's own (a calibrated
    range method, checked against its recorded hash), else the model version's (OS+), else the context's."""
    if request.get("ranges"):
        if "_ranges_checked" not in request:
            _verify_file(request["ranges"], request["ranges_sha256"], request.get("cache_dir"))
            request["_ranges_checked"] = True
        return Path(request["ranges"])
    return Path(_version(request).get("ranges") or Path(request["context_dir"]) / "ranges.json")


def _per_tensor(request):
    """INT weights with one scale per tensor (the pass without MIXEDP_WEIGHT_PER_CHANNEL), not per output channel."""
    return bool(request.get("weight_per_tensor"))


def int_weight(w, bits, per_tensor=False):
    """The pass's nearest INT weight quantizer of w [out, in] (numpy): per output channel (per_channel_int) or one
    scale per tensor (eval_random_mixed_precision.np_fake_quant_weight, the pass's default)."""
    if per_tensor:
        import eval_random_mixed_precision as erm
        return erm.np_fake_quant_weight(w, f"int{bits}", None)
    from run_w8_per_channel_check import per_channel_int
    return per_channel_int(w, bits)


def _symmetric(request):
    """INT activations quantized symmetrically (eval_random_mixed_precision.int_qparams_symmetric) on the ranges."""
    return bool(request.get("activation_symmetric"))


def _graph(request, external=False):
    import onnx
    return onnx.load(str(_model_path(request)), load_external_data=external)


def _nodes(graph, mapping):
    import eval_random_mixed_precision as erm
    return erm.supported_nodes(graph), [n for n in erm.supported_nodes(graph) if n["name"] in mapping]


def _tokens(request, split, n=None):
    tokens = np.load(Path(request["context_dir"]) / f"{split}_tokens.npy")
    return tokens if n is None else tokens[:n]


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #
def _articles(seed, count, tokenize, seq, exclude_titles):
    """`count` WikiText-103 train articles never used by earlier rounds (content-hash scan), not WikiText-2 (hash or
    normalized title), with at least `seq` tokens; one window = the article's first `seq` tokens."""
    import wt_manifest_scan as scan
    import run_olmoe_route_mass_restore as mr
    w103, wt2 = scan.corpora()
    used, _ = scan.used_wt103_verified(None, w103, wt2)
    h2, t2 = {a["ch"] for a in wt2}, {a["title"].strip().lower() for a in wt2}
    lines = mr.load_lines(mr.WT103)
    free = [a for a in w103 if a["ch"] not in used and a["ch"] not in h2 and a["title"].strip().lower() not in t2
            and a["title"] not in exclude_titles]
    order = np.random.default_rng(seed).permutation(len(free))
    out = []
    for k in order:
        a = free[int(k)]
        text = "".join(lines[a["line_start"]:a["line_end"]])
        ids = tokenize(text)
        if len(ids) >= seq:
            out.append({"title": a["title"], "content_sha256": a["ch"], "ids": ids[:seq], "article_tokens": len(ids)})
        if len(out) == count:
            return out, len(free), len(used)
    raise RuntimeError(f"only {len(out)} unused articles with {seq} tokens")


def op_prepare_lm_context(request, mixed):
    import onnx
    from transformers import AutoTokenizer
    sys.path.insert(0, request["agentic_src"])
    from agentic_mpq.graph import load_onnx_graph
    import eval_random_mixed_precision as erm
    source, hf, out = Path(request["source_dir"]), Path(request["hf_dir"]), Path(request["context_dir"])
    model_path = source / "model.onnx"
    mapping = _read(source / "node_mapping.json")
    graph = onnx.load(str(model_path), load_external_data=False)
    inits = {i.name: list(i.dims) for i in graph.graph.initializer}
    by_name = {n.name: n for n in graph.graph.node}
    supported, nodes = _nodes(graph, mapping)
    calib = np.load(source / "validation_tokens.npy")
    seq = int(calib.shape[1])
    sites = []
    for n in nodes:
        m = PROJECTION.search(mapping[n["name"]])
        if m is None:
            raise RuntimeError(f"unexpected parameter name {mapping[n['name']]}")
        weight = by_name[n["name"]].input[1]
        d_in, d_out = inits[weight]                       # ONNX MatMul initializer: [in, out], output axis 1
        sites.append({"site_id": f"site:L{int(m.group(1)):02d}:{m.group(3)}", "node": n["name"],
                      "layer": int(m.group(1)), "block": m.group(2), "role": m.group(3),
                      "parameter": mapping[n["name"]], "weight": weight, "onnx_weight_shape": [d_in, d_out],
                      "onnx_channel_axis": 1, "torch_weight_shape": [d_out, d_in], "torch_channel_axis": 0,
                      "elements": d_in * d_out, "macs": float(d_in * d_out * seq),
                      "input_tensor": n["act_tensors"][0], "output_tensor": n["act_tensors"][-1]})
    qhhg = load_onnx_graph(model_path)
    op_blocks = {o.get("name"): o.get("block_ids", []) for o in qhhg["nodes"] if o.get("kind") == "OP"}
    for s in sites:
        s["blocks"] = op_blocks.get(s["node"], [])
    (out / "graph.json").write_text(json.dumps(qhhg, sort_keys=True, allow_nan=False) + "\n")

    tok = AutoTokenizer.from_pretrained(request.get("tokenizer_dir") or hf)
    vocab = int(request.get("vocab_size") or 0)
    tokenize = (lambda t: [i % vocab for i in tok.encode(t, add_special_tokens=False)]) if vocab else \
        (lambda t: tok.encode(t, add_special_tokens=False))
    n_val, n_test = int(request["validation_articles"]), int(request["test_articles"])
    drawn, free, used = _articles(int(request["split_seed"]), n_val + n_test, tokenize, seq, set())
    datasets = {}
    for split, part in (("validation", drawn[:n_val]), ("test", drawn[n_val:])):
        ids = np.asarray([a["ids"] for a in part], np.int64)
        np.save(out / f"{split}_tokens.npy", ids)
        datasets[split] = {"sample_ids": [f"wt103-train:{a['content_sha256'][:16]}:0-{seq}" for a in part],
                           "articles": [{"title": a["title"], "content_sha256": a["content_sha256"],
                                         "article_tokens": a["article_tokens"], "token_range": [0, seq]} for a in part],
                           "tokens_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                           "windows": len(part), "valid_targets_per_window": seq - 1}
    np.save(out / "calibration_tokens.npy", calib)
    datasets["calibration"] = {"sample_ids": [f"wt2-validation:window{i}" for i in range(len(calib))],
                               "source": "WikiText-2 validation, the first windows of the joined text "
                                         f"({source / 'validation_tokens.npy'}), the reference run's calibration",
                               "tokens_sha256": hashlib.sha256(calib.tobytes()).hexdigest(),
                               "windows": len(calib), "valid_targets_per_window": seq - 1}
    # article isolation is recorded where the research rounds' scanner looks (runs/**/*segments*.json)
    registry = mixed / "runs" / "agentic_lm_contexts" / out.name
    registry.mkdir(parents=True, exist_ok=True)
    _write(registry / "segments.json", [{"source": "wikitext-103-train", "split": split, "title": a["title"],
                                         "content_sha256": a["content_sha256"], "context": str(out)}
                                        for split, part in (("validation", drawn[:n_val]), ("test", drawn[n_val:]))
                                        for a in part])

    # baseline activation ranges: the reference run's native ranges of the same calibration windows, by tensor
    info = {n["name"]: n for n in nodes}
    if request.get("reference_dir"):
        by_point = _read(Path(request["reference_dir"]) / "ranges_by_point.json")
        ranges = {}
        for n in mapping:
            for slot, t in (("x", info[n]["act_tensors"][0]), ("y", info[n]["act_tensors"][-1])):
                ranges[t] = by_point[n][slot]
        ranges_source = str(Path(request["reference_dir"]) / "ranges_by_point.json")
    else:
        full = onnx.load(str(model_path))
        ranges = {t: list(r) for t, r in erm.calibrate_ranges(full, nodes, [c for c in calib]).items()}
        ranges_source = "onnxruntime min/max on the calibration windows"
    _write(out / "ranges.json", ranges)
    points = _resource_points(request, nodes, sites)
    hashes = {"model.onnx": _sha(model_path)}
    if (source / "model.onnx.data").exists():
        hashes["model.onnx.data"] = _sha(source / "model.onnx.data")
    hf_hashes = {p.name: _sha(p) for p in sorted(hf.iterdir()) if p.suffix in (".json", ".safetensors", ".txt")}
    return {"model": {"onnx_path": str(model_path), "onnx_hashes": hashes, "hf_dir": str(hf), "hf_hashes": hf_hashes,
                      "tokenizer_dir": str(request.get("tokenizer_dir") or hf),
                      "sequence_length": seq, "vocab_size": vocab or None, "graph_version": qhhg["graph_version"],
                      "source_dir": str(source), "supported_nodes": len(supported)},
            "sites": sites, "datasets": datasets, "ranges_source": ranges_source, "resource_points": points,
            "article_pool": {"free_wt103_train_articles": free, "used_by_earlier_rounds": used},
            "segments_registry": str(registry / "segments.json")}


def _format_bits(fmt):
    """Bits per value of an INT (intN), posit (p<N>e<ES>) or half (f16 / bf16) format."""
    if fmt.startswith("int"):
        return int(fmt[3:])
    if fmt in ("f16", "bf16"):
        return 16
    if fmt.startswith("p") and "e" in fmt:
        return int(fmt[1:fmt.index("e")])
    raise ValueError(f"unknown format {fmt}")


def _resource_points(request, nodes, sites):
    """Hard caps as R x the all-INT8 reference (weight bytes, BOPs = MACs x 64), like the CNN baselines: the 2-D
    chord knee of the reference BC table's frontier over the context's default candidates (mp_auto.auto_select, the
    formal automatic pick), R_min of those candidates, loose = knee + (1 - knee) / 2, aggressive = R_min + (knee -
    R_min) / 2. Without a reference table (tiny models): fixed R values."""
    weights, acts = request["default_weight_formats"], request["default_activation_formats"]
    bits = {f: _format_bits(f) for f in set(weights) | set(acts)}
    ref_bytes = sum(s["elements"] for s in sites)
    ref_bops = sum(64 * s["macs"] for s in sites)
    if request.get("reference_dir"):
        from mp_auto import auto_select
        table = _read(Path(request["reference_dir"]) / "table.json")
        node = {s["node"]: s for s in sites}

        def value(n, w, a):
            b, c = table["B"][n].get(w), table["C"][n].get(a)
            return None if b is None or c is None or not np.isfinite(b + c) else b + c
        elems = {n: node[n]["elements"] for n in node}
        flops = {n: node[n]["macs"] for n in node}
        sel = auto_select([n for n in nodes if n["name"] in node], weights, acts, value, elems, flops,
                          samples=17, refinements=2, time_limit=60)
        knee = float(sel["selected"]["resource"])
        rule = "2-D chord knee of the reference BC frontier (mp_auto.auto_select) over the default candidates"
    else:
        knee, rule = 0.7, "fixed (no reference BC table)"
    r_min = max(min(bits[w] for w in weights) / 8, min(bits[w] for w in weights) * min(bits[a] for a in acts) / 64)
    points = {"knee": knee, "loose": knee + (1 - knee) / 2, "aggressive": r_min + (knee - r_min) / 2}
    return {name: {"R": r, "max_weight_bytes": r * ref_bytes, "max_bops": r * ref_bops} for name, r in points.items()} | {
        "_rule": rule, "_R_min": r_min, "_int8_reference": {"weight_bytes": ref_bytes, "bops": ref_bops}}


# --------------------------------------------------------------------------- #
# diagnosis and BC
# --------------------------------------------------------------------------- #
def op_diagnose(request, mixed):
    from onnx import numpy_helper
    from run_w8_per_channel_check import per_channel_int
    context = request["_context"]
    graph = _graph(request, external=True)
    weights = {i.name: i for i in graph.graph.initializer}
    ranges = _read(_ranges_file(request))
    total_e = sum(s["elements"] for s in context["sites"])
    out = {}
    for site in context["sites"]:
        w = numpy_helper.to_array(weights[site["weight"]]).astype(np.float32).T      # [out, in]: rows are channels
        absmax = np.abs(w).max(1)
        energy = float((w.astype(np.float64) ** 2).sum())
        rel = {f: float(((per_channel_int(w, b) - w).astype(np.float64) ** 2).sum() / energy)
               for f, b in (("int4", 4), ("int6", 6), ("int8", 8))}
        (xl, xh), (yl, yh) = ranges[site["input_tensor"]], ranges[site["output_tensor"]]
        out[site["site_id"]] = {"layer": site["layer"], "role": site["role"], "blocks": site["blocks"],
                                "weight_share": site["elements"] / total_e,
                                "channel_absmax_max_over_median": float(absmax.max() / max(np.median(absmax), 1e-30)),
                                "weight_relative_quant_error": rel, "input_range": [xl, xh], "output_range": [yl, yh]}
    return {"sites": out, "definitions": {
        "weight_relative_quant_error": "||Q_b(W) - W||^2 / ||W||^2, symmetric per-output-channel INT b, nearest",
        "channel_absmax_max_over_median": "outlier output channels: max over channels of max|W_c|, over the median",
        "input_range / output_range": "fixed INT activation ranges of the baseline quantizer (reference calibration)",
        "blocks": "QHHG pattern blocks (e.g. SWIGLU) the projection belongs to"}}


def _spec(request, n):
    """A run_native_bc_pipeline.Spec for the context's model and the first n calibration windows."""
    import onnx
    import run_native_bc_pipeline as nbp
    context = request["_context"]
    graph = _graph(request)
    mapping = {s["node"] for s in context["sites"]}
    supported, nodes = _nodes(graph, mapping)
    calib = _tokens(request, "calibration", n)
    seq = calib.shape[1]
    vocab = int(graph.graph.output[0].type.tensor_type.shape.dim[-1].dim_value)

    def onehot(i):
        t = np.zeros((1, seq, vocab), np.float32)
        t[0, np.arange(seq - 1), calib[i, 1:]] = 1.0
        return t
    names = [n["name"] for n in nodes]
    elems = {s["node"]: s["elements"] for s in context["sites"]}
    flops = {s["node"]: s["elements"] * seq for s in context["sites"]}
    del onnx
    return nbp.Spec("lm", _model_path(request), [], calib, onehot, None, None, (), names, nodes, elems, flops, None,
                    {}, {}, 4, errors_shard_nodes=int(request.get("errors_shard_nodes", 28)), eval_levels=("O3", "O0"))


def fixed_points(sites, ranges):
    """{node: {"x": [lo, hi], "y": [lo, hi]}} of the quantizer's fixed ranges, in ranges_by_point.json's form."""
    return {s["node"]: {"x": list(ranges[s["input_tensor"]]), "y": list(ranges[s["output_tensor"]])} for s in sites}


def inject_ranges(path, points):
    """Rewrite native_tables' ranges_by_point.json (measured on the calibration prefix) so that every site's input
    and output use the quantizer's fixed ranges; other nodes keep the measured ones. Returns the largest relative
    difference between the measured and the fixed site ranges."""
    measured = _read(path)
    worst = 0.0
    merged = dict(measured)
    for node, slots in points.items():
        for slot, (lo, hi) in slots.items():
            m = measured.get(node, {}).get(slot)
            if m is not None:
                worst = max(worst, abs(m[0] - lo) / max(abs(lo), 1e-30), abs(m[1] - hi) / max(abs(hi), 1e-30))
        merged[node] = {**measured.get(node, {}), **slots}
    _write(path, merged)
    return worst


def _native_bc(request, n, weight_formats=None, activation_formats=None):
    """native_tables (B, C, ranges) plus the per-output-channel weight curvature G it forms internally (captured from
    its grads statistics run), cached per calibration prefix: G, B, C depend on the model, the windows and the
    quantizer's fixed ranges only, not on a pool's rounding. native_tables measures the ranges of the prefix it is
    given; before its errors builds read them, the sites' entries are replaced by the quantizer's fixed ranges, so
    that C prices the activation quantizer the candidates are compiled with (a shorter prefix only costs accuracy).
    B and C are cached per format: the first call computes run_native_bc_pipeline.QUANT plus the requested formats
    (weight_formats for B, activation_formats for C), a later call only the requested formats not cached yet (its
    statistics builds then carry just those), merged into the cache. The cached flag is True when nothing ran."""
    import run_native_bc_pipeline as nbp
    ctx = request["_context"]
    key = hashlib.sha256(json.dumps(["fixed-ranges-v1", _model_key(request), ctx["datasets"]["calibration"]["tokens_sha256"],
                                     _sha(_ranges_file(request)), n] + (["symmetric"] if _symmetric(request) else []),
                                    sort_keys=True).encode()).hexdigest()[:16]
    cache = Path(request.get("cache_dir") or request["work_dir"]) / f"bc_native_{key}"
    want_w = set(weight_formats or ()) - {"fp32"}
    want_a = set(activation_formats or ()) - {"fp32"}
    if (cache / "tables.json").exists():
        t = _read(cache / "tables.json")
        z = np.load(cache / "G.npz")
        G = {k: z[k] for k in z.files}
        have_w = set(next(iter(t["B"].values()))) - {"fp32"}
        have_a = set(next(iter(t["C"].values()))) - {"fp32"}
        missing = sorted((want_w - have_w) | (want_a - have_a))
        if not missing:
            return t["B"], t["C"], t["ranges"], t["timing"], G, True
        B2, C2, _, timing2, _ = _native_bc_run(request, n, nbp, missing)
        for node in t["B"]:
            t["B"][node].update({f: v for f, v in B2[node].items() if f != "fp32"})
            t["C"][node].update({f: v for f, v in C2[node].items() if f != "fp32"})
        t["timing"] = {**t["timing"], **{f"added_{k}": v for k, v in timing2.items()},
                       "added_formats": len(missing)}
        _write(cache / "tables.json", t)
        return t["B"], t["C"], t["ranges"], t["timing"], G, False
    formats = sorted(set(nbp.QUANT) | want_w | want_a)
    B, C, ranges, timing, G = _native_bc_run(request, n, nbp, formats)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(cache / "G.npz", **G)
    _write(cache / "tables.json", {"B": B, "C": C, "ranges": ranges, "timing": timing})
    return B, C, ranges, timing, G, False


def _native_bc_run(request, n, nbp, formats):
    """One native_tables run for the given formats (B, C, ranges, timing, G), the sites' ranges fixed."""
    import threading
    ctx = request["_context"]
    fixed = _read(_ranges_file(request))
    erm = nbp.erm
    tools = erm.Tools()
    sys.path.insert(0, str(tools.lib))
    work = Path(request["work_dir"]) / f"bc_{len(list(Path(request['work_dir']).glob('bc*')))}"
    work.mkdir(parents=True)
    captured = {}
    original, original_build = nbp.stats_runs, nbp.stats_build
    points = fixed_points(ctx["sites"], fixed)
    lock = threading.Lock()

    def stats_runs(*args, **kwargs):
        v, info = original(*args, **kwargs)
        if len(args) >= 8 or "onehot_dir" in kwargs:        # the grads run (it alone gets the one-hot seeds)
            captured["lay"], captured["v"] = args[3], v
        return v, info

    def stats_build(*args, **kwargs):
        env = args[4] if len(args) > 4 else kwargs["env"]
        path = env.get("MIXEDP_STATS_RANGES")
        if path:                                        # an errors shard: the fixed ranges, once, before any build
            with lock:
                if "prefix_vs_fixed_max_rel" not in captured:
                    captured["prefix_vs_fixed_max_rel"] = inject_ranges(path, points)
        return original_build(*args, **kwargs)
    nbp.stats_runs, nbp.stats_build = stats_runs, stats_build
    # the errors builds inherit the environment: the pass's symmetric INT activation quantizer (intSymmetricParams)
    symmetric = os.environ.pop("MIXEDP_STATS_SYMMETRIC", None)
    if _symmetric(request):
        os.environ["MIXEDP_STATS_SYMMETRIC"] = "1"
    try:
        spec = _spec(request, n)
        B, C, ranges, timing = nbp.native_tables(spec, tools, work, lambda m: print(m, flush=True), formats=formats)
    finally:
        nbp.stats_runs, nbp.stats_build = original, original_build
        os.environ.pop("MIXEDP_STATS_SYMMETRIC", None)
        if symmetric is not None:
            os.environ["MIXEDP_STATS_SYMMETRIC"] = symmetric
    if "prefix_vs_fixed_max_rel" not in captured:
        raise RuntimeError("the errors statistics never read a ranges file: the fixed ranges were not applied")
    timing["prefix_ranges_vs_fixed_max_rel"] = captured["prefix_vs_fixed_max_rel"]
    lay, v = captured["lay"], captured["v"]
    G = {w["node"]: v[:, w["offset"]:w["offset"] + w["channels"]].sum(0) / w["elements_per_channel"]
         for w in lay["weights"]}
    shutil.rmtree(work)                                # stats builds of a 0.6B model: tens of GB
    clean = lambda row: {f: (float(x) if np.isfinite(x) else None) for f, x in row.items()}     # noqa: E731
    B, C = {n_: clean(r) for n_, r in B.items()}, {n_: clean(r) for n_, r in C.items()}
    timing = {k: x for k, x in timing.items() if isinstance(x, (int, float))}
    ranges = {t: list(r) for t, r in ranges.items()}
    return B, C, ranges, timing, G


def _onnx_weights(request):
    """Every site's ONNX weight in the torch layout [out, in] (float32)."""
    import onnx
    from onnx import numpy_helper
    graph = onnx.load(str(_model_path(request)), load_external_data=True)
    inits = {i.name: i for i in graph.graph.initializer}
    return {s["site_id"]: numpy_helper.to_array(inits[s["weight"]]).astype(np.float32).T
            for s in request["_context"]["sites"]}


def op_bc(request, mixed):
    from run_w8_per_channel_check import per_channel_int
    n = int(request["calibration_samples"])
    B, C, ranges, timing, G, cached = _native_bc(request, n, request.get("weight_formats"),
                                                 request.get("activation_formats"))
    sites = request["_context"]["sites"]
    rounded = load_rounded(request)
    per_tensor = _per_tensor(request)
    check, source = None, "pass"
    if rounded or per_tensor or request.get("check_curvature"):
        W = _onnx_weights(request)
        # G reproduces the pass's B: sum_c G_c ||per_channel_int(W_c) - W_c||^2 at int4 / int8
        rel = []
        for s in sites:
            for f in ("int4", "int8"):
                e = ((per_channel_int(W[s["site_id"]], int(f[3:])).astype(np.float64) - W[s["site_id"]]) ** 2).sum(1)
                rel.append(abs(float((G[s["node"]] * e).sum()) - B[s["node"]][f]) / max(abs(B[s["node"]][f]), 1e-30))
        check = {"max_rel": float(max(rel)), "median_rel": float(np.median(rel)), "entries": len(rel)}
        if per_tensor:                                  # the same curvature, the per-tensor weight error
            source = "numpy (per-tensor INT weights)"
            wanted = set(request.get("weight_formats") or ())
            B = {k: {f: x for f, x in v.items() if f == "fp32" or f in wanted} for k, v in B.items()}
            for s in sites:
                for f in [f for f in B[s["node"]] if f.startswith("int")]:
                    e = ((int_weight(W[s["site_id"]], int(f[3:]), True).astype(np.float64) - W[s["site_id"]]) ** 2).sum(1)
                    B[s["node"]][f] = float((G[s["node"]] * e).sum())
        if rounded:
            source = "numpy (pre-rounded weights" + (", per tensor)" if per_tensor else ")")
            B = {k: dict(v) for k, v in B.items()}
            for s in sites:
                for (site, f) in [k for k in rounded if k[0] == s["site_id"]]:
                    e = ((rounded_weight(rounded, site, f).astype(np.float64) - W[site]) ** 2).sum(1)
                    B[s["node"]][f] = float((G[s["node"]] * e).sum())
    ref_check = None
    if request.get("reference_table"):                 # reproduction of the frozen baseline table
        ref = _read(request["reference_table"])
        rel = {k: [abs(t[n_][f] - ref[k][n_][f]) / max(abs(ref[k][n_][f]), 1e-30)
                   for n_ in t for f in t[n_] if t[n_][f] is not None and np.isfinite(ref[k][n_][f])]
               for k, t in (("B", B), ("C", C))}
        ref_check = {k: {"median_rel": float(np.median(v)), "max_rel": float(np.max(v)), "entries": len(v)}
                     for k, v in rel.items()}
    base = _read(_ranges_file(request))
    measured = {t: r for t, r in ranges.items() if t in base}
    range_rel = max((abs(measured[t][i] - base[t][i]) / max(abs(base[t][i]), 1e-30) for t in measured for i in (0, 1)),
                    default=None)
    return {"B": B, "C": C, "timing": timing, "native_statistics_cached": cached, "reference_check": ref_check,
            "activation_ranges": "the quantizer's fixed ranges (injected into the errors statistics)"
                                 + (", symmetric INT quantizer" if _symmetric(request) else ""),
            "ranges_vs_context_max_rel": range_rel, "weight_error_source": source, "curvature_check": check}


# --------------------------------------------------------------------------- #
# compile and evaluate
# --------------------------------------------------------------------------- #
def _import(tools, erm, model_path, folder):
    target = folder / f"{erm.SYMBOL_POSTFIX}.mlirbc"
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        erm.run([tools.onnx_mlir, "--EmitONNXBasic", "-o", folder / erm.SYMBOL_POSTFIX,
                 "--mlir-elide-resource-strings-if-larger=1000000000", "--mlir-elide-elementsattrs-if-larger=1000000000",
                 model_path])
        erm.run([tools.opt, folder / f"{erm.SYMBOL_POSTFIX}.onnx.mlir", "--emit-bytecode", "-o", target], timeout=1800)
        (folder / f"{erm.SYMBOL_POSTFIX}.onnx.mlir").unlink()
    return target


def _imported(request, tools, erm):
    """The model imported to MLIR bytecode once per run (cache_dir), keyed by the ONNX hash."""
    return _import(tools, erm, _model_path(request),
                   Path(request.get("cache_dir") or request["work_dir"]) / f"import_{_model_key(request)}")


def _rounded_import(request, tools, erm, formats, work):
    """The model with this candidate's pre-rounded weights in its initializers, imported (not cached: one per
    candidate); None when no site of the candidate uses a rounded format. Also the largest change the pass's nearest
    per-channel re-quantization makes to them, in quantization steps (0 when the pre-rounding survives)."""
    rounded = load_rounded(request)
    if not rounded:
        return None, None
    by_node = {s["node"]: s for s in request["_context"]["sites"]}
    use = {n: (by_node[n]["site_id"], f) for n, f in formats.items() if (by_node[n]["site_id"], f) in rounded}
    if not use:
        return None, None
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(_model_path(request)), load_external_data=True)
    inits = {i.name: i for i in m.graph.initializer}
    steps = 0.0
    for n, (site, f) in use.items():
        w = rounded_weight(rounded, site, f)                       # [out, in]
        again = int_weight(w, int(f[3:]), _per_tensor(request))
        steps = max(steps, float((np.abs(again - w) / rounded[(site, f)][1][:, None]).max()))
        name = by_node[n]["weight"]
        inits[name].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(w.T), name))
    folder = work / "rounded_model"
    folder.mkdir()
    onnx.save(m, str(folder / "model.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
              location="model.onnx.data")
    del m
    base = _import(tools, erm, folder / "model.onnx", work / "rounded_import")
    for p in folder.iterdir():
        p.unlink()
    folder.rmdir()
    return base, {"rounded_sites": len(use), "prerounded_requant_max_steps": steps}


def op_compile(request, mixed):
    import run_native_bc_pipeline as nbp
    erm = nbp.erm
    tools = erm.Tools()
    sys.path.insert(0, str(tools.lib))
    work = Path(request["work_dir"])
    graph = _graph(request)
    mapping = {s["node"] for s in request["_context"]["sites"]}
    supported, nodes = _nodes(graph, mapping)
    formats, acts = request["weight_formats"], request["activation_formats"]
    if set(formats) != mapping or set(acts) != mapping:
        raise ValueError("weight_formats and activation_formats must cover every site node")
    t0 = time.perf_counter()
    base, prerounded = _rounded_import(request, tools, erm, formats, work)
    base = base or _imported(request, tools, erm)
    cfg = {n["name"]: ({"w": formats[n["name"]], "a": acts[n["name"]]} if n["name"] in mapping
                       else {"w": None, "a": "fp32"}) for n in supported}
    ranges = {t: tuple(r) for t, r in _read(_ranges_file(request)).items()}
    env = erm.node_formats_env(cfg, supported, ranges, symmetric=_symmetric(request))
    (work / "node_formats_env.txt").write_text(env + "\n")
    os.environ["MIXEDP_WEIGHT_PER_CHANNEL"] = "0" if _per_tensor(request) else "1"
    posit_obj = None
    if any(a.startswith("p") for a in acts.values()):
        cache = Path(request.get("cache_dir") or work)
        cache.mkdir(parents=True, exist_ok=True)
        # activations wider than a rounding table call the posit runtime: built with their formats
        posit_obj = erm.build_posit_runtime(tools, cache, erm.posit_runtime_formats(acts.values()))
    lib = work / "lib"
    lib.mkdir()
    so, info = erm.build_so(tools, lib, "candidate", base, env, posit_obj, opt="O0", krnl_opt="O3",
                            constants_to_file=True, bytecode=True)
    compile_s = time.perf_counter() - t0
    for p in lib.iterdir():
        if p.suffix in (".mlir", ".mlirbc", ".ll", ".bc"):
            p.unlink()
    if prerounded:
        shutil.rmtree(work / "rounded_import")
    smoke = _evaluate_windows(tools, so, _tokens(request, "calibration", 1), work / "smoke", 1, 1200)
    finite = bool(np.isfinite(smoke["ce"]).all())
    survives = prerounded is None or prerounded["prerounded_requant_max_steps"] < 1e-3    # pass keeps the rounding
    return {"verified": bool(finite and not info["warnings"] and survives), "library": str(so.resolve()),
            "artifact_sha256": artifact_digest(so), "model_key": _model_key(request),
            "library_bytes": so.stat().st_size,
            "constants_bytes": sum(p.stat().st_size for p in lib.glob("*.constants.bin")),
            "compile_seconds": compile_s, "steps_s": info["steps"], "pass_warnings": info["warnings"],
            "smoke": {"windows": 1, "finite_nll": finite, "nll": float(smoke["ce"].sum() / smoke["count"].sum())},
            "node_formats_env_sha256": hashlib.sha256(env.encode()).hexdigest(),
            "weight_per_channel": not _per_tensor(request),
            "prerounded": prerounded,
            "artifact_note": "FP32 + QDQ library with FP32 constants; not a packed low-bit model"}


def _evaluate_windows(tools, so, tokens, work, chunks, timeout):
    """Per-window summed next-token CE, target count and top-1 hits; each chunk in its own process (one .so per
    process: constants-to-file builds map their constants once per process)."""
    work.mkdir(parents=True, exist_ok=True)
    parts = [p for p in np.array_split(np.arange(len(tokens)), chunks) if len(p)]
    procs = []
    for k, idx in enumerate(parts):
        np.save(work / f"tokens_{k}.npy", tokens[idx])
        cmd = [sys.executable, __file__, "--_eval-child", str(so), str(tools.lib), str(work / f"tokens_{k}.npy"),
               str(work / f"out_{k}.npz")]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(work / f"child_{k}.log", "w")))
    for p in procs:
        if p.wait(timeout=timeout) != 0:
            raise RuntimeError(f"evaluation child failed (see {work})")
    parts = [np.load(work / f"out_{k}.npz") for k in range(len(parts))]
    out = {key: np.concatenate([p[key] for p in parts]) for key in ("ce", "count", "top1")}
    for f in work.glob("tokens_*.npy"):
        f.unlink()
    return out


def _eval_child(so, lib, tokens_path, out_path):
    sys.path.insert(0, lib)
    from PyRuntime import OMExecutionSession
    tokens = np.load(tokens_path)
    sess = OMExecutionSession(so, "model")
    ce, count, top1 = [], [], []
    for ids in tokens:
        z = np.asarray(sess.run([np.ascontiguousarray(ids[None])])[0][0][:-1], np.float64)   # [L-1, vocab]
        target = ids[1:]
        m = z.max(-1, keepdims=True)
        lse = np.log(np.exp(z - m).sum(-1)) + m[:, 0]
        ce.append(float((lse - z[np.arange(len(target)), target]).sum()))
        count.append(len(target))
        top1.append(int((z.argmax(-1) == target).sum()))
        del z
    np.savez(out_path, ce=np.array(ce), count=np.array(count), top1=np.array(top1))


def artifact_digest(so):
    """The compiled artifact: every file of the library's folder (the .so and the constants file it maps)."""
    folder = Path(so).parent
    lines = [f"{p.name}:{_sha(p)}" for p in sorted(folder.iterdir()) if p.is_file()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def op_evaluate(request, mixed):
    import eval_random_mixed_precision as erm
    tools = erm.Tools()
    if request.get("artifact_sha256") and artifact_digest(request["library"]) != request["artifact_sha256"]:
        raise RuntimeError("the compiled library or its constants changed after the compile was verified")
    split = request["split"]
    if split not in ("validation", "test", "calibration"):
        raise ValueError("split must be validation or test")
    tokens = _tokens(request, split, request.get("windows"))
    work = Path(request["work_dir"])
    t0 = time.perf_counter()
    r = _evaluate_windows(tools, Path(request["library"]), tokens, work / "windows", int(request["chunks"]),
                          int(request["timeout_seconds"]))
    nll_w = r["ce"] / r["count"]
    if not np.isfinite(nll_w).all():
        raise RuntimeError("non-finite NLL")
    nll = float(r["ce"].sum() / r["count"].sum())               # total CE / valid targets, not a mean of window PPLs
    np.savez_compressed(work / "per_window.npz", ce=r["ce"], count=r["count"], top1=r["top1"])
    return {"split": split, "n": int(len(tokens)), "targets": int(r["count"].sum()),
            "metrics": {"nll": nll, "ppl": float(np.exp(nll)), "top1": float(r["top1"].sum() / r["count"].sum())},
            "standard_errors": {"nll": float(nll_w.std(ddof=1) / np.sqrt(len(nll_w))) if len(nll_w) > 1 else None},
            "seconds": time.perf_counter() - t0, "per_window": str(work / "per_window.npz")}


def op_evaluator_check(request, mixed):
    """The streamed evaluator on an FP32 native build vs the HF PyTorch checkpoint on the same windows (same constant
    causal mask as the export): per-window summed CE, target counts and top-1, by split. Checks the evaluator and the
    ONNX export together; the FP32 numbers are a reference for reports, never shown to the agents."""
    import torch
    from transformers import AutoModelForCausalLM
    import run_native_bc_pipeline as nbp
    erm = nbp.erm
    tools = erm.Tools()
    sys.path.insert(0, str(tools.lib))
    work = Path(request["work_dir"])
    context = request["_context"]
    t0 = time.perf_counter()
    base = _imported(request, tools, erm)
    lib = work / "fp32"
    lib.mkdir()
    so, info = erm.build_so(tools, lib, "fp32", base, None, None, opt="O0", krnl_opt="O3", constants_to_file=True,
                            bytecode=True)
    build_s = time.perf_counter() - t0
    torch.set_num_threads(int(request.get("torch_threads", 8)))
    model = AutoModelForCausalLM.from_pretrained(context["model"]["hf_dir"], torch_dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    seq = int(context["model"]["sequence_length"])
    mask = torch.full((seq, seq), torch.finfo(torch.float32).min).triu(1)[None, None]
    out = {}
    for split in request["splits"]:
        tokens = _tokens(request, split, request.get("windows"))
        native = _evaluate_windows(tools, so, tokens, work / f"windows_{split}", int(request["chunks"]),
                                   int(request["timeout_seconds"]))
        ce, top1 = [], []
        with torch.no_grad():
            for ids in tokens:
                z = model(input_ids=torch.from_numpy(ids[None]), attention_mask=mask, use_cache=False).logits
                z = z[0, :-1].double().numpy()
                target = ids[1:]
                m = z.max(-1, keepdims=True)
                lse = np.log(np.exp(z - m).sum(-1)) + m[:, 0]
                ce.append(float((lse - z[np.arange(len(target)), target]).sum()))
                top1.append(int((z.argmax(-1) == target).sum()))
        ce, count = np.array(ce), np.full(len(tokens), seq - 1)
        per_native, per_torch = native["ce"] / native["count"], ce / count
        out[split] = {"windows": int(len(tokens)), "targets_native": int(native["count"].sum()),
                      "targets_expected": int(count.sum()),
                      "nll_native": float(native["ce"].sum() / native["count"].sum()),
                      "nll_torch": float(ce.sum() / count.sum()),
                      "max_abs_window_nll_diff": float(np.abs(per_native - per_torch).max()),
                      "top1_native": float(native["top1"].sum() / native["count"].sum()),
                      "top1_torch": float(sum(top1) / count.sum())}
        out[split]["ppl_native"], out[split]["ppl_torch"] = (float(np.exp(out[split]["nll_native"])),
                                                             float(np.exp(out[split]["nll_torch"])))
    shutil.rmtree(lib)                                    # FP32 constants: GBs for a 0.6B model
    return {"splits": out, "fp32_build_seconds": build_s, "pass_warnings": info["warnings"],
            "definition": "nll = total next-token CE / valid targets; windows of sequence_length tokens, "
                          "sequence_length - 1 targets each, constant causal mask, no padding"}


# --------------------------------------------------------------------------- #
# PyTorch replay (GPU interpreter): SQNR
# --------------------------------------------------------------------------- #
class DeviceQuant:
    """qwen3_swiglu_common.Quantizers (the pass's arithmetic) on one device: posit tables moved there, weights
    per output channel as run_olmoe_multipoint.DevQuant (bitwise equal to the CPU per_channel_int), INT activations
    by int_act_qdq (scale / zero-point as device tensors: true division, as the pass's Div)."""

    def __init__(self, work, device, formats):
        import copy
        from qwen3_swiglu_common import Quantizers
        posit = tuple(f for f in formats if f.startswith("p"))
        self.cpu = Quantizers(work, formats=posit) if posit else None      # posit tables only when needed
        self.posit = {}
        for f in posit:
            lut = copy.copy(self.cpu.posit[f])
            lut.t_values, lut.t_bounds = lut.t_values.to(device), lut.t_bounds.to(device)
            self.posit[f] = lut

    def weight(self, w, fmt, per_tensor=False):
        import torch
        if fmt == "fp32":
            return w
        if fmt.startswith("int"):
            b = int(fmt[3:])
            qmax, qmin = (1 << (b - 1)) - 1, -(1 << (b - 1))
            m = w.abs().amax() if per_tensor else w.abs().amax(-1, keepdim=True)
            s = torch.where(m > 0, m / torch.tensor(qmax, dtype=torch.float32, device=w.device), torch.ones_like(m))
            t = (w / s).double()
            q = torch.clamp(torch.sign(t) * torch.floor(t.abs() + 0.5), qmin, qmax)
            return q.float() * s
        if fmt == "f16":
            return w.half().float()
        if fmt == "bf16":
            return w.bfloat16().float()
        return self.posit[fmt](w)

    def act(self, x, fmt, rng, symmetric=False):
        from qwen3_swiglu_common import int_act_qdq
        import eval_random_mixed_precision as erm
        if fmt == "fp32":
            return x
        if fmt.startswith("int"):
            bits = int(fmt[3:])
            qparams = erm.int_qparams_symmetric if symmetric else erm.int_qparams
            scale, zp = qparams(float(rng[0]), float(rng[1]), bits)
            return int_act_qdq(x, scale, zp, bits)
        if fmt == "f16":
            return x.half().to(x.dtype)
        if fmt == "bf16":
            return x.bfloat16().to(x.dtype)
        return self.posit[fmt](x)


def _torch_model(context, device, version=None):
    """The HF checkpoint in the exported form (eval, eager attention, constant causal mask: qwen3_prepare.CausalLM)."""
    import torch
    from transformers import AutoModelForCausalLM

    class CausalLM(torch.nn.Module):
        """qwen3_prepare.CausalLM (that module imports onnxruntime / pyarrow at the top): input_ids -> logits with
        the constant causal mask the export used."""

        def __init__(self, model, seq):
            super().__init__()
            self.model = model
            mask = torch.full((seq, seq), torch.finfo(torch.float32).min).triu(1)
            self.register_buffer("mask", mask[None, None], persistent=False)

        def forward(self, input_ids):
            return self.model(input_ids=input_ids, attention_mask=self.mask, use_cache=False).logits
    m = AutoModelForCausalLM.from_pretrained(context["model"]["hf_dir"], dtype=torch.float32,
                                             attn_implementation="eager").eval()
    m.config.use_cache = False
    if version and version.get("scales"):
        apply_scales(m, load_scales(version["scales"]), context)          # the transformed model's weights
    wrapper = CausalLM(m, int(context["model"]["sequence_length"])).eval().to(device)
    for q in wrapper.parameters():
        q.requires_grad_(False)
    return m, wrapper


class LayerReplay:
    """Logits from the input of decoder layer l on: the layer's call arguments (mask, rotary embeddings, ...) are
    captured once from a full forward, so the replay calls exactly what the full model calls."""

    def __init__(self, model, wrapper):
        self.model, self.wrapper = model, wrapper
        self.layers = model.model.layers
        self.kwargs = None

    def hidden_before(self, ids, l):
        import torch
        box = {}

        def grab(mod, args, kwargs):
            box["h"], box["kw"] = args[0] if args else kwargs["hidden_states"], {k: v for k, v in kwargs.items()
                                                                                  if k != "hidden_states"}
            raise _Stop()
        h = self.layers[l].register_forward_pre_hook(grab, with_kwargs=True)
        try:
            with torch.no_grad():
                self.wrapper(ids)
        except _Stop:
            pass
        finally:
            h.remove()
        self.kwargs = box["kw"]
        return box["h"]

    def forward_from(self, h, l):
        for layer in self.layers[l:]:
            out = layer(h, **self.kwargs)
            h = out[0] if isinstance(out, tuple) else out
        return self.model.lm_head(self.model.model.norm(h))


class _Stop(Exception):
    pass


def op_sqnr(request, mixed):
    """SQNR criterion (sqnr_tables.py's definition) by PyTorch replay: for every site and candidate (w, a), the site
    alone quantized (weight, and its input / output activations at the baseline ranges), every other site FP32,
    N = sum over the calibration windows of ||logits - logits_FP32||^2 over all positions and the vocabulary."""
    import torch
    context = request["_context"]
    device = request.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device != "cpu":                                   # full FP32 matmuls (no TF32), as the research rounds
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(8)
    specs = request["candidate_specs"]                          # candidate id -> [w, a]
    formats = sorted({f for w, a in specs.values() for f in (w, a)})
    work = Path(request.get("cache_dir") or request["work_dir"]) / "posit_oracle"
    work.mkdir(parents=True, exist_ok=True)
    dq = DeviceQuant(work, device, formats)
    rounded = load_rounded(request)
    model, wrapper = _torch_model(context, device, _version(request))
    rep = LayerReplay(model, wrapper)
    ranges = _read(_ranges_file(request))
    symmetric = _symmetric(request)
    toks = torch.from_numpy(_tokens(request, "calibration", int(request["calibration_samples"]))).to(device)
    mods = dict(model.named_modules())
    t0 = time.perf_counter()
    with torch.no_grad():
        ref = wrapper(toks)
        h0 = rep.hidden_before(toks, 0)
        replay_check = float((rep.forward_from(h0, 0) - ref).abs().max())
        costs, nonfinite = {}, 0
        only = set(request.get("sites") or [s["site_id"] for s in context["sites"]])   # a subset: numerical checks
        sites = sorted((s for s in context["sites"] if s["site_id"] in only), key=lambda s: (s["layer"], s["site_id"]))
        for layer in sorted({s["layer"] for s in sites}):
            h = rep.hidden_before(toks, layer)
            for site in [s for s in sites if s["layer"] == layer]:
                mod = mods[site["parameter"].removesuffix(".weight")]
                w0 = mod.weight.data
                row = {}
                for cid, (w, a) in specs.items():
                    hooks = []
                    if w != "fp32":
                        mod.weight.data = (torch.from_numpy(rounded_weight(rounded, site["site_id"], w)).to(device)
                                           if rounded and (site["site_id"], w) in rounded
                                           else dq.weight(w0, w, _per_tensor(request)))
                    if a != "fp32":
                        rx, ry = ranges[site["input_tensor"]], ranges[site["output_tensor"]]
                        hooks.append(mod.register_forward_pre_hook(
                            lambda m, i, a=a, r=rx: (dq.act(i[0], a, r, symmetric),)))
                        hooks.append(mod.register_forward_hook(lambda m, i, o, a=a, r=ry: dq.act(o, a, r, symmetric)))
                    try:
                        z = rep.forward_from(h, layer)
                        n = float(((z - ref).double() ** 2).sum())
                    finally:
                        for hk in hooks:
                            hk.remove()
                        mod.weight.data = w0
                    if not math.isfinite(n):
                        nonfinite += 1
                    row[cid] = n if math.isfinite(n) else None
                costs[site["site_id"]] = row
            print(f"layer {layer} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return {"costs": costs, "nonfinite": nonfinite, "replay_check_max_abs_logit": replay_check, "device": device,
            "seconds": time.perf_counter() - t0, "torch": torch.__version__}


def _gpu(request):
    import torch
    device = request.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device != "cpu":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(8)
    return device


def hutchinson_traces(wrapper, params, toks, probes, chunk, seed, exact_index=None, per_probe=None):
    """Hutchinson estimate of Tr(H_k) for every parameter block k of the mean next-token CE over the windows (summed
    over window chunks: each chunk's Hessian with its own Rademacher probes; one HVP per probe covers every block).
    exact_index (checks only): (block, n) -> the exact diagonal sum of the first n entries of that block."""
    import torch
    import torch.nn.functional as F
    gen = torch.Generator(device=toks.device).manual_seed(int(seed))
    total = toks.shape[0] * (toks.shape[1] - 1)
    traces = torch.zeros(len(params), dtype=torch.float64, device=toks.device)
    exact = 0.0
    for a in range(0, len(toks), chunk):
        x = toks[a:a + chunk]
        z = wrapper(x)
        loss = F.cross_entropy(z[:, :-1].reshape(-1, z.shape[-1]), x[:, 1:].reshape(-1), reduction="sum") / total
        grads = torch.autograd.grad(loss, params, create_graph=True)
        for _ in range(probes):
            vs = [torch.randint(0, 2, p.shape, generator=gen, device=p.device, dtype=p.dtype) * 2 - 1 for p in params]
            hv = torch.autograd.grad(grads, params, grad_outputs=vs, retain_graph=True)
            est = torch.stack([(h.double() * v.double()).sum() for h, v in zip(hv, vs)])
            traces += est
            if per_probe is not None:
                per_probe.append(est.cpu().numpy())
        if exact_index is not None:
            k, n = exact_index
            g = grads[k].reshape(-1)
            for i in range(n):
                exact += float(torch.autograd.grad(g[i], params[k], retain_graph=True)[0].reshape(-1)[i])
        del grads, z, loss
    return (traces / probes).cpu().numpy(), exact


def op_hawq(request, mixed):
    """HAWQ-style weight cost (the CNN tool's definition): Tr(H_W) / #params x ||Q_w(W) - W||^2 per projection and
    INT weight format, H the Hessian of the mean next-token CE on the calibration windows w.r.t. that weight (the
    Hutchinson trace, request['probes'] Rademacher probes); activations are not priced."""
    import torch
    context = request["_context"]
    device = _gpu(request)
    model, wrapper = _torch_model(context, device, _version(request))
    sites = context["sites"]
    mods = dict(model.named_modules())
    params = [mods[s["parameter"].removesuffix(".weight")].weight for s in sites]
    for q in params:
        q.requires_grad_(True)
    toks = torch.from_numpy(_tokens(request, "calibration", int(request["calibration_samples"]))).to(device)
    t0 = time.perf_counter()
    # layer groups: only one group's weights carry gradients at a time (the gradient, probe and HVP of all 196
    # weights at once do not fit a 12 GB GPU); every group sees the same windows, its own probes
    layers = sorted({s["layer"] for s in sites})
    n_groups = int(request.get("groups", 4))
    traces = np.zeros(len(sites))
    for g in range(n_groups):
        members = set(layers[g::n_groups])
        idx = [k for k, s in enumerate(sites) if s["layer"] in members]
        for k, q in enumerate(params):
            q.requires_grad_(k in idx)
        tr, _ = hutchinson_traces(wrapper, [params[k] for k in idx], toks, int(request["probes"]),
                                  int(request.get("chunk", 1)), int(request.get("seed", 0)) * 1000 + g)
        traces[idx] = tr
        torch.cuda.empty_cache() if device != "cpu" else None
        print(f"group {g + 1}/{n_groups} ({time.perf_counter() - t0:.0f}s)", flush=True)
    dq = DeviceQuant(None, device, ())
    rounded = load_rounded(request)
    costs = {}
    with torch.no_grad():
        for k, s in enumerate(sites):
            W = params[k].detach()
            costs[s["site_id"]] = {}
            for f in request["formats"]:
                Q = (torch.from_numpy(rounded_weight(rounded, s["site_id"], f)).to(device)
                     if rounded and (s["site_id"], f) in rounded else dq.weight(W, f, _per_tensor(request)))
                costs[s["site_id"]][f] = float(traces[k] / W.numel() * ((Q - W).double() ** 2).sum())
    return {"costs": costs, "traces": {s["site_id"]: float(t) for s, t in zip(sites, traces)},
            "negative_traces": int((traces < 0).sum()), "seconds": time.perf_counter() - t0, "device": device}


def op_hawq_check(request, mixed):
    """Check of the HVP / Hutchinson code on a small model: the exact diagonal sum of the first n entries of one
    block (n HVPs with unit vectors) against the probe estimate of the same quantity, and two seeds' traces."""
    import torch
    context = request["_context"]
    device = _gpu(request)
    model, wrapper = _torch_model(context, device, _version(request))
    sites = context["sites"]
    mods = dict(model.named_modules())
    params = [mods[s["parameter"].removesuffix(".weight")].weight for s in sites]
    for q in params:
        q.requires_grad_(True)
    toks = torch.from_numpy(_tokens(request, "calibration", int(request["calibration_samples"]))).to(device)
    k = int(request.get("block", 0))
    full = params[k].numel()
    n = len(toks)                                      # one chunk: the per-probe estimates are i.i.d. samples
    samples = []
    a, exact = hutchinson_traces(wrapper, params, toks, int(request["probes"]), n, 0, exact_index=(k, full),
                                 per_probe=samples)
    b, _ = hutchinson_traces(wrapper, params, toks, int(request["probes"]), n, 1)
    from scipy.stats import spearmanr
    x = np.array(samples)[:, k]
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    return {"block": sites[k]["site_id"], "elements": full, "exact_trace": exact, "hutchinson_seed0": float(a[k]),
            "standard_error": se, "z": float((a[k] - exact) / se), "hutchinson_seed1": float(b[k]),
            "seeds_spearman_all_blocks": float(spearmanr(a, b).statistic), "probes": int(request["probes"])}


# --------------------------------------------------------------------------- #
# AdaRound (GPU interpreter) and pre-rounded weights
# --------------------------------------------------------------------------- #
ADAROUND_DEFAULTS = {"iterations": 1000, "batch": 256, "lr": 1e-3, "reg_weight": 0.01, "beta": (20.0, 2.0),
                     "warmup": 0.2, "zeta": 1.1, "gamma": -0.1, "max_bits": 6}


def load_rounded(request):
    """{(site_id, format): (codes int8 [out, in], scale float32 [out])} of a pool's pre-rounded weights, or None."""
    if not request.get("rounded_weights"):
        return None
    path = Path(request["rounded_weights"])
    if _sha(path) != request["rounded_weights_sha256"]:
        raise RuntimeError("the rounded weights changed after the pool was registered")
    z = np.load(path)
    out = {}
    for k in z.files:
        site, fmt, part = k.rsplit("|", 2)
        out.setdefault((site, fmt), {})[part] = z[k]
    return {key: (v["codes"], v["scale"]) for key, v in out.items()}


def rounded_weight(rounded, site_id, fmt):
    """The pre-rounded weight [out, in] (torch layout) in float32, exactly as the optimizer's codes x scale."""
    codes, scale = rounded[(site_id, fmt)]
    return codes.astype(np.float32) * scale[:, None]


# --------------------------------------------------------------------------- #
# activation range methods (mpq_worker._range for any INT width, on PyTorch taps of the projections)
# --------------------------------------------------------------------------- #
RANGE_BINS = 2048


def _fake_quant(c, lo, hi, bits, symmetric):
    """The pass's INT activation QDQ of the values c with the range [lo, hi] (numpy, for the range searches)."""
    import eval_random_mixed_precision as erm
    scale, zp = (erm.int_qparams_symmetric if symmetric else erm.int_qparams)(lo, hi, bits)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return (np.clip(np.round(c / scale) + zp, qmin, qmax) - zp) * scale


def lm_range(method, symmetric, stats, percentile, bits):
    """[lo, hi] of one tensor from its min / max and value / |value| histograms. symmetric: [-T, T] with T on |x|
    (int_qparams_symmetric); affine: [lo, hi] (int_qparams). MSE and KL fit the range to `bits`-bit codes."""
    from mpq_worker import _kl_threshold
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
            t = float(grid[np.argmin([(h_abs * (c_abs - _fake_quant(c_abs, -g, g, bits, True)) ** 2).sum()
                                      for g in grid])])
        else:
            t = _kl_threshold(h_abs, e_abs, levels=1 << (bits - 1))
        t = max(t, 1e-12)
        return [-t, t]
    if method == "MINMAX":
        return [lo, hi]
    if method == "PERCENTILE":
        cum = np.cumsum(h_val) / max(h_val.sum(), 1)
        return [float(e_val[np.searchsorted(cum, 1 - percentile / 100)]),
                float(e_val[min(np.searchsorted(cum, percentile / 100) + 1, len(e_val) - 1)])]
    if method == "MSE":
        grid = np.linspace(0.1, 1.0, 91)
        errors = [(h_val * (c_val - _fake_quant(c_val, a * lo, a * hi, bits, False)) ** 2).sum() for a in grid]
        a = float(grid[int(np.argmin(errors))])
        return [a * lo, a * hi]
    t = _kl_threshold(h_abs, e_abs, levels=(1 << bits) if lo >= 0 else (1 << (bits - 1)))
    return [max(lo, -t), min(hi, t)]


def op_calibrate_ranges(request, mixed):
    """Activation ranges of a pool: every projection input / output tensor in request["plan"] ({tensor: [method,
    percentile]}) from its PyTorch values over the first calibration_samples calibration windows (min / max, then
    value and |value| histograms of RANGE_BINS bins), by lm_range at request["bits"]; every other tensor keeps the
    current ranges (the model version's or the context's). Writes {tensor: [lo, hi]} for every tensor."""
    import torch
    context = request["_context"]
    device = _gpu(request)
    t0 = time.perf_counter()
    base = _read(_ranges_file(request))
    plan = request["plan"]
    symmetric, bits = _symmetric(request), int(request["bits"])
    model, wrapper = _torch_model(context, device, _version(request))
    toks = torch.from_numpy(_tokens(request, "calibration", int(request["calibration_samples"]))).to(device)
    mods = dict(model.named_modules())
    stats = {t: {"lo": math.inf, "hi": -math.inf} for t in plan}

    def run(tap):
        hooks, seen = [], set()
        for site in context["sites"]:
            mod = mods[site["parameter"].removesuffix(".weight")]
            for t, out in ((site["input_tensor"], False), (site["output_tensor"], True)):
                if t in plan and t not in seen:          # q/k/v and gate/up read one tensor: tapped once
                    seen.add(t)
                    hooks.append(mod.register_forward_hook(lambda m, i, o, t=t: tap(t, o)) if out else
                                 mod.register_forward_pre_hook(lambda m, i, t=t: tap(t, i[0])))
        try:
            with torch.no_grad():
                for k in range(len(toks)):
                    wrapper(toks[k:k + 1])
        finally:
            for h in hooks:
                h.remove()

    def extremes(t, x):
        s = stats[t]
        s["lo"], s["hi"] = min(s["lo"], float(x.min())), max(s["hi"], float(x.max()))
    run(extremes)
    for s in stats.values():
        s["absmax"] = max(abs(s["lo"]), abs(s["hi"]))
        s["e_abs"] = np.linspace(0, max(s["absmax"], 1e-12), RANGE_BINS + 1)
        s["e_val"] = np.linspace(s["lo"], max(s["hi"], s["lo"] + 1e-12), RANGE_BINS + 1)
        s["h_abs"], s["h_val"] = np.zeros(RANGE_BINS), np.zeros(RANGE_BINS)

    def histograms(t, x):
        s, v = stats[t], x.detach().float().reshape(-1)
        s["h_abs"] += torch.histc(v.abs(), RANGE_BINS, 0.0, float(s["e_abs"][-1])).double().cpu().numpy()
        s["h_val"] += torch.histc(v, RANGE_BINS, float(s["e_val"][0]), float(s["e_val"][-1])).double().cpu().numpy()
    run(histograms)
    ranges, clipped, width, vs_base = {}, {}, {}, []
    for t, r in base.items():
        ranges[t] = list(r)
    for t, (method, percentile) in plan.items():
        s = stats[t]
        lo, hi = lm_range(method, symmetric, s, float(percentile or 99.99), bits)
        ranges[t] = [float(lo), float(hi)]
        c_val = (s["e_val"][:-1] + s["e_val"][1:]) / 2
        clipped[t] = float(s["h_val"][(c_val < min(lo, 0)) | (c_val > max(hi, 0))].sum() / max(s["h_val"].sum(), 1))
        width[t] = (max(hi, 0) - min(lo, 0)) / max(s["hi"] - min(s["lo"], 0), 1e-12)
        if t in base:                                   # this tap's min / max against the ranges it replaces
            b = base[t]
            vs_base.append(max(abs(s["lo"] - b[0]), abs(s["hi"] - b[1])) / max(b[1] - b[0], 1e-12))
    work = Path(request["work_dir"])
    _write(work / "ranges.json", ranges)
    methods = {}
    for method, _ in plan.values():
        methods[method] = methods.get(method, 0) + 1
    return {"ranges": str(work / "ranges.json"), "ranges_sha256": _sha(work / "ranges.json"),
            "tensors": len(ranges), "calibrated": len(plan), "methods": methods, "bits": bits,
            "symmetric": symmetric, "calibration_samples": int(request["calibration_samples"]),
            "clipped_fraction": {"max": max(clipped.values(), default=0.0),
                                 "mean": float(np.mean(list(clipped.values()))) if clipped else 0.0},
            "range_width_vs_minmax_median": float(np.median(list(width.values()))) if width else None,
            "minmax_vs_current_max_rel_width": max(vs_base, default=None), "device": device,
            "seconds": time.perf_counter() - t0}


MAGNITUDE_SAMPLE = 8192         # |x| values kept per window and tensor for the magnitude quantiles


def op_activation_profile(request, mixed):
    """Per projection: statistics of its input and output activations on the first calibration_samples calibration
    windows (PyTorch FP32 model, the model version's for OS+): per-channel (last axis) max |x| spread, zero fraction
    and the magnitudes of the nonzero values (mpq_worker.magnitude_stats, on a seeded sample of MAGNITUDE_SAMPLE
    values per window). A tensor read by several projections (q/k/v, gate/up) is tapped once."""
    import torch
    from mpq_worker import magnitude_stats
    context = request["_context"]
    device = _gpu(request)
    t0 = time.perf_counter()
    model, wrapper = _torch_model(context, device, _version(request))
    toks = torch.from_numpy(_tokens(request, "calibration", int(request["calibration_samples"]))).to(device)
    mods = dict(model.named_modules())
    gen = torch.Generator(device=device).manual_seed(0)
    acc, hooks, seen = {}, [], set()

    def tap(t, x):
        a = x.detach().float().abs()
        ch = a.reshape(-1, a.shape[-1]).amax(0)
        s = acc.setdefault(t, {"channel_max": torch.zeros_like(ch), "zeros": 0, "count": 0, "samples": []})
        s["channel_max"] = torch.maximum(s["channel_max"], ch)
        s["zeros"] += int((a == 0).sum())
        s["count"] += a.numel()
        flat = a.reshape(-1)
        idx = torch.randint(flat.numel(), (min(MAGNITUDE_SAMPLE, flat.numel()),), generator=gen, device=flat.device)
        s["samples"].append(flat[idx].cpu().numpy())
    for site in context["sites"]:
        mod = mods[site["parameter"].removesuffix(".weight")]
        if site["input_tensor"] not in seen:
            seen.add(site["input_tensor"])
            hooks.append(mod.register_forward_pre_hook(lambda m, i, t=site["input_tensor"]: tap(t, i[0])))
        if site["output_tensor"] not in seen:
            seen.add(site["output_tensor"])
            hooks.append(mod.register_forward_hook(lambda m, i, o, t=site["output_tensor"]: tap(t, o)))
    try:
        with torch.no_grad():
            for k in range(len(toks)):
                wrapper(toks[k:k + 1])
    finally:
        for h in hooks:
            h.remove()

    def summary(t):
        s = acc[t]
        m = s["channel_max"].cpu().numpy().astype(np.float64)
        med = max(float(np.median(m)), 1e-12)
        return {"channels": int(m.size), "absmax": float(m.max()), "channel_absmax_max_over_median": float(m.max() / med),
                "channels_over_4x_median": int((m > 4 * med).sum()), "zero_fraction": s["zeros"] / s["count"],
                **magnitude_stats(np.concatenate(s["samples"]), float(m.max()))}
    sites = {s["site_id"]: {"input_activation": summary(s["input_tensor"]),
                            "output_activation": summary(s["output_tensor"])} for s in context["sites"]}
    return {"sites": sites, "calibration_samples": len(toks), "device": device, "seconds": time.perf_counter() - t0}


def stochastic_codes(w, bits, rng, per_tensor=False):
    """Seeded stochastic rounding of w [out, in] on the nearest quantizer's symmetric grid (scale = max |w| / qmax
    per output channel, or per tensor): each weight rounded up with probability equal to its fractional part
    (unbiased); the channel's (tensor's) max |w| kept exact so that the pass's nearest re-quantization reproduces the
    weights. (codes int8 [out, in], scale float32 [out]; per tensor every row holds the one scale)."""
    qmax, qmin = (1 << (bits - 1)) - 1, -(1 << (bits - 1))
    m = np.full((w.shape[0], 1), np.abs(w).max(), np.float32) if per_tensor else np.abs(w).max(1, keepdims=True)
    scale = np.where(m > 0, m / np.float32(qmax), np.float32(1)).astype(np.float32)
    t = w.astype(np.float64) / scale
    floor = np.floor(t)
    q = floor + (rng.random(t.shape) < (t - floor))
    edge = np.abs(t) >= qmax - 1e-6
    q = np.where(edge, np.sign(t) * np.floor(np.abs(t) + 0.5), q)
    return np.clip(q, qmin, qmax).astype(np.int8), scale[:, 0]


def op_stochastic_round(request, mixed):
    """Seeded stochastic rounding of every projection's weight at each INT format (stochastic_codes). Each (site,
    format) draws from its own generator (seed, site index, bits), so its rounding does not depend on the other
    formats of the request. Written as AdaRound's codes / scale file (load_rounded); request["sites"] limits it to
    those sites (the others keep nearest)."""
    t0 = time.perf_counter()
    W = _onnx_weights(request)
    seed, per_tensor = int(request["seed"]), _per_tensor(request)
    formats = [f for f in request["formats"] if f.startswith("int")]
    only = set(request.get("sites") or [s["site_id"] for s in request["_context"]["sites"]])
    out, steps, ratio = {}, 0.0, []
    for i, s in enumerate(request["_context"]["sites"]):
        if s["site_id"] not in only:                    # nearest (no pre-rounded weight)
            continue
        w = W[s["site_id"]]
        for fmt in formats:
            bits = int(fmt[3:])
            codes, scale = stochastic_codes(w, bits, np.random.default_rng([seed, i, bits]), per_tensor)
            rounded = codes.astype(np.float32) * scale[:, None]
            again = int_weight(rounded, bits, per_tensor)
            steps = max(steps, float((np.abs(again - rounded) / scale[:, None]).max()))
            nearest = ((int_weight(w, bits, per_tensor).astype(np.float64) - w) ** 2).sum()
            if nearest > 0:
                ratio.append(float(((rounded.astype(np.float64) - w) ** 2).sum() / nearest))
            out[f"{s['site_id']}|{fmt}|codes"] = codes
            out[f"{s['site_id']}|{fmt}|scale"] = scale
    work = Path(request["work_dir"])
    np.savez(work / "rounded.npz", **out)
    return {"rounded_weights": str(work / "rounded.npz"), "rounded_weights_sha256": _sha(work / "rounded.npz"),
            "formats": formats, "seed": seed, "requant_max_steps": steps,
            "weight_error_vs_nearest_median": float(np.median(ratio)) if ratio else None,
            "seconds": time.perf_counter() - t0,
            "note": "unbiased stochastic rounding on the nearest quantizer's per-output-channel grid"}


def op_adaround(request, mixed):
    """Layer-local AdaRound (Nagel et al. 2020) of every projection's weight for the INT formats up to max_bits: the
    rounding of each weight up or down (per-output-channel symmetric scale of the nearest quantizer, the channel's
    max |w| kept exact so that the pass's nearest re-quantization reproduces the weights) that minimizes the
    projection's output error on its FP32 calibration inputs. Activations are FP32 in the reconstruction (the
    rounding is shared by every activation format); formats above max_bits keep nearest rounding."""
    import torch
    import torch.nn.functional as F
    context = request["_context"]
    device = _gpu(request)
    torch.manual_seed(int(request.get("seed", 0)))
    model, wrapper = _torch_model(context, device, _version(request))
    cfg = {**ADAROUND_DEFAULTS, **request.get("config", {})}
    zeta, gamma = cfg["zeta"], cfg["gamma"]
    toks = torch.from_numpy(_tokens(request, "calibration", int(request["calibration_samples"]))).to(device)
    mods = dict(model.named_modules())
    only = set(request.get("sites") or [s["site_id"] for s in context["sites"]])
    sites = [s for s in context["sites"] if s["site_id"] in only]
    formats = [f for f in request["formats"] if f.startswith("int") and int(f[3:]) <= cfg["max_bits"]]
    inputs, hooks = {}, []
    for site in sites:                                  # q/k/v and gate/up read one tensor: captured once
        if site["input_tensor"] not in inputs:
            inputs[site["input_tensor"]] = None
            mod = mods[site["parameter"].removesuffix(".weight")]
            hooks.append(mod.register_forward_pre_hook(
                lambda m, i, t=site["input_tensor"]: inputs.__setitem__(t, i[0].detach().reshape(-1, i[0].shape[-1]))))
    with torch.no_grad():
        wrapper(toks)
    for h in hooks:
        h.remove()
    out, report = {}, {}
    t_all = time.perf_counter()
    for site in sites:
        w = mods[site["parameter"].removesuffix(".weight")].weight.detach()
        X = inputs[site["input_tensor"]]
        with torch.no_grad():
            target_all = F.linear(X, w)
        for fmt in formats:
            t0 = time.perf_counter()
            bits = int(fmt[3:])
            qmax, qmin = (1 << (bits - 1)) - 1, -(1 << (bits - 1))
            m = (w.abs().amax().reshape(1, 1).expand(w.shape[0], 1) if _per_tensor(request)
                 else w.abs().amax(1, keepdim=True))
            scale = torch.where(m > 0, m / torch.tensor(qmax, dtype=torch.float32, device=device), torch.ones_like(m))
            t = w / scale
            floor = torch.floor(t)
            edge = t.abs() >= qmax - 1e-6
            nearest = torch.clamp(torch.sign(t) * torch.floor(t.abs() + 0.5), qmin, qmax)
            rest = (t - floor).clamp(1e-4, 1 - 1e-4)
            V = (-torch.log((zeta - gamma) / (rest - gamma) - 1)).detach().requires_grad_(True)
            opt = torch.optim.Adam([V], lr=cfg["lr"])

            def soft(hard=False):
                h = torch.clamp(torch.sigmoid(V) * (zeta - gamma) + gamma, 0, 1)
                q = torch.clamp(floor + ((h >= 0.5).float() if hard else h), qmin, qmax)
                return torch.where(edge, nearest, q), h

            def error(codes, idx):
                return (F.linear(X[idx], codes * scale) - target_all[idx]).pow(2).sum(1).mean()
            check = torch.arange(min(len(X), 1024), device=device)
            with torch.no_grad():
                before = float(error(nearest, check))
            warm = int(cfg["warmup"] * cfg["iterations"])
            for it in range(cfg["iterations"]):
                idx = torch.randint(0, len(X), (cfg["batch"],), device=device)
                codes, h = soft()
                loss = error(codes, idx)
                if it >= warm:
                    progress = (it - warm) / max(cfg["iterations"] - warm, 1)
                    beta = cfg["beta"][1] + (cfg["beta"][0] - cfg["beta"][1]) * (1 - progress)
                    loss = loss + cfg["reg_weight"] * (1 - (2 * h[~edge] - 1).abs().pow(beta)).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                codes, h = soft(hard=True)
                after = float(error(codes, check))
                report[f"{site['site_id']}|{fmt}"] = {
                    "reconstruction_nearest": before, "reconstruction_adaround": after,
                    "changed_vs_nearest": float((codes != nearest).float().mean()),
                    "soft_undecided": float(((h > 0.01) & (h < 0.99)).float().mean()),
                    "seconds": time.perf_counter() - t0}
                out[f"{site['site_id']}|{fmt}|codes"] = codes.to(torch.int8).cpu().numpy()
                out[f"{site['site_id']}|{fmt}|scale"] = scale[:, 0].cpu().numpy().astype(np.float32)
        print(f"{site['site_id']} ({time.perf_counter() - t_all:.0f}s)", flush=True)
    work = Path(request["work_dir"])
    np.savez(work / "rounded.npz", **out)
    gains = [r["reconstruction_adaround"] / r["reconstruction_nearest"] for r in report.values()
             if r["reconstruction_nearest"] > 0]
    return {"rounded_weights": str(work / "rounded.npz"), "rounded_weights_sha256": _sha(work / "rounded.npz"),
            "formats": formats, "config": cfg, "device": device, "seconds": time.perf_counter() - t_all,
            "layers": report, "reconstruction_ratio_median": float(np.median(gains)) if gains else None,
            "note": "layer-local AdaRound on FP32 projection inputs and FP32 target outputs (calibration windows)"}


# --------------------------------------------------------------------------- #
# OS+ (scale only) for the dense decoder: exact folds, no shifts (the projections have no bias)
# --------------------------------------------------------------------------- #
# group -> (consumers of the scaled input, where 1/s is folded)
OS_GROUPS = {"qkv": (("q_proj", "k_proj", "v_proj"), "input_layernorm"),
             "mlp_in": (("gate_proj", "up_proj"), "post_attention_layernorm"),
             "o": (("o_proj",), "v_proj rows (one scale per KV channel, shared by its query heads)"),
             "down": (("down_proj",), "up_proj rows")}
ROLE_GROUP = {r: g for g, (roles, _) in OS_GROUPS.items() for r in roles}


def load_scales(path):
    """{(layer, group): s} with s per channel of the folded tensor (KV channels for "o")."""
    z = np.load(path)
    return {(int(k.split("|")[0][1:]), k.split("|")[1]): z[k] for k in z.files}


def _expand_o(s, cfg):
    """KV-channel scales -> o_proj input channels (head h reads KV head h // (heads / kv heads))."""
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    rep = cfg.num_attention_heads // cfg.num_key_value_heads
    kv = np.asarray(s).reshape(cfg.num_key_value_heads, hd)
    return np.repeat(kv, rep, axis=0).reshape(-1)


def _fold_plan(scales, cfg):
    """[(tensor key, axis, op, factor)] in torch layout: x' = x / s at the group's input, W' = W diag(s) for its
    consumers; tensor keys "L{l}.{module path}" with axis 1 = input channels of a Linear weight, 0 = its rows."""
    plan = []
    for (l, g), sv in sorted(scales.items()):
        sv = np.asarray(sv, np.float32)
        if g == "qkv":
            plan += [(f"{l}.self_attn.{r}", 1, "mul", sv) for r in ("q_proj", "k_proj", "v_proj")]
            plan.append((f"{l}.input_layernorm", 0, "div", sv))
        elif g == "mlp_in":
            plan += [(f"{l}.mlp.{r}", 1, "mul", sv) for r in ("gate_proj", "up_proj")]
            plan.append((f"{l}.post_attention_layernorm", 0, "div", sv))
        elif g == "o":
            plan.append((f"{l}.self_attn.o_proj", 1, "mul", _expand_o(sv, cfg).astype(np.float32)))
            plan.append((f"{l}.self_attn.v_proj", 0, "div", sv))
        elif g == "down":
            plan.append((f"{l}.mlp.down_proj", 1, "mul", sv))
            plan.append((f"{l}.mlp.up_proj", 0, "div", sv))
    return plan


def _apply_np(w, axis, op, f):
    """float32, the same elementwise operation for the torch and the ONNX copy (bitwise equal results)."""
    shape = [1] * w.ndim
    shape[axis] = -1
    f = f.reshape(shape)
    return (w * f if op == "mul" else w / f).astype(np.float32)


def apply_scales(model, scales, context):
    import torch
    with torch.no_grad():
        for key, axis, op, f in _fold_plan(scales, model.config):
            l, path = key.split(".", 1)
            mod = model.model.layers[int(l)].get_submodule(path)
            w = mod.weight.detach().cpu().numpy()
            mod.weight.copy_(torch.from_numpy(_apply_np(w, axis, op, f)))


def _capture_inputs(model, wrapper, toks, sites):
    """FP32 inputs of every projection over the windows ([tokens, channels]; one copy per input tensor)."""
    import torch
    mods = dict(model.named_modules())
    inputs, hooks = {}, []
    for site in sites:
        if site["input_tensor"] not in inputs:
            inputs[site["input_tensor"]] = None
            mod = mods[site["parameter"].removesuffix(".weight")]
            hooks.append(mod.register_forward_pre_hook(
                lambda m, i, t=site["input_tensor"]: inputs.__setitem__(t, i[0].detach().reshape(-1, i[0].shape[-1]))))
    with torch.no_grad():
        wrapper(toks)
    for h in hooks:
        h.remove()
    return inputs


QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99, 0.999)


def op_os_plus_search(request, mixed):
    """Per targeted group (a layer's q/k/v input, gate/up input, o_proj input, down_proj input), the channel scale
    s_c = max(1, r_c / t) (r_c = max |x_c| over the calibration tokens, t over quantiles of r; Wei et al. 2023 without
    the shift) with the least output error of the group's projections: activations at activation_format (int8:
    affine at the min / max of x / s; p8e1: posit), weights W diag(s) per-channel INT at weight_format, nearest;
    against the FP32 outputs. No change is kept
    when nothing beats it by 0.1%."""
    import torch
    import torch.nn.functional as F
    context = request["_context"]
    device = _gpu(request)
    model, wrapper = _torch_model(context, device, _version(request))
    cfg = model.config
    act = request.get("activation_format", "int8")
    work = Path(request.get("cache_dir") or request["work_dir"]) / "posit_oracle"
    work.mkdir(parents=True, exist_ok=True)
    dq = DeviceQuant(work, device, (act,))
    toks = torch.from_numpy(_tokens(request, "calibration", int(request["calibration_samples"]))).to(device)
    sites = context["sites"]
    by = {(s["layer"], s["role"]): s for s in sites}
    mods = dict(model.named_modules())
    inputs = _capture_inputs(model, wrapper, toks, sites)
    fmt = request["weight_format"]
    t0 = time.perf_counter()
    scales, report = {}, {}
    for layer, group in sorted({tuple(g) for g in request["groups"]}):
        roles = OS_GROUPS[group][0]
        X = inputs[by[(layer, roles[0])]["input_tensor"]]
        Ws = [mods[by[(layer, r)]["parameter"].removesuffix(".weight")].weight.detach() for r in roles]
        with torch.no_grad():
            targets = [F.linear(X, W) for W in Ws]
            r = X.abs().amax(0)
            if group == "o":                                    # one scale per KV channel: max over its heads
                hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
                rk = r.reshape(cfg.num_attention_heads, hd).reshape(
                    cfg.num_key_value_heads, cfg.num_attention_heads // cfg.num_key_value_heads, hd).amax(1).reshape(-1)
            else:
                rk = r

            def error(sk):
                s_in = torch.from_numpy(_expand_o(sk.cpu().numpy(), cfg)).to(device) if group == "o" else sk
                xs = X / s_in
                xq = dq.act(xs, act, (float(xs.min()), float(xs.max())))
                return float(sum(((F.linear(xq, dq.weight(W * s_in, fmt)) - t) ** 2).sum()
                                 for W, t in zip(Ws, targets)) / len(X))
            ones = torch.ones_like(rk)
            base = error(ones)
            best = (base, None, ones)
            for q in QUANTILES:
                t = torch.quantile(rk.double(), q).float()
                sk = torch.clamp(rk / t, min=1.0)
                e = error(sk)
                if e < best[0]:
                    best = (e, q, sk)
        improved = best[1] is not None and best[0] < base * (1 - 1e-3)
        report[f"L{layer}|{group}"] = {"error_unchanged": base, "error_best": best[0], "quantile": best[1],
                                       "relative_gain": 1 - best[0] / base if base > 0 else 0.0, "chosen": improved,
                                       "scaled_channels": int((best[2] > 1).sum()) if improved else 0,
                                       "max_scale": float(best[2].max()) if improved else 1.0}
        if improved:
            scales[(layer, group)] = best[2].cpu().numpy().astype(np.float32)
    work = Path(request["work_dir"])
    np.savez(work / "scales.npz", **{f"L{l}|{g}": v for (l, g), v in scales.items()})
    return {"scales": str(work / "scales.npz"), "scales_sha256": _sha(work / "scales.npz"),
            "improved": [f"L{l}|{g}" for (l, g) in sorted(scales)], "groups": report,
            "seconds": time.perf_counter() - t0,
            "objective": f"output error of the group's projections, {act} inputs (INT: affine min/max), {fmt} weights"}


def op_apply_os_plus(request, mixed):
    """The transformed model: ONNX initializers rewritten with the folds (norm weights / v_proj and up_proj rows
    divided by s, consumer columns multiplied by s), the same folds on the HF weights; FP32 equivalence of the two
    models' logits (PyTorch, GPU), bitwise identity of the ONNX and PyTorch copies of every folded tensor, and the
    transformed model's INT ranges (min / max over the calibration windows of every projection input and output)."""
    import onnx
    import torch
    from onnx import numpy_helper
    context = request["_context"]
    if request.get("model_version"):
        raise ValueError("OS+ applies to the context's model only (no stacking)")
    device = _gpu(request)
    scales = load_scales(request["scales"])
    if _sha(request["scales"]) != request["scales_sha256"]:
        raise RuntimeError("scales changed")
    ref_model, ref = _torch_model(context, device)
    new_model, new = _torch_model(context, device)
    apply_scales(new_model, scales, context)
    cfg = new_model.config
    toks = torch.from_numpy(_tokens(request, "calibration")).to(device)
    with torch.no_grad():
        za, zb = ref(toks[:2]).double(), new(toks[:2]).double()
    max_abs = float((za - zb).abs().max())
    rel = max_abs / float(za.abs().max())
    ce = lambda z: float(torch.nn.functional.cross_entropy(z[:, :-1].reshape(-1, z.shape[-1]),   # noqa: E731
                                                            toks[:2, 1:].reshape(-1)))
    nll_diff = abs(ce(za) - ce(zb))
    # ONNX copy
    m = onnx.load(str(_model_path(request)), load_external_data=True)
    inits = {i.name: i for i in m.graph.initializer}
    weight_of = {(s["layer"], s["parameter"].split(".")[-2]): s["weight"] for s in context["sites"]}
    touched = {}
    for key, axis, op, f in _fold_plan(scales, cfg):      # v_proj / up_proj get two folds: in order, cumulative
        l, path = key.split(".", 1)
        name = path.split(".")[-1]
        if name.endswith("layernorm"):
            init = f"model.model.layers.{l}.{path}.weight"
            w_new = _apply_np(numpy_helper.to_array(inits[init]).astype(np.float32), 0, op, f)
        else:                                               # ONNX MatMul weights are [in, out]: transposed axis
            init = weight_of[(int(l), name)]
            w_new = _apply_np(numpy_helper.to_array(inits[init]).astype(np.float32), 1 - axis, op, f)
        inits[init].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(w_new), init))
        touched[init] = (int(l), path, name.endswith("layernorm"))
    bitwise = True
    for init, (l, path, norm) in touched.items():           # final ONNX tensors against the final PyTorch weights
        onnx_w = numpy_helper.to_array(inits[init])
        torch_w = new_model.model.layers[l].get_submodule(path).weight.detach().cpu().numpy()
        bitwise &= bool(np.array_equal(torch_w, onnx_w if norm else onnx_w.T))
    folder = Path(request["work_dir"]) / "model"
    folder.mkdir()
    onnx.save(m, str(folder / "model.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
              location="model.onnx.data")
    del m
    # ranges of the transformed model
    ranges, hooks = {}, []
    mods = dict(new_model.named_modules())

    def keep(t, x):
        lo, hi = float(x.min()), float(x.max())
        old = ranges.get(t)
        ranges[t] = [lo, hi] if old is None else [min(old[0], lo), max(old[1], hi)]
    for site in context["sites"]:
        mod = mods[site["parameter"].removesuffix(".weight")]
        hooks.append(mod.register_forward_pre_hook(lambda md, i, t=site["input_tensor"]: keep(t, i[0])))
        hooks.append(mod.register_forward_hook(lambda md, i, o, t=site["output_tensor"]: keep(t, o)))
    with torch.no_grad():
        for k in range(len(toks)):
            new(toks[k:k + 1])
    for h in hooks:
        h.remove()
    _write(folder / "ranges.json", ranges)
    equivalent = bool(rel < 1e-4 and nll_diff < 1e-4 and bitwise)
    return {"model_onnx": str(folder / "model.onnx"), "model_sha256": _sha(folder / "model.onnx"),
            "model_data_sha256": _sha(folder / "model.onnx.data"), "ranges": str(folder / "ranges.json"),
            "ranges_sha256": _sha(folder / "ranges.json"),
            "fp_equivalence": {"equivalent": equivalent, "max_abs_logit_diff": max_abs, "relative_to_max_logit": rel,
                               "nll_abs_diff": nll_diff, "windows": 2, "onnx_torch_folded_tensors_bitwise": bitwise,
                               "criterion": "relative logit difference and |NLL difference| below 1e-4, ONNX and "
                                            "PyTorch folds bitwise identical"},
            "ranges_source": "PyTorch FP32 min / max of the transformed model's projection inputs and outputs over "
                             "the calibration windows"}


OPS = {"prepare_lm_context": op_prepare_lm_context, "diagnose": op_diagnose, "bc": op_bc, "compile": op_compile,
       "evaluate": op_evaluate, "evaluator_check": op_evaluator_check, "sqnr": op_sqnr,
       "hawq": op_hawq, "hawq_check": op_hawq_check, "adaround": op_adaround,
       "stochastic_round": op_stochastic_round, "calibrate_ranges": op_calibrate_ranges,
       "activation_profile": op_activation_profile,
       "os_plus_search": op_os_plus_search, "apply_os_plus": op_apply_os_plus}


def main():
    if sys.argv[1] == "--_eval-child":
        _eval_child(*sys.argv[2:6])
        return
    request_path, response_path = sys.argv[1:3]
    request = _read(request_path)
    started = time.perf_counter()
    try:
        mixed = _setup(request)
        if request["op"] in ONNX_OPS | TORCH_OPS:
            _verify_model(request)
        response = {"status": "SUCCESS", **OPS[request["op"]](request, mixed)}
        code = 0
    except BaseException as error:
        response = {"status": "FAILED", "error": type(error).__name__, "message": str(error)[-2000:],
                    "traceback": traceback.format_exc()[-4000:]}
        code = 1
    response["worker_seconds"] = time.perf_counter() - started
    _write(response_path, response)
    sys.exit(code)


if __name__ == "__main__":
    main()
