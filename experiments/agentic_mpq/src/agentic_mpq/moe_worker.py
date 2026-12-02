"""One numerical operation of the MoE (OLMoE) tools, in its own process (CUDA PyTorch: the HTQ venv).

    <HTQ venv>/bin/python moe_worker.py request.json response.json

Same request / response protocol as mpq_worker.py. The model is streamed layer by layer (the BF16 checkpoint read
per layer, cast to FP32; the whole FP32 model does not fit the GPU), every layer op is olmoe_common's
(attention, router softmax in FP32 / top-k without renormalization, transformers' expert loop) and the quantizer
is the research rounds' DevQuant with the corrected activation QDQ (run_olmoe_search_final.dev_quant(corrected=True):
INT scale / zero-point as device tensors, true division on every device). Layer / expert / top-k counts and the
window length come from the context, not from the research scripts' constants.

Route modes (recorded in every result):
  DYNAMIC_SELF     every candidate routes with its own hidden states (the formal validation / test quality);
  FIXED_REFERENCE  the FP32 model's expert ids and routing weights of the same windows, as constants (diagnostic).

  prepare_moe_context  sites, coverage, calibration / validation / test windows, FP32 routes, ranges, caps, hashes
  m0_checks            streamed FP32 dynamic forward vs transformers, fixed-route replay vs dynamic, CPU vs GPU QDQ
  diagnose             coverage, per-expert weight statistics, activation ranges
  bc                   corrected B + C table in the FP32 working state on the FP32 calibration routes
  refresh              the same estimator in a candidate's quantized working state (its own calibration routes)
  compile              immutable QDQ execution manifest + runtime verification (load, run, finite smoke window)
  evaluate             DYNAMIC_SELF next-token NLL and the routing audit against the FP32 routes
  fixed_route_eval     FIXED_REFERENCE NLL of a manifest (diagnostic, not a quality)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

# fixed thread counts before numpy / torch load (the research rounds' GPU stages: CPU dynamic threads changed sums)
os.environ.setdefault("OMP_DYNAMIC", "FALSE")
os.environ.setdefault("MKL_DYNAMIC", "FALSE")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST_SCHEMA = "agentic-mpq-qdq-manifest/0.1"
PROJ = ("gate_proj", "up_proj", "down_proj")
WEIGHT_OK = {"int4", "int5", "int6", "int7", "int8", "p4e1", "p6e1", "p8e1", "f16", "bf16", "fp32"}
ACT_OK = {"int4", "int5", "int6", "int7", "int8", "p4e1", "p6e1", "p8e1", "f16", "bf16", "fp32"}
STE_POLICY = ("forward: the working state's own DYNAMIC_SELF routes on the calibration windows; backward: those "
              "routes held fixed (routing weights constants, no router gradient), activation QDQ as identity "
              "(straight-through); the weight term uses the FP32 weights' quantization error. An approximation of the "
              "working state's sensitivity, not the derivative of the dynamic-router model")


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
    sys.path.insert(1, str(HERE))
    sys.path.append(str(mixed / "qwen35_assets" / "gpu_deps"))      # onnx for the CUDA venv (as the research rounds)
    os.environ.setdefault("ONNX_MLIR_ROOT", str(mixed.parents[1]))
    if request["op"] not in ("draw_articles", "prepare_moe_context"):
        request["_context"] = _read(Path(request["context_dir"]) / "context.json")
    return mixed


def _device(request):
    import torch
    from run_olmoe_fixed_route import gpu_exact
    device = request.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu_exact(device)
    torch.set_num_threads(int(request.get("threads", 8)))
    return device


def _name(l, e, p):
    return f"L{l}.E{e}.{p}"


# --------------------------------------------------------------------------- #
# model source and the streamed forward
# --------------------------------------------------------------------------- #
def _source(model):
    """(weights by layer, OlmoeConfig): the sharded BF16 checkpoint (memory-mapped) or a saved small HF model."""
    import olmoe_common as oc
    return oc.Checkpoint(model["model_dir"]), oc.config(model["model_dir"])


def _hf_model(model_dir):
    """transformers' OlmoeForCausalLM of a (small) checkpoint, eager attention and experts, FP32."""
    import torch
    import olmoe_common as oc
    from transformers import OlmoeForCausalLM
    m = OlmoeForCausalLM.from_pretrained(model_dir, config=oc.config(model_dir), dtype=torch.float32).eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def _dims(cfg):
    return cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok


def routes_to_device(rec, device):
    import torch
    nW, NL, T, K = rec["ids"].shape
    return [(torch.from_numpy(rec["ids"][:, l].reshape(nW * T, K).astype(np.int64)).to(device),
             torch.from_numpy(np.ascontiguousarray(rec["weights"][:, l].reshape(nW * T, K))).to(device))
            for l in range(NL)]


def route_hash(rec):
    h = hashlib.sha256()
    for k in ("ids", "weights"):
        a = np.ascontiguousarray(rec[k])
        h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def forward(src, cfg, toks_np, fm, dq, ranges, device, routes=None, record=False, capture=None, chunk=64,
            log=print):
    """Layer-major pass over window chunks. fm None: FP32 model; else {name: {"w", "a"}} for every expert projection
    (run_olmoe_search_final.quantized_layer; the router, attention, norms, embedding and head stay FP32). routes
    None: DYNAMIC_SELF (own router); else per layer (ids [N*T, k], weights [N*T, k]) on the device: FIXED_REFERENCE.
    capture(l, e, p, slot, t): FP32 expert taps (range calibration). Returns per-window summed CE, recorded routes
    (dynamic), the audit and the seconds."""
    import torch
    import torch.nn.functional as F
    import olmoe_common as oc
    from run_olmoe_fixed_route import head_ce
    from run_olmoe_search_final import quantized_layer
    NL, NE, K = _dims(cfg)
    nW, T = toks_np.shape
    eps, Hd = cfg.rms_norm_eps, cfg.hidden_size
    cos, sin = oc.rope(cfg, T, device, torch.float32)
    g = src.global_(device, torch.float32)
    chunks = [(a, min(nW, a + chunk)) for a in range(0, nW, chunk)]
    rec = {"ids": np.zeros((nW, NL, T, K), np.int16), "weights": np.zeros((nW, NL, T, K), np.float32)} if record else None
    audit = {"route_mode": "DYNAMIC_SELF" if routes is None else "FIXED_REFERENCE", "router_untouched": True,
             "activation_hooks": 0, "hook_keys_are_expert_projections": True, "nonfinite_route_weights": 0}
    t0 = time.time()
    H = {}
    with torch.no_grad():
        for a, b in chunks:
            H[a] = F.embedding(torch.from_numpy(toks_np[a:b]).to(device), g["embed"])
        for l in range(NL):
            w = src.layer(l, device, torch.float32, NE)
            if fm is None:
                wq, hk = w, None
            else:
                wq, hk = quantized_layer(w, fm, l, dq, _ranges_for(fm, ranges), NE)
                audit["router_untouched"] &= wq["router"] is w["router"]
                audit["activation_hooks"] += len(hk.act)
                audit["hook_keys_are_expert_projections"] &= all(k[0] == l and k[2] in PROJ and k[3] in ("x", "y")
                                                                 for k in hk.act)
            if capture is not None:
                hk = hk or oc.ExpertHooks()
                hk.capture = capture
            for a, b in chunks:
                B = b - a
                h = H[a]
                x = h + oc.attention(wq, oc.rms(h, wq["ln1"], eps), cfg, cos, sin)
                z = oc.rms(x, wq["ln2"], eps).reshape(-1, Hd)
                if routes is None:
                    idx, rw = oc.route(wq, z, cfg)
                    if record:
                        rec["ids"][a:b, l] = idx.view(B, T, K).to(torch.int16).cpu().numpy()
                        rec["weights"][a:b, l] = rw.view(B, T, K).float().cpu().numpy()
                        audit["nonfinite_route_weights"] += int((~torch.isfinite(rw)).sum())
                else:
                    rows = slice(a * T, b * T)
                    idx, rw = routes[l][0][rows], routes[l][1][rows]
                H[a] = x + oc.experts_fixed(wq, z, idx, rw, l, hk).view(B, T, Hd)
            del wq, w
            if log:
                log(f"layer {l} ({time.time() - t0:.0f}s)")
        ce = []
        for a, b in chunks:
            ce += head_ce(g, H[a], torch.from_numpy(toks_np[a:b]).to(device), cfg).cpu().numpy().tolist()
    return {"ce": np.asarray(ce, np.float64), "routes": rec, "audit": audit, "seconds": time.time() - t0}


def _quantizer(request, device):
    from run_olmoe_search_final import dev_quant
    work = Path(request.get("cache_dir") or request["work_dir"]) / "posit_oracle"
    work.mkdir(parents=True, exist_ok=True)
    return dev_quant(work, device, corrected=True)


def _tokens(request, split):
    return np.load(Path(request["context_dir"]) / f"{split}_tokens.npy")


def _ranges(request):
    return _read(Path(request["context_dir"]) / "ranges.json")


def _metrics(ce, T):
    count = np.full(len(ce), T - 1)
    nll = float(ce.sum() / count.sum())
    per = ce / count
    return {"nll": nll, "ppl": float(math.exp(nll))}, \
        {"nll": float(per.std(ddof=1) / math.sqrt(len(per))) if len(per) > 1 else None}, int(count.sum())


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #
def _coverage(rec, NE):
    """Per (layer, expert): routed rows (token x top-k slots), windows with a route, routing-weight distribution."""
    nW, NL, T, K = rec["ids"].shape
    out = {}
    for l in range(NL):
        ids, ws = rec["ids"][:, l].reshape(nW, -1), rec["weights"][:, l].reshape(nW, -1)
        for e in range(NE):
            m = ids == e
            rows = int(m.sum())
            v = ws[m]
            out[f"L{l}.E{e}"] = {"routed_rows": rows, "windows": int(m.any(1).sum()),
                                 "weight_mean": float(v.mean()) if rows else None,
                                 "weight_p90": float(np.quantile(v, 0.9)) if rows else None,
                                 "weight_sum": float(v.sum())}
    return out


def op_draw_articles(request, mixed):
    """CPU step (needs pyarrow: run it with the onnx-mlir venv): article-isolated windows with the model's tokenizer,
    written as <split>_tokens.npy, and the article registry the research rounds' scanner reads."""
    import olmoe_common as oc
    from lm_worker import _articles
    out = Path(request["context_dir"])
    tok = oc.tokenizer(request["tokenizer_dir"])
    vocab = int(request.get("vocab_size") or 0)
    tokenize = (lambda t: [i % vocab for i in tok(t, add_special_tokens=False)["input_ids"]]) if vocab else \
        (lambda t: tok(t, add_special_tokens=False)["input_ids"])
    seq = int(request["sequence_length"])
    n_val, n_test = int(request["validation_articles"]), int(request["test_articles"])
    n_cal = 0 if request.get("calibration_tokens") else int(request["calibration_articles"])
    drawn, free, used = _articles(int(request["split_seed"]), n_cal + n_val + n_test, tokenize, seq, set())
    parts = {"calibration": drawn[:n_cal], "validation": drawn[n_cal:n_cal + n_val], "test": drawn[n_cal + n_val:]}
    datasets = {}
    for split, part in parts.items():
        if split == "calibration" and request.get("calibration_tokens"):
            ids = np.load(request["calibration_tokens"]).astype(np.int64)
            if ids.shape[1] != seq:
                raise ValueError("calibration_tokens have another sequence length")
            datasets[split] = {"sample_ids": [f"{request['calibration_source_id']}:window{i}" for i in range(len(ids))],
                               "source": request["calibration_source"]}
        else:
            ids = np.asarray([a["ids"] for a in part], np.int64)
            datasets[split] = {"sample_ids": [f"wt103-train:{a['content_sha256'][:16]}:0-{seq}" for a in part],
                               "source": "WikiText-103 train articles, the first sequence_length tokens of each",
                               "articles": [{"title": a["title"], "content_sha256": a["content_sha256"],
                                             "article_tokens": a["article_tokens"], "token_range": [0, seq]} for a in part]}
        np.save(out / f"{split}_tokens.npy", ids)
        datasets[split].update(tokens_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), windows=len(ids),
                               valid_targets_per_window=seq - 1)
    registry = mixed / "runs" / "agentic_lm_contexts" / out.name
    registry.mkdir(parents=True, exist_ok=True)
    _write(registry / "segments.json", [{"source": "wikitext-103-train", "split": split, "title": a["title"],
                                         "content_sha256": a["content_sha256"], "context": str(out)}
                                        for split, part in parts.items() for a in part])
    return {"datasets": datasets, "article_pool": {"free_wt103_train_articles": free, "used_by_earlier_rounds": used},
            "segments_registry": str(registry / "segments.json"), "tokenizer_dir": request["tokenizer_dir"],
            "vocab_size": vocab or None, "sequence_length": seq}


def op_prepare_moe_context(request, mixed):
    """GPU step after draw_articles: model source, FP32 routes and coverage, ranges, sites, caps, hashes."""
    import torch
    device = _device(request)
    out = Path(request["context_dir"])
    model = dict(request["model"])
    if request.get("tiny"):
        from run_olmoe_fixed_route import tiny_model
        m, _ = tiny_model(int(request.get("tiny_seed", 0)))
        target = out / "hf_tiny"
        m.save_pretrained(target)                         # transformers writes the experts unfused, per expert
        from safetensors import safe_open
        with safe_open(str(target / "model.safetensors"), "pt") as f:
            keys = list(f.keys())
        _write(target / "model.safetensors.index.json", {"metadata": {"note": "single shard, written for "
                                                                               "olmoe_common.Checkpoint"},
                                                          "weight_map": {k: "model.safetensors" for k in keys}})
        model.update(model_dir=str(target), source_kind="checkpoint", tiny=True,
                     tiny_seed=int(request.get("tiny_seed", 0)))
    src, cfg = _source(model)
    NL, NE, K = _dims(cfg)
    seq = int(request["sequence_length"])
    vocab = int(request.get("vocab_size") or 0)

    # FP32 routes: calibration (coverage, FIXED_REFERENCE of the estimators), validation / test (routing audit)
    taps = {}

    def capture(l, e, p, s, t):
        key = (_name(l, e, p), s)
        lo, hi = float(t.min()), float(t.max())
        old = taps.get(key)
        taps[key] = (lo, hi) if old is None else (min(old[0], lo), max(old[1], hi))
        if p == "gate_proj" and s == "x":                 # gate and up read the same expert input
            k2 = (_name(l, e, "up_proj"), "x")
            old = taps.get(k2)
            taps[k2] = (lo, hi) if old is None else (min(old[0], lo), max(old[1], hi))
    fp32 = {}
    for split in ("calibration", "validation", "test"):
        r = forward(src, cfg, np.load(out / f"{split}_tokens.npy"), None, None, None, device, record=True,
                    capture=capture if split == "calibration" else None, log=None)
        np.savez(out / f"{split}_routes_fp32.npz", **r["routes"])
        metrics, se, targets = _metrics(r["ce"], seq)
        fp32[split] = {"metrics": metrics, "standard_errors": se, "targets": targets,
                       "routes_sha256": route_hash(r["routes"]), "seconds": r["seconds"]}
        if split == "calibration":
            coverage = _coverage(r["routes"], NE)
    if request.get("reference_ranges"):
        ranges = {k: v for k, v in _read(request["reference_ranges"]).items()}
        ranges_source = request["reference_ranges"]
    else:
        ranges = {}
        for (n, s), r in taps.items():
            ranges.setdefault(n, {})[s] = list(r)
        ranges_source = "FP32 min / max of the expert taps on the calibration windows (own routes)"
    _write(out / "ranges.json", ranges)

    d_in, d_ff = cfg.hidden_size, cfg.intermediate_size
    sites = []
    for l in range(NL):
        for e in range(NE):
            cov = coverage[f"L{l}.E{e}"]
            for p in PROJ:
                shape = [d_ff, d_in] if p != "down_proj" else [d_in, d_ff]
                name = _name(l, e, p)
                observed = cov["routed_rows"] > 0
                sites.append({"site_id": f"site:L{l:02d}:E{e:02d}:{p}", "name": name, "layer": l, "expert": e,
                              "role": p, "parameter": f"model.layers.{l}.mlp.experts.{e}.{p}.weight",
                              "router": f"model.layers.{l}.mlp.gate.weight", "torch_weight_shape": shape,
                              "torch_channel_axis": 0, "elements": shape[0] * shape[1],
                              "routed_rows": cov["routed_rows"], "windows": cov["windows"],
                              "macs_proxy": float(shape[0] * shape[1] * cov["routed_rows"]),
                              "coverage": "OBSERVED" if observed else "UNKNOWN",
                              "has_ranges": name in ranges and all(s in ranges[name] for s in ("x", "y")),
                              "searched": observed})
    points = _moe_resource_points(request, sites)
    files = [p for p in sorted(Path(model["model_dir"]).iterdir()) if p.suffix in (".json", ".safetensors")]
    tok_files = [p for p in sorted(Path(request["tokenizer_dir"]).iterdir()) if "token" in p.name]
    non_expert = _non_expert_parameters(src, cfg)
    return {"model": {**model, "checkpoint_hashes": {p.name: _sha(p) for p in files},
                      "tokenizer_hashes": {p.name: _sha(p) for p in tok_files}, "tokenizer_dir": request["tokenizer_dir"],
                      "sequence_length": seq, "vocab_size": vocab or None, "num_hidden_layers": NL, "num_experts": NE,
                      "num_experts_per_tok": K, "hidden_size": d_in, "intermediate_size": d_ff,
                      "norm_topk_prob": bool(cfg.norm_topk_prob), "torch": torch.__version__, "device": device},
            "sites": sites, "coverage": coverage, "ranges_source": ranges_source,
            "resource_points": points, "fp32_reference": fp32,
            "fixed_outside_scope": {"non_expert_parameters": non_expert,
                                    "non_expert_precision": "FP32 compute from the BF16 checkpoint (attention, router, "
                                                            "norms, embedding, LM head)",
                                    "unknown_coverage_policy": "BF16 weights / FP32 activations (historical baseline), "
                                                               "outside the search, counted in fixed storage",
                                    "unknown_sites": sum(1 for s in sites if not s["searched"]),
                                    "unknown_weight_bytes": sum(s["elements"] * 2 for s in sites if not s["searched"])},
            }


def _non_expert_parameters(src, cfg):
    """Parameters outside the expert projections (fixed precision): the global tensors plus layer 0's attention,
    norms and router times the layers."""
    import torch
    g = src.global_("cpu", torch.float32)
    w = src.layer(0, "cpu", torch.float32, cfg.num_experts)
    return int(sum(v.numel() for v in g.values()) +
               cfg.num_hidden_layers * sum(v.numel() for k, v in w.items() if k not in PROJ))


def _moe_resource_points(request, sites):
    """Hard caps over the searched scope as R x its all-INT8 reference (weight bytes; BOPs = MACs proxy x 64, MACs
    proxy = elements x calibration routed rows): the 2-D chord knee of the reference corrected BC table over the
    default candidates (mp_auto.auto_select), loose / aggressive as for the dense models; fixed R without a table."""
    searched = [s for s in sites if s["searched"]]
    ref_bytes = sum(s["elements"] for s in searched)
    ref_bops = sum(64 * s["macs_proxy"] for s in searched)
    weights, acts = request["default_weight_formats"], request["default_activation_formats"]
    bits = {"int4": 4, "int5": 5, "int6": 6, "int7": 7, "int8": 8, "p8e1": 8, "f16": 16, "bf16": 16}
    info = {}
    if request.get("reference_table"):
        from mp_auto import auto_select
        table = _read(request["reference_table"])
        names = [s["name"] for s in searched]
        missing = [n for n in names if n not in table["B"]]
        if missing:
            raise ValueError(f"reference table lacks {len(missing)} searched projections")

        def value(n, w, a):
            b, c = table["B"][n].get(w), table["C"][n].get(a)
            return None if b is None or c is None or not math.isfinite(b + c) else b + c
        log = []
        t0 = time.time()
        sel = auto_select([{"name": n, "weight_const": True} for n in names], weights, acts, value,
                          {s["name"]: s["elements"] for s in searched}, {s["name"]: s["macs_proxy"] for s in searched},
                          samples=int(request.get("knee_samples", 9)), refinements=int(request.get("knee_refinements", 1)),
                          time_limit=float(request.get("knee_time_limit", 30)), solver_log=log)
        knee = float(sel["selected"]["resource"])
        rule = ("2-D chord knee of the reference corrected BC frontier (mp_auto.auto_select) over the default "
                "candidates")
        info = {"knee_solver": {"samples": sel["samples"], "refinements": sel["refinements"],
                                "solves": len(log), "not_optimal": sum(1 for r in log if r.get("status") not in (0, None)),
                                "seconds": time.time() - t0, "failures": sel["failures"]}}
    else:
        knee, rule = 0.7, "fixed (no reference BC table)"
    r_min = max(min(bits[w] for w in weights) / 8, min(bits[w] for w in weights) * min(bits[a] for a in acts) / 64)
    points = {"knee": knee, "loose": knee + (1 - knee) / 2, "aggressive": r_min + (knee - r_min) / 2}
    return {name: {"R": r, "max_weight_bytes": r * ref_bytes, "max_bops": r * ref_bops} for name, r in points.items()} | {
        "_rule": rule, "_R_min": r_min, "_int8_reference": {"weight_bytes": ref_bytes, "bops": ref_bops}, "_info": info}


# --------------------------------------------------------------------------- #
# M0 checks
# --------------------------------------------------------------------------- #
def op_m0_checks(request, mixed):
    import torch
    import torch.nn.functional as F
    import olmoe_common as oc
    from run_olmoe_fixed_route import head_ce
    context = request["_context"]
    device = _device(request)
    src, cfg = _source(context["model"])
    NL, NE, K = _dims(cfg)
    toks = _tokens(request, "calibration")[: int(request.get("windows", 2))]
    T = toks.shape[1]
    res = {}
    # (1) DYNAMIC_SELF FP32 streamed forward vs transformers (whole model when it is small, else its layers)
    dyn = forward(src, cfg, toks, None, None, None, device, record=True, log=None)
    x = torch.from_numpy(toks).to(device)
    with torch.no_grad():
        g = src.global_(device, torch.float32)
        if context["model"].get("tiny"):
            m = _hf_model(context["model"]["model_dir"]).to(device)
            ref_ce = oc.summed_ce(m(input_ids=x, use_cache=False).logits, x).cpu().numpy()
            res["reference"] = "transformers OlmoeForCausalLM (whole model, eager)"
        else:
            ref = oc.HFReference(cfg, device)
            h = F.embedding(x, g["embed"])
            mask, pos, pe = ref.mask_pos(h)
            for l in range(NL):
                ref.load(src.layer(l, device, torch.float32, NE))
                h, _ = ref.forward_layer(h, mask, pos, pe)
            ref_ce = head_ce(g, h, x, cfg).cpu().numpy()
            res["reference"] = "transformers OlmoeDecoderLayer per layer (eager), streamed"
    res["dynamic_vs_reference_max_abs_window_nll"] = float(np.abs(dyn["ce"] - ref_ce).max() / (T - 1))
    res["dynamic_vs_reference_max_rel_window_ce"] = float(np.abs(dyn["ce"] - ref_ce).max() / np.abs(ref_ce).max())
    # (2) FIXED_REFERENCE replay of the same FP32 routes = the dynamic forward
    fix = forward(src, cfg, toks, None, None, None, device, routes=routes_to_device(dyn["routes"], device), log=None)
    res["fixed_replay_vs_dynamic_max_abs_ce"] = float(np.abs(fix["ce"] - dyn["ce"]).max())
    res["fixed_replay_bitwise_equal"] = bool(np.array_equal(fix["ce"], dyn["ce"]))
    # a quantized configuration as well: its own dynamic routes replayed as fixed
    dq = _quantizer(request, device)
    ranges = _ranges(request)
    fm = {_name(l, e, p): {"w": "int4", "a": "int8"} if s["searched"] else {"w": "bf16", "a": "fp32"}
          for s in context["sites"] for l, e, p in [(s["layer"], s["expert"], s["role"])]}
    qd = forward(src, cfg, toks, fm, dq, ranges, device, record=True, log=None)
    qf = forward(src, cfg, toks, fm, dq, ranges, device, routes=routes_to_device(qd["routes"], device), log=None)
    res["quantized_fixed_replay_vs_dynamic_max_abs_ce"] = float(np.abs(qf["ce"] - qd["ce"]).max())
    res["quantized_routes_differ_from_fp32"] = float(np.mean(qd["routes"]["ids"] != dyn["routes"]["ids"]))
    # (3) quantizer: device (GPU) vs CPU Quantizers, weights and activations, bitwise
    checks = []
    w = src.layer(NL // 2, device, torch.float32, NE)
    for p, e in (("gate_proj", 0), ("up_proj", NE // 2), ("down_proj", NE - 1)):
        W = w[p][e]
        for f in ("int4", "int6", "int8", "p6e1", "p8e1", "f16", "bf16"):
            a, b = dq.weight(W, f).cpu(), dq.cpu.weight(W.cpu(), f)
            checks.append({"kind": "weight", "proj": p, "expert": e, "format": f, "bitwise_equal": bool(torch.equal(a, b)),
                           "max_abs": float((a - b).abs().max())})
    taps = {}
    forward(src, cfg, toks[:1], None, None, None, device, log=None,
            capture=lambda l, e, p, s, t: taps.setdefault((l, e, p, s), t.detach().clone()) if l == NL // 2 else None)
    for (l, e, p, s), t in list(taps.items())[:6]:
        rng = ranges.get(_name(l, e, p), {}).get(s)
        for f in ("int4", "int8", "p8e1", "f16"):
            if f.startswith("int") and rng is None:
                continue
            a, b = dq.act(t, f, rng).cpu(), dq.cpu.act(t.cpu(), f, rng)
            checks.append({"kind": "activation", "tap": f"{_name(l, e, p)}.{s}", "format": f,
                           "bitwise_equal": bool(torch.equal(a, b)), "mismatches": int((a != b).sum()),
                           "elements": int(a.numel())})
    res["quantizer_checks"] = checks
    res["quantizer_cpu_gpu_bitwise"] = all(c["bitwise_equal"] for c in checks)
    res["device"] = device
    res["windows"] = int(len(toks))
    res["pass"] = bool(res["dynamic_vs_reference_max_abs_window_nll"] < float(request.get("tolerance", 1e-4)) and
                       res["fixed_replay_bitwise_equal"] and res["quantized_fixed_replay_vs_dynamic_max_abs_ce"] == 0.0
                       and res["quantizer_cpu_gpu_bitwise"])
    return res


# --------------------------------------------------------------------------- #
# diagnosis and the corrected BC table
# --------------------------------------------------------------------------- #
def op_diagnose(request, mixed):
    import torch
    context = request["_context"]
    device = _device(request)
    src, cfg = _source(context["model"])
    NL, NE, _ = _dims(cfg)
    dq = _quantizer(request, device)
    ranges = _ranges(request)
    out = {}
    for l in range(NL):
        w = src.layer(l, device, torch.float32, NE)
        for e in range(NE):
            for p in PROJ:
                W = w[p][e]
                energy = float((W.double() ** 2).sum())
                rel = {f: float(((dq.weight(W, f) - W).double() ** 2).sum() / energy) for f in ("int4", "int6", "int8")}
                absmax = W.abs().amax(1)
                n = _name(l, e, p)
                cov = context["coverage"][f"L{l}.E{e}"]
                out[n] = {"layer": l, "expert": e, "role": p, "routed_rows": cov["routed_rows"], "windows": cov["windows"],
                          "routing_weight_mean": cov["weight_mean"],
                          "channel_absmax_max_over_median": float(absmax.max() / absmax.median().clamp_min(1e-30)),
                          "weight_relative_quant_error": rel,
                          "input_range": ranges.get(n, {}).get("x"), "output_range": ranges.get(n, {}).get("y")}
        del w
    return {"sites": out, "definitions": {
        "routed_rows / windows": "calibration (token, top-k slot) pairs routed to the expert by the FP32 router, and the "
                                 "windows with such a pair; 0 = UNKNOWN coverage (not zero sensitivity)",
        "weight_relative_quant_error": "||Q_b(W) - W||^2 / ||W||^2, symmetric per-output-channel INT b, nearest",
        "channel_absmax_max_over_median": "outlier output channels of the projection",
        "input_range / output_range": "fixed INT activation ranges of the baseline quantizer"}}


class Timer:
    def __init__(self):
        self.t = {}

    def add(self, key, t0):
        self.t[key] = self.t.get(key, 0.0) + time.perf_counter() - t0


def build_table(src, cfg, toks_np, fm, dq, ranges, names, device, d2=None, log=print):
    """run_olmoe_proxy_refresh.build_table with the context's dimensions: forward with the working state's own
    routes (fm None: FP32), backward through the head and every layer with those routes fixed (quantized states:
    straight-through activation QDQ), per projection
       B[f] = sum_c Gc / d_in * d2_c[f],  Gc = sum_windows ((G_y^T X)^2) summed over inputs, d2_c = ||Q_f(W_c) - W_c||^2
       C[f] = sum over slots x, y of the mean-corrected gradient-weighted activation error at the fixed ranges."""
    import torch
    import torch.nn.functional as F
    import olmoe_common as oc
    from run_olmoe_fixed_route import head_ce
    from run_olmoe_proxy_refresh import act_map, experts_tap, ste_fn
    from run_olmoe_search_final import quantized_layer
    from run_native_bc_pipeline import QUANT
    NL, NE, K = _dims(cfg)
    nW, T = toks_np.shape
    tm = Timer()
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    toks = torch.from_numpy(toks_np).to(device)
    cos, sin = oc.rope(cfg, T, device, torch.float32)
    g = src.global_(device, torch.float32)
    searched = {}
    for n in names:
        l, e, p = n.split(".")
        searched.setdefault((int(l[1:]), int(e[1:])), []).append(p)
    STEQ = ste_fn()

    def weights(l):
        w = src.layer(l, device, torch.float32, NE)
        if fm is None:
            return w, w, None
        t0 = time.perf_counter()
        wq, hk = quantized_layer(w, fm, l, dq, _ranges_for(fm, ranges), NE)
        tm.add("quantize", t0)
        return w, wq, hk

    def layer_tap(w, h, idx, rw, act, cap=None):
        B_, T_, H = h.shape
        x = h + oc.attention(w, oc.rms(h, w["ln1"], cfg.rms_norm_eps), cfg, cos, sin)
        z = oc.rms(x, w["ln2"], cfg.rms_norm_eps).reshape(-1, H)
        if idx is None:
            idx, rw = oc.route(w, z, cfg)
        return x + experts_tap(w, z, idx, rw, act, cap, E=NE).view(B_, T_, H), idx, rw

    ids_rec, w_rec = np.zeros((nW, NL, T, K), np.int16), np.zeros((nW, NL, T, K), np.float32)
    routes, hs = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        h = F.embedding(toks, g["embed"])
        hs.append(h)
        for l in range(NL):
            _, wq, hk = weights(l)
            h, idx, rw = layer_tap(wq, h, None, None, act_map(hk))
            routes.append((idx, rw))
            hs.append(h)
            ids_rec[:, l] = idx.view(nW, T, K).to(torch.int16).cpu().numpy()
            w_rec[:, l] = rw.view(nW, T, K).cpu().numpy()
            del wq, hk
        ce_fwd = head_ce(g, h, toks, cfg).cpu().numpy().tolist()
    tm.add("forward_routing", t0)
    t0 = time.perf_counter()
    hT = hs[-1].clone().requires_grad_(True)
    ce_bwd = head_ce(g, hT, toks, cfg)
    ce_bwd.sum().backward()
    gn = hT.grad
    tm.add("backward_sensitivity", t0)
    if [float(x) for x in ce_bwd.detach().cpu().numpy()] != ce_fwd:
        raise RuntimeError("head CE differs between forward and backward")
    B_, C_, meta, observed, recompute = {}, {}, {}, {}, []
    d2_new = {}
    gfin = True
    for l in reversed(range(NL)):
        w, wq, hk = weights(l)
        cap = {}
        t0 = time.perf_counter()
        hi = hs[l].clone().requires_grad_(True)
        o, _, _ = layer_tap(wq, hi, routes[l][0], routes[l][1], act_map(hk, STEQ), cap)
        recompute.append(float((o.detach() - hs[l + 1]).abs().max()))
        o.backward(gn)
        gn = hi.grad
        gfin &= bool(torch.isfinite(gn).all())
        tm.add("backward_sensitivity", t0)
        with torch.no_grad():
            for e in range(NE):
                if (l, e) not in searched:
                    continue
                node = f"L{l}.E{e}"
                if e not in cap:
                    meta[node] = {"routed_rows": 0, "windows": 0}
                    continue
                c = cap[e]
                tok = c["tok"]
                win = tok // T
                wins = sorted(set(win.tolist()))
                n = len(tok)
                meta[node] = {"routed_rows": int(n), "windows": len(wins)}
                taps = {"gate_proj": (c["xg"], c["zg"], ("x", c["xe"]), ("y", c["zg"])),
                        "up_proj": (c["xu"], c["zu"], ("x", c["xe"]), ("y", c["zu"])),
                        "down_proj": (c["hd"], c["zd"], ("x", c["h"]), ("y", c["zd"]))}
                for p in searched[(l, e)]:
                    name = _name(l, e, p)
                    xin, zout, sx, sy = taps[p]
                    t0 = time.perf_counter()
                    GY, X = zout.grad, xin.detach()
                    Gc = torch.zeros(GY.shape[1], dtype=torch.float64, device=device)
                    for k in wins:
                        m = win == k
                        Gc += ((GY[m].double().t() @ X[m].double()) ** 2).sum(1)
                    gfin &= bool(torch.isfinite(Gc).all())
                    tm.add("backward_sensitivity", t0)
                    if d2 is None or name not in d2:
                        t0 = time.perf_counter()
                        W = w[p][e]                                    # the FP32 checkpoint weight
                        d2_new[name] = {f: ((dq.weight(W, f) - W).double() ** 2).sum(1).cpu().numpy() for f in QUANT}
                        dd = d2_new[name]
                        tm.add("weight_error", t0)
                    else:
                        dd = d2[name]
                    B_[name] = {"fp32": 0.0, **{f: float((Gc.cpu().numpy() / X.shape[1] * dd[f]).sum()) for f in QUANT}}
                    observed[name] = {s: [float(t.detach().min()), float(t.detach().max())] for s, t in (sx, sy)}
                    t0 = time.perf_counter()
                    gstats = {}
                    for s, t in (sx, sy):
                        gt = t.grad.double()
                        gstats[s] = (t.detach(), (gt ** 2).sum(0),
                                     torch.stack([gt[win == k].sum(0) for k in wins]).pow(2).sum(0))
                        gfin &= bool(torch.isfinite(gstats[s][1]).all())
                    C_[name] = {"fp32": 0.0}
                    have = ranges.get(name, {})
                    for f in QUANT:
                        if f.startswith("int") and not all(s in have for s in ("x", "y")):
                            C_[name][f] = math.nan              # no fixed range: unknown, never zero
                            continue
                        cc = 0.0
                        for s in ("x", "y"):
                            t, G2, GS = gstats[s]
                            err = (dq.act(t, f, have.get(s)) - t).double()
                            mu = err.sum(0) / n
                            cc += float((G2 / n * ((err ** 2).sum(0) - n * mu ** 2)).sum() + (GS * mu ** 2).sum())
                        C_[name][f] = cc
                    tm.add("act_error", t0)
        del w, wq, hk, cap
        if log:
            log(f"layer {l} ({sum(tm.t.values()):.0f}s)")
    unranged = {n for n in C_ if not all(s in ranges.get(n, {}) for s in ("x", "y"))}
    nonfinite = [(n, f) for t in (B_, C_) for n, r in t.items() for f, v in r.items() if not math.isfinite(v)
                 and not (t is C_ and n in unranged and f.startswith("int"))]
    peak_gpu = torch.cuda.max_memory_allocated() / 2 ** 30 if device != "cpu" else None
    return {"B": B_, "C": C_, "meta": meta, "observed_ranges": observed, "int_activation_without_ranges": sorted(unranged), "routes": {"ids": ids_rec, "weights": w_rec},
            "ce_forward": ce_fwd, "recompute_max_abs": max(recompute), "grads_finite": gfin, "nonfinite": nonfinite,
            "timers": tm.t, "peak_gpu_gb": peak_gpu}, d2_new


def _d2_cache(request):
    key = request["_context"]["model"]["checkpoint_hashes"]
    key = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return Path(request.get("cache_dir") or request["work_dir"]) / f"weight_error_d2_{key}.npz"


def _load_d2(path):
    if not path.exists():
        return None
    z = np.load(path)
    d2 = {}
    for k in z.files:
        n, f = k.split("|")
        d2.setdefault(n, {})[f] = z[k]
    return d2


def _table_result(request, res, d2_new, names, route_context):
    if d2_new:
        path = _d2_cache(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        old = _load_d2(path) or {}
        old.update(d2_new)
        np.savez(path, **{f"{n}|{f}": v for n, d in old.items() for f, v in d.items()})
    work = Path(request["work_dir"])
    np.savez(work / "calibration_routes.npz", **res["routes"])
    unknown = sorted(n for n in names if n not in res["B"])
    clean = lambda row: {f: (float(v) if math.isfinite(v) else None) for f, v in row.items()}   # noqa: E731
    return {"B": {n: clean(r) for n, r in res["B"].items()}, "C": {n: clean(r) for n, r in res["C"].items()},
            "meta": res["meta"], "unknown_coverage": unknown, "route_context": route_context,
            "calibration_routes": str(work / "calibration_routes.npz"),
            "checks": {"grads_finite": res["grads_finite"], "nonfinite": len(res["nonfinite"]),
                       "recompute_max_abs": res["recompute_max_abs"]},
            "timing": {**res["timers"], "peak_gpu_gb": res["peak_gpu_gb"]}}


def op_bc(request, mixed):
    import torch  # noqa: F401
    context = request["_context"]
    device = _device(request)
    src, cfg = _source(context["model"])
    dq = _quantizer(request, device)
    ranges = _ranges(request)
    toks = _tokens(request, "calibration")[: int(request["calibration_samples"])]
    names = [s["name"] for s in context["sites"] if s["searched"]]
    res, d2 = build_table(src, cfg, toks, None, dq, ranges, names, device, d2=_load_d2(_d2_cache(request)))
    fp32 = dict(np.load(Path(request["context_dir"]) / "calibration_routes_fp32.npz"))
    n = len(toks)
    same = bool(n == len(fp32["ids"]) and np.array_equal(res["routes"]["ids"], fp32["ids"]) and
                np.array_equal(res["routes"]["weights"], fp32["weights"]))
    own = route_hash(res["routes"])
    out = _table_result(request, res, d2, names, {
        "mode": "FIXED_REFERENCE", "working_state": "FP32", "routes_sha256": own,
        # the experiment's reference routes only when this pass reproduced them exactly
        "reference_routes_sha256": route_hash(fp32) if same else f"own:{own}",
        "equal_to_context_fp32_calibration_routes": same})
    out["checks"]["observed_ranges_equal_fixed"] = all(res["observed_ranges"][n] == ranges[n] for n in res["observed_ranges"]
                                                       if n in ranges)
    if request.get("reference_table"):
        ref = _read(request["reference_table"])
        rel = {k: [abs(out[k][n][f] - ref[k][n][f]) / max(abs(ref[k][n][f]), 1e-30) for n in out[k] if n in ref[k]
                   for f in out[k][n] if f != "fp32" and out[k][n][f] is not None and ref[k][n].get(f) is not None]
               for k in ("B", "C")}
        out["reference_check"] = {k: {"max_rel": float(max(v)), "median_rel": float(np.median(v)), "entries": len(v)}
                                  for k, v in rel.items()} | {"table": request["reference_table"]}
    return out


def op_refresh(request, mixed):
    context = request["_context"]
    manifest = _manifest(request, mixed)              # before any model work
    device = _device(request)
    src, cfg = _source(context["model"])
    dq = _quantizer(request, device)
    ranges = _ranges(request)
    toks = _tokens(request, "calibration")[: int(request["calibration_samples"])]
    names = [s["name"] for s in context["sites"] if s["searched"]]
    res, d2 = build_table(src, cfg, toks, manifest["config"], dq, ranges, names, device,
                          d2=_load_d2(_d2_cache(request)))
    fp32 = dict(np.load(Path(request["context_dir"]) / "calibration_routes_fp32.npz"))
    n = len(toks)
    changed = float(np.mean((np.sort(res["routes"]["ids"], -1) != np.sort(fp32["ids"][:n], -1)).any(-1)))
    return _table_result(request, res, d2, names, {
        "mode": "DYNAMIC_SELF_FORWARD_FIXED_BACKWARD", "working_state": manifest["candidate_id"],
        "reference_routes_sha256": route_hash(fp32),
        "manifest_sha256": request["manifest_sha256"], "routes_sha256": route_hash(res["routes"]),
        "positions_with_changed_set_vs_fp32": changed, "policy": STE_POLICY})


# --------------------------------------------------------------------------- #
# execution artifact, evaluation
# --------------------------------------------------------------------------- #
def _code_hashes(mixed):
    files = [HERE / "moe_worker.py"] + [mixed / f for f in ("olmoe_common.py", "run_olmoe_search_final.py",
                                                           "run_olmoe_multipoint.py", "qwen3_swiglu_common.py",
                                                           "run_olmoe_fixed_route.py", "run_olmoe_proxy_refresh.py")]
    return {p.name: _sha(p) for p in files}


def _manifest(request, mixed):
    """The verified QDQ manifest, and everything it was verified with must still hold: the context (digest of its
    context.json), the checkpoint shards (hashes, checked at the op's start), the ranges file, the code and the route
    policy. A manifest is never run against other inputs than it names."""
    path = Path(request["manifest"])
    if _sha(path) != request["manifest_sha256"]:
        raise RuntimeError("the QDQ manifest changed after it was verified")
    m = _read(path)
    ctx = Path(request["context_dir"])
    problems = []
    if m.get("context_sha256") != _sha(ctx / "context.json"):
        problems.append("context")
    if m["checkpoint"]["hashes"] != request["_context"]["model"]["checkpoint_hashes"] or \
            Path(m["checkpoint"]["model_dir"]).resolve() != Path(request["_context"]["model"]["model_dir"]).resolve():
        problems.append("checkpoint")
    if Path(m["ranges"]["path"]).resolve() != (ctx / "ranges.json").resolve() or \
            _sha(ctx / "ranges.json") != m["ranges"]["sha256"]:
        problems.append("ranges")
    if m.get("code_sha256") != _code_hashes(mixed):
        problems.append("code")
    if m.get("route_policy") != "DYNAMIC_SELF":
        problems.append("route policy")
    if problems:
        raise RuntimeError(f"the QDQ manifest does not match the current {', '.join(problems)}; compile again")
    return m


CHECKPOINT_OPS = {"m0_checks", "diagnose", "bc", "refresh", "compile", "evaluate", "fixed_route_eval"}


def _verify_checkpoint(request):
    """Before a tool reads the checkpoint: every shard / config file against the context's recorded hashes."""
    from lm_worker import _verify_file
    model = request["_context"]["model"]
    for name, digest in model["checkpoint_hashes"].items():
        _verify_file(Path(model["model_dir"]) / name, digest, request.get("cache_dir"))


def _ranges_for(fm, ranges):
    """The ranges quantized_layer reads for every non-FP32 activation: INT formats need the recorded ones (their
    absence is an error), posit / half formats ignore them (None)."""
    out = dict(ranges)
    for key, f in fm.items():
        if f["a"] == "fp32":
            continue
        have = ranges.get(key, {})
        if f["a"].startswith("int"):
            if not all(s in have for s in ("x", "y")):
                raise ValueError(f"{key}: {f['a']} activations need ranges")
        else:
            out[key] = {"x": have.get("x"), "y": have.get("y")}
    return out


def _config_checks(fm, context, ranges, dq):
    m = context["model"]
    allk = {_name(l, e, p) for l in range(m["num_hidden_layers"]) for e in range(m["num_experts"]) for p in PROJ}
    bad = sorted(k for k, v in fm.items() if v.get("w") not in WEIGHT_OK or v.get("a") not in ACT_OK)
    no_ranges = sorted(k for k, v in fm.items() if v["a"].startswith("int")
                       and not all(s in ranges.get(k, {}) for s in ("x", "y")))
    posit = {v[s] for v in fm.values() for s in ("w", "a") if v[s].startswith("p")} - set(dq.dev.posit)
    res = {"entries": len(fm), "expert_projections": len(allk), "missing": len(allk - set(fm)),
           "unknown_keys": sorted(set(fm) - allk), "unsupported_formats": bad, "int_activations_without_ranges": no_ranges,
           "posit_luts_missing": sorted(posit)}
    res["pass"] = not (res["missing"] or res["unknown_keys"] or bad or no_ranges or posit)
    return res


def op_compile(request, mixed):
    import torch
    context = request["_context"]
    device = _device(request)
    work = Path(request["work_dir"])
    dq = _quantizer(request, device)
    ranges = _ranges(request)
    fm = request["formats"]
    checks = _config_checks(fm, context, ranges, dq)
    ctx = Path(request["context_dir"])
    manifest = {"schema": MANIFEST_SCHEMA, "backend": "TORCH_STREAMED_QDQ", "candidate_id": request["candidate_id"],
                "context_sha256": _sha(ctx / "context.json"),
                "checkpoint": {"model_dir": context["model"]["model_dir"], "hashes": context["model"]["checkpoint_hashes"]},
                "config": fm, "config_sha256": hashlib.sha256(json.dumps(fm, sort_keys=True).encode()).hexdigest(),
                "quantizer": {"semantics": context["model"]["quantizer_semantics"],
                              "weights": "DevQuant: symmetric per-output-channel INT (float32 division, float64 "
                                         "round-half-away), Universal posit LUTs, f16 / bf16 casts",
                              "activations": "corrected affine INT QDQ at the fixed ranges (device tensor scale / "
                                             "zero-point), posit LUTs, f16 / bf16 casts", "corrected": True},
                "ranges": {"path": str(ctx / "ranges.json"), "sha256": _sha(ctx / "ranges.json")},
                "route_policy": "DYNAMIC_SELF", "router": "FP32 softmax, top-k, routing weights not renormalized",
                "non_expert": context["fixed_outside_scope"]["non_expert_precision"],
                "code_sha256": _code_hashes(mixed), "torch": torch.__version__, "device_verified": device}
    path = work / "qdq_manifest.json"
    _write(path, manifest)
    smoke = {"windows": 1, "finite_nll": False}
    hooks_ok = False
    if checks["pass"]:
        toks = _tokens(request, "calibration")[:1]
        src, cfg = _source(context["model"])
        r = forward(src, cfg, toks, fm, dq, ranges, device, log=None)
        expected = 2 * sum(1 for v in fm.values() if v["a"] != "fp32")
        hooks_ok = (r["audit"]["activation_hooks"] == expected and r["audit"]["router_untouched"]
                    and r["audit"]["hook_keys_are_expert_projections"])
        metrics, _, _ = _metrics(r["ce"], toks.shape[1])
        smoke = {"windows": 1, "finite_nll": bool(np.isfinite(r["ce"]).all()), "nll": metrics["nll"],
                 "route_mode": "DYNAMIC_SELF", "activation_hooks": r["audit"]["activation_hooks"],
                 "expected_hooks": expected, "seconds": r["seconds"]}
    return {"verified": bool(checks["pass"] and smoke["finite_nll"] and hooks_ok), "manifest": str(path),
            "manifest_sha256": _sha(path), "config_checks": checks, "smoke": smoke,
            "artifact_note": "QDQ simulation manifest (FP32 compute with quantize-dequantize); no low-bit kernels"}


def _routing_audit(rec, ref):
    """Per layer: share of token positions whose selected expert set differs from the FP32 model's, mean overlap of
    the two top-k sets, and the mean top-k routing-weight sum (candidate vs FP32)."""
    nW, NL, T, K = rec["ids"].shape
    out = []
    for l in range(NL):
        a, b = rec["ids"][:, l].reshape(-1, K).astype(np.int64), ref["ids"][:, l].reshape(-1, K).astype(np.int64)
        sa, sb = np.sort(a, 1), np.sort(b, 1)
        overlap = np.array([len(set(x) & set(y)) for x, y in zip(a, b)]) / K
        out.append({"layer": l, "positions_with_changed_set": float(np.mean((sa != sb).any(1))),
                    "mean_overlap": float(overlap.mean()),
                    "weight_sum_mean": float(rec["weights"][:, l].sum(-1).mean()),
                    "weight_sum_mean_fp32": float(ref["weights"][:, l].sum(-1).mean())})
    return {"per_layer": out, "positions_with_changed_set_mean": float(np.mean([r["positions_with_changed_set"] for r in out])),
            "mean_overlap": float(np.mean([r["mean_overlap"] for r in out]))}


def _dispatch(rec, fm, context):
    """Actual expert dispatch of the evaluated windows, per window: BOPs of the searched projections at their formats
    next to the calibration proxy the caps used (also per calibration window), and the dispatch to UNKNOWN-coverage
    experts (zero calibration coverage is not zero use)."""
    bits = {"int4": 4, "int5": 5, "int6": 6, "int7": 7, "int8": 8, "p4e1": 4, "p6e1": 6, "p8e1": 8, "f16": 16,
            "bf16": 16, "fp32": 32}
    nW, NL, T, K = rec["ids"].shape
    n_cal = context["datasets"]["calibration"]["windows"] if "windows" in context["datasets"]["calibration"] else None
    counts = np.zeros((NL, context["model"]["num_experts"]), np.int64)
    for l in range(NL):
        counts[l] = np.bincount(rec["ids"][:, l].reshape(-1).astype(np.int64), minlength=counts.shape[1])
    searched = proxy = unknown = 0.0
    unknown_rows, unknown_used = 0, 0
    for s in context["sites"]:
        f = fm[s["name"]]
        rows = int(counts[s["layer"], s["expert"]])
        b = s["elements"] * rows * bits[f["w"]] * bits[f["a"]]
        if s["searched"]:
            searched += b
            proxy += s["macs_proxy"] * bits[f["w"]] * bits[f["a"]]
        else:
            unknown += b
            unknown_rows += rows
            unknown_used += rows > 0
    per_cal = proxy / n_cal if n_cal else None
    return {"windows": int(nW), "calibration_windows": n_cal,
            "bops_searched_per_window": searched / nW, "bops_proxy_per_calibration_window": per_cal,
            "searched_actual_over_proxy": (searched / nW) / per_cal if per_cal else None,
            "bops_unknown_coverage_per_window": unknown / nW,
            "unknown_coverage_projections_dispatched": unknown_used, "unknown_coverage_routed_rows": unknown_rows,
            "routed_rows_total": int(counts.sum())}


def op_evaluate(request, mixed):
    context = request["_context"]
    manifest = _manifest(request, mixed)              # before any model work
    device = _device(request)
    src, cfg = _source(context["model"])
    dq = _quantizer(request, device)
    ranges = _ranges(request)
    split = request["split"]
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    toks = _tokens(request, split)
    r = forward(src, cfg, toks, manifest["config"], dq, ranges, device, record=True, log=None)
    if not np.isfinite(r["ce"]).all():
        raise RuntimeError("non-finite NLL")
    ref = np.load(Path(request["context_dir"]) / f"{split}_routes_fp32.npz")
    metrics, se, targets = _metrics(r["ce"], toks.shape[1])
    work = Path(request["work_dir"])
    np.savez_compressed(work / "per_window.npz", ce=r["ce"], count=np.full(len(toks), toks.shape[1] - 1))
    np.savez_compressed(work / "routes.npz", **r["routes"])
    return {"split": split, "n": int(len(toks)), "targets": targets, "metrics": metrics, "standard_errors": se,
            "route_mode": "DYNAMIC_SELF", "routing_audit": _routing_audit(r["routes"], ref),
            "dispatch": _dispatch(r["routes"], manifest["config"], context), "execution_audit": r["audit"],
            "seconds": r["seconds"], "per_window": str(work / "per_window.npz")}


def op_fixed_route_eval(request, mixed):
    context = request["_context"]
    manifest = _manifest(request, mixed)              # before any model work
    device = _device(request)
    src, cfg = _source(context["model"])
    dq = _quantizer(request, device)
    ranges = _ranges(request)
    toks = _tokens(request, "validation")
    ref = dict(np.load(Path(request["context_dir"]) / "validation_routes_fp32.npz"))
    r = forward(src, cfg, toks, manifest["config"], dq, ranges, device, routes=routes_to_device(ref, device), log=None)
    metrics, se, targets = _metrics(r["ce"], toks.shape[1])
    np.savez_compressed(Path(request["work_dir"]) / "per_window.npz", ce=r["ce"])
    return {"split": "validation", "n": int(len(toks)), "targets": targets, "metrics": metrics, "standard_errors": se,
            "route_mode": "FIXED_REFERENCE", "routes_sha256": route_hash(ref), "seconds": r["seconds"],
            "per_window_ce": r["ce"].tolist()}


OPS = {"draw_articles": op_draw_articles, "prepare_moe_context": op_prepare_moe_context, "m0_checks": op_m0_checks, "diagnose": op_diagnose, "bc": op_bc,
       "refresh": op_refresh, "compile": op_compile, "evaluate": op_evaluate, "fixed_route_eval": op_fixed_route_eval}


def main():
    request_path, response_path = sys.argv[1:3]
    request = _read(request_path)
    started = time.perf_counter()
    try:
        mixed = _setup(request)
        if request["op"] in CHECKPOINT_OPS:
            _verify_checkpoint(request)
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
