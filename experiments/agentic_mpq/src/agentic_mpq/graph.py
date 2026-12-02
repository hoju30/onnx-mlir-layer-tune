"""Dependency-free QHHG extraction and conservative architecture matching.

``build_graph`` accepts a JSON model with ``nodes`` (ONNX-style ``name``,
``op_type``, ``input``, ``output``, optional ``domain``/``attributes``),
``inputs``, ``outputs``, ``initializers`` and optional ``value_info``. Value
declarations are names or dictionaries with ``name``, ``dtype`` and ``shape``.
Unknown dimensions remain ``None`` or symbolic strings. Nested control flow
is reported unsupported, never flattened into the enclosing graph.

``load_onnx_graph`` converts an actual ModelProto using the optional ``onnx``
package. It does not load external tensor data or import NumPy directly.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
import heapq
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote


class GraphError(ValueError):
    """Invalid source graph, with a machine-readable error code."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def _hash(value: Any) -> str:
    return "sha256:" + hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _id(kind: str, scope: str, name: str) -> str:
    return f"{kind}:{quote(scope, safe='')}:{quote(name, safe='')}"


def _declarations(items: list[Any], kind: str) -> dict[str, dict[str, Any]]:
    result = {}
    for item in items:
        decl = {"name": item} if isinstance(item, str) else dict(item)
        name = decl.get("name")
        if not isinstance(name, str) or not name:
            raise GraphError("INVALID_VALUE", f"{kind} requires a nonempty name")
        if name in result:
            raise GraphError("DUPLICATE_DECLARATION", f"duplicate {kind}: {name}")
        shape = decl.get("shape")
        if shape is not None and not isinstance(shape, list):
            raise GraphError("INVALID_SHAPE", f"shape for {name} must be a list or null")
        if shape is not None and any(
            not (d is None or isinstance(d, str) or (type(d) is int and d >= 0))
            for d in shape
        ):
            raise GraphError("INVALID_SHAPE", f"invalid dimension for {name}")
        result[name] = decl
    return result


def build_graph(model: dict[str, Any]) -> dict[str, Any]:
    """Validate a source graph and return a serializable ``qhhg/0.2`` artifact.

    Names are scoped and percent-escaped; named outputs determine operator IDs,
    making normal operator IDs independent of source node list order. A JSON
    hash covers the supplied representation. For ONNX, the loader separately
    labels whether the hash includes external weight content.
    """
    if not isinstance(model, dict):
        raise GraphError("INVALID_MODEL", "model must be an object")
    source = model.get("graph", model)
    if not isinstance(source, dict):
        raise GraphError("INVALID_MODEL", "graph must be an object")
    scope = source.get("scope", "main")
    if not isinstance(scope, str) or not scope:
        raise GraphError("INVALID_SCOPE", "scope must be a nonempty string")
    inputs = _declarations(source.get("inputs", []), "input")
    outputs = _declarations(source.get("outputs", []), "output")
    initializers = _declarations(source.get("initializers", []), "initializer")
    info = _declarations(source.get("value_info", []), "value_info")
    metadata = {**info, **inputs, **outputs, **initializers}
    ops: list[dict[str, Any]] = []
    producers: dict[str, str] = {}
    source_mapping: dict[str, dict[str, Any]] = {}
    used_op_ids = set()
    signature_occurrences: dict[str, int] = defaultdict(int)
    warnings: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    declared_sources = set(inputs) | set(initializers)
    node_list = source.get("nodes", [])
    if not isinstance(node_list, list):
        raise GraphError("INVALID_MODEL", "nodes must be a list")
    for index, raw in enumerate(node_list):
        if not isinstance(raw, dict) or not isinstance(raw.get("op_type"), str):
            raise GraphError("INVALID_OPERATOR", f"node {index} requires op_type")
        op_inputs = raw.get("input", raw.get("inputs", []))
        op_outputs = raw.get("output", raw.get("outputs", []))
        if (not isinstance(op_inputs, list) or not isinstance(op_outputs, list)
                or any(not isinstance(v, str) for v in op_inputs + op_outputs)):
            raise GraphError("INVALID_OPERATOR", f"node {index} input/output must be name lists")
        primary = next((v for v in op_outputs if v), None)
        if primary is None:
            signature = _hash(raw)
            occurrence = signature_occurrences[signature]
            signature_occurrences[signature] += 1
            primary = f"{raw.get('name') or raw['op_type']}@{signature[7:19]}@{occurrence}"
        op_id = _id("op", scope, primary)
        if op_id in used_op_ids:
            raise GraphError("DUPLICATE_PRODUCER", f"multiple nodes produce {primary}")
        used_op_ids.add(op_id)
        op = {"id": op_id, "kind": "OP", "name": raw.get("name", ""),
              "op_type": raw["op_type"], "domain": raw.get("domain", ""),
              "opset": model.get("opsets", {"": 18}).get(raw.get("domain", "")),
              "inputs": list(op_inputs), "outputs": list(op_outputs),
              "attributes": deepcopy(raw.get("attributes", {})), "block_ids": [],
              "source_ref": f"onnx:{scope}:node:{index}"}
        ops.append(op)
        source_mapping[op_id] = {"scope": scope, "node_index": index,
                                 "node_name": raw.get("name", ""), "outputs": list(op_outputs)}
        for name in op_outputs:
            if not name:
                continue
            if name in producers or name in declared_sources:
                raise GraphError("DUPLICATE_PRODUCER", f"multiple definitions for {name}")
            producers[name] = op_id
        if op["op_type"] in {"If", "Loop", "Scan"}:
            unsupported.append({"op_id": op_id, "status": "UNSUPPORTED_PATTERN",
                                "reason": "NESTED_CONTROL_FLOW_NOT_EXTRACTED"})
        elif op["domain"] not in {"", "ai.onnx"}:
            unsupported.append({"op_id": op_id, "status": "UNSUPPORTED_PATTERN",
                                "reason": "CUSTOM_OPERATOR_SEMANTICS_UNKNOWN"})

    all_values = declared_sources | set(producers)
    for op in ops:
        for name in op["inputs"]:
            if name and name not in all_values:
                raise GraphError("DANGLING_REFERENCE", f"{op['id']} consumes unknown value {name}")
    for name in outputs:
        if name not in all_values:
            raise GraphError("DANGLING_OUTPUT", f"graph output {name} is not defined")

    by_op = {op["id"]: op for op in ops}
    dependencies = {op["id"]: {producers[v] for v in op["inputs"] if v in producers} for op in ops}
    dependents: dict[str, set[str]] = defaultdict(set)
    remaining = {key: len(value) for key, value in dependencies.items()}
    for target, deps in dependencies.items():
        for dep in deps:
            dependents[dep].add(target)
    ready = [key for key, count in remaining.items() if count == 0]
    heapq.heapify(ready)
    topological = []
    while ready:
        current = heapq.heappop(ready)
        topological.append(current)
        for target in sorted(dependents[current]):
            remaining[target] -= 1
            if remaining[target] == 0:
                heapq.heappush(ready, target)
    if len(topological) != len(ops):
        raise GraphError("CYCLIC_GRAPH", "operator dependencies contain a cycle")
    source_order = {op["id"]: i for i, op in enumerate(ops)}
    source_topological = all(source_order[dep] < source_order[target]
                             for target, deps in dependencies.items() for dep in deps)
    if not source_topological:
        warnings.append({"code": "SOURCE_NODE_ORDER_NOT_TOPOLOGICAL"})

    values: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    sites = []
    for name in sorted(all_values):
        decl = metadata.get(name, {})
        is_initializer = name in initializers
        value_id = _id("initializer" if is_initializer else "tensor", scope, name)
        value = {"id": value_id, "kind": "INITIALIZER" if is_initializer else "TENSOR",
                 "value_name": name, "dtype": decl.get("dtype"), "shape": decl.get("shape"),
                 "producer_id": producers.get(name), "consumer_ids": [],
                 "is_graph_input": name in inputs, "is_graph_output": name in outputs}
        if is_initializer:
            value["tensor_role"] = "UNKNOWN"
        values[name] = value
        source_mapping[value_id] = {"scope": scope, "value_name": name,
                                   "source_kind": value["kind"]}
        if value["shape"] is None:
            warnings.append({"code": "UNKNOWN_SHAPE", "target_id": value_id})
        if not is_initializer:
            sites.append({"id": _id("site", scope, name), "tensor_id": value_id,
                          "tensor_role": "activation", "value_name": name})
    for op in ops:
        for index, name in enumerate(op["inputs"]):
            if not name:
                continue
            values[name]["consumer_ids"].append(op["id"])
            edges.append({"type": "CONSUMES", "from": values[name]["id"],
                          "to": op["id"], "input_index": index})
            if name in initializers and op["op_type"] in {"Conv", "MatMul", "Gemm"}:
                if index == 1:
                    values[name]["tensor_role"] = "WEIGHT"
                elif index == 2 and values[name]["tensor_role"] == "UNKNOWN":
                    values[name]["tensor_role"] = "BIAS"
        for index, name in enumerate(op["outputs"]):
            if name:
                edges.append({"type": "PRODUCES", "from": op["id"],
                              "to": values[name]["id"], "output_index": index})
    for name, value in values.items():
        value["consumer_ids"] = sorted(set(value["consumer_ids"]))
        if value.get("tensor_role") == "WEIGHT":
            sites.append({"id": _id("site", scope, name), "tensor_id": value["id"],
                          "tensor_role": "weight", "value_name": name})
    for target, deps in sorted(dependencies.items()):
        for dep in sorted(deps):
            edges.append({"type": "DATA_DEPENDS_ON", "from": target, "to": dep})

    patterns, candidates = _patterns(scope, ops, values, producers, by_op, initializers)
    for block in patterns:
        for op_id in block["member_op_ids"]:
            by_op[op_id]["block_ids"].append(block["id"])
            edges.append({"type": "BELONGS_TO", "from": op_id, "to": block["id"],
                          "member_role": block.get("roles", {}).get(op_id, "member")})
    model_hash = model.get("model_hash") or _hash(model)
    model_id = model.get("model_id", source.get("name", "unnamed_model"))
    model_node = {"id": _id("model", scope, str(model_id)), "kind": "MODEL",
                  "model_hash": model_hash, "graph_version": "g-" + _hash(source)[7:23]}
    for node in ops + patterns:
        edges.append({"type": "BELONGS_TO", "from": node["id"], "to": model_node["id"],
                      "member_role": "operator" if node["kind"] == "OP" else "block"})
    return {"schema_version": "qhhg/0.2", "model_id": model_id,
            "model_hash": model_hash,
            "model_hash_scope": model.get("model_hash_scope", "SUPPLIED_JSON_REPRESENTATION"),
            "graph_version": model_node["graph_version"], "source_ir": model.get("source_ir", "ONNX_JSON"),
            "opsets": model.get("opsets", {"": 18}),
            "nodes": [model_node] + [by_op[k] for k in topological] + list(values.values()) + patterns,
            "edges": edges, "quantization_sites": sorted(sites, key=lambda x: x["id"]),
            "source_mapping": source_mapping, "interaction_candidates": candidates,
            "pattern_report": {"patterns": patterns, "unsupported": unsupported,
                               "supported_patterns": ["RESIDUAL", "SWIGLU"]},
            "validation": {"status": "VALID", "source_topological_order": source_topological,
                           "topological_op_ids": topological, "warnings": warnings},
            "annotations": {}}


def _patterns(scope, ops, values, producers, by_op, initializers):
    blocks = []
    candidates = []

    def producer(name):
        op = by_op.get(producers.get(name))
        return op if op and op["domain"] in {"", "ai.onnx"} else None

    def ancestors(name):
        seen, pending = set(), [name]
        while pending:
            current = pending.pop()
            if current in seen or current in initializers:
                continue
            seen.add(current)
            op = producer(current)
            if op:
                pending.extend(v for v in op["inputs"] if v)
        return seen

    def known_equal_shape(a, b):
        sa, sb = values[a]["shape"], values[b]["shape"]
        return (sa is not None and sb is not None and sa == sb
                and all(d is not None for d in sa))

    def add_block(kind, anchor, members, roles, site_names, status="VERIFIED", reason=None):
        block_id = _id("block", scope, f"{kind.lower()}:{anchor}")
        member_ids = set(members)
        entries = {v for op_id in member_ids for v in by_op[op_id]["inputs"]
                   if v and v not in initializers and producers.get(v) not in member_ids}
        exits = {v for op_id in member_ids for v in by_op[op_id]["outputs"] if v
                 and (values[v]["is_graph_output"]
                      or any(c not in member_ids for c in values[v]["consumer_ids"]))}
        block = {"id": block_id, "kind": "BLOCK", "pattern_type": kind,
                 "member_op_ids": sorted(member_ids), "match_status": status,
                 "entry_tensors": sorted(values[v]["id"] for v in entries),
                 "exit_tensors": sorted(values[v]["id"] for v in exits),
                 "roles": roles, "reason_codes": reason or []}
        blocks.append(block)
        if len(site_names) == 2:
            candidates.append({"site_a": _id("site", scope, site_names[0]),
                               "site_b": _id("site", scope, site_names[1]),
                               "risk_type": "BRANCH_MERGE" if kind == "RESIDUAL" else "NONLINEAR_BRANCH",
                               "status": "CANDIDATE", "evidence_refs": [block_id]})

    for op in ops:
        if op["domain"] not in {"", "ai.onnx"} or op["op_type"] != "Add" or len(op["inputs"]) != 2:
            continue
        a, b = op["inputs"]
        if not a or not b or a in initializers or b in initializers or a == b:
            continue
        aa, ab = ancestors(a), ancestors(b)
        # A literal skip must be on the transformed branch's dependency path.
        # General parallel merges are intentionally not called residual blocks.
        if a in ab:
            skip, main = a, b
        elif b in aa:
            skip, main = b, a
        else:
            continue
        main_op = producer(main)
        if not main_op:
            continue
        weighted = any(producer(v) and producer(v)["op_type"] in {"Conv", "MatMul", "Gemm"}
                       for v in ancestors(main) - ancestors(skip))
        if not weighted:
            continue
        status = "VERIFIED" if known_equal_shape(a, b) else "PARTIAL"
        members = [op["id"]] + [producers[v] for v in ancestors(main) - ancestors(skip)
                                if v in producers]
        add_block("RESIDUAL", op["outputs"][0], members,
                  {op["id"]: "merge", main_op["id"]: "main"}, [a, b], status,
                  [] if status == "VERIFIED" else ["SHAPE_EQUALITY_NOT_ESTABLISHED"])

    def projection(name):
        op = producer(name)
        return (op if op and op["op_type"] in {"MatMul", "Gemm"}
                and len(op["inputs"]) >= 2 and op["inputs"][1] in initializers else None)

    def silu(name):
        activation = producer(name)
        if activation is None:
            return None
        if activation["op_type"] in {"SiLU", "Silu"} and activation["inputs"]:
            gate_name = activation["inputs"][0]
            gate = projection(gate_name)
            return (gate_name, gate, [activation["id"]]) if gate else None
        if activation["op_type"] != "Mul" or len(activation["inputs"]) != 2:
            return None
        left, right = activation["inputs"]
        for sigmoid_name, gate_name in [(left, right), (right, left)]:
            sigmoid = producer(sigmoid_name)
            gate = projection(gate_name)
            if (sigmoid and sigmoid["op_type"] == "Sigmoid"
                    and sigmoid["inputs"] == [gate_name] and gate):
                return gate_name, gate, [sigmoid["id"], activation["id"]]
        return None

    for down in ops:
        if down["domain"] not in {"", "ai.onnx"} or down["op_type"] not in {"MatMul", "Gemm"}:
            continue
        if len(down["inputs"]) < 2 or down["inputs"][1] not in initializers:
            continue
        merge = producer(down["inputs"][0])
        if not merge or merge["op_type"] != "Mul" or len(merge["inputs"]) != 2:
            continue
        for gate_act_name, up_name in [merge["inputs"], list(reversed(merge["inputs"]))]:
            gate_info, up = silu(gate_act_name), projection(up_name)
            if not gate_info or not up:
                continue
            gate_name, gate, activation_ids = gate_info
            if gate["id"] == up["id"] or gate["inputs"][0] != up["inputs"][0]:
                continue
            status = "VERIFIED" if known_equal_shape(gate_name, up_name) else "PARTIAL"
            roles = {gate["id"]: "gate", up["id"]: "up", down["id"]: "down",
                     merge["id"]: "multiply"}
            members = [gate["id"], up["id"], down["id"], merge["id"]] + activation_ids
            add_block("SWIGLU", down["outputs"][0], members, roles, [gate_name, up_name], status,
                      [] if status == "VERIFIED" else ["SHAPE_EQUALITY_NOT_ESTABLISHED"])
            break
    return blocks, candidates


def annotate_stats(graph: dict[str, Any], statistics: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a copy with validated, versioned tensor/site annotations.

    Every record requires ``target_id``, ``sample_set_id``, ``transform_version``,
    ``stats_version`` and explicit ``axis`` (``None`` means per-tensor). An
    optional ``graph_version`` must match. Numerical values stay in the record;
    this function does not infer risk or fabricate measured interactions.
    """
    result = deepcopy(graph)
    targets = {node["id"]: node for node in result["nodes"] if node["kind"] in {"TENSOR", "INITIALIZER"}}
    for site in result["quantization_sites"]:
        targets[site["id"]] = targets[site["tensor_id"]]
    records = []
    for record in statistics:
        for field in ["target_id", "sample_set_id", "transform_version", "stats_version", "axis"]:
            if field not in record:
                raise GraphError("INVALID_ANNOTATION", f"missing {field}")
        target = targets.get(record["target_id"])
        if target is None:
            raise GraphError("INVALID_TARGET", str(record["target_id"]))
        if record.get("graph_version", graph["graph_version"]) != graph["graph_version"]:
            raise GraphError("STALE_ARTIFACT", "annotation graph version differs")
        axis = record["axis"]
        shape = target["shape"]
        if axis is not None:
            if type(axis) is not int or shape is None or not -len(shape) <= axis < len(shape):
                raise GraphError("INVALID_AXIS", f"axis {axis} cannot be verified for {target['id']}")
        records.append(deepcopy(record))
    result["annotations"]["statistics"] = records
    result["annotations"]["statistics_hash"] = _hash(records)
    return result


def load_onnx_graph(path: str | Path) -> dict[str, Any]:
    """Load a real ONNX graph using the optional ONNX dependency.

    Hash scope is explicit: external tensor *contents* are not read or hashed.
    The caller must add content provenance before using this artifact as a
    numerical-statistics cache key. Checker/shape-inference errors are surfaced
    as validation warnings; extraction still rejects broken data dependencies.
    """
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("Reading .onnx requires the optional 'onnx' package; install agentic-mpq[onnx].") from exc
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    model = onnx.load_model(str(path), load_external_data=False)
    warnings = []
    try:
        onnx.checker.check_model(str(path))
    except Exception as exc:
        warnings.append({"code": "ONNX_CHECKER_FAILED", "detail": str(exc)})
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as exc:
        warnings.append({"code": "ONNX_SHAPE_INFERENCE_FAILED", "detail": str(exc)})

    def declaration(value):
        tp = value.type
        if not tp.HasField("tensor_type"):
            return {"name": value.name, "dtype": None, "shape": None}
        tensor = tp.tensor_type
        shape = None
        if tensor.HasField("shape"):
            shape = [d.dim_value if d.HasField("dim_value") else
                     d.dim_param if d.HasField("dim_param") else None for d in tensor.shape.dim]
        return {"name": value.name, "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type), "shape": shape}

    def attributes(node):
        # Keep only metadata; graph/tensor attributes can contain large weights.
        result = {}
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.INT:
                result[attr.name] = attr.i
            elif attr.type == onnx.AttributeProto.FLOAT:
                result[attr.name] = attr.f
            elif attr.type == onnx.AttributeProto.STRING:
                result[attr.name] = attr.s.decode("utf-8", errors="replace")
            elif attr.type == onnx.AttributeProto.INTS:
                result[attr.name] = list(attr.ints)
            elif attr.type == onnx.AttributeProto.FLOATS:
                result[attr.name] = list(attr.floats)
            else:
                result[attr.name] = {"attribute_type": int(attr.type), "contents": "NOT_EXTRACTED"}
        return result

    external = any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer)
    normalized = {"model_id": model.graph.name or path.stem, "source_ir": "ONNX",
                  "model_hash": "sha256:" + digest.hexdigest(),
                  "model_hash_scope": "ONNX_PROTO_ONLY_EXTERNAL_CONTENT_NOT_HASHED" if external else "ONNX_PROTO_WITH_EMBEDDED_WEIGHTS",
                  "opsets": {o.domain: o.version for o in model.opset_import},
                  "nodes": [{"name": n.name, "op_type": n.op_type, "domain": n.domain,
                             "input": list(n.input), "output": list(n.output), "attributes": attributes(n)}
                            for n in model.graph.node],
                  "inputs": [declaration(v) for v in model.graph.input],
                  "outputs": [declaration(v) for v in model.graph.output],
                  "value_info": [declaration(v) for v in model.graph.value_info],
                  "initializers": [{"name": t.name, "dtype": onnx.TensorProto.DataType.Name(t.data_type),
                                    "shape": list(t.dims)} for t in model.graph.initializer]}
    graph = build_graph(normalized)
    graph["validation"]["warnings"].extend(warnings)
    if warnings:
        graph["validation"]["status"] = "PARTIAL"
    if external:
        graph["validation"]["warnings"].append({"code": "EXTERNAL_WEIGHT_CONTENT_NOT_HASHED"})
    return graph
