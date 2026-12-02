"""Read explicit experiment values; never turn unresolved spec examples into defaults."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .context import resolve_settings
from .contracts import VARIANTS, ContractError, finite_number, resource_limits

# The backend whose execution artifacts candidates need before evaluation, and the artifact kind it produces:
# a compiled native library, or (no native compile path, e.g. MoE) a verified Torch streamed-QDQ manifest.
ROUTE_MODES = ("DYNAMIC_SELF", "FIXED_REFERENCE")
EXECUTION_BACKENDS = {"ONNX_MLIR_NATIVE": "native_library", "TORCH_STREAMED_QDQ": "qdq_manifest"}


def read_config(path: str | Path) -> dict:
    path = Path(path)
    if path.suffix == ".json":
        result = json.loads(path.read_text())
    else:
        try:
            import yaml
        except ImportError as exc:
            raise ContractError("DEPENDENCY_MISSING", "YAML configuration requires PyYAML") from exc
        result = yaml.safe_load(path.read_text())
    if not isinstance(result, dict):
        raise ContractError("CONFIG_INVALID", "Configuration must be an object")
    return result


def shared_model(path: str | Path, environ=None) -> dict:
    config = read_config(path)
    env = os.environ if environ is None else environ
    env_name = config.get("model_env", "OPENROUTER_MODEL")
    model = env.get(env_name, "").strip() or config.get("model_id")
    if not isinstance(model, str) or not model.strip():
        raise ContractError("CONFIG_INVALID", "A shared model_id is required")
    return {"model_id": model.strip(),
            "source": f"environment.{env_name}" if env.get(env_name, "").strip() else "model_id",
            "configured_model_id": config.get("model_id"), "live_api_called": False}


def validate_experiment(config: dict) -> dict:
    if config.get("execution_mode") not in {"SYNTHETIC_DEMO", "REAL"}:
        raise ContractError("CONFIG_INVALID", "execution_mode must explicitly be SYNTHETIC_DEMO or REAL")
    if config.get("variant", "FOUR_AGENT") not in VARIANTS:
        raise ContractError("UNSUPPORTED_VARIANT", f"variant must be one of {VARIANTS}")
    if config.get("execution_backend", "ONNX_MLIR_NATIVE") not in EXECUTION_BACKENDS:
        raise ContractError("CONFIG_INVALID", f"execution_backend must be one of {sorted(EXECUTION_BACKENDS)}")
    if not isinstance(config.get("experiment_context", {}), dict):
        raise ContractError("CONFIG_INVALID", "experiment_context must be an object")
    # MoE: the FP32 reference routes every cost table is measured against, and the route mode of the formal quality
    if "route_reference" in config and not (isinstance(config["route_reference"], str) and config["route_reference"]):
        raise ContractError("CONFIG_INVALID", "route_reference must be a nonempty string (routes hash)")
    if config.get("quality_route_mode", "DYNAMIC_SELF") not in ROUTE_MODES:
        raise ContractError("CONFIG_INVALID", f"quality_route_mode must be one of {list(ROUTE_MODES)}")
    # agentic-mpq-context/1: FULL (no section: the earlier observation / history) or COMPACT, with its limits
    resolve_settings(config.get("context"))
    facts = config.get("run_facts")
    if facts is not None:
        if not isinstance(facts, dict) or not isinstance(facts.get("paths", {}), dict) or \
                not isinstance(facts.get("quantizer_settings", {}), dict):
            raise ContractError("CONFIG_INVALID", "run_facts needs paths and quantizer_settings objects")
        for name, path in facts.get("paths", {}).items():
            tools = path.get("tools") if isinstance(path, dict) else None
            if not isinstance(tools, list) or not tools or not all(isinstance(t, str) and t for t in tools):
                raise ContractError("CONFIG_INVALID", f"run_facts path {name} needs a nonempty tools list")
            finite_number(path.get("steps", 0), f"run_facts path {name} steps", integer=True)
    for key in ("stop_review", "search_review"):
        if config.get(key) and not facts:
            raise ContractError("CONFIG_INVALID", f"{key} needs run_facts")
    if config.get("metric_direction") not in {"min", "max"}:
        raise ContractError("CONFIG_INVALID", "Specify metric_direction")
    finite_number(config.get("min_improvement", 0), "min_improvement")
    for name in ("max_size_bytes", "max_bops"):
        finite_number(config.get("constraints", {}).get(name), name, positive=True)
    sites = config.get("allocation_sites")
    if not isinstance(sites, list) or not sites or not all(isinstance(s, str) and s for s in sites) or len(sites) != len(set(sites)):
        raise ContractError("CONFIG_INVALID", "Provide an explicit complete allocation_sites list")
    resource_limits(config["budgets"]["resources"])
    for key in ("max_agent_steps", "max_local_steps"):
        finite_number(config["budgets"].get(key), key, positive=True, integer=True)
    finite_number(config["budgets"].get("max_walltime_seconds"), "max_walltime_seconds", positive=True)
    splits = config.get("datasets", {})
    required = ("calibration", "validation", "test")
    if set(splits) != set(required):
        raise ContractError("CONFIG_INVALID", "Provide calibration, validation and held-out test manifests")
    seen = set()
    for split in required:
        entry = splits[split]
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"]:
            raise ContractError("CONFIG_INVALID", f"{split} requires a dataset id")
        ids = entry.get("sample_ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(v, str) and v for v in ids):
            raise ContractError("CONFIG_INVALID", f"{split} requires explicit sample_ids")
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ContractError("DATASET_OVERLAP", "Dataset sample IDs must be distinct across all splits")
        seen.update(ids)
    if len({splits[key]["id"] for key in required}) != 3:
        raise ContractError("DATASET_OVERLAP", "Dataset manifests must have distinct ids")
    return config
