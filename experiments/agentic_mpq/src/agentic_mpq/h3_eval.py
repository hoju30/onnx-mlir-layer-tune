"""H3 evaluation (agentic_mpq_spec_v0.2/evaluation_spec.md, eval.2): the run matrix, a sequential launcher and the
analysis (paired test differences, gap closure G, the §5.4 criterion, costs).

    python -m agentic_mpq.h3_eval plan    --root runs/h3_eval_YYYYMMDD
    python -m agentic_mpq.h3_eval run     --root ... --setting resnet18_aggressive --kinds grid search
    python -m agentic_mpq.h3_eval analyze --root ...

`run` executes one run at a time (start it with setsid nohup so that it outlives the session). A run directory
without a finished test report is an interrupted run: it is moved aside with ABORTED.txt and run again. Live agent
runs read the OpenRouter key from the OPENROUTER_API_KEY environment variable only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
AGENTIC = HERE.parents[2]                                  # experiments/agentic_mpq
PYTHON = AGENTIC.parents[1] / "venv" / "bin" / "python"   # the onnx-mlir venv (SciPy, the CPU workers)
Z95 = 1.959963984540054

SETTINGS = {
    "resnet18_aggressive": {"family": "cnn", "context": "contexts/resnet18_20261113b", "point": "aggressive"},
    "qwen3_aggressive": {"family": "lm", "context": "contexts/qwen3_20261114", "point": "aggressive"},
}
WIDE_WEIGHTS = "int4,int5,int6,int7,int8"
# §2.2: weight formats x activation formats x rounding; None = the rule's default (the default rule is that cell)
GRID = {"cnn": {"weights": (None, WIDE_WEIGHTS), "activations": (None, "int6,int8"), "rounding": ("NEAREST", "ADAROUND")},
        "lm": {"weights": (None, WIDE_WEIGHTS), "activations": (None, "int4,int5,int6,int7,int8"),
               "rounding": ("NEAREST", "ADAROUND")}}
# §2.3: the union of the grid's formats and the declared quantizer list, previewed in order
SEARCH_FORMATS = {"cnn": (WIDE_WEIGHTS, "int6,int8"), "lm": (WIDE_WEIGHTS, "int4,int5,int6,int7,int8,p8e1,f16")}
PREVIEW_LIST = [{"rounding": "NEAREST"},
                {"rounding": "NEAREST", "activation": {"symmetry": "SYMMETRIC", "range_method": "MSE"}},
                {"rounding": "NEAREST", "activation": {"range_method": "PERCENTILE", "percentile": 99.99}},
                {"rounding": "NEAREST", "activation": {"range_method": "KL"}},
                {"rounding": "ADAROUND"}]
PREVIEW_SAMPLES = {"cnn": None, "lm": 2}
AGENT_REPEATS = 3
MAIN_PROFILE = "0.39"        # H3's frozen prompt / tools version (0.40 changed the CNN pool tools afterwards)
# §3: the agent's and the adaptive search's budgets; the rule grid is not limited (twice the time, no LLM)
BUDGETS = {"cnn": {"max_agent_steps": 60, "max_local_steps": 8, "max_walltime_seconds": 7200,
                   "resources": {"tool_calls": 24, "backend_calls": 8, "full_evaluations": 6,
                                 "llm_micro_usd": 300_000, "tool_seconds": 5400}},
           "lm": {"max_agent_steps": 60, "max_local_steps": 8, "max_walltime_seconds": 14400,
                  "resources": {"tool_calls": 24, "backend_calls": 8, "full_evaluations": 6,
                                "llm_micro_usd": 300_000, "tool_seconds": 10800}}}


def rule_budgets(family):
    b = json.loads(json.dumps(BUDGETS[family]))
    b["max_walltime_seconds"] *= 2
    b["resources"]["tool_seconds"] *= 2
    b["resources"]["llm_micro_usd"] = 0
    return b


# --------------------------------------------------------------------------- #
# matrix
# --------------------------------------------------------------------------- #
def matrix(setting):
    """Every run of a setting, in execution order: the grid (§2.2; the default rule is one cell), the non-LLM
    adaptive search (§2.3), the agent repeats (§2.4)."""
    family = SETTINGS[setting]["family"]
    grid = GRID[family]
    runs = []
    for rounding in grid["rounding"]:
        for weights in grid["weights"]:
            for acts in grid["activations"]:
                rid = (f"grid_w{'wide' if weights else 'default'}_a{'wide' if acts else 'default'}_"
                       f"{rounding.lower()}")
                runs.append({"id": rid, "kind": "grid", "default": weights is None and acts is None and
                             rounding == "NEAREST", "weights": weights, "activations": acts, "rounding": rounding})
    runs.append({"id": "search", "kind": "search"})
    runs += [{"id": f"agent_{i}", "kind": "agent", "profile": MAIN_PROFILE} for i in range(1, AGENT_REPEATS + 1)]
    return runs


def extra_agents(indices, profiles):
    """Further agent runs, interleaved by profile: agent_<i> for H3's version (MAIN_PROFILE), agent_<i>.prompt036 /
    .prompt040 for the 0.36 ablation and the post-H3 0.40 tools (cli --prompt-profile)."""
    return [{"id": f"agent_{i}" if p in (None, MAIN_PROFILE) else f"agent_{i}.prompt{p.replace('.', '')}",
             "kind": "agent", "profile": p or MAIN_PROFILE} for i in indices for p in profiles]


def command(root, setting, spec, python=PYTHON):
    """The CLI command of one run (its directory: root/setting/id, the run itself in run/)."""
    s = SETTINGS[setting]
    family = s["family"]
    d = Path(root) / setting / spec["id"]
    cmd = [str(python), "-m", "agentic_mpq", "cnn-run" if family == "cnn" else "lm-run",
           "--context", str(AGENTIC / s["context"]), "--point", s["point"], "--output", str(d / "run")]
    if spec["kind"] == "grid":
        cmd += ["--policy", "rule", "--budgets", str(Path(root) / f"budgets_rule_{family}.json"),
                "--rule-rounding", spec["rounding"]]
        if spec["weights"]:
            cmd += ["--rule-weight-formats", spec["weights"]]
        if spec["activations"]:
            cmd += ["--rule-activation-formats", spec["activations"]]
    elif spec["kind"] == "search":
        weights, acts = SEARCH_FORMATS[family]
        cmd += ["--policy", "rule", "--variant", "SINGLE_AGENT", "--budgets", str(Path(root) / f"budgets_{family}.json"),
                "--rule-weight-formats", weights, "--rule-activation-formats", acts,
                "--rule-preview-quantizers", json.dumps(PREVIEW_LIST)]
        if PREVIEW_SAMPLES[family]:
            cmd += ["--rule-preview-samples", str(PREVIEW_SAMPLES[family])]
    else:
        cmd += ["--policy", "live", "--allow-live", "--variant", "FOUR_AGENT", "--context-mode", "COMPACT",
                "--history-mode", "BOUNDED", "--probe", str(d / "probe" / "probe.json"),
                "--backend-config", str(Path(root) / "pipeline_backend.json"),
                "--budgets", str(Path(root) / f"budgets_{family}.json")]
        if spec.get("profile") and family == "cnn":     # the LM tools have one version (0.39 = 0.40 texts)
            cmd += ["--prompt-profile", spec["profile"]]
    return cmd


def test_command(root, setting, spec, python=PYTHON):
    s = SETTINGS[setting]
    d = Path(root) / setting / spec["id"]
    sub = "evaluate-test" if s["family"] == "cnn" else "lm-evaluate-test"
    return [str(python), "-m", "agentic_mpq", sub, "--context", str(AGENTIC / s["context"]), "--run", str(d / "run")]


def probe_command(root, spec_dir, python=PYTHON):
    return [str(python), "-m", "agentic_mpq", "probe", "--allow-live", "--history-mode", "BOUNDED",
            "--backend-config", str(Path(root) / "probe_backend.json"), "--output", str(Path(spec_dir) / "probe")]


def write_plan(root, backend_dir=None):
    """The budgets, backend configs and the matrix (plan.json) under root."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for family in ("cnn", "lm"):
        (root / f"budgets_{family}.json").write_text(json.dumps(BUDGETS[family], indent=1) + "\n")
        (root / f"budgets_rule_{family}.json").write_text(json.dumps(rule_budgets(family), indent=1) + "\n")
    if backend_dir:
        for name in ("pipeline_backend.json", "probe_backend.json"):
            if not (root / name).exists():
                shutil.copy2(Path(backend_dir) / name, root / name)
    plan = {"spec": "agentic_mpq_spec_v0.2/evaluation_spec.md eval.2", "settings": SETTINGS,
            "runs": {s: [{**r, "command": command(root, s, r)} for r in matrix(s)] for s in SETTINGS},
            "preview_list": PREVIEW_LIST}
    (root / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


# --------------------------------------------------------------------------- #
# launcher
# --------------------------------------------------------------------------- #
def _log(root, **entry):
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
    with open(Path(root) / "status.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry), flush=True)


def finished(d):
    d = Path(d)
    return (d / "run" / "test_report.json").exists() or (d / "NO_TEST.json").exists()


PRUNE_SUFFIXES = (".so", ".constants.bin")
PRUNE_NAMES = ("rounded.npz",)
PRUNE_MIN_BYTES = 50_000_000


def prune(run_dir):
    """After a run's test report: delete its compiled libraries and pre-rounded weights (GBs per Qwen3 compile; the
    analysis reads only the per-sample files, the compile reports keep each artifact's sha256). Lists what was
    deleted in pruned.json."""
    run_dir = Path(run_dir)
    removed = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and (path.name.endswith(PRUNE_SUFFIXES) or path.name in PRUNE_NAMES) \
                and path.stat().st_size >= PRUNE_MIN_BYTES:
            removed.append({"path": str(path.relative_to(run_dir)), "bytes": path.stat().st_size})
            path.unlink()
    (run_dir / "pruned.json").write_text(json.dumps({"reason": "disk: compiled artifacts after the test report",
                                                     "files": removed}, indent=1) + "\n")
    return sum(f["bytes"] for f in removed)


PROBE_RETRY_SECONDS = (60, 300, 900)      # waits before probing again (an HTTP 429 from the provider is transient)


def run_one(root, setting, spec, python=PYTHON, env=None, prune_after=True, retry_seconds=PROBE_RETRY_SECONDS):
    """One run and its test evaluation. Returns the status entry."""
    root = Path(root)
    d = root / setting / spec["id"]
    if finished(d):
        return {"setting": setting, "id": spec["id"], "status": "SKIPPED_DONE"}
    if d.exists():                                   # interrupted earlier: kept aside, never counted
        aside = d.with_name(f"{d.name}.aborted-{time.strftime('%Y%m%d-%H%M%S')}")
        d.rename(aside)
        (aside / "ABORTED.txt").write_text("interrupted before its test report; run again (evaluation_spec §4)\n")
        _log(root, setting=setting, id=spec["id"], status="ABORTED_EARLIER", moved_to=str(aside))
    d.mkdir(parents=True)
    env = dict(env or os.environ)
    env["PYTHONPATH"] = str(AGENTIC / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("OPENROUTER_MODEL", None)
    if spec["kind"] == "agent":
        if not env.get("OPENROUTER_API_KEY"):
            raise SystemExit("agent runs need OPENROUTER_API_KEY in the environment")
        t0 = time.monotonic()
        for attempt, wait in enumerate((0,) + tuple(retry_seconds)):
            time.sleep(wait)
            shutil.rmtree(d / "probe", ignore_errors=True)
            with open(d / "probe_stdout.json", "w") as out, open(d / "probe_stderr.log", "w") as err:
                code = subprocess.call(probe_command(root, d, python), cwd=AGENTIC, env=env, stdout=out, stderr=err)
            if code == 0:
                break
            _log(root, setting=setting, id=spec["id"], status="PROBE_RETRY", attempt=attempt + 1, exit=code)
        if code != 0:
            # an infrastructure failure, not the agent's: the run never started, so it stays unfinished (a later
            # `run` tries again) and is not counted
            aside = d.with_name(f"{d.name}.probe-failed-{time.strftime('%Y%m%d-%H%M%S')}")
            d.rename(aside)
            (aside / "ABORTED.txt").write_text("the live probe failed (provider / network); the run never started\n")
            return {"setting": setting, "id": spec["id"], "status": "PROBE_FAILED", "exit": code,
                    "seconds": round(time.monotonic() - t0), "moved_to": str(aside)}
    cmd = command(root, setting, spec, python)
    (d / "command.json").write_text(json.dumps(cmd, indent=1) + "\n")
    t0 = time.monotonic()
    with open(d / "stdout.json", "w") as out, open(d / "stderr.log", "w") as err:
        code = subprocess.call(cmd, cwd=AGENTIC, env=env, stdout=out, stderr=err)
    seconds = round(time.monotonic() - t0)
    entry = {"setting": setting, "id": spec["id"], "kind": spec["kind"], "exit": code, "seconds": seconds}
    state = d / "run" / "state.json"
    if not state.exists():
        entry["status"] = "RUN_FAILED"
        (d / "NO_TEST.json").write_text(json.dumps(entry) + "\n")
        return entry
    final = json.loads(state.read_text())
    if final.get("status") == "BACKEND_FAILED":
        # the LLM provider failed mid-run (e.g. HTTP 429 beyond the retries): an infrastructure failure, not the
        # agent's decision; kept aside and run again, never counted
        aside = d.with_name(f"{d.name}.backend-failed-{time.strftime('%Y%m%d-%H%M%S')}")
        d.rename(aside)
        (aside / "ABORTED.txt").write_text("the LLM backend failed mid-run (provider / network); run again\n")
        return {**entry, "status": "BACKEND_FAILED", "moved_to": str(aside)}
    if final.get("incumbent") is None:
        entry["status"] = "NO_INCUMBENT"
        (d / "NO_TEST.json").write_text(json.dumps(entry) + "\n")
        return entry
    t1 = time.monotonic()
    with open(d / "test_stdout.json", "w") as out, open(d / "test_stderr.log", "w") as err:
        test_code = subprocess.call(test_command(root, setting, spec, python), cwd=AGENTIC, env=env,
                                    stdout=out, stderr=err)
    entry.update(test_exit=test_code, test_seconds=round(time.monotonic() - t1),
                 status="DONE" if (d / "run" / "test_report.json").exists() else "TEST_FAILED")
    if entry["status"] == "TEST_FAILED":
        (d / "NO_TEST.json").write_text(json.dumps(entry) + "\n")
    elif prune_after:
        entry["pruned_bytes"] = prune(d / "run")
    return entry


def launch(root, settings, kinds, python=PYTHON, specs=None):
    root = Path(root)
    _log(root, status="LAUNCH", settings=settings, kinds=kinds, pid=os.getpid())
    for setting in settings:
        for spec in (specs if specs is not None else matrix(setting)):
            if spec["kind"] in kinds:
                _log(root, setting=setting, id=spec["id"], status="START")
                _log(root, **run_one(root, setting, spec, python))
    _log(root, status="LAUNCH_DONE", settings=settings, kinds=kinds)


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #
def local_path(run_dir, recorded):
    """A file a run recorded by absolute path, inside this run directory: runs are moved aside (e.g. agent_1 ->
    agent_1.prompt036) after they finish, and the recorded path then names the new run at the old place. The part
    after the last 'run' component is taken under run_dir when that file exists."""
    run_dir, p = Path(run_dir).resolve(), Path(recorded)
    try:
        p.resolve().relative_to(run_dir)
        return p
    except ValueError:
        pass
    idx = [i for i, part in enumerate(p.parts) if part == "run"]
    if idx:
        local = run_dir.joinpath(*p.parts[idx[-1] + 1:])
        if local.exists():
            return local
    raise FileNotFoundError(f"{recorded} is not inside {run_dir} and has no copy there")


def load_test(run_dir, family):
    """Per-sample test arrays of a finished run, in 'lower is better' form: LM {ce, count}, CNN {err (1 - top-1
    correct), loss}; plus the validation value and the run's costs."""
    import numpy as np
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "test_report.json").read_text())
    if family == "lm":
        z = np.load(local_path(run_dir, report["per_window"]))
        test = {"ce": z["ce"].astype(np.float64), "count": z["count"].astype(np.float64)}
    else:
        z = np.load(local_path(run_dir, report["per_image"]))
        test = {"err": 1.0 - z["correct1"].astype(np.float64), "loss": z["loss"].astype(np.float64)}
    return {"test": test, "metrics": report["metrics"], "validation": report["validation_quality"],
            "costs": run_costs(run_dir)}


def run_costs(run_dir):
    run_dir = Path(run_dir)
    state = json.loads((run_dir / "state.json").read_text())
    used = (state.get("grants", {}).get("global") or {}).get("used", {})
    usage = run_dir / "llm_usage.json"
    usd = json.loads(usage.read_text()).get("cost_usd_reported") if usage.exists() else None
    return {"tool_seconds_charged": used.get("tool_seconds"), "tool_seconds_actual": state.get("tool_seconds_total"),
            "walltime_seconds": state.get("elapsed_seconds"), "full_evaluations": used.get("full_evaluations"),
            "tool_calls": used.get("tool_calls"), "backend_calls": used.get("backend_calls"),
            "llm_usd": usd, "steps": state.get("steps"), "pools": len(state.get("pools", {})),
            "validated": sum(1 for c in state.get("candidates", {}).values() if c.get("quality"))}


def quality(test, metric):
    """The test quality, lower is better: LM nll; CNN err (1 - top-1) or loss."""
    if metric == "nll":
        return float(test["ce"].sum() / test["count"].sum())
    return float(test[metric].mean())


def paired(a, b, metric):
    """a - b on the same test samples (lower is better) and its standard error: LM by the ratio estimator over
    windows (Σ(ce_a - ce_b) / Σcount, delta method), CNN by the per-image mean difference."""
    import numpy as np
    if metric == "nll":
        count = a["count"]
        if not np.array_equal(count, b["count"]):
            raise ValueError("the runs were tested on different windows")
        total = count.sum()
        diff = float((a["ce"].sum() - b["ce"].sum()) / total)
        k = len(count)
        se = float(np.sqrt(k / (k - 1) * np.sum((count / total * ((a["ce"] - b["ce"]) / count - diff)) ** 2)))
        return diff, se
    d = a[metric] - b[metric]
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def ci(diff, se):
    return [diff - Z95 * se, diff + Z95 * se]


def validation_value(v, family):
    """The validation value in 'lower is better' form (LM nll; CNN 1 - top-1)."""
    return v["value"] if family == "lm" else 1.0 - v["value"]


def analyze_setting(root, setting):
    family = SETTINGS[setting]["family"]
    metrics = ["nll"] if family == "lm" else ["err", "loss"]
    root = Path(root)
    runs, missing = {}, []
    extra = sorted((p.name for p in (root / setting).glob("agent_*") if re.fullmatch(r"agent_\d+", p.name)
                    and int(p.name[6:]) > AGENT_REPEATS), key=lambda n: int(n[6:])) if (root / setting).exists() else []
    for spec in matrix(setting) + [{"id": n, "kind": "agent"} for n in extra]:
        d = root / setting / spec["id"]
        if (d / "run" / "test_report.json").exists():
            runs[spec["id"]] = {"spec": spec, **load_test(d / "run", family)}
        else:
            note = json.loads((d / "NO_TEST.json").read_text()) if (d / "NO_TEST.json").exists() else None
            missing.append({"id": spec["id"], "kind": spec["kind"], "result": note["status"] if note else "NOT_RUN",
                            **({"costs": run_costs(d / "run")} if (d / "run" / "state.json").exists() else {})})
    out = {"setting": setting, "family": family, "missing": missing}
    default = next((r for r in runs.values() if r["spec"].get("default")), None)
    grid = {k: r for k, r in runs.items() if r["spec"]["kind"] == "grid"}
    if default is None or not grid:
        out["status"] = "INCOMPLETE"
        return out
    ranked = sorted(grid, key=lambda k: validation_value(grid[k]["validation"], family))
    tuned_id = ranked[0]
    tuned = grid[tuned_id]
    out["tuned"] = {"id": tuned_id, "validation_order": [[k, grid[k]["validation"]["value"]] for k in ranked]}
    if len(ranked) > 1 and family == "lm":                  # the best two cells on validation, paired
        import numpy as np
        try:
            a, b = (np.load(local_path(root / setting / k / "run", grid[k]["validation"]["per_window"]))
                    for k in ranked[:2])
            d, se = paired({"ce": a["ce"], "count": a["count"]}, {"ce": b["ce"], "count": b["count"]}, "nll")
            out["tuned"]["validation_top2"] = {"diff": d, "se": se, "within_noise": abs(d) < 2 * se}
        except (KeyError, ValueError, OSError):
            pass
    gap = {}
    for m in metrics:
        d, se = paired(default["test"], tuned["test"], m)
        gap[m] = {"default": quality(default["test"], m), "tuned": quality(tuned["test"], m),
                  "default_minus_tuned": d, "se": se, "ci95": ci(d, se),
                  "measurable": ci(d, se)[0] > 0}
    out["gap"] = gap
    primary = metrics[0]
    rows = {}
    for k, r in runs.items():
        row = {"kind": r["spec"]["kind"], "costs": r["costs"],
               "validation": r["validation"]["value"]}
        for m in metrics:
            d, se = paired(r["test"], default["test"], m)       # this run minus the default rule (lower better)
            q = quality(r["test"], m)
            span = gap[m]["default"] - gap[m]["tuned"]
            row[m] = {"test": q, "vs_default": d, "se": se, "ci95": ci(d, se),
                      "significantly_worse": ci(d, se)[0] > 0,
                      "G": (gap[m]["default"] - q) / span if gap[m]["measurable"] and span != 0 else None}
        rows[k] = row
    out["runs"] = rows
    agents = [k for k in rows if rows[k]["kind"] == "agent"]
    failed_agents = [m["id"] for m in missing if m["kind"] == "agent" and m["result"] != "NOT_RUN"]
    out["agent_runs"] = {"tested": agents, "without_test": failed_agents,
                         "not_run": [m["id"] for m in missing if m["kind"] == "agent" and m["result"] == "NOT_RUN"]}
    gs = [rows[k][primary]["G"] for k in agents]
    worse = [k for k in agents if rows[k][primary]["significantly_worse"]] + failed_agents
    complete = len(agents) + len(failed_agents) >= AGENT_REPEATS and \
        not [m for m in missing if m["kind"] == "agent" and m["result"] == "NOT_RUN"]
    if not complete:
        verdict = "INCOMPLETE"
    elif gap[primary]["measurable"]:
        # a run without a configuration counts as failing (G = -inf) and as significantly worse
        g_all = sorted([g for g in gs if g is not None] + [-math.inf] * len(failed_agents))
        median = g_all[len(g_all) // 2]
        out["G_median"] = median
        verdict = "PASS" if median >= 0.5 and not worse else "FAIL"
    else:
        verdict = "NOT_INFERIOR" if not worse else "INFERIOR"
    out["agents_significantly_worse"] = worse
    out["status"] = verdict
    out["search"] = {"G": rows["search"][primary]["G"]} if "search" in rows else None
    grid_costs = [r["costs"] for k, r in runs.items() if r["spec"]["kind"] == "grid"]
    out["tuning_cost"] = {key: sum(c.get(key) or 0 for c in grid_costs)
                          for key in ("tool_seconds_actual", "walltime_seconds", "full_evaluations")}
    out["tuning_cost"]["runs"] = len(grid_costs)
    return out


def overall(results):
    """§5.4: both settings pass -> SUPPORTED; one -> PARTIAL; none -> NOT_SUPPORTED; a setting whose gap cannot be
    measured is listed as NOT_INFERIOR / INFERIOR beside the conclusion."""
    statuses = {**{s: "NOT_RUN" for s in SETTINGS}, **{r["setting"]: r["status"] for r in results}}
    if any(s in ("INCOMPLETE", "NOT_RUN") for s in statuses.values()):
        return {"conclusion": "INCOMPLETE", "settings": statuses}
    passed = [s for s, v in statuses.items() if v == "PASS"]
    scored = [s for s, v in statuses.items() if v in ("PASS", "FAIL")]
    if scored and len(passed) == len(statuses):
        conclusion = "SUPPORTED"
    elif passed:
        conclusion = "PARTIAL"
    else:
        conclusion = "NOT_SUPPORTED" if scored else "NO_MEASURABLE_GAP"
    return {"conclusion": conclusion, "settings": statuses,
            "unscored": {s: v for s, v in statuses.items() if v in ("NOT_INFERIOR", "INFERIOR")}}


def markdown(results, summary):
    lines = [f"# H3 evaluation ({summary['conclusion']})", ""]
    for r in results:
        lines.append(f"## {r['setting']}: {r['status']}")
        if r.get("gap"):
            g = r["gap"][next(iter(r["gap"]))]
            lines.append(f"- tuned cell: {r['tuned']['id']}; default − tuned on test {g['default_minus_tuned']:.4g} "
                         f"(CI {g['ci95'][0]:.4g}, {g['ci95'][1]:.4g}); measurable: {g['measurable']}")
        if r.get("runs"):
            metric = "nll" if r["family"] == "lm" else "err"
            lines += ["", f"| run | test {metric} | vs default | 95% CI | G | tool s | LLM $ |", "|---|---|---|---|---|---|---|"]
            for k, row in r["runs"].items():
                m = row[metric]
                g = "—" if m["G"] is None else f"{m['G']:.0%}"
                usd = row["costs"].get("llm_usd")
                lines.append(f"| {k} | {m['test']:.4f} | {m['vs_default']:+.4f} | {m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f} "
                             f"| {g} | {row['costs'].get('tool_seconds_actual')} | {'' if usd is None else f'{usd:.3f}'} |")
        if r.get("missing"):
            lines.append("")
            lines.append("Without a test result: " + ", ".join(f"{m['id']} ({m['result']})" for m in r["missing"]))
        lines.append("")
    return "\n".join(lines) + "\n"


def analyze(root):
    root = Path(root)
    results = [analyze_setting(root, s) for s in SETTINGS if (root / s).exists()]
    summary = overall(results)
    (root / "analysis.json").write_text(json.dumps({"summary": summary, "settings": results}, indent=1,
                                                   default=str) + "\n")
    (root / "analysis.md").write_text(markdown(results, summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agentic_mpq.h3_eval", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--backend-dir", type=Path, default=AGENTIC / "runs" / "live_lm_qwen37flash_20261126",
                   help="pipeline_backend.json / probe_backend.json to copy")
    r = sub.add_parser("run")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--setting", nargs="+", choices=list(SETTINGS), required=True)
    r.add_argument("--kinds", nargs="+", choices=["grid", "search", "agent"], required=True)
    r.add_argument("--agents", nargs="+", type=int, help="further agent runs by index (e.g. 4 5), instead of the matrix")
    r.add_argument("--profiles", nargs="+", default=[MAIN_PROFILE], choices=["0.42", "0.41", "0.40", "0.39", "0.36"],
                   help="with --agents: the prompt profiles, interleaved")
    a = sub.add_parser("analyze")
    a.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        plan = write_plan(args.root, args.backend_dir)
        print(json.dumps({s: [r["id"] for r in v] for s, v in plan["runs"].items()}, indent=1))
    elif args.command == "run":
        write_plan(args.root)
        launch(args.root, args.setting, args.kinds,
               specs=extra_agents(args.agents, args.profiles) if args.agents else None)
    else:
        print(json.dumps(analyze(args.root), indent=1))


if __name__ == "__main__":
    sys.exit(main())
