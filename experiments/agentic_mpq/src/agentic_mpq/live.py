"""Live OpenRouter runs: a persistent LLM ledger, the capability probe and the synthetic live demo.

Every request is reserved in the ledger before it is sent and settled after it returns; the
ledger is an append-only JSONL file next to the run state, so usage survives a crash. Records
hold request metadata and usage only, never message content or the API key.
"""
from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path

from .backend import OpenRouterBackend, run_capability_probe
from .context import TokenEstimator
from .contracts import ContractError, digest


class LLMLedger:
    """Upper bounds per request from the characters sent, the output limit and the configured prices.

    ``chars_per_token`` 2 over-counts English JSON (about 3.5-4 characters per token); the bound must
    not be exceeded by the reported usage or the backend stops the run for reconciliation.

    ``pricing`` may list ``tiers`` (``min_prompt_tokens`` with both prices, ascending, prices never lower than
    the tier below) for providers that bill a whole request at a higher rate from a prompt size on. A
    reservation uses the tier of its prompt upper bound (the estimate over-counts, so the real prompt cannot
    reach a tier the bound did not); the token fallback charge uses the tier of the reported prompt tokens.

    With ``account`` set (a Runtime), every request also holds its upper bound in the asking task's
    ``llm_micro_usd`` grant and is charged its actual cost there: the reported cost, else the tokens at
    the configured prices, else (usage unknown) the whole upper bound.
    """

    def __init__(self, path: str | Path, pricing: dict, *, chars_per_token: float = 2.0,
                 overhead_tokens: int = 2000, usd_margin: float = 1.5):
        self.path = Path(path)
        self.tiers = _price_tiers(pricing)
        _, self.input_price, self.output_price = self.tiers[0]
        self.pricing_source = pricing.get("source")
        self._upper: dict[str, float] = {}
        self._estimated: dict[str, int] = {}
        self.chars_per_token, self.overhead, self.margin = chars_per_token, overhead_tokens, usd_margin
        # the same estimator sizes the request blocks in the backend (live_backend passes it on)
        self.estimator = TokenEstimator(chars_per_token, overhead_tokens)
        self.count = 0
        self.settled: list[dict] = []
        self.account = None

    def prices(self, prompt_tokens: int) -> tuple[int, float, float]:
        """The tier (its min_prompt_tokens) and USD-per-million prices that bill a prompt of this size."""
        return [tier for tier in self.tiers if prompt_tokens >= tier[0]][-1]

    def _append(self, entry: dict):
        with open(self.path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def before_attempt(self, metadata: dict) -> dict:
        self.count += 1
        prompt = self.estimator.prompt_upper_bound(metadata["input_characters"])
        output = metadata["max_output_tokens"]
        tier, input_price, output_price = self.prices(prompt)
        grant = {"authorized": True, "reservation_id": f"llm-{self.count:05d}",
                 "estimator": self.estimator.version, "estimated_prompt_tokens": prompt,
                 "price_tier_min_prompt_tokens": tier,
                 "token_upper_bound": prompt + output,
                 "usd_upper_bound": self.margin * (prompt * input_price + output * output_price) / 1e6}
        if self.account is not None and not self.account.llm_reserve(
                grant["reservation_id"], math.ceil(grant["usd_upper_bound"] * 1e6), metadata):
            self._append({"event": "denied", **metadata, **grant, "reason": "task llm_micro_usd grant"})
            return {**grant, "authorized": False}
        self._append({"event": "reserve", **metadata, **grant})
        self._upper[grant["reservation_id"]] = grant["usd_upper_bound"]
        self._estimated[grant["reservation_id"]] = prompt
        return grant

    def charge_micro_usd(self, record: dict) -> int:
        usage = record.get("usage", {})
        if record.get("usage_status") in ("NOT_SENT", "REJECTED_NOT_BILLED"):    # never sent / rate limited, no usage
            return 0
        cost = usage.get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            return math.ceil(cost * 1e6)
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if all(isinstance(v, int) and not isinstance(v, bool) for v in (prompt, completion)):
            _, input_price, output_price = self.prices(prompt)
            return math.ceil(prompt * input_price + completion * output_price)
        return math.ceil(self._upper.get(record.get("reservation_id"), 0) * 1e6)

    def after_attempt(self, record: dict) -> None:
        self.settled.append(record)
        charged = self.charge_micro_usd(record)
        self._append({"event": "settle", **record, "charged_micro_usd": charged})
        if self.account is not None:
            self.account.llm_settle(record.get("reservation_id"), charged, record)

    def summary(self) -> dict:
        reported = [r for r in self.settled if r.get("usage_status") == "REPORTED"]
        sent = [r for r in self.settled if r.get("status") != "NOT_SENT"]
        sizes = collections.defaultdict(list)
        for record in sent:
            sizes[record.get("role")].append(record.get("input_characters", 0))

        def spread(values):
            values = sorted(values)
            return {"requests": len(values), "median": values[len(values) // 2],
                    "p90": values[min(len(values) - 1, math.ceil(0.9 * len(values)) - 1)], "max": values[-1]}
        estimated = sum(self._estimated.get(r.get("reservation_id"), 0) for r in reported)
        actual = sum(r["usage"]["prompt_tokens"] for r in reported)
        return {"attempts": len(self.settled),
                "estimator": self.estimator.version,
                "request_characters_by_role": {role: spread(v) for role, v in sorted(sizes.items(), key=str)},
                # the reservation's prompt estimate next to the reported prompt tokens of the same attempts: the
                # character ratio is not a tokenizer, so character savings are not token or cost savings
                "estimated_prompt_tokens_of_reported": estimated,
                "actual_to_estimated_prompt_tokens": (actual / estimated) if estimated else None,
                "statuses": dict(collections.Counter(r.get("status") for r in self.settled)),
                "reported_attempts": len(reported),
                "unreported_attempts": len(self.settled) - len(reported),
                "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in reported),
                "completion_tokens": sum(r["usage"]["completion_tokens"] for r in reported),
                "reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in reported),
                "cost_usd_reported": sum(r["usage"]["cost"] for r in reported),
                "pricing_source": self.pricing_source,
                "note": "unreported attempts keep their reserved upper bound until reconciled with OpenRouter"}


def _price_tiers(pricing: dict) -> list[tuple[int, float, float]]:
    """(min_prompt_tokens, input, output) per tier, the base prices first at 0 prompt tokens."""
    def prices(entry, where):
        try:
            values = float(entry["input_usd_per_million"]), float(entry["output_usd_per_million"])
        except (KeyError, TypeError, ValueError) as error:
            raise ContractError("CONFIG_INVALID", f"{where} needs input_usd_per_million and output_usd_per_million") from error
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ContractError("CONFIG_INVALID", "prices must be positive")
        return values

    tiers = [(0, *prices(pricing, "pricing"))]
    extra = pricing.get("tiers", [])
    if not isinstance(extra, list):
        raise ContractError("CONFIG_INVALID", "pricing.tiers must be a list")
    for index, entry in enumerate(extra):
        where = f"pricing.tiers[{index}]"
        start = entry.get("min_prompt_tokens") if isinstance(entry, dict) else None
        if not isinstance(start, int) or isinstance(start, bool) or start <= tiers[-1][0]:
            raise ContractError("CONFIG_INVALID", f"{where}.min_prompt_tokens must be an integer above the tier below")
        tier = (start, *prices(entry, where))
        if tier[1] < tiers[-1][1] or tier[2] < tiers[-1][2]:
            # a cheaper tier above a dearer one would let an over-counted prompt reserve below its real price
            raise ContractError("CONFIG_INVALID", f"{where} prices must not be lower than the tier below")
        tiers.append(tier)
    return tiers


def _new_dir(path: str | Path) -> Path:
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ContractError("RUN_EXISTS", "Output directory must be new or empty")
    path.mkdir(parents=True, exist_ok=True)
    return path


def probe(config: dict, output: str | Path, *, allow_live: bool, transport=None, environ=None,
          history_mode: str = "APPEND_ONLY") -> dict:
    out = _new_dir(output)
    ledger = LLMLedger(out / "llm_ledger.jsonl", config.get("pricing", {}))
    evidence = run_capability_probe(config, before_attempt=ledger.before_attempt, after_attempt=ledger.after_attempt,
                                    transport=transport, environ=environ, allow_live=allow_live,
                                    history_mode=history_mode, estimator=ledger.estimator)
    (out / "probe.json").write_text(json.dumps(evidence, indent=1, sort_keys=True, allow_nan=False) + "\n")
    (out / "llm_usage.json").write_text(json.dumps(ledger.summary(), indent=1, allow_nan=False) + "\n")
    return evidence


def load_probe(path: str | Path) -> dict:
    evidence = json.loads(Path(path).read_text())
    if evidence.get("evidence_ref") != "sha256:" + digest({k: v for k, v in evidence.items() if k != "evidence_ref"}):
        raise ContractError("CAPABILITY_UNVERIFIED", "Probe file was modified after it was written")
    if evidence.get("verified") is not True:
        raise ContractError("CAPABILITY_UNVERIFIED", f"Probe did not pass: {evidence.get('error')}")
    return evidence


def live_backend(config: dict, probe_evidence: dict, ledger: LLMLedger, *, allow_live: bool,
                 transport=None, environ=None) -> OpenRouterBackend:
    settings = dict(config)
    settings["capability_probe"] = probe_evidence
    return OpenRouterBackend(settings, transport=transport, before_attempt=ledger.before_attempt,
                             after_attempt=ledger.after_attempt, environ=environ, allow_live=allow_live,
                             estimator=ledger.estimator)
