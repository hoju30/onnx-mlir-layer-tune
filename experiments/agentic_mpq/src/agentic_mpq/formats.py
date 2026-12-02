"""Number formats of the mixed-precision candidates: INT, posit p<N>e<ES>, IEEE half and FP32.

Posit: the native posit runtime's (N, ES) pairs (src/bash/build_model11_sos.sh, src/posit_runtime.cpp's
POSIT_RUNTIME_FMT_*): 4-7 and 9 bits with ES 0-3; 8, 10-16 and 32 bits with ES 0-2 (47 formats). The same N with
another ES is another format (another value set), never an alias. The mixed-precision pass quantizes weights in each
(a rounding table for N <= POSIT_LUT_MAX_BITS, Universal's conversion above) and activations through posit.round_f32
(N <= POSIT_LUT_MAX_BITS) or the posit runtime; the torch fake quantizer (qwen3_swiglu_common.PositLut) has tables for
N <= TORCH_POSIT_MAX_BITS. What one adapter can execute and score is its own subset (Runtime run_facts
number_formats)."""
from __future__ import annotations

import re

INT_FORMATS = ("int4", "int5", "int6", "int7", "int8")
NATIVE_POSIT_FORMATS = tuple(f"p{n}e{es}" for n in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32)
                             for es in range(4 if n in (4, 5, 6, 7, 9) else 3))
POSIT_LUT_MAX_BITS = 8          # kPositLutMaxBits (src/Dialect/Posit/PositLut.hpp)
TORCH_POSIT_MAX_BITS = 16       # qwen3_swiglu_common.PositLut enumerates the values
HALF_FORMATS = ("f16", "bf16")
LEGACY_POSIT_FORMATS = ("p4e1", "p6e1", "p8e1")     # the only posits before the (N, ES) grid

FORMAT_BITS = {**{f: int(f[3:]) for f in INT_FORMATS},
               **{f: int(f[1:f.index("e")]) for f in NATIVE_POSIT_FORMATS},
               "f16": 16, "bf16": 16, "fp32": 32}

_POSIT = re.compile(r"p(\d+)e(\d+)")


def posit_spec(fmt):
    """(N, ES) of a native posit format tag p<N>e<ES>, else None."""
    match = _POSIT.fullmatch(fmt) if isinstance(fmt, str) else None
    return (int(match[1]), int(match[2])) if match and fmt in FORMAT_BITS else None


def is_posit(fmt) -> bool:
    return posit_spec(fmt) is not None


def format_family(fmt) -> str:
    """The number-format family of a format name: INT, POSIT, FLOAT16 (f16 / bf16) or FP32."""
    fmt = str(fmt)
    if fmt.startswith("int"):
        return "INT"
    if is_posit(fmt):
        return "POSIT"
    return "FLOAT16" if fmt in ("f16", "bf16") else "FP32"


def format_bits(fmt) -> int:
    return FORMAT_BITS[fmt]


def format_order(fmt):
    """Bits first, then the name: a fixed order also between equally wide formats (int8 / p8e0 / p8e1)."""
    return FORMAT_BITS[fmt], fmt


def posit_formats(max_bits: int | None = None) -> tuple:
    """The native posit formats of at most max_bits bits (all of them for None), in format order."""
    return tuple(f for f in NATIVE_POSIT_FORMATS if max_bits is None or posit_spec(f)[0] <= max_bits)


def posit_grid(formats) -> dict:
    """A compact view of posit formats: {"p<N>": [ES, ...]} in bit order, e.g. {"p4": [0, 1, 2, 3], "p8": [0, 1]}."""
    grid = {}
    for f in sorted((f for f in formats if is_posit(f)), key=format_order):
        n, es = posit_spec(f)
        grid.setdefault(f"p{n}", []).append(es)
    return grid


def grid_text(formats) -> str:
    """posit_grid as text: 'p4e0-3, p5e0-3, ..., p8e0-2' (contiguous ES runs collapsed)."""
    parts = []
    for n, es in posit_grid(formats).items():
        runs, start = [], es[0]
        for a, b in zip(es, es[1:] + [None]):
            if b != a + 1:
                runs.append(f"{start}" if start == a else f"{start}-{a}")
                start = b
        parts.append(f"{n}e" + ",".join(runs))
    return ", ".join(parts)


_SHORTHAND = re.compile(r"p(\d+)e(\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)")
# how an unscaled posit differs from INT (a definition, not a measured result): run_facts / number_formats
POSIT_MECHANISM = (
    "INT activations share one range per tensor ([min, max] or a calibrated range): the step, range / (2^b - 1), is "
    "the same for every value, so a few large values widen it for all of them; INT weights get one scale per output "
    "channel (or per tensor). An unscaled posit p<N>e<ES> has no range or scale: its precision is relative, highest "
    "for |x| near 1 and falling as |x| moves away from 1 (a larger ES covers a wider span of magnitudes with fewer "
    "fraction bits near 1), so its error on a value depends on that value's magnitude, not on the other values of the "
    "tensor. DIAGNOSE_RISK with activation_samples measures the activations' magnitudes (median and 99.9th "
    "percentile of |x|) and how far the largest values stretch a per-tensor range (absmax / p99.9).")
NAMING_NOTE = ("posit lists such as p6e0-3 are shorthand: p6e0-3 stands for the four formats p6e0, p6e1, p6e2, p6e3, "
               "p8e0-2 for p8e0, p8e1, p8e2 and p8e0,2 for p8e0, p8e2; a format argument names each format in full, "
               "e.g. [\"p6e0\", \"p6e1\", \"p8e1\"]")


def expand_shorthand(entry, offered=None):
    """The format names a shorthand entry like 'p6e0-3' stands for (only the offered ones when offered is given),
    else None."""
    match = _SHORTHAND.fullmatch(entry) if isinstance(entry, str) else None
    if not match or ("-" not in match[2] and "," not in match[2]):
        return None
    es = []
    for run in match[2].split(","):
        low, _, high = run.partition("-")
        es += list(range(int(low), int(high or low) + 1))
    names = [f"p{match[1]}e{e}" for e in es]
    return [f for f in names if offered is None or f in offered]


def format_list_error(key, value, offered, *, nonempty=True) -> str:
    """The rejection message of a format-list argument: what is wrong with which entries (a shorthand entry is
    expanded into the names to write instead), then the offered formats with the posit shorthand explained."""
    problems = []
    if not isinstance(value, list) or (nonempty and not value):
        problems.append(f"{key} must be a {'nonempty ' if nonempty else ''}list of format names")
    else:
        duplicates = sorted({f for f in value if isinstance(f, str) and value.count(f) > 1})
        if duplicates:
            problems.append(f"repeated: {duplicates}")
        for entry in value:
            if entry in offered:
                continue
            names = expand_shorthand(entry, offered)
            if names:
                problems.append(f"{json_text(entry)} is shorthand, not a format name: write {json_text(names)}")
            else:
                problems.append(f"{json_text(entry)} is not offered")
    plain = [f for f in offered if not is_posit(f)]
    return (f"{key}: " + "; ".join(problems) + f". Offered: {plain} or posit {grid_text(offered)} ({NAMING_NOTE})")


def json_text(value) -> str:
    import json
    return json.dumps(value)
