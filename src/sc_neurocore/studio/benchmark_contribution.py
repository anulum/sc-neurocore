# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Community benchmark contribution: schema, local run, databank

"""Run the DCLS kernel benchmark locally and (opt-in) contribute the result.

This is the privacy-controlled contribution path. A user can measure the DCLS
kernel on their own machine and, only if they choose, submit the numbers to a
shared databank so the fastest-backend dispatch can be tuned from real hardware
rather than one reference host.

Privacy is structural, not advisory:

* The submission carries only aggregatable facts — CPU model string, OS family,
  interpreter/toolchain versions, the workload shape and the timing numbers.
* It never carries a hostname, username, IP/MAC address, machine-id or any file
  path; :func:`safe_environment` simply does not collect them and
  :func:`validate_submission` rejects a payload that smuggles a disallowed key.
* Nothing is submitted unless the caller invokes :func:`store_contribution`; the
  contributor handle is optional and free-form.
"""

from __future__ import annotations

import json
import platform
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from sc_neurocore import _host_identity
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.scpn.dcls_tent_kernel import dcls_max_forward_batch_q88
from sc_neurocore.studio.benchmark_databank import (
    DEFAULT_DATABANK_MAX_BYTES,
    DEFAULT_DATABANK_MAX_RECORDS,
    append_databank,
    iterate_databank,
    read_databank,
    require_page,
)
from sc_neurocore.studio.dcls import probe_backends

SUBMISSION_SCHEMA_VERSION = "scpn.benchmark.submission.v1"
CLIENT_VERSION = "1.0.0"
KERNEL = "dcls_max_forward_batch_q88"

#: The only environment keys a submission may carry. Anything else is rejected.
ALLOWED_ENVIRONMENT_KEYS = frozenset({"cpu", "os", "python", "numpy", "toolchains"})
#: Keys that must never appear anywhere in a submission (machine-identifying).
FORBIDDEN_KEYS = frozenset(
    {"hostname", "host", "node", "user", "username", "ip", "mac", "machine_id", "path"}
)
_HANDLE_RE = re.compile(r"[\w .\-]{0,40}")

_DATABANK_FILE = (
    Path(__file__).resolve().parents[3] / "benchmarks" / "databank" / "contributions.jsonl"
)


class BenchmarkSubmissionRefused(AuthoredRefusal):
    """An authored schema/privacy refusal, compatible with ValueError callers.

    Only deliberate contribution diagnostics use this type. Generated parsing
    or storage exceptions retain their original type and the HTTP boundary's
    generic response. Refusal text never includes submitted key names or values.
    """


def safe_environment() -> dict[str, Any]:
    """Collect only the privacy-safe, aggregatable host facts."""
    return {
        "cpu": _host_identity.cpu_model(),  # model string only — never the hostname
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "toolchains": {},  # filled by the live probe; versions only
    }


def _make_workload(
    n_channels: int, n_taps: int, seed: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    rng = np.random.default_rng(seed)
    total = n_channels * n_taps
    spikes = (rng.random(total) < 0.5).astype(np.int16)
    weights = rng.integers(-32768, 32768, size=total, dtype=np.int16)
    centres = rng.integers(-256, (n_taps << 8) + 256, size=n_channels, dtype=np.int16)
    sigmas = rng.integers(1, (n_taps << 8) + 256, size=n_channels, dtype=np.int16)
    return spikes, weights, centres, sigmas


def run_local_benchmark(
    n_channels: int = 512, n_taps: int = 32, repeats: int = 12, seed: int = 20260622
) -> dict[str, Any]:
    """Time the DCLS kernel across the in-process-safe backends on this machine.

    Returns a fully-formed submission (schema ``scpn.benchmark.submission.v1``)
    that the caller may inspect and, opt-in, hand to :func:`store_contribution`.
    Julia is never run in the server process (see
    :data:`sc_neurocore.studio.dcls.IN_PROCESS_REFUSED_BACKENDS`) and is reported
    as parity-verified offline rather than timed live.
    """
    n_channels = max(16, min(8192, n_channels))
    n_taps = max(4, min(256, n_taps))
    repeats = max(3, min(50, repeats))
    spikes, weights, centres, sigmas = _make_workload(n_channels, n_taps, seed)
    from sc_neurocore.scpn.dcls_tent_kernel import dcls_max_forward_batch

    reference = dcls_max_forward_batch_q88(spikes, weights, centres, sigmas, n_taps)
    ref_out = reference.outputs_q88

    def _median_ms(name: str) -> float:
        dcls_max_forward_batch(spikes, weights, centres, sigmas, n_taps, backend=name)
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            dcls_max_forward_batch(spikes, weights, centres, sigmas, n_taps, backend=name)
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        return samples[len(samples) // 2]

    python_ms = _median_ms("python")
    backends: list[dict[str, Any]] = []
    bit_exact_all = True
    for probe in probe_backends():
        name = probe["backend"]
        if not probe["available"] or not probe["live"]:
            continue
        ms = _median_ms(name)
        result = dcls_max_forward_batch(spikes, weights, centres, sigmas, n_taps, backend=name)
        exact = bool(np.array_equal(result.outputs_q88, ref_out))
        bit_exact_all = bit_exact_all and exact
        backends.append(
            {
                "backend": name,
                "median_call_ms": round(ms, 6),
                "channels_per_s": round(n_channels / (ms / 1000.0), 1),
                "speedup_over_python": round(python_ms / ms, 2) if ms > 0 else 0.0,
                "repeats": repeats,
                "bit_exact": exact,
            }
        )
    backends.sort(key=lambda b: b["speedup_over_python"], reverse=True)

    return {
        "schema_version": SUBMISSION_SCHEMA_VERSION,
        "client_version": CLIENT_VERSION,
        "kernel": KERNEL,
        "workload": {
            "n_channels": n_channels,
            "n_taps": n_taps,
            "elements": n_channels * n_taps,
            "spike_density": 0.5,
        },
        "backends": backends,
        "parity": {"reference": "python", "tolerance": 0, "bit_exact_all": bit_exact_all},
        "environment": safe_environment(),
        "hardware_measurement_claimed": False,
        "contributor": {"handle": ""},
    }


def _find_forbidden(node: Any) -> str | None:
    """Walk a payload and return the first machine-identifying key found."""
    if isinstance(node, dict):
        for key, value in node.items():
            if str(key).lower() in FORBIDDEN_KEYS:
                return str(key)
            nested: str | None = _find_forbidden(value)
            if nested is not None:
                return nested
    elif isinstance(node, list):
        for item in node:
            nested = _find_forbidden(item)
            if nested is not None:
                return nested
    return None


def _is_number(value: object) -> bool:
    """Tell whether a value is a number; JSON's true and false are none."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _workload_errors(workload: object) -> list[str]:
    """Return why the workload cannot stand on the leaderboard, or nothing.

    The leaderboard repeats the workload of every contribution, so one that its answer
    cannot carry would take the answer away from everybody.
    """
    if not isinstance(workload, dict) or not {"n_channels", "n_taps"} <= set(workload):
        return ["workload must declare n_channels and n_taps"]
    if not all(map(_is_number, workload.values())):
        return ["workload may hold numbers only"]
    return []


def _backend_errors(backends: object) -> list[str]:
    """Return why the measured backends cannot be ranked, or nothing.

    The leaderboard compares ``speedup_over_python`` over all contributions, so one value
    that is no number would take the answer away from everybody. A backend may leave it out.
    """
    if not isinstance(backends, list) or not backends:
        return ["backends must be a non-empty list"]
    for entry in backends:
        if not isinstance(entry, dict) or "median_call_ms" not in entry:
            return ["each backend needs a name and median_call_ms"]
        if not isinstance(entry.get("backend"), str):
            return ["each backend needs a name and median_call_ms"]
        if not _is_number(entry.get("speedup_over_python", 0.0)):
            return ["speedup_over_python must be a number"]
    return []


def _is_json(payload: object) -> bool:
    """Tell whether a JSON answer can carry the payload.

    JSON has no name for NaN and infinity, and an answer is sent as UTF-8, which has no
    form for half of a surrogate pair.
    """
    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError):
        return False
    return True


def validate_submission(payload: object) -> list[str]:
    """Return ordered authored schema/privacy violations without submitted text.

    An empty list means the payload satisfies this contribution contract.
    Diagnostics can name the declared schema, kernel and fields, but never
    interpolate a submitted key or value. Validation performs no writes.
    """
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["submission must be an object"]
    if payload.get("schema_version") != SUBMISSION_SCHEMA_VERSION:
        errors.append(f"schema_version must be {SUBMISSION_SCHEMA_VERSION!r}")
    if payload.get("kernel") != KERNEL:
        errors.append(f"kernel must be {KERNEL!r}")
    errors += _workload_errors(payload.get("workload"))
    errors += _backend_errors(payload.get("backends"))
    environment = payload.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment is required")
    else:
        extra = set(environment) - ALLOWED_ENVIRONMENT_KEYS
        if extra:
            errors.append("environment may only carry cpu, os, python, numpy and toolchains")
        if not isinstance(environment.get("cpu", ""), str):
            errors.append("environment.cpu must be text")
    if payload.get("hardware_measurement_claimed") not in (True, False):
        errors.append("hardware_measurement_claimed must be a boolean")
    handle = (
        payload.get("contributor", {}).get("handle", "")
        if isinstance(payload.get("contributor"), dict)
        else None
    )
    if not isinstance(handle, str) or not _HANDLE_RE.fullmatch(handle):
        errors.append("contributor.handle must be <=40 chars of letters/digits/space/.-_")
    forbidden = _find_forbidden(payload)
    if forbidden is not None:
        errors.append("submission must not carry machine-identifying keys")
    if not _is_json(payload):
        errors.append("submission must hold JSON values with finite numbers and valid text")
    return errors


def store_contribution(
    payload: dict[str, Any],
    handle: str = "",
    *,
    path: Path | None = None,
    max_bytes: int = DEFAULT_DATABANK_MAX_BYTES,
    max_records: int = DEFAULT_DATABANK_MAX_RECORDS,
) -> dict[str, Any]:
    """Validate and append a submission to the local databank (opt-in path).

    The caller's payload is not changed. The handle is trimmed and limited to
    40 characters before validation. A rejected submission creates no databank
    directory or file and appends no record.

    Parameters
    ----------
    payload : dict[str, Any]
        The submission.
    handle : str, default=""
        Name that the contributor wants to show.
    path : Path | None, default=None
        The databank; the default one without it.
    max_bytes : int, default=DEFAULT_DATABANK_MAX_BYTES
        Largest size of the databank in bytes.
    max_records : int, default=DEFAULT_DATABANK_MAX_RECORDS
        Largest number of its records.

    Returns
    -------
    dict[str, Any]
        The record as it was stored.

    Raises
    ------
    BenchmarkSubmissionRefused
        Joined authored violations when schema or privacy validation fails.
        This remains compatible with existing ``ValueError`` handlers.

    Notes
    -----
    A called function raises ``OSError``: the validated submission could not be appended to the
    databank.
    """
    payload = dict(payload)
    payload["contributor"] = {"handle": handle.strip()[:40]}
    errors = validate_submission(payload)
    if errors:
        raise BenchmarkSubmissionRefused("; ".join(errors))
    append_databank(path or _DATABANK_FILE, payload, max_bytes=max_bytes, max_records=max_records)
    return {"stored": True, "schema_version": SUBMISSION_SCHEMA_VERSION}


def load_databank(
    *,
    path: Path | None = None,
    limit: int = 100,
    offset: int = 0,
    max_bytes: int = DEFAULT_DATABANK_MAX_BYTES,
    max_records: int = DEFAULT_DATABANK_MAX_RECORDS,
) -> list[dict[str, Any]]:
    """Return one bounded page of stored contributions."""
    return read_databank(
        path or _DATABANK_FILE,
        limit=limit,
        offset=offset,
        max_bytes=max_bytes,
        max_records=max_records,
    )


def databank_leaderboard(
    *,
    path: Path | None = None,
    limit: int = 100,
    offset: int = 0,
    max_bytes: int = DEFAULT_DATABANK_MAX_BYTES,
    max_records: int = DEFAULT_DATABANK_MAX_RECORDS,
) -> dict[str, Any]:
    """Rank the whole databank by its fastest backends and return one page of that order.

    A stored row that :func:`validate_submission` refuses, from an edited file or an older
    release, is left out; it stays in the databank.

    Parameters
    ----------
    path : Path | None, default=None
        File of the store; None takes the one of this account.
    limit : int, default=100
        Most entries of the page, 1 to 1000.
    offset : int, default=0
        Better entries before the page.
    max_bytes : int, default=DEFAULT_DATABANK_MAX_BYTES
        Byte budget of the store.
    max_records : int, default=DEFAULT_DATABANK_MAX_RECORDS
        Record budget of the store.

    Returns
    -------
    dict[str, Any]
        ``entries``, the greatest speed-up first and equal ones in the order of arrival, and
        ``count``, how many of them the page holds.

    Notes
    -----
    A called function raises ``BenchmarkDatabankCapacityError``: the store is beyond one of its
    budgets.

    A called function raises ``BenchmarkDatabankDamaged``: a stored line holds no contribution.

    A called function raises ``ValueError``: the page is outside its bounds.
    """
    require_page(limit, offset, max_records)
    entries: list[dict[str, Any]] = []
    for row in iterate_databank(
        path or _DATABANK_FILE, max_bytes=max_bytes, max_records=max_records
    ):
        if validate_submission(row):
            continue
        fastest = max(row["backends"], key=lambda b: b.get("speedup_over_python", 0.0))
        entries.append(
            {
                "cpu": row["environment"].get("cpu", "unknown"),
                "handle": row["contributor"].get("handle", ""),
                "fastest_backend": fastest["backend"],
                "speedup": fastest.get("speedup_over_python", 0.0),
                "workload": row["workload"],
            }
        )
    entries.sort(key=lambda e: e["speedup"], reverse=True)
    page = entries[offset : offset + limit]
    return {"count": len(page), "entries": page}
