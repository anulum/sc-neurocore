# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio replay pack: an experiment another process can re-run

"""A sealed, re-runnable record of one Studio experiment.

An export is only useful if running it reproduces the experiment it came from.
A replay pack therefore carries three separable things.

**The request that re-resolves.** Not the executed keyword arguments — those
are private to :mod:`sc_neurocore.studio.experiment_spec` — but the public
request fields, with any drawn randomness pinned, so that
:func:`~sc_neurocore.studio.experiment_spec.resolve_experiment` in another
process produces the same effective experiment. A fresh stochastic trial is
pinned to the seed it drew and sealed as a replay; a pack is never a lottery.

**The identity of the experiment.** ``experiment_identity_sha256`` digests the
scientific blocks of the specification — model revision, numerical profile,
steps, parameters, initial state, protocol, randomness, backend — and
deliberately excludes the runtime block and the cache key. The identity is what
must be unchanged for a replay to mean anything; the runtime is what must be
*reported* when it differs. How many steps a route admits is a condition of the
run and no part of the experiment. Packs up to version 3 sealed that limit, so
the installed experiment is written in their form before the two are compared.

**The complete expectation.** Every spike event, full scalar and vector samples
with a digest per trace, the initial and final state, the drive digest and the
run statistics. Comparison is exact on events and digests, and falls back to a
stated numerical tolerance that reports the largest deviation it found. A
replay never "passes" because two spike counts happen to agree. What a pack says
twice has to agree before it runs: events with their digest and number, summaries
with their samples, and statistics with the events.

Verification refuses before anything executes: an unsupported schema, a model
that is not in the installed catalogue, an experiment identity that no longer
resolves the same way, a drifted model revision, or a drifted runtime. Runtime
drift can be admitted explicitly, never silently. A model descriptor that changed
only outside its contract, for example in its tags, counts as runtime drift.

An installed package can also refuse the admitted experiment itself: a later release
may refuse equations that the sealing one still ran. That is a refusal too, with the
stage ``run``, and not a run with another result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from sc_neurocore._version import VERSION
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.event_detection import DEFAULT_EVENT_DETECTION
from sc_neurocore.studio.evidence_seal import whole_double
from sc_neurocore.studio.experiment_spec import (
    MODEL_REQUEST_FIELDS,
    ODE_REQUEST_FIELDS,
    ExperimentRejected,
    ExperimentSpec,
    resolve_experiment,
    run_experiment,
)
from sc_neurocore.studio.model_run_contract import (
    CATALOGUE_CURRENT_DEFAULTS,
    DEFAULT_CATALOGUE_CURRENT,
)
from sc_neurocore.studio.module_revisions import computes_the_same
from sc_neurocore.studio.simulation import MAX_STEPS, spike_statistics

REPLAY_PACK_SCHEMA_VERSION = "studio.replay-pack.v4"
_LEGACY_CLOCK_VERSIONS = frozenset({"studio.replay-pack.v1", "studio.replay-pack.v2"})
#: Versions that sealed the step limit of a route with the experiment.
_SEALED_LIMIT_VERSIONS = _LEGACY_CLOCK_VERSIONS | {"studio.replay-pack.v3"}
SUPPORTED_REPLAY_PACK_SCHEMA_VERSIONS = _SEALED_LIMIT_VERSIONS | {REPLAY_PACK_SCHEMA_VERSION}
#: Twice the largest error of a statistic in an older pack: release 4.3.0 rounded them to 2, 3 and
#: 4 decimals, and the last one is rounded today too.
_ROUNDED_STATISTICS = {"rate_hz": 0.01, "isi_mean_ms": 0.001, "isi_cv": 0.0002}
_SEALED_LIMIT_SPEC_VERSION = "studio.experiment-spec.v1"
DEFAULT_STATE_TOLERANCE = 0.0
MAX_PACK_BYTES = 32 * 1024 * 1024

#: Specification blocks that carry the science of the experiment. The runtime
#: block and the cache key are excluded on purpose: a different interpreter is
#: reportable drift, not a different experiment.
IDENTITY_BLOCKS = (
    "schema_version",
    "source",
    "model",
    "equations",
    "numerical",
    "steps",
    "parameters",
    "initial_state",
    "initial_state_source",
    "protocol",
    "randomness",
    "backend",
)

#: What a digest in the model block of an experiment stands for, in the reason of a refusal.
_REVISED = {"descriptor_sha256": "another descriptor", "module_sha256": "another module file"}

RefusalStage = Literal["schema", "request", "identity", "revision", "runtime", "run"]
Verdict = Literal["match", "match-within-tolerance", "mismatch"]


class ReplayRejected(AuthoredRefusal):
    """Raised when a pack cannot be replayed, so that there is no result to compare.

    Parameters
    ----------
    stage : RefusalStage
        Which admission step refused, before anything was executed, or ``run`` where the
        admitted experiment could not be built or stopped before its last step.
    reason : str
        Deliberately authored explanation; never generated exception text.
    differences : Sequence[str], default=()
        Named blocks or fields that differ, for a drift refusal.
    """

    def __init__(
        self, *, stage: RefusalStage, reason: str, differences: Sequence[str] = ()
    ) -> None:
        super().__init__(f"{stage}: {reason}")
        self.stage: RefusalStage = stage
        self.reason = reason
        self.differences = tuple(differences)

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "error": "replay_refused",
            "stage": self.stage,
            "reason": self.reason,
            "differences": list(self.differences),
        }


@dataclass(frozen=True, slots=True)
class ReplayAdmission:
    """The outcome of admitting a pack, before the experiment runs.

    Attributes
    ----------
    spec : ExperimentSpec
        The experiment re-resolved in this process.
    identity_sha256 : str
        Identity digest that the pack is sealed under.
    runtime_differences : tuple[str, ...], default=()
        Runtime fields that differ from the sealed environment, and
        ``model.descriptor_sha256`` or ``model.module_sha256`` for a revised file
        of the model. Non-empty only when the caller admitted runtime drift explicitly.
    descriptor_revision : Mapping[str, object] | None, default=None
        The ``sealed`` and the ``installed`` digest of a model descriptor that
        changed although its contract did not.
    module_revision : Mapping[str, object] | None, default=None
        The ``sealed`` and the ``installed`` digest of a model file that changed
        although it computes the same.
    sealed_step_limit : object, default=None
        The step limit that a pack up to version 3 holds beside the steps.
    """

    spec: ExperimentSpec
    identity_sha256: str
    runtime_differences: tuple[str, ...] = ()
    descriptor_revision: Mapping[str, object] | None = None
    module_revision: Mapping[str, object] | None = None
    sealed_step_limit: object = None

    @property
    def installed_identity_sha256(self) -> str:
        """Return the identity digest of the experiment as it resolves here.

        It is written in the form of the pack, so it differs from the sealed one
        only by an admitted descriptor revision.
        """
        public = _with_step_limit(self.spec.public, self.sealed_step_limit)
        return experiment_identity_sha256(public)


def _canonical_json(value: Any) -> Any:
    """Return a value in the form every JSON implementation agrees on.

    JSON has one number type. Python distinguishes ``1000`` from ``1000.0`` and
    a browser's ``JSON.stringify`` does not, so a pack that travels through the
    browser comes back with its integral floats narrowed to integers. Digesting
    the raw Python types would call that a corrupt document. Integral floats are
    therefore canonicalised to integers before hashing, and mapping keys are
    ordered, so the digest describes the JSON value rather than the Python
    objects that happened to carry it. An integer that carries a browser's
    digits of a whole double is read as that double; a seed keeps its digits.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, int):
        whole = whole_double(value)
        return value if whole is None else whole
    if isinstance(value, Mapping):
        return {
            str(key): item if key == "seed" and isinstance(item, int) else _canonical_json(item)
            for key, item in sorted(value.items())
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_json(item) for item in value]
    return value


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        _canonical_json(payload),
        allow_nan=False,
        default=str,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_floats(values: Sequence[float]) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _sha256_ints(values: Sequence[int]) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.int64))
    return hashlib.sha256(array.tobytes()).hexdigest()


def experiment_identity(public: Mapping[str, Any]) -> dict[str, Any]:
    """Return the scientific blocks of a public specification.

    Parameters
    ----------
    public : Mapping[str, Any]
        A public :class:`~sc_neurocore.studio.experiment_spec.ExperimentSpec`
        projection.

    Returns
    -------
    dict[str, Any]
        The blocks named in :data:`IDENTITY_BLOCKS` that the specification
        actually carries, in that order.
    """
    return {name: public[name] for name in IDENTITY_BLOCKS if name in public}


def experiment_identity_sha256(public: Mapping[str, Any]) -> str:
    """Return the digest of a specification's scientific identity."""
    return _sha256_json(experiment_identity(public))


def _environment_block() -> dict[str, str]:
    return {
        "package_version": VERSION,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.system(),
        "machine": platform.machine(),
    }


def pinned_request(request: Mapping[str, Any], spec: ExperimentSpec) -> dict[str, Any]:
    """Return the request fields that re-resolve to this experiment.

    A drawn or defaulted seed is written back into the request and the trial is
    sealed as ``replay``, so the pack reproduces the run it recorded instead of
    drawing new randomness. A deterministic experiment carries no seed, because
    the run contract refuses one. The event rule is written only where it is not
    the one that a request without it has.

    Parameters
    ----------
    request : Mapping[str, Any]
        The original request. Unknown keys are dropped here rather than
        travelling into the pack.
    spec : ExperimentSpec
        The experiment resolved from that request.

    Returns
    -------
    dict[str, Any]
        A JSON-safe request with pinned randomness.
    """
    fields = ODE_REQUEST_FIELDS if spec.source == "ode" else MODEL_REQUEST_FIELDS
    pinned = {key: request[key] for key in fields if key in request and request[key] is not None}
    if pinned.get("detection") == DEFAULT_EVENT_DETECTION:
        del pinned["detection"]
    if spec.source == "model" and pinned.get("name") in CATALOGUE_CURRENT_DEFAULTS:
        pinned.setdefault("current", spec.public["protocol"]["current"])
    if spec.source == "model" and "params" in pinned:
        pinned["params"] = dict(pinned["params"])
    randomness = spec.public["randomness"]
    if randomness["kind"] == "none":
        pinned.pop("seed", None)
        pinned["trial"] = "replay"
        return pinned
    pinned["seed"] = int(randomness["seed"])
    pinned["trial"] = "replay"
    if spec.source == "model":
        params = pinned.get("params", {})
        params.pop("seed", None)
        if params:
            pinned["params"] = params
        else:
            pinned.pop("params", None)
    return pinned


def pinned_experiment(
    request: Mapping[str, Any], resolved: ExperimentSpec
) -> tuple[dict[str, Any], ExperimentSpec]:
    """Return the pinned request and the experiment that it resolves to.

    The specification records where a seed came from and which trial was asked for. A
    request that drew its seed, took the default of a model or asked for a fresh trial
    therefore has another digest than its pinned form, although both run the same trial.
    An export carries the pinned request and needs the digest of that one.

    Parameters
    ----------
    request : Mapping[str, Any]
        The original request.
    resolved : ExperimentSpec
        The experiment resolved from that request. The pinned form is admitted with
        as many steps as it has.

    Returns
    -------
    tuple[dict[str, Any], ExperimentSpec]
        The request with pinned randomness, and the experiment another process resolves
        from it.
    """
    sealed = pinned_request(request, resolved)
    return sealed, resolve_experiment(sealed, max_steps=max(MAX_STEPS, resolved.n_steps))


def replay_expectation(result: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise a run result into the complete expectation a replay must meet.

    Every scalar and vector trace contributes full samples and a float64 digest,
    permitting a pointwise error bound rather than a summary comparison.
    Spike events are carried in full: they are the
    observable a spiking experiment exists to produce.

    Parameters
    ----------
    result : Mapping[str, Any]
        A result from
        :func:`~sc_neurocore.studio.experiment_spec.run_experiment`.

    Returns
    -------
    dict[str, Any]
        The expectation block of a replay pack.

    Raises
    ------
    ReplayRejected
        When raw trajectories are omitted; display projections cannot replace them.
    """
    raw = result.get("raw")
    raw_included = bool(isinstance(raw, Mapping) and raw.get("included"))
    if not raw_included or not isinstance(raw, Mapping):
        raise ReplayRejected(stage="schema", reason="complete raw traces are required for replay")
    if raw.get("vector_snapshots_only"):
        raise ReplayRejected(
            stage="schema", reason="vector trajectories are missing from raw evidence"
        )
    spikes = [int(index) for index in result.get("spikes", [])]
    traces = raw["states"]
    drive = list(raw["drive"])
    states: dict[str, Any] = {}
    for name in sorted(traces):
        values = traces[name]
        states[name] = {
            "sha256": _sha256_floats(values),
            "n_samples": len(values),
            "samples": list(values),
            "first": float(values[0]) if values else None,
            "last": float(values[-1]) if values else None,
            "min": float(np.min(values)) if values else None,
            "max": float(np.max(values)) if values else None,
        }
    stats = result.get("stats") or {}
    return {
        "trace_source": "raw" if raw_included else "display",
        "n_steps": int(result["n_steps"]),
        "dt": float(result["dt"]),
        "spike_count": int(result.get("spike_count", len(spikes))),
        "spikes": spikes,
        "spikes_sha256": _sha256_ints(spikes),
        "states": states,
        "vector_states": {
            str(name): {
                "sha256": _sha256_floats(values),
                "n_samples": len(values),
                "samples": values,
            }
            for name, values in raw.get("vector_states", {}).items()
        },
        "initial_state": dict(result.get("initial_state") or {}),
        "final_state": dict(result.get("final_state") or {}),
        "drive_sha256": _sha256_floats(drive),
        "statistics": {
            "rate_hz": stats.get("rate_hz"),
            "isi_mean_ms": stats.get("isi_mean_ms"),
            "isi_cv": stats.get("isi_cv"),
        },
    }


def build_replay_pack(request: Mapping[str, Any], *, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    """Resolve, pin, execute and seal one experiment into a replay pack.

    The pack is built from the *pinned* experiment, so what it promises is
    exactly what a replay of it produces. A fresh stochastic trial is executed
    once with the seed it drew. The run contract refuses an unknown model, an
    unknown parameter or an unsupported step with ``ModelInputError``, and the
    experiment contract invalid randomness, a request without a complete step
    or an oversized run with ``ExperimentRejected``.

    Parameters
    ----------
    request : Mapping[str, Any]
        A Studio simulate request (catalogue model or equation playground).
    max_steps : int, default=MAX_STEPS
        Largest step count; a larger run is refused by the experiment
        contract, because no job builds a pack.

    Returns
    -------
    dict[str, Any]
        A supported Studio replay pack.

    Raises
    ------
    ReplayRejected
        The sealed pack would be larger than the file that a replay reads.
    """
    first = resolve_experiment(request, max_steps=max_steps, has_job=False)
    sealed_request, spec = pinned_experiment(request, first)
    result = run_experiment(spec)
    public = spec.public
    pack = {
        "schema_version": REPLAY_PACK_SCHEMA_VERSION,
        "source": spec.source,
        "request": sealed_request,
        "experiment": public,
        "experiment_sha256": spec.experiment_sha256,
        "experiment_identity_sha256": experiment_identity_sha256(public),
        "expectation": replay_expectation(result),
        "environment": _environment_block(),
        "runner": {
            "module": "sc_neurocore.studio.replay_pack",
            "command": "python -m sc_neurocore.studio.replay_pack <pack.json>",
            "entrypoint": "sc_neurocore.studio.replay_pack.replay_pack",
        },
    }
    if len(json.dumps(pack, allow_nan=False).encode("utf-8")) > MAX_PACK_BYTES:
        raise ReplayRejected(stage="schema", reason="replay pack exceeds the file size limit")
    return pack


def _require_mapping(pack: Any) -> Mapping[str, Any]:
    if not isinstance(pack, Mapping):
        raise ReplayRejected(stage="schema", reason="a replay pack must be a JSON object")
    return pack


def _admit_schema(pack: Mapping[str, Any]) -> None:
    version = pack.get("schema_version")
    if not isinstance(version, str) or version not in SUPPORTED_REPLAY_PACK_SCHEMA_VERSIONS:
        raise ReplayRejected(
            stage="schema",
            reason=(
                f"unsupported pack schema {version!r}; this installation replays "
                f"{', '.join(sorted(SUPPORTED_REPLAY_PACK_SCHEMA_VERSIONS))}"
            ),
        )
    for key in ("request", "experiment", "expectation", "environment"):
        if not isinstance(pack.get(key), Mapping):
            raise ReplayRejected(
                stage="schema", reason=f"pack field {key!r} is missing or not an object"
            )
    if version != "studio.replay-pack.v1":
        major = version.rsplit(".", 1)[-1]
        expectation = pack["expectation"]
        if expectation.get("trace_source") != "raw":
            raise ReplayRejected(stage="schema", reason=f"{major} requires full raw trace evidence")
        for group in ("states", "vector_states"):
            if not isinstance(expectation.get(group), Mapping):
                raise ReplayRejected(stage="schema", reason=f"{major} requires {group}")
            for name, block in expectation[group].items():
                if not isinstance(block, Mapping) or "samples" not in block:
                    raise ReplayRejected(stage="schema", reason=f"{group}.{name}: missing samples")
                try:
                    samples = np.asarray(block["samples"], dtype=np.float64)
                    valid = (
                        samples.ndim >= 1
                        and samples.shape[0] == expectation["n_steps"]
                        and samples.shape[0] == block["n_samples"]
                        and np.isfinite(samples).all()
                        and _sha256_floats(block["samples"]) == block["sha256"]
                    )
                except (KeyError, OverflowError, TypeError, ValueError):
                    valid = False
                if not valid:
                    raise ReplayRejected(
                        stage="schema", reason=f"{group}.{name}: invalid sample evidence"
                    )
    _admit_identity(pack)


def _admit_identity(pack: Mapping[str, Any]) -> None:
    if not isinstance(pack.get("experiment_identity_sha256"), str):
        raise ReplayRejected(
            stage="schema", reason="pack field 'experiment_identity_sha256' is missing"
        )
    try:
        sealed = experiment_identity_sha256(pack["experiment"])
    except ValueError as exc:
        raise ReplayRejected(
            stage="schema", reason="the specification of the pack holds a number without a value"
        ) from exc
    if sealed != pack["experiment_identity_sha256"]:
        raise ReplayRejected(
            stage="schema",
            reason=(
                "the pack's sealed identity digest does not describe its own specification; "
                "the document is corrupt or was edited after it was written"
            ),
        )


def _as_double(value: object) -> float | None:
    """Return a JSON number as a double, or ``None`` for another value or one beyond a double."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def _as_doubles(values: object) -> npt.NDArray[np.float64] | None:
    """Return JSON numbers as an array of doubles, or ``None`` when they cannot become one."""
    try:
        return np.asarray(values, dtype=np.float64)
    except (OverflowError, TypeError, ValueError):
        return None


def _event_faults(expectation: Mapping[str, Any]) -> list[str]:
    """Name what the sealed spike events, their digest and their number say against each other."""
    spikes = expectation.get("spikes")
    if not isinstance(spikes, list) or not all(
        type(step) is int and 0 <= step < 2**63 for step in spikes
    ):
        return ["spike events: not a list of steps"]
    faults = []
    if _sha256_ints(spikes) != expectation.get("spikes_sha256"):
        faults.append("spike events: the sealed list does not match its digest")
    if len(spikes) != expectation.get("spike_count"):
        faults.append("spike events: the sealed list does not match its number")
    return faults


def _summary_faults(name: str, block: object) -> list[str]:
    """Name every sealed summary of one trace that its samples do not give."""
    samples = block.get("samples") if isinstance(block, Mapping) else None
    if not isinstance(block, Mapping) or samples is None:
        return []  # version 1 has no samples, and another shape is refused with the samples
    values = _as_doubles(samples)
    if values is None or values.ndim != 1 or values.size == 0:
        return []
    faults = []
    for key, value in (
        ("first", values[0]),
        ("last", values[-1]),
        ("min", values.min()),
        ("max", values.max()),
    ):
        sealed = block.get(key)
        # A browser writes a large whole double with other digits: compare the doubles.
        if _as_double(sealed) != value:
            faults.append(f"state {name}: sealed {key} {sealed!r}, its samples give {value:.17g}")
    return faults


def _statistic_agrees(sealed: object, given: float | None, bound: float) -> bool:
    """Tell whether a sealed statistic is the given one; ``None`` stands for an undefined one."""
    number = _as_double(sealed)
    if number is None or given is None:
        return sealed is None and given is None
    return math.isclose(number, given, rel_tol=1e-9, abs_tol=bound)


def _statistic_faults(expectation: Mapping[str, Any], *, rounded: bool) -> list[str]:
    """Name every statistic that is missing or that the sealed spike events do not give."""
    sealed = expectation.get("statistics")
    if not isinstance(sealed, Mapping):
        return ["statistics: missing or not an object"]
    try:
        given = spike_statistics(
            expectation["spikes"], float(expectation["dt"]), int(expectation["n_steps"])
        )
    except (KeyError, OverflowError, TypeError, ValueError, AuthoredRefusal):
        return ["statistics: the sealed steps give no firing rate"]
    faults = []
    for key, bound in _ROUNDED_STATISTICS.items():
        if key not in sealed:
            faults.append(f"statistics: {key} is missing")
        elif not _statistic_agrees(sealed[key], given[key], bound if rounded else 0.0):
            faults.append(
                f"statistics: sealed {key} {sealed[key]!r}, the sealed events give {given[key]!r}"
            )
    return faults


def _contradictions(expectation: Mapping[str, Any], *, rounded: bool) -> list[str]:
    """Name every place where an expectation contradicts itself.

    Packs up to version 3 may hold statistics that release 4.3.0 rounded.
    """
    faults = _event_faults(expectation) or _statistic_faults(expectation, rounded=rounded)
    states = expectation.get("states")
    if isinstance(states, Mapping):
        for name in sorted(states):
            faults.extend(_summary_faults(name, states[name]))
    return faults


def _admit_expectation(pack: Mapping[str, Any]) -> None:
    faults = _contradictions(
        pack["expectation"], rounded=pack["schema_version"] in _SEALED_LIMIT_VERSIONS
    )
    if faults:
        raise ReplayRejected(
            stage="schema",
            reason=(
                "the pack contradicts itself; the document is corrupt or was edited after it "
                f"was written: {faults[0]}"
            ),
            differences=faults,
        )


def _admit_request(pack: Mapping[str, Any]) -> dict[str, Any]:
    request = dict(pack["request"])
    source = pack.get("source")
    allowed = set(ODE_REQUEST_FIELDS if source == "ode" else MODEL_REQUEST_FIELDS)
    unknown = sorted(set(request) - allowed)
    if unknown:
        raise ReplayRejected(
            stage="request",
            reason=f"the pack request carries fields this contract does not execute: {', '.join(unknown)}",
            differences=unknown,
        )
    if source == "ode":
        if not request.get("equations"):
            raise ReplayRejected(stage="request", reason="an equation pack carries no equations")
    elif not isinstance(request.get("name"), str) or not request["name"]:
        raise ReplayRejected(stage="request", reason="a model pack carries no model name")
    elif request["name"] in CATALOGUE_CURRENT_DEFAULTS:
        # Earlier packs used the original catalogue current when they omitted it.
        request.setdefault("current", DEFAULT_CATALOGUE_CURRENT)
    return request


def _block_differences(sealed: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """Name the blocks that differ, comparing JSON values rather than Python types."""
    names = sorted(set(sealed) | set(current))
    return [
        name
        for name in names
        if _canonical_json(sealed.get(name)) != _canonical_json(current.get(name))
    ]


def _admit_runtime(pack: Mapping[str, Any], *, allow_runtime_drift: bool) -> tuple[str, ...]:
    sealed = dict(pack["environment"])
    current = _environment_block()
    differences = tuple(_block_differences(sealed, current))
    if not differences:
        return ()
    if not allow_runtime_drift:
        detail = ", ".join(
            f"{name}: pack {sealed.get(name)!r} vs installed {current.get(name)!r}"
            for name in differences
        )
        raise ReplayRejected(
            stage="runtime",
            reason=(
                f"the runtime that sealed this pack is not the runtime replaying it ({detail}); "
                "replay with runtime drift admitted if the difference is acceptable"
            ),
            differences=list(differences),
        )
    return differences


def _sealed_step_limit(document: Mapping[str, Any]) -> object:
    """Return the step limit that a pack of an earlier version holds, if it does."""
    steps = document["experiment"].get("steps")
    if document["schema_version"] not in _SEALED_LIMIT_VERSIONS or not isinstance(steps, Mapping):
        return None
    return steps.get("synchronous_limit")


def _with_step_limit(public: Mapping[str, Any], limit: object) -> Mapping[str, Any]:
    """Return a specification as an earlier version sealed it under a step limit.

    The limit comes from the pack. It has no say in the comparison, because the
    limit of the present caller has already admitted the run.
    """
    if limit is None:
        return public
    return {
        **public,
        "schema_version": _SEALED_LIMIT_SPEC_VERSION,
        "steps": {**public["steps"], "synchronous_limit": limit},
    }


def _model_revisions(
    sealed: Mapping[str, Any], installed: Mapping[str, Any]
) -> dict[str, dict[str, object]] | None:
    """Return both digests of each revised file if two experiments differ in nothing else.

    The contract digest covers what a run computes with: name, state, parameters,
    integration and dynamics, and the acceptance criteria too. Where it is the
    same, the descriptor changed only elsewhere, for example in its tags.
    Without a contract digest nothing shows it. The file of the model counts only
    if the earlier one is known to compute the same.
    """
    was = sealed.get("model")
    now = installed.get("model", {})
    if (
        not isinstance(was, Mapping)
        or not now.get("descriptor_contract_digest")
        or _block_differences(sealed, installed) != ["model"]
    ):
        return None
    changed = _block_differences(was, now)
    revised = {"descriptor_sha256"}
    if computes_the_same(now["module"], was.get("module_sha256")):
        revised.add("module_sha256")
    if not revised.issuperset(changed):
        return None
    return {name: {"sealed": was.get(name), "installed": now[name]} for name in changed}


def verify_replay_pack(
    pack: Mapping[str, Any],
    *,
    allow_runtime_drift: bool = False,
    max_steps: int = MAX_STEPS,
) -> ReplayAdmission:
    """Admit a pack for replay, refusing before any side effect.

    The pack's request is re-resolved against the installed package and the
    resulting scientific identity is compared with the sealed one. Nothing is
    executed until every refusal has been ruled out.

    Parameters
    ----------
    pack : Mapping[str, Any]
        A supported Studio replay pack.
    allow_runtime_drift : bool, default=False
        Admit a package, interpreter, NumPy or platform difference, or a model
        descriptor revised without a change of its contract, and report it,
        instead of refusing. Never implicit.
    max_steps : int, default=MAX_STEPS
        Largest synchronous step count for the re-resolved run.

    Returns
    -------
    ReplayAdmission
        The re-resolved experiment and any admitted runtime differences.

    Raises
    ------
    ReplayRejected
        Unsupported schema, unexecutable request, model or experiment drift, or
        unadmitted runtime drift.
    """
    document = _require_mapping(pack)
    try:
        return _admission(document, allow_runtime_drift=allow_runtime_drift, max_steps=max_steps)
    except RecursionError as exc:
        raise ReplayRejected(
            stage="schema", reason="the pack nests its values deeper than any run does"
        ) from exc


def _admission(
    document: Mapping[str, Any], *, allow_runtime_drift: bool, max_steps: int
) -> ReplayAdmission:
    """Make the checks of :func:`verify_replay_pack` one after the other."""
    _admit_schema(document)
    _admit_expectation(document)
    request = _admit_request(document)
    runtime_differences = _admit_runtime(document, allow_runtime_drift=allow_runtime_drift)
    try:
        spec = resolve_experiment(
            request,
            max_steps=max_steps,
            legacy_clock=document["schema_version"] in _LEGACY_CLOCK_VERSIONS,
        )
    except ExperimentRejected as exc:
        raise ReplayRejected(
            stage="identity",
            reason=f"the sealed request no longer resolves here ({exc.field}: {exc.reason})",
            differences=[exc.field],
        ) from exc
    except Exception as exc:
        raise ReplayRejected(
            stage="identity",
            reason="the sealed request no longer resolves here",
        ) from exc
    limit = _sealed_step_limit(document)
    public = _with_step_limit(spec.public, limit)
    identity = experiment_identity_sha256(public)
    revisions: dict[str, dict[str, object]] = {}
    if identity != document["experiment_identity_sha256"]:
        sealed_identity = experiment_identity(document["experiment"])
        found = _model_revisions(sealed_identity, experiment_identity(public))
        if found is None:
            differences = _block_differences(sealed_identity, experiment_identity(public))
            raise ReplayRejected(
                stage="identity" if "model" not in differences else "revision",
                reason=(
                    "the installed package resolves a different experiment from the sealed one; "
                    f"differing blocks: {', '.join(differences) or 'none named'}"
                ),
                differences=differences,
            )
        revisions = found
        revised = tuple(f"model.{name}" for name in revisions)
        if not allow_runtime_drift:
            raise ReplayRejected(
                stage="revision",
                reason=(
                    f"the installed model has {' and '.join(_REVISED[name] for name in revisions)} "
                    "than the sealed one, although its state, parameters, integration and "
                    "dynamics are the same; "
                    "replay with runtime drift admitted if the difference is acceptable"
                ),
                differences=revised,
            )
        runtime_differences = (*runtime_differences, *revised)
    return ReplayAdmission(
        spec=spec,
        identity_sha256=document["experiment_identity_sha256"],
        runtime_differences=runtime_differences,
        descriptor_revision=revisions.get("descriptor_sha256"),
        module_revision=revisions.get("module_sha256"),
        sealed_step_limit=limit,
    )


def _trace_deviation(want: object, got: Mapping[str, Any]) -> tuple[str, float | None]:
    """Return why two traces cannot be compared, and how far the samples of others are apart.

    Without a reason and without a deviation both traces have the same digest.
    """
    if not isinstance(want, Mapping):
        return "the sealed trace is not an object", None
    if want.get("n_samples") != got["n_samples"]:
        return f"{got['n_samples']} samples replayed, {want.get('n_samples')} sealed", None
    if "samples" not in want:
        same = want.get("sha256") == got["sha256"]
        return "" if same else "digest differs; full sealed samples unavailable", None
    wanted = _as_doubles(want["samples"])
    actual = _as_doubles(got["samples"])
    if wanted is None or actual is None:
        return "malformed samples", None
    if wanted.ndim == 0 or wanted.shape[0] != want["n_samples"] or not _comparable(wanted, actual):
        return "invalid sample shape or non-finite values", None
    if _sha256_floats(want["samples"]) != want.get("sha256"):
        return "sealed samples do not match their digest", None
    if want["sha256"] == got["sha256"]:
        return "", None
    return "", float(np.max(np.abs(actual - wanted), initial=0.0))


def _comparable(wanted: npt.NDArray[np.float64], actual: npt.NDArray[np.float64]) -> bool:
    """Return whether two arrays have one shape and finite values only."""
    return bool(
        wanted.shape == actual.shape and np.isfinite(wanted).all() and np.isfinite(actual).all()
    )


def _compare_states(
    sealed: Mapping[str, Any], observed: Mapping[str, Any], *, tolerance: float
) -> tuple[list[str], float, bool]:
    """Compare state traces by digest, then by deviation.

    Returns the differences, the largest deviation seen, and whether any trace
    passed only because the caller allowed a tolerance.
    """
    differences: list[str] = []
    worst = 0.0
    tolerated = False
    missing = sorted(set(sealed) - set(observed))
    extra = sorted(set(observed) - set(sealed))
    differences.extend(f"state {name} absent from the replay" for name in missing)
    differences.extend(f"state {name} not in the pack" for name in extra)
    for name in sorted(set(sealed) & set(observed)):
        fault, deviation = _trace_deviation(sealed[name], observed[name])
        if fault:
            differences.append(f"state {name}: {fault}")
        if deviation is None:
            continue
        worst = max(worst, deviation)
        if tolerance == 0.0 or deviation > tolerance:
            differences.append(
                f"state {name}: samples deviate by {deviation:.6g} (tolerance {tolerance:g})"
            )
        else:
            tolerated = True
    return differences, worst, tolerated


def _state_blocks(
    expectation: Mapping[str, Any],
) -> tuple[dict[str, Mapping[str, Any]], list[str]]:
    """Return the four blocks of states of an expectation, and name those that are no object."""
    blocks: dict[str, Mapping[str, Any]] = {}
    faults = []
    for key in ("states", "vector_states", "initial_state", "final_state"):
        block = expectation.get(key) or {}
        if not isinstance(block, Mapping):
            faults.append(f"{key}: not an object")
            block = {}
        blocks[key] = block
    return blocks, faults


def _compare_snapshot(
    key: str, sealed: Mapping[str, Any], observed: Mapping[str, Any], *, tolerance: float
) -> tuple[list[str], float]:
    """Compare the variables at the start or the end of a run; return the largest deviation too."""
    differences = []
    worst = 0.0
    for name in sorted(set(sealed) | set(observed)):
        want = sealed.get(name)
        got = observed.get(name)
        if want is None or got is None:
            differences.append(f"{key}: variable {name} present on one side only")
            continue
        wanted = _as_doubles(want)
        actual = _as_doubles(got)
        if wanted is None or actual is None or not _comparable(wanted, actual):
            differences.append(f"{key}.{name}: invalid shape or non-finite values")
            continue
        deviation = float(np.max(np.abs(actual - wanted), initial=0.0))
        worst = max(worst, deviation)
        if deviation > tolerance:
            differences.append(f"{key}.{name}: {got!r} replayed, {want!r} sealed")
    return differences, worst


def compare_to_expectation(
    expectation: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    tolerance: float = DEFAULT_STATE_TOLERANCE,
) -> dict[str, Any]:
    """Compare a replayed result with a sealed expectation.

    Spike events are compared exactly; a spike train is an observable, not a
    rounding matter. Scalar and vector state traces are compared sample by
    sample when their digests differ. Legacy traces without samples are exact-only;
    extrema never establish a tolerance bound.

    Parameters
    ----------
    expectation : Mapping[str, Any]
        The ``expectation`` block of a replay pack.
    result : Mapping[str, Any]
        The result of replaying the pack's experiment.
    tolerance : float, default=DEFAULT_STATE_TOLERANCE
        Largest absolute state deviation still called a match. Zero means the
        replay must be bit-identical.

    Returns
    -------
    dict[str, Any]
        ``verdict``, the list of ``differences`` and the observed expectation.

    Raises
    ------
    ReplayRejected
        If tolerance is negative/nonfinite or complete raw evidence is unavailable.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ReplayRejected(stage="request", reason="tolerance must be finite and non-negative")
    observed = replay_expectation(result)
    differences = _contradictions(expectation, rounded=True)
    for key in ("n_steps", "spike_count", "dt"):
        if observed[key] != expectation.get(key):
            differences.append(f"{key}: {observed[key]} replayed, {expectation.get(key)} sealed")
    if observed["spikes_sha256"] != expectation.get("spikes_sha256"):
        sealed_spikes = list(expectation.get("spikes") or [])
        first_divergence = next(
            (
                index
                for index, (want, got) in enumerate(zip(sealed_spikes, observed["spikes"]))
                if want != got
            ),
            min(len(sealed_spikes), len(observed["spikes"])),
        )
        differences.append(
            f"spike events diverge at index {first_divergence} "
            f"({len(observed['spikes'])} replayed, {len(sealed_spikes)} sealed)"
        )
    if observed["drive_sha256"] != expectation.get("drive_sha256"):
        differences.append("the drive samples differ from the sealed protocol")
    sealed_blocks, block_faults = _state_blocks(expectation)
    differences.extend(block_faults)
    state_differences, worst, traces_tolerated = _compare_states(
        sealed_blocks["states"], observed["states"], tolerance=tolerance
    )
    differences.extend(state_differences)
    vector_differences, vector_worst, vectors_tolerated = _compare_states(
        sealed_blocks["vector_states"], observed["vector_states"], tolerance=tolerance
    )
    differences.extend(f"vector {difference}" for difference in vector_differences)
    worst = max(worst, vector_worst)
    traces_tolerated = traces_tolerated or vectors_tolerated
    snapshots_tolerated = False
    for key in ("initial_state", "final_state"):
        snapshot_differences, deviation = _compare_snapshot(
            key, sealed_blocks[key], observed[key], tolerance=tolerance
        )
        differences.extend(snapshot_differences)
        worst = max(worst, deviation)
        snapshots_tolerated = snapshots_tolerated or 0.0 < deviation <= tolerance
    # "match" means the replay reproduced the sealed values, not that a
    # deviation happened to fall inside the tolerance the caller allowed.
    exact = not (traces_tolerated or snapshots_tolerated)
    verdict: Verdict
    if differences:
        verdict = "mismatch"
    elif exact:
        verdict = "match"
    else:
        verdict = "match-within-tolerance"
    return {
        "verdict": verdict,
        "differences": differences,
        "worst_state_deviation": worst,
        "tolerance": tolerance,
        "observed": observed,
    }


def replay_pack(
    pack: Mapping[str, Any],
    *,
    allow_runtime_drift: bool = False,
    tolerance: float = DEFAULT_STATE_TOLERANCE,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Admit, execute and judge one replay pack.

    Parameters
    ----------
    pack : Mapping[str, Any]
        A supported Studio replay pack.
    allow_runtime_drift : bool, default=False
        Admit and report a runtime difference or a revised model descriptor
        instead of refusing.
    tolerance : float, default=DEFAULT_STATE_TOLERANCE
        Largest absolute state deviation still called a match.
    max_steps : int, default=MAX_STEPS
        Largest synchronous step count for the replay.

    Returns
    -------
    dict[str, Any]
        The comparison outcome with the sealed identity digest, the digests of
        the experiment as it resolves here, any runtime differences, and both
        digests of a revised model descriptor and of a revised model file.

    Raises
    ------
    ReplayRejected
        From :func:`verify_replay_pack`, before the experiment runs, or with the stage
        ``run`` and the sentence of the refusal if the experiment itself is refused.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ReplayRejected(stage="request", reason="tolerance must be finite and non-negative")
    admission = verify_replay_pack(
        pack, allow_runtime_drift=allow_runtime_drift, max_steps=max_steps
    )
    try:
        result = run_experiment(admission.spec)
    except AuthoredRefusal as exc:
        raise ReplayRejected(stage="run", reason=str(exc)) from exc
    outcome = compare_to_expectation(pack["expectation"], result, tolerance=tolerance)
    outcome["experiment_sha256"] = admission.spec.experiment_sha256
    outcome["experiment_identity_sha256"] = admission.identity_sha256
    outcome["installed_experiment_identity_sha256"] = admission.installed_identity_sha256
    outcome["runtime_differences"] = list(admission.runtime_differences)
    outcome["descriptor_revision"] = admission.descriptor_revision
    outcome["module_revision"] = admission.module_revision
    return outcome


def load_replay_pack(path: Path) -> dict[str, Any]:
    """Read a replay pack from a regular file.

    Parameters
    ----------
    path : Path
        Path to the pack. It must be a regular file (a directory, device or
        dangling symlink is refused) no larger than 32 MiB.

    Returns
    -------
    dict[str, Any]
        The parsed pack; its contents are validated on admission, not here.

    Raises
    ------
    ReplayRejected
        The path is not a readable regular file, is too large, or does not
        contain a JSON object.
    """
    resolved = path.resolve()
    if not resolved.is_file():
        raise ReplayRejected(stage="schema", reason="the replay pack path is not a regular file")
    size = resolved.stat().st_size
    if size > MAX_PACK_BYTES:
        raise ReplayRejected(
            stage="schema",
            reason=f"the replay pack is {size} bytes; the limit is {MAX_PACK_BYTES}",
        )
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except (RecursionError, ValueError) as exc:  # no text, no JSON, or a number too long to read
        raise ReplayRejected(stage="schema", reason="the replay pack is not valid JSON") from exc
    return dict(_require_mapping(document))


def main(argv: Sequence[str] | None = None) -> int:
    """Replay a pack from the command line.

    Exit code 0 means the experiment reproduced, 1 that it did not, and 2 that
    the pack or its experiment was refused, so that there is nothing to compare.
    """
    parser = argparse.ArgumentParser(
        prog="python -m sc_neurocore.studio.replay_pack",
        description="Replay a sealed SC-NeuroCore Studio experiment and compare it in full.",
    )
    parser.add_argument("pack", type=Path, help="path to a Studio replay-pack JSON file")
    parser.add_argument(
        "--allow-runtime-drift",
        action="store_true",
        help="admit a package, interpreter, NumPy or platform difference, or new tags and "
        "texts in the descriptor of the model, and report it",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_STATE_TOLERANCE,
        help="largest absolute state deviation still called a match (default: exact)",
    )
    parser.add_argument("--json", action="store_true", help="print the full outcome as JSON")
    args = parser.parse_args(argv)
    try:
        document = load_replay_pack(args.pack)
        outcome = replay_pack(
            document,
            allow_runtime_drift=args.allow_runtime_drift,
            tolerance=args.tolerance,
        )
    except ReplayRejected as exc:
        print(json.dumps(exc.to_public_detail(), indent=2, allow_nan=False), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(outcome, indent=2, default=str, allow_nan=False))
    else:
        print(f"verdict: {outcome['verdict']}")
        print(f"experiment: {outcome['experiment_identity_sha256']}")
        for difference in outcome["differences"]:
            print(f"  - {difference}")
        for difference in outcome["runtime_differences"]:
            print(f"  ~ runtime drift admitted: {difference}")
        for name in ("descriptor", "module"):
            if revision := outcome[f"{name}_revision"]:
                print(f"  ~ {name}: sealed {revision['sealed']}, here {revision['installed']}")
    return 0 if outcome["verdict"] != "mismatch" else 1


__all__ = [
    "DEFAULT_STATE_TOLERANCE",
    "IDENTITY_BLOCKS",
    "MAX_PACK_BYTES",
    "MODEL_REQUEST_FIELDS",
    "ODE_REQUEST_FIELDS",
    "REPLAY_PACK_SCHEMA_VERSION",
    "SUPPORTED_REPLAY_PACK_SCHEMA_VERSIONS",
    "ReplayAdmission",
    "ReplayRejected",
    "build_replay_pack",
    "compare_to_expectation",
    "experiment_identity",
    "experiment_identity_sha256",
    "load_replay_pack",
    "main",
    "pinned_experiment",
    "pinned_request",
    "replay_expectation",
    "replay_pack",
    "verify_replay_pack",
]


if __name__ == "__main__":
    raise SystemExit(main())
