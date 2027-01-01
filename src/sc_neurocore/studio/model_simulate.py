# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio model simulation entrypoints

"""Python and optional Rust batch simulation for Studio model runs.

Every run first resolves its effective inputs through
:mod:`sc_neurocore.studio.model_run_contract`, so an invalid request is rejected
before any model is constructed, and a numerical failure is reported with its
step instead of being replaced by a silent zero. The Python path records the
model-declared state layout (:mod:`sc_neurocore.studio.state_layout`) at every
step and returns the complete raw result next to a separate display projection
(:mod:`sc_neurocore.studio.trace_projection`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

try:
    from sc_neurocore_engine.studio import get_batch_simulate
except ImportError:

    def get_batch_simulate() -> Callable[..., Any]:
        """Return the optional Rust batch simulator or raise when unavailable."""
        raise ImportError("Studio Rust batch simulator unavailable")


from sc_neurocore.studio.model_run_contract import (
    CATALOGUE_CURRENT_DEFAULTS,
    DEFAULT_CATALOGUE_CURRENT,
    DriveTrace,
    ModelRunInputs,
    ModelSimulationFailure,
    resolve_drive_trace,
    resolve_model_run_inputs,
    run_receipt,
)
from sc_neurocore.studio.runtime_state_packet import (
    RUST_BATCH_PACKET,
    PacketCoverage,
    packet_coverage,
    validate_scalar_trace,
    validate_spike_indices,
)
from sc_neurocore.studio.simulation import MAX_STEPS, _spike_stats
from sc_neurocore.studio.state_layout import (
    ObservedState,
    Snapshot,
    StateLayout,
    StateObservationError,
    attribute_fingerprints,
    declared_state,
    observe_layout,
    read_variable,
    snapshot,
    undeclared_mutations,
)
from sc_neurocore.studio.trace_projection import RAW_ELEMENT_BUDGET, custody_payload

_RUST_INITIAL_SNAPSHOT_NOTE = "the Rust batch backend exposes no initial snapshot"


class RustStudioBackendUnavailable(ImportError):
    """Raised when the Studio Rust batch-simulation path is unavailable."""


class RustStudioBackendError(RuntimeError):
    """Raised when the Studio Rust batch-simulation path fails at runtime."""


def _load_rust_batch_simulate() -> Any:
    """Load the Rust batch-simulation bridge entrypoint.

    Import failure means the backend is unavailable; it must not be conflated
    with runtime failure inside an otherwise available backend.
    """
    try:
        return get_batch_simulate()
    except ImportError as exc:
        raise RustStudioBackendUnavailable("Studio Rust batch simulator unavailable") from exc


def _is_rust_unsupported_model_error(exc: Exception) -> bool:
    """Return whether the Rust backend rejected a model as unsupported."""
    return isinstance(exc, ValueError) and "Unsupported model:" in str(exc)


def _first_non_finite(values: np.ndarray[Any, Any]) -> int | None:
    """Return the index of the first non-finite sample, or ``None`` when all are finite."""
    finite = np.isfinite(values)
    if bool(np.all(finite)):
        return None
    return int(np.argmin(finite))


def _state_recording(layout: StateLayout) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Split the layout into per-step recorded names and named exclusions."""
    recorded = tuple(variable.name for variable in layout.per_step)
    excluded: list[tuple[str, str]] = []
    for variable in layout.variables:
        if not variable.observable:
            excluded.append((variable.name, variable.reason))
        elif variable.trace == "snapshots-only":
            excluded.append(
                (variable.name, "vector recorded in snapshots only (raw element budget)")
            )
    return recorded, tuple(excluded)


def _rust_coverage(name: str) -> PacketCoverage:
    """Return what the Rust batch packet accounts for in this model's state."""
    _source, _stem, declared = declared_state(name)
    return packet_coverage(RUST_BATCH_PACKET, [spec.name for spec in declared])


def _rust_layout(name: str) -> StateLayout:
    """Return the declared layout as the Rust batch backend can honour it.

    Observability follows the packet's coverage rather than a fixed name list,
    so a model that declares no variable the lane can name records nothing —
    and the layout says why, instead of leaving the payload to imply otherwise.
    """
    source, stem, declared = declared_state(name)
    coverage = _rust_coverage(name)
    carried = set(coverage.carried)
    variables = tuple(
        ObservedState(spec, "scalar", (), True, "", "per-step")
        if spec.name in carried
        else ObservedState(
            spec, None, None, False, "not exported by the Rust batch backend", "none"
        )
        for spec in declared
    )
    notes = [_RUST_INITIAL_SNAPSHOT_NOTE]
    if coverage.names_nothing:
        notes.append(
            "the Rust batch backend exports "
            + ", ".join(coverage.unnameable)
            + ", which this model does not declare, so no state is recorded"
        )
    return StateLayout(
        source=source,
        schema_profile=stem,
        variables=variables,
        custody_notes=tuple(notes),
    )


def _try_rust_simulate(
    name: str,
    n_steps: int,
    current_trace: Any,
    actual_dt: float,
) -> dict[str, Any] | None:
    """Attempt Rust batch simulation.

    Returns ``None`` only when the backend is unavailable or the model is not
    implemented in Rust. Runtime failures in an available backend are raised so
    the caller does not silently degrade to Python; a non-finite voltage trace
    is a :class:`ModelSimulationFailure` at its first non-finite step. The
    result carries the declared layout with every variable the backend does
    not export marked unobservable and no initial snapshot, so it is never
    presented as complete-state custody.
    """
    try:
        py_batch_simulate = _load_rust_batch_simulate()
    except RustStudioBackendUnavailable:
        return None

    current_arr = np.asarray(current_trace, dtype=np.float64)
    try:
        result = py_batch_simulate(name, n_steps, current_arr)
    except Exception as exc:
        if _is_rust_unsupported_model_error(exc):
            return None
        raise RustStudioBackendError(
            f"Studio Rust batch simulation failed for model '{name}'"
        ) from exc

    coverage = _rust_coverage(name)
    voltages = validate_scalar_trace(
        result["voltages"],
        runtime=RUST_BATCH_PACKET.runtime,
        name=RUST_BATCH_PACKET.exports[0],
        n_steps=n_steps,
    )
    bad_step = _first_non_finite(voltages)
    if bad_step is not None:
        raise ModelSimulationFailure(
            model=name,
            backend="rust",
            step=bad_step,
            time_ms=bad_step * actual_dt,
            diagnostic=f"state 'v' became non-finite ({voltages[bad_step]!r})",
        )
    spikes = validate_spike_indices(
        result["spikes"], runtime=RUST_BATCH_PACKET.runtime, n_steps=n_steps
    )
    stats = _spike_stats(spikes, actual_dt, n_steps, model=name)
    layout = _rust_layout(name)
    # A trace is placed under a declared name or not at all: naming it after a
    # variable the model does not have would make the payload contradict the
    # layout beside it.
    carried: dict[str, np.ndarray[Any, Any]] = {variable: voltages for variable in coverage.carried}
    final_state: dict[str, float | np.ndarray[Any, Any]] = {
        variable: float(voltages[-1]) for variable in coverage.carried if n_steps
    }
    payload = custody_payload(
        dt=actual_dt,
        n_steps=n_steps,
        layout=layout,
        initial_state={},
        final_state=final_state,
        scalar_traces=carried,
        vector_traces={},
        vector_omitted=(),
        drive=current_arr,
        spikes=spikes,
        stats=stats,
    )
    payload["initial_state"] = None
    payload["model_name"] = name
    return payload


def _reported_spike(result: object) -> bool:
    """Count a step once when at least one unit reports a discrete event."""
    if isinstance(result, list):
        return any(result)
    return isinstance(result, (int, np.integer, np.bool_)) and bool(result)


def simulate_resolved_model(
    inputs: ModelRunInputs, trace: DriveTrace, *, legacy_clock: bool = False
) -> dict[str, Any]:
    """Run the Python reference model step by step under the resolved contract."""
    neuron = inputs.instantiate()
    n_steps = trace.n_steps
    # The clock of the run: one sample per ``step()`` call, which lasts a
    # macro step for a model that sub-steps internally (``inputs.dt`` is then
    # the sub-step handed to the model, not the sample interval).
    dt = inputs.step_ms
    source, stem, declared = declared_state(inputs.model)
    layout = observe_layout(
        neuron, source, stem, declared, n_steps=n_steps, element_budget=RAW_ELEMENT_BUDGET
    )

    def endpoint_state(phase: str, step: int) -> Snapshot:
        """Read either endpoint with the same state checks and sample clock."""
        try:
            return snapshot(neuron, layout)
        except StateObservationError as exc:
            raise ModelSimulationFailure(
                model=inputs.model,
                backend="python",
                step=step,
                time_ms=step * dt,
                diagnostic=f"{phase} state {exc.name!r} {exc.reason}",
            ) from exc

    initial_state = endpoint_state("initial", 0)
    fingerprints_before = attribute_fingerprints(neuron)

    scalar_traces: dict[str, np.ndarray[Any, Any]] = {}
    vector_traces: dict[str, np.ndarray[Any, Any]] = {}
    vector_omitted: list[str] = []
    for variable in layout.observable:
        if variable.kind == "scalar":
            scalar_traces[variable.name] = np.empty(n_steps, dtype=np.float64)
        elif variable.trace == "per-step" and variable.shape is not None:
            vector_traces[variable.name] = np.empty((n_steps, *variable.shape), dtype=np.float64)
        else:
            vector_omitted.append(variable.name)
    per_step = layout.per_step
    spike_indices: list[int] = []
    drive = inputs.drive

    for t in range(n_steps):
        sample = trace.samples[t]
        value: float | int = int(sample) if drive.kind == "int" else float(sample)
        try:
            step_result = (
                neuron.step(value)
                if drive.positional_only
                else neuron.step(**{drive.parameter: value})
            )
        except (ArithmeticError, IndexError, ValueError, TypeError) as exc:
            raise ModelSimulationFailure(
                model=inputs.model,
                backend="python",
                step=t,
                time_ms=t * dt,
                diagnostic="model step could not produce a finite result",
            ) from exc
        for variable in per_step:
            try:
                observed = read_variable(neuron, variable)
            except StateObservationError as exc:
                raise ModelSimulationFailure(
                    model=inputs.model,
                    backend="python",
                    step=t,
                    time_ms=t * dt,
                    diagnostic=f"state {exc.name!r} {exc.reason}",
                ) from exc
            if variable.kind == "scalar":
                scalar_traces[variable.name][t] = observed
            else:
                vector_traces[variable.name][t] = observed
        # Older packs sealed the truth value of the entire step result.
        spike = (
            bool(step_result)
            if legacy_clock
            else (drive.has_discrete_step_result and _reported_spike(step_result))
        )
        if spike:
            spike_indices.append(t)

    final_state = endpoint_state("final", n_steps - 1)
    layout = layout.with_undeclared_mutable(
        undeclared_mutations(fingerprints_before, attribute_fingerprints(neuron), layout)
    )
    stats = _spike_stats(spike_indices, dt, n_steps, model=inputs.model)
    payload = custody_payload(
        dt=dt,
        n_steps=n_steps,
        layout=layout,
        initial_state=initial_state,
        final_state=final_state,
        scalar_traces=scalar_traces,
        vector_traces=vector_traces,
        vector_omitted=vector_omitted,
        drive=trace.samples,
        spikes=spike_indices,
        stats=stats,
    )
    payload["model_name"] = inputs.model
    recorded, excluded = _state_recording(layout)
    payload["effective_inputs"] = run_receipt(
        inputs,
        trace,
        backend="python",
        recorded_state=recorded,
        excluded_state=excluded,
        display_points=int(payload["display"]["point_count"]),
    )
    return payload


def simulate_model(
    name: str,
    param_overrides: dict[str, float] | None = None,
    dt: float | None = None,
    duration: float = 100.0,
    current: float | None = 10.0,
    protocol: str = "constant",
    frequency_hz: float = 10.0,
    use_fast_path: bool = True,
    max_steps: int = MAX_STEPS,
    bias: float = 0.0,
    *,
    legacy_clock: bool = False,
) -> dict[str, Any]:
    """Simulate a named catalogue model under a fail-closed input contract.

    Parameters
    ----------
    name : str
        Registered catalogue class name.
    param_overrides : dict[str, float] | None, default=None
        Constructor overrides; every key must be an overridable numeric field of
        the model and every value a finite number of the declared kind.
    dt : float | None, default=None
        Native timestep in the unit reported by the catalogue. ``None`` uses the model default. A model whose
        step is a fixed class attribute accepts only that value; a model without
        any timestep accepts only the Studio default of 0.1 ms.
    duration : float, default=100.0
        Requested run length in milliseconds; capped at ``max_steps`` steps and
        reported as ``steps_truncated`` in the receipt.
    current : float | None, default=10.0
        Finite protocol amplitude; 10.0 when omitted, as before. Pass ``None`` to use the model's
        catalogue launch current.
        Integer-drive models require every sample of the protocol to be integral.
    protocol : str, default="constant"
        One of "constant", "step", "ramp", "pulse", "sine".
        Current-injection protocol.
    frequency_hz : float, default=10.0
        Sine frequency; must be positive and finite.
    use_fast_path : bool, default=True
        Allow the Rust batch backend when the model declares discrete
        events and no override or explicit ``dt`` is given. The Python
        backend preserves graded outputs and their declared state. The Rust
        lane transports one scalar trace, the soma voltage, and no
        initial snapshot (``sc-neurocore.runtime-state-packet.v1``). It records
        that trace only under a name the model declares: a model whose declared
        state contains no ``v`` records no state at all, and its
        ``state_layout`` says so. Callers that need complete-state custody pass
        ``False``.
    max_steps : int, default=MAX_STEPS
        Positive integer step cap of this caller (``MAX_STEPS`` for synchronous routes; a job
        may pass more). A longer request is truncated and declared as
        ``steps_truncated``; the experiment contract refuses it before
        reaching this point.
    bias : float, default=0.0
        Level a sine oscillates about; must be finite, and zero for any
        other protocol.
    legacy_clock : bool, default=False
        Restore the sampling and event conventions of a sealed v1 or v2 replay only.

    Returns
    -------
    dict[str, Any]
        The display projection (``time``, ``states``, ``current_trace``),
        spike indices and statistics, the ``observation`` clock, the
        ``state_layout`` with its custody verdict, exact ``initial_state`` and
        ``final_state`` snapshots, the full-resolution ``raw`` block, the
        ``display`` sample-index map and an ``effective_inputs`` receipt.

    Notes
    -----
    A called function raises ``ModelInputError`` when any input is unknown, mistyped, non-finite,
    fractional for an integer field, unsupported for the model, or when the model cannot be
    constructed, driven, or observed at a finite firing rate under the request.

    A called function raises ``ModelSimulationFailure`` when a step raises or a recorded variable is
    non-finite or changes kind or shape; the failure names the backend, the step index and the
    simulated time at which that step started (``step * dt``).

    A called function raises ``RustStudioBackendError`` when an available Rust backend fails for a
    reason other than an unsupported model.
    """
    inputs = resolve_model_run_inputs(name, param_overrides, dt, legacy_clock=legacy_clock)
    if current is None:
        current = CATALOGUE_CURRENT_DEFAULTS.get(name, DEFAULT_CATALOGUE_CURRENT)
    trace = resolve_drive_trace(
        inputs,
        protocol=protocol,
        current=current,
        duration=duration,
        frequency_hz=frequency_hz,
        max_steps=max_steps,
        bias=bias,
        legacy_clock=legacy_clock,
    )

    if (
        use_fast_path
        and (legacy_clock or inputs.drive.has_discrete_step_result)
        and not inputs.overrides_applied
        and dt is None
    ):
        rust_result = _try_rust_simulate(name, trace.n_steps, trace.samples, inputs.step_ms)
        if rust_result is not None:
            recorded, excluded = _state_recording(_rust_layout(name))
            rust_result["effective_inputs"] = run_receipt(
                inputs,
                trace,
                backend="rust",
                recorded_state=recorded,
                excluded_state=excluded,
                display_points=int(rust_result["display"]["point_count"]),
            )
            return rust_result

    return simulate_resolved_model(inputs, trace, legacy_clock=legacy_clock)


__all__ = [
    "RustStudioBackendError",
    "RustStudioBackendUnavailable",
    "simulate_model",
    "simulate_resolved_model",
]
