# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio model-run input contract

"""Fail-closed resolution of one Studio catalogue model run into effective inputs.

The contract is derived from the model class itself: the numeric constructor
fields of a dataclass model (or the numeric keyword defaults of a plain class)
and the signature of its ``step`` method. Every rejection names the exact field
and reason; nothing is dropped, rounded, retried or replaced by a default.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import numbers
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

import numpy as np

from sc_neurocore.neurons.model_catalogue import load_descriptor
from sc_neurocore.neurons.model_descriptor import ModelDescriptor
from sc_neurocore.neurons.model_identity import (
    ModelIdentityError,
    schema_for_class,
    unreadable_descriptors,
)
from sc_neurocore.neurons.model_profile import resolve_profile
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.neurons.schema_module_aliases import class_for_schema
from sc_neurocore.neurons.universal_dsl import load_schema
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.constructor_buffer_budget import (
    MAX_CONSTRUCTOR_BUFFER_ELEMENTS,
    constructor_buffer_elements,
)
from sc_neurocore.studio.model_introspection import _fixed_step_attribute, _load_class
from sc_neurocore.studio.simulation import _make_current_trace, _requested_steps, _step_limit

DIAGNOSTIC_LIMIT = 200
STUDIO_DEFAULT_DT_MS = 0.1
DEFAULT_CATALOGUE_CURRENT = 10.0
# Use the external AMPA gate midpoint from the Brunel-Wang reference trace,
# zero additive drive for Cazelles and the 0.7 nA plateau from both MAT traces.
# The generic drive exceeds these models' state bounds during a 100 ms run.
CATALOGUE_CURRENT_DEFAULTS = {
    "BrunelWangNeuron": 0.053,
    "CazellesMapNeuron": 0.0,
    "MATNeuron": 0.7,
    "NonResettingLIFNeuron": 0.7,
}
# These constructors integrate in seconds even though Studio schedules in ms.
_SECOND_CLOCKS = frozenset({"AstrocyteModel", "AstrocyteNeuron", "JansenRitUnit", "WongWangUnit"})
SUPPORTED_PROTOCOLS: tuple[str, ...] = ("constant", "step", "ramp", "pulse", "sine")
RECEIPT_SCHEMA_VERSION = "studio.model-run-inputs.v1"

NumericKind = Literal["float", "int"]
DtSource = Literal["override", "model_default", "model_attribute", "studio_default"]
Backend = Literal["python", "rust"]


#: Why ``dt`` is never a parameter override: the run and the graph both set the
#: timestep through their own field, and a second copy in ``params`` could
#: disagree with it. Stated once so a contract reported to a caller and the
#: refusal a caller receives cannot drift apart.
DT_OVERRIDE_REASON = "the timestep is set through the dt field, not a parameter override"


class ModelInputError(AuthoredRefusal):
    """Raised when a Studio model-run request is rejected before any simulation step.

    Parameters
    ----------
    model : str or None
        Catalogue identity the request named, or ``None`` when the name itself
        was not a string.
    field : str
        Dotted request field that failed (``name``, ``params.tau_m``, ``dt``,
        ``constructor``, ``step``, ``protocol``, ``current``, ``duration``).
    reason : str
        Deliberately authored reason; never generated exception text.
    """

    def __init__(self, *, model: str | None, field: str, reason: str) -> None:
        super().__init__(f"{field}: {reason}")
        self.model = model
        self.field = field
        self.reason = reason

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "error": "invalid_model_input",
            "model": self.model,
            "field": self.field,
            "reason": self.reason,
        }


def validated_model_descriptor(name: str) -> ModelDescriptor | None:
    """Read metadata only if it belongs to the requested registered class and module.

    Missing metadata permits introspection. Invalid or misfiled data must not
    determine a run's controls, state layout or reproducibility record.
    """
    try:
        descriptor = load_descriptor(name)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise ModelInputError(model=name, field="name", reason="invalid model descriptor") from exc
    if descriptor is not None and (
        descriptor.class_name != name or descriptor.module != MODEL_MODULES[name]
    ):
        raise ModelInputError(model=name, field="name", reason="model descriptor identity mismatch")
    return descriptor


class ModelSimulationFailure(RuntimeError, AuthoredRefusal):
    """Raised when a validated model run fails numerically at a specific step.

    Parameters
    ----------
    model : str
        Catalogue identity of the failed run.
    backend : {"python", "rust"}
        Backend that executed the failing step.
    step : int
        Zero-based step index at which the failure was detected.
    time_ms : float
        Simulated time of that step in milliseconds.
    diagnostic : str
        Deliberately authored failure reason, optionally naming a state
        variable. Original faults remain in the exception cause.
    """

    def __init__(
        self,
        *,
        model: str,
        backend: Backend,
        step: int,
        time_ms: float,
        diagnostic: str,
    ) -> None:
        super().__init__(f"{model} ({backend}) failed at step {step}: {diagnostic}")
        self.model = model
        self.backend = backend
        self.step = step
        self.time_ms = time_ms
        self.diagnostic = diagnostic

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "error": "model_simulation_failed",
            "model": self.model,
            "backend": self.backend,
            "step": self.step,
            "time_ms": self.time_ms,
            "diagnostic": self.diagnostic,
        }


def bounded_diagnostic(exc: BaseException) -> str:
    """Return a bounded exception description for local diagnosis only.

    This text includes interpreter and library messages and must not be used
    in a caller-facing refusal or response.
    """
    text = f"{type(exc).__name__}: {exc}"
    if len(text) <= DIAGNOSTIC_LIMIT:
        return text
    return text[: DIAGNOSTIC_LIMIT - 3] + "..."


@dataclass(frozen=True, slots=True)
class ParameterContract:
    """One numerically overridable constructor field of a model class.

    Attributes
    ----------
    name : str
        Constructor keyword.
    kind : {"float", "int"}
        Numeric kind the model declares; ``int`` fields reject fractional values.
    default : float or int or None
        Declared default, or ``None`` when the field defaults to ``None``.
    """

    name: str
    kind: NumericKind
    default: float | int | None

    def require_default(self, missing: AuthoredRefusal) -> float | int:
        """Return the declared number or reject a request that needs an explicit value."""
        if self.default is None:
            raise missing
        return self.default


@dataclass(frozen=True, slots=True)
class ModelParameterContracts:
    """Overridable numeric fields and the reasons other fields are not inputs."""

    overridable: dict[str, ParameterContract]
    unsupported: dict[str, str]


@dataclass(frozen=True, slots=True)
class DriveContract:
    """How the Studio current protocol is delivered to ``step``.

    Attributes
    ----------
    parameter : str
        Name of the first ``step`` parameter after ``self``.
    kind : {"float", "int"}
        Declared type of that parameter; ``int`` models require integral samples.
    positional_only : bool
        Whether the parameter must be passed positionally.
    has_discrete_step_result : bool
        Whether the model declares scalar or per-unit event flags.
    has_scalar_event_result : bool
        Whether the declared event is one integer or boolean per step.
    """

    parameter: str
    kind: NumericKind
    positional_only: bool
    has_discrete_step_result: bool = False
    has_scalar_event_result: bool = False


@dataclass(frozen=True, slots=True)
class ModelRunInputs:
    """Validated effective inputs of one model run before any step executes."""

    model: str
    cls: type
    contracts: ModelParameterContracts
    constructor_kwargs: dict[str, float | int]
    overrides_applied: tuple[str, ...]
    dt: float
    dt_source: DtSource
    drive: DriveContract
    #: Simulated time one ``step()`` call advances, in ms: the sample interval
    #: of the run's clock. This converts native seconds to milliseconds
    #: and accounts for profiles that group several sub-steps into one call.
    step_ms: float
    descriptor: ModelDescriptor | None = None

    def effective_parameters(self) -> dict[str, float | int | None]:
        """Return every overridable field with the value the run will use."""
        return {
            name: self.constructor_kwargs.get(name, contract.default)
            for name, contract in self.contracts.overridable.items()
        }

    @property
    def buffer_elements(self) -> int:
        """Return the number of retained elements in request-sized model buffers."""
        return constructor_buffer_elements(self.model, self.effective_parameters())

    def instantiate(self) -> Any:
        """Construct the model with the validated keywords; never retry or substitute."""
        try:
            return self.cls(**self.constructor_kwargs)
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise ModelInputError(
                model=self.model,
                field="constructor",
                reason="model constructor rejected the supplied parameters",
            ) from exc


@dataclass(frozen=True, slots=True)
class DriveTrace:
    """Validated current-injection protocol resolved against the run inputs."""

    protocol: str
    current: float
    frequency_hz: float
    duration_ms: float
    n_steps: int
    steps_truncated: bool
    samples: np.ndarray[Any, Any]
    bias: float = 0.0


def _type_hints(target: object) -> dict[str, Any]:
    try:
        return typing.get_type_hints(target)
    except Exception:
        return {}


def _unwrap_optional(annotation: object) -> object:
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        members = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        # Seed fields accept Python and NumPy integers under one integer contract.
        if {typing.get_origin(member) or member for member in members} == {int, np.integer}:
            return int
        return members[0] if len(members) == 1 else object
    return annotation


def _type_label(annotation: object) -> str:
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation)


def _numeric_kind(annotation: object, default: object) -> NumericKind | None:
    resolved = _unwrap_optional(annotation)
    if resolved is bool or isinstance(default, bool):
        return None
    if resolved is int:
        return "int"
    if resolved is float:
        return "float"
    if isinstance(default, int):
        return "int"
    if isinstance(default, float):
        return "float"
    return None


def _contract_default(default: object) -> float | int | None:
    if isinstance(default, bool) or not isinstance(default, (int, float)):
        return None
    return default


def model_parameter_contracts(cls: type) -> ModelParameterContracts:
    """Inventory the numerically overridable constructor fields of ``cls``.

    Parameters
    ----------
    cls : type
        Catalogue model class (dataclass or plain class with keyword defaults).

    Returns
    -------
    ModelParameterContracts
        Overridable fields keyed by name plus the reason each other constructor
        field is not an input (private state, derived ``init=False`` field,
        factory-initialised field, non-numeric type).
    """
    overridable: dict[str, ParameterContract] = {}
    unsupported: dict[str, str] = {}

    def record(name: str, annotation: object, default: object, *, factory: bool = False) -> None:
        """Apply the same scalar input rules to both kinds of constructor."""
        if name.startswith("_"):
            unsupported[name] = "private model state is not an input"
        elif factory:
            unsupported[name] = "factory-initialised field is not a scalar parameter"
        elif (kind := _numeric_kind(annotation, default)) is None:
            unsupported[name] = f"non-numeric field ({_type_label(annotation)})"
        else:
            overridable[name] = ParameterContract(
                name=name, kind=kind, default=_contract_default(default)
            )

    if dataclasses.is_dataclass(cls):
        hints = _type_hints(cls)
        # A subclass may narrow the inherited fields with its own ``__init__``;
        # a field it does not take is not an input, however the parent declares it.
        accepted = inspect.signature(cls).parameters
        takes_any = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in accepted.values()
        )
        for field in dataclasses.fields(cls):
            annotation = hints.get(field.name, field.type)
            if not field.init:
                unsupported[field.name] = "derived field (init=False) is computed by the model"
                continue
            if not takes_any and field.name not in accepted:
                unsupported[field.name] = "inherited field this model's constructor does not take"
                continue
            record(
                field.name,
                annotation,
                field.default,
                factory=field.default_factory is not dataclasses.MISSING,
            )
        return ModelParameterContracts(overridable=overridable, unsupported=unsupported)

    hints = _type_hints(inspect.getattr_static(cls, "__init__"))
    for name, parameter in inspect.signature(cls).parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        annotation = hints.get(name, parameter.annotation)
        record(name, annotation, parameter.default)
    return ModelParameterContracts(overridable=overridable, unsupported=unsupported)


def model_drive_contract(model: str, cls: object) -> DriveContract:
    """Inspect the current input of a model class or instance without advancing it.

    Parameters
    ----------
    model : str
        Catalogue name for input errors.
    cls : object
        Model class or live model with a bound step method.

    Returns
    -------
    DriveContract
        Parameter name, numeric kind and calling convention for the drive.

    Raises
    ------
    ModelInputError
        When ``step`` takes no drive input or requires further inputs without
        defaults that the Studio current protocol cannot supply.
    """
    step = getattr(cls, "step", None)
    if step is None:
        raise ModelInputError(model=model, field="step", reason="model has no step() method")
    try:
        signature = inspect.signature(step)
    except (TypeError, ValueError) as exc:
        raise ModelInputError(
            model=model,
            field="step",
            reason="model step signature is unavailable",
        ) from exc
    parameters = list(signature.parameters.values())
    if parameters and parameters[0].name == "self":
        parameters = parameters[1:]
    if not parameters or parameters[0].kind in (
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.VAR_KEYWORD,
    ):
        raise ModelInputError(model=model, field="step", reason="step() takes no drive input")
    drive = parameters[0]
    missing = [
        parameter.name
        for parameter in parameters[1:]
        if parameter.default is inspect.Parameter.empty
        and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if missing:
        raise ModelInputError(
            model=model,
            field="step",
            reason=(
                "step() requires inputs the Studio current protocol cannot supply: "
                + ", ".join(missing)
            ),
        )
    hints = _type_hints(step)
    annotation = hints.get(drive.name, drive.annotation)
    output = _unwrap_optional(hints.get("return", signature.return_annotation))
    kind: NumericKind = "int" if _unwrap_optional(annotation) is int else "float"
    return DriveContract(
        parameter=drive.name,
        kind=kind,
        positional_only=drive.kind is inspect.Parameter.POSITIONAL_ONLY,
        has_scalar_event_result=output in (bool, int),
        has_discrete_step_result=output in (bool, int, list[bool], list[int]),
    )


def _finite_number(model: str, field: str, raw: object, *, exact_integer: bool = False) -> float:
    """Convert a finite number and preserve exact integer values when requested."""
    if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
        raise ModelInputError(model=model, field=field, reason="must be a finite number")
    try:
        value = float(raw)
    except OverflowError as exc:
        raise ModelInputError(model=model, field=field, reason="must be a finite number") from exc
    if not math.isfinite(value):
        raise ModelInputError(model=model, field=field, reason="must be a finite number")
    if exact_integer and isinstance(raw, numbers.Integral) and int(raw) != value:
        raise ModelInputError(
            model=model,
            field=field,
            reason="integer drive value cannot be represented exactly in float64",
        )
    return value


def _positive_finite(model: str, field: str, raw: object) -> float:
    """Require a positive number, including when resolving a model's default timestep."""
    if raw is None:
        raise ModelInputError(
            model=model, field=field, reason=f"missing {field}, pass {field} explicitly"
        )
    value = _finite_number(model, field, raw)
    if value <= 0.0:
        raise ModelInputError(model=model, field=field, reason="must be a positive finite number")
    return value


def _coerce(model: str, contract: ParameterContract, raw: object) -> float | int:
    field = f"params.{contract.name}"
    # Exact Python/NumPy integers must never pass through a floating-point value.
    if contract.kind == "int" and isinstance(raw, numbers.Integral) and not isinstance(raw, bool):
        return int(raw)
    value = _finite_number(model, field, raw)
    if contract.kind == "int":
        if not value.is_integer():
            raise ModelInputError(
                model=model,
                field=field,
                reason=f"integer parameter received fractional value {value!r}",
            )
        return int(value)
    return value


def _validated_overrides(
    model: str,
    param_overrides: Mapping[str, object] | None,
    contracts: ModelParameterContracts,
) -> dict[str, float | int]:
    if param_overrides is None:
        return {}
    if not isinstance(param_overrides, Mapping):
        raise ModelInputError(
            model=model,
            field="params",
            reason="parameter overrides must be a mapping of parameter name to number",
        )
    result: dict[str, float | int] = {}
    for key, raw in param_overrides.items():
        if not isinstance(key, str):
            raise ModelInputError(
                model=model, field="params", reason="parameter names must be strings"
            )
        if key == "dt":
            raise ModelInputError(model=model, field="params.dt", reason=DT_OVERRIDE_REASON)
        contract = contracts.overridable.get(key)
        if contract is None:
            unsupported = contracts.unsupported.get(key)
            reason = f"not overridable: {unsupported}" if unsupported else "unknown parameter"
            raise ModelInputError(model=model, field=f"params.{key}", reason=reason)
        result[key] = _coerce(model, contract, raw)
    return result


def declared_macro_step(name: str) -> tuple[float, float] | None:
    """Return the sub-step and macro step of a model that steps in macro steps.

    A model profile states how long one public ``step()`` lasts
    (``numerical.macro_step``). For most models that is ``dt``. A few
    conductance models (Hodgkin-Huxley, Connor-Stevens, Wang-Buzsaki) run a
    fixed macro step of ``substeps`` sub-steps of ``dt`` per call, and the
    Studio used to time every call as ``dt``: their time axis was short by
    the factor ``substeps`` and every rate long by it (Hodgkin-Huxley at
    10 µA/cm² reported 6330 Hz instead of 63 Hz).

    Parameters
    ----------
    name : str
        Catalogue class name.

    Returns
    -------
    tuple of (float, float) or None
        ``(sub-step dt, macro step)`` in ms when the profile declares a
        time-subdividing macro step longer than ``dt``; ``None`` when a call
        lasts ``dt`` or the model has no registered executable profile.

    Raises
    ------
    ModelInputError
        A registered profile is missing, a profile cannot be resolved, a
        macro-step profile uses an explicit unit other than milliseconds, or
        the class's committed descriptor cannot be read or parsed: a damaged
        descriptor never decides a run, so its class's schema profile must not
        decide the macro step in its place.
    """
    if name in unreadable_descriptors():
        raise ModelInputError(model=name, field="name", reason="invalid model descriptor")
    try:
        stem = schema_for_class(name)
        try:
            schema = load_schema(stem)
        except FileNotFoundError:
            # Explicit schema bindings survive the loss of both packaged files.
            if class_for_schema(stem) != name:
                return None
            raise
        numerical = resolve_profile(schema, stem=stem).numerical
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ModelInputError(
            model=name, field="dt", reason="model timestep profile is unavailable or invalid"
        ) from exc
    macro = numerical.macro_step
    if (
        macro is None
        or numerical.substep_kind != "time-subdivision"
        or numerical.substeps <= 1
        or math.isclose(macro, numerical.dt)
    ):
        return None
    if numerical.time_unit not in ("", "ms"):
        raise ModelInputError(
            model=name, field="dt", reason="model macro-step profile does not use milliseconds"
        )
    return float(numerical.dt), float(macro)


def native_timestep_unit(name: str) -> Literal["s", "ms"]:
    """Return the unit used for dt by the model constructor and catalogue.

    Parameters
    ----------
    name : str
        Registered model class name.

    Returns
    -------
    Literal["s", "ms"]
        Seconds for the declared second clocks, milliseconds otherwise.
    """
    return "s" if name in _SECOND_CLOCKS else "ms"


def macro_step_refusal(name: str) -> str | None:
    """Explain why a native step cannot share the network clock, or return ``None``.

    A network advances every population once per ``dt``; a model whose
    ``step()`` is a longer macro step would run a slower clock than its
    neighbours, and every projection between them would be mistimed.

    Parameters
    ----------
    name : str
        Catalogue class name.

    Returns
    -------
    str or None
        The reason a macro or unreadable clock is refused, or ``None`` when
        one call of the model lasts one ``dt``.
    """
    if native_timestep_unit(name) == "s":
        return (
            "the model takes dt in seconds and a graph passes its shared dt in milliseconds; "
            "run this model as a standalone experiment"
        )
    declared = declared_macro_step(name)
    if declared is None:
        return None
    sub_dt, macro = declared
    return (
        f"one step of this model is a {macro:g} ms macro step of {sub_dt:g} ms sub-steps, "
        "but a network advances every population once per dt"
    )


def _step_duration(name: str, effective_dt: float, *, legacy_clock: bool) -> float:
    """Return how long one ``step()`` call lasts at ``effective_dt``.

    A macro-stepping model's class chooses its own sub-step count from
    ``dt`` (``round(1 / dt)``, ``int(0.5 / dt)``), and its profile times the
    macro step only at the profile's ``dt``. At any other ``dt`` the length
    of a call is not declared anywhere, so the run is refused rather than
    timed by a guess.

    Raises
    ------
    ModelInputError
        When a required clock profile is unavailable or invalid, or a
        macro-stepping model is asked for a ``dt`` other than its profile's.
    """
    declared = declared_macro_step(name)
    if declared is None:
        if not legacy_clock and native_timestep_unit(name) == "s":
            return _positive_finite(name, "dt", float(Decimal(str(effective_dt)) * 1000))
        return effective_dt
    sub_dt, macro = declared
    if effective_dt != sub_dt:
        raise ModelInputError(
            model=name,
            field="dt",
            reason=(
                f"one step of this model is a {macro:g} ms macro step of {sub_dt:g} ms "
                f"sub-steps; its profile times a step only at dt {sub_dt:g} ms, so "
                "another dt cannot be timed"
            ),
        )
    return macro


def model_timestep_parameter(name: str, contracts: ModelParameterContracts) -> str | None:
    """Find the numeric constructor field bound to the run's millisecond timestep.

    Parameters
    ----------
    name : str
        Registered model identity.
    contracts : ModelParameterContracts
        The model's admissible numeric constructor fields.

    Returns
    -------
    str or None
        The dt field when accepted, otherwise the single timebase field declared
        by the canonical numerical profile, or None for an unbound timestep.

    Raises
    ------
    ModelInputError
        The profile is unavailable or invalid, or it declares multiple constructor
        timebases or a non-millisecond time unit this adapter cannot convert.
    """
    if "dt" in contracts.overridable:
        return "dt"
    try:
        stem = schema_for_class(name)
        numerical = resolve_profile(load_schema(stem), stem=stem).numerical
    except (ModelIdentityError, FileNotFoundError, ValueError, KeyError) as exc:
        raise ModelInputError(
            model=name,
            field="dt",
            reason="model timestep profile is unavailable or invalid",
        ) from exc
    fields = [
        field.name for field in numerical.timebase_parameters if field.name in contracts.overridable
    ]
    if not fields:
        return None
    if len(fields) != 1 or numerical.time_unit != "ms":
        raise ModelInputError(
            model=name,
            field="dt",
            reason="model does not declare one constructor timebase in milliseconds",
        )
    return fields[0]


def resolve_model_run_inputs(
    name: object,
    param_overrides: Mapping[str, object] | None,
    dt: object,
    *,
    legacy_clock: bool = False,
) -> ModelRunInputs:
    """Validate a model-run request against the model's own constructor contract.

    Parameters
    ----------
    name : object
        Catalogue identity; must be a registered class name.
    param_overrides : Mapping[str, object] or None
        Constructor overrides. Every key must be an overridable numeric field;
        every value a finite number of the declared kind.
    dt : object
        Explicit timestep in the native constructor unit, or ``None`` for the model default.
        A model whose step is a fixed class attribute accepts only that value;
        a model without any timestep accepts only the Studio default.
    legacy_clock : bool
        Restore the sampling convention of a sealed v1 or v2 replay only.

    Returns
    -------
    ModelRunInputs
        Effective inputs ready for construction. No model is constructed here.

    Raises
    ------
    ModelInputError
        On any unknown, mistyped, non-finite, fractional-integer or
        unsupported input, naming the field and reason.
    """
    if not isinstance(name, str) or name not in MODEL_MODULES:
        raise ModelInputError(
            model=name if isinstance(name, str) else None,
            field="name",
            reason="unknown model",
        )
    descriptor = validated_model_descriptor(name)
    cls = _load_class(name)
    contracts = model_parameter_contracts(cls)
    drive = model_drive_contract(name, cls)
    kwargs = _validated_overrides(name, param_overrides, contracts)
    overrides_applied = tuple(sorted(kwargs))
    dt_parameter = model_timestep_parameter(name, contracts)
    dt_contract = contracts.overridable.get(dt_parameter) if dt_parameter is not None else None
    if dt_parameter is not None and dt_parameter in kwargs:
        requested = _positive_finite(name, f"params.{dt_parameter}", kwargs[dt_parameter])
        if dt is not None and requested != _positive_finite(name, "dt", dt):
            raise ModelInputError(
                model=name,
                field=f"params.{dt_parameter}",
                reason="timebase parameter contradicts the run dt field",
            )
        dt = requested
    fixed_step = _fixed_step_attribute(cls) if dt_contract is None else None
    dt_source: DtSource
    if dt is not None:
        effective_dt = _positive_finite(name, "dt", dt)
        if dt_contract is not None:
            kwargs[dt_contract.name] = _coerce(name, dt_contract, effective_dt)
            dt_source = "override"
        elif fixed_step is not None:
            if effective_dt != fixed_step:
                raise ModelInputError(
                    model=name,
                    field="dt",
                    reason=(f"model has a fixed step of {fixed_step} ms that cannot be overridden"),
                )
            dt_source = "model_attribute"
        else:
            if effective_dt != STUDIO_DEFAULT_DT_MS:
                raise ModelInputError(
                    model=name,
                    field="dt",
                    reason=(
                        "model declares no integration timestep; only the Studio "
                        f"default {STUDIO_DEFAULT_DT_MS} ms per step is accepted"
                    ),
                )
            dt_source = "studio_default"
    elif dt_contract is not None:
        default = dt_contract.require_default(
            ModelInputError(
                model=name,
                field="dt",
                reason="model declares dt without a default; pass dt explicitly",
            )
        )
        effective_dt = _positive_finite(name, "dt", default)
        dt_source = "model_default"
    elif fixed_step is not None:
        effective_dt = fixed_step
        dt_source = "model_attribute"
    else:
        effective_dt = STUDIO_DEFAULT_DT_MS
        dt_source = "studio_default"
    inputs = ModelRunInputs(
        descriptor=descriptor,
        model=name,
        cls=cls,
        contracts=contracts,
        constructor_kwargs=kwargs,
        overrides_applied=overrides_applied,
        dt=effective_dt,
        dt_source=dt_source,
        drive=drive,
        step_ms=_step_duration(name, effective_dt, legacy_clock=legacy_clock),
    )
    if inputs.buffer_elements > MAX_CONSTRUCTOR_BUFFER_ELEMENTS:
        raise ModelInputError(
            model=name,
            field="params",
            reason=f"model buffers exceed the {MAX_CONSTRUCTOR_BUFFER_ELEMENTS} element limit",
        )
    return inputs


def resolve_drive_trace(
    inputs: ModelRunInputs,
    *,
    protocol: object,
    current: object,
    duration: object,
    frequency_hz: object,
    max_steps: int,
    bias: object = 0.0,
    legacy_clock: bool = False,
) -> DriveTrace:
    """Validate the injection protocol and build the sample trace for the run.

    The interval is in milliseconds. Set legacy_clock only for a sealed v1
    or v2 replay that must retain the original binary step count.

    Raises
    ------
    ModelInputError
        On an invalid step limit, unsupported protocol, non-finite current, non-positive duration or
        frequency, a duration shorter than one step, or fractional samples for
        a model whose ``step`` declares an integer drive.
    """
    model = inputs.model
    try:
        max_steps = _step_limit(max_steps)
    except ValueError as exc:
        raise ModelInputError(
            model=model, field="max_steps", reason="must be a positive integer"
        ) from exc
    if not isinstance(protocol, str) or protocol not in SUPPORTED_PROTOCOLS:
        raise ModelInputError(
            model=model,
            field="protocol",
            reason=f"unsupported protocol {protocol!r}; expected one of {SUPPORTED_PROTOCOLS}",
        )
    integer_drive = inputs.drive.kind == "int"
    current_value = _finite_number(model, "current", current, exact_integer=integer_drive)
    duration_value = _positive_finite(model, "duration", duration)
    frequency_value = _positive_finite(model, "frequency_hz", frequency_hz)
    bias_value = _finite_number(model, "bias", bias, exact_integer=integer_drive)
    if bias_value != 0.0 and protocol != "sine":
        raise ModelInputError(
            model=model,
            field="bias",
            reason=f"a bias applies to the sine protocol only, not {protocol!r}",
        )
    requested_steps = _requested_steps(duration_value, inputs.step_ms, legacy_clock=legacy_clock)
    if requested_steps < 1:
        raise ModelInputError(
            model=model,
            field="duration",
            reason=(
                f"duration {duration_value} ms with a step of {inputs.step_ms} ms yields no "
                "complete step"
            ),
        )
    n_steps = int(min(requested_steps, max_steps))
    samples = _make_current_trace(
        protocol,
        current_value,
        n_steps,
        dt=inputs.step_ms,
        frequency_hz=frequency_value,
        bias=bias_value,
        model=model,
    )
    if integer_drive and not bool(np.all(samples == np.round(samples))):
        raise ModelInputError(
            model=model,
            field="current",
            reason=(
                f"integer-drive model requires integral current samples; protocol "
                f"{protocol!r} with current {current_value} produces fractional samples"
            ),
        )
    return DriveTrace(
        protocol=protocol,
        current=current_value,
        frequency_hz=frequency_value,
        duration_ms=duration_value,
        n_steps=n_steps,
        steps_truncated=requested_steps >= n_steps + 1,
        samples=samples,
        bias=bias_value,
    )


def run_receipt(
    inputs: ModelRunInputs,
    trace: DriveTrace,
    *,
    backend: Backend,
    recorded_state: tuple[str, ...],
    excluded_state: tuple[tuple[str, str], ...],
    display_points: int,
) -> dict[str, Any]:
    """Return the effective-input receipt attached to a successful run payload.

    Parameters
    ----------
    inputs, trace : ModelRunInputs, DriveTrace
        The resolved run.
    backend : {"python", "rust"}
        Backend that executed the steps.
    recorded_state : tuple of str
        Declared variables recorded at every step.
    excluded_state : tuple of (name, reason)
        Declared variables not recorded per step and why.
    display_points : int
        Number of points in the display projection (the raw result keeps every
        step; see ``raw`` and ``display`` on the payload).
    """
    receipt = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "model": inputs.model,
        "backend": backend,
        "dt": inputs.dt,
        "dt_source": inputs.dt_source,
        "step_ms": inputs.step_ms,
        "parameters": inputs.effective_parameters(),
        "overrides_applied": list(inputs.overrides_applied),
        "drive": {"step_parameter": inputs.drive.parameter, "kind": inputs.drive.kind},
        "protocol": trace.protocol,
        "current": trace.current,
        "frequency_hz": trace.frequency_hz,
        "duration_requested_ms": trace.duration_ms,
        "n_steps": trace.n_steps,
        "steps_truncated": trace.steps_truncated,
        "state_recording": {
            "recorded": list(recorded_state),
            "excluded": [{"name": name, "reason": reason} for name, reason in excluded_state],
        },
        "display_points": display_points,
    }
    if trace.bias != 0.0:
        # Stated only when set, so a receipt of any run without one is
        # byte-identical to what it was before sine drives could carry one.
        receipt["bias"] = trace.bias
    return receipt


__all__ = [
    "DIAGNOSTIC_LIMIT",
    "RECEIPT_SCHEMA_VERSION",
    "STUDIO_DEFAULT_DT_MS",
    "SUPPORTED_PROTOCOLS",
    "DriveContract",
    "DriveTrace",
    "ModelInputError",
    "ModelParameterContracts",
    "ModelRunInputs",
    "ModelSimulationFailure",
    "ParameterContract",
    "bounded_diagnostic",
    "declared_macro_step",
    "macro_step_refusal",
    "native_timestep_unit",
    "model_drive_contract",
    "model_parameter_contracts",
    "resolve_drive_trace",
    "resolve_model_run_inputs",
    "run_receipt",
]
