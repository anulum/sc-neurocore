# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Canonical selected-model compiler configuration

"""Resolve one Studio catalogue selection into the canonical RTL compiler input."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from sc_neurocore.compiler.hardware_numeric_contract import (
    HardwareNumericContract,
    hardware_numeric_contract,
)
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.compiler.verilog_compiler_config import FUNCTION_LOWERINGS
from sc_neurocore.neurons.universal_dsl import UniversalNeuron, load_schema
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.compile_traceability import (
    StudioCompileTraceability,
    build_model_compile_traceability,
)
from sc_neurocore.studio.model_catalogue import get_model_detail
from sc_neurocore.studio.model_compile_parameters import to_schema_parameters
from sc_neurocore.studio.model_numeric_contracts import DEFAULT_FUNCTION_LOWERING, STUDIO_Q_FORMATS

ModelDetailGetter = Callable[[str], dict[str, object] | None]


class ModelCompileRefused(AuthoredRefusal):
    """A model compile request the compiler refuses, in words written for the caller.

    Each message names what was refused and why: an unknown model or
    parameter, an integrator or Q-format that is not offered, a value the
    format cannot hold. It is a ``ValueError``, so existing handlers keep
    working; a request boundary may show its text to the caller.
    """


@dataclass(frozen=True, slots=True)
class ResolvedModelCompileConfiguration:
    """Validated schema, compiler options and instantiated universal neuron."""

    dt: float
    integrator: str
    model_name: str
    module_name: str
    neuron: UniversalNeuron
    numeric_contract: HardwareNumericContract
    params: dict[str, float]
    q_format: QFormat
    rng_seed: int | None
    schema_name: str
    schema_sha256: str

    @property
    def function_lowering(self) -> str:
        """Return the function implementation checked by the numeric contract.

        Returns
        -------
        str
            The choice shared by the circuit and its C reference.
        """
        return self.numeric_contract.function_lowering

    def to_public_dict(self) -> dict[str, object]:
        """Return the path-free configuration attached to Studio evidence.

        The ``profile`` entry records the numerical realisation the compiled
        neuron actually runs (declared and effective method, exactness class,
        step, sub-steps, macro step, randomness) so the evidence states whether
        the RTL was generated from the authored profile or from an admitted
        override. ``function_lowering`` selects function units or lookup tables
        for both RTL and C. ``numeric_contract`` states what the RTL holds at the
        selected format: every encoded value, the look-up tables and whether a
        bit-true C kernel mirrors it. ``rng_seed`` is the LFSR16 seed the RTL
        starts from when the request carried one, which the profile's
        randomness entry does not state.

        Returns
        -------
        dict[str, object]
            Settings, profile and arithmetic for the compile and comparison reports.
        """
        return {
            "dt": self.dt,
            "function_lowering": self.function_lowering,
            "integrator": self.integrator,
            "model_name": self.model_name,
            "numeric_contract": self.numeric_contract.to_public_dict(),
            "profile": self.neuron.realised_profile(),
            "q_format": self.q_format.q_label,
            "rng_seed": self.rng_seed,
            "schema_name": self.schema_name,
            "schema_sha256": self.schema_sha256,
        }

    def to_verilog(self) -> str:
        """Compile the neuron with the selected arithmetic.

        Returns
        -------
        str
            Verilog source for this configuration's module, word size and
            function implementation.
        """
        return self.neuron.to_verilog(
            module_name=self.module_name,
            data_width=self.q_format.total_bits,
            fraction=self.q_format.fraction_bits,
            function_lowering=self.function_lowering,
        )

    def to_traceability(self, verilog: str) -> StudioCompileTraceability:
        """Bind this configuration, its seed included, to the RTL compiled from it.

        Every recorder of a model compile builds its traceability here, so the
        recorded input states each field this configuration states.

        Parameters
        ----------
        verilog : str
            The RTL compiled from this configuration.

        Returns
        -------
        StudioCompileTraceability
            The path-free source-to-RTL record.
        """
        return build_model_compile_traceability(
            model_name=self.model_name,
            schema_name=self.schema_name,
            schema_sha256=self.schema_sha256,
            params=self.params,
            dt=self.dt,
            integrator=self.integrator,
            q_format=self.q_format.q_label,
            module_name=self.module_name,
            verilog=verilog,
            rng_seed=self.rng_seed,
            function_lowering=self.function_lowering,
        )


def resolve_model_compile_configuration(
    payload: Mapping[str, object],
    *,
    detail_getter: ModelDetailGetter = get_model_detail,
) -> ResolvedModelCompileConfiguration:
    """Validate a model-mode compiler payload and instantiate its canonical schema.

    Parameters
    ----------
    payload : Mapping[str, object]
        Catalogue model and optional overrides for the parameters, step,
        integrator, module and Q-format. The function choice applies to both
        RTL and its C reference. It defaults to ``v2`` when absent.
    detail_getter : ModelDetailGetter, default=get_model_detail
        Look up the catalogue entry by name, returning None for an unknown model.

    Returns
    -------
    ResolvedModelCompileConfiguration
        Neuron with its schema identity, effective settings and numeric contract.
        :mod:`sc_neurocore.studio.model_compile_parameters` translates the
        catalogue names and values into the schema's units.

    Raises
    ------
    ModelCompileRefused
        The request names an unavailable model, parameter, method, function
        choice or format. Studio also refuses a format that would wrap a
        value or round a non-zero parameter, constant, initial state or step
        to zero.
    ValueError
        The catalogue or schema provides an invalid compile configuration.
    """
    model_name = _required_string(payload, "model_name")
    function_lowering = _function_lowering(payload)
    params = _float_mapping(payload.get("params"))
    requested_dt = _optional_positive_float(payload.get("dt"), "dt")
    requested_integrator = _optional_string(payload.get("integrator"), "integrator")
    q_format = _q_format(_required_string(payload, "q_format", default="Q8.8"))
    if q_format.q_label not in STUDIO_Q_FORMATS:
        raise ModelCompileRefused(
            f"Q-format {q_format.q_label} is not one Studio compiles at "
            f"({', '.join(STUDIO_Q_FORMATS)})."
        )
    requested_module_name = _optional_string(payload.get("module_name"), "module_name")

    detail = detail_getter(model_name)
    if detail is None:
        raise ModelCompileRefused(f"Unknown Studio model {model_name!r}.")
    configuration = detail.get("compile_configuration")
    if not isinstance(configuration, dict):
        raise ModelCompileRefused(f"Studio model {model_name!r} has no canonical schema.")

    schema_name = _required_string(configuration, "schema_name", refusal=ValueError)
    schema = load_schema(schema_name)
    schema_sha256 = hashlib.sha256(
        json.dumps(schema, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    integration = schema.get("integration", {})
    if not isinstance(integration, Mapping):
        raise ValueError(
            f"Studio model compile configuration for {model_name!r} has invalid integration."
        )
    default_integrator = str(integration.get("method", "euler"))
    allowed_integrators = _string_list(configuration, "integrators")
    integrator = requested_integrator or default_integrator
    if integrator not in allowed_integrators:
        raise ModelCompileRefused(f"Integrator {integrator!r} is not declared for {model_name!r}.")
    profile_contract = detail.get("profile_contract")
    if isinstance(profile_contract, dict):
        numerical = profile_contract.get("numerical")
        admissible = numerical.get("admissible_methods") if isinstance(numerical, dict) else None
        if isinstance(admissible, list) and integrator not in admissible:
            raise ModelCompileRefused(
                f"Integrator {integrator!r} leaves the numerical family of {model_name!r} "
                f"(admissible: {', '.join(str(item) for item in admissible)})."
            )

    schema_params = schema.get("parameters", {})
    if not isinstance(schema_params, Mapping):
        raise ValueError(
            f"Studio model compile configuration for {model_name!r} has invalid parameters."
        )
    translated = to_schema_parameters(
        model_name, params, catalogue_defaults=_catalogue_defaults(detail), schema=schema
    )
    params = translated.parameters
    unknown_params = sorted(set(params) - set(schema_params))
    if unknown_params:
        raise ModelCompileRefused(
            f"Unknown schema parameter override(s): {', '.join(unknown_params)}"
        )

    dt = requested_dt
    if dt is None:
        dt = _positive_float(
            integration.get("dt", detail.get("dt")), "schema dt", refusal=ValueError
        )
    module_name = requested_module_name or f"sc_{schema_name}_neuron"
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module_name) is None:
        raise ModelCompileRefused(
            "Studio model configuration field 'module_name' must be a Verilog identifier."
        )
    neuron = UniversalNeuron.from_schema(
        schema_name,
        parameter_overrides=params,
        dt_override=dt,
        method_override=integrator,
        rng_seed_override=translated.rng_seed,
    )
    numeric_contract = hardware_numeric_contract(
        neuron.to_equation_neuron(), q_format, function_lowering=function_lowering
    )
    if not numeric_contract.representable:
        raise ModelCompileRefused(numeric_contract.refusal())
    return ResolvedModelCompileConfiguration(
        dt=dt,
        integrator=integrator,
        model_name=model_name,
        module_name=module_name,
        neuron=neuron,
        numeric_contract=numeric_contract,
        params=params,
        q_format=q_format,
        rng_seed=translated.rng_seed,
        schema_name=schema_name,
        schema_sha256=schema_sha256,
    )


def _catalogue_defaults(detail: Mapping[str, object]) -> dict[str, float]:
    """Return each catalogue parameter's default, by name.

    Parameters
    ----------
    detail : Mapping[str, object]
        The model's catalogue detail.

    Returns
    -------
    dict[str, float]
        The defaults; a parameter without a numeric default is left out.

    Raises
    ------
    ValueError
        When the catalogue detail lists its parameters in another shape, a fault
        of the server's catalogue rather than of the request.
    """
    listed = detail.get("params", [])
    if not isinstance(listed, list):
        raise ValueError("Studio model detail 'params' must be a list.")
    defaults: dict[str, float] = {}
    for parameter in listed:
        if not isinstance(parameter, Mapping) or not isinstance(parameter.get("name"), str):
            raise ValueError("Studio model detail parameters must be objects with a name.")
        default = parameter.get("default")
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            defaults[parameter["name"]] = float(default)
    return defaults


def _function_lowering(payload: Mapping[str, object]) -> str:
    """Resolve the catalogue function implementation before constructing the circuit.

    Parameters
    ----------
    payload : Mapping[str, object]
        A model request from HTTP, a worker or the hardware command.

    Returns
    -------
    str
        The requested compiler mode, or the default if the field is absent.

    Raises
    ------
    ModelCompileRefused
        When a caller supplies an unsupported or malformed choice.
    """
    choice = _required_string(payload, "function_lowering", default=DEFAULT_FUNCTION_LOWERING)
    if choice not in FUNCTION_LOWERINGS:
        raise ModelCompileRefused("Choose 'v2' or 'lut-v1' for function_lowering.")
    return choice


def _q_format(value: str) -> QFormat:
    q_format = QFormat.from_string(value)
    if not 2 <= q_format.total_bits <= 64 or q_format.fraction_bits >= q_format.total_bits:
        raise ModelCompileRefused(
            "Studio RTL Q-format must be signed and between 2 and 64 total bits."
        )
    return q_format


def _required_string(
    payload: Mapping[str, object],
    key: str,
    *,
    default: str | None = None,
    refusal: type[ValueError] = ModelCompileRefused,
) -> str:
    value = payload.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise refusal(f"Studio model configuration field {key!r} must be a non-empty string.")
    return value


def _optional_string(value: object, key: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ModelCompileRefused(
            f"Studio model configuration field {key!r} must be a string or null."
        )
    return value


def _float_mapping(value: object) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ModelCompileRefused("Studio model configuration field 'params' must be an object.")
    result: dict[str, float] = {}
    for key, item in value.items():
        if not isinstance(key, str) or isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ModelCompileRefused(
                "Studio model configuration parameter overrides must be finite numbers."
            )
        numeric = float(item)
        if not math.isfinite(numeric):
            raise ModelCompileRefused(
                "Studio model configuration parameter overrides must be finite numbers."
            )
        result[key] = numeric
    return result


def _optional_positive_float(value: object, key: str) -> float | None:
    if value is None:
        return None
    return _positive_float(value, key)


def _positive_float(
    value: object, key: str, *, refusal: type[ValueError] = ModelCompileRefused
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise refusal(f"Studio model configuration field {key!r} must be a positive number.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise refusal(f"Studio model configuration field {key!r} must be a positive number.")
    return numeric


def _string_list(payload: Mapping[str, object], key: str) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Studio model compile configuration {key!r} is invalid.")
    return value
