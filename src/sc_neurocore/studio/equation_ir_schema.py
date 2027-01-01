# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Ordered authored equation IR requests

"""Preserve authored model order, units and exact random keys across compiler jobs.

Equation and reset declarations are arrays because the process ledger sorts JSON
object keys. Gauss–Seidel integration cannot exchange authored equations without
changing behaviour.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from typing_extensions import Self

from sc_neurocore.neurons.seed_domain import DEFAULT_LFSR16_SEED

FiniteNumber = (
    Annotated[int, Field(strict=True)] | Annotated[float, Field(strict=True, allow_inf_nan=False)]
)
NonemptyText = Annotated[str, StringConstraints(strict=True, min_length=1)]
ExactSeed = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=20, pattern=r"^(0|[1-9][0-9]*)$"),
]
IntegrationMethod = Literal["euler", "rk4", "exp_euler", "map", "gauss_seidel"]


class EquationValue(BaseModel):
    """A finite magnitude and optional authored physical unit.

    Attributes
    ----------
    value : FiniteNumber
        Magnitude in the declared unit, or the unannotated numerical convention.
    unit : NonemptyText | None, default=None
        Pint expression whose dimensions are checked by the model constructor.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    value: FiniteNumber
    unit: NonemptyText | None = None


class NamedEquationValue(EquationValue):
    """An ordered initial state, parameter or immutable constant.

    Attributes
    ----------
    name : NonemptyText
        Authored symbol passed unchanged to the equation model.
    """

    name: NonemptyText


class EquationExpression(BaseModel):
    """An ordered state right-hand side or reset expression.

    Attributes
    ----------
    name : NonemptyText
        State variable updated by the declaration.
    expression : NonemptyText
        Authored right-hand side under the numerical and event semantics.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: NonemptyText
    expression: NonemptyText


class AuthoredEquationModel(BaseModel):
    """Serializable constructor inputs of a native-compilable equation model.

    Attributes
    ----------
    equations : Annotated[list[EquationExpression], Field(min_length=1)]
        Ordered declarations. Repeated names refuse before dictionary conversion. An empty initial
        state selects the public constructor's default. Numeric partial states retain their supplied
        values; omitted equation states start at zero. Additional initial-state names declare held
        words. Strict units require an explicit initial value for every equation state.
    initial_state : list[NamedEquationValue], default=Field(default_factory=list)
        Ordered declarations. Repeated names refuse before dictionary conversion. An empty initial
        state selects the public constructor's default. Numeric partial states retain their supplied
        values; omitted equation states start at zero. Additional initial-state names declare held
        words. Strict units require an explicit initial value for every equation state.
    parameters : list[NamedEquationValue], default=Field(default_factory=list)
        Ordered declarations. Repeated names refuse before dictionary conversion. An empty initial
        state selects the public constructor's default. Numeric partial states retain their supplied
        values; omitted equation states start at zero. Additional initial-state names declare held
        words. Strict units require an explicit initial value for every equation state.
    constants : list[NamedEquationValue], default=Field(default_factory=list)
        Ordered declarations. Repeated names refuse before dictionary conversion. An empty initial
        state selects the public constructor's default. Numeric partial states retain their supplied
        values; omitted equation states start at zero. Additional initial-state names declare held
        words. Strict units require an explicit initial value for every equation state.
    reset : list[EquationExpression], default=Field(default_factory=list)
        Ordered declarations. Repeated names refuse before dictionary conversion. An empty initial
        state selects the public constructor's default. Numeric partial states retain their supplied
        values; omitted equation states start at zero. Additional initial-state names declare held
        words. Strict units require an explicit initial value for every equation state.
    threshold : NonemptyText | None, default=None
        Authored event condition, stochastic threshold and graded-spike rules.
    dt : EquationValue, default=Field(default_factory=lambda: EquationValue(value=0.1))
        Positive inner timestep, with an explicit time unit in strict mode.
    method : IntegrationMethod, default="euler"
        Maintained integrator; order is retained for Gauss–Seidel updates.
    detection : Literal["level", "crossing", "poisson", "escape_rate"], default="level"
        Maintained event detection and threshold random generator.
    substeps : Annotated[int, Field(strict=True, ge=1)], default=1
        Positive inner steps per macro timestep.
    rate_expression : NonemptyText | None, default=None
        Authored event condition, stochastic threshold and graded-spike rules.
    probability_expression : NonemptyText | None, default=None
        Authored event condition, stochastic threshold and graded-spike rules.
    spike_value : NonemptyText | None, default=None
        Authored event condition, stochastic threshold and graded-spike rules.
    threshold_rng : Literal["lfsr16", "philox"], default="lfsr16"
        Maintained event detection and threshold random generator.
    rng_seed : ExactSeed, default=str(DEFAULT_LFSR16_SEED)
        Canonical decimal unsigned 64-bit key; strings avoid JavaScript loss.
    random_stream : Annotated[int, Field(strict=True, ge=0, lt=2 ** 32)], default=0
        Unsigned 32-bit counter-based random stream.
    units : Literal["none", "strict"], default="none"
        Explicit dimensional-validation mode.
    input_unit : EquationValue | None, default=None
        Authored quantity declaring the drive's physical dimension.

    Notes
    -----
    A live Python noise_rng object is not a serializable native compiler input.
    No such object is reconstructed or substituted from this request.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)
    equations: Annotated[list[EquationExpression], Field(min_length=1)]
    initial_state: list[NamedEquationValue] = Field(default_factory=list)
    parameters: list[NamedEquationValue] = Field(default_factory=list)
    constants: list[NamedEquationValue] = Field(default_factory=list)
    reset: list[EquationExpression] = Field(default_factory=list)
    threshold: NonemptyText | None = None
    dt: EquationValue = Field(default_factory=lambda: EquationValue(value=0.1))
    method: IntegrationMethod = "euler"
    detection: Literal["level", "crossing", "poisson", "escape_rate"] = "level"
    substeps: Annotated[int, Field(strict=True, ge=1)] = 1
    rate_expression: NonemptyText | None = None
    probability_expression: NonemptyText | None = None
    spike_value: NonemptyText | None = None
    threshold_rng: Literal["lfsr16", "philox"] = "lfsr16"
    rng_seed: ExactSeed = str(DEFAULT_LFSR16_SEED)
    random_stream: Annotated[int, Field(strict=True, ge=0, lt=2**32)] = 0
    units: Literal["none", "strict"] = "none"
    input_unit: EquationValue | None = None

    @field_validator("rng_seed")
    @classmethod
    def _exact_seed(cls, value: str) -> str:
        """Require a canonical decimal key in the native unsigned 64-bit domain."""
        parsed = int(value)
        if parsed >= 2**64 or value != str(parsed):
            raise ValueError("rng_seed must be a canonical unsigned 64-bit decimal string")
        return value

    @model_validator(mode="after")
    def _declarations(self) -> Self:
        """Reject lossy declaration conversion and undeclared state writes."""
        groups = (
            ("equations", [item.name for item in self.equations]),
            ("initial_state", [item.name for item in self.initial_state]),
            ("parameters", [item.name for item in self.parameters]),
            ("constants", [item.name for item in self.constants]),
            ("reset", [item.name for item in self.reset]),
        )
        for label, names in groups:
            if len(names) != len(set(names)):
                raise ValueError(f"{label} cannot repeat a symbol")
        declared = {item.name for item in self.equations}
        initial = {item.name for item in self.initial_state}
        if self.units == "strict" and not declared.issubset(initial):
            raise ValueError("Strict units require an initial value for every equation state")
        declared |= initial
        if any(item.name not in declared for item in self.reset):
            raise ValueError("reset contains an undeclared state")
        if self.dt.value <= 0:
            raise ValueError("dt must have a positive magnitude")
        values = [self.dt, *self.initial_state, *self.parameters, *self.constants]
        if self.input_unit is not None:
            values.append(self.input_unit)
            if self.input_unit.unit is None:
                raise ValueError("input_unit requires a physical unit")
        if self.units == "none" and any(item.unit is not None for item in values):
            raise ValueError("physical unit annotations require units='strict'")
        return self


class EquationIRProfile(BaseModel):
    """Native scalar geometry, product-register and function-lowering choices.

    Attributes
    ----------
    module_name : NonemptyText, default="sc_equation_neuron"
        Authored HDL identifier, validated by the compiler.
    data_width : Annotated[int, Field(strict=True, ge=1)], default=16
        All bits of a word; the compiler decides which widths it takes.
    fraction : Annotated[int, Field(strict=True, ge=0)], default=8
        Fractional bits of a word.
    signed : Annotated[bool, Field(strict=True)], default=True
        Requested signedness; unsupported datapaths refuse explicitly.
    overflow : Literal["saturate", "wrap", "trap"], default="saturate"
        What an integrated state does on overflow.
    rounding : Literal["truncate", "nearest", "bankers"], default="truncate"
        How a product is rounded.
    pipeline_stages : Annotated[int, Field(strict=True, ge=0)], default=0
        Number of registers for every product.
    pipeline_points : list[NonemptyText], default=Field(default_factory=list)
        Names of the products that get a register.
    function_lowering : Literal["lut-v1", "v2"], default="v2"
        How functions are computed in the circuit.
    random_precision : Literal["standard", "exact"], default="standard"
        How normal draws are computed in the circuit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)
    module_name: NonemptyText = "sc_equation_neuron"
    data_width: Annotated[int, Field(strict=True, ge=1)] = 16
    fraction: Annotated[int, Field(strict=True, ge=0)] = 8
    signed: Annotated[bool, Field(strict=True)] = True
    overflow: Literal["saturate", "wrap", "trap"] = "saturate"
    rounding: Literal["truncate", "nearest", "bankers"] = "truncate"
    pipeline_stages: Annotated[int, Field(strict=True, ge=0)] = 0
    pipeline_points: list[NonemptyText] = Field(default_factory=list)
    function_lowering: Literal["lut-v1", "v2"] = "v2"
    random_precision: Literal["standard", "exact"] = "standard"

    @model_validator(mode="after")
    def _product_selection(self) -> Self:
        """Keep global and per-product requests distinct and unambiguous."""
        if self.pipeline_stages and self.pipeline_points:
            raise ValueError("pipeline_stages and pipeline_points are mutually exclusive")
        if len(self.pipeline_points) != len(set(self.pipeline_points)):
            raise ValueError("pipeline_points cannot repeat a product")
        return self


class EquationIRRequest(BaseModel):
    """Versioned authored model and profile for a bounded compiler job.

    Attributes
    ----------
    schema_version : Literal["studio.equation-ir-request.v1"]
        Required descriptive identity; old lossy bodies are not made equivalent
        by silently filling missing source declarations.
    model : AuthoredEquationModel
        Complete serializable model declaration.
    profile : EquationIRProfile, default=Field(default_factory=EquationIRProfile)
        Numerical and hardware-output choices.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["studio.equation-ir-request.v1"]
    model: AuthoredEquationModel
    profile: EquationIRProfile = Field(default_factory=EquationIRProfile)


class EquationIRTextRequest(BaseModel):
    """Native graph text for bounded structural or semantic inspection.

    Attributes
    ----------
    ir_text : NonemptyText
        Actual native text, including its source binding when present.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    ir_text: NonemptyText


class EquationIREmitRequest(EquationIRTextRequest):
    """SystemVerilog emission with an explicit source-consistency requirement.

    Attributes
    ----------
    source_policy : Literal["require-bound", "structural-only"], default="require-bound"
        Require a replayable source by default. Structural-only emission permits
        unsourced native graphs, without making an authored-model claim.
        A source binding, when present, must always replay successfully.
    """

    source_policy: Literal["require-bound", "structural-only"] = "require-bound"
