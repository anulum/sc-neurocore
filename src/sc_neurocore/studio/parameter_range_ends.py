# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Ends of declared parameter ranges that a model refuses

"""Which ends of the declared parameter ranges a catalogue model refuses to run with."""

from __future__ import annotations

from functools import cache

from sc_neurocore.studio.model_run_contract import (
    ModelInputError,
    ModelSimulationFailure,
    resolve_model_run_inputs,
    validated_model_descriptor,
)

_Ends = tuple[str, ...]


def _runs(name: str, overrides: dict[str, float]) -> bool:
    """Say whether a model computes one step with these parameters and its default drive."""
    from sc_neurocore.studio.model_simulate import simulate_model

    try:
        step_ms = resolve_model_run_inputs(name, overrides, None).step_ms
        simulate_model(name, overrides, None, step_ms, None, max_steps=1)
    except (ImportError, ModelInputError, ModelSimulationFailure):
        return False
    return True


@cache
def _tried_ends(name: str) -> tuple[tuple[str, _Ends], ...] | None:
    """Try every declared end once in each process; the answer depends on the model alone."""
    descriptor = validated_model_descriptor(name)
    if descriptor is None or not _runs(name, {}):
        return None
    return tuple(
        (
            parameter.name,
            tuple(
                end
                for end, value in zip(("min", "max"), parameter.value_range, strict=True)
                if not _runs(name, {parameter.name: value})
            ),
        )
        for parameter in descriptor.parameters
        if parameter.value_range is not None
    )


def refused_range_ends(name: str) -> dict[str, list[str]] | None:
    """Return the ends of every declared range that the model refuses.

    A declared range bounds one parameter alone. The model may exclude an end of it, as a
    conductance that must be positive excludes zero, or refuse it beside the values of its
    other parameters, as a reset above the threshold. Each end is tried in one step of the
    model, while every other parameter keeps its default.

    Parameters
    ----------
    name : str
        Registered model identity.

    Returns
    -------
    dict[str, list[str]] | None
        ``min`` and ``max`` as far as they are refused, for every parameter with a declared
        range, or None when the model has no descriptor or does not run with its defaults.
    """
    tried = _tried_ends(name)
    return None if tried is None else {parameter: list(ends) for parameter, ends in tried}


__all__ = ["refused_range_ends"]
