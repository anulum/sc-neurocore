# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Root and layer lazy-facade contracts

"""Verify advertised public symbols and lazy package facades."""

import pytest

import sc_neurocore
from tests.studio_linked_installation import REPOSITORY, run_in_installation


def test_all_symbols_importable() -> None:
    """Every advertised root package symbol resolves through the lazy facade."""
    for name in sc_neurocore.__all__:
        assert hasattr(sc_neurocore, name), f"Missing export: {name}"


def test_unknown_lazy_symbol_raises_attribute_error() -> None:
    """Unknown root-package attributes fail with the standard attribute error."""
    missing_name = "not_a_public_symbol"
    with pytest.raises(AttributeError, match="has no attribute 'not_a_public_symbol'"):
        getattr(sc_neurocore, missing_name)


def test_a_submodule_is_loaded_when_it_is_first_asked_for() -> None:
    """The package alone does not load it, and afterwards it is an attribute like any other."""
    answer = run_in_installation(
        REPOSITORY / "src",
        """
import json, sys
import sc_neurocore
before = "sc_neurocore.datasets" in sys.modules
datasets = sc_neurocore.datasets
print(json.dumps({
    "before": before,
    "same": datasets is sys.modules["sc_neurocore.datasets"] is vars(sc_neurocore)["datasets"],
    "names": datasets.__all__,
}))
""",
    )
    assert (answer["before"], answer["same"]) == (False, True)
    assert "load_shd" in answer["names"]


def test_dir_lists_lazy_public_api() -> None:
    """The package directory includes lazily exposed public API names."""
    public_names = dir(sc_neurocore)
    assert "StochasticLIFNeuron" in public_names
    assert "BitstreamEncoder" in public_names
    assert "JaxSCDenseLayer" in public_names
    assert "not_a_public_symbol" not in public_names


def test_jax_dense_layer_resolves_from_public_facades() -> None:
    """The optional JAX dense layer class resolves without constructing JAX state."""
    from sc_neurocore import layers
    from sc_neurocore.layers.jax_dense_layer import JaxSCDenseLayer

    assert sc_neurocore.JaxSCDenseLayer is JaxSCDenseLayer
    assert layers.JaxSCDenseLayer is JaxSCDenseLayer
    assert "JaxSCDenseLayer" in layers.__all__


def test_layers_lazy_facade_lists_exports_and_rejects_unknown_symbols() -> None:
    """The layer package lazy facade exposes directory entries and standard errors."""
    from sc_neurocore import layers

    missing_name = "not_a_layer_symbol"
    assert "JaxSCDenseLayer" in dir(layers)
    with pytest.raises(AttributeError, match=missing_name):
        getattr(layers, missing_name)
