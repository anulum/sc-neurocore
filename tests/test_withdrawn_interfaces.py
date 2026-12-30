# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public imports after the withdrawal of the device adapters and weight loader

"""Applications fail at import instead of receiving synthetic samples or weights."""

from __future__ import annotations

from importlib import import_module, resources

import pytest

from sc_neurocore import interfaces, model_zoo


@pytest.mark.parametrize("name", ["LSLBridge", "ROS2Node"])
def test_the_source_package_offers_no_device_adapter(name: str) -> None:
    """Neither a star import nor a named lookup yields a simulated device."""
    assert name not in interfaces.__all__
    with pytest.raises(AttributeError):
        getattr(interfaces, name)


@pytest.mark.parametrize(
    "module",
    ["sc_neurocore.interfaces.real_world", "sc_neurocore.model_zoo.pretrained"],
)
def test_an_old_direct_import_fails_at_the_requested_module(module: str) -> None:
    """An unrelated missing dependency must never stand in for a removed module."""
    with pytest.raises(ModuleNotFoundError) as exc:
        import_module(module)
    assert exc.value.name == module


def test_the_model_zoo_publishes_neither_a_loader_nor_initial_weights() -> None:
    """Check the public namespace and resources visible to an importing application."""
    assert "load_pretrained" not in model_zoo.__all__
    assert not hasattr(model_zoo, "load_pretrained")
    weights = resources.files(model_zoo).joinpath("weights")
    assert not weights.is_dir() or not any(weights.iterdir())
