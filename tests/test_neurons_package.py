# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the lazy neuron package

"""The public package ``sc_neurocore.neurons`` loads a model when it is first asked for.

Which class a name gives with the Rust engine, without it and with ``SC_NEUROCORE_NO_RUST``
is asked in processes of their own by ``tests/test_neuron_facade_completeness.py``.
"""

from __future__ import annotations

import pytest

from sc_neurocore import neurons


def test_a_model_is_loaded_once_and_kept() -> None:
    """The first access puts the class into the package, where the next one finds it."""
    first = neurons.AdExNeuron
    assert first.__name__ == "AdExNeuron"
    assert vars(neurons)["AdExNeuron"] is first
    assert neurons.AdExNeuron is first


def test_an_unknown_name_is_an_attribute_error() -> None:
    """The message names the package and the name that it does not have."""
    unknown = "UnknownNeuron"
    with pytest.raises(
        AttributeError, match="'sc_neurocore.neurons' has no attribute 'UnknownNeuron'"
    ):
        getattr(neurons, unknown)
