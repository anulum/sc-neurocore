# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTranscendentalCoSimulation from former test_cosim_glif.py

"""Focused suite: TestTranscendentalCoSimulation from former test_cosim_glif.py."""

from __future__ import annotations

import pytest
from sc_neurocore.neurons.universal_dsl import (
    UniversalNeuron,
)
from tests.cosim_glif_support import (
    _TRANSCENDENTAL_COMPILE_MODELS,
)
from tests.cosim_support import (
    _verilog_compiles,
    HAS_IVERILOG,
)


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog not available")
class TestTranscendentalCoSimulation:
    """Auto model→RTL compile contracts for GLIF."""

    @pytest.mark.parametrize("model_name", _TRANSCENDENTAL_COMPILE_MODELS)
    def test_transcendental_model_lowers_to_valid_verilog(self, model_name: str) -> None:
        """The retained schema lowers to valid Verilog without malformed literals.

        This is the emitter-fix verification: before the negative-LUT-literal,
        cosh, and empty-parameter fixes these models either raised
        "Unsupported function" or emitted malformed `W'sd-N` literals. The canonical
        GLIF5 uses its dedicated committed Q32.32 lane; this generic compiler check
        therefore covers the retained four-state project schema.
        """
        neuron = UniversalNeuron.from_schema(model_name)
        with pytest.raises(ValueError, match="parameter tau_asc2=200.0 outside"):
            neuron.to_verilog(module_name=f"sc_{model_name}")
        verilog = neuron.to_verilog(module_name=f"sc_{model_name}", data_width=32, fraction=16)
        assert "'sd-" not in verilog  # no malformed negative literals
        assert _verilog_compiles(model_name, verilog)
