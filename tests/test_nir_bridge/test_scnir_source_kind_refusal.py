# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the SC-NIR converter's source-kind refusal

"""SC-NIR conversion refuses a schema source kind it does not allocate."""

from __future__ import annotations

from typing import Any

import pytest

from sc_neurocore.ir.scnir_convert import (
    SCNIRConversionConfig,
    build_scnir_from_neuron_graph,
)

from tests.test_nir_bridge.scnir_delay_graphs import _neuron_graph


def test_scnir_conversion_refuses_a_source_kind_it_cannot_allocate() -> None:
    """A schema source kind the converter does not allocate (here ``replay``) is refused by name."""
    options: dict[str, Any] = {"bitstream_length": 256, "base_seed": 5, "source_kind": "replay"}
    config = SCNIRConversionConfig(**options)

    with pytest.raises(ValueError, match=r"^Unsupported source kind: 'replay'$"):
        build_scnir_from_neuron_graph(_neuron_graph(), config=config)
