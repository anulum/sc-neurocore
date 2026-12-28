# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Limits of the photonic Network-on-Chip bridge

"""Edge contracts for the photonic Network-on-Chip bridge."""

from __future__ import annotations

import numpy as np
import pytest

import sc_neurocore.bridges.photonic_noc as photonic_noc


def test_power_budget_counts_failed_detector_paths() -> None:
    """Fail closed when accumulated optical loss drops below sensitivity."""
    design = photonic_noc.PhotonicCircuitDesign(
        name="lossy",
        waveguides=[
            photonic_noc.WaveguideSegment(
                source=0,
                target=1,
                length_um=1_000.0,
                loss_db=35.0,
            )
        ],
        mzi_gates=[
            photonic_noc.MZIGate(
                gate_id="mzi_loss",
                input_ports=[0],
                output_port=1,
                insertion_loss_db=2.0,
            )
        ],
        wdm_channels=[],
        n_nodes=2,
    )

    result = photonic_noc.PowerBudgetAnalyzer().analyze(design)

    assert result["n_failed"] == 1
    assert result["paths"][0]["passed"] is False
    assert result["paths"][0]["margin_db"] < 0.0


def test_visualization_reports_truncated_waveguide_inventory() -> None:
    """Keep long photonic inventories readable by reporting omitted paths."""
    design = photonic_noc.PhotonicCircuitDesign(
        name="long_waveguide_inventory",
        waveguides=[
            photonic_noc.WaveguideSegment(
                source=index,
                target=index + 1,
                length_um=100.0 + float(index),
                loss_db=0.1,
            )
            for index in range(11)
        ],
        mzi_gates=[],
        wdm_channels=[],
        n_nodes=12,
    )

    rendering = photonic_noc.visualize_photonic(design)

    assert "... and 1 more" in rendering


@pytest.mark.parametrize("name", ["XOR", "bar", ""])
def test_an_unknown_gate_is_refused_with_the_known_names(name: str) -> None:
    """A gate without a phase shift would get the phase of a multiplication."""
    with pytest.raises(ValueError, match=f"unknown photonic gate '{name}'; known gates: AND, MUL"):
        photonic_noc.MZICompiler().compile_gate(name, [0, 1], 2)
    gates = [{"type": name, "inputs": [0, 1], "output": 2}]
    with pytest.raises(ValueError, match="unknown photonic gate"):
        photonic_noc.SCToPhotonic().compile(np.eye(3, k=1), gate_specs=gates)


def test_the_compiler_takes_a_channel_limit() -> None:
    """More than 96 nodes need another limit, and a smaller one is kept as well."""
    chain = np.eye(97, k=1)
    with pytest.raises(ValueError, match="97 signals exceeds the max_channels cap of 96"):
        photonic_noc.SCToPhotonic().compile(chain)
    for limit in (0, 97):
        design = photonic_noc.SCToPhotonic(max_channels=limit).compile(chain)
        assert len({channel.wavelength_nm for channel in design.wdm_channels}) == 97
    with pytest.raises(ValueError, match="cap of 2"):
        photonic_noc.SCToPhotonic(max_channels=2).compile(np.eye(3, k=1))
