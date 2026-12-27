# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestChipSpec from former test_chip_compiler.py

"""The built-in chip descriptions, and the same descriptions in a JSON file."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from sc_neurocore.chip_compiler import BUILTIN_CHIPS, ChipSpec, CoreSpec, load_chip_spec


class TestChipSpec:
    """The built-in neuromorphic chip specifications."""

    def test_loihi2(self) -> None:
        """Loihi 2 has 128 cores of 8192 neurons and 128 KB for weights, and it learns."""
        chip = BUILTIN_CHIPS["loihi2"]
        assert chip.total_neurons == 128 * 8192
        assert chip.core.max_synapses * chip.core.weight_bits == 128 * 1024 * 8
        assert chip.core.has_on_chip_learning
        assert "LIF" in chip.core.supported_neuron_types

    def test_xylo(self) -> None:
        """Xylo has 1000 neurons and no on-chip learning."""
        chip = BUILTIN_CHIPS["xylo"]
        assert chip.total_neurons == 1000
        assert not chip.core.has_on_chip_learning

    def test_speck(self) -> None:
        """Speck has nine cores with 8-bit weights."""
        chip = BUILTIN_CHIPS["speck"]
        assert chip.total_cores == 9
        assert chip.core.weight_bits == 8

    def test_akida(self) -> None:
        """Akida is made by BrainChip."""
        chip = BUILTIN_CHIPS["akida"]
        assert chip.vendor == "BrainChip"

    def test_spinnaker2(self) -> None:
        """SpiNNaker 2 allows 256 delay steps."""
        chip = BUILTIN_CHIPS["spinnaker2"]
        assert chip.core.max_delay_steps == 256

    def test_brainscales2(self) -> None:
        """BrainScaleS-2 has an analogue noise CV of 0.20."""
        chip = BUILTIN_CHIPS["brainscales2"]
        assert chip.analog_noise_cv == 0.20

    def test_fits(self) -> None:
        """A chip fits a small network and not a huge one."""
        chip = BUILTIN_CHIPS["loihi2"]
        assert chip.fits(1000)
        assert not chip.fits(128 * 8192 + 1)
        assert not chip.fits(1000, max_fan_out=8193)

    def test_cores_needed(self) -> None:
        """The core count rounds the neurons up per core."""
        chip = BUILTIN_CHIPS["loihi2"]
        assert chip.cores_needed(8192) == 1
        assert chip.cores_needed(8193) == 2

    def test_total_power(self) -> None:
        """The total power is the per-core power times the cores."""
        chip = BUILTIN_CHIPS["loihi2"]
        assert chip.total_power_mw == 128 * 0.5

    def test_builtin_count(self) -> None:
        """At least six chips are built in."""
        assert len(BUILTIN_CHIPS) >= 6


@pytest.mark.parametrize("name", sorted(BUILTIN_CHIPS))
def test_a_description_survives_a_json_file(name: str, tmp_path: Path) -> None:
    """Every field of a built-in chip can stand in a file and comes back as it was."""
    chip = BUILTIN_CHIPS[name]
    payload = asdict(chip)
    if not payload["core"]["learning_rules"]:
        del payload["core"]["learning_rules"]
    path = tmp_path / "chip.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_chip_spec(path) == chip


def test_a_file_may_leave_out_what_has_a_default(tmp_path: Path) -> None:
    """Four fields of the chip and four of its core are enough."""
    path = tmp_path / "chip.json"
    core = {
        "max_neurons": 4,
        "max_synapses_per_neuron": 8,
        "weight_bits": 2,
        "supported_neuron_types": ["LIF"],
    }
    path.write_text(
        json.dumps({"name": "tiny", "vendor": "Lab", "total_cores": 1, "core": core}),
        encoding="utf-8",
    )
    assert load_chip_spec(path) == ChipSpec("tiny", "Lab", 1, CoreSpec(4, 8, 2, ["LIF"]))
