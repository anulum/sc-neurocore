# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Small contract edges of the catalogue, lanes and phase layer

"""Answers the catalogue gives at its edges: absent files, stochastic triggers, scalars."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from sc_neurocore.neurons.descriptor_generator import _instance_state_is_vector
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.models import AdExNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from sc_neurocore.scpn.layers.l8_phase_field import L8_PhaseFieldLayer, L8_StochasticParameters
from tests.studio_linked_installation import run_in_installation
from tests.studio_model_descriptor_installation import installation_with_descriptors
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


_DESCRIPTOR_PAYLOAD = """
import json
import sys

from sc_neurocore.neurons import model_catalogue

print(
    json.dumps(
        {
            "catalogue": model_catalogue.__file__,
            "registered": str(model_catalogue.descriptor_path(sys.argv[1])),
            "payload": model_catalogue.load_descriptor_payload(sys.argv[1]),
        }
    )
)
"""
_RUST_LANE = """
import dataclasses
import json
import sys

from sc_neurocore.runtime_lanes import lane_statuses

rust = {status.lane: status for status in lane_statuses()}["rust"]
print(json.dumps({**dataclasses.asdict(rust), "imported": "sc_neurocore_engine" in sys.modules}))
"""


class NeedsAnArgument:
    """A model class that cannot be built with no arguments."""

    def __init__(self, size: int) -> None:
        self.state = [0.0] * size


def test_a_state_field_is_a_vector_only_when_a_default_instance_holds_one() -> None:
    """A state field counts as a vector only when a default instance holds one."""
    assert _instance_state_is_vector(AdExNeuron, "v") is False
    assert _instance_state_is_vector(NeedsAnArgument, "state") is False


@pytest.mark.parametrize(
    ("neuron", "noisy"),
    [
        (EquationNeuron({"v": "-v"}, detection="escape_rate", rate_expression="0.5*v"), False),
        (
            EquationNeuron({"v": "-v"}, detection="poisson", probability_expression="0.1*xi"),
            True,
        ),
    ],
    ids=["escape-rate", "poisson"],
)
def test_diffusion_noise_is_found_in_a_stochastic_trigger_expression(
    neuron: EquationNeuron, noisy: bool
) -> None:
    """A trigger expression that reads ``xi`` makes the neuron use diffusion noise.

    Parameters
    ----------
    neuron : EquationNeuron
        A neuron with an escape-rate or Poisson trigger.
    noisy : bool
        Whether its trigger expression reads the noise term.
    """
    assert neuron.uses_diffusion_noise is noisy


def test_a_registered_descriptor_missing_from_disk_reads_as_absent(tmp_path: Path) -> None:
    """A partial installation that lost a shipped descriptor reads it as absent.

    The installation's own copy of the AdEx descriptor is removed: the class
    stays registered at that path, and the real reader finds no file there.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the installation is laid out.
    """
    source, descriptor = installation_with_descriptors(tmp_path / "installation", "AdExNeuron")
    descriptor.unlink()
    answer = run_in_installation(source, _DESCRIPTOR_PAYLOAD, "AdExNeuron")
    assert Path(answer["catalogue"]).is_relative_to(source)
    assert Path(answer["registered"]) == descriptor
    assert answer["payload"] is None


def test_a_schema_neuron_reports_the_profile_it_was_authored_with() -> None:
    """A neuron built from a schema reports that schema's resolved profile."""
    neuron = UniversalNeuron.from_schema("lif")
    assert neuron.profile.stem == "LIF"


def test_a_lane_module_is_probed_without_importing_it(tmp_path: Path) -> None:
    """The Rust lane is found here without an import, and is absent without the engine.

    Each answer comes from a fresh interpreter: this one, which has the engine
    installed, and a real environment from which the engine is withheld.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the environment without the engine is made.
    """
    here = run_in_reduced_interpreter(Path(sys.executable), _RUST_LANE)
    assert (here["resources_present"], here["imported"]) == (True, False)
    assert here["detail"] == "The sc_neurocore_engine package is installed."
    without = reduced_interpreter(tmp_path / "runtime", withheld=["sc-neurocore-engine"])
    absent = run_in_reduced_interpreter(without, _RUST_LANE)
    assert (absent["resources_present"], absent["imported"]) == (False, False)
    assert absent["detail"].startswith("The sc_neurocore_engine package is not installed.")


def test_a_phase_layer_without_pulsar_frequencies_refuses_to_step() -> None:
    """A phase layer whose pulsar frequencies are gone refuses to step."""
    layer = L8_PhaseFieldLayer(L8_StochasticParameters(n_pulsars=2, bitstream_length=8, rng_seed=1))
    layer.params.pulsar_omegas = None  # simulate corrupted layer state
    with pytest.raises(RuntimeError, match="pulsar frequencies were not initialised"):
        layer.step(0.001)
