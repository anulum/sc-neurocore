# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia neurons in an installation without JuliaCall

"""Ask for a Julia simulation where JuliaCall, a working Julia or the source of the kernel is missing."""

from __future__ import annotations

import json
from pathlib import Path

from tests.julia_requirement import require_julia_package
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

_PACKAGE = "accel/julia/neurons"


def test_the_simulation_names_the_missing_extra(tmp_path: Path) -> None:
    """The package loads, says that Julia is absent, and refuses a simulation with the reason.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an interpreter in which JuliaCall is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["juliacall"])
    answer = run_in_reduced_interpreter(
        python,
        "import json\n"
        "import numpy as np\n"
        "from sc_neurocore.accel.julia import neurons\n"
        "from sc_neurocore.accel.julia.neurons import _runtime\n"
        "refusals = []\n"
        "try:\n"
        "    neurons.simulate_mckean(np.ones(3))\n"
        "except ImportError as error:\n"
        "    refusals.append(str(error))\n"
        "print(json.dumps({'julia': _runtime.HAS_JULIA_NEURONS, 'refusals': refusals,\n"
        "    'own': neurons.is_julia_error(ValueError('of Python'))}))",
    )
    assert answer["julia"] is answer["own"] is False
    assert answer["refusals"] == ["juliacall not available; install the `julia` extra"]


_PARAMETERS = {
    "wong_wang": [0.1, 0.1, 0.0, 0.0, 0.1, 0.002, 0.641, 0.2609, 0.0497, 0.3255, 0.02, 1e-4],
    "jansen_rit": [0.0] * 6 + [3.25, 22.0, 100.0, 50.0, 135.0, 2.5, 6.0, 0.56, 1e-4],
    "wilson_cowan": [0.1, 0.05, 10.0, 6.0, 10.0, 1.0, 1.0, 2.0, 1.2, 2.8, 0.1],
    "ermentrout_kopell_pop": [0.1, -2.0, 1.0, 1.0, -5.0, 15.0, 0.01],
    "resonate_and_fire": [0.0, 0.0, -1.0, 10.0, 1.0, 0.01],
    "adaptive_threshold_if": [-65.0, -50.0, -65.0, -65.0, -50.0, 5.0, 10.0, 50.0, 0.1],
    "alpha": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 20.0, 5.0, 10.0, 1.0],
    "aihara_map": [0.1, 0.7, 1.0, 0.3968, 0.01],
    "nagumo_sato_map": [0.1, 0.6, 1.0, 0.2],
    "sc_adaptive_threshold_map": [0.0, 0.0, 1.5, 0.95, 0.3, 0.8, 0.8],
    "sc_chaotic_map": [0.0, 0.0, 0.7, 0.95, 2.0, 0.05, 0.5],
    "non_resetting_lif": [],
    "sc_non_resetting_adaptive_lif": [],
    "mat": [],
    "sc_resetting_mat": [],
    "sigma_delta": [],
    "sc_sigma_delta_accumulator": [],
    "energy_lif": [],
    "sc_normalized_energy_lif": [],
    "brunel_wang": [-70.0, 0.0, -70.0, -55.0, -50.0, 20.0, 2.0, 2.08, 0.104, 0.327, 1.25]
    + [0.0, 0.0, -70.0, 0.5, 1.0, 0.1],
    "compte_wm": [-70.0]
    + [0.0] * 5
    + [0.025, 0.0031, 0.000381, 0.001336, -70.0, 0.0, -70.0]
    + [0.5, 1.0, 2.0, 100.0, 2.0, 10.0, 0.5, -50.0, -60.0, 2.0, 0.02],
    "amari_field": [[0.0, 0.0], 10.0, 1.5, 2.0, 0.75, 1.0, 0.5, 0.5],
}
#: Input traces of an empty batch for the models that do not take exactly one row.
_TRACES = {
    "alpha": [[], []],
    "wong_wang": [[], [], []],
    "brunel_wang": [[], [], [], []],
    "compte_wm": [[], [], [], []],
    "amari_field": [[[0.0, 0.0]]],
}
_REQUEST = json.dumps([_PARAMETERS, _TRACES])
#: Models whose source is not called like them.
_SOURCES = {
    name: f"{name}_neuron"
    for name in ("aihara_map", "nagumo_sato_map", "sc_adaptive_threshold_map", "sc_chaotic_map")
}
_REFUSALS = """
import importlib, json, sys
from sc_neurocore.accel.julia import neurons
parameters, traces = json.loads(sys.argv[1])
refusals = {}
for name, values in parameters.items():
    wrapper = neurons
    if name.endswith("_map"):  # the package itself does not export the maps
        wrapper = importlib.import_module("sc_neurocore.accel.julia.neurons." + name)
    try:
        getattr(wrapper, "simulate_" + name)(*values, *traces.get(name, [[]]))
    except (ImportError, FileNotFoundError) as error:
        refusals[name] = f"{type(error).__name__}: {error}"
try:
    neurons.simulate_rk4_neuron("adex", [0.0])
except (ImportError, FileNotFoundError) as error:
    refusals["rk4_neurons"] = f"{type(error).__name__}: {error}"
available = [
    name for name in parameters
    if importlib.import_module("sc_neurocore.accel." + name).backend_available("julia")
]
print(json.dumps({"refusals": refusals, "available": available}))
"""


def test_every_model_names_the_missing_package(tmp_path: Path) -> None:
    """No model has a Julia lane without the bridge, and each says what to install."""
    python = reduced_interpreter(tmp_path / "plain", withheld=["juliacall"])
    source = linked_installation(tmp_path / "installed", real_files=[f"{_PACKAGE}/_runtime.py"])
    answer = run_in_installation(source, _REFUSALS, _REQUEST, interpreter=python)
    reason = (
        "ImportError: The Julia backend needs juliacall with a started Julia; "
        "install the `julia` extra"
    )
    assert answer == {
        "refusals": dict.fromkeys([*_PARAMETERS, "rk4_neurons"], reason),
        "available": [],
    }


_DISPATCHERS = (
    "adaptive_threshold_if",
    "aihara_map",
    "alpha",
    "amari_field",
    "benda_herz",
    "brunel_wang",
    "compte_wm",
    "energy_lif",
    "ermentrout_kopell_pop",
    "jansen_rit",
    "mat",
    "mckean",
    "nagumo_sato_map",
    "non_resetting_lif",
    "resonate_and_fire",
    "sc_adaptive_threshold_map",
    "sc_chaotic_map",
    "sc_non_resetting_adaptive_lif",
    "sc_normalized_energy_lif",
    "sc_resetting_mat",
    "sc_sigma_delta_accumulator",
    "sc_stochastic_rate_adaptation",
    "sigma_delta",
    "wilson_cowan",
    "wong_wang",
)
_SELECTIONS = """
import importlib, json, sys
answers = {}
for name in json.loads(sys.argv[1]):
    dispatcher = importlib.import_module("sc_neurocore.accel." + name)
    try:
        answers[name] = [dispatcher.backend_available("julia"), dispatcher.auto_backend()]
    except Exception as error:
        answers[name] = f"{type(error).__name__}: {error}"
print(json.dumps(answers))
"""


def test_a_julia_that_does_not_start_is_an_absent_lane(tmp_path: Path) -> None:
    """The bridge is installed and its Julia is missing: every model runs on, in Python here."""
    require_julia_package()
    source = linked_installation(
        tmp_path / "installed",
        real_files=[f"{_PACKAGE}/_runtime.py"],
        withheld=["accel/go", "accel/mojo"],
    )
    python = reduced_interpreter(tmp_path / "plain", withheld=["sc-neurocore-engine"])
    broken = {
        "PYTHON_JULIACALL_EXE": str(tmp_path / "no-julia"),
        "PYTHON_JULIACALL_PROJECT": str(tmp_path),
        "PYTHON_JULIACALL_INIT": "yes",
    }
    selections = run_in_installation(
        source, _SELECTIONS, json.dumps(_DISPATCHERS), environment=broken, interpreter=python
    )
    assert selections == dict.fromkeys(_DISPATCHERS, [False, "python"])
    answer = run_in_installation(
        source, _REFUSALS, _REQUEST, environment=broken, interpreter=python
    )
    reason = "ImportError: Julia did not start. Check the PYTHON_JULIACALL settings"
    assert answer == {
        "refusals": dict.fromkeys([*_PARAMETERS, "rk4_neurons"], reason),
        "available": [],
    }


def test_a_package_without_the_julia_sources_names_the_missing_file(tmp_path: Path) -> None:
    """The wheel does not ship the sources; each model names its own file and its folder."""
    names = {name: _SOURCES.get(name, name) for name in [*_PARAMETERS, "rk4_neurons"]}
    source = linked_installation(
        tmp_path / "installed",
        real_files=[f"{_PACKAGE}/_runtime.py"],
        withheld=[f"{_PACKAGE}/{source}.jl" for source in names.values()],
    )
    answer = run_in_installation(source, _REFUSALS, _REQUEST)
    folder = source / "sc_neurocore" / _PACKAGE
    assert answer == {
        "refusals": {
            name: f"FileNotFoundError: {file}.jl is missing at {folder}"
            for name, file in names.items()
        },
        "available": [],
    }
