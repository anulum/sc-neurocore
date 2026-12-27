# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tutorials run from their first example to their last

"""Run the examples of a tutorial in order, as a reader does who types them in one session.

An example may use names of the ones before it. Where a block of output follows an example, the
example prints exactly that. Every tutorial has a Python process of its own, like the reader's.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.engine_requirement import require_engine
from tests.tutorial_session_support import EXAMPLE

REPOSITORY = Path(__file__).resolve().parents[1]
TUTORIALS = REPOSITORY / "docs" / "tutorials"
PAGES = (
    "01_stochastic_computing_fundamentals.md",
    "02_building_your_first_snn.md",
    "04_hyperdimensional_computing.md",
    "05_rust_engine_performance.md",
    "06_brunel_network_translation.md",
    "07_mnist_sc_classification.md",
    "08_online_learning_stdp.md",
    "09_hardware_cosimulation.md",
    "10_reservoir_computing.md",
    "11_multi_scale_networks.md",
    "12_neuromorphic_signal_processing.md",
    "13_fixed_point_design.md",
    "14_network_export_deployment.md",
    "15_quantum_sc_hybrid.md",
    "16_debugging_sc_networks.md",
    "17_custom_neuron_models.md",
    "18_ensemble_methods.md",
    "19_sc_theory_deep_dive.md",
    "20_adapter_ecosystem.md",
    "21_formal_verification.md",
    "22_neuron_model_selection.md",
    "23_spike_train_analysis.md",
    "24_biological_circuits.md",
    "25_sc_quantum_bridge.md",
    "26_predictive_coding.md",
    "27_fault_tolerance.md",
    "28_learning_rules.md",
    "29_spikeinterface_import.md",
    "30_nir_bridge.md",
    "31_network_simulation_engine.md",
    "32_identity_substrate.md",
    "33_equation_to_verilog.md",
    "34_arcane_neuron.md",
    "35_model_zoo.md",
    "36_mpi_distributed.md",
    "38_ann_to_snn_conversion.md",
    "40_deploy_to_fpga.md",
    "41_energy_estimation.md",
    "42_spike_debugger.md",
    "43_platform_profiler.md",
    "44_model_compression.md",
    "45_dvs_pipeline.md",
    "46_neurobench.md",
    "47_autofit.md",
    "48_digital_twin.md",
    "49_multimodal_fusion.md",
    "50_aer_communication.md",
    "51_nas.md",
    "52_formal_equiv.md",
    "53_spike_profiler.md",
    "54_spikformer.md",
    "55_online_learning.md",
    "56_architecture_doctor.md",
    "57_spike_augmentation.md",
    "58_continual_learning.md",
    "59_chip_compiler.md",
    "60_temporal_verification.md",
    "61_explainability.md",
    "62_privacy.md",
    "63_fault_resilience.md",
    "64_encoding_optimizer.md",
    "65_event_driven.md",
    "66_snn_optimizer.md",
    "67_spike_dsp.md",
    "68_homeostasis.md",
    "69_multi_timescale.md",
    "70_spike_codec.md",
    "71_symbolic_reasoning.md",
    "72_energy_accounting.md",
    "73_spike_gnn.md",
    "74_reservoir.md",
    "75_spike_norm.md",
    "77_qat.md",
    "78_residual.md",
    "79_control.md",
    "80_contrastive.md",
    "81_transfer.md",
    "82_spike_ode.md",
    "83_topology.md",
    "84_few_shot.md",
)
#: Packages that a tutorial tells its reader to install.
EXTRAS = ("matplotlib", "nir", "pennylane", "sklearn", "torch")
#: Programs that the examples of a tutorial start.
PROGRAMS = ("iverilog", "sby")


def run_page(page: Path, folder: Path) -> subprocess.CompletedProcess[str]:
    """Run one page in a process of its own that finds the packages of the checkout.

    Parameters
    ----------
    page : Path
        The tutorial.
    folder : Path
        Empty folder in which the examples run.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The ended process with what it printed.
    """
    paths = [str(REPOSITORY / part) for part in ("bridge", "src", ".")]
    if "PYTHONPATH" in os.environ:
        paths.append(os.environ["PYTHONPATH"])
    return subprocess.run(
        [sys.executable, "-P", "-m", "tests.tutorial_session_support", str(page), str(folder)],
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths), "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("name", PAGES)
def test_a_tutorial_runs_from_top_to_bottom(name: str, tmp_path: Path) -> None:
    """Every example runs after the ones above it and prints the output the page states.

    Parameters
    ----------
    name : str
        File name of the tutorial.
    tmp_path : Path
        Empty folder in which the examples run.
    """
    text = (TUTORIALS / name).read_text(encoding="utf-8")
    imported = set(re.findall(r"^ *(?:import|from) (\w+)", text, re.M))
    if "sc_neurocore_engine" in imported:
        require_engine()
    for package in EXTRAS:
        if package in imported and importlib.util.find_spec(package) is None:
            pytest.skip(f"the tutorial uses {package}")
    for program in PROGRAMS:
        if f'"{program}"' in text and shutil.which(program) is None:
            pytest.skip(f"the tutorial starts {program}")
    assert len(EXAMPLE.findall(text)) == len(
        re.findall(r"^\s*(?:`{3,}|~{3,})\s*(?:python|py)\b", text, re.M | re.I)
    )
    ended = run_page(TUTORIALS / name, tmp_path)
    assert ended.returncode == 0, ended.stdout + ended.stderr


def test_a_page_that_prints_something_else_is_refused(tmp_path: Path) -> None:
    """The process names the page, the line, the stated output and the printed one.

    Parameters
    ----------
    tmp_path : Path
        Empty folder for the page.
    """
    page = tmp_path / "page.md"
    page.write_text(
        "Text.\n\n```python\nkept = 1\n```\n\n```python\nprint(kept + 1)\n```\n\n```text\n3\n```\n",
        encoding="utf-8",
    )
    ended = run_page(page, tmp_path)
    assert (ended.returncode, ended.stdout) == (1, "page.md:8\nstated:\n3\nprinted:\n2\n\n")
