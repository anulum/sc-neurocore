# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tutorials run from their first example to their last

"""Run the examples of a tutorial in order, as a reader does who types them in one session.

An example may use names of the ones before it. Where a block of output follows an example, the
example prints exactly that.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pytest

from tests.engine_requirement import require_engine

TUTORIALS = Path(__file__).resolve().parents[1] / "docs" / "tutorials"
PAGES = (
    "01_stochastic_computing_fundamentals.md",
    "02_building_your_first_snn.md",
    "05_rust_engine_performance.md",
    "07_mnist_sc_classification.md",
    "08_online_learning_stdp.md",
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
    "22_neuron_model_selection.md",
    "23_spike_train_analysis.md",
    "24_biological_circuits.md",
    "25_sc_quantum_bridge.md",
    "26_predictive_coding.md",
    "27_fault_tolerance.md",
    "28_learning_rules.md",
    "34_arcane_neuron.md",
    "35_model_zoo.md",
    "38_ann_to_snn_conversion.md",
    "41_energy_estimation.md",
    "42_spike_debugger.md",
    "43_platform_profiler.md",
    "44_model_compression.md",
    "45_dvs_pipeline.md",
    "47_autofit.md",
    "48_digital_twin.md",
    "49_multimodal_fusion.md",
    "52_formal_equiv.md",
    "53_spike_profiler.md",
    "54_spikformer.md",
    "55_online_learning.md",
    "56_architecture_doctor.md",
    "57_spike_augmentation.md",
    "60_temporal_verification.md",
    "61_explainability.md",
    "62_privacy.md",
    "66_snn_optimizer.md",
    "69_multi_timescale.md",
    "70_spike_codec.md",
    "71_symbolic_reasoning.md",
    "77_qat.md",
    "79_control.md",
    "81_transfer.md",
    "82_spike_ode.md",
    "83_topology.md",
    "84_few_shot.md",
)
#: Packages that a tutorial tells its reader to install.
EXTRAS = ("pennylane", "sklearn", "torch")
#: An example and, below it, the output it states.
EXAMPLE = re.compile(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```\n)?", re.M | re.S)


@pytest.mark.parametrize("name", PAGES)
def test_a_tutorial_runs_from_top_to_bottom(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every example runs after the ones above it and prints the output the page states.

    Parameters
    ----------
    name : str
        File name of the tutorial.
    tmp_path : Path
        Empty folder in which the examples run.
    capsys : pytest.CaptureFixture[str]
        Captures what an example prints.
    """
    text = (TUTORIALS / name).read_text(encoding="utf-8")
    imported = set(re.findall(r"^ *(?:import|from) (\w+)", text, re.M))
    if "sc_neurocore_engine" in imported:
        require_engine()
    if "matplotlib" in imported:
        pytest.importorskip("matplotlib", reason="the tutorial draws a plot").use("Agg")
    for package in EXTRAS:
        if package in imported:
            pytest.importorskip(package, reason=f"the tutorial uses {package}")
    examples = list(EXAMPLE.finditer(text))
    assert len(examples) == len(
        re.findall(r"^\s*(?:`{3,}|~{3,})\s*(?:python|py)\b", text, re.M | re.I)
    )
    names: dict[str, object] = {"__name__": "__main__"}
    with contextlib.chdir(tmp_path):
        for match in examples:
            line = text.count("\n", 0, match.start()) + 2
            exec(compile("\n" * (line - 1) + match[1], name, "exec"), names)
            printed = capsys.readouterr().out
            if match[2] is not None:
                assert printed == match[2], f"{name}:{line}"
