# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Demonstrations as programs

"""Each quick demonstration runs from the command line and prints its results."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.host_limits import time_limit


OPTIONS = {
    "demonstration_convergence": ["--output", "results"],
    "demo_pattern_pca": ["--output", "figure.png"],
    "learning_demo": ["--output", "figure.png"],
    "system_level_demo": ["--output", "results"],
    "spatial_generative_demo": ["--output", "results"],
    "whitepaper_benchmark": ["--size", "50"],
}


@pytest.mark.parametrize(
    ("module", "first", "last"),
    [
        ("demo_poisson_spikes", "Total spikes: ", "Total spikes: "),
        ("demo_sc_dense_layer", "Spike matrix shape: ", "Average firing rate (Hz): "),
        ("demo_sc_pipeline", "Total spikes: ", "ISI bin edges (ms): "),
        ("demo_pattern_pca", "Figure written to ", "Figure written to "),
        ("advanced_demo", "", "Bits per stream: "),
        ("agent_synergy_demo", "Step 0: linear ", "Step 4: linear "),
        ("exascale_demo", "[1] Rank 0 of ", "[4] The agent is active on: "),
        ("mega_advancements_demo", "[1] Reservoir state: ", "[6] Memory: "),
        ("learning_demo", "Pattern A: mean weights ", "Figure written to "),
        ("system_level_demo", "[1] Packed 1024 bits ", "[5] Drawn in "),
        ("spatial_generative_demo", "[1] Distance to the goal: ", "[4] Goals of the agents: "),
        ("whitepaper_benchmark", "Layer: 50 inputs, 50 neurons, ", "Not measured: "),
        ("demo_swarm_control", "12 vectors of 608 weights", "In the same arenas: "),
        ("demo_sleep_optimization", "  Time  Simulated  Detected", "Quality score "),
        ("bitstream_drive", "Input scalar x_input = 0.06", "Total spikes: "),
        ("demonstration_convergence", "[1] Layers: l1_coherence 0.9001, ", "[3] Shift register: "),
        ("demo_tcbo_consciousness", "Gate open above p_h1 = 0.72", "  p_h1 0.2"),
        ("demo_adaptive_audio", "Target of the profile: 10.0 Hz", "New target of the profile: "),
        ("deep_research_demo", "[1] Transformer block: ", "[6] Graph layer, "),
        ("quantum_neuromorphic_demo", "[1] Ising chain: ", "[6] Digit classifier: "),
        ("l7_symbolic_coupling", "Indices of the symbolic layer:", "Firing rate (Hz): "),
    ],
)
def test_the_program_prints_its_results(module: str, first: str, last: str, tmp_path: Path) -> None:
    """Start the module the way its reader does, in a folder of its own."""
    options = OPTIONS.get(module, [])
    done = subprocess.run(
        [sys.executable, "-m", f"sc_neurocore.experiments.{module}", *options],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60.0),
    )
    lines = done.stdout.splitlines()
    assert lines[0].startswith(first)
    assert lines[-1].startswith(last)
    written = options[1:] if options[:1] == ["--output"] else []
    assert [path.name for path in tmp_path.iterdir()] == written
