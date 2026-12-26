# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — TCBO demonstration

"""Run the five scenarios of the TCBO demonstration engine and print what the gate does.

The gate compares the phase locking of sixteen simulated layers with a threshold. The names
of the scenarios are labels of parameter sets; no EEG is measured, and the demonstration
does not detect the consciousness of anybody.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sc_neurocore.experiments.tcbo_demo_engine import SCENARIOS, ScenarioName, TCBODemoEngine


@dataclass(frozen=True)
class ScenarioOutcome:
    """Course of one scenario.

    Attributes
    ----------
    first : float
        ``p_h1`` at the first step.
    last : float
        ``p_h1`` at the last step.
    open_share : float
        Share of the steps with an open gate.
    kappa : float
        Coupling factor at the end, before any decay.
    """

    first: float
    last: float
    open_share: float
    kappa: float


def run_demo(seed: int = 42, dt: float = 0.002) -> dict[ScenarioName, ScenarioOutcome]:
    """Run all scenarios and print their course.

    Parameters
    ----------
    seed : int, default=42
        Seed of the first phases and of the noise.
    dt : float, default=0.002
        Time step in seconds.

    Returns
    -------
    dict[ScenarioName, ScenarioOutcome]
        Outcome of each scenario.
    """
    engine = TCBODemoEngine(dt=dt, seed=seed)
    print(f"Gate open above p_h1 = {engine.TAU_H1}")
    outcomes = {}
    for name in ScenarioName:
        course = engine.run_scenario(name.value, subsample=1)
        outcome = ScenarioOutcome(
            first=course[0].p_h1,
            last=course[-1].p_h1,
            open_share=float(np.mean([snapshot.gate_open for snapshot in course])),
            kappa=course[-1].kappa,
        )
        outcomes[name] = outcome
        print(f"{name.value}: {SCENARIOS[name].description}")
        print(
            f"  p_h1 {outcome.first:.3f} -> {outcome.last:.3f}, open {outcome.open_share:.0%} "
            f"of {SCENARIOS[name].duration_s:.0f} s, coupling factor {outcome.kappa:.2f}"
        )
    return outcomes


if __name__ == "__main__":
    run_demo()
