# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Standalone Rust/Python resonate-and-fire parity

"""Execute the separately compilable Rust safety mirror on configured drive."""

from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.resonate_and_fire import simulate_python
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_PARAMETERS = (0.13, -0.27, -0.8, 7.5, 0.9, 0.006)


def _drive(steps: int) -> npt.NDArray[np.float64]:
    index = np.arange(steps, dtype=np.float64)
    return 4.5 + 1.4 * np.sin(index * 0.037) + 0.3 * np.cos(index * 0.011)


def test_standalone_rust_configured_trace_matches_python(tmp_path: Path) -> None:
    """Compare all states and sampled events with identical float64 inputs."""
    source = _ROOT / "src/sc_neurocore/accel/rust/safety/resonate_and_fire.rs"
    drive = _drive(128)
    literals = ",\n        ".join(f"{float(value):.17e}_f64" for value in drive)
    program = tmp_path / "configured_trace.rs"
    binary = tmp_path / "configured_trace"
    program.write_text(
        f'''include!(r#"{source}"#);

fn main() {{
    let drive = [
        {literals}
    ];
    let mut state = ResonateAndFireNeuron {{
        x: 0.13,
        y: -0.27,
        b: -0.8,
        omega: 7.5,
        threshold: 0.9,
        dt: 0.006,
    }};
    for current in drive {{
        let spike = state.step(current).expect("valid configured step");
        println!("{{:.17e}} {{:.17e}} {{}}", state.x, state.y, spike);
    }}
}}
''',
        encoding="utf-8",
    )
    subprocess.run(
        ["rustc", "--edition", "2021", "-O", str(program), "-o", str(binary)],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
    )
    completed = subprocess.run(
        [str(binary)],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(600),
    )
    actual = np.asarray(
        [[float(token) for token in line.split()] for line in completed.stdout.splitlines()],
        dtype=np.float64,
    )
    expected = simulate_python(*_PARAMETERS, drive)
    reference = np.column_stack((expected["x"], expected["y"], expected["spikes"]))
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=2.0e-15)
