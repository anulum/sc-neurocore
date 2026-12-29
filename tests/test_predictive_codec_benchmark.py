# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Predictive codec first-call benchmark evidence

"""Test predictive first-call telemetry through the actual benchmark CLI."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from tools.host_limits import time_limit

_BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks/bench_predictive_codec.py"
_LAUNCHER = """
import json
import subprocess
import sys

memory = bytearray(96 * 1024 * 1024)
for offset in range(0, len(memory), 4096):
    memory[offset] = 1
launcher_peak = None
if sys.platform == "linux":
    import resource
    launcher_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
result = subprocess.check_output(
    [sys.executable, sys.argv[1], "first-call", sys.argv[2], "python", "ema", "1"],
    text=True,
    timeout=float(sys.argv[3]),
)
print(json.dumps({"launcher_peak": launcher_peak, "codec": json.loads(result)}))
"""


def test_first_call_measures_the_executed_interpreters_peak(tmp_path: Path) -> None:
    """Keep the Linux cold RSS measurement independent of its memory-heavy launcher."""
    raster = np.zeros((64, 16), dtype=np.uint8)
    raster[::7, ::3] = 1
    source = tmp_path / "sparse-raster.npy"
    np.save(source, raster, allow_pickle=False)
    environment = os.environ.copy()
    environment.update(
        dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"), "1")
    )
    completed = subprocess.run(
        [sys.executable, "-c", _LAUNCHER, str(_BENCHMARK), str(source), str(time_limit(600))],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        env=environment,
    )
    result = json.loads(completed.stdout)
    report = result["codec"]
    assert report["raster_sha256"] == hashlib.sha256(raster.tobytes()).hexdigest()
    assert report["roundtrip_ns"] == report["encode_ns"] + report["decode_ns"] > 0
    measured = report["peak_rss_bytes"]
    if sys.platform == "linux":
        assert 0 < measured < result["launcher_peak"] - 16 * 1024 * 1024
    else:
        assert measured is None or measured > 0
