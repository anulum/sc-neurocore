# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed paired stream annotations

"""Check the public receiver signature without source-tree imports."""

import os
from pathlib import Path
import subprocess
import sys
import zipfile

from tests.test_studio_distribution import (
    build_distribution,
    distribution_source as distribution_source,
    installation_environment,
)
from tools.host_limits import time_limit


def test_paired_receiver_wheel_types(distribution_source: Path, tmp_path: Path) -> None:
    """Require a typed result and reject a consumer that omits the AER stream."""
    build = build_distribution(distribution_source, "build_wheel", tmp_path)
    assert build.returncode == 0, build.stdout + build.stderr
    installed = tmp_path / "installed"
    (wheel_path,) = tmp_path.glob("*.whl")
    with zipfile.ZipFile(wheel_path) as wheel:
        assert {"scpn_neurocore/py.typed", "scpn_neurocore/__init__.pyi"} <= set(wheel.namelist())
        wheel.extractall(installed)
    python = installation_environment(installed, tmp_path / "environment")
    environment = {
        k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MYPYPATH", "MYPY_CACHE_DIR")
    }
    stubs = subprocess.run(
        [str(python), "-I", "-m", "mypy.stubtest", "scpn_neurocore"],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=time_limit(600),
    )
    assert stubs.returncode == 0, stubs.stdout + stubs.stderr
    example = tmp_path / "scpn_aer_observation.py"
    source = Path(__file__).resolve().parents[1] / "examples" / example.name
    example.write_bytes(source.read_bytes())
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        """from scpn_neurocore import decode_datastream_payload
from typing import Any, assert_type
import numpy as np
from numpy.typing import NDArray
from sc_neurocore.spike_codec.waveform_codec import WaveformDecodeResult

def read(payload: dict[str, Any], waveform: bytes, aer: bytes) -> None:
    decoded, raster = decode_datastream_payload(payload, encoded_streams=(waveform, aer))
    assert_type(decoded, WaveformDecodeResult)
    assert_type(raster, NDArray[np.int8])
    if decoded.waveform is not None:
        print(decoded.waveform.shape, raster.shape)
    decode_datastream_payload(payload, encoded_streams=(waveform,))
    wrong: bytes = raster
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--strict",
            "--config-file",
            os.devnull,
            "--python-executable",
            str(python),
            str(example),
            str(consumer),
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=time_limit(600),
    )
    assert result.returncode == 1, result.stdout + result.stderr
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2 and all("consumer.py:" in line for line in errors), result.stdout
    assert 'Argument "encoded_streams"' in errors[0] and "[arg-type]" in errors[0], errors
    assert "ndarray" in errors[1] and "[assignment]" in errors[1], errors
