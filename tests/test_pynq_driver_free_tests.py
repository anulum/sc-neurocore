# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Module-level tests from former test_pynq_driver.py

"""Module-level tests from former test_pynq_driver.py."""

from __future__ import annotations

import os
import subprocess
import sys
import types

import numpy as np
import pytest

from sc_neurocore.drivers.sc_neurocore_driver import (
    RealityHardwareError,
    SC_NeuroCore_Driver,
    connect,
)
from tools.host_limits import time_limit


def test_driver_emulation_mode() -> None:
    """Verify driver works in emulation mode."""
    driver = SC_NeuroCore_Driver(mode="EMULATION")

    assert driver.mode == "EMULATION"
    assert driver.overlay is None

    print("Driver emulation mode verified.")


def test_driver_write_layer_params() -> None:
    """Verify driver can write layer parameters in emulation mode."""
    driver = SC_NeuroCore_Driver(mode="EMULATION")

    # Should not raise in emulation mode
    driver.write_layer_params(layer_id=1, params={"gain": 0.5, "threshold": 1.0})
    driver.write_layer_params(layer_id=2, params={"gain": 2.0})

    print("Driver write_layer_params verified.")


def test_driver_write_layer_params_hardware_q16_16_encoding() -> None:
    """HARDWARE mode writes gain/threshold as Q16.16 AXI-Lite registers."""

    class FakeLayerIP:
        def __init__(self) -> None:
            self.writes: list[tuple[int, int]] = []

        def write(self, offset: int, value: int) -> None:
            self.writes.append((offset, value))

    class FakeOverlay:
        def __init__(self) -> None:
            self.scpn_layer_3_0 = FakeLayerIP()

    driver = SC_NeuroCore_Driver(mode="EMULATION")
    driver.mode = "HARDWARE"
    overlay = FakeOverlay()
    vars(driver)["overlay"] = overlay

    driver.write_layer_params(layer_id=3, params={"gain": 0.5, "threshold": 1.25})

    assert overlay.scpn_layer_3_0.writes == [
        (0x10, 32768),
        (0x14, 81920),
    ]


def test_driver_write_layer_params_hardware_rejects_missing_layer() -> None:
    """HARDWARE mode fails closed when the target layer IP is absent."""
    driver = SC_NeuroCore_Driver(mode="EMULATION")
    driver.mode = "HARDWARE"
    vars(driver)["overlay"] = object()

    with pytest.raises(ValueError, match="Layer 9 not found in hardware"):
        driver.write_layer_params(layer_id=9, params={"gain": 1.0})


def test_driver_run_step() -> None:
    """Verify run_step returns output in emulation mode."""
    driver = SC_NeuroCore_Driver(mode="EMULATION")

    input_vector = np.random.rand(16)
    output = driver.run_step(input_vector)

    assert isinstance(output, np.ndarray)
    assert output.shape == (16,)
    assert np.all(np.isfinite(output))

    print("Driver run_step verified.")


def test_driver_hardware_mode_fails_without_fpga() -> None:
    """Verify hardware mode fails gracefully without FPGA."""
    with pytest.raises(RealityHardwareError):
        driver = SC_NeuroCore_Driver(mode="HARDWARE")


def test_module_entry_point_runs_the_strict_reality_check() -> None:
    """``python -m sc_neurocore.drivers.sc_neurocore_driver`` names the missing library on this host."""
    run = subprocess.run(
        [sys.executable, "-m", "sc_neurocore.drivers.sc_neurocore_driver"],
        capture_output=True,
        text=True,
        timeout=time_limit(120),
        check=False,
    )
    assert run.returncode == 0, run.stderr
    first, reason = run.stdout.splitlines()
    assert first == "No connection to the hardware."
    assert reason.startswith("Error: CRITICAL: PYNQ library missing. ")
    assert "ERROR:__main__:PYNQ library not found.\n" in run.stderr


def test_a_ready_driver_is_returned_and_announced(capsys: pytest.CaptureFixture[str]) -> None:
    """The emulation needs no board; without one the hardware mode gives nothing to work with."""
    driver = connect("EMULATION")
    assert isinstance(driver, SC_NeuroCore_Driver)
    assert driver.mode == "EMULATION"
    assert capsys.readouterr().out == "Driver ready in EMULATION mode.\n"
    assert connect() is None
    assert capsys.readouterr().out.startswith("No connection to the hardware.\nError: CRITICAL: ")


def test_driver_hardware_mode_uses_install_fallback_bitstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HARDWARE mode resolves the installed overlay path when local bitstream is absent."""
    loaded_paths: list[str] = []

    class FakeOverlay:
        def __init__(self, path: str) -> None:
            loaded_paths.append(path)
            self.scpn_layer_1_0 = object()

    fake_pynq = types.ModuleType("pynq")
    vars(fake_pynq)["Overlay"] = FakeOverlay
    vars(fake_pynq)["allocate"] = object()
    monkeypatch.setitem(sys.modules, "pynq", fake_pynq)

    fallback = "/usr/local/lib/pynq/overlays/sc_neurocore/installed.bit"
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda path: path == fallback,
    )

    driver = SC_NeuroCore_Driver(bitstream_path="installed.bit", mode="HARDWARE")

    assert driver.bitstream_path == fallback
    assert loaded_paths == [fallback]


def test_driver_hardware_mode_rejects_overlay_without_expected_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loaded overlays must expose the expected SCPN layer IP."""

    class FakeOverlay:
        def __init__(self, path: str) -> None:
            self.path = path

    fake_pynq = types.ModuleType("pynq")
    vars(fake_pynq)["Overlay"] = FakeOverlay
    vars(fake_pynq)["allocate"] = object()
    monkeypatch.setitem(sys.modules, "pynq", fake_pynq)
    monkeypatch.setattr(os.path, "exists", lambda _path: True)

    with pytest.raises(RealityHardwareError, match="does not contain SCPN Layer 1 IP"):
        SC_NeuroCore_Driver(bitstream_path="wrong.bit", mode="HARDWARE")


def test_driver_hardware_mode_wraps_overlay_runtime_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Overlay loader runtime failures are reported as RealityHardwareError."""

    class FailingOverlay:
        def __init__(self, path: str) -> None:
            raise RuntimeError(f"cannot load {path}")

    fake_pynq = types.ModuleType("pynq")
    vars(fake_pynq)["Overlay"] = FailingOverlay
    vars(fake_pynq)["allocate"] = object()
    monkeypatch.setitem(sys.modules, "pynq", fake_pynq)
    monkeypatch.setattr(os.path, "exists", lambda _path: True)

    with pytest.raises(RealityHardwareError, match="cannot load broken.bit"):
        SC_NeuroCore_Driver(bitstream_path="broken.bit", mode="HARDWARE")


def test_driver_hardware_mode_wraps_missing_bitstream(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bitstream absent both locally and in the install path fails closed."""
    fake_pynq = types.ModuleType("pynq")
    vars(fake_pynq)["Overlay"] = object
    vars(fake_pynq)["allocate"] = object
    monkeypatch.setitem(sys.modules, "pynq", fake_pynq)
    # Neither the local nor the /usr/local install path exists.
    monkeypatch.setattr(os.path, "exists", lambda _path: False)

    with pytest.raises(RealityHardwareError, match="Hardware initialization failed"):
        SC_NeuroCore_Driver(bitstream_path="missing.bit", mode="HARDWARE")


def test_driver_invalid_mode() -> None:
    """Verify invalid mode raises error."""
    with pytest.raises(ValueError):
        driver = SC_NeuroCore_Driver(mode="INVALID")
