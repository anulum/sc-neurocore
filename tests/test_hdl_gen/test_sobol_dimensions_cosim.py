# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — test_sobol_dimensions_cosim.py

"""Icarus witnesses for Sobol coordinates, rollover and stochastic multiplication."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest
from scipy.stats import qmc

from sc_neurocore.hdl_gen import Sobol16Emitter
from tests.test_scnir_hdl_source_bundle import _document
from sc_neurocore.ir import build_scnir_source_bundle
from sc_neurocore.ir.scnir_schema import SCNIRSource
from tools.host_limits import time_limit


def simulate_values(
    verilog: str,
    module: str,
    field: str,
    path: Path,
    standard: str,
    count: int,
    threshold: int = 23456,
) -> list[int]:
    """Compile real emitted RTL and collect reset-first samples in Icarus."""
    source = path / "source.v"
    bench = path / "bench.v"
    executable = path / "sim"
    source.write_text(verilog)
    bench.write_text(f"""module tb;
reg clk=0; reg rst_n=1; wire [15:0] sample; wire bit_out;
{module} dut(.clk(clk), .rst_n(rst_n), .threshold(16'd{threshold}), .bit_out(bit_out), .{field}(sample));
integer i;
initial begin
#1; rst_n=0; #1; rst_n=1; #1;
for(i=0;i<{count};i=i+1) begin
$display("sample %d %d", sample, bit_out); #1; clk=1; #1; clk=0;
end
$finish;
end
endmodule
""")
    subprocess.run(
        ["iverilog", standard, "-s", "tb", "-o", str(executable), str(source), str(bench)],
        check=True,
        capture_output=True,
        timeout=time_limit(30),
    )
    output = subprocess.run(
        ["vvp", str(executable)], check=True, capture_output=True, text=True, timeout=time_limit(30)
    )
    rows = [line.split()[1:] for line in output.stdout.splitlines() if line.startswith("sample ")]
    assert len(rows) == count
    values = [int(row[0]) for row in rows]
    assert [int(row[1]) for row in rows] == [int(value < threshold) for value in values]
    return values


@pytest.mark.parametrize("standard", ["-g2001", "-g2012"])
@pytest.mark.parametrize("dimension", range(1, 17))
def test_bundle_dimension_drives_real_rtl(dimension: int, standard: str, tmp_path: Path) -> None:
    """SC-NIR metadata controls every emitted sample, including index rollover."""
    bundle = build_scnir_source_bundle(
        _document(SCNIRSource(kind="sobol", seed=123, sobol_dimension=dimension))
    )
    entry = bundle.manifest[0]
    values = simulate_values(
        bundle.modules[entry.module_name], entry.module_name, "value", tmp_path, standard, 65540
    )
    oracle = qmc.Sobol(d=16, scramble=False, bits=16).random_base2(16)
    expected = (
        (oracle[:, dimension - 1] * 65536).astype(np.uint16) ^ np.uint16(0x8000 ^ 123)
    ).tolist()
    expected += [expected[-1], expected[-1] ^ 0x8000]
    second = int(oracle[3, dimension - 1] * 65536)
    expected += [expected[-1] ^ second, expected[-1] ^ second ^ 0x8000]
    np.testing.assert_array_equal(values, expected)
    assert entry.sobol_dimension == dimension


@pytest.mark.parametrize("standard", ["-g2001", "-g2012"])
def test_distinct_rtl_coordinates_multiply_probabilities(standard: str, tmp_path: Path) -> None:
    """Distinct coordinate threshold streams have low SCC and the correct AND mean."""
    streams = []
    thresholds = (23456, 43210, 32123)
    for dimension in (1, 2, 3):
        folder = tmp_path / str(dimension)
        folder.mkdir()
        bundle = build_scnir_source_bundle(
            _document(SCNIRSource(kind="sobol", seed=0, sobol_dimension=dimension))
        )
        entry = bundle.manifest[0]
        streams.append(
            np.array(
                simulate_values(
                    bundle.modules[entry.module_name],
                    entry.module_name,
                    "value",
                    folder,
                    standard,
                    65536,
                    thresholds[dimension - 1],
                )
            )
        )
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a = streams[i] < thresholds[i]
        b = streams[j] < thresholds[j]
        pa, pb = float(a.mean()), float(b.mean())
        covariance = float(np.mean(a & b)) - pa * pb
        upper = min(pa, pb) - pa * pb
        lower = pa * pb - max(pa + pb - 1, 0)
        scc = covariance / (upper if covariance >= 0 else lower)
        assert abs(scc) < 0.001
        assert (
            abs(float(np.mean(a & b)) - (thresholds[i] / 65536) * (thresholds[j] / 65536)) < 0.0001
        )


@pytest.mark.parametrize("dimension", [True, False, 0, -1, 17, 2.0, "2", None])
def test_emitter_dimension_validation(dimension: Any) -> None:
    """The direct emitter rejects unsupported coordinates before emitting RTL."""
    with pytest.raises(ValueError, match="dimension"):
        Sobol16Emitter(dimension=dimension)


def test_default_emitter_retains_one_dimension() -> None:
    """The existing direct constructor retains dimension one and seed masking."""
    assert (
        Sobol16Emitter(seed=0x10042).generate() == Sobol16Emitter(seed=0x42, dimension=1).generate()
    )
