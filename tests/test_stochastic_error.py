# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic error and bias tests

"""Exercise the error budget on actual and deliberately biased encoder RTL."""

from __future__ import annotations

import json

from math import nan
from pathlib import Path

import pytest

from sc_neurocore.safety_cert.stochastic_error import measure_stochastic_product, seed_mean_interval
from tests.engine_requirement import require_engine
from tools.host_limits import time_limit

_GRAPH = """sc.graph @biased_product {
  %0 = sc.input "left_in" : rate
  %1 = sc.input "right_in" : rate
  %2 = sc.encode %0, length=2048, seed=0xBEEF : bitstream<2048>
  %3 = sc.encode %1, length=2048, seed=0xACE1 : bitstream<2048>
  %4 = sc.and %2, %3 : bitstream
  sc.output "left_bits" %2
  sc.output "right_bits" %3
  sc.output "product_bits" %4
}
"""


def test_aligned_rtl_observations_expose_planted_encoder_bias(tmp_path: Path) -> None:
    """Halving the left threshold is detected in its own budget on real Icarus output."""
    require_engine()
    from sc_neurocore_engine import parse_ir

    from sc_neurocore.compiler.proof_transforms import RtlArtifact
    from sc_neurocore.hdl.resources import baseline_primitive_text
    from sc_neurocore.safety_cert.graph_cosim import prepare_graph_simulation
    from sc_neurocore.safety_cert.stochastic_trace import Cycle, capture_stochastic_trace
    from tests.test_evidence_packet import require_simulator

    require_simulator()
    artifact = RtlArtifact.emit(parse_ir(_GRAPH))
    reference, _ = prepare_graph_simulation(artifact)
    original = baseline_primitive_text("sc_bitstream_encoder.v")
    fault = original.replace("module sc_bitstream_encoder", "module biased_encoder", 1).replace(
        "rnd_value < x_value", "rnd_value < (x_value >> 1)", 1
    )
    assert "biased_encoder" in fault and "x_value >> 1" in fault
    mutated = artifact.verilog.replace("sc_bitstream_encoder", "biased_encoder", 1)
    assert mutated != artifact.verilog
    # Keep the independent reference tied to the clean compiler artifact.
    rows = (Cycle(0, (128, 128)),) * 2 + (Cycle(1, (128, 128)),) * 2048
    clean = capture_stochastic_trace(
        artifact.name,
        reference,
        artifact.verilog,
        rows,
        activity_path=tmp_path / "clean.vcd",
        timeout_seconds=time_limit(30),
    )
    planted = capture_stochastic_trace(
        artifact.name,
        reference,
        mutated + fault,
        rows,
        activity_path=tmp_path / "planted.vcd",
        timeout_seconds=time_limit(30),
    )
    assert clean.first_difference is None
    captures = tmp_path / "recorded"
    record = clean.write_members(captures)
    assert "replay" not in record
    assert json.loads((captures / "rtl_trace.json").read_bytes()) == [
        list(row) for row in clean.rtl
    ]
    assert planted.first_difference is not None
    good = measure_stochastic_product(
        *tuple(zip(*clean.rtl[2:], strict=True)), left_probability=0.5, right_probability=0.5
    )
    bad = measure_stochastic_product(
        *tuple(zip(*planted.rtl[2:], strict=True)), left_probability=0.5, right_probability=0.5
    )
    assert abs(good.left_bias) < 0.1
    assert bad.left_bias < -0.15
    assert bad.right_bias == good.right_bias
    assert bad.logic_error == 0
    assert bad.signed_error == pytest.approx(bad.marginal_error + bad.correlation_error)


@pytest.mark.parametrize("values", [(), (0.5,), (0.5, nan), (0.5, 2.0)])
def test_seed_interval_refuses_invalid_observations(values: tuple[float, ...]) -> None:
    """Refuse empirical confidence limits outside the sampling contract."""
    with pytest.raises(ValueError, match="invalid seed observations"):
        seed_mean_interval(values, low=0, high=1, confidence=0.95)


def test_seed_interval_reports_mean_and_clipped_uncertainty() -> None:
    """Intervals shrink with added seed draws and remain within probability units."""
    small = seed_mean_interval([0.1] * 4, low=0, high=1, confidence=0.95)
    large = seed_mean_interval([0.1] * 1024, low=0, high=1, confidence=0.95)
    assert large["mean"] == pytest.approx(0.1)
    assert small["lower"] == 0 and 0 < large["lower"] < large["mean"]
    assert large["mean"] < large["upper"] < small["upper"]


@pytest.mark.parametrize(
    ("left", "right", "out", "probability", "message"),
    [
        ((), (), (), 0.5, "nonzero length"),
        ((0,), (0, 1), (0,), 0.5, "nonzero length"),
        ((0,), (0,), (0, 1), 0.5, "nonzero length"),
        ((0,), (0,), (0,), float("inf"), "probabilities"),
        ((0,), (0,), (2,), 0.5, "binary"),
    ],
)
def test_error_budget_rejects_unusable_windows(
    left: tuple[int, ...],
    right: tuple[int, ...],
    out: tuple[int, ...],
    probability: float,
    message: str,
) -> None:
    """Do not turn unaligned or nonbinary inputs into an apparent measurement."""
    with pytest.raises(ValueError, match=message):
        measure_stochastic_product(
            left, right, out, left_probability=0.5, right_probability=probability
        )
