# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — test_scnir_hdl_parameters.py

"""SC-NIR source parameters must describe the exact emitted stochastic source."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.ir import build_scnir_source_bundle
from sc_neurocore.ir.scnir_schema import SCNIRSource
from tests.test_scnir_hdl_source_bundle import _document, _stream
from tests.test_hdl_gen.test_sobol_dimensions_cosim import simulate_values


@pytest.mark.parametrize("seed", [0, 65536, 131072])
def test_zero_low_seed_fails_closed(seed: int) -> None:
    """SC-NIR refuses a seed that would be silently replaced by the emitter."""
    with pytest.raises(ValueError, match="non-zero"):
        build_scnir_source_bundle(_document(SCNIRSource(kind="lfsr", seed=seed)))


@pytest.mark.parametrize(
    "polynomial,tap_mask",
    [
        ("x^16 + x^15 + 1", 0xB400),
        ("x^16 + x^14 + x^13 + x^11 + 1", 0xD008),
        ("x^16 + x^12 + x^3 + 1", None),
    ],
)
def test_polynomial_mismatch_fails_closed(polynomial: str, tap_mask: int | None) -> None:
    """A manifest cannot claim polynomial coefficients absent from the RTL."""
    with pytest.raises(ValueError, match="polynomial"):
        build_scnir_source_bundle(
            _document(
                SCNIRSource(kind="lfsr", seed=17, lfsr_polynomial=polynomial, tap_mask=tap_mask)
            )
        )


@pytest.mark.parametrize("dimension", [None, 1, 2, 16])
def test_sobol_manifest_records_effective_dimension(dimension: int | None) -> None:
    """An omitted coordinate is explicitly recorded as dimension one."""
    bundle = build_scnir_source_bundle(
        _document(SCNIRSource(kind="sobol", seed=0, sobol_dimension=dimension))
    )
    assert bundle.manifest[0].sobol_dimension == (1 if dimension is None else dimension)


@pytest.mark.parametrize(
    "tap_mask,polynomial",
    [(None, None), (0xD008, "x^16 + x^15 + x^13 + x^4 + 1"), (0xB400, "x^16+x^14+x^13+x^11+1")],
)
def test_lfsr_manifest_and_rtl_agree(
    tap_mask: int | None, polynomial: str | None, tmp_path: Path
) -> None:
    """Effective defaults, non-default taps and seed masks are truthful in manifests."""
    source = SCNIRSource(kind="lfsr", seed=0x10011, tap_mask=tap_mask, lfsr_polynomial=polynomial)
    bundle = build_scnir_source_bundle(_document(source))
    entry = bundle.manifest[0]
    assert entry.seed == 17
    assert entry.tap_mask == (0xB400 if tap_mask is None else tap_mask)
    assert entry.lfsr_polynomial is not None
    values = simulate_values(
        bundle.modules[entry.module_name], entry.module_name, "state", tmp_path, "-g2001", 32
    )
    mask = entry.tap_mask
    state = entry.seed
    expected = []
    for _ in range(32):
        feedback = (
            sum(
                (state >> (16 - degree)) & 1
                for degree in range(1, 17)
                if mask & (1 << (degree - 1))
            )
            % 2
        )
        state = (state >> 1) | (feedback << 15)
        expected.append(state)
    assert values == expected


def test_manifest_preserves_delays_transforms_and_learning() -> None:
    """Source fidelity does not discard unrelated stream metadata or identifiers."""
    from sc_neurocore.ir.scnir_schema import SCNIRDocument, SCNIRStreamTransform

    from sc_neurocore.learning.online_o1 import OnlineO1Config

    annotation = OnlineO1Config().to_scnir_annotation(rule_id="source-weights")
    stream = replace(
        _stream("stream.foo:-bar", SCNIRSource(kind="sobol", seed=0)),
        signal_kind="weight",
        delay_steps=[1, 2],
        transforms=[
            SCNIRStreamTransform(
                kind="threshold", position="source", comparison="greater_than", values=[0.2]
            )
        ],
        online_learning=annotation,
    )
    bundle = build_scnir_source_bundle(SCNIRDocument(producer="parameters-test", streams=[stream]))
    row = bundle.manifest_dicts()[0]
    assert row["delay_steps"] == [1, 2]
    assert row["transforms"]
    assert row["online_learning"] == annotation
