# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exact source steps for Spike Log recordings

"""Exercise interval identity across the conversion and replay APIs."""

import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import pytest

from examples.spike_log_recording import convert, verify_report
from tests.test_spike_log_recording import delivery


@pytest.mark.parametrize(
    "requested",
    [(False, 8), (True, 8), (0, True), (0.0, 8), (0, 8.0), (0, np.int64(8))],
)
def test_exact_interval_on_both_routes(tmp_path: Path, requested: tuple[Any, Any]) -> None:
    """Never publish ambiguous bounds, even if they compare equal to saved steps."""
    plan = delivery(
        tmp_path,
        events=((86, 9), (89, 2), (107, 4)),
        plan_changes={"window": {"start_step": "0", "stop_step": "8"}},
    )
    packet = tmp_path / "recording.sc-codec"
    saved = tmp_path / "report.json"
    payload = tmp_path / "events.bin"
    with pytest.raises(ValueError, match="unsigned integer"):
        convert(tmp_path, plan, packet, steps=requested)
    assert not packet.exists()

    valid = int(requested[0]), int(requested[1])
    report = convert(tmp_path, plan, packet, steps=valid)
    saved.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="unsigned integer"):
        verify_report(tmp_path, plan, packet, saved, steps=requested, logical_payload=payload)
    assert not payload.exists()

    verify_report(tmp_path, plan, packet, saved, steps=valid, logical_payload=payload)
    expected = [(0, 86, 9), (1, 89, 2), (7, 107, 4)]
    assert list(struct.iter_unpack("<qQ", payload.read_bytes())) == [
        (tick, unit) for step, tick, unit in expected if valid[0] <= step < valid[1]
    ]
