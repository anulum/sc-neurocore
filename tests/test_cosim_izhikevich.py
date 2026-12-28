# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Izhikevich co-simulation contracts

"""Izhikevich Q16.16 parity contracts."""

from __future__ import annotations

import pytest

from tests.cosim_support import (
    HAS_IVERILOG,
    _python_spike_count,
    _verilog_spike_count_q1616,
)

_N_STEPS = 200


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog not available")
class TestQ1616Precision:
    """Spike counts for constant drives at Q16.16."""

    @pytest.mark.parametrize(
        ("current", "count"), [(0.0, 0), (1.0, 0), (5.0, 3), (10.0, 5), (20.0, 10), (50.0, 25)]
    )
    def test_izhikevich_q1616_candidate_reset_parity(self, current: float, count: int) -> None:
        """Match the count without assuming the crossings occur at identical times."""
        python_spikes = _python_spike_count("izhikevich", _N_STEPS, current)
        verilog_spikes = _verilog_spike_count_q1616("izhikevich", _N_STEPS, current)
        assert python_spikes == verilog_spikes == count
