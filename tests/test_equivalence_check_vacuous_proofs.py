# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that an equivalence proof compares its modules

"""Prove two modules that differ in every clock and expect no proof of theirs."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.compiler.equivalence_check import EquivalenceResult, prove_equivalence
from sc_neurocore.compiler.equivalence_miter import (
    build_equivalence_miter,
    parse_module_interface,
)
from tests.equivalence_check_support import _needs_formal

_PORTS = "(input clk, input rst_n, input x, output reg y); always @(posedge clk)"
_KEEPS = f"module keeps{_PORTS} y <= x; endmodule"
_INVERTS = f"module inverts{_PORTS} y <= ~x; endmodule"
_INTERFACE = parse_module_interface(_KEEPS, "keeps")


def _prove(
    directory: Path, reset_cycles: int, depth: int, *, unbounded: bool = False
) -> EquivalenceResult:
    """Ask whether a register equals the register of the inverted input."""
    return prove_equivalence(
        _INVERTS,
        _KEEPS,
        _INTERFACE,
        dut_top="inverts",
        ref_top="keeps",
        depth=depth,
        mode="prove" if unbounded else "bmc",
        reset_cycles=reset_cycles,
        workdir=directory,
    )


@_needs_formal
@pytest.mark.parametrize("reset_cycles", [1, 2, 5, 255])
def test_the_least_depth_finds_a_difference(tmp_path: Path, reset_cycles: int) -> None:
    """The first comparison lies inside the shortest check that is allowed."""
    result = _prove(tmp_path, reset_cycles, reset_cycles + 2)
    assert (result.verdict, result.proven) == ("FAIL", False)


@_needs_formal
@pytest.mark.parametrize("reset_cycles", [1, 2, 5])
def test_a_check_that_ends_before_the_first_comparison_is_refused(
    tmp_path: Path, reset_cycles: int
) -> None:
    """Such a check used to pass whatever the modules did."""
    least = reset_cycles + 2
    with pytest.raises(ValueError, match=f"clocks need a depth of at least {least}"):
        _prove(tmp_path, reset_cycles, least - 1)
    assert list(tmp_path.iterdir()) == []


@_needs_formal
def test_an_unbounded_proof_needs_no_least_depth(tmp_path: Path) -> None:
    """Its induction step starts behind the reset, so a short one proves nothing false."""
    assert not _prove(tmp_path, 5, 1, unbounded=True).proven


@pytest.mark.parametrize("reset_cycles", [256, 300])
def test_a_reset_that_never_ends_is_refused(reset_cycles: int) -> None:
    """The counter stops at 255, and nothing was compared behind it."""
    with pytest.raises(ValueError, match=f"a reset of {reset_cycles} clocks would never end"):
        build_equivalence_miter("inverts", "keeps", _INTERFACE, reset_cycles=reset_cycles)
