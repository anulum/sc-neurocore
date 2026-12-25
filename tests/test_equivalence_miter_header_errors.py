# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHeaderErrors from former test_equivalence_miter.py

"""Focused suite: TestHeaderErrors from former test_equivalence_miter.py."""

from __future__ import annotations

import pytest
from sc_neurocore.compiler.equivalence_miter import (
    parse_module_interface,
)


class TestHeaderErrors:
    """Defensive parsing paths in the module-header locator."""

    def test_malformed_parameter_block(self) -> None:
        """An unfinished parameter block is refused."""
        with pytest.raises(ValueError, match="malformed parameter block"):
            parse_module_interface("module m #", "m")

    def test_unterminated_parameter_block(self) -> None:
        """A parameter block that never closes has no port list behind it."""
        with pytest.raises(ValueError, match="unterminated port list"):
            parse_module_interface("module m #(parameter W = 8", "m")

    @pytest.mark.parametrize("bound", ["$clog2(8)", "W ? 3 : 7", "log2(8)"])
    def test_a_width_that_cannot_be_read_is_refused(self, bound: str) -> None:
        """A function or a choice in a range is no width, not a wrong one."""
        source = f"module m(input wire [{bound}:0] a, output wire b); endmodule"
        with pytest.raises(ValueError, match="width expression"):
            parse_module_interface(source, "m", params={"W": 1})

    def test_no_port_list_at_all(self) -> None:
        """A module header without a port list is refused."""
        with pytest.raises(ValueError, match="port list .* not found"):
            parse_module_interface("module m; endmodule", "m")

    def test_unterminated_port_list(self) -> None:
        """A port list without its closing parenthesis is refused."""
        with pytest.raises(ValueError, match="unterminated port list"):
            parse_module_interface("module m ( input wire a", "m")

    def test_non_positive_width_rejected(self) -> None:
        """A port range that gives no positive width is refused."""
        with pytest.raises(ValueError, match="non-positive width"):
            parse_module_interface("module m(input wire [0:5] a); endmodule", "m")

    def test_parameter_block_before_ports_is_skipped(self) -> None:
        """A parameter block before the ports is skipped and its values used for widths."""
        src = "module m #(parameter W = 4)(input wire [W-1:0] a, output wire b); endmodule"
        ports = parse_module_interface(src, "m", params={"W": 4})
        assert {p.name: p.width for p in ports} == {"a": 4, "b": 1}
