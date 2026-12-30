# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Powers in the expressions of the C and Rust kernels

"""Powers become products, function units or, in the first lowering, tables."""

from __future__ import annotations

import pytest

from tests.c_fixed_emitter_support import TABLES, _c


class TestPow:
    """Powers lowered by the bit-exact C expression emitter."""

    @pytest.mark.parametrize("exp", [2, 3, 4, 5, 8])
    def test_integer_powers_expand_to_fxmul_chain(self, exp: int) -> None:
        """An integer power n becomes n - 1 chained fxmul calls."""
        expr, *_ = _c(f"a ** {exp}", state={"a": "s->a"})
        assert expr.count("fxmul(") == exp - 1

    @pytest.mark.parametrize(("root", "table"), [("0.5", "sqrt"), ("(1.0/3.0)", "cbrt")])
    def test_a_root_becomes_a_unit_or_the_named_table(self, root: str, table: str) -> None:
        """The default computes the root; the first lowering still reads its table."""
        _, statements, tables, *_ = _c(f"a ** {root}", state={"a": "s->a"})
        assert statements and not any("_lut" in name for name in tables)
        _, _, tables, *_ = _c(f"a ** {root}", state={"a": "s->a"}, q=TABLES)
        assert [table in name for name in tables] == [True]

    def test_only_the_tables_refuse_another_power(self) -> None:
        """The default computes any constant power; no table exists for one of 1.7."""
        _, statements, tables, *_ = _c("a ** 1.7", state={"a": "s->a"})
        assert statements and not any("_lut" in name for name in tables)
        with pytest.raises(ValueError, match="Only integer powers"):
            _c("a ** 1.7", state={"a": "s->a"}, q=TABLES)
