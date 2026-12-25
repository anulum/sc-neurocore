# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Names that the check of hardware names draws at random

"""Draw names at random and compare what the check of hardware names says of them."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_neurocore.hdl_gen._ident import HardwareNameRefused, sanitize_ident
from tests.hypothesis_fuzz_support import _IDENT_STRINGS


class TestSanitizeIdentFuzz:
    """A name comes back as it was given, or it is refused."""

    @given(name=_IDENT_STRINGS)
    @settings(max_examples=500)
    def test_output_is_always_valid_verilog(self, name: str) -> None:
        """Whatever the input, the output is a valid Verilog identifier.

        It is alphanumeric plus underscore and does not start with a digit.
        """
        try:
            result = sanitize_ident(name)
        except ValueError:
            return  # Empty or completely invalid — acceptable

        # Verify result is a valid Verilog identifier
        assert len(result) > 0, "sanitize_ident returned empty string"
        assert result[0].isalpha() or result[0] == "_", (
            f"Identifier starts with invalid char: {result!r}"
        )
        for ch in result:
            assert ch.isalnum() or ch == "_", (
                f"Invalid character {ch!r} in sanitised identifier {result!r}"
            )

    @given(name=st.from_regex(r"[a-zA-Z_][a-zA-Z0-9_]{0,30}", fullmatch=True))
    @settings(max_examples=200)
    def test_a_well_formed_name_passes_unless_verilog_keeps_it(self, name: str) -> None:
        """A refusal of such a name says why, and only a word in small letters can meet it."""
        try:
            result = sanitize_ident(name)
        except HardwareNameRefused as refusal:
            assert str(refusal).endswith(f"{name!r}. It is a reserved word of Verilog.")
            assert name.islower()
        else:
            assert result == name

    @pytest.mark.parametrize("name", ["if", "do"])
    def test_a_reserved_word_is_refused(self, name: str) -> None:
        """Both words are short enough to be drawn above now and then."""
        with pytest.raises(HardwareNameRefused, match="reserved word of Verilog"):
            sanitize_ident(name)
