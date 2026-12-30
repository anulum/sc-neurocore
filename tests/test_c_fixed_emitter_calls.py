# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Function calls in the expressions of the C and Rust kernels

"""Exercise fixed-point call lowering, lookup tables and arity checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.c_fixed_emitter import signed_q
from tests.c_fixed_emitter_support import TABLES, Q, _c
from tools.host_limits import time_limit


class TestCalls:
    """Function calls lowered by the bit-true C/Rust expression emitter."""

    @pytest.mark.parametrize(
        "fn", ["exp", "log", "sqrt", "tanh", "cosh", "exprel", "sigmoid", "sin", "cos"]
    )
    def test_a_transcendental_becomes_a_unit_or_one_table(self, fn: str) -> None:
        """A unit has coefficients at most; the first lowering looks its argument up."""
        _e, stmts, tables, *_ = _c(f"{fn}(v)", state={"v": "s->v"})
        assert not any("_lut" in t for t in tables)
        assert any("_arg" in s for s in stmts) and not any("_idx" in s for s in stmts)
        _e, stmts, tables, *_ = _c(f"{fn}(v)", state={"v": "s->v"}, q=TABLES)
        assert len(tables) == 1
        assert any("_arg" in s for s in stmts) and any("_idx" in s for s in stmts)

    def test_expit_aliases_sigmoid(self) -> None:
        """``expit`` has the unit of the sigmoid and reads its table."""
        assert _c("expit(v)", state={"v": "s->v"}) == _c("sigmoid(v)", state={"v": "s->v"})
        _e, _s, tables, *_ = _c("expit(v)", state={"v": "s->v"}, q=TABLES)
        assert ["sigmoid" in t for t in tables] == [True]

    def test_abs(self) -> None:
        """``abs`` becomes a sign select."""
        expr, *_ = _c("abs(v)", state={"v": "s->v"})
        assert "< 0" in expr

    def test_clip_three_args(self, tmp_path: Path) -> None:
        """The emitted C clips signed values and picks the upper bound for reversed bounds."""
        ordered, *_ = _c("clip(v, -1.0, 1.0)", state={"v": "v"})
        reversed_bounds, *_ = _c("clip(v, 1.0, -1.0)", state={"v": "v"})
        source = tmp_path / "clip.c"
        binary = tmp_path / "clip"
        source.write_text(
            "#include <stdint.h>\n"
            "int main(void) {\n"
            "    const int64_t inputs[] = {-512, -128, 512};\n"
            "    const int64_t expected[] = {-256, -128, 256};\n"
            "    for (int i = 0; i < 3; ++i) {\n"
            "        const int64_t v = inputs[i];\n"
            f"        if ({ordered} != expected[i]) return 1;\n"
            f"        if ({reversed_bounds} != -256) return 2;\n"
            "    }\n"
            "    return 0;\n"
            "}\n"
        )
        subprocess.run(
            ["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(binary)],
            check=True,
            timeout=time_limit(30),
        )
        subprocess.run([str(binary)], check=True, timeout=time_limit(5))

    def test_clip_wrong_arity_is_refused(self) -> None:
        # np.clip needs a_min and a_max; passing v through would differ from the model.
        """``clip`` without both bounds is refused, as np.clip refuses it."""
        with pytest.raises(ValueError, match="exactly 3"):
            _c("clip(v)", state={"v": "s->v"})
        with pytest.raises(ValueError, match="exactly 3"):
            _c("clip(v, 1.0)", state={"v": "s->v"})

    def test_max(self) -> None:
        """Two-argument max becomes a greater-than select."""
        expr, *_ = _c("max(v, 0.0)", state={"v": "s->v"})
        assert ">" in expr

    def test_min(self) -> None:
        """Two-argument min becomes a less-than select."""
        expr, *_ = _c("min(v, 0.0)", state={"v": "s->v"})
        assert "<" in expr

    def test_max_single_arg_is_refused(self) -> None:
        # Python's max(x) on a number raises; the kernel must not invent a value.
        """``max`` with one argument is refused, as Python's max refuses a number."""
        with pytest.raises(ValueError, match="at least 2"):
            _c("max(v)", state={"v": "s->v"})

    def test_max_and_min_use_every_argument(self) -> None:
        # Folded left: max(max(v, 0), 1). Values are checked by the co-simulation tests.
        """``max`` and min fold left, so the last argument is the final select's operand."""
        expr, *_ = _c("max(v, 0.0, 1.0)", state={"v": "s->v"})
        assert expr.endswith(f"(((int64_t)({Q.encode(1.0)}))))")
        expr, *_ = _c("min(v, 0.0, 1.0, 2.0)", state={"v": "s->v"})
        assert expr.endswith(f"(((int64_t)({Q.encode(2.0)}))))")

    def test_keyword_arguments_are_refused(self) -> None:
        """Keyword arguments are refused rather than dropped."""
        with pytest.raises(ValueError, match="positional arguments only"):
            _c("clip(v, a_min=0.0, a_max=1.0)", state={"v": "s->v"})

    def test_pi_is_encoded_as_a_literal(self) -> None:
        """``pi`` is encoded as its signed Q-format integer."""
        expr, *_ = _c("2.0 * pi", state={})
        assert str(signed_q(Q, 3.141592653589793)) in expr

    def test_a_parameter_named_pi_takes_precedence(self) -> None:
        """A parameter named pi is read instead of the constant."""
        expr, *_ = _c("pi", state={}, params={"pi": 7})
        assert "7" in expr and str(signed_q(Q, 3.141592653589793)) not in expr

    def test_unsupported_function_raises(self) -> None:
        """A function outside the vocabulary is refused by name."""
        with pytest.raises(ValueError, match="Unsupported function"):
            _c("gamma(v)", state={"v": "s->v"})

    def test_non_name_callable_raises(self) -> None:
        """An attribute call such as m.f(v) is refused."""
        with pytest.raises(ValueError, match="Only named function calls"):
            _c("m.f(v)", state={"v": "s->v"})

    def test_no_args_raises(self) -> None:
        """A call without arguments is refused."""
        with pytest.raises(
            ValueError, match=r"^Function exp takes exactly 1 argument\(s\), got 0$"
        ):
            _c("exp()")
