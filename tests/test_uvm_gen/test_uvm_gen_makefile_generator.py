# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestMakefileGenerator from former test_uvm_gen.py

"""Focused suite: TestMakefileGenerator from former test_uvm_gen.py."""

from __future__ import annotations

import pytest

from sc_neurocore.uvm_gen.uvm_gen import (
    SIM_TARGETS,
    UVMGenerator,
)
from uvm_gen_support import (
    lif_module,
)


class TestMakefileGenerator:
    """The generated simulation Makefile."""

    def test_makefile_generated(self) -> None:
        """A Makefile is generated."""
        gen = UVMGenerator()
        bench = gen.generate(lif_module())
        assert len(bench.makefile) > 0

    def test_makefile_has_targets(self) -> None:
        """The Makefile has compile, simulation, coverage and clean targets."""
        gen = UVMGenerator()
        bench = gen.generate(lif_module())
        assert "compile:" in bench.makefile
        assert "sim:" in bench.makefile
        assert "coverage:" in bench.makefile
        assert "clean:" in bench.makefile

    def test_makefile_has_regression(self) -> None:
        """The Makefile has a regression target."""
        gen = UVMGenerator()
        bench = gen.generate(lif_module())
        assert "regression:" in bench.makefile

    def test_sim_targets_defined(self) -> None:
        """VCS, Questa, Xcelium and Verilator are known simulators."""
        assert "vcs" in SIM_TARGETS
        assert "questa" in SIM_TARGETS
        assert "xcelium" in SIM_TARGETS
        assert "verilator" in SIM_TARGETS

    @pytest.mark.parametrize("name", list(SIM_TARGETS))
    def test_the_makefile_starts_the_chosen_simulator(self, name: str) -> None:
        """Compilation, run and coverage are the commands of that simulator."""
        makefile = UVMGenerator(simulator=name).generate(lif_module()).makefile
        target = SIM_TARGETS[name]
        assert f"({name})" in makefile.splitlines()[0]
        compiled = target.compile_cmd.format(flist="sc_lif_neuron.f", module="sc_lif_neuron")
        assert f"compile:\n\t{compiled}\n" in makefile
        assert "TESTNAME=$(TEST)" in makefile and "TESTNAME=$$test" in makefile
        assert f"coverage:\n\t{target.coverage_cmd}\n" in makefile
        # Make would read $UVM_HOME as the variable U and the text VM_HOME
        assert "$UVM_HOME" not in makefile

    def test_an_unknown_simulator_is_refused(self) -> None:
        """The refusal lists the known ones; the Makefile of another one is not written instead."""
        with pytest.raises(ValueError, match="vcs, questa, xcelium, verilator, got 'icarus'"):
            UVMGenerator(simulator="icarus")
