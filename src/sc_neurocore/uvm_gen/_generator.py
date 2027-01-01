# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — UVM benchmark generation orchestration

"""Compose parsed RTL, configuration, emitters, and benchmark artifacts."""

from __future__ import annotations

from typing import List, Optional

from sc_neurocore.uvm_gen._benchmark import UVMBenchmark
from sc_neurocore.uvm_gen._component_emitters import (
    _emit_agent,
    _emit_coverage,
    _emit_driver,
    _emit_env,
    _emit_monitor,
    _emit_scoreboard,
)
from sc_neurocore.uvm_gen._config import (
    CoverageSpec,
    FormalLink,
    ScoreboardConfig,
    SIM_TARGETS,
    StimulusConfig,
)
from sc_neurocore.uvm_gen._harness_emitters import (
    _emit_bind,
    _emit_makefile,
    _emit_regression_list,
    _emit_sby,
    _emit_top,
    _filelist,
    _generate_formal_links,
)
from sc_neurocore.uvm_gen._rtl import RTLModule
from sc_neurocore.uvm_gen._stimulus_emitters import _emit_sequence, _emit_transaction


class UVMGenerator:
    """Generates complete UVM verification IP from an RTL module spec.

    Parameters
    ----------
    stimulus : Optional[StimulusConfig], default=None
        What the sequences send; the defaults of the class when omitted.
    coverage : Optional[CoverageSpec], default=None
        What the run has to reach; the defaults of the class when omitted.
    scoreboard : Optional[ScoreboardConfig], default=None
        What is counted and compared; the defaults of the class when omitted.
    simulator : str, default="vcs"
        Simulator that the Makefile starts, a name in ``SIM_TARGETS``.

    Raises
    ------
    ValueError
        There is no such simulator.
    """

    def __init__(
        self,
        stimulus: Optional[StimulusConfig] = None,
        coverage: Optional[CoverageSpec] = None,
        scoreboard: Optional[ScoreboardConfig] = None,
        simulator: str = "vcs",
    ):
        if simulator not in SIM_TARGETS:
            raise ValueError(
                f"simulator must be one of {', '.join(SIM_TARGETS)}, got {simulator!r}"
            )
        self.stimulus = stimulus or StimulusConfig()
        self.coverage = coverage or CoverageSpec()
        self.scoreboard = scoreboard or ScoreboardConfig()
        self.simulator = simulator

    def generate(self, rtl: RTLModule) -> UVMBenchmark:
        """Generate the complete UVM testbench for an RTL module.

        Parameters
        ----------
        rtl : RTLModule
            Module under test.

        Returns
        -------
        UVMBenchmark
            Text of every file.

        Raises
        ------
        ValueError
            A configuration holds a value without a meaning, an input word cannot meet the
            density range and the longest runs, or an output to compare has no reference.
        """
        for settings in (self.stimulus, self.coverage, self.scoreboard):
            settings.check()
        return UVMBenchmark(
            module_name=rtl.name,
            transaction_sv=self._emit_transaction(rtl),
            sequence_sv=self._emit_sequence(rtl),
            driver_sv=self._emit_driver(rtl),
            monitor_sv=self._emit_monitor(rtl),
            scoreboard_sv=self._emit_scoreboard(rtl),
            coverage_sv=self._emit_coverage(rtl),
            agent_sv=self._emit_agent(rtl),
            env_sv=self._emit_env(rtl),
            top_sv=self._emit_top(rtl),
            sby_config=self._emit_sby(rtl),
            bind_sv=self._emit_bind(rtl),
            makefile=self._emit_makefile(rtl),
            regression_list=self._emit_regression_list(rtl),
            filelist=self._filelist(rtl),
        )

    def generate_multi(self, modules: List[RTLModule]) -> List[UVMBenchmark]:
        """Generate UVM testbenches for multiple modules."""
        return [self.generate(rtl) for rtl in modules]

    def _emit_transaction(self, rtl: RTLModule) -> str:
        return _emit_transaction(rtl, self.stimulus)

    def _emit_sequence(self, rtl: RTLModule) -> str:
        return _emit_sequence(rtl, self.stimulus)

    def _emit_driver(self, rtl: RTLModule) -> str:
        return _emit_driver(rtl)

    def _emit_monitor(self, rtl: RTLModule) -> str:
        return _emit_monitor(rtl)

    def _emit_scoreboard(self, rtl: RTLModule) -> str:
        return _emit_scoreboard(rtl, self.scoreboard)

    def _emit_coverage(self, rtl: RTLModule) -> str:
        return _emit_coverage(rtl, self.coverage)

    def _emit_agent(self, rtl: RTLModule) -> str:
        return _emit_agent(rtl)

    def _emit_env(self, rtl: RTLModule) -> str:
        return _emit_env(rtl)

    def _emit_top(self, rtl: RTLModule) -> str:
        return _emit_top(rtl, self.stimulus)

    def _emit_sby(self, rtl: RTLModule) -> str:
        return _emit_sby(rtl)

    def _filelist(self, rtl: RTLModule) -> List[str]:
        return _filelist(rtl)

    def _emit_bind(self, rtl: RTLModule) -> str:
        return _emit_bind(rtl)

    def _emit_makefile(self, rtl: RTLModule) -> str:
        return _emit_makefile(rtl, self.stimulus, self.simulator)

    def _emit_regression_list(self, rtl: RTLModule) -> str:
        return _emit_regression_list(rtl, self.stimulus)

    def generate_formal_links(self, rtl: RTLModule) -> List[FormalLink]:
        """Generate formal-to-dynamic links for existing SymbiYosys modules."""
        return _generate_formal_links(rtl)
