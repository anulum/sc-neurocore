# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — UVM generation configuration and simulator targets

"""Define UVM stimulus, coverage, scoreboard, formal, and simulator contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class StimulusConfig:
    """What the sequences of a generated bench send to the module under test.

    Attributes
    ----------
    num_transactions : int, default=1000
        Random transactions of one run.
    bitstream_density_range : Tuple[float, float], default=(0.1, 0.9)
        Smallest and largest share of ones in a random word.
    lfsr_seed_range : Tuple[int, int], default=(1, 65535)
        Smallest and largest start value of the 16-bit shift register that fills the inputs of
        the LFSR sequence. Zero is no start value, because the register would stay at zero.
    enable_corner_cases : bool, default=True
        Whether there is a test that sets every input bit to 0 and then to 1.
    max_consecutive_ones : int, default=32
        Longest run of ones in a random word.
    max_consecutive_zeros : int, default=32
        Longest run of zeros in a random word.
    """

    num_transactions: int = 1000
    bitstream_density_range: Tuple[float, float] = (0.1, 0.9)
    lfsr_seed_range: Tuple[int, int] = (1, 65535)
    enable_corner_cases: bool = True
    max_consecutive_ones: int = 32
    max_consecutive_zeros: int = 32

    def __post_init__(self) -> None:
        """Check a new configuration as :meth:`check` does."""
        self.check()

    def check(self) -> None:
        """Refuse values from which no sequence can be made.

        The generator asks again, because a configuration can change after it was made.

        Raises
        ------
        ValueError
            There is no transaction, the densities are no range in [0, 1], the start values
            are no range in [1, 65535], or a longest run is below 1.
        """
        if self.num_transactions < 1:
            raise ValueError(f"num_transactions must be at least 1, got {self.num_transactions}")
        low, high = self.bitstream_density_range
        if not 0 <= low <= high <= 1:
            raise ValueError(f"bitstream_density_range must ascend in [0, 1], got {low}, {high}")
        first, last = self.lfsr_seed_range
        if not 1 <= first <= last <= 0xFFFF:
            raise ValueError(f"lfsr_seed_range must ascend in [1, 65535], got {first}, {last}")
        for name in ("max_consecutive_ones", "max_consecutive_zeros"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")


@dataclass
class CoverageSpec:
    """Which values a run of a generated bench has to reach.

    Attributes
    ----------
    bitstream_density_bins : int, default=10
        Bins for the number of ones in an input word.
    spike_rate_bins : int, default=5
        Bins for the number of ones in an output word.
    scc_bins : int, default=8
        Bins for the ones that the first two input words have at the same place.
    cross_coverage : bool, default=True
        Whether every input word is crossed with every output.
    toggle_coverage : bool, default=True
        Whether an input word must be all zeros, all ones and in four ranges between.
    target_percent : float, default=95.0
        Coverage below which the run warns.
    formal_property_map : Dict[str, str], default=field(default_factory=dict)
        Must stay empty. The properties of the outputs follow from the ports of the module, so
        a map of other ones would have no effect.
    """

    bitstream_density_bins: int = 10
    spike_rate_bins: int = 5
    scc_bins: int = 8
    cross_coverage: bool = True
    toggle_coverage: bool = True
    target_percent: float = 95.0
    formal_property_map: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check a new specification as :meth:`check` does."""
        self.check()

    def check(self) -> None:
        """Refuse a map of properties, which the generator does not read.

        Raises
        ------
        ValueError
            The map has an entry.
        """
        if self.formal_property_map:
            raise ValueError(
                "formal_property_map is not supported: the generated properties follow from the"
                " ports; add others to the generated <module>_bind.sv"
            )


@dataclass
class ScoreboardConfig:
    """What the scoreboard of a generated bench counts and compares.

    Attributes
    ----------
    tolerance_bits : int, default=0
        Bits in which an output word may differ from its reference.
    check_popcount : bool, default=True
        Whether the number of ones in each output word is reported.
    check_probability : bool, default=True
        Whether the share of ones over the whole run is reported for each unsigned output
        word. A signed word is a number and no bitstream.
    check_spike_timing : bool, default=True
        Whether the ones at each output of one bit, and at each output named as a spike, are
        reported with their time and counted.
    check_golden_comparison : bool, default=False
        Whether each output word is compared with its reference.
    golden_model_type : str, default="bit_true"
        Kind of the reference. The only kind is a bit-true expression.
    golden_expressions : Dict[str, str], default=field(default_factory=dict)
        SystemVerilog expression for each output word, in which ``txn`` holds the inputs at
        the same clock edge. An output that appears a clock edge later does not agree with it.
    """

    tolerance_bits: int = 0
    check_popcount: bool = True
    check_probability: bool = True
    check_spike_timing: bool = True
    check_golden_comparison: bool = False
    golden_model_type: str = "bit_true"
    golden_expressions: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check a new configuration as :meth:`check` does."""
        self.check()

    def check(self) -> None:
        """Refuse a comparison that the generator cannot write.

        Raises
        ------
        ValueError
            The tolerance is negative, or the reference is of another kind than bit-true.
        """
        if self.tolerance_bits < 0:
            raise ValueError(f"tolerance_bits must not be negative, got {self.tolerance_bits}")
        if self.golden_model_type != "bit_true":
            raise ValueError(
                f"golden_model_type {self.golden_model_type!r} is not supported;"
                " the reference of an output is a bit-true expression"
            )


@dataclass
class FormalLink:
    """Link between UVM assertions and SymbiYosys formal proofs."""

    property_name: str
    sby_module: str
    assertion_sv: str
    cover_sv: str


@dataclass
class SimTarget:
    """Simulation tool target for Makefile generation."""

    name: str
    compile_cmd: str
    run_cmd: str
    coverage_cmd: str


SIM_TARGETS = {
    "vcs": SimTarget(
        "vcs",
        "vcs -sverilog -ntb_opts uvm -f {flist} -o simv",
        "./simv +UVM_TESTNAME={test}",
        "urg -dir simv.vdb -format both",
    ),
    "questa": SimTarget(
        "questa",
        "vlog -sv +incdir+$(UVM_HOME)/src -f {flist}",
        'vsim -c -do "run -all" +UVM_TESTNAME={test} work.tb_{module}_top',
        "vcover merge -out merged.ucdb *.ucdb",
    ),
    "xcelium": SimTarget(
        "xcelium",
        "xrun -sv -uvm -f {flist} -elaborate",
        "xrun -R +UVM_TESTNAME={test}",
        'imc -load cov_work/scope/test -exec "report -metrics -out cov.rpt"',
    ),
    "verilator": SimTarget(
        "verilator",
        "verilator --binary -j 0 --timing --coverage -Wno-fatal +define+UVM_NO_DPI"
        " +incdir+$(UVM_HOME)/src $(UVM_HOME)/src/uvm_pkg.sv -f {flist} --top-module tb_{module}_top",
        "./obj_dir/Vtb_{module}_top +UVM_TESTNAME={test} +verilator+coverage+file+{test}.dat",
        "verilator_coverage --annotate coverage_annotated *.dat",
    ),
}


SPDX_HEADER = """\
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li"""
