# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ASIC signoff scripts, corners, derating, and summaries

"""Generate and evaluate ASIC timing, power, area, DRC, and LVS evidence."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sc_neurocore._script_text import script_path
from sc_neurocore.asic_flow.check_scripts import (
    CHECK_IMPORTS,
    CHECK_RULES,
    COMPARE_CIRCUITS,
    READ_COMPARISON,
)
from sc_neurocore.asic_flow.design import DesignParams
from sc_neurocore.asic_flow.liberty_corners import (
    DEFAULT_CORNERS as DEFAULT_CORNERS,
    GF180MCU_SUFFIXES_BY_NOMINAL,
    SKY130_LIBERTY_SUFFIXES,
    _PDK_DEFAULT_CORNERS,
    CornerType as CornerType,
    PVTCorner as PVTCorner,
)
from sc_neurocore.asic_flow.pdk import PDKConfig, PDKType
from sc_neurocore.asic_flow.physical import PDK_ROOT

#: Values that the timing script measures and :meth:`SignoffGenerator.evaluate_timing_report` needs.
_TIMING_VALUES = (
    "setup_worst_slack_ns",
    "setup_total_negative_slack_ns",
    "hold_worst_slack_ns",
    "hold_total_negative_slack_ns",
    "drivers_without_wires",
    "constraints_complete",
    "checked_endpoints",
    "unchecked_endpoints",
    "limit_violations",
)

_TIMING_VERDICT = """\
proc sorted_names {objects} {
  set names {}
  foreach object $objects { lappend names [get_full_name $object] }
  return [lsort -unique $names]
}

# Return the names of the endpoints that have a checked path on one side.
proc checked_endpoints {side} {
  set endpoints {}
  foreach path [find_timing_paths -path_delay $side -group_path_count 10000000 \\
      -endpoint_path_count 1] {
    lappend endpoints [get_property $path endpoint]
  }
  return [sorted_names $endpoints]
}

# Count the drivers whose wire to a load has no resistance and capacitance.
proc drivers_without_wires {} {
  with_output_to_variable listed { report_parasitic_annotation -report_unannotated }
  set count 0
  foreach line [split $listed \\n] {
    # One blank stands before a driver, two before a pin that it reaches.
    if {![regexp {^ (\\S.*)$} $line -> name]} { continue }
    set driver [get_pins -quiet $name]
    if {[llength $driver] == 0} { set driver [get_ports -quiet $name] }
    # The fanout of an unused output is the output alone.
    if {[llength [get_fanout -from $driver -flat -pin_levels 1]] > 1} {
      puts "No values for the wires of $name"
      incr count
    }
  }
  return $count
}

# Write the measured values to a file and return 0 when all of them are met. A path that a
# constraint cuts is missing from every report, so count the endpoints that have none.
proc judge_timing {report} {
  set late [checked_endpoints max]
  set early [checked_endpoints min]
  set sources [sorted_names [concat [all_inputs] [all_registers -clock_pins]]]
  set unchecked 0
  array set seen {}
  foreach pin [concat [all_registers -data_pins] [all_registers -async_pins] [all_outputs]] {
    # Reset pins with a check are data pins too, so count each pin once.
    set name [get_full_name $pin]
    if {[info exists seen($name)]} { continue }
    set seen($name) 1
    # A pin that only constants reach has no arrival to check.
    set reached 0
    foreach start [sorted_names [get_fanin -to $pin -flat -startpoints_only]] {
      if {[lsearch -sorted -exact $sources $start] >= 0} { set reached 1; break }
    }
    if {!$reached} { continue }
    foreach {side names} [list latest $late earliest $early] {
      if {[lsearch -sorted -exact $names $name] < 0} {
        puts "No check for the $side arrival at $name"
        incr unchecked
      }
    }
  }
  with_output_to_variable limits {
    report_check_types -violators -max_slew -max_capacitance -max_fanout
  }
  set values [list \\
    setup_worst_slack_ns [worst_slack -max] \\
    setup_total_negative_slack_ns [total_negative_slack -max] \\
    hold_worst_slack_ns [worst_slack -min] \\
    hold_total_negative_slack_ns [total_negative_slack -min] \\
    drivers_without_wires [drivers_without_wires] \\
    constraints_complete [check_setup -verbose] \\
    checked_endpoints [llength $late] \\
    unchecked_endpoints $unchecked \\
    limit_violations [regexp -all {\\(VIOLATED\\)} $limits]]
  set file [open $report w]
  foreach {name value} $values { puts $file "$name $value" }
  close $file
  array set measured $values
  return [expr {!($measured(setup_worst_slack_ns) >= 0 && $measured(hold_worst_slack_ns) >= 0
    && $measured(drivers_without_wires) == 0 && $measured(constraints_complete) == 1 && $measured(checked_endpoints) > 0
    && $unchecked == 0 && $measured(limit_violations) == 0)}]
}
"""

_INFERRED_NOMINAL_TOKEN_RE = re.compile(r"(_(?:tt|typ)_[A-Za-z0-9_]+)(?=\.lib$)")


_RULE_VALUES = ("rules_checked", "rules_broken", "violations")
_CIRCUIT_VALUES = (
    "differences",
    "circuits_compared",
    "cells_compared",
    "nets_compared",
    "ports_compared",
)


def _measured_values(report: str, names: Sequence[str]) -> Tuple[Dict[str, float], List[str]]:
    """Read a report of one name and one finite number in each line.

    Return the numbers and those of ``names`` that have none, or more than one.
    """
    values: Dict[str, float] = {}
    for line in report.splitlines():
        name, _, number = line.partition(" ")
        try:
            measured = float(number)
        except ValueError:
            measured = math.nan
        values[name] = math.nan if name in values else measured
    return values, [name for name in names if not math.isfinite(values.get(name, math.nan))]


def _timing_run(
    liberty_file: str, design: DesignParams, report: str, ocv: Optional[OCVConfig]
) -> str:
    """Return the Tcl lines that load a routed netlist with one library and report its paths."""
    return f"""\
file delete {report}
read_liberty {liberty_file}
read_verilog {design.top_module}_final.v
link_design {design.top_module}
set_cmd_units -time ns -capacitance pF
read_sdc constraints.sdc
set_propagated_clock [all_clocks]
set_operating_conditions -analysis_type on_chip_variation
read_spef {design.top_module}_final.spef
{ocv.generate_sdc_fragment() if ocv else ""}
report_checks -path_delay min_max -format full_clock_expanded \\
    -fields {{slew cap input_pins net}} -digits 4
report_check_types -violators
report_worst_slack -max
report_worst_slack -min
report_tns -max
report_tns -min
"""


@dataclass
class SignoffCheckResult:
    """Result of one signoff check."""

    check_name: str
    passed: bool
    details: str = ""
    metric: float = 0.0


class SignoffGenerator:
    """Generates signoff scripts and evaluates results."""

    @staticmethod
    def generate_sta_script(
        pdk: PDKConfig, design: DesignParams, ocv: Optional[OCVConfig] = None
    ) -> str:
        """Render the OpenSTA script that measures and judges the timing of the netlist.

        The script writes the measured values to ``timing_<top>.txt``, which
        :meth:`evaluate_timing_report` reads, and ends with an error unless every endpoint
        is checked and met for its latest and its earliest arrival.

        Parameters
        ----------
        pdk : PDKConfig
            Process whose Liberty file holds the delays.
        design : DesignParams
            Design whose routed netlist ``<top>_final.v`` is judged, with the resistance and
            capacitance of its wires in ``<top>_final.spef``.
        ocv : Optional[OCVConfig], default=None
            Factors for the differences across the chip. Without them every delay is that of
            the library.

        Returns
        -------
        str
            The Tcl script, to be run with ``sta -exit``.
        """
        pdk.check_texts()
        design.check_texts()
        report = f"timing_{design.top_module}.txt"
        return f"""\
# SC-NeuroCore STA Signoff — OpenSTA
{pdk.tcl_prologue}{_TIMING_VERDICT}
{_timing_run(pdk.liberty_file, design, report, ocv)}report_power
exit [judge_timing {report}]
"""

    @staticmethod
    def generate_drc_script(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the script that checks the masks with the design rules of the process.

        The script runs the rule deck of the process in KLayout and reads its report. It
        writes ``drc_<top>.txt``: the number of rules, of broken rules and of violations, one
        line for each broken rule, the digests of the masks and of the deck, and what the
        deck was told to leave out. :meth:`evaluate_drc_report` judges that file.

        Parameters
        ----------
        pdk : PDKConfig
            Process with a rule deck. ``$PDK_ROOT`` in its path is taken from the environment
            when the script runs.
        design : DesignParams
            Design whose masks ``<top>.gds`` are checked.

        Returns
        -------
        str
            The script, to be run with ``python3``. It ends with an error when a rule is
            broken, and also when the deck did not run to its end, left out a group of rules
            or judged another cell. Then it writes no report. For a process without a rule
            deck it only says so and fails.
        """
        pdk.check_texts()
        design.check_texts()
        deck = pdk.physical_rules.rule_deck if pdk.physical_rules else None
        header = f"# SC-NeuroCore design rules of {design.top_module} — KLayout\n"
        if deck is None:
            return (
                f"{header}import sys\n\nsys.exit(\n"
                f'    "error: the process {pdk.pdk_type.value} states no rule deck;"\n'
                '    " check the masks with the tools of its vendor"\n)\n'
            )
        values = {
            "TOP": design.top_module,
            "DECK": deck.script,
            "SETTINGS": dict(deck.settings),
            "MASKS_SETTING": deck.masks_setting,
            "REPORT_SETTING": deck.report_setting,
            "TOP_SETTING": deck.top_setting,
            "THREADS_SETTING": deck.threads_setting,
            "EXPECTED_RULES": list(deck.expected_rules),
            "LEFT_OUT": deck.left_out,
        }
        settings = "".join(f"{name} = {value!r}\n" for name, value in values.items())
        return f"{header}{CHECK_IMPORTS}\n{settings}{CHECK_RULES}"

    @staticmethod
    def evaluate_drc_report(report: str) -> SignoffCheckResult:
        """Judge the report of the design rules.

        Parameters
        ----------
        report : str
            Contents of ``drc_<top>.txt``.

        Returns
        -------
        SignoffCheckResult
            Passed when rules were checked and none is broken. A report that lacks a number,
            or states one twice, does not pass. The metric is the number of violations, and
            not a number when the report cannot be read.
        """
        values, unread = _measured_values(report, _RULE_VALUES)
        if unread:
            return SignoffCheckResult(
                "DRC", False, f"the report states no value for {', '.join(unread)}", math.nan
            )
        passed = (
            values["rules_checked"] > 0.0
            and values["rules_broken"] == 0.0
            and values["violations"] == 0.0
        )
        details = " ".join(f"{name}={values[name]:g}" for name in _RULE_VALUES)
        return SignoffCheckResult("DRC", passed, details, values["violations"])

    @staticmethod
    def drc_violations(report: str) -> List[DRCViolation]:
        """Return the broken rules that a report of the design rules names.

        Parameters
        ----------
        report : str
            Contents of ``drc_<top>.txt``.

        Returns
        -------
        List[DRCViolation]
            One entry for each broken rule with the number of its violations.
        """
        lines = (line.split(" ") for line in report.splitlines())
        return [
            DRCViolation(rule_name=words[1], count=int(words[2]))
            for words in lines
            if words[0] == "violation" and len(words) == 3
        ]

    @staticmethod
    def generate_lvs_script(pdk: PDKConfig, design: DesignParams) -> str:
        """Render the script that compares the circuit in the masks with the netlist.

        The comparison deck of the process recognises transistors, wires and ports in the
        masks. The script gives it the netlist that place-and-route wrote together with the
        circuits of the cells, and reads the result. It writes ``lvs_<top>.txt``: the number
        of differences, of compared circuits, cells, nets and ports, one line for each
        circuit, net and port of the design that differs, the cells that were not compared
        because the deck finds no device in them, the digests of all files that were used,
        and what the deck leaves out.
        :meth:`evaluate_lvs_report` judges that file.

        Parameters
        ----------
        pdk : PDKConfig
            Process with a comparison deck. ``$PDK_ROOT`` in its paths is taken from the
            environment when the script runs.
        design : DesignParams
            Design whose masks ``<top>.gds`` are compared with ``<top>_final.cdl``.

        Returns
        -------
        str
            The script, to be run with ``bash``. It ends with an error when the two differ,
            and also when they were not compared as a whole. Then it writes no report. For a
            process without a comparison deck it only says so and fails.
        """
        pdk.check_texts()
        design.check_texts()
        deck = pdk.physical_rules.comparison_deck if pdk.physical_rules else None
        header = (
            f"#!/usr/bin/env bash\n# SC-NeuroCore circuit of {design.top_module} in the masks"
            " and in the netlist — KLayout\n"
        )
        if deck is None:
            return (
                f"{header}echo 'error: the process {pdk.pdk_type.value} states no comparison"
                " deck; compare the circuits with the tools of its vendor' >&2\nexit 1\n"
            )
        ground = design.power_nets[1] if len(design.power_nets) > 1 else ""
        values = {
            "TOP": design.top_module,
            "DECK": deck.script,
            "CELLS": deck.cell_circuits,
            "DEVICES": {
                device.model: (
                    device.letter,
                    device.deck_model,
                    {name: (given, factor) for name, given, factor in device.sizes},
                )
                for device in deck.devices
            },
            "UNSEEN": sorted(deck.unseen),
            "MARKERS": deck.markers,
            "SETTINGS": {
                **dict(deck.settings),
                **({deck.ground_setting: ground} if deck.ground_setting else {}),
            },
            "MASKS_SETTING": deck.masks_setting,
            "NETLIST_SETTING": deck.netlist_setting,
            "REPORT_SETTING": deck.report_setting,
            "TOP_SETTING": deck.top_setting,
            "THREADS_SETTING": deck.threads_setting,
            "LEFT_OUT": deck.left_out,
        }
        settings = "".join(f"{name} = {value!r}\n" for name, value in values.items())
        return f"""\
{header}set -euo pipefail
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
cat > "$folder/read.py" <<'PYTHON'
{READ_COMPARISON}PYTHON
cat > "$folder/compare.py" <<'PYTHON'
{CHECK_IMPORTS}
{settings}{COMPARE_CIRCUITS}PYTHON
python3 "$folder/compare.py" "$folder"
"""

    @staticmethod
    def evaluate_lvs_report(report: str) -> SignoffCheckResult:
        """Judge the report of the comparison between masks and netlist.

        Parameters
        ----------
        report : str
            Contents of ``lvs_<top>.txt``.

        Returns
        -------
        SignoffCheckResult
            Passed when cells, nets and ports were compared and nothing differs. A report
            that lacks a number, or states one twice, does not pass. The metric is the number
            of differences, and not a number when the report cannot be read.
        """
        values, unread = _measured_values(report, _CIRCUIT_VALUES)
        if unread:
            return SignoffCheckResult(
                "LVS", False, f"the report states no value for {', '.join(unread)}", math.nan
            )
        compared = all(values[name] > 0.0 for name in _CIRCUIT_VALUES[1:])
        details = " ".join(f"{name}={values[name]:g}" for name in _CIRCUIT_VALUES)
        return SignoffCheckResult(
            "LVS", compared and values["differences"] == 0.0, details, values["differences"]
        )

    @staticmethod
    def evaluate_timing(wns: float, tns: float, clock_period_ns: float) -> SignoffCheckResult:
        """Evaluate one kind of check from its worst and its total negative slack.

        The two numbers say nothing about the other kind of check, nor about endpoints that
        no constraint reaches. :meth:`evaluate_timing_report` judges all of them.

        Parameters
        ----------
        wns : float
            Worst slack in nanoseconds.
        tns : float
            Total negative slack in nanoseconds.
        clock_period_ns : float
            Clock period in nanoseconds, for the text of the result.

        Returns
        -------
        SignoffCheckResult
            Passed when neither number is negative or undefined.
        """
        passed = wns >= 0.0 and tns >= 0.0
        details = f"WNS={wns:.3f}ns TNS={tns:.3f}ns period={clock_period_ns:.3f}ns"
        return SignoffCheckResult("STA", passed, details, wns)

    @staticmethod
    def evaluate_timing_report(report: str, clock_period_ns: float) -> SignoffCheckResult:
        """Judge the values that the timing script measured.

        Parameters
        ----------
        report : str
            Contents of ``timing_<top>.txt``: one name and one number in each line.
        clock_period_ns : float
            Clock period in nanoseconds, for the text of the result.

        Returns
        -------
        SignoffCheckResult
            Passed when setup and hold are met at every endpoint, none is left unchecked, every
            wire has its resistance and capacitance, the constraints are complete and no
            slope, load or fanout exceeds its limit. A report that lacks a value, or states
            one twice, does not pass. The metric is the smaller worst slack, and not a number
            when the report cannot be read.
        """
        values, unread = _measured_values(report, _TIMING_VALUES)
        if unread:
            return SignoffCheckResult(
                "STA", False, f"the report states no value for {', '.join(unread)}", math.nan
            )
        worst = min(values["setup_worst_slack_ns"], values["hold_worst_slack_ns"])
        passed = (
            worst >= 0.0
            and values["setup_total_negative_slack_ns"] >= 0.0
            and values["hold_total_negative_slack_ns"] >= 0.0
            and values["drivers_without_wires"] == 0.0
            and values["constraints_complete"] == 1.0
            and values["checked_endpoints"] > 0.0
            and values["unchecked_endpoints"] == 0.0
            and values["limit_violations"] == 0.0
        )
        details = " ".join(f"{name}={values[name]:g}" for name in _TIMING_VALUES)
        return SignoffCheckResult("STA", passed, f"{details} period={clock_period_ns:.3f}ns", worst)

    @staticmethod
    def evaluate_power(
        dynamic_mw: float, leakage_mw: float, budget_mw: float
    ) -> SignoffCheckResult:
        """Compare dynamic plus leakage power against a milliwatt budget."""
        total = dynamic_mw + leakage_mw
        passed = total <= budget_mw
        details = f"dynamic={dynamic_mw:.3f}mW leakage={leakage_mw:.3f}mW total={total:.3f}mW budget={budget_mw:.3f}mW"
        return SignoffCheckResult("Power", passed, details, total)

    @staticmethod
    def evaluate_area(
        cell_count: int, used_area_um2: float, die_area_um2: float
    ) -> SignoffCheckResult:
        """Compare placed-cell area with the 85 percent utilisation limit."""
        util = used_area_um2 / die_area_um2 if die_area_um2 > 0 else 0
        passed = util <= 0.85
        details = f"cells={cell_count} util={util:.1%} used={used_area_um2:.0f}µm² die={die_area_um2:.0f}µm²"
        return SignoffCheckResult("Area", passed, details, util)


@dataclass
class MultiCornerAnalysis:
    """Generates multi-corner STA scripts for verified PVT corners."""

    @staticmethod
    def _corner_liberty_path(pdk: PDKConfig, liberty_suffix: str) -> str:
        """Resolve one corner's Liberty path from ``pdk`` and ``liberty_suffix``."""
        if not liberty_suffix:
            return pdk.liberty_file
        allowed: Optional[frozenset[str]] = None
        if pdk.pdk_type == PDKType.SKY130:
            allowed = SKY130_LIBERTY_SUFFIXES
        elif pdk.pdk_type == PDKType.GF180MCU:
            allowed = GF180MCU_SUFFIXES_BY_NOMINAL.get(pdk.nominal_liberty_suffix)
            if allowed is None:
                raise ValueError(
                    f"unknown gf180mcu nominal_liberty_suffix "
                    f"{pdk.nominal_liberty_suffix!r}; expected one of "
                    f"{sorted(GF180MCU_SUFFIXES_BY_NOMINAL)}"
                )
        if allowed is not None and liberty_suffix not in allowed:
            raise ValueError(
                f"corner suffix {liberty_suffix!r} is not in the verified "
                f"{pdk.pdk_type.value} Liberty table"
            )
        if not pdk.liberty_file:
            raise ValueError("cannot substitute corner suffix on an empty liberty_file")
        parent, sep, filename = pdk.liberty_file.rpartition("/")
        token = pdk.nominal_liberty_suffix
        if not token:
            match = _INFERRED_NOMINAL_TOKEN_RE.search(filename)
            if match is not None:
                token = match.group(1)
        token_pos = filename.rfind(token) if token else -1
        if token_pos < 0:
            raise ValueError(
                f"nominal_liberty_suffix {token!r} not found in liberty_file {filename!r}"
            )
        replaced = filename[:token_pos] + liberty_suffix + filename[token_pos + len(token) :]
        return script_path(f"{parent}{sep}{replaced}", "Liberty file of a corner", root=PDK_ROOT)

    @staticmethod
    def generate(
        pdk: PDKConfig,
        design: DesignParams,
        corners: Optional[List[PVTCorner]] = None,
        ocv: Optional[OCVConfig] = None,
    ) -> str:
        """Render the OpenSTA script that measures and judges every selected PVT corner.

        Parameters
        ----------
        pdk : PDKConfig
            Process whose Liberty files describe the corners.
        design : DesignParams
            Design whose routed netlist ``<top>_final.v`` is judged, with the resistance and
            capacitance of its wires in ``<top>_final.spef``.
        corners : Optional[List[PVTCorner]], default=None
            Corners to judge, by default those verified for the process.
        ocv : Optional[OCVConfig], default=None
            Factors for the differences across the chip, the same in every corner.

        Returns
        -------
        str
            The Tcl script. It writes ``timing_<top>_<corner>.txt`` for each corner and ends
            with an error when one of them is not met.

        Raises
        ------
        ValueError
            The process has no verified corners and none are given, or none is selected, or a
            corner is not in the verified table of the process.
        """
        pdk.check_texts()
        design.check_texts()
        if corners is None:
            table = _PDK_DEFAULT_CORNERS.get(pdk.pdk_type.value)
            if table is None:
                raise ValueError(
                    f"no verified PVT corner table for PDK {pdk.pdk_type.value!r}; "
                    "pass explicit corners"
                )
            corners = table
        if not corners:
            raise ValueError("select at least one corner: an empty analysis cannot be met")
        sections = [
            f"# Multi-Corner STA for {design.top_module}\n"
            f"{pdk.tcl_prologue}{_TIMING_VERDICT}\nset failed 0\n"
        ]
        for c in corners:
            lib = MultiCornerAnalysis._corner_liberty_path(pdk, c.liberty_suffix)
            report = f"timing_{design.top_module}_{c.label}.txt"
            sections.append(
                f"# Corner: {c.label}\n{_timing_run(lib, design, report, ocv)}"
                f"if {{[judge_timing {report}]}} {{ set failed 1 }}\n"
            )
        return "\n".join(sections) + "\nexit $failed\n"

    @staticmethod
    def worst_slack(per_corner_wns: Dict[str, float]) -> Tuple[str, float]:
        """Return the corner with the smallest worst slack.

        Parameters
        ----------
        per_corner_wns : Dict[str, float]
            Worst slack of each analysed corner in nanoseconds.

        Returns
        -------
        Tuple[str, float]
            The corner and its worst slack.

        Raises
        ------
        ValueError
            No corner was analysed. A slack of zero would read as a met corner.
        """
        if not per_corner_wns:
            raise ValueError("no corner was analysed, so there is no worst slack")
        return min(per_corner_wns.items(), key=lambda kv: kv[1])


@dataclass
class OCVConfig:
    """Factors for the delays of cells and wires that differ across one chip.

    A setup check takes the late factors for the signal and the clock that launches it, and
    the early ones for the clock that captures it. A hold check takes them the other way
    round. The part of the clock tree that both share is not counted twice. The setup and
    hold times of the registers keep the values of the library.

    Attributes
    ----------
    data_cell_early : float, default=0.95
        Early factor for the cells on the way of a signal, a register from its clock to its
        output included.
    data_cell_late : float, default=1.05
        Late factor for the same cells.
    data_net_early : float, default=0.95
        Early factor for the wires on the way of a signal.
    data_net_late : float, default=1.05
        Late factor for the same wires.
    clock_cell_early : float, default=0.97
        Early factor for the cells of the clock tree.
    clock_cell_late : float, default=1.03
        Late factor for the same cells.
    clock_net_early : float, default=0.97
        Early factor for the wires of the clock tree.
    clock_net_late : float, default=1.03
        Late factor for the same wires.
    """

    data_cell_early: float = 0.95
    data_cell_late: float = 1.05
    data_net_early: float = 0.95
    data_net_late: float = 1.05
    clock_cell_early: float = 0.97
    clock_cell_late: float = 1.03
    clock_net_early: float = 0.97
    clock_net_late: float = 1.03

    def generate_sdc_fragment(self) -> str:
        """Render the constraints that apply every factor in OpenSTA and OpenROAD.

        Returns
        -------
        str
            One command for each factor.

        Raises
        ------
        ValueError
            A factor is not a positive finite number, or an early one is above its late one.
        """
        commands = []
        for path in ("data", "clock"):
            for part in ("cell", "net"):
                early, late = (getattr(self, f"{path}_{part}_{side}") for side in ("early", "late"))
                if not (0 < early <= late < math.inf):
                    raise ValueError(
                        f"the factors of the {path} {part}s are {early} and {late};"
                        " they must be positive, the early one not above the late one"
                    )
                commands += [
                    f"set_timing_derate -{side} -{path} -{part}_delay {factor}\n"
                    for side, factor in (("early", early), ("late", late))
                ]
        return "# On-chip variation\n" + "".join(commands)

    @classmethod
    def conservative(cls) -> OCVConfig:
        """Return wider early/late derates for screening runs."""
        return cls(
            data_cell_early=0.93,
            data_cell_late=1.07,
            data_net_early=0.93,
            data_net_late=1.07,
            clock_cell_early=0.95,
            clock_cell_late=1.05,
            clock_net_early=0.95,
            clock_net_late=1.05,
        )


@dataclass
class DRCViolation:
    """One DRC rule violation."""

    rule_name: str
    count: int
    severity: str = "error"


@dataclass
class SignoffSummary:
    """Structured signoff summary with pass/fail per check."""

    timing: SignoffCheckResult
    power: SignoffCheckResult
    area: SignoffCheckResult
    drc_violations: List[DRCViolation] = field(default_factory=list)
    lvs_match: bool = False
    drc: Optional[SignoffCheckResult] = None

    @property
    def drc_clean(self) -> bool:
        """Return whether the design rules were checked and none is broken.

        An empty list of violations alone says nothing: it is also what a check that never
        ran leaves behind.
        """
        return (
            self.drc is not None
            and self.drc.passed
            and not any(v.severity == "error" and v.count > 0 for v in self.drc_violations)
        )

    @property
    def all_pass(self) -> bool:
        """Return whether timing, power, area, DRC, and LVS all pass."""
        return (
            self.timing.passed
            and self.power.passed
            and self.area.passed
            and self.drc_clean
            and self.lvs_match
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the signoff decision and counted DRC violations."""
        return {
            "timing": {"passed": self.timing.passed, "details": self.timing.details},
            "power": {"passed": self.power.passed, "details": self.power.details},
            "area": {"passed": self.area.passed, "details": self.area.details},
            "drc_clean": self.drc_clean,
            "drc_violations": [
                {"rule": v.rule_name, "count": v.count} for v in self.drc_violations
            ],
            "lvs_match": self.lvs_match,
            "all_pass": self.all_pass,
        }
