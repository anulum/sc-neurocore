# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Design rules checked by KLayout, with a small deck and the real ones

"""Check masks with known faults, and every way in which a check can fail to happen."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    DRCViolation,
    GDSIIExporter,
    PDKConfig,
    PDKType,
    RuleDeck,
    SignoffGenerator,
)
from tests.test_asic_flow.gds_format import write_masks
from tests.test_asic_flow.layout_support import rules_missing_here
from tools.host_limits import time_limit

needs_klayout = pytest.mark.skipif(not shutil.which("klayout"), reason="klayout not installed")

DECK = """\
source($input, $cell)
report("small rules", $report)
threads($cores.to_i)
puts "threads #{$cores}"
wire = input(13, 0)
if $wires == "true"
  wire.width(0.2.um).output("W.1", "a wire is at least 0.2 um wide")
  wire.space(0.2.um).output("W.2", "wires are at least 0.2 um apart")
end
if $cuts == "true"
  input(12, 0).width(0.1.um).output("C.1", "a cut is at least 0.1 um wide")
end
raise "out of licences" if $broken
"""
RULES = RuleDeck(
    script="$PDK_ROOT/rules.drc",
    settings=(("wires", "true"), ("cuts", "true")),
    expected_rules=("W.1", "C.1"),
    left_out="the coverage of the chip",
    top_setting="cell",
    threads_setting="cores",
)
WIRE = ((13, 0), (0, 0, 200, 2000))
CLEAN = [WIRE, ((13, 0), (400, 0, 600, 2000)), ((12, 0), (50, 50, 150, 150))]
REPORT = "drc_small.txt"


def _process(rules: RuleDeck | None) -> PDKConfig:
    """Describe a process with these rules."""
    physical = PDKConfig.from_pdk_type(PDKType.SKY130).physical_rules
    assert physical is not None
    return PDKConfig(pdk_type=PDKType.CUSTOM, physical_rules=replace(physical, rule_deck=rules))


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Give a folder with the deck, clean masks and the results of an older run."""
    (tmp_path / "rules.drc").write_text(DECK, encoding="utf-8")
    write_masks(tmp_path / "small.gds", {"small": CLEAN})
    for name in (REPORT, "drc_small.lyrdb"):
        (tmp_path / name).write_text("rules_checked 9\nrules_broken 0\nviolations 0\n")
    return tmp_path


def _check(
    folder: Path, pdk: PDKConfig, top: str = "small", **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run the script beside the masks."""
    script = SignoffGenerator.generate_drc_script(pdk, DesignParams(top_module=top))
    (folder / "drc_check.py").write_text(script, encoding="utf-8")
    kept = {name: value for name, value in os.environ.items() if name != "THREADS"}
    return subprocess.run(
        [sys.executable, "drc_check.py"],
        cwd=folder,
        env={**kept, "PDK_ROOT": str(folder), **environment},
        capture_output=True,
        text=True,
        timeout=time_limit(900),
    )


def _refused(folder: Path, done: subprocess.CompletedProcess[str], reason: str) -> None:
    """Expect an error that gives the reason, and no report, not even an older one."""
    assert done.returncode == 1, done.stdout
    assert done.stderr.splitlines()[-1].startswith(f"error: {reason}"), done.stderr
    assert not (folder / REPORT).exists()


@needs_klayout
class TestCheck:
    """The report says what the deck found."""

    def test_clean_masks_pass(self, folder: Path) -> None:
        """Count the rules and name the files that were used."""
        done = _check(folder, _process(RULES))
        assert done.returncode == 0, done.stdout + done.stderr
        report = (folder / REPORT).read_text(encoding="utf-8")
        assert report.splitlines() == [
            "rules_checked 3",
            "rules_broken 0",
            "violations 0",
            "masks_sha256 " + hashlib.sha256((folder / "small.gds").read_bytes()).hexdigest(),
            "deck_sha256 " + hashlib.sha256(DECK.encode()).hexdigest(),
            "left_out the coverage of the chip",
        ]
        assert SignoffGenerator.evaluate_drc_report(report).passed
        assert SignoffGenerator.drc_violations(report) == []

    def test_every_broken_rule_is_counted(self, folder: Path) -> None:
        """Two narrow wires break one rule twice, a narrow cut another one once."""
        faults = [((13, 0), (at, 0, at + 195, 2000)) for at in (1000, 2000)]
        write_masks(
            folder / "small.gds", {"small": [*CLEAN, *faults, ((12, 0), (0, 500, 95, 600))]}
        )
        done = _check(folder, _process(RULES))
        assert done.returncode == 1
        assert done.stderr == "error: 3 violations of C.1, W.1\n"
        report = (folder / REPORT).read_text(encoding="utf-8")
        assert report.splitlines()[:5] == [
            "rules_checked 3",
            "rules_broken 2",
            "violations 3",
            "violation C.1 1",
            "violation W.1 2",
        ]
        verdict = SignoffGenerator.evaluate_drc_report(report)
        assert (verdict.passed, verdict.metric) == (False, 3.0)
        assert SignoffGenerator.drc_violations(report) == [
            DRCViolation("C.1", 1),
            DRCViolation("W.1", 2),
        ]

    @pytest.mark.parametrize("asked", ["3", "max", None])
    def test_the_threads_can_be_limited(self, folder: Path, asked: str | None) -> None:
        """Without a limit, or with ``max`` as for the router, all processors are used."""
        used = asked if asked == "3" else str(os.cpu_count())
        done = _check(folder, _process(RULES), **({"THREADS": asked} if asked else {}))
        assert done.returncode == 0, done.stdout + done.stderr
        assert f"threads {used}\n" in done.stdout


@needs_klayout
class TestNoCheck:
    """A check that did not happen, or not whole, does not look like a clean one."""

    def test_the_deck_ends_with_an_error(self, folder: Path) -> None:
        """KLayout may leave a report without a violation behind."""
        rules = replace(RULES, settings=(*RULES.settings, ("broken", "1")))
        _refused(
            folder,
            _check(folder, _process(rules)),
            "the rule deck ended with 1, so the masks are not checked",
        )

    @pytest.mark.parametrize(
        ("switched_on", "skipped"), [((("wires", "true"),), "C.1"), ((), "W.1, C.1")]
    )
    def test_a_group_of_rules_is_left_out(
        self, folder: Path, switched_on: tuple[tuple[str, str], ...], skipped: str
    ) -> None:
        """A deck does not complain about a setting that is absent or has another name."""
        done = _check(folder, _process(replace(RULES, settings=switched_on)))
        _refused(folder, done, f"the rule deck did not check {skipped}")

    def test_no_rule_is_checked_at_all(self, folder: Path) -> None:
        """An empty report is refused even when the process names no rule to expect."""
        done = _check(folder, _process(replace(RULES, settings=(), expected_rules=())))
        _refused(folder, done, "the rule deck did not check any rule")

    def test_the_deck_writes_its_report_elsewhere(self, folder: Path) -> None:
        """The older report under the expected name is not read instead."""
        rules = replace(RULES, report_setting="result", settings=(*RULES.settings, ("report", "o")))
        _refused(folder, _check(folder, _process(rules)), "the rule deck wrote no report")

    def test_the_deck_checks_another_cell(self, folder: Path) -> None:
        """A cell of the masks may be clean while the design is not."""
        write_masks(folder / "small.gds", {"small": CLEAN, "part": CLEAN})
        rules = replace(RULES, top_setting="unused", settings=(*RULES.settings, ("cell", "part")))
        _refused(folder, _check(folder, _process(rules)), "the rule deck checked the cell part")

    def test_the_masks_lack_the_design(self, folder: Path) -> None:
        """The deck finds no cell of this name and ends with an error."""
        write_masks(folder / "small.gds", {"other": CLEAN})
        _refused(folder, _check(folder, _process(RULES)), "the rule deck ended with 1")

    def test_the_report_is_cut_off(self, folder: Path) -> None:
        """Only a report that can be read to its end counts."""
        with open(folder / "rules.drc", "a", encoding="utf-8") as deck:
            deck.write("at_exit { File.truncate($report, 200) }\n")
        done = _check(folder, _process(RULES))
        _refused(folder, done, "the report of the rule deck is damaged: ")

    @pytest.mark.parametrize("unit_um", [0.005, 0.0005])
    def test_masks_in_another_unit(self, folder: Path, unit_um: float) -> None:
        """A limit between two steps of the unit would be rounded."""
        write_masks(folder / "small.gds", {"small": CLEAN}, unit_um)
        done = _check(folder, _process(RULES))
        _refused(
            folder,
            done,
            f"small.gds is drawn in steps of {unit_um * 1000:g} nm, the rules are written for 1 nm",
        )


@pytest.mark.parametrize("name", ["small.gds", "rules.drc"])
def test_an_absent_file_is_named(folder: Path, name: str) -> None:
    """The report of an older run does not stay behind as the result."""
    (folder / name).unlink()
    _refused(folder, _check(folder, _process(RULES)), f"there is no file {folder / name}")


@pytest.mark.parametrize(
    "content", [b"", b"not a layout", bytes(64), bytes(3), b"\0\x14\3\5" + bytes(8)]
)
def test_a_file_that_holds_no_masks_is_refused(folder: Path, content: bytes) -> None:
    """The search for the unit ends at the first record that cannot be one."""
    (folder / "small.gds").write_bytes(content)
    done = _check(folder, _process(RULES))
    _refused(folder, done, f"{folder / 'small.gds'} is not a GDSII file")


def test_an_absent_klayout_is_named(folder: Path) -> None:
    """Without the tool there is no result."""
    _refused(folder, _check(folder, _process(RULES), PATH=str(folder)), "klayout is not installed")


@pytest.mark.parametrize("process", [PDKType.TSMC28, PDKType.INTEL16, PDKType.CUSTOM])
def test_a_process_without_rules_is_refused(tmp_path: Path, process: PDKType) -> None:
    """A script that does nothing must not end like one that found no fault."""
    done = _check(tmp_path, PDKConfig.from_pdk_type(process))
    assert done.returncode == 1
    assert done.stderr == (
        f"error: the process {process.value} states no rule deck;"
        " check the masks with the tools of its vendor\n"
    )


def test_layout_rules_without_a_deck_are_refused(tmp_path: Path) -> None:
    """A process may be laid out here and be checked elsewhere."""
    done = _check(tmp_path, _process(None))
    assert done.returncode == 1
    assert "the process custom states no rule deck" in done.stderr


#: Narrowest wire and gap of the first metal in nanometres, with its layer: rules m1.1 and
#: m1.2 of SKY130, M1.1 and M1.2a of GF180MCU.
_FIRST_METAL = {
    PDKType.SKY130: ((68, 20), 140, ("m1.1", "m1.2")),
    PDKType.GF180MCU: ((34, 0), 230, ("M1.1", "M1.2a")),
}


@pytest.mark.parametrize("step", [-5, 0, 5])
@pytest.mark.parametrize("process", list(_FIRST_METAL), ids=lambda process: process.value)
def test_the_rules_of_a_process_at_their_limit(tmp_path: Path, process: PDKType, step: int) -> None:
    """One grid step below the limit breaks both rules once, the limit itself does not."""
    if reason := rules_missing_here(process):
        pytest.skip(reason)
    pdk = PDKConfig.from_pdk_type(process).with_pdk_root(os.environ["PDK_ROOT"])
    layer, limit, rules = _FIRST_METAL[process]
    size = limit + step
    write_masks(
        tmp_path / "small.gds",
        {
            "small": [
                (layer, (0, 0, size, 3000)),
                (layer, (5000, 0, 5500, 3000)),
                (layer, (5500 + size, 0, 6000 + size, 3000)),
            ]
        },
    )
    done = _check(tmp_path, pdk)
    report = (tmp_path / REPORT).read_text(encoding="utf-8")
    expected = [DRCViolation(rule, 1) for rule in rules] if step < 0 else []
    assert SignoffGenerator.drc_violations(report) == expected
    assert done.returncode == (1 if expected else 0)
    assert int(report.split()[1]) > 200


@pytest.mark.parametrize("step", [-5, 0])
@pytest.mark.parametrize("process", list(_FIRST_METAL), ids=lambda process: process.value)
def test_the_closed_gaps_of_a_process_are_those_of_its_rules(
    tmp_path: Path, process: PDKType, step: int
) -> None:
    """Every stated limit is the one of the deck: one grid step less breaks a rule."""
    if reason := rules_missing_here(process):
        pytest.skip(reason)
    pdk = PDKConfig.from_pdk_type(process).with_pdk_root(os.environ["PDK_ROOT"])
    assert pdk.physical_rules is not None
    gaps = pdk.physical_rules.closed_gaps
    assert [gap.layer for gap in gaps] == ([(95, 20)] if process is PDKType.SKY130 else [])
    for gap in gaps:
        size = round(gap.below_um * 1000) + step
        shapes = [(gap.layer, (0, 0, 500, 500)), (gap.layer, (500 + size, 0, 1000 + size, 500))]
        write_masks(tmp_path / "small.gds", {"small": shapes})
        done = _check(tmp_path, pdk)
        found = SignoffGenerator.drc_violations((tmp_path / REPORT).read_text(encoding="utf-8"))
        assert found == ([DRCViolation("npc.2", 1)] if step else []), done.stdout


@pytest.mark.parametrize(
    ("left", "width_nm", "right"),
    [("decap_12", 5520, "and2_0"), ("o21ai_0", 1840, "and2_0"), ("a21boi_0", 2760, "conb_1")],
)
def test_neighbours_whose_cuts_are_too_near_pass_the_rules(
    tmp_path: Path, left: str, width_nm: int, right: str
) -> None:
    """Two cells of the library that break a rule side by side keep it in the written masks."""
    if reason := rules_missing_here(PDKType.SKY130):
        pytest.skip(reason)
    pdk = PDKConfig.from_pdk_type(PDKType.SKY130).with_pdk_root(os.environ["PDK_ROOT"])
    assert pdk.physical_rules is not None
    (tmp_path / "pair_final.def").write_text(
        f"""\
VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN pair ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( {width_nm + 2300} 2720 ) ;
COMPONENTS 2 ;
- u1 sky130_fd_sc_hd__{left} + PLACED ( 0 0 ) N ;
- u2 sky130_fd_sc_hd__{right} + PLACED ( {width_nm} 0 ) N ;
END COMPONENTS
END DESIGN
""",
        encoding="utf-8",
    )
    found = {}
    for gaps in (pdk.physical_rules.closed_gaps, ()):
        rules = replace(pdk.physical_rules, closed_gaps=gaps)
        process = replace(pdk, physical_rules=rules)
        script = GDSIIExporter.generate(process, DesignParams(top_module="pair"))
        written = subprocess.run(
            ["bash", "-c", script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=time_limit(120),
        )
        assert written.returncode == 0, written.stdout + written.stderr
        _check(tmp_path, process, top="pair")
        report = (tmp_path / "drc_pair.txt").read_text(encoding="utf-8")
        broken = SignoffGenerator.drc_violations(report)
        found[bool(gaps)] = [violation.rule_name for violation in broken]
    assert found == {True: [], False: ["npc.2"]}
