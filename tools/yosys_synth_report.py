# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Yosys resource table and report validation

"""Count measured Xilinx primitives and distinguish skipped, failed and expired designs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from tools.json_sidecar import write_with_sidecar
from tools.yosys_synth_targets import PARAMETERS, SHD_NETWORK, configuration

TARGET = "Xilinx 7-series (synth_xilinx -flatten)"
MISSING_CONVERTER = "needs sv2v for SV features"
_CELL_TOTAL = re.compile(r"(?m)^[ \t]*(?:Number of cells:[ \t]*(\d+)|(\d+)[ \t]+cells)[ \t]*$")


def final_cell_count(text: str) -> int | None:
    """Read the whole design's cell count from the final Yosys statistics.

    Parameters
    ----------
    text : str
        Output of a synthesis ending with the stat command.

    Returns
    -------
    int | None
        The total for the design, or None when the final table is absent.
        In a hierarchy the design total follows all the module totals.
    """
    _, marker, block = text.rpartition("Printing statistics.")
    if not marker:
        return None
    table = block.rsplit("===", 1)[-1]
    total = _CELL_TOTAL.search(table)
    return int(total[1] or total[2]) if total else None


@dataclass
class SynthResult:
    """Measured FPGA resources and native synthesis completion for one top."""

    module: str
    luts: int
    ffs: int
    bram: int
    dsp: int
    ok: bool
    error: str = ""
    network_sha256: str = ""

    @property
    def settings(self) -> dict[str, object]:
        """Associate a successful trained mapping with the exact ROM input bytes."""
        settings = configuration(self.module)
        if self.ok and self.network_sha256:
            settings["network_sha256"] = self.network_sha256
        return settings

    @property
    def status(self) -> str:
        """Return the completion state shown by the console and Markdown report."""
        if self.ok:
            return "OK"
        if isinstance(self, SynthTimeout):
            return "TIMEOUT"
        return "SKIP" if self.error == MISSING_CONVERTER else "ERROR"

    @classmethod
    def from_stat(cls, module: str, text: str) -> SynthResult:
        """Require a complete final cell table for the requested flattened design.

        Parameters
        ----------
        module : str
            The exact design passed to the synthesis command.
        text : str
            Text written by the final Yosys stat command.

        Returns
        -------
        SynthResult
            Counts if all native cells are accounted for, otherwise a failed row.
            Clock wires can use only I/O buffers and still be valid designs.
        """
        _, marker, block = text.rpartition("Printing statistics.")
        total = _CELL_TOTAL.search(block)
        names = re.findall(r"(?m)^=== (.+) ===[ \t]*$", block)
        if module in PARAMETERS:
            # A top specialised with chparam can have a Yosys-generated name.
            names = [re.sub(r"^\$paramod\$[a-f0-9]{40}\\", "", name) for name in names]
        if not marker or names != [module] or total is None:
            return cls(module, 0, 0, 0, 0, False, "Missing synthesis statistics for this top")
        expected = int(total[1] or total[2])
        cells = _cell_rows(block[total.end() :])
        if expected == 0 or sum(n for _, n in cells) != expected:
            return cls(module, 0, 0, 0, 0, False, "Incomplete synthesis statistics")
        counts = parse_stat_output(text)
        row = cls(module, counts["luts"], counts["ffs"], counts["bram"], counts["dsp"], True)
        if not _consistent_counts(row):
            return cls(module, 0, 0, 0, 0, False, "No mapped resources in synthesis statistics")
        return row


class SynthTimeout(SynthResult):
    """A started synthesis that exhausted its time limit."""


def _consistent_counts(row: SynthResult) -> bool:
    """Only clock pass-throughs can succeed with no LUTs, flops, BRAM or DSPs."""
    counts = (row.luts, row.ffs, row.bram, row.dsp)
    if not all(type(value) is int and value >= 0 for value in counts):
        return False
    if not row.ok:
        return not any(counts)
    return any(counts) or row.module in {"OPENROAD_CLKGATE", "sc_cg"}


def _cell_rows(table: str) -> list[tuple[str, int]]:
    """Read either native cell row order, ignoring headings and totals."""
    rows: list[tuple[str, int]] = []
    for line in table.splitlines():
        m = re.match(r"\s*(?P<cell>\S+)\s+(?P<count>\d+)\s*$", line)
        if m is None:
            m = re.match(r"\s*(?P<count>\d+)\s+(?P<cell>\S+)\s*$", line)
        if not m:
            continue
        rows.append((m.group("cell"), int(m.group("count"))))
    return rows


def parse_stat_output(text: str) -> dict[str, int]:
    """Extract resources from the last Yosys statistics block.

    Yosys prints intermediate stats during synth_xilinx; only the final
    block (from the explicit ``stat`` command) is authoritative.
    Accept both the cell-first table in Yosys 0.33 and the count-first table
    in the official Yosys 0.70 release.

    Parameters
    ----------
    text : str
        Native Yosys standard output containing intermediate and final tables.

    Returns
    -------
    dict[str, int]
        LUT, flip-flop, block-RAM and DSP totals from the final table.
    """
    blocks = text.split("Printing statistics.")
    if len(blocks) < 2:
        return {"luts": 0, "ffs": 0, "bram": 0, "dsp": 0}
    last_block = blocks[-1]

    counts: dict[str, int] = {"luts": 0, "ffs": 0, "bram": 0, "dsp": 0}
    for cell, n in _cell_rows(last_block):
        if cell in ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6"):
            counts["luts"] += n
        elif cell in ("FDRE", "FDSE", "FDCE", "FDPE"):
            counts["ffs"] += n
        elif cell.startswith("RAMB"):
            counts["bram"] += n
        elif cell.startswith("DSP48"):
            counts["dsp"] += n

    return counts


def exit_code(results: list[SynthResult], *, allow_skips: bool) -> int:
    """Require measured evidence and allow only a missing converter to be skipped.

    Parameters
    ----------
    results : list[SynthResult]
        Results for all selected modules.
    allow_skips : bool
        Accept a partial report when some modules were skipped.

    Returns
    -------
    int
        One for missing evidence, a failed tool or a disallowed skip, otherwise zero.
    """
    measured = any(row.ok for row in results)
    accepted = all(row.ok or (allow_skips and row.status == "SKIP") for row in results)
    return 0 if measured and accepted else 1


def format_markdown(results: list[SynthResult]) -> str:
    """Format resource counts and native failures as a Markdown table.

    Parameters
    ----------
    results : list[SynthResult]
        Ordered synthesis results, including any failed module.

    Returns
    -------
    str
        Table retaining each module's counts and completion status.
    """
    lines = [
        "| Module | LUTs | FFs | BRAM | DSP | Status |",
        "|--------|-----:|----:|-----:|----:|--------|",
    ]
    for r in results:
        reason = r.error.replace("\n", " ").replace("|", "\\|")
        status = r.status if r.ok else f"{r.status}: {reason}"
        lines.append(f"| `{r.module}` | {r.luts} | {r.ffs} | {r.bram} | {r.dsp} | {status} |")
    for row in results:
        settings = row.settings
        if settings:
            lines.append(f"\n`{row.module}` uses `{_describe(settings)}`.")
    return "\n".join(lines)


def _describe(settings: dict[str, object]) -> str:
    """Render the parameters of a measured top outside the resource table."""
    parameters = settings.get("parameters")
    if isinstance(parameters, dict):
        return " ".join(f"{key}={value}" for key, value in parameters.items())
    return " ".join(f"{key}={value}" for key, value in settings.items())


def _encode_row(row: SynthResult) -> dict[str, object]:
    """Keep the existing fields for default designs and identify any overrides."""
    result = asdict(row)
    del result["network_sha256"]
    settings = row.settings
    if settings:
        result["configuration"] = settings
    return result


@dataclass
class SynthesisReport:
    """Ordered native measurements and the two tools that produced them."""

    yosys_version: str
    sv2v_version: str
    modules: list[SynthResult]

    def write(self, destination: Path) -> None:
        """Write a full or partial resource report with its ownership file.

        Parameters
        ----------
        destination : Path
            Output file whose parent may need creating.
        """
        payload = {
            "tool": "yosys",
            "yosys_version": self.yosys_version,
            "sv2v_version": self.sv2v_version,
            "target": TARGET,
            "modules": [_encode_row(row) for row in self.modules],
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_with_sidecar(
            destination, json.dumps(payload, indent=2) + "\n", "Xilinx 7-series synthesis results"
        )


def _decode_row(raw: object) -> SynthResult:
    """Reject invalid resource types and inconsistent completion information."""
    keys = {"module", "luts", "ffs", "bram", "dsp", "ok", "error"}
    if not isinstance(raw, dict) or set(raw) - {"configuration"} != keys:
        raise ValueError("invalid resource row")
    item = raw.copy()
    settings = item.pop("configuration", {})
    row = SynthResult(**item)
    if not isinstance(row.module, str) or not isinstance(row.error, str):
        raise ValueError("invalid module name or diagnostic")
    if not isinstance(row.ok, bool) or row.ok == bool(row.error):
        raise ValueError("inconsistent synthesis status")
    if not _consistent_counts(row):
        raise ValueError("invalid resource counts")
    if row.module == "sc_shd_int_core" and row.ok:
        fixture = Path(__file__).resolve().parents[1] / SHD_NETWORK
        row.network_sha256 = hashlib.sha256(fixture.read_bytes()).hexdigest()
    # JSON booleans must not compare equal to integer hardware parameters.
    if json.dumps(settings, sort_keys=True) != json.dumps(row.settings, sort_keys=True):
        raise ValueError(f"unexpected configuration for {row.module}")
    if row.error.startswith("synthesis timed out ("):
        return SynthTimeout(**item)
    return row


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous keys in the report, module rows and nested configuration."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _read_report(path: Path) -> SynthesisReport:
    """Parse a native shard file and check the target and tool identities."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error
    if not isinstance(data, dict) or data.get("tool") != "yosys" or data.get("target") != TARGET:
        raise ValueError(f"unexpected tool or target in {path.name}")
    yosys = data.get("yosys_version")
    converter = data.get("sv2v_version")
    rows = data.get("modules")
    if not isinstance(yosys, str) or not yosys.strip() or not isinstance(converter, str):
        raise ValueError(f"invalid tool versions in {path.name}")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"empty or invalid module list in {path.name}")
    modules = []
    for index, raw in enumerate(rows, 1):
        try:
            modules.append(_decode_row(raw))
        except ValueError as error:
            raise ValueError(f"{path.name}, row {index}: {error}") from error
    return SynthesisReport(yosys, converter, modules)


def merge_reports(parts: dict[Path, list[str]], expected: list[str]) -> SynthesisReport:
    """Reassemble the inventory without trusting file order or accepting partial evidence.

    Parameters
    ----------
    parts : dict[Path, list[str]]
        Each worker file and the ordered list of modules assigned to it.
    expected : list[str]
        Registered synthesis tops in canonical order.

    Returns
    -------
    SynthesisReport
        Every requested top exactly once, preserving failures and tool versions.

    Raises
    ------
    ValueError
        The inputs disagree or cannot account for the selected inventory.
    """
    found: dict[str, SynthResult] = {}
    versions: tuple[str, str] | None = None
    for path, assigned in parts.items():
        report = _read_report(path)
        pair = (report.yosys_version, report.sv2v_version)
        if versions is not None and versions != pair:
            raise ValueError(f"inconsistent tool versions in {path.name}")
        versions = pair
        if [row.module for row in report.modules] != assigned:
            raise ValueError(f"wrong module inventory in {path.name}, expected {assigned}")
        for row in report.modules:
            if row.module in found:
                raise ValueError(f"duplicate module {row.module!r} in {path.name}")
            found[row.module] = row
    if versions is None or set(expected) != found.keys():
        raise ValueError(f"missing or unexpected results: {sorted(set(expected) ^ found.keys())}")
    return SynthesisReport(*versions, [found[name] for name in expected])
