# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recorded runs of the generated ASIC flow with the real tools

"""Run the generated ASIC flow with the real tools and keep what the run says.

The hosted checks have no OpenROAD, OpenSTA or KLayout. A record names the source, the digest of
every script that ran, the tools, the process files and the results. Without any tool the
scripts can be generated again, and a record of other scripts is refused::

    python -m tools.asic_flow_record --check
    PDK_ROOT=/path/to/pdk python -m tools.asic_flow_record --run sky130 --folder build --threads 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sc_neurocore.asic_flow.asic_flow import (
    ASICFlowGenerator,
    DesignParams,
    IRDropGenerator,
    LECGenerator,
    PDKConfig,
    PDKType,
    SignoffGenerator,
)

REPOSITORY = Path(__file__).resolve().parents[1]
RECORDS = Path("tests/fixtures/asic_flow_runs")
SCHEMA = "sc-neurocore.asic-flow-run.v1"
#: What a run executes or reads, in the order of its use.
SCRIPTS = (
    "Makefile",
    "constraints.sdc",
    "synth.tcl",
    "floorplan.tcl",
    "pnr.tcl",
    "sta.tcl",
    "gdsii_export.sh",
    "drc_check.py",
    "lvs_check.sh",
    "lec.ys",
    "ir_drop.tcl",
)
_VERSIONS = {
    "yosys": ("yosys", "-V"),
    "openroad": ("openroad", "-version"),
    "sta": ("sta", "-version"),
    "klayout": ("klayout", "-v"),
}


@dataclass(frozen=True)
class Case:
    """One design in one process.

    Attributes
    ----------
    process : PDKType
        Process with layout rules.
    source : Path
        Source file of the design, relative to the repository.
    design : DesignParams
        Clock, die and core; its only source file has the name of ``source``.
    """

    process: PDKType
    source: Path
    design: DesignParams


def _neuron(process: PDKType, frequency_mhz: float, side_um: float) -> Case:
    """Describe the leaky integrate-and-fire neuron on a square die."""
    source = Path("hdl/sc_lif_neuron.v")
    return Case(
        process=process,
        source=source,
        design=DesignParams(
            top_module="sc_lif_neuron",
            rtl_files=[source.name],
            target_frequency_mhz=frequency_mhz,
            die_area_um=(0, 0, side_um, side_um),
            core_area_um=(10, 10, side_um - 10, side_um - 10),
            utilisation=0.6,
        ),
    )


CASES: Mapping[str, Case] = {
    "sky130": _neuron(PDKType.SKY130, 40.0, 230.0),
    "gf180mcu": _neuron(PDKType.GF180MCU, 16.0, 500.0),
}


class RunFailed(RuntimeError):
    """A step of the flow ended with an error, so that there is nothing to record."""


def scripts(case: Case) -> dict[str, str]:
    """Return the text of every script that a run of ``case`` uses.

    The process files keep the prefix ``$PDK_ROOT``, so that the text is the same on every
    host.
    """
    pdk = PDKConfig.from_pdk_type(case.process)
    texts = ASICFlowGenerator().generate(pdk, case.design).to_dict()
    texts["lec.ys"] = LECGenerator.generate(case.design, pdk)
    texts["ir_drop.tcl"] = IRDropGenerator.generate(pdk, case.design)
    return {name: texts[name] for name in SCRIPTS}


def _digest(content: bytes) -> str:
    """Return the SHA-256 of some bytes."""
    return hashlib.sha256(content).hexdigest()


def _digests(case: Case) -> dict[str, str]:
    """Return the digest of every script of ``case``."""
    return {name: _digest(text.encode()) for name, text in scripts(case).items()}


def _output(command: Sequence[str]) -> str:
    """Return what a command prints."""
    ended = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True
    )
    return ended.stdout.strip()


def run(case: Case, source: Path, folder: Path, *, threads: int, pdk_root: Path) -> dict[str, Any]:
    """Take a design from its source to the judged layout and describe the run.

    Parameters
    ----------
    case : Case
        The design and its process.
    source : Path
        The source file to copy into ``folder``.
    folder : Path
        Existing directory that receives the scripts and every product.
    threads : int
        Threads of the router.
    pdk_root : Path
        Directory that holds the files of the process.

    Returns
    -------
    dict[str, Any]
        The record, ready for JSON.

    Raises
    ------
    RunFailed
        A tool is missing or a step ended with an error. The logs are in ``folder``.
    """
    missing = [tool for tool in ("make", *_VERSIONS) if shutil.which(tool) is None]
    if missing:
        raise RunFailed(f"{', '.join(missing)} not installed")
    texts = scripts(case)
    shutil.copyfile(source, folder / source.name)
    for name, text in texts.items():
        # Yosys does not read the environment, OpenROAD and OpenSTA do
        ready = text.replace("$PDK_ROOT", str(pdk_root)) if name == "lec.ys" else text
        (folder / name).write_text(ready, encoding="utf-8")
    steps = [
        ["make", "sta", "drc", "lvs", f"THREADS={threads}"],
        ["yosys", "-s", "lec.ys"],
        ["openroad", "-exit", "ir_drop.tcl"],
    ]
    environment = {**os.environ, "PDK_ROOT": str(pdk_root)}
    for number, command in enumerate(steps):
        with open(folder / f"step{number}.log", "wb") as log:
            ended = subprocess.run(
                command,
                cwd=folder,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if ended.returncode:
            raise RunFailed(f"{' '.join(command)} ended with {ended.returncode}; see {log.name}")
    top = case.design.top_module
    named = set(re.findall(r"\$PDK_ROOT/([^\s\"'\]}]+)", "\n".join(texts.values())))
    return {
        "schema": SCHEMA,
        "recorded_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.platform(),
        "tools": {name: _output(command) for name, command in _VERSIONS.items()},
        "process": case.process.value,
        "process_files": {
            name: _digest((pdk_root / name).read_bytes())
            for name in sorted(named)
            if (pdk_root / name).is_file()
        },
        "source": {"path": case.source.as_posix(), "sha256": _digest(source.read_bytes())},
        "scripts": _digests(case),
        "steps": [" ".join(command) for command in steps],
        "broken_routing_rules": (folder / f"route_drc_{top}.rpt")
        .read_text(encoding="utf-8")
        .count("violation type"),
        "timing_report": (folder / f"timing_{top}.txt").read_text(encoding="utf-8").splitlines(),
        "supply_report": (folder / f"ir_drop_{top}.txt").read_text(encoding="utf-8").splitlines(),
        "rules_report": (folder / f"drc_{top}.txt").read_text(encoding="utf-8").splitlines(),
        "circuits_report": (folder / f"lvs_{top}.txt").read_text(encoding="utf-8").splitlines(),
    }


def problems(record: Mapping[str, Any], case: Case, repository: Path = REPOSITORY) -> list[str]:
    """Say what keeps a record from being evidence for the scripts of today.

    Parameters
    ----------
    record : Mapping[str, Any]
        A record that ``run`` returned.
    case : Case
        The design and process that it should describe.
    repository : Path, default=REPOSITORY
        Checkout that holds the source.

    Returns
    -------
    list[str]
        One sentence for each problem; empty for a record that holds.
    """
    if record.get("schema") != SCHEMA:
        return [f"the record does not follow {SCHEMA}"]
    found = []
    if record["process"] != case.process.value:
        found.append(f"it ran in the process {record['process']}")
    source = {
        "path": case.source.as_posix(),
        "sha256": _digest((repository / case.source).read_bytes()),
    }
    if record["source"] != source:
        found.append(f"{case.source} is not the source that ran")
    recorded = record["scripts"]
    found += [
        f"{name} is not the script that ran"
        for name, digest in _digests(case).items()
        if recorded.get(name) != digest
    ]
    if record["broken_routing_rules"]:
        found.append(f"the routing breaks {record['broken_routing_rules']} rules")
    timing = SignoffGenerator.evaluate_timing_report(
        "\n".join(record["timing_report"]), case.design.clock_period_ns
    )
    if not timing.passed:
        found.append(f"the timing is not met: {timing.details}")
    supply = IRDropGenerator.evaluate_report("\n".join(record["supply_report"]))
    if not supply.passed:
        found.append(f"a cell lacks its voltage: {supply.details}")
    rules = SignoffGenerator.evaluate_drc_report("\n".join(record["rules_report"]))
    if not rules.passed:
        found.append(f"the masks break the rules of the process: {rules.details}")
    circuits = SignoffGenerator.evaluate_lvs_report("\n".join(record["circuits_report"]))
    if not circuits.passed:
        found.append(f"the masks hold another circuit: {circuits.details}")
    return found


def check(repository: Path = REPOSITORY) -> list[str]:
    """Return the problems of the stored record of every case."""
    found = []
    for name, case in CASES.items():
        path = repository / RECORDS / f"{name}.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            found += [f"{path.name}: {problem}" for problem in problems(record, case, repository)]
        else:
            found.append(f"{path.name}: there is no record")
    return found


def main(arguments: Sequence[str] | None = None) -> int:
    """Check the stored records, or run one case and print its record."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="judge the stored records")
    action.add_argument("--run", choices=sorted(CASES), help="run one case with the real tools")
    parser.add_argument("--folder", type=Path, help="empty directory for the products of a run")
    parser.add_argument("--threads", type=int, default=4, help="threads of the router")
    options = parser.parse_args(arguments)
    if options.check:
        found = check()
        print("\n".join(found) or f"asic-flow-record: {len(CASES)} records hold")
        return 1 if found else 0
    if options.folder is None or "PDK_ROOT" not in os.environ:
        parser.error("a run needs --folder and the variable PDK_ROOT")
    case = CASES[options.run]
    try:
        record = run(
            case,
            REPOSITORY / case.source,
            options.folder,
            threads=options.threads,
            pdk_root=Path(os.environ["PDK_ROOT"]),
        )
    except RunFailed as failure:
        print(failure, file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
