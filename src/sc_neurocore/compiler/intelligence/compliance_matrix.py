# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Compliance matrix checklist generator

"""Engineering safety-compliance checklist generator for DO-254, IEC 61508, and ISO 26262.

This module produces a self-assessed engineering checklist mapping named
artefacts to standard clauses. No clause is marked ``"covered"`` or
``"partial"`` without corresponding evidence flags, and when ``artefact_dir``
is supplied every required artefact file must exist as a non-empty regular file
on disk. Output is not a formal certification or tool-qualification artefact.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from sc_neurocore.hdl_gen._ident import sanitize_ident

SUPPORTED_STANDARDS: Final[tuple[str, ...]] = ("DO-254", "IEC 61508", "ISO 26262")
_SUPPORTED_STANDARD_SET: Final[frozenset[str]] = frozenset(SUPPORTED_STANDARDS)


@dataclass(frozen=True)
class ComplianceEntry:
    """Single safety-checklist requirement mapping.

    Attributes
    ----------
    req_id : str
        Requirement identifier.
    standard : str
        Safety standard name.
    description : str
        Requirement description.
    verification : str
        Expected verification artefact or method.
    status : str
        ``"covered"``, ``"partial"``, or ``"gap"``.
    artefact : str
        Expected artefact filename(s) providing evidence.
    """

    req_id: str
    standard: str
    description: str
    verification: str
    status: str
    artefact: str


def _evidence_present(flag: bool, filename: str, artefact_dir: Path | None) -> bool:
    """Return whether a declared artefact is flagged and, if checked on disk, non-empty.

    Parameters
    ----------
    flag : bool
        Caller-declared boolean indicating the artefact was generated.
    filename : str
        Expected artefact filename relative to ``artefact_dir``.
    artefact_dir : Path or None
        Optional directory whose real non-empty regular files are verified.

    Returns
    -------
    bool
        ``True`` only when ``flag`` is ``True`` and either ``artefact_dir`` is
        omitted or ``artefact_dir / filename`` exists as a non-empty regular
        file.
    """
    if not flag:
        return False
    if artefact_dir is None:
        return True
    candidate = artefact_dir / filename
    return candidate.is_file() and candidate.stat().st_size > 0


def _pair_status(first: bool, second: bool) -> str:
    """Combine two independent artefact checks into ``covered``, ``partial``, or ``gap``.

    Parameters
    ----------
    first : bool
        Whether the first required artefact is present.
    second : bool
        Whether the second required artefact is present.

    Returns
    -------
    str
        ``"covered"`` if both are present, ``"partial"`` if exactly one is
        present, and ``"gap"`` if neither is present.
    """
    if first and second:
        return "covered"
    if first or second:
        return "partial"
    return "gap"


def generate_compliance_matrix(
    module_name: str,
    *,
    standards: Sequence[str] | None = None,
    has_tmr: bool = False,
    has_checksum: bool = False,
    has_sva: bool = False,
    has_provenance: bool = False,
    has_compilation_summary: bool = False,
    has_comparison_report: bool = False,
    artefact_dir: Path | str | None = None,
) -> list[ComplianceEntry]:
    """Generate an engineering safety-compliance checklist for a module.

    Every entry defaults to ``"gap"`` unless its corresponding evidence flag is
    set to ``True`` (and, when ``artefact_dir`` is provided, the named artefact
    file exists as a non-empty regular file inside ``artefact_dir``).

    Parameters
    ----------
    module_name : str
        Module name used to construct expected artefact filenames.
    standards : sequence of str, optional
        Subset of ``("DO-254", "IEC 61508", "ISO 26262")``. Defaults to all
        three standards.
    has_tmr : bool, default=False
        Whether a TMR wrapper artefact (``<module>_tmr.v``) has been generated.
    has_checksum : bool, default=False
        Whether a checksum artefact (``<module>_checksum.v``) has been
        generated.
    has_sva : bool, default=False
        Whether SystemVerilog assertions (``<module>_sva.sv``) have been
        generated.
    has_provenance : bool, default=False
        Whether a provenance chain (``<module>_provenance.json``) has been
        generated.
    has_compilation_summary : bool, default=False
        Whether a compilation summary report
        (``<module>_compilation_summary.md``) has been generated.
    has_comparison_report : bool, default=False
        Whether a multi-target comparison report (``<module>_comparison.md``)
        has been generated.
    artefact_dir : Path or str, optional
        Optional directory on disk. When provided, each flagged artefact must
        exist as a non-empty regular file inside this directory before the
        corresponding entry can be marked ``"covered"`` or ``"partial"``.

    Returns
    -------
    list of ComplianceEntry
        Checklist entries in standard order.

    Raises
    ------
    ValueError
        If ``standards`` contains an unsupported standard name.
    """
    module_name = sanitize_ident(module_name, "module name")
    selected = SUPPORTED_STANDARDS if standards is None else tuple(standards)
    unknown = [name for name in selected if name not in _SUPPORTED_STANDARD_SET]
    if unknown:
        raise ValueError(
            f"Unsupported compliance standard(s): {unknown!r}; "
            f"expected a subset of {SUPPORTED_STANDARDS!r}"
        )

    base_dir = None if artefact_dir is None else Path(artefact_dir)
    summary_file = f"{module_name}_compilation_summary.md"
    provenance_file = f"{module_name}_provenance.json"
    tmr_file = f"{module_name}_tmr.v"
    sva_file = f"{module_name}_sva.sv"
    checksum_file = f"{module_name}_checksum.v"
    comparison_file = f"{module_name}_comparison.md"

    summary_ok = _evidence_present(has_compilation_summary, summary_file, base_dir)
    provenance_ok = _evidence_present(has_provenance, provenance_file, base_dir)
    tmr_ok = _evidence_present(has_tmr, tmr_file, base_dir)
    sva_ok = _evidence_present(has_sva, sva_file, base_dir)
    checksum_ok = _evidence_present(has_checksum, checksum_file, base_dir)
    comparison_ok = _evidence_present(has_comparison_report, comparison_file, base_dir)

    entries: list[ComplianceEntry] = []

    if "DO-254" in selected:
        entries.extend(
            [
                ComplianceEntry(
                    "DO254-1",
                    "DO-254",
                    "Design assurance level assignment",
                    "Compilation summary report",
                    "covered" if summary_ok else "gap",
                    summary_file,
                ),
                ComplianceEntry(
                    "DO254-2",
                    "DO-254",
                    "Requirement traceability",
                    "Provenance chain",
                    "covered" if provenance_ok else "gap",
                    provenance_file,
                ),
                ComplianceEntry(
                    "DO254-3",
                    "DO-254",
                    "SEU mitigation",
                    "TMR wrapper with majority voter",
                    "covered" if tmr_ok else "gap",
                    tmr_file,
                ),
                ComplianceEntry(
                    "DO254-4",
                    "DO-254",
                    "Formal verification",
                    "SVA assertions + SymbiYosys proof",
                    "covered" if sva_ok else "gap",
                    sva_file,
                ),
                ComplianceEntry(
                    "DO254-5",
                    "DO-254",
                    "Configuration control",
                    "Model checksum (SHA-256)",
                    "covered" if checksum_ok else "gap",
                    checksum_file,
                ),
            ]
        )

    if "IEC 61508" in selected:
        entries.extend(
            [
                ComplianceEntry(
                    "IEC61508-1",
                    "IEC 61508",
                    "SIL determination",
                    "Compilation summary + resource estimation",
                    "covered" if summary_ok else "gap",
                    summary_file,
                ),
                ComplianceEntry(
                    "IEC61508-2",
                    "IEC 61508",
                    "Diagnostic coverage",
                    "TMR + checksum",
                    _pair_status(tmr_ok, checksum_ok),
                    f"{tmr_file}, {checksum_file}",
                ),
            ]
        )

    if "ISO 26262" in selected:
        entries.extend(
            [
                ComplianceEntry(
                    "ISO26262-1",
                    "ISO 26262",
                    "ASIL decomposition",
                    "Multi-target comparison report",
                    "covered" if comparison_ok else "gap",
                    comparison_file,
                ),
                ComplianceEntry(
                    "ISO26262-2",
                    "ISO 26262",
                    "Fault injection",
                    "Weight noise injection + TMR",
                    "covered" if tmr_ok else "gap",
                    tmr_file,
                ),
            ]
        )

    return entries


def format_compliance_report(entries: Sequence[ComplianceEntry]) -> str:
    """Format a compliance checklist as Markdown with an explicit scope disclaimer.

    Parameters
    ----------
    entries : sequence of ComplianceEntry
        Checklist entries produced by :func:`generate_compliance_matrix`.

    Returns
    -------
    str
        Markdown report containing a self-assessment disclaimer and table.
    """
    lines = [
        "# SC-NeuroCore Safety Compliance Matrix",
        "",
        "> Self-assessed engineering checklist only; this report is not a formal "
        "DO-254, IEC 61508, or ISO 26262 certification or tool-qualification artefact.",
        "",
        "| ID | Standard | Requirement | Verification | Status | Artefact |",
        "|-----|----------|-------------|-------------|--------|----------|",
    ]
    for entry in entries:
        status_icon = {"covered": "✅", "partial": "⚠️", "gap": "❌"}.get(entry.status, "?")
        lines.append(
            f"| {entry.req_id} | {entry.standard} | {entry.description} "
            f"| {entry.verification} | {status_icon} {entry.status} | {entry.artefact} |"
        )
    return "\n".join(lines)
