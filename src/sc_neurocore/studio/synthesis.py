# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Synthesis Dashboard backend for Studio

"""Run bounded FPGA toolchains and count what they produce.

The registered target profiles live in :mod:`sc_neurocore.studio.synthesis_profiles` and the
judgement of whether a design fits its device in :mod:`sc_neurocore.studio.synthesis_capacity`;
this module re-exports their public names as the same objects.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import errno
import hashlib
from math import ceil
from typing import Any
import json
import os
import re
import shutil
import stat
import subprocess  # nosec B404
import tempfile
from pathlib import Path

from sc_neurocore.studio.compile_traceability import validated_cosim_trace_digest
from sc_neurocore.studio.setting_limits import require_address_space, require_duration
from sc_neurocore.studio.synthesis_capacity import (
    capacity_device_name as capacity_device_name,
    capacity_sentence as capacity_sentence,
    capacity_verdict as capacity_verdict,
)
from sc_neurocore.studio.synthesis_cell_costs import cell_cost as cell_cost

from sc_neurocore.studio.synthesis_profiles import (
    _TARGETS,
    _DEVICE_CAPACITY,
    _CAPACITY_DEVICE,
    SynthesisTargetProfile as SynthesisTargetProfile,
    synthesis_target_profiles as synthesis_target_profiles,
)

from sc_neurocore.studio.synthesis_provenance import (
    ToolStatusMap,
    build_synthesis_target_provenance,
    build_synthesis_target_provenance_matrix,
)

_EDA_TOOL_ALLOWLIST = frozenset({"yosys", "nextpnr-ice40", "nextpnr-ecp5", "firtool"})
_MAX_TERMINAL_ARTIFACT_BYTES = 16 * 1024 * 1024
_PNR_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_PNR_MAX_RELATIVE_PATH_LENGTH = 512
_PNR_MAX_PATH_SEGMENTS = 16


@dataclass(frozen=True, slots=True)
class EdaProcessLimits:
    """Optional process resource limits for external Studio EDA commands.

    Parameters
    ----------
    cpu_seconds:
        Maximum CPU seconds allowed for the child process on hosts that expose
        POSIX ``RLIMIT_CPU``. ``None`` leaves CPU accounting to the existing
        wall-clock timeout.
    address_space_bytes:
        Maximum address space bytes allowed for the child process on hosts that
        expose POSIX ``RLIMIT_AS``. ``None`` leaves memory unconstrained by this
        helper.
    """

    cpu_seconds: float | None = None
    address_space_bytes: int | None = None

    def __post_init__(self) -> None:
        """Refuse a configured ceiling that the child process could not be given."""
        if self.cpu_seconds is not None:
            require_duration(self.cpu_seconds, "EDA process CPU limit")
        if self.address_space_bytes is not None:
            require_address_space(self.address_space_bytes, "EDA process memory limit")


@dataclass(frozen=True, slots=True)
class SynthesisTerminalExecution:
    """Public terminal report plus private implementation artifacts."""

    netlist_json: bytes | None
    report: dict[str, Any]
    routed_design: bytes | None


def _resolve_eda_tool(name: str) -> str | None:
    """Resolve an allowlisted EDA executable to an absolute path."""
    if name not in _EDA_TOOL_ALLOWLIST:
        raise ValueError(f"Unsupported EDA tool: {name}")
    return shutil.which(name)


def _eda_process_limits_supported() -> bool:
    """Return whether this host can apply POSIX child-process limits."""
    return os.name == "posix"


def _build_limit_preexec(limits: EdaProcessLimits | None) -> Callable[[], None] | None:
    """Build a POSIX pre-exec hook that applies configured EDA limits."""
    if limits is None or not _eda_process_limits_supported():
        return None
    if limits.cpu_seconds is None and limits.address_space_bytes is None:
        return None

    def apply_limits() -> None:
        import resource

        if limits.cpu_seconds is not None:
            cpu_limit = max(1, ceil(limits.cpu_seconds))
            _, hard = resource.getrlimit(resource.RLIMIT_CPU)
            if hard != resource.RLIM_INFINITY:
                cpu_limit = min(cpu_limit, hard)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        if limits.address_space_bytes is not None and hasattr(resource, "RLIMIT_AS"):
            memory_limit = int(limits.address_space_bytes)
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard != resource.RLIM_INFINITY:
                memory_limit = min(memory_limit, hard)
            resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))

    return apply_limits


def _run_eda_command(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_seconds: float,
    process_limits: EdaProcessLimits | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one allowlisted EDA command with optional child-process limits."""
    limit_preexec = _build_limit_preexec(process_limits)
    if limit_preexec is None:
        return subprocess.run(  # nosec B603
            list(command),
            capture_output=True,
            cwd=cwd,
            shell=False,
            text=True,
            timeout=timeout_seconds,
        )
    return subprocess.run(  # nosec B603
        list(command),
        capture_output=True,
        cwd=cwd,
        preexec_fn=limit_preexec,
        shell=False,
        text=True,
        timeout=timeout_seconds,
    )


def check_tools() -> dict[str, Any]:
    """Detect which EDA tools are installed."""
    tools: dict[str, dict[str, bool | str | None]] = {}
    for name, cmd in [
        ("yosys", ["yosys", "--version"]),
        ("nextpnr_ice40", ["nextpnr-ice40", "--version"]),
        ("nextpnr_ecp5", ["nextpnr-ecp5", "--version"]),
        ("firtool", ["firtool", "--version"]),
    ]:
        try:
            executable = _resolve_eda_tool(cmd[0])
            if executable is None:
                tools[name] = {"available": False, "version": None}
                continue
            r = _run_eda_command([executable, *cmd[1:]], timeout_seconds=5)
            version_lines = (r.stdout + "\n" + r.stderr).strip().splitlines()
            version = version_lines[0] if r.returncode == 0 and version_lines else None
            tools[name] = {"available": r.returncode == 0, "version": version}
        except (FileNotFoundError, subprocess.TimeoutExpired):
            tools[name] = {"available": False, "version": None}
    return tools


#: Seconds Yosys may run for one synthesis before the Studio stops it.
SYNTHESIS_TIMEOUT_SECONDS = 60


def supported_targets() -> tuple[str, ...]:
    """Return synthesis targets accepted by the Studio EDA routes."""
    return tuple(_TARGETS)


def run_synthesis(
    verilog_source: str,
    target: str = "ice40",
    *,
    process_limits: EdaProcessLimits | None = None,
    tool_status: ToolStatusMap | None = None,
) -> dict[str, Any]:
    """Run Yosys synthesis and return resource usage.

    Parameters
    ----------
    verilog_source:
        SystemVerilog or Verilog source text to synthesise.
    target:
        Studio synthesis target identifier.
    process_limits:
        Optional host-supported CPU and address-space ceilings for the Yosys
        child process.
    tool_status:
        Optional path-free EDA tool status snapshot. When omitted, the backend
        captures a fresh snapshot for this result.

    Returns
    -------
    dict[str, Any]
        Path-free synthesis result with success state, target, resource counts,
        capacity metadata, utilisation, or a bounded error message.
    """
    if not isinstance(verilog_source, str):
        raise ValueError("verilog_source must be a string")
    if not verilog_source.strip():
        raise ValueError("verilog_source must not be empty")
    if len(verilog_source.encode("utf-8")) > 2 * 1024 * 1024:
        raise ValueError("verilog_source exceeds 2 MiB size limit")
    if target not in _TARGETS:
        raise ValueError(f"Unknown target: {target}. Supported: {list(_TARGETS.keys())}")
    status = check_tools() if tool_status is None else tool_status
    target_provenance = build_synthesis_target_provenance(
        target,
        target_config=_TARGETS[target],
        capacity=_DEVICE_CAPACITY.get(target, {}),
        tool_status=status,
    ).to_public_dict()

    with tempfile.TemporaryDirectory(prefix="sc_synth_") as tmpdir:
        result, _json_path = _run_synthesis_in_directory(
            verilog_source,
            target,
            root=Path(tmpdir),
            process_limits=process_limits,
            target_provenance=target_provenance,
        )
        return result


def run_synthesis_terminal(
    verilog_source: str,
    target: str,
    *,
    compile_traceability: Mapping[str, object],
    cosim_parity: Mapping[str, object],
    process_limits: EdaProcessLimits | None = None,
) -> SynthesisTerminalExecution:
    """Run digest-bound synthesis and PnR for one parity-verified model RTL source."""
    if not isinstance(verilog_source, str) or not verilog_source.strip():
        raise ValueError("verilog_source must be a non-empty string")
    if len(verilog_source.encode("utf-8")) > 2 * 1024 * 1024:
        raise ValueError("verilog_source exceeds 2 MiB size limit")
    if target not in _TARGETS:
        raise ValueError(f"Unknown target: {target}. Supported: {list(_TARGETS.keys())}")
    if _TARGETS[target]["pnr"] is None:
        raise ValueError(f"Target {target!r} has no place-and-route terminal.")

    source_chain = _validate_selected_rtl_chain(
        verilog_source,
        compile_traceability=compile_traceability,
        cosim_parity=cosim_parity,
    )
    tool_status = check_tools()
    target_provenance = build_synthesis_target_provenance(
        target,
        target_config=_TARGETS[target],
        capacity=_DEVICE_CAPACITY.get(target, {}),
        tool_status=tool_status,
    ).to_public_dict()

    with tempfile.TemporaryDirectory(prefix="sc_silicon_terminal_") as tmpdir:
        root = Path(tmpdir)
        synthesis, json_path = _run_synthesis_in_directory(
            verilog_source,
            target,
            root=root,
            process_limits=process_limits,
            target_provenance=target_provenance,
            terminal=True,
        )
        if not synthesis["success"] or json_path is None:
            return SynthesisTerminalExecution(
                netlist_json=None,
                report=_terminal_report(
                    source_chain=source_chain,
                    target=target,
                    target_provenance=target_provenance,
                    synthesis=synthesis,
                    pnr=None,
                    netlist_sha256=None,
                    routed_design_sha256=None,
                ),
                routed_design=None,
            )

        pnr = run_pnr(
            str(json_path),
            target,
            process_limits=process_limits,
            output_dir=root,
        )
        netlist_json = json_path.read_bytes()
        routed_path = _pnr_output_path(json_path, target)
        routed_design = None
        if pnr.get("success") is True:
            if error := _route_error(routed_path):
                pnr = {"success": False, "error": error}
            else:
                routed_design = routed_path.read_bytes()
        return SynthesisTerminalExecution(
            netlist_json=netlist_json,
            report=_terminal_report(
                source_chain=source_chain,
                target=target,
                target_provenance=target_provenance,
                synthesis=synthesis,
                pnr=pnr,
                netlist_sha256=_sha256_bytes(netlist_json),
                routed_design_sha256=_sha256_bytes(routed_design) if routed_design else None,
            ),
            routed_design=routed_design,
        )


def _run_synthesis_in_directory(
    verilog_source: str,
    target: str,
    *,
    root: Path,
    process_limits: EdaProcessLimits | None,
    target_provenance: Mapping[str, object],
    terminal: bool = False,
) -> tuple[dict[str, Any], Path | None]:
    """Retain a Yosys netlist only when the process exits successfully."""
    v_path = root / "design.v"
    json_path = root / "design.json"
    log_path = root / "yosys.log"
    script_path = root / "synth.ys"
    v_path.write_text(verilog_source, encoding="utf-8")
    synth_cmd = _TARGETS[target]["synth_cmd"]
    script_path.write_text(
        # write_json and not "-json": synth_xilinx has no such option, so
        # the Xilinx target failed on every design; synth_gowin's "-json"
        # also withholds block RAM for nextpnr-gowin, which this target does
        # not run, and built a 256x16 memory from 64 LUT-RAMs. For iCE40 and
        # ECP5 the two are the same command. Yosys 0.70 emits portless
        # $scopeinfo debug cells on flattening, which nextpnr 0.6 cannot
        # place ("no BELs remaining to implement cell type '$scopeinfo'").
        f"read_verilog -sv {v_path.name}; {synth_cmd}; delete t:$scopeinfo; write_json {json_path.name}",
        encoding="utf-8",
    )

    yosys_executable = _resolve_eda_tool("yosys")
    if yosys_executable is None:
        return (
            {
                "success": False,
                "error": "yosys not found. Install: https://github.com/YosysHQ/yosys",
                "target": target,
                "target_provenance": dict(target_provenance),
            },
            None,
        )
    try:
        completed = _run_eda_command(
            [yosys_executable, "-s", str(script_path)],
            cwd=root,
            timeout_seconds=SYNTHESIS_TIMEOUT_SECONDS,
            process_limits=process_limits,
        )
        log = completed.stdout + completed.stderr
        log_path.write_text(log, encoding="utf-8")
    except FileNotFoundError:
        return (
            {
                "success": False,
                "error": "yosys not found",
                "target": target,
                "target_provenance": dict(target_provenance),
            },
            None,
        )
    except subprocess.TimeoutExpired:
        return (
            {
                "success": False,
                "error": f"Synthesis timed out ({SYNTHESIS_TIMEOUT_SECONDS}s)",
                "timed_out": True,
                "target": target,
                "target_provenance": dict(target_provenance),
            },
            None,
        )
    if completed.returncode != 0 or not json_path.is_file():
        return (
            {
                "success": False,
                "error": _yosys_failure_message(log),
                "target": target,
                "target_provenance": dict(target_provenance),
            },
            None,
        )

    try:
        info = json_path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Linked netlist")
        if terminal and info.st_size > _MAX_TERMINAL_ARTIFACT_BYTES:
            return (
                {
                    "success": False,
                    "error": "Yosys netlist exceeds the 16 MiB terminal limit",
                    "target": target,
                    "target_provenance": dict(target_provenance),
                },
                None,
            )
        resources, uncounted = _parse_yosys_json(str(json_path), target, require_design=True)
    except (OSError, ValueError, RecursionError):
        return (
            {
                "success": False,
                "error": "Yosys did not produce a valid design netlist",
                "target": target,
                "target_provenance": dict(target_provenance),
            },
            None,
        )
    capacity = _DEVICE_CAPACITY.get(target, {})
    return (
        {
            "success": True,
            "target": target,
            "resources": resources,
            "capacity": capacity,
            "utilisation": {
                key: round(resources.get(key, 0) / max(capacity.get(key, 1), 1) * 100, 1)
                for key in ["luts", "ffs", "brams", "dsps"]
            },
            **capacity_verdict(
                resources, capacity, device=_CAPACITY_DEVICE.get(target), uncounted=uncounted
            ),
            "log_excerpt": log[-300:] if log else "",
            "target_provenance": dict(target_provenance),
        },
        json_path,
    )


def _yosys_failure_message(log: str) -> str:
    """Say why Yosys wrote no netlist, from its own error lines.

    Yosys prints a pass's whole help text after a command error, so the last
    500 characters of the log, which this message used to be, showed the help
    and not the error. Its standard output can end mid-line, so an error line
    from standard error may follow other text on the same line.

    Parameters
    ----------
    log : str
        Yosys's standard output and error.

    Returns
    -------
    str
        The error lines, or the end of the log when it has none.
    """
    errors = [line[line.index("ERROR:") :].strip() for line in log.splitlines() if "ERROR:" in line]
    if errors:
        return "Synthesis failed: " + "; ".join(errors[:3])
    return f"Synthesis failed. Log:\n{log[-500:]}"


def _validate_selected_rtl_chain(
    verilog_source: str,
    *,
    compile_traceability: Mapping[str, object],
    cosim_parity: Mapping[str, object],
) -> dict[str, object]:
    """Validate selected-model compile and bit-exact parity evidence against RTL bytes."""
    actual_rtl_sha256 = _sha256_bytes(verilog_source.encode("utf-8"))
    if compile_traceability.get("schema_version") != "studio.compile-traceability.v1":
        raise ValueError("Selected RTL terminal requires studio.compile-traceability.v1 evidence.")
    source = compile_traceability.get("source")
    if source not in ("model", "authored-equation"):
        raise ValueError(
            "Selected RTL terminal requires catalogue-model or authored-equation compile evidence."
        )
    if compile_traceability.get("status") != "completed":
        raise ValueError("Selected RTL compile evidence is not completed.")
    output = compile_traceability.get("output")
    source_payload = compile_traceability.get("source_payload")
    if not isinstance(output, Mapping) or not isinstance(source_payload, Mapping):
        raise ValueError("Selected RTL compile evidence is malformed.")
    if output.get("rtl_sha256") != actual_rtl_sha256:
        raise ValueError("Selected RTL does not match the compile output digest.")
    digest_source_payload = (
        _browser_stable_model_source_payload(source_payload)
        if source == "model"
        else source_payload
    )
    if compile_traceability.get("input_sha256") != _sha256_json(digest_source_payload):
        raise ValueError("Selected RTL compile input digest is invalid.")
    trace_payload = dict(compile_traceability)
    claimed_trace_sha256 = trace_payload.pop("traceability_sha256", None)
    trace_payload["source_payload"] = digest_source_payload
    if claimed_trace_sha256 != _sha256_json(trace_payload):
        raise ValueError("Selected RTL compile traceability digest is invalid.")

    trace_digest = validated_cosim_trace_digest(cosim_parity)
    rtl = cosim_parity.get("rtl")
    configuration = cosim_parity.get("configuration")
    if not isinstance(rtl, Mapping) or not isinstance(configuration, Mapping):
        raise ValueError("Selected RTL co-simulation evidence is malformed.")
    if rtl.get("source_sha256") != actual_rtl_sha256:
        raise ValueError("Selected RTL does not match the co-simulated source digest.")
    if source == "model":
        _require_matching_model_configuration(configuration, source_payload)
    elif configuration.get("compile_input_sha256") != compile_traceability["input_sha256"]:
        raise ValueError("Selected authored RTL compile/co-simulation inputs do not match.")
    if cosim_parity.get("module_name") != output.get("module_name"):
        raise ValueError("Selected RTL compile/co-simulation module does not match.")

    return {
        "compile_input_sha256": compile_traceability["input_sha256"],
        "compile_traceability_sha256": claimed_trace_sha256,
        "cosim_reference_trace_sha256": trace_digest,
        "cosim_rtl_trace_sha256": trace_digest,
        "model_name": source_payload.get("model_name"),
        "module_name": output.get("module_name"),
        "rtl_sha256": actual_rtl_sha256,
    }


def _require_matching_model_configuration(
    configuration: Mapping[str, object], source_payload: Mapping[str, object]
) -> None:
    """Require the full selected catalogue configuration to match both records."""
    for key in (
        "dt",
        "integrator",
        "model_name",
        "q_format",
        "rng_seed",
        "schema_name",
        "schema_sha256",
    ):
        if configuration.get(key) != source_payload.get(key):
            raise ValueError(f"Selected RTL compile/co-simulation field {key!r} does not match.")


def _browser_stable_model_source_payload(
    source_payload: Mapping[str, object],
) -> dict[str, object]:
    """Restore model float fields after a standards-compliant browser JSON round trip."""
    dt = source_payload.get("dt")
    params = source_payload.get("params")
    if isinstance(dt, bool) or not isinstance(dt, (int, float)):
        raise ValueError("Selected RTL compile source dt is invalid.")
    if not isinstance(params, Mapping):
        raise ValueError("Selected RTL compile source parameters are invalid.")
    canonical_params: dict[str, float] = {}
    for key, value in params.items():
        if (
            not isinstance(key, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise ValueError("Selected RTL compile source parameters are invalid.")
        canonical_params[key] = float(value)
    return {
        **source_payload,
        "dt": float(dt),
        "params": canonical_params,
    }


def _terminal_report(
    *,
    source_chain: Mapping[str, object],
    target: str,
    target_provenance: Mapping[str, object],
    synthesis: Mapping[str, object],
    pnr: Mapping[str, object] | None,
    netlist_sha256: str | None,
    routed_design_sha256: str | None,
) -> dict[str, Any]:
    success = bool(synthesis.get("success")) and pnr is not None and bool(pnr.get("success"))
    return {
        "artifacts": {
            "netlist_sha256": netlist_sha256,
            "routed_design_sha256": routed_design_sha256,
        },
        "evidence_classification": "synthesis",
        "place_and_route": dict(pnr) if pnr is not None else None,
        "schema_version": "studio.silicon-terminal.v1",
        "source_chain": dict(source_chain),
        "status": "completed" if success else "failed",
        "success": success,
        "synthesis": dict(synthesis),
        "target": target,
        "target_provenance": dict(target_provenance),
    }


def _sha256_json(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        dict(payload),
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _parse_yosys_json(
    json_path: str, target: str, *, require_design: bool = False
) -> tuple[dict[str, int], dict[str, int]]:
    """Count a synthesised design's resources from Yosys JSON output.

    Only the design's own modules are read: Yosys also writes the family's
    cell library (blackbox and whitebox modules holding timing cells), which
    counted towards "cells" and "wires".

    Parameters
    ----------
    json_path : str
        The netlist Yosys wrote.
    target : str
        Target identifier, selecting the family's cell table.
    require_design : bool
        Reject empty and library-only results from a synthesis run.

    Returns
    -------
    tuple[dict[str, int], dict[str, int]]
        The counted resources, and the cells whose cost is unknown by type.
    """
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Invalid Yosys JSON payload: expected top-level object")
    modules = data.get("modules", {})
    if not isinstance(modules, dict):
        raise ValueError("Invalid Yosys JSON payload: 'modules' must be an object")

    resources = {"luts": 0, "ffs": 0, "brams": 0, "dsps": 0, "cells": 0, "wires": 0}
    uncounted: dict[str, int] = {}

    has_design = False
    for mod_name, mod in modules.items():
        if not isinstance(mod, dict):
            raise ValueError(f"Invalid Yosys JSON payload: module '{mod_name}' must be an object")
        attributes = mod.get("attributes", {})
        if isinstance(attributes, dict) and ("blackbox" in attributes or "whitebox" in attributes):
            continue
        has_design = True
        cells = mod.get("cells", {})
        if not isinstance(cells, dict):
            raise ValueError(
                f"Invalid Yosys JSON payload: module '{mod_name}.cells' must be an object"
            )
        resources["cells"] += len(cells)
        for cell_name, cell in cells.items():
            if not isinstance(cell, dict):
                raise ValueError(
                    f"Invalid Yosys JSON payload: module '{mod_name}.cells.{cell_name}' must be an object"
                )
            cell_type = str(cell.get("type", ""))
            cost = cell_cost(target, cell_type)
            if cost is None:
                uncounted[cell_type] = uncounted.get(cell_type, 0) + 1
                continue
            for key, amount in cost.items():
                resources[key] += amount
        netnames = mod.get("netnames", {})
        if not isinstance(netnames, dict):
            raise ValueError(
                f"Invalid Yosys JSON payload: module '{mod_name}.netnames' must be an object"
            )
        resources["wires"] += len(netnames)

    if require_design and not has_design:
        raise ValueError("Yosys netlist has no design module")
    return resources, uncounted


def estimate_resources(ir_op_count: int, target: str = "ice40") -> dict[str, Any]:
    """Quick resource estimate from IR operation count, no Yosys needed.

    Heuristic: each IR op maps to ~2 LUTs + 1 FF on average.
    LIF step op maps to ~12 LUTs + 8 FFs + 1 DSP (multiplier).
    """
    if target not in _TARGETS:
        raise ValueError(f"Unknown target: {target}. Supported: {list(_TARGETS.keys())}")
    capacity = _DEVICE_CAPACITY.get(target, _DEVICE_CAPACITY["ice40"])
    est_luts = ir_op_count * 2 + 12
    est_ffs = ir_op_count + 8
    est_dsps = 1
    est_brams = 0
    resources = {"luts": est_luts, "ffs": est_ffs, "brams": est_brams, "dsps": est_dsps}
    return {
        "target": target,
        "estimated": True,
        "resources": resources,
        "capacity": capacity,
        "utilisation": {
            k: round(resources[k] / max(capacity.get(k, 1), 1) * 100, 1)
            for k in ["luts", "ffs", "brams", "dsps"]
        },
        **capacity_verdict(resources, capacity, device=_CAPACITY_DEVICE.get(target)),
    }


def multi_target_synthesis(
    verilog_source: str,
    *,
    process_limits: EdaProcessLimits | None = None,
) -> dict[str, Any]:
    """Run synthesis on all supported targets and return a comparison.

    Parameters
    ----------
    verilog_source:
        SystemVerilog or Verilog source text to synthesise.
    process_limits:
        Optional host-supported CPU and address-space ceilings applied to every
        Yosys child process.

    Returns
    -------
    dict[str, Any]
        Mapping with per-target synthesis results and the supported target list.
    """
    if not isinstance(verilog_source, str):
        raise ValueError("verilog_source must be a string")
    if not verilog_source.strip():
        raise ValueError("verilog_source must not be empty")
    if len(verilog_source.encode("utf-8")) > 2 * 1024 * 1024:
        raise ValueError("verilog_source exceeds 2 MiB size limit")
    tool_status = check_tools()
    results = {}
    for target in _TARGETS:
        results[target] = run_synthesis(
            verilog_source,
            target,
            process_limits=process_limits,
            tool_status=tool_status,
        )
    return {
        "target_provenance_matrix": build_synthesis_target_provenance_matrix(
            targets=_TARGETS,
            capacities=_DEVICE_CAPACITY,
            tool_status=tool_status,
        ),
        "targets": results,
        "supported": list(_TARGETS.keys()),
    }


def validate_pnr_job_id(job_id: object) -> str:
    """Validate an opaque Studio synthesis job identifier for place-and-route.

    Parameters
    ----------
    job_id : object
        Candidate opaque Studio job identifier.

    Returns
    -------
    str
        Validated single-segment job identifier.

    Raises
    ------
    ValueError
        If ``job_id`` is not a single opaque alphanumeric/underscore/hyphen token.
    """
    if not isinstance(job_id, str) or _PNR_JOB_ID_RE.fullmatch(job_id) is None:
        raise ValueError("PnR job_id must be a single opaque identifier")
    return job_id


def pnr_netlist_relative_path_for_job(job_id: str) -> str:
    """Resolve an opaque Studio job identifier to its confined netlist path.

    Parameters
    ----------
    job_id : str
        Opaque Studio synthesis job identifier.

    Returns
    -------
    str
        Confined POSIX relative path below the Studio jobs root.
    """
    return f"{validate_pnr_job_id(job_id)}/synthesis/terminal-netlist.json"


def validate_pnr_relative_path(raw_path: object) -> str:
    """Validate a confined relative POSIX path to a Studio JSON netlist.

    Parameters
    ----------
    raw_path : object
        Candidate relative netlist path below the Studio jobs root.

    Returns
    -------
    str
        Normalised POSIX relative path safe for segment-by-segment ``dir_fd`` lookup.

    Raises
    ------
    ValueError
        If the path is absolute, traverses parents, references hidden segments,
        uses control characters or backslashes, or does not end in ``.json``.
    """
    if (
        not isinstance(raw_path, str)
        or not raw_path
        or len(raw_path) > _PNR_MAX_RELATIVE_PATH_LENGTH
    ):
        raise ValueError("PnR relative path is invalid")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise ValueError("PnR relative path contains forbidden control characters")
    if "\\" in raw_path or raw_path.startswith(("/", "~")) or ":" in raw_path:
        raise ValueError("PnR path must be a confined relative POSIX path")
    segments = raw_path.split("/")
    if len(segments) > _PNR_MAX_PATH_SEGMENTS:
        raise ValueError("PnR relative path exceeds maximum depth")
    for segment in segments:
        if not segment or segment in {".", ".."} or segment.startswith("."):
            raise ValueError("PnR relative path contains a forbidden segment")
    if not segments[-1].lower().endswith(".json"):
        raise ValueError("PnR input must be a .json netlist file")
    return "/".join(segments)


def _open_error_message(exc: OSError) -> str:
    """Translate an OS open failure into a path-free PnR input error."""
    if exc.errno in {errno.ELOOP, errno.EMLINK}:
        return "PnR input must not be a symlink"
    if exc.errno == errno.ENOENT:
        return "PnR input does not exist"
    if exc.errno in {errno.EISDIR, errno.ENOTDIR}:
        return "PnR input is not a regular file"
    return "PnR input cannot be opened"


def _read_regular_fd_bounded(file_fd: int) -> tuple[bytes | None, str | None]:
    """Read a regular file descriptor with a strict upper size bound."""
    try:
        st = os.fstat(file_fd)
    except OSError:
        os.close(file_fd)
        return None, "PnR input cannot be opened"
    if not stat.S_ISREG(st.st_mode):
        os.close(file_fd)
        return None, "PnR input is not a regular file"
    if st.st_size > _MAX_TERMINAL_ARTIFACT_BYTES:
        os.close(file_fd)
        return None, "PnR input exceeds 16 MiB size limit"
    with os.fdopen(file_fd, "rb") as handle:
        raw_bytes = handle.read(_MAX_TERMINAL_ARTIFACT_BYTES + 1)
    if len(raw_bytes) > _MAX_TERMINAL_ARTIFACT_BYTES:
        return None, "PnR input exceeds 16 MiB size limit"
    return raw_bytes, None


def _open_and_read_leaf_netlist(
    parent_fd: int,
    leaf_name: str,
) -> tuple[bytes | None, str | None]:
    """Open one leaf netlist with ``O_NOFOLLOW`` and ``O_NONBLOCK`` and read its bytes."""
    leaf_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        file_fd = os.open(leaf_name, leaf_flags, dir_fd=parent_fd)
    except OSError as exc:
        return None, _open_error_message(exc)
    return _read_regular_fd_bounded(file_fd)


def _directory_open_error_message(parent_fd: int, segment: str, exc: OSError) -> str:
    """Translate a confined directory-step open failure into a path-free PnR error."""
    if exc.errno in {errno.ELOOP, errno.EMLINK}:
        return "PnR input must not be a symlink"
    if exc.errno == errno.ENOTDIR:
        try:
            st = os.lstat(segment, dir_fd=parent_fd)
        except OSError:
            return "PnR input is not a regular file"
        if stat.S_ISLNK(st.st_mode):
            return "PnR input must not be a symlink"
    return _open_error_message(exc)


def _open_and_read_confined_netlist(
    allowed_root: Path,
    relative_path: str,
) -> tuple[bytes | None, str | None]:
    """Traverse a validated relative path under ``allowed_root`` without following symlinks."""
    try:
        normalized = validate_pnr_relative_path(relative_path)
    except ValueError as exc:
        return None, str(exc)

    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    try:
        current_fd = os.open(os.fspath(allowed_root.resolve()), dir_flags)
    except OSError:
        return None, "PnR root directory is unavailable"

    segments = normalized.split("/")
    try:
        for segment in segments[:-1]:
            try:
                next_fd = os.open(segment, dir_flags | nofollow_flag, dir_fd=current_fd)
            except OSError as exc:
                return None, _directory_open_error_message(current_fd, segment, exc)
            os.close(current_fd)
            current_fd = next_fd
        return _open_and_read_leaf_netlist(current_fd, segments[-1])
    finally:
        os.close(current_fd)


def _open_and_read_direct_netlist(json_path: str) -> tuple[bytes | None, str | None]:
    """Open a direct library netlist path without following a leaf symlink."""
    if not isinstance(json_path, str) or not json_path or "\x00" in json_path:
        return None, "PnR input path is invalid"
    if json_path.startswith("~"):
        return None, "PnR input path must not use home expansion"
    raw_path = Path(json_path)
    if raw_path.suffix.lower() != ".json":
        return None, "PnR input must be a .json netlist file"

    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        parent_fd = os.open(os.fspath(raw_path.parent), dir_flags)
    except OSError as exc:
        return None, _open_error_message(exc)
    try:
        return _open_and_read_leaf_netlist(parent_fd, raw_path.name)
    finally:
        os.close(parent_fd)


def _validate_pnr_json_bytes(raw_bytes: bytes) -> str | None:
    """Validate that staged netlist bytes decode as a UTF-8 JSON object."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "PnR input is not valid UTF-8 JSON"
    if not isinstance(payload, dict):
        return "PnR input JSON must be an object"
    return None


def _sanitize_pnr_log(text: str, *, host_prefixes: Sequence[str]) -> str:
    """Redact host directory prefixes from nextpnr logs before returning them."""
    cleaned = text
    unique_prefixes = sorted({prefix for prefix in host_prefixes if prefix}, key=len, reverse=True)
    for prefix in unique_prefixes:
        cleaned = cleaned.replace(prefix, "<pnr-sandbox>")
    return cleaned


def run_pnr(
    json_path: str,
    target: str = "ice40",
    *,
    process_limits: EdaProcessLimits | None = None,
    allowed_root: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run nextpnr place-and-route and return timing report.

    Parameters
    ----------
    json_path:
        Path to a Yosys JSON netlist. When ``allowed_root`` is supplied, the
        path must be a confined relative POSIX path below ``allowed_root`` and
        is opened segment-by-segment with ``O_NOFOLLOW``.
    target:
        Studio target identifier with nextpnr support.
    process_limits:
        Optional host-supported CPU and address-space ceilings for the nextpnr
        child process.
    allowed_root:
        Optional root directory confining netlist reads. Studio HTTP and worker
        callers always supply the Studio jobs root.
    output_dir:
        Optional private scratch directory for retaining the routed design. When
        omitted, nextpnr writes only inside a fresh ephemeral temporary
        directory so pre-existing sibling files are never overwritten.

    Returns
    -------
    dict[str, Any]
        Path-free PnR result with success state, timing metadata, log excerpt,
        or a bounded error message.
    """
    cfg = _TARGETS.get(target)
    pnr_tool = cfg["pnr"] if cfg else None
    if not cfg or pnr_tool is None:
        return {"success": False, "error": f"No PnR tool for target {target}"}

    if allowed_root is not None:
        raw_bytes, read_error = _open_and_read_confined_netlist(allowed_root, json_path)
    else:
        raw_bytes, read_error = _open_and_read_direct_netlist(json_path)
    if read_error is not None or raw_bytes is None:
        return {"success": False, "error": read_error or "PnR input cannot be opened"}

    json_error = _validate_pnr_json_bytes(raw_bytes)
    if json_error is not None:
        return {"success": False, "error": json_error}

    pnr_executable = _resolve_eda_tool(pnr_tool)
    if pnr_executable is None:
        return {"success": False, "error": f"{pnr_tool} not found"}

    try:
        workspace = tempfile.TemporaryDirectory(prefix="sc_pnr_", dir=output_dir)
    except OSError:
        return {"success": False, "error": "PnR working directory is unavailable"}
    with workspace as tmpdir:
        work_root = Path(tmpdir)
        staged_json = work_root / "design.json"
        staged_json.write_bytes(raw_bytes)
        output_path = _pnr_output_path(staged_json, target)

        host_prefixes = []
        for root in (work_root, allowed_root, output_dir):
            if root is not None:
                host_prefixes.extend([str(root), str(root.resolve())])

        try:
            result = _run_eda_command(
                _pnr_command(pnr_executable, cfg, staged_json, output_path),
                timeout_seconds=120,
                process_limits=process_limits,
            )
            log = _sanitize_pnr_log(result.stdout + result.stderr, host_prefixes=host_prefixes)

            max_freq = None
            critical_path = None
            for line in log.split("\n"):
                if "Max frequency" in line:
                    parts = line.split(":")
                    if len(parts) >= 2:
                        try:
                            max_freq = float(parts[-1].strip().split()[0])
                        except (ValueError, IndexError):
                            pass
                if "critical path" in line.lower():
                    critical_path = line.strip()

            outcome: dict[str, Any] = {
                "success": result.returncode == 0,
                "max_freq_mhz": max_freq,
                "critical_path": critical_path,
                "log_excerpt": log[-300:],
            }
            if result.returncode == 0:
                if error := _route_error(output_path):
                    outcome.update(success=False, error=error)
                elif output_dir is not None:
                    output_path.replace(output_dir / output_path.name)
            elif _io_placement_failed(log):
                outcome["error"] = (
                    "the design needs more I/O pins than the package has; "
                    "wrap the core in an I/O harness or choose a larger package"
                )
            elif capacity_failure(log):
                outcome["error"] = "the design needs more logic than the device has"
            return outcome
        except FileNotFoundError:
            return {"success": False, "error": f"{pnr_tool} not found"}
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "PnR timed out (120s)"}
        except OSError:
            return {"success": False, "error": "PnR command or output failed"}


#: nextpnr-ice40 log lines that mean the logic does not fit the device: the
#: placer cannot grow a region for its logic cells, or no logic BEL is left.
#: An unplaceable cell of another type, such as $scopeinfo, is not capacity.
_CAPACITY_FAILURE = re.compile(
    r"Failed to expand region|no BELs remaining to implement cell type '(?:ICESTORM_\w+|SB_\w+)'"
)


def capacity_failure(log: str) -> bool:
    """Say whether nextpnr-ice40 stopped because the logic does not fit the device.

    Parameters
    ----------
    log : str
        nextpnr's standard output and error.

    Returns
    -------
    bool
        True for a failed region expansion or no logic BEL left for an iCE40
        logic or primitive cell; False for any other failure.
    """
    return _CAPACITY_FAILURE.search(log) is not None


def _io_placement_failed(log: str) -> bool:
    """Say whether nextpnr stopped because an I/O buffer found no package pin.

    Parameters
    ----------
    log : str
        nextpnr's standard output and error.

    Returns
    -------
    bool
        True when an iCE40 ``$sb_io`` buffer could not be placed, the message
        nextpnr-ice40 0.6 gives when the ports outnumber the package pins.
    """
    return any(
        "Unable to find a placement location for cell" in line and "$sb_io" in line
        for line in log.splitlines()
    )


def _route_error(path: Path) -> str | None:
    """Reject missing, empty and oversized output before publishing a route."""
    size = path.stat().st_size if path.is_file() and not path.is_symlink() else 0
    if not size:
        return "Place-and-route completed without a routed-design artefact"
    if size > _MAX_TERMINAL_ARTIFACT_BYTES:
        return "Routed design exceeds 16 MiB artefact limit"
    return None


def _pnr_output_path(json_path: Path, target: str) -> Path:
    """Return the target-native routed-design artifact path."""
    suffix = ".config" if target == "ecp5" else ".asc"
    return json_path.with_suffix(suffix)


def _pnr_command(
    executable: str,
    config: Mapping[str, str | None],
    json_path: Path,
    output_path: Path,
) -> list[str]:
    """Build a target-correct nextpnr command without accepting client flags."""
    device = config.get("device")
    if device is None:
        raise ValueError("PnR target device is not configured.")
    command = [executable, f"--{device}", "--json", str(json_path)]
    package = config.get("package")
    if package is not None:
        command.extend(["--package", package])
    output_flag = "--textcfg" if config.get("pnr") == "nextpnr-ecp5" else "--asc"
    command.extend([output_flag, str(output_path)])
    return command
