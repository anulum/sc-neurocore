# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reproducible native RTL emission and replay

"""Bind native compiler output to a graph, target and installed RTL providers."""

from __future__ import annotations

from abc import abstractmethod
import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

from .assembly import ICE40_PART, ICE40_TARGET, resolve_primitives
from .native_tools import run_native_command


def _json(value: object) -> bytes:
    """Encode a deterministic UTF-8 record, rejecting non-finite estimates."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True, slots=True)
class RtlBundle:
    """Exact emitted top, assembled design and canonical dependency record."""

    source: bytes
    assembled: bytes
    manifest: bytes

    @property
    def sha256(self) -> str:
        """Digest to retain separately from the bundle at emission time."""
        return sha256(self.manifest).hexdigest()


class _RtlGraph(Protocol):
    """Describe the native graph operations used to capture an RTL bundle."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the top-level module name."""

    @abstractmethod
    def verify(self) -> list[str] | None:
        """Return diagnostics or None for a verified graph."""

    @abstractmethod
    def to_text(self) -> str:
        """Return the canonical graph representation."""

    @abstractmethod
    def emit_sv(self) -> str:
        """Emit generic SystemVerilog."""

    @abstractmethod
    def emit_sv_with_report(self, target: str, clock_mhz: int) -> tuple[str, Mapping[str, object]]:
        """Emit device-specific SystemVerilog and its resource estimate."""


def emit_rtl_bundle(graph: _RtlGraph, *, target: str, clock_mhz: int | None) -> RtlBundle:
    """Capture a verified native emission before any newline conversion.

    Parameters
    ----------
    graph : _RtlGraph
        ``ScGraph``.
        Native graph to verify and emit.
    target : str
        Explicit generic or ice40:UP5K selection.
    clock_mhz : int | None
        Positive device frequency in MHz, or None for generic emission.

    Returns
    -------
    RtlBundle
        Candidate for independent replay before use as evidence.

    Raises
    ------
    ValueError
        If the graph is not verified, the name of the top is invalid, the emitter cannot be read, or
        the target, part or clock is not supported or not what the emitter reports.
    """
    from sc_neurocore_engine.ir import ScGraph

    if type(graph) is not ScGraph or graph.verify() is not None:
        raise ValueError("expected a verified native graph")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", graph.name):
        raise ValueError("invalid RTL top")
    ir = graph.to_text().encode()
    report: dict[str, Any] | None = None
    if target == "generic" and clock_mhz is None:
        text = graph.emit_sv()
    elif target == ICE40_TARGET and type(clock_mhz) is int and clock_mhz > 0:
        text, estimate = graph.emit_sv_with_report(target, clock_mhz)
        report = dict(estimate)
        if (
            report.get("target_name") != target
            or report.get("device_part") != ICE40_PART
            or type(report.get("clock_mhz")) is not int
            or report["clock_mhz"] != clock_mhz
        ):
            raise ValueError("native report differs from requested target, part or clock")
    else:
        raise ValueError("unsupported target or clock")
    source = text.encode()
    providers = resolve_primitives(text, ice40=target == ICE40_TARGET)
    assembled = source + b"".join(file.data for file in providers)
    engine = import_module("sc_neurocore_engine.sc_neurocore_engine")
    if not engine.__file__:
        raise ValueError("native emitter file unavailable")
    manifest = _json(
        {
            "schema": "sc-neurocore.rtl-bundle.v1",
            "top": graph.name,
            "language": "SystemVerilog-2012",
            "parameter_overrides": {},
            "defines": [],
            "include_dirs": [],
            "graph_sha256": sha256(ir).hexdigest(),
            "emitter": {
                "module": engine.__name__,
                "version": engine.__version__,
                "sha256": sha256(Path(engine.__file__).read_bytes()).hexdigest(),
            },
            "requested_target": target,
            "resolved_target": report["target_name"] if report else "generic",
            "device_part": report["device_part"] if report else None,
            "clock_mhz": clock_mhz,
            "report": report,
            "report_sha256": sha256(_json(report)).hexdigest() if report else None,
            "source_sha256": sha256(source).hexdigest(),
            "providers": [
                {
                    "package": "sc_neurocore.hdl.primitives",
                    "path": file.path,
                    "modules": file.modules,
                    "sha256": file.sha256,
                }
                for file in providers
            ],
            "assembled_sha256": sha256(assembled).hexdigest(),
        }
    )
    return RtlBundle(source, assembled, manifest)


def _elaborate(top: str, data: bytes) -> None:
    """Require Icarus to resolve the actual hierarchy without black boxes."""
    tool = shutil.which("iverilog")
    if not tool:
        raise RuntimeError("RTL replay requires iverilog")
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "design.sv"
        output = Path(tmp) / "design.vvp"
        source.write_bytes(data)
        run_native_command(
            [tool, "-g2012", "-s", top, "-o", str(output), str(source)], timeout_seconds=60
        )
        modules = re.findall(rb'\.scope module, "[^"]+" "([^"]+)"', output.read_bytes())
        if not modules or modules[0] != top.encode():
            raise ValueError("Icarus did not elaborate the requested top")


def replay_rtl_bundle(
    bundle: RtlBundle, *, expected_sha256: str, ir: str, target: str, clock_mhz: int | None
) -> bytes:
    """Re-emit from trusted inputs and elaborate only byte-identical RTL.

    Parameters
    ----------
    bundle : RtlBundle
        Candidate output, potentially from storage.
    expected_sha256 : str
        Independently retained manifest digest.
    ir : str
        Original canonical graph text.
    target : str
        Original target request.
    clock_mhz : int | None
        Original clock request.

    Returns
    -------
    bytes
        Verified assembly in source order.

    Raises
    ------
    ValueError
        If the digest of the manifest is another one, the text of the graph is not in its normal
        form, or the new emission differs from the bundle.
    """
    from sc_neurocore_engine.ir import parse_ir

    if bundle.sha256 != expected_sha256:
        raise ValueError("unexpected RTL manifest digest")
    graph = parse_ir(ir)
    if graph.to_text() != ir:
        raise ValueError("noncanonical graph text")
    fresh = emit_rtl_bundle(graph, target=target, clock_mhz=clock_mhz)
    if fresh != bundle:
        raise ValueError("RTL bundle differs from independent emission")
    _elaborate(graph.name, fresh.assembled)
    return fresh.assembled


@dataclass(frozen=True, slots=True)
class RtlReplay:
    """A saved candidate and independently supplied verification inputs."""

    bundle: RtlBundle
    expected_sha256: str
    ir: str
    target: str
    clock_mhz: int | None


def verification_source(verilog: str, replay: RtlReplay | None = None) -> str:
    """Replay a bound design or assemble a generic mutation-test fixture.

    Parameters
    ----------
    verilog : str
        Exact top-level source.
    replay : RtlReplay | None, default=None
        Required for device output. Generic raw tests have no device identity.

    Returns
    -------
    str
        Assembled verification input.

    Raises
    ------
    ValueError
        If a device is named without a bundle, or the source differs from the bound one.
    """
    from .assembly import assemble

    if replay is not None:
        if verilog.encode() != replay.bundle.source:
            raise ValueError("verification source differs from bound source")
        return replay_rtl_bundle(
            replay.bundle,
            expected_sha256=replay.expected_sha256,
            ir=replay.ir,
            target=replay.target,
            clock_mhz=replay.clock_mhz,
        ).decode()
    if "// Target:" in verilog or ".USE_CONSTANT_CURRENT(" in verilog:
        raise ValueError("device-specific verification requires a replayed RTL bundle")
    return assemble(verilog, ice40=False).decode()
