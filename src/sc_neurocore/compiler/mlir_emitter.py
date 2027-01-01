# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — MLIR / CIRCT Emitter for Stochastic Computing pipelines

"""Emit hardware MLIR for stochastic circuits and optionally export Verilog with CIRCT."""

import json
import os
import re
import shutil
import stat

# External CIRCT tools are invoked with fixed argv lists and shell=False.
import subprocess  # nosec B404
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, List

from ..exceptions import SCCompilerError
from ..hdl_gen._ident import sanitize_ident


@dataclass
class MLIRNode:
    """Operation record emitted into the dependency-free MLIR text builder."""

    op_type: str
    inputs: List[str]
    output: str
    attributes: dict[str, Any]


@dataclass(frozen=True)
class MLIRBundle:
    """Generated MLIR file, optional lowered Verilog, and evidence manifest."""

    output_dir: str
    mlir_path: str
    manifest_path: str
    module_name: str
    node_count: int
    op_counts: dict[str, int]
    circt_opt_path: str | None
    verilog_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable manifest representation."""
        return asdict(self)


class MLIREmitter:
    """Build a stochastic circuit and translate its operations into MLIR for CIRCT.

    Parameters
    ----------
    module_name : str, default="sc_neurocore_top"
        Name of the top module and stem of the generated files.
    """

    def __init__(self, module_name: str = "sc_neurocore_top") -> None:
        self.module_name = module_name
        self.nodes: List[MLIRNode] = []
        self._wire_counter = 0
        self._instance_counter = 0

    def get_wire(self) -> str:
        """Allocate the next SSA wire name for emitted MLIR operations."""
        self._wire_counter += 1
        return f"%w{self._wire_counter}"

    def _sanitize_ssa_name(self, name: str, context: str) -> str:
        ident = name[1:] if name.startswith("%") else name
        return f"%{sanitize_ident(ident, context=context)}"

    def emit_and(self, lhs: str, rhs: str) -> str:
        """Emit a comb.and operation for stochastic multiplication."""
        out = self.get_wire()
        self.nodes.append(MLIRNode("comb.and", [lhs, rhs], out, {}))
        return out

    def emit_lfsr(self, width: int, seed: int) -> str:
        """Emit a clocked, parametric ``sc_lfsr`` instance for CIRCT lowering.

        Each call produces a uniquely named ``hw.instance`` of the parametric
        ``sc_lfsr`` extern (``WIDTH``/``SEED`` as ``i32`` module parameters,
        ``clk``/``rst`` wired from the enclosing module). Uniqueness of the
        instance symbol is required — CIRCT rejects duplicate instance names in
        one module.
        """
        out = self.get_wire()
        self._instance_counter += 1
        self.nodes.append(
            MLIRNode(
                "hw.instance",
                [],
                out,
                {
                    "sym_name": f"lfsr{self._instance_counter}",
                    "module": "sc_lfsr",
                    "parameters": {"WIDTH": width, "SEED": seed},
                },
            )
        )
        return out

    def emit_xor(self, lhs: str, rhs: str) -> str:
        """Emit a comb.xor operation."""
        out = self.get_wire()
        self.nodes.append(MLIRNode("comb.xor", [lhs, rhs], out, {}))
        return out

    def emit_mux(self, cond: str, true_val: str, false_val: str) -> str:
        """Emit a comb.mux operation for SC scaled addition."""
        out = self.get_wire()
        self.nodes.append(MLIRNode("comb.mux", [cond, true_val, false_val], out, {}))
        return out

    def generate(self) -> str:
        """Generate CIRCT-consumable ``hw``/``comb`` dialect MLIR for the module.

        Each instantiated module has a parametric external declaration.
        The operations take one-bit signals. CIRCT checks the wiring when
        asked to verify the generated module. An invalid hardware name
        raises ``ValueError`` during identifier validation.

        Returns
        -------
        str
            The external declarations and the hardware module in MLIR.

        Raises
        ------
        SCCompilerError
            The graph contains an operation the emitter cannot translate.
        """
        lines: list[str] = []
        safe_module_name = sanitize_ident(self.module_name, context="module name")

        # Declare each instantiated sub-module as a parametric extern exactly
        # once, so the emitted module is self-contained and CIRCT can resolve
        # every ``hw.instance`` reference. Emitting instances of an undeclared
        # symbol makes the MLIR unverifiable.
        extern_signatures: dict[str, str] = {}
        for node in self.nodes:
            if node.op_type != "hw.instance":
                continue
            module = sanitize_ident(node.attributes["module"], context="module name")
            if module in extern_signatures:
                continue
            param_decl = ", ".join(f"{name}: i32" for name in node.attributes["parameters"])
            generic = f"<{param_decl}>" if param_decl else ""
            extern_signatures[module] = (
                f"hw.module.extern @{module}{generic}(in %clk: i1, in %rst: i1, out out: i1)"
            )
        lines.extend(extern_signatures.values())

        lines.append(f"hw.module @{safe_module_name}(in %clk: i1, in %rst: i1, out out: i1) {{")

        for node in self.nodes:
            ins = ", ".join(
                self._sanitize_ssa_name(inp, context="signal name") for inp in node.inputs
            )
            safe_output = self._sanitize_ssa_name(node.output, context="signal name")
            if node.op_type == "comb.and":
                lines.append(f"  {safe_output} = comb.and {ins} : i1")
            elif node.op_type == "comb.xor":
                lines.append(f"  {safe_output} = comb.xor {ins} : i1")
            elif node.op_type == "comb.mux":
                c, t, f = node.inputs
                lines.append(
                    f"  {safe_output} = comb.mux "
                    f"{self._sanitize_ssa_name(c, context='signal name')}, "
                    f"{self._sanitize_ssa_name(t, context='signal name')}, "
                    f"{self._sanitize_ssa_name(f, context='signal name')} : i1"
                )
            elif node.op_type == "hw.instance":
                sym_name = sanitize_ident(node.attributes["sym_name"], context="signal name")
                module_name = sanitize_ident(node.attributes["module"], context="module name")
                param_bind = ", ".join(
                    f"{sanitize_ident(name, context='parameter name')}: i32 = {value}"
                    for name, value in node.attributes["parameters"].items()
                )
                generic = f"<{param_bind}>" if param_bind else ""
                lines.append(
                    f'  {safe_output} = hw.instance "{sym_name}" @{module_name}{generic}'
                    "(clk: %clk: i1, rst: %rst: i1) -> (out: i1)"
                )
            else:
                raise SCCompilerError(f"Unsupported MLIR operation: {node.op_type!r}")

        if self.nodes:
            last_wire = self._sanitize_ssa_name(self.nodes[-1].output, context="signal name")
            lines.append(f"  hw.output {last_wire} : i1")
        else:
            # An empty pipeline still has to drive its single output port with a
            # typed constant — ``hw.output`` cannot reference a bare literal.
            lines.append("  %c0_i1 = hw.constant false")
            lines.append("  hw.output %c0_i1 : i1")
        lines.append("}")
        return "\n".join(lines)

    def write_bundle(
        self,
        output_dir: str | Path,
        *,
        circt_opt: str = "circt-opt",
        run_circt: bool = False,
    ) -> MLIRBundle:
        """Write MLIR plus a manifest describing CIRCT lowering readiness.

        The helper is evidence-first: by default (``run_circt=False``) it records
        whether ``circt-opt`` is available but does not run it. Set
        ``run_circt=True`` to verify and lower the module through ``circt-opt``,
        emitting Verilog and recording genuine execution evidence; it fails
        closed if the tool is missing or rejects the MLIR.
        """
        return generate_mlir_bundle(self, output_dir, circt_opt=circt_opt, run_circt=run_circt)


def _lower_with_circt(circt_opt: str, mlir_path: Path, verilog_path: Path) -> None:
    """Verify then lower MLIR to Verilog with ``circt-opt``, failing closed.

    Runs ``circt-opt --verify-diagnostics`` followed by ``circt-opt
    --export-verilog`` (the exported Verilog arrives on stdout; the ``-o`` sink
    is discarded). Raises :class:`SCCompilerError` if either step fails, so a
    bundle never records a lowering that did not actually succeed.
    """
    # A relative source keeps diagnostic locations and Verilog comments valid
    # after publication. Resolve the executable before changing the tool's cwd.
    executable = os.path.abspath(circt_opt)
    verify = subprocess.run(  # nosec B603
        [executable, "--verify-diagnostics", mlir_path.name],
        cwd=mlir_path.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        raise SCCompilerError(
            f"circt-opt --verify-diagnostics rejected the emitted MLIR:\n{verify.stderr}"
        )
    # The same resolved binary receives only literal flags and the local MLIR path.
    export = subprocess.run(  # nosec B603
        [executable, "--export-verilog", mlir_path.name, "-o", os.devnull],
        cwd=mlir_path.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if export.returncode != 0:
        raise SCCompilerError(f"circt-opt --export-verilog failed:\n{export.stderr}")
    if not re.search(r"(?m)^[ \t]*module\s+", export.stdout):
        raise SCCompilerError("circt-opt --export-verilog produced no Verilog module")
    verilog_path.write_text(export.stdout, encoding="utf-8")


def _matches_text(path: Path, text: str) -> bool:
    """Compare a regular file with the bytes the text writer would produce.

    Parameters
    ----------
    path : Path
        Bundle member to compare without following a symbolic link.
    text : str
        Proposed UTF-8 text before platform newline translation.

    Returns
    -------
    bool
        Whether the bytes match exactly. Read at most one byte beyond the expected end.
    """
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return False
        expected = text.replace("\n", os.linesep).encode("utf-8")
        with path.open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except FileNotFoundError:
        return False


def _write_bundle_files(bundle: MLIRBundle, text: str, tool: str, metadata: str) -> None:
    """Prepare the complete bundle before replacing files, with the manifest last."""
    source = Path(bundle.mlir_path)
    manifest = Path(bundle.manifest_path)
    destinations = [source, manifest]
    if bundle.verilog_path is not None:
        destinations.insert(0, Path(bundle.verilog_path))
    for path in destinations:
        if path.is_dir():
            raise IsADirectoryError(path)

    with TemporaryDirectory(dir=bundle.output_dir) as work:
        draft = Path(work)
        candidate = draft / source.name
        candidate.write_text(text, encoding="utf-8")
        if bundle.verilog_path is not None:
            try:
                if bundle.circt_opt_path is None:
                    raise SCCompilerError(
                        f"run_circt=True requires {tool!r} on PATH; refusing to "
                        "record a CIRCT lowering that was never executed."
                    )
                _lower_with_circt(
                    bundle.circt_opt_path, candidate, draft / Path(bundle.verilog_path).name
                )
            except SCCompilerError:
                # Leave the first failing input for direct reproduction.
                if not source.exists():
                    candidate.replace(source)
                raise
        (draft / manifest.name).write_text(metadata, encoding="utf-8")
        for destination in destinations:
            (draft / destination.name).replace(destination)


def generate_mlir_bundle(
    emitter: MLIREmitter,
    output_dir: str | Path,
    *,
    circt_opt: str = "circt-opt",
    run_circt: bool = False,
) -> MLIRBundle:
    """Write a CIRCT-ready MLIR file, a manifest, and optionally lowered Verilog.

    Parameters
    ----------
    emitter : MLIREmitter
        Hardware graph to generate and count.
    output_dir : str | Path
        Directory for the module and its manifest.
    circt_opt : str, default="circt-opt"
        Tool name on PATH or path to the executable.
    run_circt : bool, default=False
        Verify and export with CIRCT. The default only records tool availability.

    Returns
    -------
    MLIRBundle
        Paths and operation counts. Only a successful lowering includes a Verilog path.

    Notes
    -----
    Before writing, the emitter rejects an invalid name with ``ValueError``
    and an unsupported operation with ``SCCompilerError``. A directory in
    place of a required file raises ``IsADirectoryError``.

    If the requested tool is missing, refuses verification or export, or
    emits no Verilog module, the caller receives ``SCCompilerError``.
    With lowering disabled, two byte-identical files retain their timestamps.
    Requested verification and export always run.
    A first tool failure leaves the MLIR for diagnosis. A failed lowering
    preserves the previous source, Verilog and manifest.
    """
    out = Path(output_dir).expanduser()
    safe_module_name = sanitize_ident(emitter.module_name, context="module name")
    mlir_path = out / f"{safe_module_name}.mlir"
    manifest_path = out / "mlir_bundle_manifest.json"

    mlir_text = emitter.generate() + "\n"
    out.mkdir(parents=True, exist_ok=True)

    op_counts = dict(sorted(Counter(node.op_type for node in emitter.nodes).items()))
    circt_opt_path = shutil.which(circt_opt)

    verilog_path = out / f"{safe_module_name}.v" if run_circt else None

    executed = verilog_path is not None
    manifest = {
        "schema": "sc-neurocore.mlir_bundle_manifest.v1",
        "module_name": safe_module_name,
        "mlir_path": str(mlir_path),
        "node_count": len(emitter.nodes),
        "op_counts": op_counts,
        "dialects": ["hw", "comb", "seq"],
        "circt": {
            "tool": circt_opt,
            "tool_path": circt_opt_path,
            "available": circt_opt_path is not None,
            "executed": executed,
        },
        "claim_status": {
            "mlir_emitted": True,
            "circt_lowering_executed": executed,
            "verilog_generated_from_mlir": executed,
            "reason": (
                f"circt-opt verified the MLIR and exported Verilog to {verilog_path}."
                if executed
                else "Bundle contains CIRCT-ready MLIR text and tool-availability "
                "metadata; set run_circt=True to verify and lower it with circt-opt."
            ),
        },
    }
    bundle = MLIRBundle(
        output_dir=str(out),
        mlir_path=str(mlir_path),
        manifest_path=str(manifest_path),
        module_name=safe_module_name,
        node_count=len(emitter.nodes),
        op_counts=op_counts,
        circt_opt_path=circt_opt_path,
        verilog_path=str(verilog_path) if verilog_path is not None else None,
    )
    metadata = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if run_circt or not (
        _matches_text(mlir_path, mlir_text) and _matches_text(manifest_path, metadata)
    ):
        _write_bundle_files(bundle, mlir_text, circt_opt, metadata)
    return bundle
