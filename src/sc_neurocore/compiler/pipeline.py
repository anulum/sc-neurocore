# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Orchestration Pipeline for sc-neurocore's Hardware Compiler

"""Orchestration pipeline for sc-neurocore's hardware compiler.

Provides the automated workflow to lower a stochastic graph from
``MLIREmitter`` through open-source FPGA tools:
1. CIRCT (``circt-opt --export-verilog``) -> Verilog
2. Yosys -> Synthesis (JSON netlist)
3. nextpnr -> Place & Route (ASC / ECP5 config)
4. IcePack / Project Trellis -> Bitstream
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import stat
import subprocess

from sc_neurocore.exceptions import SCCompilerError

logger = logging.getLogger(__name__)

DEFAULT_TOOL_TIMEOUT_SECONDS = 300.0
"""Default per-invocation subprocess timeout in seconds for external EDA tools."""

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


class CompilerPipeline:
    """Coordinate MLIR lowering, synthesis, and place-and-route tool steps.

    The pipeline writes generated artefacts under ``work_dir``, validates
    artefact paths before invoking the external EDA toolchain, enforces a
    bounded subprocess timeout, and fails closed on every tool error.

    Parameters
    ----------
    work_dir : str, default='.tmp/compiler'
        Directory where intermediate and output artefacts are stored.
    timeout : float, default=DEFAULT_TOOL_TIMEOUT_SECONDS
        Positive finite subprocess timeout in seconds applied to each EDA
        tool invocation.
    tool_search_path : str or None, default=None
        Optional ``PATH``-formatted directory list used when resolving external
        EDA binaries via ``shutil.which``; defaults to the process ``PATH``.

    Raises
    ------
    SCCompilerError
        If ``timeout`` is not a finite positive number.
    """

    _ALLOWED_TARGETS = frozenset({"ice40", "ecp5", "gowin", "xilinx"})

    _PNR_DEVICE_SPECS: dict[str, tuple[str, str, str, str]] = {
        "up5k": ("nextpnr-ice40", "--up5k", "--asc", ".asc"),
        "hx1k": ("nextpnr-ice40", "--hx1k", "--asc", ".asc"),
        "hx4k": ("nextpnr-ice40", "--hx4k", "--asc", ".asc"),
        "hx8k": ("nextpnr-ice40", "--hx8k", "--asc", ".asc"),
        "lp1k": ("nextpnr-ice40", "--lp1k", "--asc", ".asc"),
        "lp384": ("nextpnr-ice40", "--lp384", "--asc", ".asc"),
        "lp4k": ("nextpnr-ice40", "--lp4k", "--asc", ".asc"),
        "lp8k": ("nextpnr-ice40", "--lp8k", "--asc", ".asc"),
        "u4k": ("nextpnr-ice40", "--u4k", "--asc", ".asc"),
        "25k": ("nextpnr-ecp5", "--25k", "--textcfg", ".config"),
        "45k": ("nextpnr-ecp5", "--45k", "--textcfg", ".config"),
        "85k": ("nextpnr-ecp5", "--85k", "--textcfg", ".config"),
        "ecp5-25k": ("nextpnr-ecp5", "--25k", "--textcfg", ".config"),
        "ecp5-45k": ("nextpnr-ecp5", "--45k", "--textcfg", ".config"),
        "ecp5-85k": ("nextpnr-ecp5", "--85k", "--textcfg", ".config"),
    }

    def __init__(
        self,
        work_dir: str = ".tmp/compiler",
        *,
        timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
        tool_search_path: str | None = None,
    ) -> None:
        """Initialise the pipeline work directory and validate the tool timeout."""
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0.0
        ):
            raise SCCompilerError("timeout must be a finite positive number.")
        self.work_dir = os.path.realpath(work_dir)
        self.timeout = float(timeout)
        self._tool_search_path = tool_search_path
        os.makedirs(self.work_dir, exist_ok=True)

    @staticmethod
    def _resolve_tool(tool_name: str, search_path: str | None = None) -> str:
        resolved = (
            shutil.which(tool_name)
            if search_path is None
            else shutil.which(tool_name, path=search_path)
        )
        if resolved is None:
            raise FileNotFoundError(tool_name)
        return os.path.realpath(resolved)

    def _resolve_configured_tool(self, tool_name: str) -> str:
        if self._tool_search_path is None:
            return self._resolve_tool(tool_name)
        return self._resolve_tool(tool_name, self._tool_search_path)

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """Restrict output_name to alphanumeric + underscore."""
        sanitized = "".join(c for c in name if c.isalnum() or c == "_")
        if not sanitized:
            raise SCCompilerError(f"Invalid output name: {name!r}")
        return sanitized

    @staticmethod
    def _remove_if_exists(path: str) -> None:
        """Delete a stale output artefact when present."""
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise SCCompilerError(f"Cannot clear compiler output {path!r}") from exc

    @classmethod
    def _write_text(cls, path: str, content: str) -> None:
        """Replace an old directory entry without writing through links."""
        cls._remove_if_exists(path)
        try:
            with open(path, "x", encoding="utf-8") as stream:
                stream.write(content)
        except (OSError, UnicodeError) as exc:
            cls._remove_if_exists(path)
            raise SCCompilerError(f"Cannot write compiler output {path!r}") from exc

    @classmethod
    def _require_product(cls, path: str, tool: str) -> None:
        """Accept only a newly generated, nonempty regular file."""
        try:
            info = os.lstat(path)
        except OSError as exc:
            raise SCCompilerError(f"{tool} produced no accessible output: {path!r}") from exc
        if not stat.S_ISREG(info.st_mode) or not info.st_size or info.st_nlink != 1:
            cls._remove_if_exists(path)
            raise SCCompilerError(f"{tool} produced an empty or linked output: {path!r}")

    def _validate_path(self, path: str) -> str:
        """Ensure path resolves inside ``work_dir``."""
        real = os.path.realpath(path)
        if os.path.commonpath([self.work_dir, real]) != self.work_dir:
            raise SCCompilerError(f"Path escapes work_dir: {path!r}")
        return real

    def _safe_relative_path(self, real_path: str) -> str:
        """Return a strict POSIX relative path under ``work_dir`` safe for EDA scripts."""
        rel = os.path.relpath(real_path, self.work_dir)
        parts = rel.split(os.sep)
        if any(not _SAFE_SEGMENT_RE.fullmatch(part) for part in parts):
            raise SCCompilerError(f"Unsafe artefact path for EDA tool invocation: {real_path!r}")
        return "/".join(parts)

    def compile_mlir_to_verilog(self, mlir_content: str, output_name: str = "top") -> str:
        """Lower ``hw``/``comb`` dialect MLIR to Verilog with ``circt-opt``.

        The emitter (``compiler.mlir_emitter.MLIREmitter``) produces core
        ``hw``/``comb`` dialect MLIR, which ``circt-opt --export-verilog`` lowers
        directly to Verilog. (``firtool`` consumes FIRRTL, not core ``hw``/``comb``,
        so it is not the right entry point for this emitter's output.) The
        exported Verilog is emitted on stdout; the ``-o`` sink receives the
        residual MLIR module and is discarded.

        Parameters
        ----------
        mlir_content : str
            MLIR module text to write to the pipeline work directory.
        output_name : str, default='top'
            Artefact stem for the generated ``.mlir`` and ``.v`` files.

        Returns
        -------
        str
            Absolute path to the generated Verilog file.

        Raises
        ------
        SCCompilerError
            If the output stem is invalid, ``circt-opt`` is missing, it times
            out, exits unsuccessfully, or emits no Verilog module.
        """
        output_name = self._sanitize_name(output_name)
        mlir_path = os.path.join(self.work_dir, f"{output_name}.mlir")
        v_path = os.path.join(self.work_dir, f"{output_name}.v")

        self._remove_if_exists(v_path)
        self._write_text(mlir_path, mlir_content)

        logger.info("Lowering %s to Verilog with circt-opt --export-verilog...", mlir_path)
        try:
            circt_opt = self._resolve_configured_tool("circt-opt")
            completed = subprocess.run(
                [circt_opt, "--export-verilog", mlir_path, "-o", os.devnull],
                check=True,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
            self._remove_if_exists(v_path)
            raise SCCompilerError(
                "circt-opt --export-verilog failed; refusing to emit fallback Verilog. "
                "Install CIRCT circt-opt or run MLIR bundle generation for evidence-only output."
            ) from e

        # CIRCT can successfully export only its banner for an empty IR module.
        if not re.search(r"(?m)^[ \t]*module\s+", completed.stdout):
            raise SCCompilerError("circt-opt produced no Verilog module")
        self._write_text(v_path, completed.stdout)

        return v_path

    def run_synthesis(self, v_path: str, target_fpga: str = "ice40") -> str:
        """Run Yosys synthesis and return the generated JSON netlist path.

        Parameters
        ----------
        v_path : str
            Verilog source path under ``work_dir`` whose relative segments use
            only safe identifier characters.
        target_fpga : str, default='ice40'
            Yosys synthesis target name (``ice40``, ``ecp5``, ``gowin``, or
            ``xilinx``).

        Returns
        -------
        str
            Absolute path to the generated ``.json`` netlist under ``work_dir``.

        Raises
        ------
        SCCompilerError
            If ``v_path`` escapes ``work_dir``, contains unsafe script
            characters, collides with the output path, ``target_fpga`` is
            unknown, or ``yosys`` fails to produce a fresh nonempty file.
        """
        v_path = self._validate_path(v_path)
        rel_v = self._safe_relative_path(v_path)
        if target_fpga not in self._ALLOWED_TARGETS:
            raise SCCompilerError(f"Unknown target FPGA: {target_fpga!r}")

        base = os.path.splitext(v_path)[0]
        json_path = f"{base}.json"
        if json_path == v_path:
            raise SCCompilerError(f"Synthesis input path collides with output path: {v_path!r}")
        rel_base = os.path.splitext(rel_v)[0]
        rel_json = f"{rel_base}.json"
        rel_script = f"{rel_base}_synth.ys"
        script_path = f"{base}_synth.ys"

        logger.info("Synthesising %s for %s...", rel_v, target_fpga)
        # Keep only validated relative paths in the Yosys script and run with
        # cwd=work_dir so metacharacters in work_dir or filenames cannot inject
        # Yosys commands. Use write_json so all four targets (including xilinx)
        # emit a JSON netlist uniformly.
        script = f"read_verilog {rel_v}\nsynth_{target_fpga}\nwrite_json {rel_json}\n"
        self._remove_if_exists(json_path)
        self._write_text(script_path, script)

        try:
            yosys = self._resolve_configured_tool("yosys")
            subprocess.run(
                [yosys, "-s", rel_script],
                check=True,
                cwd=self.work_dir,
                timeout=self.timeout,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
            self._remove_if_exists(json_path)
            raise SCCompilerError(
                f"yosys synthesis failed for target {target_fpga!r}; "
                "refusing to return stale netlist."
            ) from e

        self._require_product(json_path, "yosys")
        return json_path

    def run_pnr(self, json_path: str, target_device: str = "up5k") -> str:
        """Run nextpnr place-and-route for ``target_device`` and return the output path.

        Parameters
        ----------
        json_path : str
            Synthesised JSON netlist path under ``work_dir`` whose relative
            segments use only safe identifier characters.
        target_device : str, default='up5k'
            Allowlisted iCE40 (``up5k``, ``hx1k``, ``hx4k``, ``hx8k``,
            ``lp1k``, ``lp384``, ``lp4k``, ``lp8k``, ``u4k``) or ECP5
            (``25k``, ``45k``, ``85k``, ``ecp5-25k``, ``ecp5-45k``,
            ``ecp5-85k``) device identifier.

        Returns
        -------
        str
            Absolute path to the generated ``.asc`` (iCE40) or ``.config``
            (ECP5) place-and-route artefact under ``work_dir``.

        Raises
        ------
        SCCompilerError
            If ``json_path`` escapes ``work_dir``, contains unsafe characters,
            collides with the output path, ``target_device`` is unknown, or
            ``nextpnr`` fails to produce a fresh nonempty file.
        """
        json_path = self._validate_path(json_path)
        rel_json = self._safe_relative_path(json_path)
        spec = self._PNR_DEVICE_SPECS.get(target_device)
        if spec is None:
            raise SCCompilerError(f"Unknown target device: {target_device!r}")
        tool_name, device_flag, output_flag, output_ext = spec

        base = os.path.splitext(json_path)[0]
        output_path = f"{base}{output_ext}"
        if output_path == json_path:
            raise SCCompilerError(f"PnR input path collides with output path: {json_path!r}")
        rel_output = f"{os.path.splitext(rel_json)[0]}{output_ext}"

        logger.info("Running P&R for %s...", target_device)

        self._remove_if_exists(output_path)
        try:
            nextpnr = self._resolve_configured_tool(tool_name)
            pnr_cmd = [nextpnr, device_flag, "--json", rel_json, output_flag, rel_output]
            subprocess.run(
                pnr_cmd,
                check=True,
                cwd=self.work_dir,
                timeout=self.timeout,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
            self._remove_if_exists(output_path)
            raise SCCompilerError(
                f"{tool_name} failed for target device {target_device!r}; "
                "refusing to return stale place-and-route output."
            ) from e

        self._require_product(output_path, tool_name)
        return output_path
