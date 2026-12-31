# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware deployment command

"""Deploy NIR or trusted PyTorch models into FPGA and browser artefacts."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from sc_neurocore.hdl.native_tools import absolute_tool_path
from sc_neurocore.hdl.yosys import YOSYS_MAKE_COMMAND, run_yosys

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MAX_DEPLOY_DENSE_PARAMS = 20_000_000
_TOP_MODULE = "sc_deploy_lif"


def add_deploy_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the model deployment command.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction[argparse.ArgumentParser]
        Top-level command registry.
    """
    parser = subparsers.add_parser(
        "deploy",
        help="Build an FPGA or browser deployment from a model",
        description="Convert a NIR graph or trusted dense PyTorch checkpoint into deployable artefacts.",
    )
    parser.add_argument("model", nargs="?", help="NIR graph or PyTorch checkpoint")
    parser.add_argument(
        "--target",
        default="ice40",
        choices=["ice40", "ecp5", "artix7", "zynq", "web"],
    )
    parser.add_argument("--output", "-o", default="build", help="Deployment output directory")
    parser.add_argument(
        "--dt", type=float, default=None, help="Model timestep (recorded clock, otherwise 1)"
    )
    parser.add_argument("--T", type=int, default=256, help="Stochastic bitstream length")
    parser.add_argument(
        "--checkpoint-sha256",
        default=None,
        help="Required SHA-256 digest for .pt/.pth checkpoint inputs",
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help=(
            "Samples .npy in the checkpoint's input format, values in [0, 1]: calibrates "
            "ReLU thresholds and measures the target fixed-point fit"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace files of the output directory that differ from those of this deployment",
    )
    accept_tool_timeout(parser)
    parser.set_defaults(handler=run_deploy)


def accept_tool_timeout(parser: argparse.ArgumentParser) -> None:
    """Add the time limit of the synthesis tools to a command.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Command that can start :func:`run_auto_synthesis`.
    """
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_seconds,
        default=None,
        help="End a synthesis tool that runs longer; without it a tool takes the time it needs",
    )


def _positive_seconds(text: str) -> float:
    """Read a number of seconds from the command line."""
    seconds = float(text)
    if not (math.isfinite(seconds) and seconds > 0):
        raise argparse.ArgumentTypeError(f"not a positive number of seconds: {text}")
    return seconds


def run_deploy(args: argparse.Namespace) -> int:
    """Deploy one model through the selected target workflow.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed deployment arguments.

    Returns
    -------
    int
        Zero on success, otherwise one for an invalid or failed deployment.
    """
    if not args.model:
        print(
            "Error: deploy requires a model file. Usage: "
            "sc-neurocore deploy model.nir --target artix7"
        )
        return 1
    return _deploy_model(
        str(args.model),
        str(args.target),
        str(args.output),
        args.dt,
        int(args.T),
        checkpoint_sha256=args.checkpoint_sha256,
        calibration_path=args.calibration,
        overwrite=args.overwrite,
        timeout_s=args.timeout_seconds,
    )


def _is_valid_sha256_digest(value: str) -> bool:
    return bool(_SHA256_RE.fullmatch(value))


def _load_nir(model_path: str, dt: float | None) -> Any:
    """Read a NIR file at its own timestep or the given one; None after printing a refusal."""
    from sc_neurocore.nir_bridge import from_nir
    from sc_neurocore.refusals import AuthoredRefusal

    if not Path(model_path).is_file():
        print(f"Error: model file not found: {model_path}")
        return None
    try:
        return from_nir(model_path, dt=dt)
    except AuthoredRefusal as refusal:
        print(f"Error: {refusal}")
    except (OSError, TypeError, ValueError):
        print(f"Error: {model_path} is not a NIR graph that can be read")
    return None


def _deploy_model(
    model_path: str,
    target: str,
    output_dir: str,
    dt: float | None,
    bitstream_length: int,
    *,
    checkpoint_sha256: str | None = None,
    calibration_path: str | None = None,
    overwrite: bool = False,
    timeout_s: float | None = None,
) -> int:
    """Deploy a model to FPGA or browser artefacts.

    Parameters
    ----------
    model_path : str
        NIR graph or trusted PyTorch checkpoint path.
    target : str
        Hardware family or ``web`` deployment target.
    output_dir : str
        Destination directory for generated artefacts.
    dt : float | None
        Timestep of the model, or ``None`` for the one that a NIR file states.
    bitstream_length : int
        Stochastic bitstream length used by the generated workload model.
    checkpoint_sha256 : str | None, default=None
        Required digest for PyTorch checkpoint inputs.
    calibration_path : str | None, default=None
        Samples for ReLU calibration and the target fixed-point report.
    overwrite : bool, default=False
        Replace project files that differ from those of this deployment.
    timeout_s : float | None, default=None
        Limit for each synthesis tool in seconds.

    Returns
    -------
    int
        Zero on success, otherwise one for a rejected or failed deployment.
    """
    import os

    os.makedirs(output_dir, exist_ok=True)
    print("SC-NeuroCore Deploy")
    print(f"  Model:  {model_path}")
    print(f"  Target: {target}")
    print(f"  Output: {output_dir}")
    print()

    if target == "web":
        return _deploy_web(model_path, output_dir, dt, bitstream_length)

    deployment_layer_sizes = [(1, 1)]
    ext = os.path.splitext(model_path)[1].lower()
    if ext not in (".nir", ".pt", ".pth"):
        print(f"Error: unsupported file format '{ext}'. Supported: .nir, .pt")
        return 1
    files = _project_files(target, converted=ext != ".nir")
    if not overwrite and _holds_other_files(output_dir, files):
        return 1

    # Step 1: Load model
    if ext == ".nir":
        network = _load_nir(model_path, dt)
        if network is None:
            return 1
        print(f"[1/5] Loaded {len(network.topo_order)} nodes, timestep {network.dt!r}")
        print("[2/5] The NIR graph is validated only; no RTL is generated for it")
    else:
        print("[1/5] Loading the trusted PyTorch checkpoint and converting its network...")
        if not checkpoint_sha256:
            print(
                "Error: deploy requires --checkpoint-sha256 for .pt/.pth inputs "
                "(fail-closed trusted checkpoint loading)."
            )
            return 1
        if not _is_valid_sha256_digest(checkpoint_sha256):
            print("Error: --checkpoint-sha256 must be exactly 64 hexadecimal characters.")
            return 1
        from sc_neurocore.security.checkpoint_loading import (
            CheckpointContentError,
            CheckpointTrustError,
            safe_load_checkpoint,
        )

        try:
            state = safe_load_checkpoint(
                model_path,
                trusted_sha256={model_path: checkpoint_sha256},
                map_location="cpu",
            )
        except (CheckpointContentError, CheckpointTrustError) as exc:
            print(f"Error: {exc}")
            return 1
        converted = _convert_checkpoint(
            state, output_dir, target, bitstream_length, checkpoint_sha256, calibration_path
        )
        if converted is None:
            return 1
        deployment_layer_sizes = converted

    # Steps 3 to 5: Write the project
    for name, text in files.items():
        path = Path(output_dir, name)
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    template = files[f"{_TOP_MODULE}.sv"]
    modules = sum(name.startswith("hdl/") for name in files)
    print("[3/5] Generating the generic LIF RTL template (it carries no trained weights)...")
    print(f"  Generated {len(template)} chars -> {os.path.join(output_dir, _TOP_MODULE)}.sv")
    print("[4/5] Copying HDL modules...")
    print(f"  Copied {modules} Verilog modules to {os.path.join(output_dir, 'hdl')}/")
    print("[5/5] Generating project files...")
    if "Makefile" in files:
        print(f"  Makefile for {target} (Yosys flow)")
    else:
        print(f"  project.tcl for {target} (Vivado flow)")
    from sc_neurocore.edge.power_thermal import PowerThermalConfig, write_power_thermal_model

    power_model_path = write_power_thermal_model(
        output_dir,
        PowerThermalConfig(
            target=target,
            layer_sizes=tuple(deployment_layer_sizes),
            bitstream_length=bitstream_length,
            clock_mhz=100.0,
        ),
    )
    print(f"  Power/thermal model -> {power_model_path}")

    # Step 6: Auto-synthesize if open-source toolchain available
    cfg = TARGET_CONFIGS[target]
    if cfg["tool"] != "yosys" or shutil.which("yosys") is None:
        print()
        print(f"Deploy complete. Project in {output_dir}/")
        _print_next_step(output_dir, cfg["tool"])
        return 0
    synth_ok = run_auto_synthesis(output_dir, target, _TOP_MODULE, cfg, timeout_s=timeout_s)
    print()
    print(f"Deploy complete. Project in {output_dir}/")
    if synth_ok:
        print("Synthesis succeeded. Results in output directory.")
        return 0
    print("Synthesis flow failed (errors above). The generated project is kept.")
    return 1


def _print_next_step(output_dir: str, tool: str) -> None:
    """Say how to synthesise the project where ``deploy`` could not do it."""
    if tool == "yosys":
        print("Yosys not found. To synthesize manually:")
        print(f"  cd {output_dir} && make synth")
    else:
        print("Vivado project generated. To synthesize:")
        print(f"  cd {output_dir} && vivado -mode batch -source project.tcl")


def _deploy_web(model_path: str, output_dir: str, dt: float | None, bitstream_length: int) -> int:
    """Write the browser deployment and return the status of the command."""
    from sc_neurocore.edge.web_deploy import WebDeploymentConfig, build_web_deployment

    if model_path.lower().endswith(".nir"):
        network = _load_nir(model_path, dt)
        if network is None:
            return 1
        dt = network.dt
    try:
        config = WebDeploymentConfig(
            dt=1.0 if dt is None else dt, bitstream_length=bitstream_length
        )
        manifest = build_web_deployment(model_path, output_dir, config)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    print("[1/1] Browser deployment scaffold generated")
    print(f"  Manifest: {Path(output_dir, manifest.artefacts['manifest'])}")
    print(f"  Entry:    {Path(output_dir, manifest.artefacts['html'])}")
    return 0


def run_auto_synthesis(
    output_dir: str,
    target: str,
    top_module: str,
    cfg: dict[str, str],
    *,
    sources: Sequence[str] | None = None,
    timeout_s: float | None = None,
) -> bool:
    """Run the open-source synthesis flow when its tools are installed.

    Parameters
    ----------
    output_dir : str
        Directory holding the Verilog sources; outputs are written there.
    target : str
        Target identifier used in status output.
    top_module : str
        Top-module name.
    cfg : dict[str, str]
        Device family, part, package, and tool configuration.
    sources : Sequence[str] | None, default=None
        Verilog files to read, relative to ``output_dir``. ``None`` reads
        ``<top_module>.sv``, the one file that the design of ``deploy`` needs.
        ``compile`` passes the one ``<module>.v`` it writes.
    timeout_s : float | None, default=None
        Limit for each tool in seconds. ``None`` lets a tool take the time it needs:
        that depends on the design and on the computer.

    Returns
    -------
    bool
        ``True`` when Yosys and every later step that ran (nextpnr place and
        route, bitstream packing) succeeded. A later step whose tool is not
        installed is skipped with a message. ``False`` when Yosys is not
        installed, or when any step could not be started, failed or exceeded the limit.
    """
    if sources is None:
        sources = [f"{top_module}.sv"]
    try:
        return _run_flow(output_dir, top_module, cfg, sources, timeout_s)
    except subprocess.TimeoutExpired as expired:
        print(f"  {Path(expired.cmd[0]).name} did not end within {timeout_s:g} s.")
        return False
    except OSError as refused:
        print(f"  {refused.filename} could not be started: {refused.strerror}.")
        return False


def _run_flow(
    output_dir: str,
    top_module: str,
    cfg: dict[str, str],
    sources: Sequence[str],
    timeout_s: float | None,
) -> bool:
    """Run Yosys, nextpnr and the packer as far as they are installed."""
    import os

    yosys = absolute_tool_path(shutil.which("yosys"))
    if not yosys:
        return False

    print()
    print("[6/6] Running Yosys synthesis...")
    verilog_files = " ".join(sources)
    synth_cmd = f"synth_{cfg['family']}"
    yosys_script = (
        f"read_verilog -sv {verilog_files}; "
        f"{synth_cmd} -top {top_module}; "
        # Yosys 0.70 emits portless $scopeinfo debug cells when it flattens a
        # hierarchy; nextpnr 0.6 cannot place them.
        "delete t:$scopeinfo; "
        f"write_json {top_module}.json; stat"
    )
    result = run_yosys([yosys, "-p", yosys_script], cwd=output_dir, timeout=timeout_s)
    if result.returncode != 0:
        print("  Yosys synthesis failed:")
        _print_tool_errors(result.stderr)
        return False
    statistics = result.stdout.rpartition(f"=== {top_module} ===")[2]
    for line in statistics.partition("End of script")[0].splitlines():
        if line.strip():
            print(f"  {line}")
    print(f"  Synthesis JSON: {os.path.join(output_dir, top_module + '.json')}")

    # Place and route only when nextpnr is installed; a missing tool skips the step.
    pnr_name = f"nextpnr-{cfg['family']}"
    pnr_tool = absolute_tool_path(shutil.which(pnr_name))
    if not pnr_tool:
        print(f"  Place-and-route skipped ({pnr_name} not found).")
        return True
    print("  Running nextpnr place-and-route...")
    # nextpnr-ice40 writes an IceStorm .asc that icepack packs; nextpnr-ecp5
    # takes no --asc and writes a Trellis text configuration for ecppack.
    placed, pack_tool, bitstream = _PLACED_OUTPUTS[cfg["family"]]
    placed_file = f"{top_module}.{placed[1]}"
    pnr_result = _run_tool(
        [
            pnr_tool,
            f"--{cfg['device']}",
            "--json",
            f"{top_module}.json",
            placed[0],
            placed_file,
            "--package",
            cfg["package"],
        ],
        output_dir,
        timeout_s,
    )
    if pnr_result.returncode != 0:
        print("  PnR failed (nextpnr error). Synthesis JSON still available.")
        _print_tool_errors(pnr_result.stderr)
        return False
    print(f"  PnR succeeded: {placed_file}")

    # Pack a bitstream only when the family's packer is installed.
    pack_bin = absolute_tool_path(shutil.which(pack_tool))
    if not pack_bin:
        print(f"  Bitstream skipped ({pack_tool} not found).")
        return True
    bitstream_file = f"{top_module}.{bitstream}"
    pack_result = _run_tool([pack_bin, placed_file, bitstream_file], output_dir, timeout_s)
    bin_path = os.path.join(output_dir, bitstream_file)
    if pack_result.returncode != 0 or not os.path.exists(bin_path):
        print(f"  Bitstream packing failed ({pack_tool} wrote no {bitstream_file}).")
        _print_tool_errors(pack_result.stderr)
        return False
    size_kb = os.path.getsize(bin_path) / 1024
    print(f"  Bitstream: {bin_path} ({size_kb:.1f} KB)")
    return True


def _run_tool(
    command: list[str], cwd: str, timeout_s: float | None
) -> subprocess.CompletedProcess[str]:
    """Run one synthesis tool in the project folder and keep what it prints.

    A design may print any byte into the log of a tool, so nothing in the log stops the flow.
    """
    return subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )


def _print_tool_errors(stderr: str | None) -> None:
    """Print the first five errors a tool names, or its last five lines if it names none.

    nextpnr writes a histogram of the timing slack after its errors, so the end of
    its output does not say why it failed.
    """
    lines = (stderr or "").splitlines()
    for line in [line for line in lines if "ERROR:" in line][:5] or lines[-5:]:
        print(f"    {line}")


#: Per FPGA family: nextpnr's placed-design option and file suffix, the packer,
#: and the bitstream suffix the packer writes.
_PLACED_OUTPUTS: dict[str, tuple[tuple[str, str], str, str]] = {
    "ice40": (("--asc", "asc"), "icepack", "bin"),
    "ecp5": (("--textcfg", "config"), "ecppack", "bit"),
}

TARGET_CONFIGS: dict[str, dict[str, str]] = {
    "ice40": {"family": "ice40", "device": "hx8k", "package": "ct256", "tool": "yosys"},
    "ecp5": {"family": "ecp5", "device": "85k", "package": "CABGA381", "tool": "yosys"},
    "artix7": {"family": "xc7a", "device": "xc7a100t", "package": "csg324", "tool": "vivado"},
    "zynq": {"family": "xc7z", "device": "xc7z020", "package": "clg400", "tool": "vivado"},
}


def _project_files(target: str, *, converted: bool) -> dict[str, str]:
    """Return the text of each project file by its path below the output directory."""
    from sc_neurocore.compiler.equation_compiler import equation_to_fpga
    from sc_neurocore.hdl.resources import baseline_primitive_text, list_baseline_primitive_rtl

    _, template = equation_to_fpga(
        "dv/dt = (-v + I) / tau",
        threshold="v > 1.0",
        reset="v = 0.0",
        params={"tau": 20.0},
        module_name=_TOP_MODULE,
    )
    script_name, script = _build_script(target)
    readme = f"""# SC-NeuroCore Deployment — {target}

Generated by `sc-neurocore deploy`.

## Files
- `{_TOP_MODULE}.sv` — Generic LIF neuron template (Q8.8 fixed-point); it does
  not carry the deployed model's weights
- `hdl/` — SC-NeuroCore Verilog library (encoders, synapses, layers) for a
  design of your own; the template needs none of it, so the build does not read it
- `{script_name}` — Build script
{_CONVERTED_FILES if converted else ""}
## Build
{"make synth" if script_name == "Makefile" else "vivado -mode batch -source project.tcl"}
"""
    library = {
        f"hdl/{name}": baseline_primitive_text(name, ice40=target == "ice40")
        for name in list_baseline_primitive_rtl()
    }
    return {f"{_TOP_MODULE}.sv": template, **library, script_name: script, "README.md": readme}


def _build_script(target: str) -> tuple[str, str]:
    """Return the name and the text of the build script for a hardware family."""
    cfg = TARGET_CONFIGS[target]
    if cfg["tool"] == "vivado":
        return (
            "project.tcl",
            f"""# SC-NeuroCore Deploy — {target} Vivado project
create_project sc_deploy vivado -part {cfg["device"]}{cfg["package"]}-1
# Add the modules of hdl/ that a design of your own uses.
add_files {_TOP_MODULE}.sv
set_property top {_TOP_MODULE} [current_fileset]
launch_runs synth_1 -jobs 4
wait_on_run synth_1
launch_runs impl_1 -jobs 4
wait_on_run impl_1
""",
        )
    (placed_option, placed_suffix), packer, bitstream = _PLACED_OUTPUTS[cfg["family"]]
    return (
        "Makefile",
        f"""# SC-NeuroCore Deploy — {target} target
TOP = {_TOP_MODULE}
DEVICE = {cfg["device"]}

# Add the modules of hdl/ that a design of your own uses.
VERILOG_FILES = {_TOP_MODULE}.sv

.PHONY: synth pnr bitstream clean

synth:
\t{YOSYS_MAKE_COMMAND} -p "read_verilog -sv $(VERILOG_FILES); synth_{cfg["family"]} -top $(TOP); delete t:\\$$scopeinfo; write_json $(TOP).json; stat"

pnr: synth
\tnextpnr-{cfg["family"]} --{cfg["device"]} --json $(TOP).json {placed_option} $(TOP).{placed_suffix} --package {cfg["package"]}

bitstream: pnr
\t{packer} $(TOP).{placed_suffix} $(TOP).{bitstream}

clean:
\trm -f *.json *.{placed_suffix} *.{bitstream}
""",
    )


def _holds_other_files(output_dir: str, files: dict[str, str]) -> bool:
    """Print the files of the output directory that a deployment would change, if there are any."""
    changed = _changed_files(output_dir, files)
    if changed:
        print(f"Error: {output_dir} holds files that differ from those of this deployment:")
        for name in changed:
            print(f"  {name}")
        print("Choose another --output, or replace them with --overwrite.")
    return bool(changed)


def _changed_files(output_dir: str, files: dict[str, str]) -> list[str]:
    """Name the project files that lie in a directory with another text."""
    return [
        name
        for name, text in files.items()
        if (path := Path(output_dir, name)).exists()
        and not (path.is_file() and path.read_bytes() == text.encode("utf-8"))
    ]


_CONVERTED_FILES = """- `converted_network.npz` / `converted_network.json` — The checkpoint's converted
  dense IF network and its manifest; no RTL is generated for it
- `target_report.json` — Its fixed-point calibration for this target, when
  calibration samples were given
"""


def _convert_checkpoint(
    state: object,
    output_dir: str,
    target: str,
    steps: int,
    checkpoint_sha256: str,
    calibration_path: str | None,
) -> list[tuple[int, int]] | None:
    """Convert, export and calibrate; return the layer sizes, or ``None`` when refused."""
    import json
    import os

    import numpy as np

    from sc_neurocore.conversion.checkpoint_network import network_from_checkpoint
    from sc_neurocore.conversion.converted_io import save_converted_network

    samples = None
    try:
        if calibration_path is not None:
            samples = np.load(calibration_path, allow_pickle=False).astype(np.float64)
        loaded = network_from_checkpoint(
            state,
            steps=steps,
            calibration=None if samples is None else samples.reshape(len(samples), -1),
            max_dense_params=_MAX_DEPLOY_DENSE_PARAMS,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return None
    snn = loaded.snn
    digest = save_converted_network(snn, os.path.join(output_dir, "converted_network.npz"))
    manifest = {
        "schema_version": "sc-neurocore.deploy-converted-network.v1",
        "source_checkpoint_sha256": checkpoint_sha256.lower(),
        "source": loaded.source,
        "calibration": loaded.calibration,
        "layer_sizes": loaded.layer_sizes,
        "T": snn.T,
        "output_mode": snn.output_mode,
        "converted_sha256": digest,
        "rtl": "the generated RTL is a generic LIF template and does not carry this network",
    }
    text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
    with open(os.path.join(output_dir, "converted_network.json"), "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  Converted {snn.n_layers}-layer network, T={snn.T}, calibration: {loaded.calibration}")
    print(f"  Network -> converted_network.npz (sha256 {digest[:12]})")
    print("[2/5] Calibrating the converted network for the target format...")
    if samples is None:
        print("  Skipped: pass --calibration samples.npy to measure the target fit")
        return loaded.layer_sizes
    from sc_neurocore.compiler.platforms import get_profile
    from sc_neurocore.conversion.target_report import calibrate_for_target

    try:
        profile = get_profile(target)
    except KeyError:
        print(f"  Skipped: no fixed-point profile is registered for '{target}'")
        return loaded.layer_sizes
    try:
        report = calibrate_for_target(snn, profile, samples.reshape(len(samples), -1))
    except ValueError as exc:
        print(f"Error: {exc}")
        return None
    with open(os.path.join(output_dir, "target_report.json"), "w", encoding="utf-8") as f:
        json.dump(report.to_public_dict(), f, indent=2, sort_keys=True, allow_nan=False)
    verdict = "compatible" if report.compatible else "; ".join(report.refusals)
    print(f"  {profile.name} {profile.q_format_label}: {verdict} -> target_report.json")
    return loaded.layer_sizes
