# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Source-bound equation code generation benchmark

"""Time registered and folded Verilog generation and fixed-point C/Rust emission.

The benchmark rotates deterministic workloads and records source and output
hashes, tool versions, affinity and shared-host load.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks._benchmark_context import measurement_context
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.verilog_compiler import compile_to_datapath, compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from sc_neurocore.neurons.universal_dsl import UniversalNeuron


DEFAULT_OUTPUT = ROOT / "benchmarks/results/bench_verilog_compiler.json"
SOURCE_PATHS = (
    "src/sc_neurocore/compiler/verilog_compiler.py",
    "src/sc_neurocore/compiler/_verilog_integrators.py",
    "src/sc_neurocore/compiler/_verilog_neuron_core.py",
    "src/sc_neurocore/compiler/_verilog_registered_module.py",
    "src/sc_neurocore/compiler/_verilog_folded_datapath.py",
    "src/sc_neurocore/compiler/verilog_compiler_config.py",
    "src/sc_neurocore/compiler/verilog_expr_emitter.py",
    "src/sc_neurocore/compiler/signed_literals.py",
    "src/sc_neurocore/compiler/expr_lut_tables.py",
    "src/sc_neurocore/compiler/diffusion_noise.py",
    "src/sc_neurocore/compiler/philox_threshold.py",
    "src/sc_neurocore/compiler/neuron_ports.py",
    "src/sc_neurocore/compiler/rtl_refusals.py",
    "src/sc_neurocore/compiler/equation_lowering.py",
    "src/sc_neurocore/compiler/_fixed_divisor.py",
    "src/sc_neurocore/compiler/fixed_expression_ranges.py",
    "src/sc_neurocore/compiler/function_call_accuracy.py",
    "src/sc_neurocore/compiler/function_call_domains.py",
    "src/sc_neurocore/compiler/power_accuracy.py",
    "src/sc_neurocore/compiler/hardware_numeric_contract.py",
    "src/sc_neurocore/compiler/equation_state.py",
    "src/sc_neurocore/compiler/function_units.py",
    "src/sc_neurocore/compiler/discrete_function_units.py",
    "src/sc_neurocore/compiler/discrete_function_programs.py",
    "src/sc_neurocore/compiler/magnitude_function_units.py",
    "src/sc_neurocore/compiler/magnitude_function_programs.py",
    "src/sc_neurocore/compiler/power_units.py",
    "src/sc_neurocore/compiler/power_unit_programs.py",
    "src/sc_neurocore/compiler/reciprocal_root_units.py",
    "src/sc_neurocore/compiler/reciprocal_root_programs.py",
    "src/sc_neurocore/compiler/function_unit_ir.py",
    "src/sc_neurocore/compiler/function_unit_programs.py",
    "src/sc_neurocore/compiler/wide_function_units.py",
    "src/sc_neurocore/compiler/c_fixed_emitter.py",
    "src/sc_neurocore/compiler/intelligence/bit_true_kernel.py",
    "src/sc_neurocore/compiler/intelligence/kernel_threshold.py",
    "src/sc_neurocore/compiler/intelligence/wide_kernel_preamble.py",
    "src/sc_neurocore/compiler/equation_compiler.py",
    "src/sc_neurocore/compiler/fpga_wrapper.py",
    "src/sc_neurocore/compiler/testbench_gen.py",
    "src/sc_neurocore/exceptions.py",
    "src/sc_neurocore/hdl_gen/_ident.py",
    "src/sc_neurocore/neurons/_stochastic_threshold.py",
    "src/sc_neurocore/neurons/_units.py",
    "src/sc_neurocore/neurons/equation_builder.py",
    "src/sc_neurocore/neurons/equation_evaluation.py",
    "src/sc_neurocore/neurons/equation_names.py",
    "src/sc_neurocore/neurons/equation_namespace.py",
    "src/sc_neurocore/neurons/equation_program.py",
    "src/sc_neurocore/neurons/equation_random.py",
    "src/sc_neurocore/neurons/equation_refusals.py",
    "src/sc_neurocore/neurons/equation_safety.py",
    "src/sc_neurocore/neurons/equation_text.py",
    "src/sc_neurocore/neurons/equation_units_runtime.py",
    "src/sc_neurocore/neurons/expression_derivative.py",
    "src/sc_neurocore/neurons/model_profile.py",
    "src/sc_neurocore/neurons/model_schemas/escape_rate.toml",
    "src/sc_neurocore/neurons/model_schemas/poisson.toml",
    "src/sc_neurocore/neurons/model_schemas/dpi_neuron.toml",
    "src/sc_neurocore/neurons/model_schemas/medvedev_map.toml",
    "src/sc_neurocore/neurons/model_schemas/morris_lecar.toml",
    "src/sc_neurocore/neurons/schema_contracts.py",
    "src/sc_neurocore/neurons/universal_dsl.py",
    "src/sc_neurocore/refusals.py",
    "benchmarks/bench_verilog_compiler.py",
    "benchmarks/_benchmark_context.py",
)


@dataclass(frozen=True)
class CompilerCase:
    """One named deterministic compiler workload."""

    name: str
    compile: Callable[[], str]


def _positive_int(raw_value: str) -> int:
    """Parse a strictly positive command-line integer."""
    value = int(raw_value)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def _sha256_bytes(payload: bytes) -> str:
    """Return a hexadecimal SHA-256 digest."""
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    """Hash one source file without loading it as text."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    """Bind the evidence payload to every governed Verilog compiler source."""
    hashes: dict[str, str] = {}
    for relative_path in SOURCE_PATHS:
        path = ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"benchmark source is missing: {relative_path}")
        hashes[relative_path] = _sha256_file(path)
    return hashes


def _read_first_line(path: Path) -> str:
    """Read one optional sysfs value without making metadata a run blocker."""
    try:
        return path.read_text(encoding="utf-8").strip().splitlines()[0]
    except (FileNotFoundError, IndexError, OSError):
        return "unavailable"


def _affinity() -> list[int]:
    """Return the current logical-CPU affinity mask."""
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        return []


def _cpu_model() -> str:
    """Return the first Linux CPU model description when present."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _cases() -> tuple[CompilerCase, ...]:
    """Build the fixed workload set through maintained public model surfaces."""
    lif = from_equations(
        "dv/dt = -v/tau + I",
        params={"tau": 10.0},
        init={"v": 0.0},
        dt=0.1,
    )
    rk4 = EquationNeuron(
        equations={"v": "v - w + I", "w": "v + w"},
        parameters={"v_reset": -1.0},
        state={"v": 0.0, "w": 0.0},
        threshold="v >= 1.0",
        reset={"v": "v_reset"},
        dt=0.25,
        method="rk4",
    )
    substep = EquationNeuron(
        equations={
            "v": "v - v * v * v / 3.0 - w + I",
            "w": "epsilon * (v + a - b * w)",
        },
        parameters={"a": 0.7, "b": 0.8, "epsilon": 0.08},
        state={"v": -1.0, "w": -0.5},
        threshold="v >= 1.0",
        detection="crossing",
        dt=0.1,
        method="rk4",
        substeps=4,
    )
    escape = UniversalNeuron.from_schema("escape_rate").to_equation_neuron()
    sqrt_map = EquationNeuron(
        equations={"v": "sqrt(v)"},
        state={"v": 4.0},
        dt=1.0,
        method="map",
    )
    nearest_half_map = EquationNeuron(
        equations={"v": "v * 0.5"},
        state={"v": -1.0 / 256.0},
        dt=1.0,
        method="map",
    )
    angle_map = EquationNeuron(
        equations={"v": "atan2(I, x)", "x": "-x"},
        state={"v": 0.0, "x": 2.0},
        dt=1.0,
        method="map",
    )
    softplus = EquationNeuron(
        equations={"v": "softplus(v) - v + I"},
        state={"v": -0.25},
        dt=0.125,
        method="exp_euler",
    )
    discrete_round = EquationNeuron({"v": "round(I)"}, method="map", dt=1.0)
    discrete_step = EquationNeuron(
        {"v": "heaviside(I, z)", "z": "-z"}, state={"v": 0.0, "z": 0.25}, method="map", dt=1.0
    )
    magnitude_map = EquationNeuron({"v": "hypot(I,1)"}, method="map", dt=1.0)
    reciprocal_map = EquationNeuron({"v": "rsqrt(I)"}, method="map", dt=1.0)
    power_literal = EquationNeuron({"v": "I**1.5"}, method="map", dt=1.0)
    power_dynamic = EquationNeuron({"v": "(I*I+1)**I"}, method="map", dt=1.0)
    initial_state_map = EquationNeuron(
        {"v": "I**1.5+clip(I,.25,1)**clip(w,-1,1)"},
        state={"w": 0.5},
        method="map",
        dt=1.0,
    )
    held_state_rk4 = EquationNeuron(
        {"v": "held + I - 0.5*v"},
        state={"held": 0.5},
        method="rk4",
        dt=0.25,
        threshold="v > 0.5",
        reset={"held": "held + 0.25", "v": "-0.25"},
    )
    wide_model_cases: list[CompilerCase] = []
    for profile in ("dpi_neuron", "medvedev_map", "morris_lecar", "escape_rate", "poisson"):
        model = UniversalNeuron.from_schema(profile).to_equation_neuron()
        wide_model_cases.append(
            CompilerCase(
                f"wide_{profile}_registered",
                partial(
                    compile_to_verilog,
                    model,
                    f"bench_{profile}",
                    data_width=64,
                    fraction=32,
                    function_lowering="v2",
                ),
            )
        )
        wide_model_cases.extend(
            CompilerCase(
                f"wide_{profile}_{language}",
                partial(
                    generate_bittrue_kernel_from_neuron,
                    model,
                    f"bench_{profile}",
                    data_width=64,
                    fraction=32,
                    language=language,
                    function_lowering="v2",
                ),
            )
            for language in ("c", "rust")
        )
    return (
        CompilerCase(
            "initial_state_map_registered",
            lambda: compile_to_verilog(
                initial_state_map, "bench_initial_map", function_lowering="v2"
            ),
        ),
        CompilerCase(
            "initial_state_map_folded",
            lambda: compile_to_datapath(
                initial_state_map, "bench_initial_pe", function_lowering="v2"
            ),
        ),
        CompilerCase(
            "held_state_rk4_registered",
            lambda: compile_to_verilog(held_state_rk4, "bench_held_rk4", function_lowering="v2"),
        ),
        CompilerCase(
            "power_literal_map_registered",
            lambda: compile_to_verilog(
                power_literal, "bench_power_literal", function_lowering="v2"
            ),
        ),
        CompilerCase(
            "power_dynamic_map_registered",
            lambda: compile_to_verilog(
                power_dynamic, "bench_power_dynamic", function_lowering="v2"
            ),
        ),
        CompilerCase(
            "rsqrt_map_registered",
            lambda: compile_to_verilog(reciprocal_map, "bench_rsqrt", function_lowering="v2"),
        ),
        CompilerCase(
            "hypot_map_registered",
            lambda: compile_to_verilog(
                magnitude_map,
                "bench_hypot",
                function_lowering="v2",
            ),
        ),
        CompilerCase(
            "round_map_registered",
            lambda: compile_to_verilog(discrete_round, "bench_round", function_lowering="v2"),
        ),
        CompilerCase(
            "heaviside_map_registered",
            lambda: compile_to_verilog(discrete_step, "bench_heaviside", function_lowering="v2"),
        ),
        CompilerCase("euler_registered", lambda: compile_to_verilog(lif, module_name="bench_lif")),
        CompilerCase("rk4_registered", lambda: compile_to_verilog(rk4, module_name="bench_rk4")),
        CompilerCase(
            "substep_rk4_registered",
            lambda: compile_to_verilog(substep, module_name="bench_substep"),
        ),
        CompilerCase(
            "escape_rate_registered",
            lambda: compile_to_verilog(
                escape,
                module_name="bench_escape",
                data_width=48,
                fraction=24,
            ),
        ),
        CompilerCase(
            "euler_folded_parameter_port",
            lambda: compile_to_datapath(
                lif,
                module_name="bench_lif_pe",
                param_ports=("tau",),
            ),
        ),
        CompilerCase(
            "sqrt_map_registered",
            lambda: compile_to_verilog(sqrt_map, module_name="bench_sqrt_map"),
        ),
        CompilerCase(
            "nearest_half_map_registered",
            lambda: compile_to_verilog(
                nearest_half_map,
                module_name="bench_nearest_half_map",
                rounding="nearest",
            ),
        ),
        CompilerCase(
            "atan2_map_registered",
            lambda: compile_to_verilog(
                angle_map, module_name="bench_atan2_map", function_lowering="v2"
            ),
        ),
        CompilerCase(
            "softplus_exp_euler_registered",
            lambda: compile_to_verilog(
                softplus, module_name="bench_softplus", function_lowering="v2"
            ),
        ),
        *wide_model_cases,
    )


def run_benchmark(
    *,
    samples: int,
    warmup: int,
    other_heavy_jobs_running: str,
    other_heavy_jobs_note: str,
    command: str,
) -> dict[str, object]:
    """Run all compiler cases and return a provenance-bearing JSON payload."""
    if samples <= 0 or warmup < 0:
        raise ValueError("samples must be positive and warmup must be non-negative")
    if other_heavy_jobs_running not in {"yes", "no", "unknown"}:
        raise ValueError("other_heavy_jobs_running must be yes, no, or unknown")

    cases = _cases()
    reference: dict[str, tuple[str, int]] = {}
    for case in cases:
        output = case.compile()
        reference[case.name] = (
            _sha256_bytes(output.encode("utf-8")),
            len(output.splitlines()),
        )
        for _ in range(warmup):
            if case.compile() != output:
                raise RuntimeError(f"compiler output is non-deterministic: {case.name}")

    load_before = list(os.getloadavg())
    timings: dict[str, list[int]] = {case.name: [] for case in cases}
    for sample_index in range(samples):
        offset = sample_index % len(cases)
        ordered = (*cases[offset:], *cases[:offset])
        for case in ordered:
            started = time.perf_counter_ns()
            output = case.compile()
            timings[case.name].append(time.perf_counter_ns() - started)
            digest, line_count = reference[case.name]
            if _sha256_bytes(output.encode("utf-8")) != digest:
                raise RuntimeError(f"compiler output changed during sampling: {case.name}")
            if len(output.splitlines()) != line_count:
                raise RuntimeError(f"compiler line count changed during sampling: {case.name}")
    load_after = list(os.getloadavg())

    rows: dict[str, object] = {}
    for case in cases:
        values = timings[case.name]
        digest, line_count = reference[case.name]
        rows[case.name] = {
            "samples_ns": values,
            "median_ms": statistics.median(values) / 1_000_000.0,
            "minimum_ms": min(values) / 1_000_000.0,
            "maximum_ms": max(values) / 1_000_000.0,
            "output_sha256": digest,
            "output_lines": line_count,
        }

    affinity = _affinity()
    cpu = affinity[0] if affinity else 0
    frequency_root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evidence_class": "local_regression",
        "command": command,
        "working_directory": "repository_root",
        "workload": {
            "samples_per_case": samples,
            "warmup_per_case": warmup,
            "sampling": "round_robin_rotating_start",
            "timed_region": "compiler_call_only",
        },
        "implementation_scope": {
            "authority": "python_equation_codegen",
            "targets": ["Verilog", "C", "Rust"],
            "cross_language_comparison": False,
            "reason": (
                "The removed Go, Julia, Mojo, and Rust safety files were unwired, "
                "non-executable generated stubs rather than compiler implementations."
            ),
        },
        "isolation": {
            "classification": "loaded_host",
            "exclusive_core_reserved": False,
            "process_affinity": affinity,
            "other_heavy_jobs_running": other_heavy_jobs_running,
            "other_heavy_jobs_note": other_heavy_jobs_note,
            "load_average_before": load_before,
            "load_average_after": load_after,
        },
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
            "logical_cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "scaling_governor": _read_first_line(frequency_root / "scaling_governor"),
            "scaling_current_khz_after": _read_first_line(frequency_root / "scaling_cur_freq"),
        },
        "measurement_context": measurement_context(load_before),
        "source_sha256": _source_hashes(),
        "cases": rows,
        "interpretation": (
            "These timings are loaded-host local-regression evidence, not promotion-grade "
            "latency or throughput claims."
        ),
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    """Write benchmark evidence atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse benchmark sampling and evidence controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=_positive_int, default=25)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--json", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--other-heavy-jobs-running",
        choices=("yes", "no", "unknown"),
        default="unknown",
    )
    parser.add_argument("--other-heavy-jobs-note", default="not disclosed")
    parsed = parser.parse_args(argv)
    if cast(int, parsed.warmup) < 0:
        parser.error("--warmup must be non-negative")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark CLI and write its JSON evidence artifact."""
    arguments = tuple(sys.argv[1:] if argv is None else argv)
    parsed = _parse_args(arguments)
    command = shlex.join(("python", "benchmarks/bench_verilog_compiler.py", *arguments))
    payload = run_benchmark(
        samples=cast(int, parsed.samples),
        warmup=cast(int, parsed.warmup),
        other_heavy_jobs_running=cast(str, parsed.other_heavy_jobs_running),
        other_heavy_jobs_note=cast(str, parsed.other_heavy_jobs_note),
        command=command,
    )
    output = cast(Path, parsed.json)
    _write_json(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
