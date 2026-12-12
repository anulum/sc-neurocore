# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Compiled stochastic threshold trajectories

"""Exercise seeded C, Rust, registered RTL and replayed native RTL event streams."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from sc_neurocore.compiler import compile_to_ir, recompile_ir
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.engine_requirement import require_engine
from tests.test_native_equation_division import _word_trace

require_engine()


def _execute(command: list[str], stdin: str = "") -> str:
    """Require successful compilation and execution with a diagnostic on failure."""
    result = subprocess.run(command, input=stdin, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _kernels(
    model: EquationNeuron, drives: list[int], width: int, fraction: int, lowering: str, tmp: Path
) -> list[list[int]]:
    """Run two batches through one instance per language with an explicit reset between them."""
    fields = [f"{v}: 0, {v}_out: 0" for v in model.equations] + [
        "spike_out: 0",
        "threshold_lfsr: 0",
    ]
    outputs = ["spike_out", *(f"{v}_out" for v in model.equations), "threshold_lfsr"]
    if model.uses_random_draws:
        fields.append("rng_step: 0")
        outputs.append("rng_step")
    if model.spike_value_expr:
        fields.append("spike_value_out: 0")
        outputs.append("spike_value_out")
    commands = {
        "c": ["gcc", "-std=c11", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all"],
        "rust": ["rustc", "-C", "overflow-checks=on"],
    }
    mains = {
        "c": f"""
#include <stdio.h>
int main(void) {{
    trial_state_t state;
    long long drive;
    for (int batch = 0; batch < 2; ++batch) {{
        trial_reset(&state);
        for (int k = 0; k < {len(drives)}; ++k) {{
            if (scanf("%lld", &drive) != 1) return 1;
            trial_step(&state, drive);
            printf("{" ".join(["%lld"] * len(outputs))}\\n",
                {", ".join("(long long)state." + field for field in outputs)});
        }}
    }}
}}
""",
        "rust": f"""
fn main() {{
    let mut state = TrialState {{ {", ".join(fields)} }};
    let mut inputs = std::io::stdin().lines();
    for _ in 0..2 {{
        state.reset();
        for _ in 0..{len(drives)} {{
            state.step(inputs.next().unwrap().unwrap().parse().unwrap());
            println!("{" ".join(["{}"] * len(outputs))}",
                {", ".join("state." + field for field in outputs)});
        }}
    }}
}}
""",
    }
    traces = []
    for language, compiler in commands.items():
        kernel = generate_bittrue_kernel_from_neuron(
            model,
            "trial",
            data_width=width,
            fraction=fraction,
            language=language,
            function_lowering=lowering,
        )
        source = tmp / ("trial.c" if language == "c" else "trial.rs")
        binary = tmp / language
        source.write_text(kernel + "\n" + mains[language], encoding="utf-8")
        _execute([*compiler, str(source), "-o", str(binary)])
        result = _execute([str(binary)], "".join(f"{word}\n" for word in drives) * 2)
        rows = [list(map(int, line.split())) for line in result.splitlines()]
        assert len(rows) == 2 * len(drives)
        assert rows[: len(drives)] == rows[len(drives) :]
        traces.append(rows[: len(drives)])
    assert traces[0] == traces[1]
    return traces[0]


@pytest.mark.parametrize("width,lowering", [(32, "lut-v1"), (32, "v2"), (64, "v2")])
@pytest.mark.parametrize("profile,drive", [("escape_rate", 40), ("poisson", 250)])
def test_catalogue_threshold_replay(
    profile: str, drive: int, width: int, lowering: str, tmp_path: Path
) -> None:
    """Compare every event and committed word across all four targets with the authored model."""
    model = UniversalNeuron.from_schema(profile).to_equation_neuron()
    fraction = width // 2
    count = 128
    compiled = compile_to_ir(model, "trial", width, fraction, function_lowering=lowering)
    graph = recompile_ir(compiled.graph.to_text()).graph
    direct = compile_to_verilog(model, "trial", width, fraction, function_lowering=lowering)
    rows = _kernels(model, [drive << fraction] * count, width, fraction, lowering, tmp_path)
    assert 0 < sum(row[0] for row in rows) < count
    for rtl in (direct, graph.emit_sv()):
        trace = _word_trace(rtl, model, "trial", drive, count, width, fraction, tmp_path)
        assert trace == [[str(word) for word in row[:-1]] for row in rows]


def test_complete_lfsr_period_and_midstream_reset(tmp_path: Path) -> None:
    """Check all nonzero samples, including zero and unit probability and a repeated prefix."""
    model = EquationNeuron({}, detection="poisson", probability_expression="I", rng_seed=0, dt=1.0)
    drives = [0, 65536, 32768, 1, 65535] * 13107 + [0, 65536]
    observed = _kernels(model, drives, 32, 16, "v2", tmp_path)
    expected = [[model.step(code / 65536), model.stochastic_rng_state] for code in drives]
    assert observed == expected
    assert len({row[1] for row in observed}) == 65535
    assert observed[65534][1] == 0xACE1
    assert observed[-2:] == observed[:2]


@pytest.mark.parametrize("width", [16, 64])
def test_signed_probability_narrows_before_comparison(width: int, tmp_path: Path) -> None:
    """The top positive Q1.f code is below one, and doubling can wrap negative."""
    model = EquationNeuron(
        {}, detection="poisson", probability_expression="I + I", rng_seed=1234, dt=0.5
    )
    unit = 1 << (width - 1)
    drives = [0, -1, unit // 2, unit // 2 - 1, -unit // 2 - 1] * 5
    trace = _kernels(model, drives, width, width - 1, "v2", tmp_path)
    for (event, sample), drive in zip(trace, drives, strict=True):
        word = (drive * 2 + unit) % (2 * unit) - unit
        assert event == int(sample <= word * 65535 // unit)


def test_expression_draws_and_graded_resets_are_independent(tmp_path: Path) -> None:
    """Read previous and candidate values and advance both generators even on a spike."""
    model = EquationNeuron(
        {"v": "v + rand()"},
        state={"v": 0.0},
        reset={"v": "0"},
        method="map",
        detection="poisson",
        probability_expression="v - v_prev",
        spike_value="v",
        rng_seed=7,
    )
    trace = _kernels(model, [0] * 80, 32, 16, "v2", tmp_path)
    assert 0 < sum(row[0] for row in trace) < len(trace)
    rtl = compile_to_verilog(model, "trial", 32, 16, function_lowering="v2")
    assert _word_trace(rtl, model, "trial", 0, len(trace), 32, 16, tmp_path) == [
        [str(event), str(state)] for event, state, *_ in trace
    ]
    previous = 0
    for step, (event, state, sample, counter, value) in enumerate(trace, 1):
        model.step(0)
        assert (sample, counter) == (model.stochastic_rng_state, step)
        assert (state if event else value) == 0
        assert event == int(sample <= (state + value - previous) * 65535 // 65536)
        previous = state
