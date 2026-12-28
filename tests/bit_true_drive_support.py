# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bit-true kernel drive and reset checks

"""Compare generated C and Rust on successive signed input words across reset."""

from __future__ import annotations

import subprocess
from pathlib import Path

from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tools.host_limits import time_limit


def execute(command: list[str], stdin: str = "") -> str:
    """Require successful compilation and execution with a diagnostic on failure."""
    result = subprocess.run(
        command, input=stdin, capture_output=True, text=True, timeout=time_limit(120)
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def kernel_words(
    model: EquationNeuron, drives: list[int], width: int, fraction: int, lowering: str, tmp: Path
) -> list[list[int]]:
    """Run two batches through one instance per language with an explicit reset between them."""
    fields = [f"{v}: 0, {v}_out: 0" for v in model.equations] + ["spike_out: 0"]
    outputs = ["spike_out", *(f"{v}_out" for v in model.equations)]
    if model._stochastic_threshold_enabled:
        fields.append("threshold_lfsr: 0")
        outputs.append("threshold_lfsr")
    if model.threshold_expr and model._edge_detection:
        fields.append("thr_prev: 0")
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
        execute([*compiler, str(source), "-o", str(binary)])
        result = execute([str(binary)], "".join(f"{word}\n" for word in drives) * 2)
        rows = [list(map(int, line.split())) for line in result.splitlines()]
        assert len(rows) == 2 * len(drives)
        assert rows[: len(drives)] == rows[len(drives) :]
        traces.append(rows[: len(drives)])
    assert traces[0] == traces[1]
    return traces[0]
