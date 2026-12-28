#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bit-true cosim of sc_axonal_delay.v vs Python reference
"""End-to-end cosim driver for hdl/sc_axonal_delay.v.

The Python reference is the per-source loop body inside
tools/shd_q88_reference.py::AxonalDelayBuffer.step(). For a single source
neuron with a fixed `read_offset`, the per-step semantics simplify to:

    buf[head]   = spike_in
    read_idx    = (head - read_offset) mod DEPTH
    spike_out   = buf[read_idx]
    head        = (head + 1) mod DEPTH

We do not import shd_q88_reference here because that module pulls in
heavy SHD dependencies; instead we re-implement the four lines above
verbatim and verify them indirectly via the existing
test_shd_q88_reference.py suite (which pins AxonalDelayBuffer).

Free-running cases (5):
  - offset=0   passthrough          (spike_out == spike_in for all cycles)
  - offset=1   single-cycle delay   (spike_out at t == spike_in at t-1)
  - offset=15  mid-range tap        (40 cycles, exercises wraparound)
  - offset=30  max delay            (60 cycles, exercises full depth)
  - offset=7   random pattern       (80 cycles, dense spiking)

Step-enabled bank: all 31 taps share a seeded stream. A hold skips the
model step, retaining the stored history. A zero offset still previews the
current input. A reset clears the history even without an enabled step.

PASS criterion: bit-for-bit equality of the spike_out trace (zero
tolerance).

Run:
    python tools/cosim_axonal_delay_verilog.py
or with pytest:
    pytest tools/cosim_axonal_delay_verilog.py -v
"""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# Direct script execution places tools/ on the search path instead of its parent.
if not __package__:
    sys.path.insert(0, ROOT)

from tools.host_limits import time_limit

HDL_DIR = os.path.join(ROOT, "hdl")
DUT = os.path.join(HDL_DIR, "sc_axonal_delay.v")
TB = os.path.join(HDL_DIR, "tb_sc_axonal_delay.v")

DEPTH = 31


@dataclass(frozen=True)
class StimulusCase:
    """Describe one spike train and its fixed delay in accepted steps."""

    name: str
    spikes: tuple[int, ...]
    read_offset: int


def python_reference(spikes: tuple[int, ...], read_offset: int) -> list[int]:
    """Mirror of AxonalDelayBuffer.step() for a single source neuron."""
    if not (0 <= read_offset < DEPTH):
        raise ValueError(f"read_offset out of range: {read_offset}")
    buf = [0] * DEPTH
    head = 0
    out: list[int] = []
    for s in spikes:
        s = int(s) & 1
        buf[head] = s
        read_idx = (head - read_offset) % DEPTH
        out.append(buf[read_idx])
        head = (head + 1) % DEPTH
    return out


def write_hex(path: str, spikes: tuple[int, ...]) -> None:
    """Write a stimulus file: one bit (0/1) per line, $readmemh-friendly."""
    with open(path, "w") as f:
        f.write("// auto-generated stimulus for tb_sc_axonal_delay.v\n")
        for s in spikes:
            f.write(f"{int(s) & 1}\n")


def parse_output(path: str) -> list[tuple[int, int]]:
    """Read each cycle number and its decimal output value from a simulator trace."""
    rows: list[tuple[int, int]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"unexpected line: {line!r}")
            rows.append((int(parts[0]), int(parts[1])))
    return rows


def make_cases() -> list[StimulusCase]:
    """Build the five free-running spike trains, including both endpoint delays."""
    cases: list[StimulusCase] = []

    # Case 1: passthrough — every spike must appear immediately
    cases.append(StimulusCase("passthrough_offset_0", tuple(i % 2 for i in range(20)), 0))

    # Case 2: 1-cycle delay — output should be the previous spike
    cases.append(StimulusCase("delay_1_offset_1", (1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1), 1))

    # Case 3: mid-range delay (15 cycles) — exercises one wraparound
    cases.append(StimulusCase("delay_15_offset_15", tuple((i * 7 + 3) % 2 for i in range(40)), 15))

    # Case 4: maximum delay (DEPTH-1 = 30) — exercises full depth
    cases.append(StimulusCase("delay_30_offset_30", tuple((i * 13 + 1) % 2 for i in range(60)), 30))

    # Case 5: dense random-ish pattern at offset 7
    rng = [
        1,
        1,
        0,
        1,
        0,
        0,
        0,
        1,
        1,
        0,
        1,
        1,
        1,
        0,
        0,
        1,
        0,
        1,
        1,
        0,
        0,
        1,
        1,
        1,
        0,
        1,
        0,
        0,
        1,
        1,
        1,
        0,
        1,
        0,
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        0,
        1,
        1,
        0,
        1,
        0,
        1,
        1,
        1,
        0,
        0,
        1,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        1,
        0,
        1,
        1,
        0,
        1,
        1,
        0,
        0,
        1,
        1,
        0,
        1,
        1,
        0,
    ]
    cases.append(StimulusCase("dense_offset_7", tuple(rng), 7))

    return cases


def run_iverilog(
    input_hex: str, output_txt: str, n_samples: int, read_offset: int, work_dir: str
) -> None:
    """Compile the single-tap bench and write its sampled trace under the host time limit."""
    binary = os.path.join(work_dir, "tb_axdelay_sim")
    compile_cmd = [
        "iverilog",
        "-g2012",
        "-Wall",
        "-I",
        HDL_DIR,
        "-o",
        binary,
        DUT,
        TB,
    ]
    res = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=time_limit(30))
    if res.returncode != 0:
        raise RuntimeError(
            f"iverilog compile failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )

    run_cmd = [
        "vvp",
        binary,
        f"+N={n_samples}",
        f"+READ_OFFSET={read_offset}",
        f"+INPUT_FILE={input_hex}",
        f"+OUTPUT_FILE={output_txt}",
    ]
    res = subprocess.run(
        run_cmd, capture_output=True, text=True, cwd=work_dir, timeout=time_limit(30)
    )
    if res.returncode != 0:
        raise RuntimeError(f"vvp run failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")


def cosim_one_case(case: StimulusCase) -> None:
    """Compare the simulated spike at every numbered step with the Python reference."""
    expected = python_reference(case.spikes, case.read_offset)

    with tempfile.TemporaryDirectory(prefix=f"axdelay_{case.name}_") as work:
        in_hex = os.path.join(work, "stim.hex")
        out_txt = os.path.join(work, "out.txt")
        write_hex(in_hex, case.spikes)
        run_iverilog(in_hex, out_txt, len(case.spikes), case.read_offset, work)
        actual = parse_output(out_txt)

    if len(actual) != len(expected):
        raise AssertionError(
            f"[{case.name}] sample count mismatch: got {len(actual)}, expected {len(expected)}"
        )

    for i, ((step, sp_v), sp_p) in enumerate(zip(actual, expected)):
        if step != i:
            raise AssertionError(f"[{case.name}] step index mismatch at row {i}: got {step}")
        if sp_v != sp_p:
            raise AssertionError(
                f"[{case.name}] step {i}: spike_out mismatch "
                f"verilog={sp_v} python={sp_p} "
                f"(spike_in={case.spikes[i]}, read_offset={case.read_offset})"
            )

    print(
        f"  {case.name}: {len(expected)} steps, "
        f"in_spikes={sum(case.spikes)}, "
        f"out_spikes={sum(expected)} — BIT-TRUE MATCH"
    )


def delay_steps() -> list[tuple[int, int, int]]:
    """Return (asynchronous reset pulse, step enable, spike) for each clock."""
    rng = random.Random(314159)
    steps = [(0, rng.getrandbits(1), rng.getrandbits(1)) for _ in range(480)]
    # Freeze a populated buffer for longer than its entire history, then resume.
    steps[96:139] = [(0, 0, i % 2) for i in range(43)]
    steps[139] = (0, 1, 1)
    # Reset between edges while held, then accept on the next cycle.
    steps[239:242] = [(0, 0, 1), (1, 0, 1), (0, 1, 1)]
    # Resume on the very first edge after a reset pulse.
    steps[359:361] = [(0, 0, 1), (1, 1, 1)]
    return steps


def expected_taps(steps: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
    """Preview one step at every tap, retaining history only for accepted spikes."""
    history: tuple[int, ...] = ()
    rows: list[tuple[int, int]] = []
    for cycle, (reset, enable, spike) in enumerate(steps):
        if reset:
            history = ()
        preview = (*history, spike)
        mask = sum(python_reference(preview, d)[-1] << d for d in range(DEPTH))
        rows.append((cycle, mask))
        if enable:
            history = preview[-(DEPTH - 1) :]
    return rows


def cosim_delay_hold() -> None:
    """Run the step-enabled bank and compare every pre-edge tap, including holds."""
    steps = delay_steps()
    bench = os.path.join(HDL_DIR, "tb_sc_axonal_delay_hold.v")
    with tempfile.TemporaryDirectory(prefix="axonal_hold_") as work:
        with open(os.path.join(work, "steps.txt"), "w", encoding="ascii") as stream:
            for reset, enable, spike in steps:
                stream.write(f"{reset} {enable} {spike}\n")
        subprocess.run(
            [
                "iverilog",
                "-g2012",
                "-Wall",
                "-s",
                "tb_sc_axonal_delay_hold",
                "-o",
                "sim",
                DUT,
                bench,
            ],
            cwd=work,
            check=True,
            timeout=time_limit(30),
        )
        subprocess.run(["vvp", "sim"], cwd=work, check=True, timeout=time_limit(30))
        actual = parse_output(os.path.join(work, "taps.txt"))
    for observed, expected in zip(actual, expected_taps(steps), strict=True):
        if observed != expected:
            raise AssertionError(
                f"delay hold (cycle, tap mask): got {observed}, expected {expected}"
            )
    print(f"Delay holds and resets: {len(steps)} cycles x {DEPTH} taps matched.")


def main() -> int:
    """Run both delay benches, returning zero on success or two for missing inputs."""
    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        sys.stderr.write("ERROR: iverilog/vvp not found on PATH\n")
        return 2
    if not os.path.exists(DUT):
        sys.stderr.write(f"ERROR: missing DUT: {DUT}\n")
        return 2
    if not os.path.exists(TB):
        sys.stderr.write(f"ERROR: missing testbench: {TB}\n")
        return 2

    print("Cosim sc_axonal_delay.v vs Python reference")
    cases = make_cases()
    for case in cases:
        cosim_one_case(case)
    print(f"All {len(cases)} free-running cases passed (bit-true).")
    cosim_delay_hold()
    return 0


# Pytest hooks ----------------------------------------------------------------
def _pytest_param_id(case: StimulusCase) -> str:
    return case.name


try:
    import pytest

    @pytest.mark.skipif(
        not (shutil.which("iverilog") and shutil.which("vvp")), reason="iverilog/vvp not installed"
    )
    def test_delay_hold() -> None:
        """Compare every tap across arbitrary holds and reset pulses."""
        cosim_delay_hold()

    @pytest.mark.parametrize("case", make_cases(), ids=_pytest_param_id)
    def test_cosim_case(case: StimulusCase) -> None:
        """Check one free-running tap against the independent Python calculation."""
        if shutil.which("iverilog") is None or shutil.which("vvp") is None:
            pytest.skip("iverilog/vvp not installed")
        cosim_one_case(case)

    @pytest.mark.parametrize(
        "offset",
        [0, 1, 7, 15, 30],
        ids=lambda o: f"py_offset_{o}",
    )
    def test_python_reference_self_consistent(offset: int) -> None:
        """Sanity-check the Python reference against a hand-rolled trace."""
        spikes = tuple(i % 3 == 0 for i in range(50))
        out = python_reference(spikes, offset)
        # For each step t, the output should equal spikes[t - offset] when
        # t - offset >= 0 (the buffer was zero-initialised so anything before
        # step 0 reads 0).
        for t in range(len(spikes)):
            ref = spikes[t - offset] if t - offset >= 0 else 0
            assert out[t] == ref, f"offset={offset} t={t}: ref={ref} got={out[t]}"
except ModuleNotFoundError:
    pass


if __name__ == "__main__":
    sys.exit(main())
