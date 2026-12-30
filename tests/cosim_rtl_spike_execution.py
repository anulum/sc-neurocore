# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — generated-RTL spike execution

"""Generate neuron RTL, execute Icarus/VVP, and return spike-count evidence."""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from sc_neurocore.compiler.equation_compiler import generate_testbench
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog as compile_to_verilog
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tools.host_limits import time_limit

#: Seconds after which a simulation counts as hung. Icarus needs up to fourteen times longer
#: for a circuit with function units than for one with tables.
_HUNG_AFTER = 900.0


@dataclass(frozen=True)
class SpikeSimulation:
    """Keep each generated neuron with its stimulus.

    Attributes
    ----------
    rtl : str
        Verilog implementation of the neuron.
    testbench : str
        Verilog stimulus and spike counter for this implementation.
    """

    rtl: str
    testbench: str

    @classmethod
    def build(
        cls,
        neuron: UniversalNeuron | EquationNeuron,
        *,
        module_name: str,
        n_steps: int,
        current: float,
        data_width: int,
        fraction: int,
        function_lowering: str = "v2",
    ) -> SpikeSimulation:
        """Generate the circuit and stimulus with the same precision and port names.

        Parameters
        ----------
        neuron : UniversalNeuron | EquationNeuron
            Schema model or equation model to compile.
        module_name : str
            Module instantiated by the stimulus.
        n_steps : int
            Number of logical integration steps.
        current : float
            Input drive held across the run.
        data_width : int
            Total number of bits in a signed value.
        fraction : int
            Number of fractional bits.
        function_lowering : str, default='v2'
            How the circuit computes its functions, ``v2`` or ``lut-v1``.

        Returns
        -------
        SpikeSimulation
            The paired source files ready for Icarus.
        """
        if isinstance(neuron, UniversalNeuron):
            equations = neuron.to_equation_neuron()
            rtl = neuron.to_verilog(
                module_name=module_name,
                data_width=data_width,
                fraction=fraction,
                function_lowering=function_lowering,
            )
        else:
            equations = neuron
            rtl = compile_to_verilog(
                equations,
                module_name=module_name,
                data_width=data_width,
                fraction=fraction,
                function_lowering=function_lowering,
            )
        bench = generate_testbench(
            equations,
            module_name=module_name,
            n_steps=n_steps,
            input_current=current,
            data_width=data_width,
            fraction=fraction,
        )
        return cls(rtl, bench)

    def run(self) -> int:
        """Compile the generated pair and read a spike count from a successful run.

        Returns
        -------
        int
            Number of spikes reported by the testbench.

        Raises
        ------
        RuntimeError
            If compilation or simulation fails or VVP omits the spike count.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            rtl, bench, image = root / "neuron.v", root / "stimulus.v", root / "simulation"
            rtl.write_text(self.rtl, encoding="utf-8")
            bench.write_text(self.testbench, encoding="utf-8")
            build = subprocess.run(
                ["iverilog", "-g2012", "-o", str(image), str(rtl), str(bench)],
                capture_output=True,
                text=True,
                timeout=time_limit(30),
            )
            if build.returncode:
                raise RuntimeError(f"iverilog compile failed:\n{build.stderr}\n{build.stdout}")
            result = subprocess.run(
                ["vvp", str(image)],
                capture_output=True,
                text=True,
                timeout=time_limit(_HUNG_AFTER),
            )
            # VVP reports $fatal on stdout, even after printing a valid count.
            if result.returncode:
                raise RuntimeError(f"vvp simulation failed:\n{result.stderr}\n{result.stdout}")
            match = re.search(r"(\d+) spikes", result.stdout)
            if not match:
                raise RuntimeError(f"Could not parse spike count from:\n{result.stdout}")
            return int(match.group(1))


def _verilog_spike_count_q412(model_name: str, n_steps: int, current: float) -> int:
    """Run the schema neuron and its stimulus in Q4.12."""
    return SpikeSimulation.build(
        UniversalNeuron.from_schema(model_name),
        module_name=f"sc_{model_name}_q412",
        n_steps=n_steps,
        current=current,
        data_width=16,
        fraction=12,
    ).run()


def _verilog_spike_count_q1616(
    model_name: str, n_steps: int, current: float, function_lowering: str = "v2"
) -> int:
    """Run the schema neuron and its stimulus in Q16.16."""
    return SpikeSimulation.build(
        UniversalNeuron.from_schema(model_name),
        module_name=f"sc_{model_name}_q1616",
        n_steps=n_steps,
        current=current,
        data_width=32,
        fraction=16,
        function_lowering=function_lowering,
    ).run()


def _neuron_verilog_spike_count_q1616(
    neuron: EquationNeuron, n_steps: int, current: float, module_name: str
) -> int:
    """Run a constructed equation model, including its integration substeps, in Q16.16."""
    return SpikeSimulation.build(
        neuron,
        module_name=module_name,
        n_steps=n_steps,
        current=current,
        data_width=32,
        fraction=16,
    ).run()


def _verilog_spike_count_generic(
    model_name: str,
    n_steps: int,
    current: float,
    data_width: int,
    fraction: int,
) -> int:
    """Run a schema model with the specified signed word and fraction widths."""
    return SpikeSimulation.build(
        UniversalNeuron.from_schema(model_name),
        module_name=f"sc_{model_name}_q{data_width - fraction}_{fraction}",
        n_steps=n_steps,
        current=current,
        data_width=data_width,
        fraction=fraction,
    ).run()


def _verilog_compiles(model_name: str, verilog: str) -> bool:
    """Run Icarus on the exact module inspected by the caller."""
    module_name = f"sc_{model_name}"
    with tempfile.TemporaryDirectory() as tmpdir:
        rtl_path = Path(tmpdir) / f"{module_name}.v"
        out_path = Path(tmpdir) / f"{module_name}.out"
        rtl_path.write_text(verilog)
        result = subprocess.run(
            ["iverilog", "-g2012", "-o", str(out_path), str(rtl_path)],
            capture_output=True,
            text=True,
            timeout=time_limit(30),
        )
        return result.returncode == 0
