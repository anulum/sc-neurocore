# UVM Generator

The UVM generator turns a supported Verilog/SystemVerilog module header into a
deterministic bundle of transaction, sequence, driver, monitor, scoreboard,
coverage, agent, environment, top-level, assertion-bind, SymbiYosys,
simulator-Makefile, and regression-list text.

The historical `sc_neurocore.uvm_gen.uvm_gen` module is a stable compatibility
facade. Focused private modules now own RTL parsing, configuration contracts,
generated-artifact packaging, UVM component emission, simulator/formal harness
emission, and orchestration. The package-level 13-name export set, callable
signatures, class identities, and pickle-qualified paths remain compatible with
the pre-split implementation while `RTLModule.from_verilog_source` evaluates
conditional compilation directives (`ifdef`, `ifndef`, `elsif`, `else`,
`endif`) against an optional `defines` set (empty synthesis view by default),
resolves parameterised packed and unpacked dimensions (grouped `parameter` and
body `localparam` constant expressions including `$clog2`, IEEE 1800
left-associative `**` below unary operators, exact integer `/` and `%`
truncation, bitwise/shift operators, `signed`/`unsigned` qualifiers with or
without separating whitespace before `[`, and ternary selectors bounded within
`2**64`), ANSI port initialisers, non-ANSI Verilog port lists, AMBA AXI
clock/reset conventions, and sized bounds wider than 32 bits, failing closed on
unrecognised or interface port items, constant function calls, and unsupported
compiler directives (`define`, `include`, and macro invocations) inside the
parsed parameter and port declarations.

## Test bench

`<module>.f` lists what a simulator reads: the module, `tb_<module>_top.sv` and
`<module>_bind.sv`. The top file holds the interface and one package, which includes the files of
the classes. Each line of `regression.list` names a test that the package defines; `make sim
TEST=<name>` runs one and `make regression` runs all:

| Test | Sends |
| --- | --- |
| `<module>_random` | `num_transactions` random words. The share of ones lies in `bitstream_density_range`, and no run of equal bits is longer than `max_consecutive_ones` or `max_consecutive_zeros`. |
| `<module>_corner` | every input bit 0, then every input bit 1; left out with `enable_corner_cases=False` |
| `<module>_lfsr` | 256 words whose bits come from a 16-bit shift register. Its start value is drawn from `lfsr_seed_range`. |

Driver and monitor wait for the end of the reset. The monitor reads inputs and outputs at the same
clock edge, before the edge takes effect. So an expression in `golden_expressions` fits an output
that follows the inputs without a register. `tolerance_bits` is the number of bits in which such
an output may differ; an unknown bit always counts as a difference. With `check_probability` the
scoreboard reports the share of ones of each unsigned output word over the run.

A limit that no word of an input can meet is refused, and so are two settings that have no
meaning here: a `golden_model_type` other than `"bit_true"` and a non-empty
`formal_property_map`, because the properties follow from the ports.

## Proof job

`<module>_verify.sby` proves with SymbiYosys that every output keeps its value while the reset
holds. That is true for a register with a reset value and false for one that the reset misses. The
job expects the module as `../<module>.v` and reads the properties from `<module>_bind.sv`. In a
simulator the same file binds them to the module and also checks that no output is unknown outside
reset. The tests run the job on a shipped neuron, on a module with an active-high reset and on
faulty copies, which it must refuse.

- An output that follows an input without a register changes during reset, so its property fails.
  Take that one out.
- Outputs that are unpacked arrays are not checked. A module without a clock, a reset or any other
  output gets no job.
- A job whose properties were all removed ends with an error and does not pass.

!!! note "What was tried, and what was not"
    On 1 January 2027 the benches of a module with registers and of one without were compiled and
    run with Verilator 5.054 and the UVM library 2020.3.1 of Accellera, each with all three tests.
    The corner case found a fault that had been put into one of the modules. The commands for VCS,
    Questa and Xcelium come from the tools' documentation and were not run. The workflow
    `uvm-bench.yml` repeats the run with Verilator every week and after each change of the generator,
    and so do the tests wherever `UVM_HOME` names the folder of the library. Verilator 5.020,
    which many distributions carry, cannot compile it. The Rust file named after this generator is a
    placeholder and generates nothing.

## Quick Start

```python
from sc_neurocore.uvm_gen import RTLModule, StimulusConfig, UVMGenerator

module = RTLModule.from_verilog_source(
    "module gate(input wire clk, input wire rst_n, input wire [7:0] a, output reg [7:0] y);"
    " endmodule"
)
generator = UVMGenerator(stimulus=StimulusConfig(num_transactions=200), simulator="verilator")
files = generator.generate(module).to_dict()
print(len(files), files["gate.f"].splitlines()[-1])  # 14 gate_bind.sv
```

Write the files into a folder beside the module, set `UVM_HOME` and run `make regression`. Verilator
needs an SMT solver for random words with limits; `VERILATOR_SOLVER="z3 --in"` names Z3.

::: sc_neurocore.uvm_gen.uvm_gen
