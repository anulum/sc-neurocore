# Autonomous Learning API Reference

The Autonomous Learning module provides high-performance, stochastic-compatible online plasticity rules written in Rust and bridged to Python, Go, and Julia via C-FFI.

## Available Rules

The engine supports 4 primary rules, identified via C-FFI integer enumerations:

- `RULE_ELIGENT = 0`: Eligibility traces with intrinsic rate homeostasis.
- `RULE_STDP = 1`: Classic Spike-Timing Dependent Plasticity.
- `RULE_REWARD_STDP = 2`: Neuromodulatory/Reward-gated STDP (R-STDP).
- `RULE_BCM = 3`: Bienenstock-Cooper-Munro sliding threshold metaplasticity.

## Python Integration

`sc_neurocore._native.learning_bridge` is the stable compatibility facade. Its
implementation is separated into runtime/ABI binding, validation, scalar Rust
owners, Rayon layers, WGPU layers, Torch dynamics, mixed precision, autograd,
and backend selection. The facade preserves historical class identities and
does not make Rust backends depend on PyTorch being installed.

```python
from sc_neurocore._native.learning_bridge import RULE_STDP, RustPlasticityRule

with RustPlasticityRule(
    rule_type=RULE_STDP, weight=0.5, param_a=0.01, param_b=0.012
) as rule:
    rule.step(pre_spike=True, post_spike=False, dt=0.001, reward=0.0)
    current_weight = rule.weight
```

`param_a` and `param_b` are rule-family parameters. For STDP, `param_a`
selects the potentiation rate and the native engine derives depression as half
that rate; `param_b` is reserved and native STDP trace constants remain 20
seconds. For R-STDP,
`param_b` is the eligibility time constant. For BCM it is the sliding-threshold
time constant, and for ELIGENT it is the eligibility time constant. Constructors
reject unknown rule identifiers, non-finite parameters, and weights outside
`[0, 1]`; step methods reject non-Boolean spikes, non-finite rewards, and
non-positive timesteps. The library computes with 32-bit numbers, so a number
that would become infinite or a timestep that would become zero there is
rejected by name as well.

A step, reset or reading that fails inside the library raises a `RuntimeError`
that names the function, and the interpreter goes on. The object may be half
advanced then, so it refuses every further call until `reset()`, or
`load_state_dict()` for a `RustRuleLayer`. A Boolean array over foreign memory
whose bytes are neither 0 nor 1 is rejected with a `ValueError` before any rule
moves.

Use `RustRuleLayer` for an equal-length vector updated by Rayon and
`RustWgpuRuleLayer` for the optional WGPU backend. Both expose `get_weights()`,
`reset()`, explicit `close()`, and context-manager ownership. After `close()`
every other call raises a `RuntimeError`; only `load_state_dict()` of a
`RustRuleLayer` builds a new layer in its place. A `RustRuleLayer` that would
take more than half of the memory of the host, at 80 bytes for each rule, is
rejected with a `ValueError`. Rayon state
dictionaries contain an opaque, versioned byte buffer. Restore uses the
length-aware Rust parser and swaps the native handle only after the entire
payload is validated. WGPU state restore checks the weight vector and calls the
native `set_wgpu_weights` ABI; it never silently ignores requested state.

The parameters of `RustWgpuRuleLayer` are those of the shader and differ from
the ones of the other two backends: `param_b` is the depression rate, `tau_e`
the eligibility time constant of ELIGENT and R-STDP, and `tau_plus` the
sliding-threshold time constant of BCM. With the same constants the weights
agree with those of `RustRuleLayer`.

`RustWgpuRuleLayer` asks the graphics adapter for storage bindings of 1 GiB, or
for as much as the adapter offers. A layer needs four bytes in one binding for
each rule; a larger one is rejected with a `ValueError` that names both numbers.
A driver that computes on the processor, such as Mesa's `lavapipe`, is taken only
with `SC_NEUROCORE_WGPU_SOFTWARE=1` in the environment before the first layer is
made, so that nobody takes it for a graphics processor. The library asks for the
adapter once in a process.

`create_plasticity_layer(count, backend=...)` accepts `"rust"`, `"rust-wgpu"`,
or `"torch"`. Torch is imported only for the Torch choice. `TorchRuleLayer`
validates public tensor shapes/domains, supports per-state mixed-precision
controls, and uses the custom biological autograd transition only when
`autograd=True`.

## Go Integration

The Go services wrap the `libautonomous_learning.so` object using `cgo`. Run
local snippets from `src/sc_neurocore/accel/go` so the module
`github.com/anulum/sc-neurocore/accel` resolves. For a source-bound library,
point both the linker and runtime loader at the artefact directory:

```bash
export SC_NEUROCORE_LIB_PATH=/absolute/path/libautonomous_learning.so
export CGO_LDFLAGS="-L$(dirname "$SC_NEUROCORE_LIB_PATH")${CGO_LDFLAGS:+ $CGO_LDFLAGS}"
export LD_LIBRARY_PATH="$(dirname "$SC_NEUROCORE_LIB_PATH")"
```

```go
import "github.com/anulum/sc-neurocore/accel/autonomous_learning"

rule := autonomous_learning.NewPlasticityRule(autonomous_learning.RuleStdp, 0.5, 0.1, 0.05)
defer rule.Destroy()

if err := rule.Step(true, false, 0.0); err != nil {
    return err
}
if err := rule.StepDt(false, true, 0.0, autonomous_learning.DefaultDt); err != nil {
    return err
}
currWeight, err := rule.TryWeight()
if err != nil {
    return err
}
```

Go constructors return `nil` for invalid configurations. Step/reset methods
return sentinel-compatible errors for closed handles, invalid timesteps,
non-finite rewards, and length mismatches, `ErrRefused` for arguments that the
library itself did not take, and `ErrFailed` after a failure inside it. `TryWeight()` and
`TryGetWeights()` are the non-panicking read APIs; `Weight()` and
`GetWeights()` retain legacy panic semantics only for already-closed handles.
Explicit `Destroy()` prevents live native objects from leaking.

## Julia Integration

```julia
include("src/sc_neurocore/accel/julia/_native/learning_bridge.jl")
using .LearningBridgeAccel

rule = LearningBridgeAccel.RustPlasticityRule(
    LearningBridgeAccel.RULE_STDP, 0.5f0, 0.01f0, 20.0f0
)
LearningBridgeAccel.step(rule, true, false, 0.0f0, 0.001f0)
w = LearningBridgeAccel.weight(rule)
LearningBridgeAccel.destroy_rule(rule)
```

Set `SC_NEUROCORE_LIB_PATH` before Julia starts to select the same exact
artefact used by Python and Go. Julia rejects invalid configuration domains,
null construction, closed handles, non-finite values, non-positive timesteps,
and unequal or empty batch vectors. A step that the library refuses raises an
`ArgumentError`, and a failure inside the library raises an error that names the
function.

## Hardware Notes

BCM thresholds, STDP traces, and ELIGENT eligibility state live behind opaque
native handles. Release them explicitly: `close()`/a `with` block in Python,
`Destroy()` in Go, and `destroy_rule()` in Julia. Finalisers are a last-resort
safety net, not the deterministic lifecycle contract.

`benchmarks/bench_autonomous_learning.py` measures the exact parent and
candidate source trees and exact native libraries through isolated Python,
Rust, Torch, Go, and Julia probes. The committed JSON is local regression
evidence, not a hardware-throughput claim; see the benchmark report for the
captured load and interpretation.
