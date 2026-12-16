# SCLapicqueLIFNeuron

**Module:** `sc_neurocore.neurons.models.lapicque`

This count-neutral project identity preserves SC-NeuroCore's historical
repetitive exact-flow, hard-reset LIF recurrence. It exists so compatibility
behaviour is never deleted and is never mistaken for the complete Lapicque
1907 polarization experiment.

```python
from sc_neurocore.neurons.models import SCLapicqueLIFNeuron

neuron = SCLapicqueLIFNeuron(tau=20.0, resistance=1.0, dt=1.0)
voltage, events = neuron.simulate_complete(1_000, 5.0)
assert events.sum() == 200
```

For constant injected current $I$,

$$
v_{n+1}=v_\infty+(v_n-v_\infty)e^{-\Delta t/\tau},\qquad
v_\infty=v_\mathrm{rest}+RI.
$$

If the candidate reaches `v_threshold`, it emits and hard-resets to `v_reset`.
The paired `sc_lapicque_lif.toml` and JSON schemas use exponential Euler
with a 1 ms step and a 20 ms time constant. This compatibility identity
adds no literature-model count.

## Fixed-point profiles

The historical formal input `hdl/formal/catalogue/sc_lapicque.v` uses
Q8.8. To generate the current implementation of that interface, use

```python
from sc_neurocore.neurons.universal_dsl import UniversalNeuron

rtl = UniversalNeuron.from_schema("sc_lapicque_lif").to_verilog(
    module_name="sc_lapicque", data_width=16, fraction=8, function_lowering="lut-v1"
)
```

At the default parameters, the encoded exponential argument is −12.
Lookup bin 127 evaluates the relative exponential at −0.125 and returns
word 241. Starting at rest, drive word 5439 leaves voltage word 255
without an event, although the exact flow crosses threshold. Word 5440
reaches 256 and immediately resets to zero. The current emitter widens
the drive minus voltage before division. The archived input can wrap on
large polarity reversals, so use fresh emission for full-range drives.

## Formal checks for fresh Q8.8 emission

Run `python -m pytest -q tests/test_formal_sc_lapicque_lif_q88.py` with
SymbiYosys, Yosys and Z3 installed. The first sampled clock must have reset
asserted. Later reset samples and signed 16-bit drives are unrestricted.
For each active step, divide the widened difference between drive and
voltage by 20 toward zero, multiply by 241 and shift right arithmetically
by eight. Add this increment to the previous voltage. A candidate of 256
or higher produces a spike and zero voltage. The test compares both public
outputs at the next sample, with reset taking priority.

The proof uses temporal induction with a five-step bound. A separate
six-step cover run requires threshold equality, a voltage one word below
threshold, consecutive spikes, a difference above 32767 and reset after a
nonzero voltage. These checks concern sampled digital behaviour at the
default parameters. They do not establish real-valued equivalence or
timing between clock edges. The archived catalogue job checks only that
reset clears the spike output.

The separate Q16.16 trajectory test uses `sc_lapicque_exact_flow_q1616`.
Its measured voltage and event bounds apply only to the enrolled currents.

For the counted source identity, source voltage input, strength-duration law,
and no-reset first-attainment semantics, see [LapicqueNeuron](lapicque.md).
