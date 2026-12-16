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

The separate Q16.16 trajectory test uses `sc_lapicque_exact_flow_q1616`.
Its measured voltage and event bounds apply only to the enrolled currents.

For the counted source identity, source voltage input, strength-duration law,
and no-reset first-attainment semantics, see [LapicqueNeuron](lapicque.md).
