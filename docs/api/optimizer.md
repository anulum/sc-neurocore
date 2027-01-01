<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Optimiser API reference
-->

# Optimiser API

The `sc_neurocore.optimizer` package exposes two optimisation surfaces:

- `fit_to_target(...)` for deterministic resource fitting against FPGA target
  budgets.
- `SurrogateSCOptimizer` for ML-guided stochastic-computing compiler choices
  using generated analytical design points plus optional measured observations.

It also exposes strict evidence loaders so benchmark and synthesis reports can
feed the surrogate without fabricating missing LUT, power, latency, or accuracy
values.

## Deterministic Resource Fitting

Use `fit_to_target` to check a resource estimate from layer dimensions. This
mode leaves weights and bitstream length intact because the estimate cannot
see their effect on hardware resources.

```python
import numpy as np

from sc_neurocore.optimizer import fit_to_target

weights = [np.ones((16, 32), dtype=np.float32)]
result = fit_to_target(
    layer_sizes=[(32, 16)],
    weights=weights,
    target="ice40",
    initial_bitstream_length=256,
)

print(result.summary())
```

The legacy `ice40` estimate uses the HX8K budget. For an actual compiler
fit, supply a graph factory and select the named `ice40:UP5K` device. The
factory maps each weight matrix and the bitstream length into a verified
IR graph of the same model.

```python
import numpy as np

from sc_neurocore.optimizer import fit_to_target
from sc_neurocore_engine.ir import ScGraphBuilder


def build_graph(weights, length):
    builder = ScGraphBuilder("fit_dense")
    pixels = builder.input("pixels", "vec<fixed<4,3>,1>")
    matrix = builder.constant_f64_vec(weights[0].ravel().tolist(), "fixed<16,3>")
    leak = builder.constant_i64(16, "fixed<16,8>")
    gain = builder.constant_i64(256, "fixed<16,8>")
    spikes = builder.dense_forward(
        pixels, matrix, leak, gain, n_inputs=1, n_neurons=32,
        stream_length=length, seed_base=9029, y_max=300,
    )
    builder.output("spikes", spikes)
    return builder.build()


weights = [np.array([0.125 if i % 2 == 0 else 0.375 + 0.125 * (i % 5)
                     for i in range(32)]).reshape(32, 1)]
result = fit_to_target(
    layer_sizes=[(1, 32)],
    weights=weights,
    target="ice40:UP5K",
    graph_factory=build_graph,
    clock_mhz=12,
    timeout_seconds=120,
)
print(result.summary())
```

Yosys and nextpnr-ice40 measure the original graph and, when it violates a
constraint, evaluate candidate weight values. The first candidate that uses
fewer core logic cells and passes the package, capacity and timing checks is
returned. If no candidate qualifies, the original graph and weights are
returned. If a tool cannot measure the graph, the unavailable counts are
`None`. Inspect `routing_evidence` for the tool verdict and use `compiled_graph`
for the exact selected graph. The route runs out of context and is hardware
tool evidence. Model accuracy and physical-board behaviour require their own
validation.

## Surrogate-Guided SC Optimisation

Use `SurrogateSCOptimizer` when the compiler must choose per-layer stochastic
computing settings under LUT, power, and latency pressure:

```python
from sc_neurocore.optimizer import SurrogateSCOptimizer, TargetHardwareProfile
from sc_neurocore.optimizer.sc_optimizer import HardwareBudget, LayerProfile

target = TargetHardwareProfile(
    name="ice40-low-power",
    budget=HardwareBudget(max_luts=7680, max_power_mw=250.0, max_latency_cycles=4096),
)
network = [
    LayerProfile(id="encoder", mac_count=256, is_critical_path=True),
    LayerProfile(id="decoder", mac_count=128),
]

report = SurrogateSCOptimizer(target).optimise(network)
```

The report contains selected bitstream length, decorrelator, precision, LFSR
polynomial, estimated LUTs, power, latency, utility score, and any rejected
layers.

## Measured Evidence

Measured observations are optional but preferred. The loader accepts JSON
payloads with `observations`, `benchmark_observations`, `layers`, `runs`, or
`results` records and raises `ObservationLoadError` when required fields are
missing. Numeric metrics must be finite, non-negative numbers; integer fields
such as `mac_count`, `bitstream_length`, `precision_bits`, `luts_used`, and
`latency_cycles` reject booleans and fractional values.

```python
import json
from pathlib import Path

from sc_neurocore.optimizer import load_observations

Path("observations.json").write_text(
    json.dumps(
        {
            "observations": [
                {
                    "mac_count": 256,
                    "bitstream_length": 256,
                    "decorrelator": "lfsr",
                    "mode": "unipolar",
                    "precision_bits": 8,
                    "lfsr_polynomial": "x16+x14+x13+x11+1",
                    "luts_used": 3120,
                    "power_mw": 41.5,
                    "latency_cycles": 260,
                    "accuracy_score": 0.97,
                }
            ]
        }
    ),
    encoding="utf-8",
)  # the numbers only show the form; put in what your board and tools report
observations = load_observations("observations.json")
```

For raw Vivado or Quartus reports, use the package helper:

```python
from sc_neurocore.optimizer import build_payload_from_reports, write_payload

if Path("build/vivado_power.rpt").is_file():  # Vivado has written its reports
    payload = build_payload_from_reports(
        design_path="build/network_design.json",
        utilisation_path="build/vivado_utilisation.rpt",
        power_path="build/vivado_power.rpt",
        timing_path="build/vivado_timing.rpt",
        accuracy_score=0.991,
        clock_mhz=100.0,
        inferences_per_run=1,
    )
    write_payload(payload, "build/synthesis_observations.json")
```

The same flow is available from the CLI:

```bash
sc-neurocore collect-synthesis \
  --design build/network_design.json \
  --utilisation build/vivado_utilisation.rpt \
  --power build/vivado_power.rpt \
  --timing build/vivado_timing.rpt \
  --accuracy-score 0.991 \
  --clock-mhz 100 \
  --inferences-per-run 1 \
  --out build/synthesis_observations.json
```

Energy fields are computed only when both `clock_mhz` and
`inferences_per_run` are provided. Vendor reports remain the evidence source;
the helper does not run synthesis or invent measurements.

::: sc_neurocore.optimizer
    options:
      show_root_heading: true
