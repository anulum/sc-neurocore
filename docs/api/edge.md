# Edge — bare-metal SC runtime + AER mesh

Python edge tools provide packed stochastic inference and an AER mesh
router. For byte-compatible packed weights and streams on a bare-metal
target, use the Rust crate's `tinysc_riscv::edge` module. The native Q8.8
weight format and the encoder in `tinysc_riscv::lfsr` have different semantics.
So has `tinysc_riscv::neuron::LifNeuron`: each tick divides its whole potential
by a power of two, and it can rest after a spike. The Izhikevich neurons of both
sides take the same steps.

```python
from sc_neurocore.edge import (
    # Packed bitstream primitives
    popcount32, popcount_slice, sc_and, sc_or, sc_xor, sc_sub, sc_mux,
    and_packed, mux_packed, probability, scc,
    # Pseudo-random / low-discrepancy encoders
    Lfsr16, SobolGenerator,
    # SC neurons
    LifNeuron, IzhikevichNeuron,
    # Network runner
    SCLayer, SCNetwork,
    # Telemetry + serialisation + board profiles
    TelemetryRing, LayerTelemetry, DeviceTelemetry,
    WeightHeader, LayerHeader, WEIGHT_MAGIC,
    serialize_weights, deserialize_weights,
    PowerProfile, Board,
    PowerThermalConfig, build_power_thermal_model_from_vivado_reports,
    WebDeploymentConfig, build_web_deployment,
)
from sc_neurocore.edge.aer_router import AERRoutingDaemon
```

---

## Browser Deployment Scaffold

`sc_neurocore.edge.web_deploy` emits a deterministic static web bundle for
`.nir`, `.pt`, `.pth`, and JSON model artefacts. It is the first slice of the
WASM/WebGPU deployment path: generation does not require a browser, WebGPU
driver, Node.js, or a native WASM toolchain, and the emitted `manifest.json`
records the runtime contract honestly.

```python
import nir
import numpy as np

from sc_neurocore.edge import WebDeploymentConfig, build_web_deployment

graph = nir.NIRGraph(
    nodes={
        "input": nir.Input(np.array([2])),
        "weights": nir.Linear(np.eye(2)),
        "neurons": nir.IF(r=np.ones(2), v_threshold=np.ones(2)),
        "output": nir.Output(np.array([2])),
    },
    edges=[("input", "weights"), ("weights", "neurons"), ("neurons", "output")],
)
nir.write("model.nir", graph)

manifest = build_web_deployment(
    "model.nir",
    "build/web",
    WebDeploymentConfig(dt=1.0, bitstream_length=256),
)
print(manifest.artefacts["html"])  # index.html
```

Generated layout:

```text
build/web/
  index.html
  manifest.json
  model/model.nir
  runtime/sc_neurocore_web.js
  runtime/sc_neurocore_webgpu.wgsl
```

The browser runtime loads the manifest, checks WebGPU availability, and exposes
the SC probability contract used by later WASM kernels. The WGSL kernel clamps
probabilities into `[0, 1]`; it is intentionally small so it can be used as a
capability and packaging test before computational kernels are added.

---

## 1. Mathematical formalism

### 1.1 Packed bitstream word

A bitstream of length $L$ is stored as $\lceil L/32 \rceil$ unsigned
32-bit words. The popcount of one word is Wilkes–Wheeler–Gill:

$$
\mathrm{popcount32}(x)
= \sum_{b=0}^{31} \bigl((x \gg b) \wedge 1\bigr),
$$

computed in six SWAR steps (shift-and-mask) — the same algorithm as
`core_engine::bitstream::popcount32` in the Rust crate.

### 1.2 SC arithmetic via bitwise ops

Let $A,B \in \{0,1\}^{L}$ be independent unipolar streams with bit
probabilities $p_{A},\,p_{B}$. The SC arithmetic operators are:

$$
\begin{aligned}
\text{multiply}         \quad & A \wedge B,
  & p_{A\wedge B} &= p_{A}\,p_{B} \\
\text{saturating add}   \quad & A \vee B,
  & p_{A\vee B} &= p_{A} + p_{B} - p_{A}\,p_{B} \\
\text{abs.\ difference} \quad & A \oplus B,
  & p_{A\oplus B} &= p_{A}(1-p_{B}) + p_{B}(1-p_{A}) \\
\text{sat.\ subtract}   \quad & A \wedge \neg B,
  & p_{A \setminus B} &= p_{A}(1 - p_{B}) \\
\text{scaled add (MUX)} \quad & (S \wedge A) \vee (\neg S \wedge B),
  & p_{\text{mux}} &= p_{S}\,p_{A} + (1-p_{S})\,p_{B}
\end{aligned}
$$

These identities are the foundation of stochastic computing
(Gaines, 1967) and make all SC layers computable with only AND / OR /
NOT / MUX cells.

### 1.3 Alaghi–Hayes SCC

$$
\mathrm{SCC}(A,B) =
\begin{cases}
\dfrac{p_{A \wedge B} - p_{A}p_{B}}{\min(p_{A},\,p_{B}) - p_{A}p_{B}},
  & p_{A \wedge B} \geq p_{A}p_{B} \\[4pt]
\dfrac{p_{A \wedge B} - p_{A}p_{B}}{p_{A}p_{B} - \max(0,\,p_{A}+p_{B}-1)},
  & \text{otherwise}
\end{cases}
$$

:func:`scc` implements the case-split exactly, in whole numbers from the
counted ones, so events that are rare in a long stream keep their
correlation; output is bounded in $[-1,\,+1]$.

### 1.4 LFSR-16 encoder

`Lfsr16` shifts right. Zero selects the default seed `0xACE1`.
For each bit, XOR bits 0, 2, 3 and 5 of the current state and shift
the result into bit 15. Compare the **new** state with the threshold.
The first comparison occupies bit 0 of the first word. Unused high bits
in a partial word are zero. Repeated calls continue from the last state.

Over a full period of 65,535 nonzero states, a strict comparison with
threshold $\theta$ gives $\max(0,\theta-1)$ ones. Even at 65,535
the state equal to the threshold produces zero.

### 1.5 Sobol low-discrepancy sequence

:class:`SobolGenerator` implements 1-D Sobol with Joe–Kuo direction
numbers (dimension 1: $V_{k} = 2^{15-k}$ for $k = 1..16$). Using
Gray-code indexing, each step costs **one XOR**:

$$
x_{n+1} = x_{n} \oplus V_{c(n)},
\qquad
c(n) = \text{position of lowest 1-bit in } n.
$$

Bits generated with Sobol thresholding have discrepancy $O(\log^{d} N /
N)$ vs LFSR's $O(1/\sqrt{N})$, so SC pipelines fed from Sobol streams
hit target precision with $L$ up to 4× shorter.

### 1.6 LIF with popcount accumulator

:class:`LifNeuron` tracks membrane $V$ as a **running popcount** with
right-shift leak:

$$
W_{t} = V_{t} + \mathrm{popcount}(I_{t}), \qquad
V_{t+1} = W_{t} - (W_{t} \gg s), \qquad
V_{t+1} \geq \Theta \;\Rightarrow\; \text{spike},\;\; V_{t+1} \leftarrow 0,
$$

where $s$ is the leak-shift. One tick keeps the share $1 - 2^{-s}$, so the
typical $s=3$ gives a time constant of $-1/\ln(1 - 2^{-3}) \approx 7.5$
ticks. No multiplier, no FPU needed.

### 1.7 Izhikevich in Q16.16

:class:`IzhikevichNeuron` runs Izhikevich's 2003 two-variable model on a
state of signed 32-bit Q16.16 integers; its products need 64 bits:

$$
\dot{V} = 0.04 V^{2} + 5 V + 140 - U + I,
\qquad
\dot{U} = a (b V - U),
$$

with reset $(V \geq 30 \Rightarrow V \leftarrow c,\; U \leftarrow U + d)$.
One tick is an explicit Euler step of 1/256 ms, and both changes are
rounded to the nearest Q16.16 number. Q16.16 gives $\Delta = 2^{-16} \approx 1.5 \cdot 10^{-5}$ resolution on
$V$; the four presets (regular spiking, fast spiking, chattering,
intrinsic burst) match the published $(a,b,c,d)$ tuples exactly.

### 1.8 Weight-blob wire format

```text
offset | size | field
-------+------+----------------------
  0    |  4   | magic  = 0x5343_574C ("SCWL")
  4    |  4   | version
  8    |  4   | n_layers
 12    |  4   | flags
 16    |  4   | layer[0].n_inputs
 20    |  4   | layer[0].n_outputs
 24    |  4   | layer[0].threshold
 28    |  4   | reserved
 32    |  *   | layer[0].weights (n_outputs × words_per_row × u32)
 ...
```

All multi-byte fields are little-endian. `words_per_row = ⌈n_inputs/32⌉`.
The Rust reader accepts version 1 with zero flags and reserved fields,
positive layer dimensions and an exact payload length. It validates the
whole blob before yielding a layer. It borrows unaligned bytes and decodes
words on demand. Check board limits and layer connectivity separately.

```rust
use tinysc_riscv::edge::{packed_layers, Lfsr16};

fn first_mask(blob: &[u8]) -> Option<u32> {
    let layer = packed_layers(blob)?.next()?;
    let mut row = layer.row(0)?;
    row.next()
}

let mut storage = [0; 2];
let mut encoder = Lfsr16::new(0xace1);
let words = encoder.encode_into(32768, 33, &mut storage).unwrap();
assert_eq!(words.len(), 2);
```

---

## 2. Theory (why these particular mechanics)

### 2.1 Why bit-exact with Rust

To transfer a Python network's packed masks, use
`tinysc_riscv::edge::packed_layers` and `tinysc_riscv::edge::Lfsr16`.
The crate's separate `weights::read_header` reads Q8.8 data. Both
formats use the same magic value, so identifying the format by magic alone
can silently misinterpret the header. Select the reader by the producer.

### 2.2 Why integer arithmetic everywhere

The target board family (Table in §4) includes GD32VF103 (32 kB RAM, no
FPU) and ESP32-C3 (400 kB RAM, no FPU). Running an SC network there
means:

- No `float` anywhere — membrane, thresholds, weights, plasticity
  rates are all integers.
- No heap allocation — weight blobs are loaded zero-copy from flash.
- Popcount is the only inner kernel that must be fast; the RISC-V
  `cpop` extension is a single-cycle instruction, and the WWG fallback
  is ~6 cycles on cores without it.

### 2.3 Why both LFSR and Sobol

The default LFSR needs a 16-bit state and XOR feedback.
Sobol is the **precision** option: for
a target bit probability $p$, Sobol converges to $\hat{p} = p \pm
O(\log N / N)$ vs LFSR's $\pm O(1/\sqrt{N})$. On a 1024-bit stream at
$p=0.5$, LFSR's 1-σ error is ≈0.0156; Sobol's is ≈0.002. Sobol costs
more per sample (one XOR + one trailing-zero count) but lets a
bandwidth-constrained fabric cut $L$ by 4× for the same MSE.

### 2.4 Packed connection masks

Each output row stores a packed binary connection mask. Bit `i` selects
input `i`. The layer counts the ones in each selected input stream over
the logical bit length, sums those counts, and compares the total with
the output threshold. Each input keeps its position across word and
layer boundaries. `SCLayer.forward` handles a single packed input vector
with the same connection mask.

### 2.5 Cascading spike outputs

The next layer receives a full logical stream for each firing input and
an empty logical stream for each inactive input. The implementation uses
their exact one counts, `bit_length` and zero. Exported `SCWL` weights
retain their packed mask layout.

### 2.6 AER routing and supervision

The Go service accepts 28-byte big-endian spike frames on its configured
UDP port. Each destination neuron ID maps to a UDP address. The service
preserves each forwarded event's source, target, timestamp and spike
length. It assigns a fresh delivery sequence in the outgoing frame and
echoes the original sequence to the sender after a successful send.
The destination echoes the delivery sequence. The router checks the
destination address and accepts each delivery sequence once. Delivery
sequences are unique for the lifetime of a running router. A new process
uses an independently random starting offset in the positive signed 63-bit
sequence range. This makes an accidental match after a same-port restart
extremely unlikely, including when the destination and upstream sequence
are reused.

The router accepts up to 4096 pending sends and refuses a duplicate
sequence while it is pending. A send awaiting an ACK expires after two
seconds and is counted as dropped. A later dispatch, acknowledgement or
pending-count lookup retires expired entries. The Python simulation uses
the same rules through `AERRouter.dispatch_for_delivery` and
`ack_received` with the returned sequence and destination address.

`AERRoutingDaemon` can build the packaged service and pass its port and
initial route map to the child. On shutdown, it sends a termination
signal and kills the child if it exceeds the two-second grace period.
Both shutdown paths reap the child.

---

## 3. Position in the pipeline

```text
        ┌──────────────────────────────────────────────┐
        │                Python design                  │
        │  (train / evolve a network, export weights)   │
        └──────────────────┬───────────────────────────┘
                           │
                    serialize_weights()
                           │
                           ▼
                    ┌─────────────┐
                    │ .bin blob   │
                    │ (SCWL magic)│
                    └──────┬──────┘
                           │  zero-copy load on boot
                           ▼
       ┌────────────────────────────────────┐
       │         RISC-V MCU target           │
       │  ┌──────────────────────────────┐  │
       │  │  tinysc_riscv::edge (Rust)   │  │
       │  │  Lfsr16 and packed_layers    │  │
       │  │    → application inference   │  │
       │  │    → TelemetryRing           │  │
       │  └──────────────────────────────┘  │
       └─────────────────┬──────────────────┘
                         │ AER events (UDP)
                         ▼
                ┌─────────────────────┐
                │  AERRoutingDaemon   │  (Go)
                │     UDP mesh        │
                └─────────┬───────────┘
                          │
                          ▼
                 Downstream FPGA tiles
```

---

## 4. Supported boards

| Board       | RAM   | Flash  | Active µW @160 MHz | Sleep µW | Comment              |
| ----------- | ----- | ------ | ------------------: | -------: | -------------------- |
| ESP32-C3    | 400 kB | 4 MB   |             15 000 |        5 | WROOM-02-class        |
| ESP32-C6    | 512 kB | 4 MB   |             18 000 |        7 | adds 802.15.4         |
| ESP32-H2    | 320 kB | 4 MB   |             12 000 |        3 | low-power variant     |
| GD32VF103   |  32 kB | 128 kB |              8 000 |       10 | smallest, cheapest    |
| CH32V307    |  64 kB | 256 kB |             10 000 |        8 | high I/O count        |
| K210        | 8 MB  | 16 MB  |            300 000 |       50 | dual-core + KPU        |
| Generic     |  64 kB | 256 kB |             10 000 |       10 | conservative fallback  |

:meth:`PowerProfile.for_board` linearly scales `active_uw` with clock
frequency (reference 160 MHz). :meth:`MemoryFootprint.estimate` checks
that a chosen network fits before deployment.

---

## 5. Features

- 11 bitstream primitives (popcount + 5 SC ops + 3 packed variants +
  probability + SCC).
- LFSR-16 and Gray-code Sobol encoders.
- Two SC neuron models (LIF, Izhikevich with 4 presets).
- Multi-layer SCNetwork runner with per-input connection masks and exact spike cascades.
- Zero-copy weight blob (`SCWL` magic, 16-byte headers, little-endian).
- Runtime telemetry ring buffer (per-layer + per-device).
- 7 pre-profiled RISC-V MCU targets + memory-footprint estimator.
- Cargo / memory.x config generators (:func:`generate_cargo_config`,
  :func:`generate_memory_x`) for no_std RISC-V builds.
- Go AER UDP mesh router with Python lifecycle supervisor.

---

## 6. Usage

### 6.1 Run a 2-layer SC network

```python
from sc_neurocore.edge import SCNetwork, SCLayer

net = SCNetwork(bit_length=1024)
net.add_layer(SCLayer(n_inputs=32, n_outputs=16))
net.add_layer(SCLayer(n_inputs=16, n_outputs=8))
spikes = net.run([0.5] * 32)    # bool[8]
```

`SCNetwork` rejects non-integral bit lengths, non-finite or non-real input
probabilities, malformed encoded bitstream widths, and words outside the
unsigned 32-bit domain before layer execution. `SCLayer` applies the same
integer and u32-domain checks to configuration, weights, and input words, so
invalid packed data is rejected at the Python boundary. Probability and SCC
use the logical bit length, including partial final words. Packed operations
raise `ValueError` for incompatible lengths.

### 6.2 Export + reload weights

```python
from sc_neurocore.edge import serialize_weights, deserialize_weights
blob = serialize_weights(net.export_weights())
open("weights.bin", "wb").write(blob)

# On the MCU side, Rust loads it zero-copy; in Python we round-trip:
layers = deserialize_weights(open("weights.bin", "rb").read())
net2 = SCNetwork.from_weights(layers, bit_length=1024)
```

Expected blob size for a `32→16→8` network:
header (16 B) + 2 × layer header (16 B) + weight words
($16 \cdot 1 \cdot 4 + 8 \cdot 1 \cdot 4 = 96$ B) = **144 B**.

### 6.3 Power budget

```python
from sc_neurocore.edge import Board, PowerProfile
from sc_neurocore.edge.power_estimator import MemoryFootprint

prof = PowerProfile.for_board(Board.ESP32_C3, clock_mhz=80)
print(prof.duty_cycled_uw(duty=0.2))  # µW at 20 % active

fp = MemoryFootprint.estimate(
    num_layers=2, neurons_per_layer=64, bs_words=32, board=Board.GD32VF103
)
print(fp.fits_in_ram, fp.stack_bytes)
```

### 6.4 FPGA report-derived power/thermal JSON

Deployment bundles can emit a pre-silicon model from architecture settings, or
a report-derived model once Vivado has produced routed reports. The
report-derived path records the Vivado headline power, static/dynamic split,
effective TJA, junction temperature, and implementation resource counts while
preserving the SC workload metadata used by the estimator.

```python
from pathlib import Path

from sc_neurocore.edge import (
    PowerThermalConfig,
    write_power_thermal_model_from_vivado_reports,
)

reports = Path("vivado_project/sc_shd_pynq.runs/impl_1")
if reports.is_dir():  # Vivado has implemented the design
    write_power_thermal_model_from_vivado_reports(
        reports,
        "build/deployable_artifacts",
        PowerThermalConfig(
            target="zynq",
            layer_sizes=((700, 128), (128, 128), (128, 20)),
            bitstream_length=256,
            clock_mhz=100.0,
        ),
    )
```

Both paths write `schema_version = "sc-neurocore.fpga.power-thermal.v2"`. In v2
`target.total_bram_kb` is in kilobytes and `target.total_bram_kbits` gives the
target's block RAM in kilobits; v1 files carried the kilobit figure under
`total_bram_kb`, so a reader must check the version before using that field.

The emitted JSON uses `source_mode = "vivado_report_derived"`. It is still not
a substitute for physical PYNQ board measurement; it is the reproducible bridge
between routed Vivado reports and the deployment artefact directory.

Vivado project, cache, generated-IP, and run directories are intentionally
untracked. Regenerate them from the maintained HDL inputs with
`hdl/pynq/create_block_design.tcl`; publish deployable outputs as release
artefacts rather than committing AMD/Xilinx generated files to the source tree.

### 6.5 Launch the AER router

```python
from sc_neurocore.edge.aer_router import AERRoutingDaemon


def route(send_frames):
    """Route frames while send_frames() sends them to UDP port 9000; the build needs Go."""
    router = AERRoutingDaemon(port=9000, routes={12: "127.0.0.1:9001"})
    router.start(build=True)
    try:
        send_frames()  # for destination neuron 12
    finally:
        router.stop()
```

---

## 7. Verified benchmarks

Measured on 2026-11-19 on a shared Linux host with Intel Xeon E5-2640
processors and CPython 3.12.16. The benchmark runs one Python call at a
time and can use any of the host's 24 logical CPUs. The results are local
timings from `benchmarks/bench_edge.py` and the measured record is
`benchmarks/results/bench_edge.json`.

| Operation | Operations per second | Latency |
| --- | ---: | ---: |
| `popcount32` (pure Python) | 649 497 | 1.540 µs |
| `popcount_slice` (1024 words) | 672 | 1.487 ms |
| `Lfsr16.encode` (1024 bits) | 699 | 1.430 ms |
| `SobolGenerator.encode` (1024 bits) | 148 | 6.762 ms |
| `LifNeuron.tick` (32 words) | 21 100 | 47.394 µs |
| `IzhikevichNeuron.tick` | 503 300 | 1.987 µs |
| `SCNetwork.run` (32→16→8, 1024 bits) | 20 | 49.161 ms |
| `serialize_weights` (2 layers) | 49 112 | 20.362 µs |
| `deserialize_weights` (2 layers) | 33 640 | 29.726 µs |
| `scc` (1024 bits) | 6 370 | 156.987 µs |

The network benchmark uses the per-input connection masks and exact
spike counts described above. The timings describe this workload on
the shared host. The row of `IzhikevichNeuron.tick` was measured before
January 2027, when its arithmetic was repaired.

---

## 8. Citations

1. Gaines B.R. (1967). *Stochastic computing systems*. In *Advances in
   Information Systems Science*, vol. 2, Plenum, 37–172.
2. Alaghi A., Hayes J.P. (2013). *Exploiting correlation in stochastic
   circuit design*. ICCD-2013, 39–46. (SCC definition.)
3. Wilkes M.V., Wheeler D.J., Gill S. (1951). *The Preparation of
   Programs for an Electronic Digital Computer*. Addison-Wesley.
   (WWG popcount.)
4. Izhikevich E.M. (2003). *Simple model of spiking neurons*. IEEE
   TNN 14(6):1569–1572. (Two-variable Q16.16 model.)
5. Joe S., Kuo F.Y. (2008). *Constructing Sobol' sequences with better
   two-dimensional projections*. SIAM J. Sci. Comput. 30:2635–2654.
6. RISC-V Foundation (2021). *RISC-V Bit-Manipulation Extension v1.0*.
   (`cpop` / `cpopw` popcount instructions.)
7. Šotek M. (2026). *SC-NeuroCore: bare-metal SC runtime port*.
   Internal report, ANULUM.

---

## 9. Known limitations

- **Physical MCU timing is unverified.** No committed hardware measurement
  supports an ESP32-C3 inference-latency figure. Use the Python runner for
  functional verification and weight-blob authoring; measure latency on the
  target board with a recorded network, toolchain and benchmark harness.
- **Single-dimension Sobol.** Only dimension 1 (V_k = 2^{15-k}) is
  wired; decorrelating N > 1 input streams still needs a phase-shifted
  LFSR bank (see `sc_neurocore.v3.engine`).
- **No 64-bit packing on the Python side.** LFSR packs to u32;
  SobolGenerator packs to u64 — the two encoders are therefore not
  drop-in replacements in a u32-word pipeline. Pick one per layer.
- **`SCLayer.forward` has no bias term.** Dense layers are weight-only;
  the bias must be folded into the threshold at quantisation time.
- **Integer Izhikevich is a Q16.16 discretisation.** It does not match
  a double-precision simulator bit for bit. The tests compare it with the
  same Euler steps in double precision: for constant currents of 5, 10 and
  20, every preset gives the same number of spikes in 300 ms, each within
  0.5 ms. Near the smallest current that makes it fire, the times differ
  more.
- **AER router is IPv4 UDP only.** IPv6 and unix-domain sockets are
  not supported; on a Linux host with `net.ipv6.bindv6only=1` the
  router will fail to bind without explicit IPv4 address.
- **No RTT / loss bookkeeping in the Python supervisor.** Dropped AER
  packets are visible on the Go side (in `aer_router` logs) but the
  Python daemon does not surface the metric.

---

## 10. Rust parity

Run `python -m pytest tests/test_edge/test_tinysc_parity.py` with Cargo and
rustc installed. The test builds the local library offline and calls it
from a host executable. It compares:

- Python `Lfsr16.encode` and Rust `edge::Lfsr16::encode_into` for successive
  streams, including partial words, a zero seed and a full period.
- `and_packed`, `mux_packed` and `popcount_slice` on the same words.
- A Python `SCNetwork.export_weights()` blob against the bytes rebuilt from
  Rust `edge::packed_layers` and its row iterators, then reloaded in Python.

This verifies data interchange on the host. Whole-network inference on
silicon and individual neuron dynamics require separate tests.

The generated Julia file under `accel/julia/edge/` and Mojo files under
`accel/mojo/kernels/` are non-authoritative mirror transcripts. The Python
`sc_neurocore.edge.sc_network` module owns the runtime validation contract
unless a maintained loader explicitly dispatches to another language.

---

## 11. Reproducibility

Every number in §7 is reproducible from a clean checkout by running

```bash
python benchmarks/bench_edge.py
```

which writes `benchmarks/results/bench_edge.json` alongside the stdout
table. Randomness is deterministic: `Lfsr16(0xACE1)` and
`SobolGenerator(0)` have no hidden entropy, and `SCNetwork.run`
initialises a fresh LFSR per call.

Scheduler load and CPU frequency affect timing comparisons. Record the
host context and use the same workloads for both runs.

---

## 12. Embedding hook — telemetry ring

:class:`TelemetryRing` is a fixed-capacity lock-protected ring buffer
that stores u32 samples (Python uses an ``int`` list internally; the
Rust counterpart uses ``[u32; N]`` on the MCU). The ring is
`threading.Lock`-guarded on the Python side for multi-thread writers;
the Rust side uses a single-producer assumption and needs no lock.

API:

- :meth:`TelemetryRing.push(value)` — overwrite-on-full append.
- :meth:`TelemetryRing.mean()` — arithmetic mean of the current
  window.
- :meth:`TelemetryRing.last()` — most recent value.
- :attr:`TelemetryRing.count` — number of live entries (<= capacity).
- :attr:`TelemetryRing.capacity` — construction-time fixed capacity
  (default 256).

:class:`LayerTelemetry` wraps two rings — ``spike_rate_ring`` and
``utilization_ring`` (both capacity 64 by default) — and records per-
tick activity via :meth:`LayerTelemetry.record_tick(n_spikes, n_neurons)`.
:class:`DeviceTelemetry` aggregates a dict of :class:`LayerTelemetry`
and exposes :meth:`DeviceTelemetry.summary` returning a JSON-ready
dict of per-layer `(spike_count, tick_count, mean_spike_rate,
mean_utilization)` plus device-level `(total_ticks, total_spikes,
error_count)`.

On the MCU side the rings are the same shape and the same field
semantics; the Rust `telemetry::DeviceTelemetry::summary()` returns the
same dict (serialised as JSON to the UART/WebSocket transport), so the
HIL debugger's frame schema is invariant across target. A shared-
memory fast path between Rust and Go is not yet wired — today the
data travels as JSON over UART or WebSocket.

---

## Reference

- Sources (package root):
  - `src/sc_neurocore/edge/__init__.py` (74 LOC, re-export surface)
  - `src/sc_neurocore/edge/bitstream.py` (109 LOC)
  - `src/sc_neurocore/edge/lfsr.py` (66 LOC)
  - `src/sc_neurocore/edge/sobol.py` (91 LOC)
  - `src/sc_neurocore/edge/neuron.py` (107 LOC, LIF + Izhikevich)
  - `src/sc_neurocore/edge/sc_network.py` (266 LOC)
  - `src/sc_neurocore/edge/weights.py` (129 LOC, SCWL format)
  - `src/sc_neurocore/edge/telemetry.py` (133 LOC)
  - `src/sc_neurocore/edge/power_estimator.py` (113 LOC)
  - `src/sc_neurocore/edge/deploy.py` (63 LOC)
  - `src/sc_neurocore/edge/aer_router.py` (48 LOC, Go supervisor)
- Go daemon: `src/sc_neurocore/accel/go/services/aer_router/main.go` +
  `main_test.go`.
- Benchmark: `benchmarks/bench_edge.py`.
- Parity test vs Rust `tinysc_riscv`: `tests/test_edge/test_tinysc_parity.py`.

::: sc_neurocore.edge.aer_router
    options:
      show_root_heading: true

::: sc_neurocore.edge.bitstream
    options:
      show_root_heading: true

::: sc_neurocore.edge.lfsr
    options:
      show_root_heading: true

::: sc_neurocore.edge.sobol
    options:
      show_root_heading: true

::: sc_neurocore.edge.neuron
    options:
      show_root_heading: true

::: sc_neurocore.edge.sc_network
    options:
      show_root_heading: true

::: sc_neurocore.edge.weights
    options:
      show_root_heading: true

::: sc_neurocore.edge.power_estimator
    options:
      show_root_heading: true
