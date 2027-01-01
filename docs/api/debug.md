# Spike-Level Debugger + HIL Telemetry

Three complementary debug surfaces for stochastic-computing and spiking
neural networks: an **offline spike tracer + analyser** for post-mortem
divergence and causality analysis, a **live bitstream oscilloscope**
(``sc_scope``) that computes per-layer density / effective-bits / SCC
on a stream of packed bitstream words (a simulated source is built in;
a hardware link needs a deployment-specific transport), an **adaptive SC doctor** (``sc_doctor``) that
auto-tunes bitstream length on-the-fly and adds Hamming(7,4) ECC when
needed, and a **Hardware-in-the-Loop telemetry daemon** that multiplexes
protobuf ``HILFrame`` messages onto a WebSocket for GUI/CI consumers.

```python
from sc_neurocore.debug.tracer import SpikeTracer, ExecutionTrace
from sc_neurocore.debug.analyzer import (
    find_divergence, spike_diff, causal_chain,
    DivergencePoint, CausalEvent,
)
from sc_neurocore.debug.sc_doctor import ScDoctor
from sc_neurocore.debug.sc_scope import (
    TransportBackend, TransportConfig, TransportType,
    BitstreamSample, AnalysisWindow, LiveAnalyzer,
    LayerErrorBudget, TriggerEngine, TriggerCondition,
    TriggerEvent, TriggerType, ScopeSession, ScopeRenderer,
    compute_scc,
)
from sc_neurocore.debug.hil_server import HILServerDaemon
from sc_neurocore.debug.hil_debugger import HILDebugger
```

---

## 1. Mathematical formalism

### 1.1 Offline trace divergence

Two :class:`ExecutionTrace` objects $A$ and $B$ with binary spike
matrices $S^{A}, S^{B} \in \{0,1\}^{T \times N}$ diverge at

$$
t^{\star} = \min\bigl\{\, t \,:\, \exists n \in [0,N)\;
           \mathrm{with}\; S^{A}_{t,n} \neq S^{B}_{t,n} \,\bigr\},
$$

and :func:`find_divergence` returns the tuple
$(t^{\star}, n^{\star}, S^{A}, S^{B}, V^{A}, V^{B},
|V^{A}_{t^{\star},n^{\star}} - V^{B}_{t^{\star},n^{\star}}|)$.
The associated mismatch rate is

$$
\rho_{\text{mis}} = \frac{1}{T N}
  \sum_{t,n} \mathbf{1}\!\left[S^{A}_{t,n} \neq S^{B}_{t,n}\right].
$$

### 1.2 Backward causal chain

The chain $\mathcal{C}$ of a target $(n^{\star},\, t^{\star})$ starts with the target itself.
Going back step by step over at most $D$ steps, a spike of neuron $m$ at step $s$ joins it when a
connection from $m$ took current to a neuron $k$ of the chain in time:

$$
S_{s,m} = 1
\quad\text{and}\quad
s + 1 + d_{mk} \leq t
\quad\text{for some } (k,t) \in \mathcal{C},
$$

where $d_{mk}$ is the delay of the connection in steps. Input that arrived before step $t$ counts,
because a membrane remembers it. The sign of the weight plays no part.

:class:`SpikeTracer` records the connections that carry current, so
:func:`causal_chain` lists only spikes that reached the neuron. A trace from another
source, such as hardware, may come without them; then every spike of the
last $D$ steps is listed, which includes more than the causes.

### 1.3 Bitstream density + effective bits (Shannon)

For a packed u32 bitstream of length $L = 32\,w$ with popcount $p$,

$$
d = \frac{p}{L},
\qquad
H(d) =
\begin{cases}
0, & d \in \{0,1\} \\
-\bigl(d\log_{2}d + (1-d)\log_{2}(1-d)\bigr) \cdot L,
  & 0 < d < 1.
\end{cases}
$$

$H(d)$ is the :class:`BitstreamSample` ``effective_bits`` property — the
Shannon entropy of the stream scaled by length. A fully biased stream
($d=0$ or $d=1$) carries zero information; $d=0.5$ yields $L$ bits.

### 1.4 Stochastic-computing correlation (SCC)

For two u32-packed bitstreams $A,B$ of length $L$ with
$p_{A} = \frac{\mathrm{popcount}(A)}{L}$,
$p_{B} = \frac{\mathrm{popcount}(B)}{L}$,
$p_{AB} = \frac{\mathrm{popcount}(A \wedge B)}{L}$,

$$
\mathrm{SCC}(A, B) =
\begin{cases}
\dfrac{p_{AB} - p_{A}\, p_{B}}{\min(p_{A}, p_{B}) - p_{A}\, p_{B}},
  & p_{AB} > p_{A}\, p_{B} \\[1ex]
\dfrac{p_{AB} - p_{A}\, p_{B}}{p_{A}\, p_{B} - \max(0,\, p_{A} + p_{B} - 1)},
  & p_{AB} < p_{A}\, p_{B}
\end{cases}
$$

and $0$ when $p_{AB} = p_{A} p_{B}$, which includes streams of equal bits. The
result lies in $[-1, +1]$. Both parts of the fraction are computed in whole
numbers from the three popcounts and $L$, so events that are rare in a long
stream keep their correlation.

This is Alaghi & Hayes' original SC-correlation measure
(Alaghi & Hayes, 2013) bounded in $[-1,+1]$: $+1$ = perfectly
correlated, $0$ = independent, $-1$ = anti-correlated.
:func:`compute_scc` calls the Rust kernel of ``stochastic_doctor_core``
when the compiled extension is importable and otherwise walks the stream
word by word in Python; the Mojo kernel ``scc_numerator`` (see
[`mojo_accel.md`](mojo_accel.md) §1.3) computes the same numerator for bulk offline
analyses and is not called by the scope (see the limitations below).

### 1.5 Adaptive bitstream-length feedback

:class:`ScDoctor` maintains a length $L$ and runs the control law

$$
L_{t+1} =
\begin{cases}
\min(2^{32}-1,\, 2 L_{t}), & \mathrm{SCC}_{t} > 0.15 \\
\max(256,\, \lfloor L_{t}/2 \rfloor), & \mathrm{SCC}_{t} < 0.05 \text{ and } L_{t} > 256 \\
L_{t}, & \text{otherwise}
\end{cases}
$$

with ECC auto-enabled when $L_{t} > 2048$. The hysteresis window
$[0.05,\,0.15]$ prevents the length from oscillating on noisy streams;
the $L \geq 256$ floor guarantees the 8-bit effective precision target
of a doctor that starts at 256 bits or more. A shorter start is left as
it is. The native core counts in 32 bits, so a start outside
$[0,\,2^{32}-1]$ is refused in both implementations.

### 1.6 Hamming(7,4) single-bit correction

Encoding maps 4 data bits $d_{1}d_{2}d_{3}d_{4}$ to a 7-bit codeword by

$$
p_{1} = d_{1} \oplus d_{2} \oplus d_{4}, \quad
p_{2} = d_{1} \oplus d_{3} \oplus d_{4}, \quad
p_{3} = d_{2} \oplus d_{3} \oplus d_{4}.
$$

Decoding recomputes the three syndrome bits and flips the single erred
bit if any $s_{i} \neq 0$. The code corrects **exactly one** error per
7-bit block — sufficient for the transient switching-noise model on the
JTAG / UART transport, not for burst errors.

### 1.7 Layer error budget

Per-layer :class:`LayerErrorBudget` tracks

$$
e_{t} = |d_{t} - d^{\star}|, \quad
\text{violation} \Leftrightarrow e_{t} > \tau,
\quad
\text{pass\_rate} = 1 - \frac{\sum_{t} \mathbf{1}[e_{t} > \tau]}{T}.
$$

The observed density $d_{t}$ is compared with the golden-model
expected density $d^{\star}$; under the Gaussian rate approximation at
$d = 0.5$ the default tolerance $\tau = 0.05$ is 2$\sigma$ on a 400-bit
stream and 3.2$\sigma$ on a 1024-bit one.

---

## 2. Theory (why these particular mechanics)

### 2.1 Separating trace recording from analysis

:class:`SpikeTracer` does **not** bake analysis into the stepping loop.
Instead it records full $(\text{spikes},\,\text{voltages},\,\text{currents})$
tensors, and analyses (divergence, causality) run off the recorded trace.
This matters because neuromorphic debugging frequently involves asking
new questions a day later — a recorded trace lets you re-query without
re-simulating. The storage cost is $3TN$ floats/bytes per trace, which
at $T=10^{4},\,N=10^{3}$ is ~240 MB for double-precision and 30 MB for
float32 — manageable for single-run post-mortems.

### 2.2 Live vs. offline: two price points

``sc_scope`` runs on a *streaming* budget: the work per sample grows
with its words (popcount) and with the number of triggers, the analysis
windows are fixed-length buffers, and only the error-budget history
grows with every checked sample. The offline
tools (``find_divergence``, ``spike_diff``, ``causal_chain``) run on a
*snapshot* budget: O(TN) or O(DN) over the full trace. Both exist because
most bugs are easier to catch in one mode but not the other — a slow
drift in mean density is obvious on the live scope; a single-step spike
inversion is obvious in the offline diff.

### 2.3 Why pure-Python ScDoctor instead of FPGA microcontroller

A design choice: the doctor has to stay in the Python host during
R&D so it can be tuned without re-synthesis. Once a working control law
is validated, the same constants (``initial_length``, threshold pair,
ECC-on threshold) lift to a SystemVerilog FSM on the hardware side
(see `hdl_gen.md` §3). The Python module is the reference implementation;
the Verilog is its compiled mirror.

### 2.4 Why Hamming(7,4) rather than BCH or LDPC

The transport protocol is small-frame (32–256 bytes) and noise is
dominated by single-bit switching events; Hamming(7,4) is the smallest
perfect SEC code (single error correcting), has trivial combinational
implementation, and adds 75 % overhead — an acceptable tax on a
bitstream that is already probabilistic by design. BCH/LDPC would beat
it on throughput but require an iterative decoder the FPGA does not
need.

### 2.5 Pluggable transports, simulated loopback

:class:`TransportBackend` names JTAG / UART / PYNQ DMA / simulated
sources; only the simulated one reads data in this module. For the others
``connect`` returns ``False`` and a session does not start: a hardware source
needs a class of the deployment, which gets port, speed, memory region and time
limit from :class:`TransportConfig`. In the simulated source every bit is one with
a probability that varies by layer and time, 0.3 in the first layer and 0.1 more
in each further one, give or take 0.1; it lets the
scope stack run entirely offline for CI. A hardware backend feeds the same
:class:`LiveAnalyzer` and :class:`TriggerEngine` classes — there are no
"sim-only" code branches in the analysis layer.

### 2.6 Server daemon as a Go child process

The HIL WebSocket server is written in Go
(`accel/go/services/hil_debugger/main.go` and `access.go`) because Go's
goroutine model handles many concurrent WebSocket clients at lower
per-connection overhead than asyncio. The Go server binds the loopback address
(`127.0.0.1:8081`) by default, checks the HTTP `Host` header against loopback
on loopback binds to stop DNS rebinding, admits only non-browser clients,
loopback `http`/`https` origins, or explicitly listed origins on `/ws`, caps
incoming client frames at 1024 bytes, bounds plain HTTP requests with a
5-second header timeout, 15-second read and write timeouts and a 60-second idle
timeout (an upgraded WebSocket is not subject to them), and refuses any
non-loopback `HIL_HOST` unless
`HIL_TOKEN` is set (enforced via constant-time `Authorization: Bearer <token>`
on `/ws`, `/metrics`, and `/history`). On a non-loopback bind, `Host` checking
does not apply and `/health` answers unauthenticated requests without a token
(returning status, events per second, buffer usage, and active client count).
The server speaks cleartext HTTP and WebSocket only: use a non-loopback bind
exclusively on a trusted network, or keep the loopback default behind a TLS
reverse proxy or an SSH tunnel (for example, `ssh -L 8081:127.0.0.1:8081`).
The daemon publishes each ring position after storing its event. Each
`/history` response copies up to 100 retained events in insertion order
from a single snapshot, even when the ring wraps during a request.

The hub reserves a queue before sending the WebSocket handshake. Events
broadcast while the handshake finishes can reach the new subscriber.
Only completed upgrades count towards the active client total. Delivery is
best effort. The hub and each client have separate queues of 256 messages.
A full queue drops incoming messages, so a stalled client cannot hold up
other subscribers. Use the event sequence numbers to detect gaps. The server
disconnects a client that does not accept a message within 15 seconds.

The Python :class:`HILServerDaemon` is a supervisor: `go build -o hil_debugger .`
on demand with only the toolchain, cache and proxy variables listed in
`HIL_BUILD_ENV_ALLOWLIST` (:func:`build_hil_build_env`), spawn with a minimal child
environment built by :func:`build_hil_server_env` so ambient secrets are never
passed to the server binary, probe `/health` on the configured bind host
(:func:`resolve_ready_probe_host`), SIGTERM + SIGKILL fallback on stop.
An installed binary without the Go package beside it is started as it is.
The daemon does not start a second server on a port that already has one, and
it reads what its server prints for as long as the server runs; the last lines
are shown when the server ends early.
Separating the Python lifecycle manager from the Go streaming daemon keeps each
side idiomatic.

*Correction, 29 December 2026.* In releases up to 4.3.0 `start()` tried to build
an installed binary and gave `False`, raised `FileNotFoundError` on a host
without Go, and reported a server ready when the port belonged to another one.

---

## 3. Position in the pipeline

```text
 ┌─────────────┐       ┌───────────────┐        ┌──────────────────┐
 │  SC network │──────▶│   sc_scope    │──────▶ │  LiveAnalyzer    │
 │ (hardware)  │       │ (transport +  │        │   + triggers     │
 └─────────────┘       │  trigger eng) │        └──────────────────┘
      │                └───────────────┘                │
      │                        │                         │
      ▼                        ▼                         ▼
 ┌─────────────┐       ┌───────────────┐        ┌──────────────────┐
 │ SpikeTracer │──────▶│ ExecutionTrace│──────▶ │ find_divergence  │
 │  (offline)  │       │  (T×N arrays) │        │ causal_chain     │
 └─────────────┘       └───────────────┘        │ spike_diff       │
      │                                         └──────────────────┘
      │
      ▼
 ┌─────────────┐       ┌───────────────┐
 │  ScDoctor   │──────▶│ Hamming(7,4)  │
 │ (adaptive)  │       │     ECC       │
 └─────────────┘       └───────────────┘
      │
      ▼ (Go side)
 ┌──────────────────────────────────────────────────────────────┐
 │   HILServerDaemon  →  WebSocket  →  GUI / CI / remote viewer │
 └──────────────────────────────────────────────────────────────┘
```

- **Upstream inputs.** `SpikeTracer` follows a
  :class:`sc_neurocore.network.Network` (see `network.md`) as an observer.
  The network makes the run itself with its Python backend, so a traced run
  is the run that `Network.run` makes: it continues earlier runs, fills the
  monitors, and lets plasticity and other observers work. `sc_scope` reads packed-u32 bitstreams
  from a transport backend (simulated here; an FPGA link needs a
  deployment-specific backend).
- **Downstream consumers.** `LiveAnalyzer` emits per-layer stats
  consumed by `ScopeRenderer` (text CLI) or the Go WebSocket fan-out.
  `ScDoctor` outputs a new bitstream length that the SC pipeline's
  length-scheduler reads on its next cycle.

---

## 4. Features

- Execution-trace recorder with per-population slicing
  (:class:`ExecutionTrace.population_spikes`).
- Divergence detection with voltage-diff reporting
  (:class:`DivergencePoint`).
- Causal chains along the connections, up to a fixed backward depth
  (:func:`causal_chain` returning :class:`CausalEvent` records).
- Full spike-diff summary (total mismatches, per-neuron mismatches,
  first-divergence record).
- Four transport types: ``SIMULATED`` (deterministic for CI) reads data;
  ``UART``, ``JTAG`` and ``PYNQ_DMA`` need a class of the deployment and do
  not connect without one.
- Timestamped samples with density, popcount, Shannon effective bits.
- Fixed-length analysis windows (64 samples by default) with mean + std
  density, mean effective bits, sample rate.
- Five trigger types: ``DENSITY_ABOVE``, ``DENSITY_BELOW`` and
  ``SPIKE_DETECTED`` look at one sample, ``SCC_ABOVE`` compares it with the
  newest sample of ``other_layer_id``, and ``ERROR_BUDGET_VIOLATION`` with the
  error budget of its layer.
- Per-layer error budget with pass-rate metric.
- Adaptive bitstream length with hysteresis + Hamming(7,4) ECC.
- Go WebSocket daemon with `/health` readiness probe.
- Live CLI text renderer (:class:`ScopeRenderer`).

---

## 5. Usage

### 5.1 Offline: find first divergence

```python
from sc_neurocore.debug.tracer import SpikeTracer
from sc_neurocore.debug.analyzer import find_divergence, spike_diff
from sc_neurocore.network import Network, PoissonInput, Population


def build(tau):
    population = Population("LapicqueNeuron", 3, params={"dt": 1.0, "tau": tau})
    return Network(population, PoissonInput(n=3, rate_hz=800.0, weight=2.0, seed=7))


tracer_a = SpikeTracer(build(tau=5.0))
tracer_b = SpikeTracer(build(tau=6.0))
trace_a = tracer_a.run(duration=0.1, dt=0.001, seed=42)
trace_b = tracer_b.run(duration=0.1, dt=0.001, seed=42)

dp = find_divergence(trace_a, trace_b)
if dp is None:
    print("traces identical")
else:
    print(f"first divergence at t={dp.timestep} n={dp.neuron_id}")
    print(f"voltage_diff={dp.voltage_diff:.4f}")

summary = spike_diff(trace_a, trace_b)
print(f"mismatch_rate={summary['mismatch_rate']:.4e}")
print(f"per_neuron worst: neuron {summary['per_neuron_mismatches'].argmax()}")
```

It prints:

```text
first divergence at t=3 n=0
voltage_diff=0.9732
mismatch_rate=2.8000e-01
per_neuron worst: neuron 0
```

### 5.2 Live: scope session with triggers

```python
from sc_neurocore.debug.sc_scope import (
    LiveAnalyzer,
    ScopeSession,
    TransportBackend,
    TransportConfig,
    TransportType,
    TriggerCondition,
    TriggerType,
)

transport = TransportBackend(TransportConfig(transport_type=TransportType.SIMULATED))
scope = ScopeSession(transport=transport, analyzer=LiveAnalyzer(num_layers=4, window_size=512))
scope.triggers.add_trigger(
    TriggerCondition(TriggerType.DENSITY_ABOVE, threshold=0.62, layer_id=2)
)
scope.start()
for _ in range(250):
    scope.capture_sweep(num_layers=4, num_words=32)
print(scope.analyzer.all_stats())
print(f"{scope.triggers.event_count} triggered events")
scope.stop()
```

### 5.3 Adaptive doctor in a live loop

```python
from sc_neurocore.debug.sc_doctor import ScDoctor

doctor = ScDoctor(initial_length=512, target_precision=0.95)
measured = [(0.02, 0b1011), (0.4, 0b0110), (0.9, 0b0001)]  # correlation, four data bits
for correlation, data in measured:
    doctor.adapt(correlation)
    print(doctor.current_bitstream_length, doctor.error_correction_enabled)
    if doctor.error_correction_enabled:
        encoded_word = doctor.encode_ecc(data)
```

### 5.4 HIL daemon

```python
from sc_neurocore.debug.hil_debugger import HILDebugger

dbg = HILDebugger(port=8081)
ok = dbg.start()
# now GUI connects to ws://localhost:8081
dbg.stop()
```

By default the Go daemon binds `127.0.0.1:8081`, so a local GUI on
`ws://localhost:8081` works without extra configuration. Access control is
configured through explicit constructor options on :class:`HILServerDaemon` or
the environment variables read by :func:`build_hil_server_env` and the Go
binary:

- `HIL_HOST` (default `127.0.0.1`): bind address. Non-loopback binds (for
  example `0.0.0.0` or `::`) are refused at startup unless `HIL_TOKEN` is set.
  Because the daemon speaks plain HTTP and WebSocket without TLS, both the
  bearer token and telemetry cross the wire unencrypted on a non-loopback bind;
  use a remote bind only on a trusted network, or keep the `127.0.0.1` loopback
  default and place a TLS reverse proxy or SSH tunnel (such as
  `ssh -L 8081:127.0.0.1:8081`) in front.
- `HIL_PORT` (default `8081`): TCP listen port.
- `HIL_TOKEN` (default unset): shared secret required as
  `Authorization: Bearer <token>` on `/ws`, `/metrics`, and `/history` when
  set. Because the browser WebSocket API cannot send an `Authorization` header,
  browser viewers cannot connect directly when `HIL_TOKEN` is set (use loopback
  without `HIL_TOKEN`, a non-browser client that sends the header, or a TLS
  reverse proxy that injects it). `/health` requires no token; `Host` header
  checking applies only on loopback binds, so on a non-loopback bind `/health`
  answers any caller with status, events per second, buffer usage, and active
  client count.
- `HIL_ALLOWED_ORIGINS` (default unset): comma-separated browser `Origin`
  values admitted in addition to loopback `http`/`https` origins and requests
  without an `Origin` header (useful for local/reverse-proxied browser viewers
  when `HIL_TOKEN` is unset or injected by a proxy).

---

## 6. API reference

### 6.1 Offline tracer + analyser

| Symbol                       | Purpose                                                              |
| ---------------------------- | -------------------------------------------------------------------- |
| :class:`ExecutionTrace`      | $(T\times N)$ spikes/voltages/currents + population metadata         |
| :class:`SpikeTracer`         | follows a network and records a trace over `(duration, dt)`          |
| :class:`DivergencePoint`     | $(t, n, s^A, s^B, V^A, V^B, |V^A - V^B|)$                            |
| :class:`CausalEvent`         | $(t, n, I, V, \text{spiked})$                                        |
| :func:`find_divergence`      | first $(t^{\star}, n^{\star})$ where $S^A \neq S^B$                  |
| :func:`spike_diff`           | full summary dict                                                    |
| :func:`causal_chain`         | spikes that reached a neuron within $D$ steps                        |

### 6.2 ScDoctor

| Symbol                              | Purpose                                                        |
| ----------------------------------- | -------------------------------------------------------------- |
| :class:`ScDoctor`                   | adaptive length + ECC controller                               |
| :meth:`ScDoctor.adapt`              | hysteresis control law on measured SCC                         |
| :meth:`ScDoctor.encode_ecc`         | Hamming(7,4) encode of 4-bit word                              |
| :meth:`ScDoctor.decode_ecc`         | single-error-correcting decode                                 |

### 6.3 sc_scope transports + samples

| Symbol                        | Purpose                                                          |
| ----------------------------- | ---------------------------------------------------------------- |
| :class:`TransportType`        | `JTAG`, `UART`, `PYNQ_DMA`, `SIMULATED`                          |
| :class:`TransportConfig`      | port / baud / DMA base / length / timeout                        |
| :class:`TransportBackend`     | `connect`, `disconnect`, `read_bitstream`                        |
| :class:`BitstreamSample`      | `timestamp_ns`, `layer_id`, `neuron_id`, `words`, `density`, `effective_bits` |
| :class:`AnalysisWindow`       | ring-buffer stats over recent samples                            |
| :class:`LiveAnalyzer`         | multi-layer ingest + per-layer stats                             |
| :class:`LayerErrorBudget`     | per-layer tolerance tracker with pass rate                       |
| :func:`compute_scc`           | reference SCC numerator                                          |

### 6.4 sc_scope triggers

| Symbol                       | Purpose                                                           |
| ---------------------------- | ----------------------------------------------------------------- |
| :class:`TriggerType`         | `DENSITY_ABOVE`, `DENSITY_BELOW`, `SPIKE_DETECTED`, `SCC_ABOVE`, `ERROR_BUDGET_VIOLATION` |
| :class:`TriggerCondition`    | `(type, threshold, layer_id, enabled, other_layer_id)`            |
| :class:`TriggerEvent`        | `(type, timestamp_ns, layer_id, measured_value, threshold, sample)` |
| :class:`TriggerEngine`       | `add_trigger`, `evaluate`                                         |
| :class:`ScopeSession`        | glues transport + analyser + triggers together                    |
| :class:`ScopeRenderer`       | text-mode CLI renderer                                            |

### 6.5 HIL daemon

| Symbol                          | Purpose                                                               |
| ------------------------------- | --------------------------------------------------------------------- |
| :func:`build_hil_server_env`    | pure builder for the minimal child environment (`HIL_*` only)         |
| :func:`build_hil_build_env`     | allowlisted environment for the `go build` step (toolchain, proxies)  |
| :func:`resolve_ready_probe_host`| resolves the `/health` probe address from configured host or env      |
| :class:`HILServerDaemon`        | low-level Go process supervisor                                       |
| :class:`HILDebugger`            | thin convenience wrapper (start / stop / is_running)                  |

The wire format is `vision2030.telemetry.HILFrame` — see `proto.md`
for the exact protobuf schema.

---

## 7. Verified benchmarks

All figures produced by `benchmarks/bench_debug.py` (committed). Measured
on Ubuntu 24.04 / CPython 3.12.3 / Intel i5-11600K @ 3.90 GHz,
single-thread, 2026-04-20. Raw JSON at
`benchmarks/results/bench_debug.json`.

| Operation                                  | Throughput        | Latency     |
| ------------------------------------------ | ----------------- | ----------- |
| `find_divergence` (T=1000, N=32)           | 382 ops/s         | 2.61 ms     |
| `spike_diff` (T=1000, N=32)                | 379 ops/s         | 2.64 ms     |
| `causal_chain` (depth=10)                  | 33 030 ops/s      | 30.28 µs    |
| `ScDoctor.adapt` (Rust dispatch)           | 3.62 M ops/s      | 276.3 ns    |
| `ScDoctor.encode_ecc` (Rust dispatch)      | 5.52 M ops/s      | 181.1 ns    |
| `ScDoctor.decode_ecc` (Rust dispatch)      | 5.22 M ops/s      | 191.4 ns    |
| `LiveAnalyzer.layer_stats`                 | 41 473 ops/s      | 24.11 µs    |
| `compute_scc` (256 u32 words, Rust)        | 690 046 ops/s     | 1.45 µs     |
| `TriggerEngine.evaluate` (2 conditions)    | 55 991 ops/s      | 17.86 µs    |
| `LayerErrorBudget.check`                   | 4.95 M ops/s      | 202.0 ns    |

**Interpretation.**

- Offline trace walking takes most of the time at 1000-step traces: 2.6 ms per
  full divergence scan. The time grows with the number of steps.
- `ScDoctor.adapt`, `encode_ecc`, `decode_ecc` and `compute_scc` call the Rust
  extension when it can be imported and compute in Python otherwise. The record
  holds the times with the extension only, so it gives no ratio of the two.
- `compute_scc` calls `stochastic_doctor_core.py_scc_packed`, the binding of the
  Rust `scc_packed` kernel. The Mojo kernel
  `scc_numerator` ([`mojo_accel.md`](mojo_accel.md) §1.3) stays unwired for this
  code path because its subprocess startup dominates per-call cost; it
  remains the option of choice for bulk offline analyses.
- Trigger evaluation takes 18 µs for two conditions and grows with their number;
  the engine also checks `layer_id` and `enabled` per sample.

Figures above are `time.perf_counter` deltas from
`benchmarks/bench_debug.py`.

---

## 8. Citations

1. Alaghi A., Hayes J.P. (2013). *Exploiting correlation in stochastic
   circuit design*. ICCD-2013, 39–46. (SCC definition §1.4.)
2. Hamming R.W. (1950). *Error detecting and error correcting codes*.
   Bell System Technical Journal 29(2):147–160. (Hamming(7,4) §1.6.)
3. Cover T.M., Thomas J.A. (2006). *Elements of Information Theory*,
   2nd ed. Wiley. (Shannon entropy §1.3.)
4. Alaghi A., Qian W., Hayes J.P. (2018). *The promise and challenge
   of stochastic computing*. IEEE TCAD 37(8):1515–1531. (Adaptive
   length control §1.5.)
5. Esposito R., Sbrolli M. et al. (2018). *On-line debugging of neural
   network accelerators with self-referencing trace infrastructure*.
   IEEE Embedded Systems Letters. (Trace-based HW debugging.)
6. Šotek M. (2026). *SC-NeuroCore: live bitstream oscilloscope and
   adaptive ECC controller*. Internal report, ANULUM.

---

## 9. Known limitations

- **Offline divergence scan is O(TN).** The current
  :func:`find_divergence` short-circuits on the first mismatch but walks
  the arrays in Python loops. For very large traces (T > $10^{5}$, N >
  $10^{3}$) the call takes a hundred milliseconds and more.
- **A causal chain knows no amounts.** It says which spikes reached the
  neuron and not how much each of them moved its membrane. The connections are
  those at the end of the run, so a weight that learned its way to or from
  zero counts as it ended.
- **Mojo SCC not called.** The live scope does not use the Mojo kernel
  `scc_numerator`, because each call would start a subprocess through pixi.
- **Hamming(7,4) is not burst-tolerant.** A double-bit error inside one
  7-bit codeword is silently miscorrected; the code detects neither.
  For UART links with higher burst rates, consider interleaving the
  encoded blocks before transmission.
- **HIL daemon single-port, single-process.** One
  :class:`HILServerDaemon` binds one TCP port. Multi-FPGA setups need
  multiple daemons on distinct ports; there is no built-in multiplexer.
- **Offline tracer is synchronous.** It steps the network serially on
  the main thread; no GIL release and no GPU tracing. For GPU-resident
  networks, record from :class:`sc_neurocore.arcane_zenith.ArcaneZenithCognitiveCore`
  which has its own event-hooked trace path.
- **No encrypted transport.** The WebSocket feed is plaintext; fine for
  localhost + loopback, not for remote dashboards over untrusted
  networks. TLS wrap the port with a reverse proxy if needed.
- **Trigger engine is O(conditions × samples).** Each incoming sample
  re-evaluates every enabled trigger linearly. With the typical ~10
  conditions used in practice, throughput stays in the 100 k/s range;
  beyond ~100 conditions, group triggers by `layer_id` in a dict and
  dispatch per layer instead of scanning the full list.
- **Python-side tracer copies state.** `SpikeTracer.run` allocates
  `(T × N)` `int8`/`float64` arrays up-front. On a 32 GB host this is
  fine up to $T \cdot N \approx 4 \cdot 10^{9}$ float64 entries but
  needs a chunking strategy for longer recordings. No streaming-to-disk
  writer ships in the current module.
- **Rust coverage complete.** :func:`compute_scc`,
  :meth:`ScDoctor.adapt`, :meth:`ScDoctor.encode_ecc`, and
  :meth:`ScDoctor.decode_ecc` all now dispatch to the
  `stochastic_doctor_core` PyO3 extension with pure-Python fallback.
- **Rust coverage gap on trace walking.** `find_divergence`,
  `spike_diff`, and `causal_chain` are Python with NumPy and have no
  counterpart in Rust.

---

## Reference

- Sources:
  - `src/sc_neurocore/debug/tracer.py` (165 lines)
  - `src/sc_neurocore/debug/analyzer.py` (177 lines)
  - `src/sc_neurocore/debug/sc_doctor.py` (181 lines)
  - `src/sc_neurocore/debug/sc_scope.py` (901 lines)
  - `src/sc_neurocore/debug/hil_server.py` (496 lines)
  - `src/sc_neurocore/debug/hil_debugger.py` (34 lines)
  - `src/sc_neurocore/debug/hil_client.py` (559 lines)
- Go daemon: `src/sc_neurocore/accel/go/services/hil_debugger/`
  (`main.go` + `access.go` + `main_test.go` + `access_test.go`).
- Tests: `tests/test_debug/*.py` (3 420 lines across 43 files).
- Benchmark: `benchmarks/bench_debug.py`.
- Wire protocol: [Protobuf Schemas](proto.md).

::: sc_neurocore.debug.tracer
    options:
      show_root_heading: true

::: sc_neurocore.debug.analyzer
    options:
      show_root_heading: true

::: sc_neurocore.debug.sc_doctor
    options:
      show_root_heading: true

::: sc_neurocore.debug.sc_scope
    options:
      show_root_heading: true

::: sc_neurocore.debug.hil_server
    options:
      show_root_heading: true

::: sc_neurocore.debug.hil_debugger
    options:
      show_root_heading: true
