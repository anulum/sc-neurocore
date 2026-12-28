# MPI Distributed Runner

**Module:** `sc_neurocore.network.mpi_runner`
**Source:** `src/sc_neurocore/network/mpi_runner.py`

`MPIRunner` provides distributed execution of a `Network` across MPI ranks.
It deals the populations to the ranks in turn, delivers each projection on the
rank that steps its target, and exchanges spike vectors every timestep via
`Allgatherv`. The orchestrator
that selects this runner lives in [`api/network.md`](network.md) — invoke
with `Network.run(backend="mpi")`.

---

## 1. When to use it

Use the MPI backend when:

- Stepping the neurons dominates the run and several cores or hosts connected
  by MPI are available.
- The workload is **not** a candidate for the Rust backend
  (`Network._can_use_rust` returns `False`), for example because of neuron
  models that the engine does not have, per-synapse delays or a
  `weight_threshold`.

Do **not** use MPI when:

- The Rust backend is applicable — single-process Rust is far cheaper than
  several processes that exchange every spike.
- The network does not fit into one process: every rank builds the whole
  network, steps only its own populations and gets the state of the others at the
  end of the run.
- Spike gating, FIM feedback (`fim_lambda > 0`), an embedded stimulus, a
  `StateMonitor` or plasticity is needed. `Network.run(backend="mpi")` raises
  `NotImplementedError` naming the feature (§12.1).

---

## 2. Quick example

`MPIRunner` is selected by passing `backend="mpi"` to `Network.run`:

```python
# script.py
from sc_neurocore.network import Network, Population, Projection

pop_a = Population("LapicqueNeuron", n=2_000, label="A")
pop_b = Population("LapicqueNeuron", n=2_000, label="B")
proj = Projection(pop_a, pop_b, weight=0.05, probability=0.05, seed=7)

net = Network(pop_a, pop_b, proj, seed=1)
net.run(duration=1.0, dt=0.001, backend="mpi")
```

Run with two ranks:

```bash
pip install mpi4py        # required dependency
mpirun -n 2 python script.py
```

When `mpi4py` is absent, `Network.run(backend="mpi")` raises
`RuntimeError("mpi4py is required for MPI backend: pip install mpi4py")`
without attempting any partitioning. Where `mpi4py` is installed but does not
load, because the host has no MPI library for it, the error says that instead.

---

## 3. Architecture

```text
                       ┌─────────────────────────┐
                       │ Network.run(backend=    │
                       │   "mpi", duration, dt)  │
                       └────────────┬────────────┘
                                    │
                                    ▼
                       ┌─────────────────────────┐
                       │ Network._run_mpi        │
                       │  n_steps = round(d/dt)  │
                       │  MPIRunner(self).run(   │
                       │     n_steps, dt)        │
                       └────────────┬────────────┘
                                    │
   ┌────────────────────────────────┼────────────────────────────────┐
   │  per rank (constructor)                                          │
   │                                                                  │
   │  comm = MPI.COMM_WORLD; rank = ...; size = ...                   │
   │  populations → ranks, in turn                                    │
   │  projections → the rank that steps the target                    │
   └────────────────────────────────┬────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │  per rank, per timestep                                          │
   │                                                                  │
   │  currents = {idx: zeros(n) for idx in local_indices}             │
   │  for proj in the projections of this rank, in network order:     │
   │      currents[target] += proj.propagate(all_spikes[source])      │
   │  local_spikes = _step_local(currents)                            │
   │  all_spikes = _exchange_spikes(local_spikes)   # Allgatherv      │
   │  if rank == 0: monitors.record(all_spikes, t)                    │
   └────────────────────────────────┬────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │  after the last timestep                                         │
   │                                                                  │
   │  every population and every delay → all ranks   # bcast          │
   └─────────────────────────────────────────────────────────────────┘
```

Four responsibilities sit inside the runner:

1. **Partition** — decide which rank owns each population.
2. **Route projections** — the rank that steps the target of a projection
   delivers it. The spikes of the source are there after the per-step
   Allgatherv, whichever rank stepped it.
3. **Exchange spikes** — pack the local population's spikes into a
   contiguous buffer, allgather the buffer sizes, allgather the buffers
   themselves, unpack back into a per-population dict.
4. **Share the state** — after the last step, bring the neurons and the
   currents that are still in a delay to every rank (§7.1).

Monitoring is centralised on rank 0 — only rank 0 calls
`SpikeMonitor.record` and `RateMonitor.record`. A network with a
`StateMonitor` is refused.

---

## 4. Round-robin partitioning

Population `i` of the network belongs to rank `i % size`. With more ranks than
populations the last ranks step nothing and only take part in the exchange.

Properties of this scheme:

- **Deterministic** — every rank computes the same mapping
  independently; no broadcast needed.
- **Order-sensitive** — the order populations were added to the network
  is the partition order. Re-ordering changes the partition.
- **Not load-balanced by neuron count** — a 5-rank job with one
  100k-neuron population and four 1k-neuron populations dumps the bulk
  of the work onto whichever rank gets `i=0`.
- **Not topology-aware** — a projection that crosses ranks pays the
  Allgatherv cost regardless of how heavy the source population is.

For ≤ 8 same-sized populations on ≤ 8 ranks, round-robin is adequate.
Beyond that, document the imbalance in your run script.

---

## 5. Projection routing

The rank that steps the target of a projection delivers it; the other ranks skip
it. It takes the projections in the order in which they were added to the
network, as the Python backend does. The order matters: `0.1 + 0.2 + 0.3` and
`0.2 + 0.3 + 0.1` differ in the last bit, and a threshold can turn that into
another spike.

`Network.run` refuses a projection whose source or target is not a population of the
network, before the first step and on every rank. An `MPIRunner` that is used without
it does not check this: a projection from outside gets no spikes, and one that leads
outside has no effect on the run; rank 0 advances its delay.

There is no batching: the per-step loop walks the list once.

---

## 6. `_exchange_spikes` packing protocol

The spike exchange (`_exchange_spikes`) is the
hot path of the runner — it executes once per timestep on every rank. The
protocol packs heterogeneous spike vectors (one per local population) into
a single `int8` blob, then uses two collectives to deliver every rank's
blob to every other rank.

### 6.1 Per-rank packing

For each local population index `idx` the rank prepends a 2-element
header (`int32 idx`, `int32 n`), then appends the spike bytes:

```text
chunks = []
for idx, spikes in local_spikes.items():
    header = array([idx, n], dtype=int32).view(int8)
    chunks.append(header)
    chunks.append(spikes)
send_buf = concatenate(chunks)        # int8 blob
```

A spike travels as one byte. A `Population` subclass may give its spikes in another
integer type; values that are not whole numbers from -128 to 127 are refused with a
`ValueError`.

The header is reinterpreted as 8 raw bytes via `.view(int8)` so the whole
buffer can be a contiguous `int8` array — `MPI.BYTE` is the on-wire type.
This sidesteps `mpi4py`'s typed-buffer machinery, at the cost of relying
on the byte order of the hosts: all ranks must run on machines of the same
byte order.

### 6.2 Two-stage collective

```text
send_count = int32(send_buf.size)
recv_counts = empty(size, dtype=int32)
comm.Allgather(send_count, recv_counts)        # who is sending how much; -1: this rank failed

total = recv_counts.sum()
recv_buf = empty(total, dtype=int8)
displacements = cumsum(recv_counts) - recv_counts
comm.Allgatherv(send_buf, [recv_buf, recv_counts, displacements, MPI.BYTE])
```

`Allgather` distributes the sizes; `Allgatherv` distributes the variable-
length payloads. After the second collective, every rank has every other
rank's full packed blob.

A rank whose step or monitor raised an error does not leave the run on its own,
because the others would wait for it in the next exchange for ever. It sends the
size -1 there. Then every rank leaves: the failing one raises its error, the
others a `RuntimeError` that names it (§12.5).

### 6.3 Unpacking

```text
all_spikes = {}
pos = 0
while pos < total:
    header = recv_buf[pos : pos + 8].view(int32)
    pop_idx = int(header[0])
    n = int(header[1])
    pos += 8
    all_spikes[pop_idx] = recv_buf[pos : pos + n].copy()
    pos += n
```

The `.copy()` gives each population an array of its own instead of a view of
the receive buffer, which is a new one in every step.

### 6.4 Per-step bandwidth

For `R` ranks each owning `P / R` populations of mean size `N̄`:

- Per-rank send: `(P/R) × (8 + N̄)` bytes
- Per-rank receive: `P × (8 + N̄)` bytes
- Per-step total network volume: `R × P × (8 + N̄)` bytes (each rank
  sends to every other rank via Allgatherv)

For `P = 16`, `N̄ = 5 000`, `R = 4`: 4 × 16 × 5008 ≈ 320 KB / step. At
1 ms timestep this is 320 MB / s aggregate — well under typical InfiniBand
bandwidth (≥ 10 GB/s) but worth noting on slower interconnects.

---

## 7. Run loop (`run`)

`MPIRunner.run(n_steps, dt=0.001)` is the per-rank simulation loop
(pseudocode):

```python
np.random.set_state(network.rank_draws or first_state(network.seed, rank))
all_spikes = {i: zeros(pop.n) for i, pop in enumerate(populations)}

for t in range(n_steps):
    # 1. The input of this rank's populations, in the order of the network
    currents = {idx: zeros(pop[idx].n) for idx in local_indices}
    for proj in projections_of_this_rank:
        currents[proj.target_idx] += proj.propagate(all_spikes[proj.source_idx])

    # 2. Step local populations
    local_spikes = _step_local(currents)

    # 3. Allgatherv local_spikes → all_spikes (every rank sees everything)
    all_spikes = _exchange_spikes(local_spikes)

    # 4. Rank 0 only: feed monitors
    if rank == 0:
        for mon in network.spike_monitors:
            idx = pop_id_to_idx[id(mon.population)]
            if idx is not None:
                mon.record(all_spikes[idx], t)
        for mon in network.rate_monitors:
            ...

_share_state()   # every rank gets every population and every delay
```

Key invariants:

- **Spike causality** — projections see the spikes of the *previous* step's
  exchange, as in the Python backend: the spikes of step `t-1` drive the
  currents of step `t`.
- **Random draws** — a model that draws from the process-wide NumPy generator
  gets a repeatable stream of its own on each rank, spawned from the seed of the
  network with `SeedSequence`. A later run of the network goes on with the
  stream, and the state the caller's generator had is put back after each run.
  The connectivity is built before the run and is the same on every rank.
- **Monitor centralisation** — only rank 0 records, so monitor data is
  available only on rank 0. A rank that needs them has to get them from there.

### 7.1 The state after a run

After the last step the rank that stepped a population sends its neurons and
voltages to all others, and the rank that delivered a projection sends what is
still in its delay. Every rank then holds the network as if it had stepped all of
it: `population.voltages` can be read anywhere, and the network can go on with
`backend="python"`. The states are put into the neurons each rank already has.

What travels is the state of the standard copy protocol, serialised by `mpi4py`.
A function, a class or a module is the same on every rank and stays where it is,
as do the compiled expressions of an equation neuron. A model whose neurons hold
something that cannot leave a process (a lock, an open file, a generator inside a
function) or refer to another neuron of the population is refused before the first
step with `StateCannotTravel`, a `NotImplementedError`. On one rank nothing has to
travel, and such a model runs.

---

## 8. `HAS_MPI` and graceful absence

The module performs the `mpi4py` import at top-level inside a `try`:

```python
try:
    from mpi4py import MPI
    HAS_MPI = True
except Exception:
    MPI = None
    HAS_MPI = False
```

Not only `ImportError` is caught: a wheel of `mpi4py` loads the MPI library of
the host and raises `RuntimeError` where there is none.

This means:

- `from sc_neurocore.network.mpi_runner import MPIRunner` always
  succeeds, regardless of `mpi4py` availability.
- `_require_mpi()` (called from `MPIRunner.__init__`) raises
  `RuntimeError` if `HAS_MPI is False`. The message says whether `mpi4py` or
  the MPI library is missing, and `__cause__` holds the error of the import.
- The downstream `Network.run(backend="mpi")` path therefore fails fast
  at runner construction, not lazily during the first collective call.

This keeps imports cheap for users who never enable the MPI backend.

---

## 9. Pipeline wiring

| Surface | How it's wired | Verifier |
|---------|---------------|----------|
| `Network.run(backend="mpi")` | `Network._run_mpi` refuses what the runner cannot carry, then runs `MPIRunner(self).run(n_steps, dt, …)` | `tests/test_mpi_runner_real.py` |
| `MPIRunner.__init__` | `_require_mpi`, partition, projection routing, per-rank Rust runner | `tests/test_mpi_runner_real.py` |
| `_exchange_spikes` | header pack + `Allgather` + `Allgatherv` + unpack | `tests/test_mpi_runner_real.py` |
| `_share_state` | `PopulationTransfer` per population, delay state per projection, `bcast` | `tests/test_mpi_runner_real.py`, `tests/test_population_transfer.py` |
| Monitor recording | rank 0 only, after each step | `tests/test_mpi_runner_real.py` |

The runner continues an earlier run of the same network: `start_step` and
`carried_spikes` carry the elapsed steps and the last spikes.

---

## 10. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_mpi_runner_real.py tests/test_mpi_runner.py -v
```

`tests/test_mpi_runner_real.py` starts `tests/_mpi_helpers/network_ranks.py`
under `mpirun` on one, two and three ranks. Every rank builds the same network,
runs it with the MPI and with the Python backend and writes what it then holds.
The test compares the two: noisy populations joined by projections with every
kind of delay, equation neurons, a population that the engine steps. It checks that
projections that enter or leave the network are refused, that every rank holds the
whole network afterwards, that a network goes on after the run, and that an error on
one rank ends the run on all. It skips where `mpirun` or `mpi4py` is missing; the
hosted CI installs Open MPI and runs it.

`tests/test_mpi_runner.py` checks the refusals of §12.1 and a host without
`mpi4py`. `tests/test_population_transfer.py` moves populations of the catalogue
models from one copy to another and checks that both go on alike.

Not covered: the loss of a rank and the speed of a real interconnect.

---

## 11. Performance — not measured

There are no measured numbers for this backend. The volume per step in §6.4 is a
model, not a measurement. To measure, run the protocol of
[`api/network.md`](network.md) §11 with `backend="mpi"` on one, two and four ranks
and record the wall time per step, the bytes per step and the ratio of the slowest
rank to the fastest.

---

## 12. Known limits

### 12.1 Refused features

`Network.run(backend="mpi")` raises `NotImplementedError` before the first step when
the network uses `spike_gating=True`, `fim_lambda > 0`, an embedded stimulus, a
`StateMonitor` or plasticity. Use `backend="python"` for these. If only some ranks
use one, a `StateMonitor` on rank 0 for example, the others raise the `RuntimeError`
of §12.5.

### 12.2 Per-rank Rust stepping

`MPIRunner` creates a `NetworkRunner` for its own rank when the Rust engine is
importable, exposes `step_population(pop_index, currents)`, supports every local
model and would build exactly the local populations from their model names: a
population with constructor parameters, derived seeds or moved state keeps the
rank on the Python path. `_step_local` hands the current vector to Rust, checks
the shapes of the returned spikes and voltages and writes the voltages back into
the `Population`.

### 12.3 The round-robin partition is not load-balanced

See §4. Affects performance, not correctness.

### 12.4 Draws depend on the number of ranks

A model that draws from the process-wide NumPy generator gets other numbers on
another number of ranks, and others than under the Python backend. A model that is
given a `seed` has a generator per neuron and gives the same run everywhere. Some
models with a `seed` parameter have no default for it; without one no two runs of
them are alike on any backend.

### 12.5 After an error the ranks are at different steps

An error in a step or in a monitor ends the run on all ranks: `rank 1 stopped this
run; the error is reported there`. So does a `SystemExit` there. The populations that
a rank steps stay where they were, and the ones it does not step are in the state from
before the run. If a rank does not take the state of the others after the last step,
some populations are already in their last state. Build the network anew before the
next run.

A rank that is killed from outside is no such error; what then happens is decided by
the MPI launcher, which usually ends the whole job. The ranks do not compare their
networks: other populations, projections or durations on one rank than on the others
can still leave ranks waiting.

---

## 13. References

- Message Passing Interface Forum. *MPI: A Message-Passing Interface
  Standard, Version 4.0* (2021). [mpi-forum.org/docs/](https://www.mpi-forum.org/docs/)
- Dalcín L., Paz R., Storti M. "MPI for Python." *Journal of Parallel and
  Distributed Computing* 65:1108-1115 (2005). The mpi4py origin paper.
- Plesser H. E. *et al.* "Efficient parallel simulation of large-scale
  neuronal networks on clusters of multiprocessor computers."
  *Euro-Par 2007 Lecture Notes in Computer Science* 4641:672-681. The
  inspiration for "every rank knows every spike" via collectives.

Internal:

- Network orchestrator: [`api/network.md`](network.md)
- Population / Projection: [`api/network.md`](network.md)

---

## 14. Auto-rendered API

::: sc_neurocore.network.mpi_runner
    options:
      show_root_heading: true
      show_source: true
      members:
        - MPIRunner
        - HAS_MPI

::: sc_neurocore.network.population_transfer
    options:
      show_root_heading: true
      show_source: true
      members:
        - PopulationTransfer
        - StateCannotTravel
        - StateCodec
