# MPI Distributed Runner

**Module:** `sc_neurocore.network.mpi_runner`
**Source:** `src/sc_neurocore/network/mpi_runner.py`

`MPIRunner` provides distributed execution of a `Network` across MPI ranks.
It partitions populations round-robin, identifies cross-rank projections,
and exchanges spike vectors every timestep via `Allgatherv`. The orchestrator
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
  network and steps only its own populations.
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
without attempting any partitioning. Where `mpi4py` is installed but the host
has no MPI library for it, the error says that instead.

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
   │  _partition_populations()         # round-robin pop → rank       │
   │  _identify_cross_rank_projections()  # local vs cross-rank       │
   └────────────────────────────────┬────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │  per rank, per timestep                                          │
   │                                                                  │
   │  pop_to_currents = {idx: zeros(n) for idx in local_indices}      │
   │  for proj in local_projs:                                        │
   │      pop_to_currents[proj.target_idx] += proj.propagate(spikes)  │
   │  for src_idx, proj in cross_rank_projs:                          │
   │      pop_to_currents[proj.target_idx] += proj.propagate(spikes)  │
   │  local_spikes = _step_local(pop_to_currents, all_spikes)         │
   │  all_spikes = _exchange_spikes(local_spikes)   # Allgatherv      │
   │  if rank == 0: monitors.record(all_spikes, t)                    │
   └─────────────────────────────────────────────────────────────────┘
```

Three responsibilities sit inside the runner:

1. **Partition** — decide which rank owns each population.
2. **Route projections** — every projection is either *local* (source and
   target on the same rank, no MPI traffic) or *cross-rank* (the rank
   needs the source's spikes to compute the target's input current; the
   spikes arrive via the per-step Allgatherv).
3. **Exchange spikes** — pack the local population's spikes into a
   contiguous buffer, allgather the buffer sizes, allgather the buffers
   themselves, unpack back into a per-population dict.

Monitoring is centralised on rank 0 — only rank 0 calls
`SpikeMonitor.record` and `RateMonitor.record`. A network with a
`StateMonitor` is refused.

---

## 4. Round-robin partitioning

`MPIRunner._partition_populations` walks the
network's population list and assigns each population to rank
`i % size`:

```python
for i in range(len(self._populations)):
    owner = i % self.size
    self._rank_of[i] = owner
    if owner == self.rank:
        self._local_indices.append(i)
```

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

`_identify_cross_rank_projections` walks every
`Projection` and tags it as **local** (source and target on the same
rank, no MPI needed) or **cross-rank** (source spikes must arrive via
the global allgather):

```python
src_rank = self._rank_of.get(src_idx, -1)
tgt_rank = self._rank_of.get(tgt_idx, -1)
if src_rank != tgt_rank:
    self._cross_rank_projs.append((src_idx, proj))
else:
    if tgt_rank == self.rank:
        self._local_projs.append(proj)
```

Two consequences:

- A cross-rank projection is processed by the rank that **owns the
  target** (it computes `proj.propagate(src_spikes)` into its local
  current accumulator).
- A local projection is processed only by the rank that owns both
  endpoints — other ranks skip it entirely.

Both `_local_projs` and `_cross_rank_projs` are stored as plain lists; the
per-step inner loop walks each list once. There is no batching.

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
for idx in local_indices:
    spikes = local_spikes.get(idx, zeros(pop[idx].n, dtype=int8))
    header = array([idx, n], dtype=int32).view(int8)
    chunks.append(header)
    chunks.append(spikes)
send_buf = concatenate(chunks)        # int8 blob
```

The header is reinterpreted as 8 raw bytes via `.view(int8)` so the whole
buffer can be a contiguous `int8` array — `MPI.BYTE` is the on-wire type.
This sidesteps `mpi4py`'s typed-buffer machinery, at the cost of relying
on the byte order of the hosts: all ranks must run on machines of the same
byte order.

### 6.2 Two-stage collective

```text
send_count = int32(send_buf.size)
recv_counts = empty(size, dtype=int32)
comm.Allgather(send_count, recv_counts)        # who is sending how much

total = recv_counts.sum()
recv_buf = empty(total, dtype=int8)
displacements = cumsum(recv_counts) - recv_counts
comm.Allgatherv(send_buf, [recv_buf, recv_counts, displacements, MPI.BYTE])
```

`Allgather` distributes the sizes; `Allgatherv` distributes the variable-
length payloads. After the second collective, every rank has every other
rank's full packed blob.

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

The `.copy()` decouples the returned arrays from the receive buffer (which
is reused next timestep). Skipping the copy would be faster but requires
the caller to consume `all_spikes` before the next `_exchange_spikes`
call — currently no caller takes that contract.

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
np.random.seed(network.seed + rank)         # deterministic per-rank RNG
all_spikes = {i: zeros(pop.n) for i, pop in enumerate(populations)}

for t in range(n_steps):
    # 1. Reset local current accumulators
    pop_to_currents = {idx: zeros(pop[idx].n) for idx in local_indices}

    # 2. Local projections (no MPI)
    for proj in local_projs:
        pop_to_currents[proj.target_idx] += proj.propagate(
            all_spikes[src_idx_of_proj]
        )

    # 3. Cross-rank projections (target rank does the work using
    #    spikes from previous step's Allgather)
    for src_idx, proj in cross_rank_projs:
        if proj.target_idx in pop_to_currents:
            pop_to_currents[proj.target_idx] += proj.propagate(
                all_spikes[src_idx]
            )

    # 4. Step local populations
    local_spikes = _step_local(pop_to_currents, all_spikes)

    # 5. Allgatherv local_spikes → all_spikes (every rank sees everything)
    all_spikes = _exchange_spikes(local_spikes)

    # 6. Rank 0 only: feed monitors
    if rank == 0:
        for mon in network.spike_monitors:
            idx = pop_id_to_idx[id(mon.population)]
            if idx is not None:
                mon.record(all_spikes[idx], t)
        for mon in network.rate_monitors:
            ...
```

Key invariants:

- **Spike causality** — cross-rank projections see source spikes from the
  *previous* step's exchange (steps 5/6 happen after current-step
  propagation in step 3). This matches the Python backend's invariant:
  `last_spikes` from step `t-1` drive currents at step `t`.
- **Random draws** — each rank seeds the process-wide NumPy generator with
  `network.seed + rank`, so a model that draws from it gets another,
  repeatable sequence on each rank. The connectivity is built before the run
  and is the same on every rank.
- **Monitor centralisation** — only rank 0 records, so monitor data is
  available only on rank 0. Other ranks must broadcast or write per-rank
  files if their data matters.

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
| `Network.run(backend="mpi")` | `Network._run_mpi` refuses what the runner cannot carry, then runs `MPIRunner(self).run(n_steps, dt, …)` | `tests/test_mpi_runner.py::test_single_rank_matches_python` |
| `MPIRunner.__init__` | `_require_mpi`, partition, projection routing, per-rank Rust runner | `tests/test_mpi_runner_real.py` |
| `_exchange_spikes` | header pack + `Allgather` + `Allgatherv` + unpack | `tests/test_mpi_runner_real.py`, `test_exchange_spikes_mock` |
| Monitor recording | rank 0 only, after each step | `tests/test_mpi_runner_real.py` |

The runner continues an earlier run of the same network: `start_step` and
`carried_spikes` carry the elapsed steps and the last spikes.

---

## 10. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_mpi_runner_real.py tests/test_mpi_runner.py -v
```

`tests/test_mpi_runner_real.py` starts `tests/_mpi_helpers/mpi_runner_worker.py`
under `mpirun` with two ranks and with one. Every rank builds the same network of
two populations and one projection, runs 50 steps and writes what it saw. The test
checks the partition, that the projection crosses the ranks (or is local with one
rank) and that every rank finishes. It skips where `mpirun` or `mpi4py` is
missing; the hosted CI installs Open MPI and runs it.

`tests/test_mpi_runner.py` runs on one process with a stand-in for the
communicator: the refusals of §12.1, the round-robin assignment, the packing and
unpacking of spikes, the same spike count as the Python backend with one rank, and
the per-rank Rust stepping.

Not covered: agreement of the spike trains with the Python backend on more than
one real rank, the loss of a rank and the speed of a real interconnect.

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

`Network._run_mpi` raises `NotImplementedError` before the runner is built when
the network uses `spike_gating=True`, `fim_lambda > 0`, an embedded stimulus, a
`StateMonitor` or plasticity. Use `backend="python"` for these.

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

### 12.4 `run` seeds the process-wide NumPy generator

`run` calls `np.random.seed(network.seed + rank)` and does not restore the
earlier state. Code that draws from NumPy's process-wide generator after the run
continues from the runner's state; give it a generator of its own.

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
