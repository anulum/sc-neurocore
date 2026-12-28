<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 36: Run a Network on Several Processes

The network engine of [Tutorial 31](31_network_simulation_engine.md) can share its populations among several
processes, on one computer or on many. The processes talk through MPI, the message passing interface that computing
clusters use.

It helps when the network has several large populations and stepping their neurons takes most of the time. What it
cannot do is listed in section 3; read that first when your network has inputs or synapses that learn.

## 1. The program

Save this as `ring.py`. Four groups of neurons inhibit one another in a ring. They fire without an input, because
their resting potential lies above the threshold:

```python
from sc_neurocore.network import HAS_MPI, Network, Population, Projection, SpikeMonitor

groups = [
    Population(
        "StochasticLIFNeuron", n=50, label=f"group {i}",
        params={"v_rest": 1.1 + 0.1 * i, "v_threshold": 1.0, "noise_std": 0.02, "seed": i},
    )
    for i in range(4)
]
ring = [
    Projection(groups[i], groups[(i + 1) % 4], weight=-0.3, probability=0.2, seed=i) for i in range(4)
]
monitors = [SpikeMonitor(group) for group in groups]
network = Network(*groups, *ring, *monitors)

network.run(duration=0.5, dt=0.001, backend="mpi" if HAS_MPI else "python")
if any(monitor.count for monitor in monitors):
    print("spikes of the groups:", [monitor.count for monitor in monitors])
```

```text
spikes of the groups: [52, 694, 77, 895]
```

`HAS_MPI` is true when the package `mpi4py` is installed and finds an MPI library. Then the program runs on as many
processes as you start:

```bash
sudo apt install openmpi-bin libopenmpi-dev   # Debian and Ubuntu; other systems have a package of Open MPI or MPICH
pip install "sc-neurocore[mpi]"
mpirun -np 2 python ring.py
```

Any number of processes gives the same four numbers. Every process runs the whole program, but only the first one,
rank 0, receives the spikes. That is why the last lines ask whether there are any.

## 2. Who does what

Whole populations are given out in turn, in the order in which the network holds them. With two processes rank 0 has
the groups 0 and 2, and rank 1 has the groups 1 and 3. In each step a process

1. adds up the currents of its populations from the spikes of the step before,
2. steps the neurons of its populations,
3. sends their spikes to all others and receives theirs.

This has consequences:

- **One population is never divided.** More processes than populations are of no use; those without a population
  only wait. Split a large population into several and connect them, if you want to spread it.
- **The slowest process sets the pace.** Give the populations an order in which the large ones go to different
  processes.
- **A message has one byte for each neuron**, whether it fires or not.
- **Memory is not shared out.** Every process builds the whole network with all its connections.
- **Each neuron draws its own noise.** A model that draws from the global generator of NumPy gives other numbers with
  another number of processes.
- **The Rust engine needs no switch.** A process steps its populations with it when all of them are models of the
  engine with their default parameters and in their first state; in Python otherwise, as here.

The repository has no record of the speed with several processes. Measure it with your own network: run it with one
process, then with two and four, and compare.

## 3. What it cannot do

`run(backend="mpi")` refuses a network with

- input objects (`PoissonInput`, `StepCurrent`, `TimedArray`),
- projections that learn (`plasticity="stdp"`),
- a `StateMonitor`, or observers of single steps,
- `spike_gating` or `fim_lambda`,
- on several processes, a model whose neurons hold something that cannot leave a process, such as an open file.

It names the reason:

```python
from sc_neurocore.network import PoissonInput

drive = PoissonInput(n=50, rate_hz=100.0, weight=1.0)
drive.target = groups[0]
try:
    Network(groups[0], drive).run(duration=0.01, dt=0.001, backend="mpi")
except NotImplementedError as reason:
    print(reason)
```

```text
embedded stimuli are not supported by the MPI backend; use backend='python' or provide rank-local currents externally
```

`SpikeMonitor` and `RateMonitor` work and are filled on rank 0. After the run every process holds the state of all
populations, so the network can go on, with this backend or with another one. An error in one process ends the run in
all of them.

## 4. On a cluster

A script for the scheduler Slurm that runs the program on four processes:

```bash
#!/bin/bash
#SBATCH --job-name=ring
#SBATCH --ntasks=4
#SBATCH --time=00:10:00

source venv/bin/activate
srun python ring.py
```

`mpi4py` must be built for the MPI of the cluster. Ask its documentation which modules to load.

## Further reading

- [Network](../api/network.md) lists the parameters, and [MPI runner](../api/mpi_runner.md) the steps of a run.
- [Tutorial 05: Rust Engine Performance](05_rust_engine_performance.md) is the other way to more speed.
- The [documentation of mpi4py](https://mpi4py.readthedocs.io/) says how to install it for other systems.
