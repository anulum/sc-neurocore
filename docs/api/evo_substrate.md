<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Evolutionary substrate and runner contracts
-->

# Evolutionary Substrate

Open-ended evolution of stochastic-computing neural networks: self-replicating
organisms whose **genomes** encode topology, neuron kinetics, and plasticity
parameters, mutate and recombine under safety invariants, speciate by
genomic distance, migrate between islands, and deploy onto FPGA tiles. The
fitness function accepts either a pure-software proxy or the closed-loop
wet-lab MEA hook exposed by
:func:`sc_neurocore.bioware.bioware.mea_fitness_hook`.

```python
from sc_neurocore.evo_substrate.evo_substrate import (
    Genome, NeuronGene, TopologyGene, PlasticityGene,
    MutationEngine, CrossoverEngine, FitnessEvaluator,
    ReplicationEngine, OrganismEmitter, SafetyBounds,
    TileDeploymentTracker, HallOfFame, IslandModel,
    NoveltyArchive, FormalSafetyGuard, ParetoFront,
    CPPNGenome, ComplexityTracker, BloatPenalizer,
    ExtinctionDetector, LineageTracker, AgeRegulator,
    TournamentSelector, EvoStatisticsTracker,
    HWFitnessCollector, CoevolutionArena,
    assign_species, population_diversity, genomic_distance,
    dominates, shared_fitness, compute_bloat, genome_complexity,
    genome_diff,
)
```

---

## 1. Mathematical formalism

### 1.1 Genome as a fixed-length vector

A :class:`Genome` serialises to a vector
$\mathbf{g} \in \mathbb{R}^{19}$ via

$$
\mathbf{g}
  = \bigl[\;\mathbf{t}\;\|\;\mathbf{n}\;\|\;\mathbf{p}\;\bigr],
$$

where $\mathbf{t} \in \mathbb{R}^{5}$ is the
:class:`TopologyGene` block
$(N_{\text{neurons}},\, N_{\text{layers}},\, c,\, r_{\text{rec}},\, L_{\text{bits}})$,
$\mathbf{n} \in \mathbb{R}^{8}$ is the
:class:`NeuronGene` block
$(\tau_{\text{fast}},\, \tau_{\text{work}},\, \tau_{\text{deep}},\,
\theta,\, \gamma,\, \delta_{\text{conf}},\, \kappa,\, w_{\text{inh}})$,
and $\mathbf{p} \in \mathbb{R}^{6}$ is the
:class:`PlasticityGene` block
$(\eta_{\text{STDP}},\, \tau_{+},\, \tau_{-},\, U_{\text{STP}},\,
\eta_{\text{hom}},\, s_{\text{meta}})$.

The :meth:`Genome.compute_id` fingerprint is the first 12 hex digits of
SHA-256 over the raw bytes of $\mathbf{g}$, giving a collision-safe
content-addressable id. Round-trip is exact via
:meth:`Genome.from_vector`.

### 1.2 Point mutation (Gaussian, multiplicative)

For each coordinate $i$, with probability $p_{\text{point}}$ (default
0.2),

$$
g_i \leftarrow g_i + \mathcal{N}(0,\, \sigma_{\text{point}}^{2})
                       \cdot \bigl(|g_i| + \varepsilon\bigr),
$$

where $\sigma_{\text{point}} = 0.05$ and $\varepsilon = 10^{-8}$.
The multiplicative coupling keeps the relative step size constant across
parameters with very different magnitudes (e.g. $\tau_{\text{deep}}=10^{4}$
vs $\gamma=0.2$).

### 1.3 Structural / duplication / swap mutations

- **Structural.** $N_{\text{neurons}} \leftarrow N_{\text{neurons}} +
  \delta$ with $\delta \in \{-2, -1, 1, 2\}$, clamped to
  $[N_{\min},\,N_{\max}] = [4,\,1024]$; connectivity $c$ receives
  a small Gaussian kick and is clamped to $[0.01,\,1]$.
- **Duplication.** Layer count increases by 1 (capped at 10),
  neuron count scaled by $1.5$ (capped at $N_{\max}$). This models
  whole-gene duplication — the dominant driver of complexity growth in
  biological evolution.
- **Swap.** $\tau_{\text{fast}}$ and $\tau_{\text{work}}$ are swapped,
  a simple inversion-like operator that probes time-scale re-assignment
  without changing the vector's L2 norm.

Mutation type is drawn via cumulative-probability selection using the
rates in :class:`MutationConfig` (structural 0.05, duplication 0.01,
swap 0.02, else point).

### 1.4 Uniform crossover

Two parents $\mathbf{a},\mathbf{b} \in \mathbb{R}^{19}$ produce a
child $\mathbf{c}$ by coordinate-wise Bernoulli selection:

$$
c_i = \begin{cases}
a_i & \text{if } u_i < 0.5 \\
b_i & \text{otherwise}
\end{cases},
\quad u_i \sim \mathcal{U}(0,1).
$$

This is the standard Syswerda uniform operator (Syswerda, 1989); gene-block
boundaries (topology | neuron | plasticity) are respected because each
block occupies a contiguous slice of the vector.

### 1.5 Genomic distance (Adam-like normalised L1)

$$
d(\mathbf{a},\mathbf{b})
= \frac{1}{D}
  \sum_{i=1}^{D}
  \frac{|a_i - b_i|}{|a_i| + |b_i| + \varepsilon},
\qquad D = 19.
$$

This normalised metric is scale-invariant, which is crucial because
$\tau_{\text{deep}}$ and $\gamma$ differ by five orders of magnitude.
$d=0$ means clones; $d$ approaches 1 for maximally different genomes.

### 1.6 NEAT-style speciation

:func:`assign_species` partitions the population greedily:

$$
\text{species}(o) =
\begin{cases}
k, & \min_k d\bigl(\mathbf{g}_o,\, \mathbf{g}_{r_k}\bigr) < \theta_{\text{sp}} \\
k_{\text{new}}, & \text{otherwise}
\end{cases}
$$

where $r_k$ is the representative genome of species $k$ and
$\theta_{\text{sp}}$ is the speciation threshold (default 0.3). The
first organism placed in a species becomes its representative — this
matches Stanley & Miikkulainen's NEAT algorithm (Stanley, 2002).

### 1.7 Composite fitness

:meth:`FitnessResult.compute_composite` combines three terms:

$$
F = w_{\text{acc}} \cdot A
   \;+\; w_{\text{en}} \cdot E
   \;+\; w_{\text{lat}} \cdot L,
$$

with default weights $(0.5,\,0.3,\,0.2)$; `FitnessEvaluator(FitnessType.ENERGY)`
follows $E$ alone, and the other two single objectives likewise. Here $A$ is the metrics-fn
accuracy score and $E$, $L$ are hardware-cost proxies derived from the
topology gene:

$$
E = \max\!\left(0,\; 1 - 0.5 \cdot \tfrac{N_{\text{neurons}}}{1024}
                     - 0.5 \cdot \tfrac{L_{\text{bits}}}{1024}\right),
\qquad
L = \max\!\left(0,\; 1 - \tfrac{N_{\text{layers}}}{10}\right).
$$

### 1.8 Pareto dominance for multi-objective selection

One fitness result dominates another iff it is at least as good on every
objective and strictly better on at least one:

$$
\mathbf{f}_a \succ \mathbf{f}_b
\;\Leftrightarrow\;
\bigl(\forall i:\, f_{a,i} \geq f_{b,i}\bigr)
\wedge
\bigl(\exists j:\, f_{a,j} > f_{b,j}\bigr).
$$

:class:`ParetoFront` maintains the set of non-dominated organisms across
generations, exposed through :func:`dominates`. A genome stands in it once, with
its latest evaluation.

### 1.9 Bloat-aware fitness penalty

Complexity combines the Shannon entropy of the normalised absolute genome
coordinates with a topology term:

$$
C(g) = H\!\left(\frac{|\mathbf{g}|}{\lVert\mathbf{g}\rVert_1}\right)
  +\log_2\!\left(1 + N_{\text{neurons}}N_{\text{layers}}c\right).
$$

:class:`BloatPenalizer` lowers the composite score of a genome whose bloat
$b(g)$, its parameters divided by those of a network with 16 neurons
(:func:`compute_bloat`), lies above a threshold:

$$
F_{\text{penalised}} = F \cdot
  \max\!\left(0.1,\; 1 - \lambda \cdot (b(g) - b_{\max})\right)
\quad\text{for } b(g) > b_{\max},
$$

defaulting to $\lambda = 0.1$ and $b_{\max} = 2$.

### 1.10 Fitness sharing (niche preservation)

:func:`shared_fitness` divides an organism's raw fitness by a niche count,
yielding:

$$
F_{\text{shared}}(o_i) =
  \frac{F(o_i)}
       {\bigl|\{\,j : d(g_i, g_j) < \sigma_{\text{share}}\,\}\bigr|}.
$$

This is fitness sharing after Goldberg & Richardson (1987) with a count of the
neighbours in place of their sum that falls with the distance; it
prevents a single dominant lineage from erasing weaker but diverse niches.

### 1.11 CPPN developmental encoding

Instead of storing weights directly, :class:`CPPNGenome` stores a small
network of CPPN nodes with activations drawn from
$\{\sin,\, \text{Gaussian},\, \text{linear},\, \text{sigmoid},\, \text{step}\}$.
Nodes 0 and 1 hold the two coordinates and node 2 is the output; further nodes are
hidden and work before the nodes that they feed. The connection
weight between post-synaptic neuron at coordinate $\mathbf{x}$ and
pre-synaptic neuron at coordinate $\mathbf{y}$ is obtained by a forward
pass $w = \mathrm{CPPN}(\mathbf{x}, \mathbf{y})$. This matches Stanley's
HyperNEAT formulation (Stanley et al., 2009) and exploits spatial
symmetries — a mutation in one CPPN edge reshapes the entire weight
matrix coherently.

---

## 2. Theory (why this particular design)

### 2.1 Genotype–phenotype map is lossy but hardware-closed

The 19-D genome does **not** encode specific weights — those are
deterministic from ``weight_seed`` — nor specific spike trains. Instead,
the genome encodes *control points* of the phenotype (time constants,
connection probability, plasticity rates) that stay inside the envelope
the hardware FPGA tile can realise. This is deliberate: the evolutionary
search operates in a space where **every point is constructible** on the
target substrate, so crossing a fitness gradient cannot yield an organism
that fails to instantiate.

### 2.2 Why 19 coordinates, not 100s

Open-ended evolution typically gets more powerful with higher-dimensional
genomes, but each added dimension multiplies the search volume. SC-NeuroCore
fixes a small, physically motivated 19-D genome and lets
:class:`CPPNGenome` provide the escape hatch for high-dimensional weight
searches when needed. This follows the same principle as PicBreeder
(Secretan, 2011) — small active genome, large effective phenotype via
developmental indirection.

### 2.3 Which offspring enter the population

The Rust, Julia, Go and Mojo runners check every proposed child after
mutation or crossover. Python's `ReplicationEngine` applies the same
check in industrial mode. The guard counts each proposal once. A
rejected child leaves a vacancy and creates no lineage entry. Changing
a limit does not evict surviving parents.

| Property | Inclusive limits | Defaults |
| --- | --- | --- |
| Neurons | `min_neurons` to `max_neurons` | 4 to 1,024 |
| Layers | 1 to `max_layers` | 1 to 16 |
| Bitstream length | `min_bitstream` to `max_bitstream` | 32 to 4,096 |
| Connectivity | At most `max_connectivity` | 1.0 |
| Offspring of one generation, in industrial mode | At most `max_replications_per_gen` | 64 |

Topology conversion caps large positive counts at the largest signed
32-bit integer before the guard compares them with the configured bounds.
For example, a duplicate with 24 neurons and three layers passes a
three-layer limit. Setting `max_layers` to two rejects the duplicate
even when its neuron count and bitstream length fit.

### 2.4 Extinction and selection

The Python engine first retires organisms past their maximum age. Its
default :class:`ExtinctionDetector` checks the last ten best fitness values,
counted from the last extinction, so the survivors have ten generations to progress.
If their range falls below 10⁻⁶, it samples 90% of the population positions
rounded down, without replacement. A position already retired by age
contributes no second death. The engine ranks the remaining evaluated
organisms by fitness and keeps at least `elitism + 1` when available.

The generation report counts each removal once in `killed`. The graveyard
contains the removed organisms. A child rejected by the safety check
never enters the population. A generation with no survivors has no births.
The hall of fame records earlier performance but does not reseed the
population automatically. Each genome stands in it once, with the best fitness it
had.

The engine selects parents from the survivors present at the start of
reproduction. Newborns first become eligible in the next generation.
With one survivor, direct selection uses mutation. In industrial mode
both tournaments can choose that survivor, so a crossover can record
the same identifier twice.

### 2.5 Island migration

:class:`IslandModel` holds separate populations. The caller supplies the
random generator and decides when to call `migrate`. Each nonempty
source that passes the migration draw sends a copy of its fittest organism
to a randomly chosen different island, and of its first one while none is
evaluated.

---

## 3. Position in the pipeline

```text
+------------------+    +-------------------+    +------------------+
|  ArcaneZenith    |    |    evo_substrate  |    |     bioware      |
|  cognitive core  |<---|  (this module)    |--->|  MEA closed-loop |
+------------------+    +-------------------+    +------------------+
                            ^      |     ^
                            |      |     |
                      seeds |      |     | deploys
                            |      v     |
                      +----------+ +------------+
                      | hdl_gen  | | FPGA tile  |
                      | verilog  | | allocation |
                      +----------+ +------------+
```

- **Upstream inputs.** `ArcaneZenith.step_from_genome` seeds its
  time-constants from :class:`NeuronGene`; `sc_scope` and `sc_doctor`
  (see `debug.md`) observe phenotype behaviour.
- **Outputs.** :class:`OrganismEmitter` converts winning genomes to
  NIR graph or Verilog for `hdl_gen/verilog_generator.py`; resource
  budget checks go through :class:`SafetyBounds` and
  :class:`TileDeploymentTracker`.
- **Closed loop.** Fitness metrics come from either a software proxy
  or :func:`bioware.mea_fitness_hook`; the loop does not leave the
  substrate.

---

## 4. Features

- Content-addressable genomes (SHA-256 ids, 12 hex chars).
- 5 mutation operators (point, structural, duplication, swap, identity).
- Uniform crossover with gene-block alignment.
- Normalised L1 genomic distance (scale-invariant).
- NEAT-style greedy speciation, fitness sharing, novelty archive.
- Tournament + elitist + age-regulated selection
  (:class:`TournamentSelector` + :class:`AgeRegulator`).
- Industrial-mode :class:`ReplicationEngine` with 9 co-operating guards.
- Multi-objective Pareto front (:class:`ParetoFront`,
  :func:`dominates`).
- Bloat penalty, complexity tracking, extinction detector, hall of fame.
- CPPN developmental encoding (:class:`CPPNGenome`) for high-dim weight
  searches.
- Island model (:class:`IslandModel`) with migration.
- Hardware-side gating (:class:`SafetyBounds`, :class:`ResourceBudget`,
  :class:`TileDeploymentTracker`).
- NIR + Verilog emission (:class:`OrganismEmitter`).
- Co-evolution arena (:class:`CoevolutionArena`) for predator/prey or
  critic/actor dynamics.
- :class:`LineageTracker` records births and the mutation or crossover
  that produced each child. The lookup rules are in section 7.1.

---

## 5. Usage — end-to-end generation

```python
from sc_neurocore.evo_substrate.evo_substrate import (
    Genome, ReplicationEngine, MutationEngine, MutationConfig,
)

def metrics_fn(genome):
    # Plug your closed-loop MEA hook, or a software proxy:
    return {"accuracy": 0.5 + 0.01 * genome.topology.num_neurons / 32}

cfg = MutationConfig(
    point_rate=0.2,
    point_sigma=0.05,
    structural_rate=0.05,
    duplication_rate=0.01,
    swap_rate=0.02,
)
engine = ReplicationEngine(
    mutation_engine=MutationEngine(cfg, rng_seed=7),
    max_population=32,
    elitism=1,
    industrial_mode=True,
)

for i in range(16):
    g = Genome()
    g.compute_id()
    engine.seed(g)

engine.evaluate_all(metrics_fn)

for gen in range(20):
    stats = engine.evolve_generation(metrics_fn)
    print(
        f"gen {stats['generation']:>3}  "
        f"pop={stats['population_size']:>2}  "
        f"best={stats['best_fitness']:.3f}  "
        f"diversity={stats['diversity']:.3f}"
    )
```

Sample output from a real run (`industrial_mode=True`, 16-organism
seed, 20 generations, `rng_seed=7`):

```text
gen   1  pop=16  best=0.042  diversity=0.006
gen   5  pop=16  best=0.044  diversity=0.008
gen  10  pop=16  best=0.044  diversity=0.008
gen  20  pop=16  best=0.044  diversity=0.007
```

The example computes accuracy from the neuron count. The evaluator
combines it with the other fitness components. In industrial mode the
engine also penalises bloat and shares fitness between neighbours.
In each generation it tries at most one birth per survivor until it
reaches the population limit. Only accepted offspring count as births.

---

## 6. API reference

### 6.1 Gene blocks

| Class               | Fields (with defaults)                                                                                                                                    |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| :class:`TopologyGene`   | `num_neurons=16`, `num_layers=2`, `connectivity=0.3`, `recurrent_fraction=0.1`, `bitstream_length=256`                                             |
| :class:`NeuronGene`     | `tau_fast=5`, `tau_work=200`, `tau_deep=10000`, `theta=1`, `gamma=0.2`, `delta_conf=0.3`, `kappa=5`, `w_inh=0.3`                                   |
| :class:`PlasticityGene` | `stdp_lr=0.01`, `stdp_tau_plus=20`, `stdp_tau_minus=20`, `stp_u_base=0.5`, `homeostatic_rate=0.001`, `meta_sensitivity=1`                          |

### 6.2 Mutation + crossover

| Symbol                      | Purpose                                                            |
| --------------------------- | ------------------------------------------------------------------ |
| :class:`MutationType`       | enum: `POINT`, `STRUCTURAL`, `DUPLICATION`, `SWAP`, `IDENTITY`     |
| :class:`MutationConfig`     | per-type rates, Gaussian σ, structural intensity bounds            |
| :class:`MutationEngine`     | deterministic under `rng_seed`; `mutate(g)` returns `(child, op)`  |
| :class:`CrossoverEngine`    | uniform crossover, gene-block-aligned                              |
| :func:`genomic_distance`    | scale-invariant L1                                                 |
| :func:`assign_species`      | NEAT-style speciation                                              |
| :func:`population_diversity`| mean pairwise distance                                             |

### 6.3 Fitness + selection

| Symbol                         | Purpose                                                              |
| ------------------------------ | -------------------------------------------------------------------- |
| :class:`FitnessType`           | `ACCURACY`, `ENERGY`, `LATENCY`, `COMPOSITE`                         |
| :class:`FitnessResult`         | `(accuracy, energy_score, latency_score, composite)`                 |
| :class:`FitnessEvaluator`      | scores a genome; `fitness_type` chooses what selection follows       |
| :class:`TournamentSelector`    | $k$-way tournament with optional elitism                             |
| :class:`AgeRegulator`          | ages out organisms past `max_age`                                    |
| :class:`ParetoFront`           | non-dominated front                                                  |
| :func:`dominates`              | Pareto relation $\succ$                                              |
| :func:`shared_fitness`         | fitness divided by the neighbours in a niche                         |

`TournamentSelector.select()` fails closed on empty populations before RNG
sampling, and `select_n()` propagates the same validation boundary for batched
selection.

### 6.4 Population control

| Symbol                          | Purpose                                                             |
| ------------------------------- | ------------------------------------------------------------------- |
| :class:`IslandModel`            | N sub-populations + periodic migration                              |
| :class:`NoveltyArchive`         | sparse archive of behaviourally distinct genomes                    |
| :class:`HallOfFame`             | top-K elites across generations                                     |
| :class:`BloatPenalizer`         | parsimony penalty on composite fitness                              |
| :class:`ComplexityTracker`      | structural complexity over time                                     |
| :class:`ExtinctionDetector`     | mass-extinction trigger on stagnation                               |
| :class:`CoevolutionArena`       | predator/prey or critic/actor co-evolution                          |
| :class:`EvoStatisticsTracker`   | per-generation :class:`GenerationStats` log                         |

### 6.5 Safety + hardware

| Symbol                          | Purpose                                                              |
| ------------------------------- | -------------------------------------------------------------------- |
| :class:`FormalSafetyGuard`      | checks offspring topology and counts rejections                      |
| :class:`SafetyBounds`           | limits on neurons, layers, bitstream length and connectivity         |
| :class:`ResourceBudget`         | limits on neurons, estimated area and a given power                  |
| :class:`TileAllocation`         | which FPGA tile a genome occupies                                    |
| :class:`TileDeploymentTracker`  | live map of tile occupancy; one tile for each organism               |
| :class:`HWFitnessReport`        | post-silicon metrics feedback                                        |
| :class:`HWFitnessCollector`     | aggregates :class:`HWFitnessReport` into a fitness proxy             |

### 6.6 Indirect encoding (CPPN)

| Symbol                  | Purpose                                                               |
| ----------------------- | --------------------------------------------------------------------- |
| :class:`ActivationFunc` | `SIN`, `GAUSS`, `LINEAR`, `SIGMOID`, `STEP`                           |
| :class:`CPPNNode`       | one activation node                                                   |
| :class:`CPPNEdge`       | one weighted edge                                                     |
| :class:`CPPNGenome`     | NEAT-like CPPN; expands to weight matrix via forward pass             |

### 6.7 Lineage + diff

| Symbol                  | Purpose                                                               |
| ----------------------- | --------------------------------------------------------------------- |
| :class:`LineageRecord`  | `(genome_id, parent_id, generation, mutation_type, fitness)`          |
| :class:`LineageTracker` | trace recorded parents via `get_ancestors(genome_id)`     |
| :class:`GenomeDiff`     | neuron/layer/connectivity/time-constant deltas + changed-parameter count |
| :func:`genome_diff`     | structural deltas and vector coordinates changed above $10^{-8}$      |
| :func:`genome_complexity` | coordinate entropy + $\log_2(1 + NLC)$ topology term                 |

### 6.8 Emission

| Symbol                   | Purpose                                                              |
| ------------------------ | -------------------------------------------------------------------- |
| :class:`OrganismEmitter` | genome → NIR graph or Verilog                                        |
| :class:`GenomeSerializer`| JSON / binary round-trip                                             |

---

## 7. Verified diagnostic benchmarks

On 2027-01-01 we timed the NumPy path on an Intel Core i5-11600K
running Linux 7.0.0, CPython 3.14.11 and NumPy 2.6.0.
Both benchmarks used logical CPU 9 with the `powersave` governor
on a shared workstation. The one-minute load average was
17.3 at the start of the Python run.

Each row summarises 30 samples after two warmups. The interquartile range
(IQR) is the difference between the 75th and 25th percentiles, calculated
with inclusive quartiles. The diagnostic rate is the reciprocal of the
median latency.

The `evolve_generation_pop32` key names the population limit. Each
sample starts with 16 individuals and times ten successive generations
in industrial mode. Both random generators start with seed 42. The
engine evaluates the initial population before timing begins.

| Operation                                  |      Median |       IQR | Diagnostic rate |
| ------------------------------------------ | ----------: | --------: | --------------: |
| `MutationEngine.mutate`                    |   116.06 µs |   7.46 µs |     8 616 ops/s |
| `CrossoverEngine.crossover`                |    61.39 µs |   6.89 µs |    16 288 ops/s |
| `genomic_distance` (19 values)             |    19.38 µs |   8.56 µs |    51 612 ops/s |
| `FormalSafetyGuard.check`                  |     1.41 µs |   0.14 µs |   711 588 ops/s |
| `assign_species` ($n=64$, $\theta=0.3$)    | 1 664.99 µs | 342.01 µs |       601 ops/s |
| `evolve_generation` (16 initial, limit 32) |    12.88 ms |   3.65 ms |        78 gen/s |

`benchmarks/bench_evo_substrate.py` records all raw samples, summary
statistics, source-tree SHA-256, runtime versions, affinity, governor,
frequency, and host-load evidence in
`benchmarks/results/bench_evo_substrate.json`. Rerun on reserved isolated
cores before using the numbers in a release or publication.

### 7.1 Reproducing a lineage

Keep the initial genomes, the configuration, the mutation and crossover
seeds and the evaluator with each experiment. Record the software versions
and the chosen distance implementation. Replay with the same inputs and
compare the sequence of generation statistics.

A genome identifier describes its parameter vector. A child can inherit
that vector unchanged. `get_ancestors(genome_id)` starts at the most recent
record for that identifier. It follows each parent to the last matching
record before the birth in a lower generation. A crossover records two
identifiers separated by `x`. The result lists the selected birth and
its ancestors in reverse recording order, with each shared record once.
An unknown identifier returns an empty list.

Repeated occurrences of the same vector in one generation have the same
identifier. These records alone cannot distinguish which identical sibling
reproduced. Store the individual genomes as well as the lineage to recover
their parameter values.

### 7.2 Multi-language kernel comparison

On 2027-01-01 we ran `benchmarks/bench_evo_substrate_multilang.py`
with Rust 1.101.0, Julia 1.11.9, Go 1.27.5, Mojo 1.0.0 and the Python
environment above. The Mojo build used the repository lock and the
`x86-64-v3` target. The initial one-minute load average was
30.3. Each cell gives the median in nanoseconds per call with the
IQR in parentheses. The driver interleaved 30 samples per language
after two warmups. Each sample timed 100 000 calls per kernel.

Each input vector has 19 double-precision values. Crossover takes the
second, fourth and subsequent even positions from the left parent and
the remaining ten from the right. Mutation changes those same nine
positions. To inspect the inputs in Julia, include
`src/sc_neurocore/accel/julia/evo_substrate/evo_substrate_bench.jl`
and call `EvoSubstrateBench.benchmark_inputs()`. It returns the left
and right parents, mask and noise in that order.

| Kernel (ns/call)    |            Rust |         Julia |           Go |          Mojo |          Python |
| ------------------- | --------------: | ------------: | -----------: | ------------: | --------------: |
| `genomic_distance`  |   521.4 (161.4) |    31.9 (6.1) |  55.8 (28.5) |   94.4 (43.6) | 6 760.6 (2 331.0) |
| `crossover_uniform` | 1 014.7 (224.9) | 696.3 (190.5) |  99.2 (34.0) | 342.4 (110.0) | 2 041.2 (848.5) |
| `point_mutation`    |   962.9 (295.0) |   49.4 (12.3) |  95.6 (23.8) | 369.7 (120.2) | 7 381.6 (2 002.7) |

Rust includes the Python call through PyO3. Julia, Go and Mojo report
kernel time from separate processes. The Python column measures the
NumPy reference. Host load and different call costs limit comparisons.
The raw samples, binary hashes and source digest are in
`benchmarks/results/bench_evo_substrate_multilang.json`. Population
diversity is a separate operation outside this comparison.

To repeat both runs, follow the evolutionary substrate commands in
`benchmarks/README.md`. Start without the Rust extension for the first
run, then build the extension and both executables from the same
revision for the five-language run. The checked-in Julia project
specifies the dependencies for the Julia process.

**Fallback order.** Python callers currently dispatch
`genomic_distance` to Rust PyO3 when importable, else fall back to
the NumPy implementation. Both sum terms from the first coordinate
to the last. An earlier NumPy reduction could change the final bits and
the species assignment at the threshold. The native
`py_population_diversity` accepts a C-contiguous, aligned matrix with
one row per genome. Copy a column-major or strided matrix into row-major
storage first. The Python mutation and crossover calls return new arrays.
The C mutation function changes the supplied buffer in place.

### 7.3 Running a complete evolution experiment

The four compiled runners accept the same configuration. Start with
`tests/fixtures/evo_substrate/industrial.json`, which uses seed 7, sixteen
genomes and ten generations. The Rust extension accepts a JSON string and
returns a JSON string. The three commands read the configuration on standard
input and write the result on standard output.

| Backend | Entry point | Implementation |
| --- | --- | --- |
| Rust | `evo_substrate_core.py_evolve_run(config_json)` | `crates/evo_substrate_core/src/runner.rs` |
| Julia | `julia --startup-file=no --project=. evo_runner.jl` | `src/sc_neurocore/accel/julia/evo_substrate/evo_runner.jl` |
| Go | `./evo_substrate_bench --runner` | `src/sc_neurocore/accel/go/evo_substrate/runner.go` |
| Mojo | `pixi run --locked mojo run kernels/evo_runner.mojo` | `src/sc_neurocore/accel/mojo/kernels/evo_runner.mojo` |

Run the Julia and Go commands from the directories containing the listed
sources. Run the Mojo command from `src/sc_neurocore/accel/mojo`. Instantiate
the Julia project and build the Go executable before using those commands.
For a Python caller with the extension installed, this runs the same experiment.

```python
import json
from importlib import import_module
from pathlib import Path

evo_substrate_core = import_module("sc_neurocore.evo_substrate.evo_substrate_core")
config = Path("tests/fixtures/evo_substrate/industrial.json").read_text(encoding="utf-8")
result = json.loads(evo_substrate_core.py_evolve_run(config))
print(result["stats_per_generation"][-1])
```

#### Numeric limits and errors

Keep fitness, population diversity and all genome values finite. Even
finite inputs can overflow a double. For example, two survivors can each
score `1e308`. The sum used to compute their mean then exceeds the range
of a double. Scale the fitness terms or weights down together before
starting the run. If mutation produces a non-finite gene, reduce
`mutation.point_sigma`.

Invalid configuration JSON raises `ValueError` in `py_evolve_run`. If the
calculation produces a non-finite result, the binding raises `RuntimeError`
with the field and generation. For example, `non-finite mean_fitness at
generation 1` identifies the overflowing mean. Julia, Go and Mojo exit
with a nonzero status, send the diagnostic to standard error and leave
standard output empty. An invalid child is reported as a genome error,
even if that gene is absent from the compact output. The runners stop at
the first failed generation, before selection can remove that child or a
later overflow can obscure the cause.

Rust callers of `runner::evolve_run` can inspect the population and
statistics through the first invalid generation. Encoding such a
snapshot returns an error. The Go runner's `EvolveRun` returns an error
and an empty result. A successful report contains numeric statistics that
can be read back without replacing missing values.

The Python `ReplicationEngine.evolve_generation` method also raises
`RuntimeError` before recording non-finite statistics. The generation
counter and population may already have changed. Restart from the last
valid population before retrying a failed generation.

#### Generations and ancestry

The runners evaluate the living population before selection. The hall of
fame and Pareto front retain evaluated entries even if every parent dies.
In industrial mode an organism retires once its age exceeds `max_age`.
A stagnation window of zero compares all generations since the last extinction. A tournament
uses at most the number of available parents.

Each vacancy permits one attempt in a generation. A rejected candidate
increments the safety counters and leaves that position empty. Only
accepted candidates enter the lineage. The `parent_id` of a crossover
contains both identifiers separated by `x`. The generation's mean and best
fitness describe the evaluated survivors. Diversity includes their new
offspring and averages each unordered pair once. A population with fewer
than two members has zero diversity. After complete extinction the
remaining generations still appear in the report.

#### Comparing results

For the example above all four runners produced 80 offspring, including
19 crossovers, and 96 lineage entries including the seeds. Each had a
single Pareto member and a final best fitness of 0.69955078125. The table
counts identifiers that matched Rust in the same position on the measured
Linux host. The diversity differences are rounded to three significant figures.

| Backend | Lineage matches out of 96 | Final population matches out of 16 | Largest absolute difference in generation diversity |
| --- | ---: | ---: | ---: |
| Rust | 96 | 16 | 0 |
| Julia | 96 | 16 | 0 |
| Go | 92 | 15 | 1.73 × 10⁻¹⁸ |
| Mojo | 20 | 0 | 4.95 × 10⁻¹³ |

An identifier depends on the exact bytes of the 19 floating-point coordinates.
Small numerical differences in mutated coordinates can therefore change it.
Keep the implementation and seed with a saved lineage. Within each run
verify every parent against a previous generation. Across implementations
compare generation numbers, parent counts, safety decisions and fitness.
The example allows an absolute difference of 10⁻¹⁰ in diversity. Rust
returns nested gene blocks. Julia, Go and Mojo return a flat selection of
coordinates. Use the full genome when a downstream application needs to
reconstruct the entire vector.

#### Reproducing the checks

With the current Python extension, Julia project, Go and locked Mojo
environment available, run from the repository root.

```bash
cargo test --locked --manifest-path crates/evo_substrate_core/Cargo.toml
(cd src/sc_neurocore/accel/go/evo_substrate && go test ./...)
JULIA_PROJECT=src/sc_neurocore/accel/julia/evo_substrate
julia --startup-file=no --project="$JULIA_PROJECT" -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project="$JULIA_PROJECT" "$JULIA_PROJECT/test_evo_runner.jl"
SC_NEUROCORE_REQUIRE_ENGINE=1 SC_NEUROCORE_REQUIRE_JULIA=1 \
SC_NEUROCORE_REQUIRE_GO=1 SC_NEUROCORE_REQUIRE_MOJO=1 \
python -m pytest tests/test_evo_substrate/test_multilang_parity_*.py \
    tests/test_evo_substrate/test_runner_population.py \
    tests/test_evo_substrate/test_mojo_runner.py \
    tests/test_evo_substrate/test_native_binding_contract.py \
    tests/test_evo_substrate/test_speciation_native_core.py
```

The tests include an oversized tournament, a cohort replaced by younger
offspring, a generation in which every candidate is rejected, a sole
parent, and complete extinction. Cargo measures its test executable and
the Python job separately measures an instrumented shared library. Each
has its own minimum in `tools/rust_coverage.toml`.

---

## 8. Citations

1. Stanley K.O., Miikkulainen R. (2002). *Evolving Neural Networks
   through Augmenting Topologies*. Evolutionary Computation 10(2):99–127.
2. Stanley K.O., D'Ambrosio D.B., Gauci J. (2009). *A Hypercube-Based
   Encoding for Evolving Large-Scale Neural Networks*. Artif. Life
   15(2):185–212. (HyperNEAT / CPPN.)
3. Syswerda G. (1989). *Uniform Crossover in Genetic Algorithms*.
   Proc. 3rd Int. Conf. on Genetic Algorithms, 2–9.
4. Goldberg D.E., Richardson J. (1987). *Genetic Algorithms with Sharing
   for Multimodal Function Optimization*. ICGA-87, 41–49. (Fitness
   sharing.)
5. Deb K., Pratap A., Agarwal S., Meyarivan T. (2002). *A Fast and
   Elitist Multiobjective Genetic Algorithm: NSGA-II*. IEEE TEC
   6(2):182–197. (Pareto dominance.)
6. Whitley D. (1999). *An overview of evolutionary algorithms:
   practical issues and common pitfalls*. Information and Software
   Technology 43(14):817–831. (Island model.)
7. Secretan J. et al. (2011). *Picbreeder: A Case Study in Collaborative
   Evolutionary Exploration of Design Space*. Evolutionary Computation
   19(3):373–403.
8. Raup D.M. (1991). *Extinction: Bad Genes or Bad Luck?* W. W. Norton.
   (Mass-extinction dynamics.)
9. Lehman J., Stanley K.O. (2011). *Abandoning Objectives: Evolution
   Through the Search for Novelty Alone*. Evolutionary Computation
   19(2):189–223. (Novelty archive.)
10. Šotek M. (2026). *SC-NeuroCore: Self-replicating neuromorphic
    substrate*. Internal report, ANULUM.

---

## Reference

- Public compatibility facade:
  `src/sc_neurocore/evo_substrate/evo_substrate.py` (156 LOC).
- Implementation: 14 responsibility modules under
  `src/sc_neurocore/evo_substrate/`; the largest is `replication.py`
  (304 LOC).
- Tests: 54 focused test and support modules under `tests/test_evo_substrate/`;
  the largest is `test_replication_replication_engine.py` (265 LOC).
- Demo: `examples/16_evo_substrate_demo.py`.
- Benchmarks: `benchmarks/bench_evo_substrate.py` and
  `benchmarks/bench_evo_substrate_multilang.py`.

::: sc_neurocore.evo_substrate.evo_substrate
    options:
      show_root_heading: true
