# NIR Bridge API

::: sc_neurocore.nir_bridge
    options:
      show_root_heading: true
      members_order: source

## FPGA Network Compiler

::: sc_neurocore.nir_bridge.fpga_compiler
    options:
      show_root_heading: true
      members:
        - compile_network_to_fpga
        - NetworkCompilationResult
        - FoldedResourceMetrics

`compile_network_to_fpga()` remains the stable public composition boundary.
Its implementation delegates to responsibility-specific modules for connection
validation, neuron RTL, weight ROMs, SC-NIR hierarchy boundaries, and the
direct, address-event, and folded interconnects. Result classes retain their
historical `sc_neurocore.nir_bridge.fpga_compiler` serialisation path.

A population defined by a template with `spike_value` emits graded spikes.
Its connections add `(value · weight) >>> fraction`, the value its neuron emits
on a spike and zero otherwise, so a value of 1.0 is the binary case and a
source threshold compares the value. The direct interconnect reads each
instance's registered `spike_value_out` (delayed through `_val_d<k>`
registers); the folded interconnect commits each graded source's value to a
`val_bus` with `spike_bus` (delayed through `val_bus_hist_<k>`), so both
produce the same raster. The address-event interconnect carries addresses
only: a network with a graded source is not auto-selected for it and stays
direct, with a warning. `tests/test_graded_spike_network.py` checks the direct
current word for word against that arithmetic and the folded raster against
the direct one. Graded values and analogue voltages are signed words on both
buses: the folded interconnect reads each from its packed bus as a signed word
before the product and the source-threshold comparison, so a negative value
times a negative weight excites, as on the direct path
(`tests/test_folded_signed_bus_words.py`).

Populations of one neuron type share one neuron module (one processing element
when folded). Their templates must therefore define the same neuron — the same
equations, threshold, reset, method, initial values, detection, spike value and
seed; a second definition under the same type name is refused before any RTL is
emitted, by `compile_network_to_fpga()` and by the folded builder. Give each
definition its own type name. The random stream may differ: each instance
receives its own `P_RNG_STREAM` (`tests/test_shared_type_templates.py`), the
template's `random_stream` plus the neuron's index in the network, whichever
interconnect is chosen. A network whose last neuron would need a stream of 2^32
or more is refused (`tests/test_network_random_streams.py`).

`compile_network_to_fpga(..., random_precision="exact")` lowers `randn()` in
every neuron module and folded processing element with the exact 60-bit unit
of `sc_neurocore.compiler.exact_normal` (0.5 LSB + 2^(fraction-45)); the
default `"standard"` keeps the standard unit. Each neuron draws from its own
stream in either mode; `tests/test_network_random_precision.py` checks every
state word of the direct and the folded co-simulation against the exact
reference at Q3.29.

### Trace STDP

::: sc_neurocore.nir_bridge.stdp
    options:
      show_root_heading: true
      members:
        - STDPRule
        - QuantisedSTDP
        - stdp_tick

A `ConnectionSpec(..., plasticity=STDPRule(...))` learns on its synapses (the
non-zero initial weights) with the rule of `Projection.update_plasticity`, in
the network format: after each tick the pre and post traces decay by
`round(exp(-1/tau)·2^f)` and take the tick's spikes, a pre spike subtracts
`(A-·post) >>> f`, a post spike adds `(A+·pre) >>> f`, and the weight is clipped
to `[w_min, w_max]`; the next tick uses the new weights. The direct interconnect
keeps one register per trace and synapse and its currents read the next
values; the folded one updates the same registers in its commit cycle from the
tick's spikes. `stdp_tick` is that integer arithmetic: the tests compare every
weight of both interconnects with it each tick (Icarus) and the integer rule
with `Projection.update_plasticity` within rounding. The source must be a
binary spiking population, and a plastic connection may carry no delay and no
NIR threshold; anything else is refused. The address-event interconnect keeps
no weight state, so a plastic network stays direct, with a warning. Weights
and traces are registers, one per synapse and neuron: suited to the small and
medium plastic layers the folded sequencer serves, not to a weight memory of
millions of synapses.

Malformed direct `NeuronGraph` inputs fail before SC-NIR conversion or HDL
emission: the compiler rejects empty networks, non-matrix weights, inconsistent
source/destination widths, invalid bias or threshold vectors, and invalid
connection delays with stable `ValueError` contracts.

A `ConnectionSpec` holds its delay as `int`, or as a tuple with one `int` for
each source column. NumPy numbers, arrays and floats without a fraction are
converted; a delay of 1.7 steps is refused, because no register chain has that
length. A weight, bias, threshold, neuron parameter or `dt` that is infinite or
not a number is refused with the name of the connection or parameter that holds
it, and so is an array of complex numbers or texts. A finite value outside the Q-format is clamped and reported in
`result.warnings`.

## Hardware Neuron Graph

::: sc_neurocore.nir_bridge.neuron_graph
    options:
      show_root_heading: true
      members:
        - NeuronSpec
        - ConnectionSpec
        - HierarchyInstanceSpec
        - NeuronGraph
        - from_scnetwork

`from_scnetwork()` is the boundary between the executable parser graph and FPGA
lowering. The historical module remains a compatibility facade: graph records
and the converter retain their established qualified names and pickle paths,
while focused modules own contracts, node classification, nested hierarchy,
dense operators, the signals between populations, connection traversal, metadata,
and conversion orchestration.

Every node between two populations is computed into the connections of the circuit:
weights in a row are multiplied, edges into one node are added up, and scales, delays,
thresholds and biases on the way are kept, with nested instances and feedback edges
included. A connection that a graph makes over two paths with the same delay and
threshold becomes one, also when one of them closes a loop, which delays it by one step.
A graph that no circuit of populations and weighted connections computes raises
`NirRefusal` with the name of the node: the
[FPGA guide](../guides/nir_fpga_compilation.md#43-nodes-between-populations) lists the
cases. Malformed flatten dimensions, non-finite dense parameters, unsupported nested
boundaries and hierarchy cycles are refused as well.
The resulting `NeuronGraph` is consumed directly by
`compile_network_to_fpga()` and SC-NIR conversion.

Convolutions and poolings become dense matrices of outputs times inputs, and
every population that reads a weight node gets a connection with weights of its
own. The nodes in between make matrices and vectors as well: two weights in a row
become their product, and every scale, threshold and delay has one value for each
value that passes. Each of the three kinds is added up and compared with a limit
before it is made, and a network above it is refused with `NirRefusal`. Without
`max_synapses` the limit is half of the memory of the host for all of them together. `SCNetwork.to_hardware()`,
`sc-neurocore compile-nir` and the Studio pass
`fpga_compiler.MAX_SYNTHESISABLE_SYNAPSES`, the 1,048,576 weights that one weight
ROM may hold.

## Parser

::: sc_neurocore.nir_bridge.parser
    options:
      show_root_heading: true
      members:
        - from_nir
        - SCNetwork
        - SCSubgraphNode
        - SCMultiPortSubgraphNode

::: sc_neurocore.nir_bridge.interchange_notes
    options:
      show_root_heading: true
      members:
        - InterchangeNote
        - export_notes
        - read_nir_file_version

::: sc_neurocore.nir_bridge.file_admission
    options:
      show_root_heading: true
      members:
        - read_nir_graph
        - admit_nir_file

::: sc_neurocore.nir_bridge.file_indexes
    options:
      show_root_heading: true
      members:
        - FileIndexes

::: sc_neurocore.nir_bridge.file_newer_indexes
    options:
      show_root_heading: true
      members:
        - NewerIndexes

::: sc_neurocore.nir_bridge.refusals
    options:
      show_root_heading: true
      members:
        - NirRefusal

### Which Files Are Read

NIR files are HDF5 files. `admit_nir_file()` looks at the structure of a file
before `nir.read()` builds its values. Everything in SC-NeuroCore that opens a
NIR file calls it: `from_nir()`, `read_nir_file_version()`, the commands
`compile-nir`, `deploy`, `map-nir`, `scnir export` and `serve`, and the Studio.
Call `read_nir_graph()` in place of `nir.read()` to get the checked graph
itself. A file is read if

- every member of the graph is stored in the file itself, under one name:
  external and soft links, external storage, virtual datasets, second names of a
  member and names that are paths are refused. A dataset that lies in other files is
  recognised by its header, and HDF5 does not open it;
- the trees by which the oldest layout of HDF5 finds names and stored blocks go
  down by one level with every step, and no name is reached in two ways;
- the chain of free parts in every heap of names has an end and stays within the heap;
- the file holds every text in the length that the reference to it states, also
  the text that fills the gaps of a dataset, and the parts of every collection
  that holds them follow one another to its end. The fill value of a dataset of texts
  has to stand with the dataset: HDF5 can also keep it in a table for the whole file,
  which `nir.write()` does not do and which is not read here;
- the path of every member, which holds the names of all graphs around it, has at
  most 4,096 bytes;
- every value is stored: HDF5 reads zeros where a file only states a value.
  Every stored block fills its chunk. Numbers may have the filters gzip, shuffle
  and Fletcher-32, texts gzip alone. `nir.write()` uses gzip unless it is told
  otherwise; a file that it wrote with `compression="lzf"` or `"szip"` has to be
  written again;
- its values are numbers and texts, and take less memory than half of what the
  host has, or than `max_bytes` where the caller states less.

`admit_nir_file()` refuses a file with `NirRefusal`, a `ValueError` whose text states
the reason. For a file that h5py cannot open, such as one that is not HDF5, it passes
on the `OSError` of h5py; `from_nir()` raises a `ValueError` then.

The newer layouts protect their trees and heaps with checksums, which whoever
changes a file can count again. The check therefore compares the sizes in their
headers with the ones that HDF5 writes, and the depth of a tree with the number of
its records.

HDF5 itself opens the file and finds its members and blocks. Damage in any
other part of the structure can therefore still end the process that opens the
file, and the check cannot prevent that. Open a file that you do not trust in a
process of its own, as the Studio does for every upload.

### Recurrent Edge Handling

Graphs with cycles (feedback connections) are automatically handled by
inserting unit-delay nodes on back edges. The delay node buffers the previous
timestep's value, breaking algebraic loops while preserving temporal dynamics.
See `_UnitDelayNode`. Before the first step every neuron is silent and every
voltage stands at its start value, so the delay node begins with what its
source gives then: the bias of a recurrent `Affine` counts from the first step,
in whatever order the file lists the nodes and also when a part of the loop is
a nested graph. A loop without a neuron starts from zero. The added node takes
a name that the graph does not use, and `to_nir()` writes the edges of the
source again, so no name of your own nodes is reserved. A graph may be of any
length. Complete `nodes` and `edges` before the first use of a network: its order
is found once, and a later change has no place in it.

### Running a Network

`network.step(inputs)` and `network.run(inputs, steps)` take the values by the
name of the input node. An input that is left out is zero; a name that is no
input of the network raises `NirRefusal`. A population takes one value for each
of its neurons, or a single value for all of them, and names itself when it gets
any other number. A population of one neuron takes the width of its first input.

### Multi-Port Subgraphs

Nested NIR graphs with multiple inputs/outputs use `SCMultiPortSubgraphNode`,
which exposes `forward_multi(inputs_dict) → outputs_dict` for named I/O ports.

### Import Boundary Validation

`from_nir()` accepts a `nir.NIRGraph`, string path, or `Path`. File reads are
wrapped as `ValueError` on malformed or unreadable NIR payloads; a file that must
not be read raises `NirRefusal`. Parsed graphs
must expose mapping-like nodes and sequence-like edges, all node names and edge
endpoints must be non-empty strings, and every edge endpoint must reference an
existing node before the graph is lowered.

The numbers of each node are read as well, in nested graphs too. A
`NirRefusal`, which is a `ValueError`, names the node and the parameter when a
value is no real number, when a time constant is zero or negative, or when a
delay is negative, infinite or too long to count in steps of `dt`. An infinite
weight, bias, scale, resistance, leak or reset value is refused as well, because
it is no number any more once it meets a zero. Two parameters may be infinite: a
neuron with such a threshold integrates and never fires, and one with such a
time constant keeps its value.

The import, the lowering and the circuit compiler raise `NirRefusal`
(`sc_neurocore.nir_bridge.refusals`) for whatever they refuse in a graph or in
their options. Its text is written for the caller and repeats no message of
Python or of NIR. A node type without a model raises `UnsupportedNirNode`, which
is a `NotImplementedError` too. The `ValueError` of an unreadable file is no
`NirRefusal`, because it names the path.

### Interchange Notes

NIR describes a graph and its parameters but not everything an executable
network needs. `from_nir()` records each point where the import was not exact
in `network.interchange_notes`, a list of `InterchangeNote(kind, subject,
detail)`:

| Kind | Recorded when |
| --- | --- |
| `assumed` | dt/reset where the graph states neither itself, in the execution extension or in Studio's metadata; a recurrent edge realised with a one-timestep delay |
| `approximated` | a delay that is not a whole number of timesteps; an `Input` or `Output` with more than one port (only the first is used); a multi-port subgraph used as one node |
| `not-carried` | live node state on export; pooling input shapes are derived from the graph rather than written as primitive fields |

`reset_mode` accepts `"reset"`, `"subtract"` and `"snntorch-subtract"`; other
values raise `ValueError`. The last convention includes the previous membrane
reset signal in detection and is distinct from ordinary SC subtract after
overshoot. Graph and primitive metadata are copied independently. The versioned
`sc_neurocore.execution` extension carries dt/reset; default import restores it
and conflicting explicit options are refused. A file from Studio without the
extension gives its timestep from `sc_neurocore.studio`. `sc_neurocore.graph_order` retains
node/edge ordering through HDF5 and refuses stale topology declarations. A network read from a `.nir` file keeps the NIR
version the file records in `network.nir_version` (`None` for an in-memory
graph or a file that stores no version). `sc-neurocore compile-nir` prints the
notes, and the Studio's `/api/nir/compile` returns them as
`interchange_notes` together with `nir_version` and with `dt`, the timestep of
the circuit: the one that the file states, or else one time unit.

Exporting cannot carry everything either:
`sc_neurocore.nir_bridge.interchange_notes.export_notes(network)` lists what
`to_nir()` does not write: dynamic node state and standalone pooling input
shape fields. It does write execution settings and original metadata; pooling
shapes are reconstructed from graph boundaries. A node type the bridge cannot realise is still refused
rather than noted.

### snnTorch inference

The lazy public `from_snntorch(model, sample, dt=...)` and
`to_snntorch(network, scnir=None)` functions import their framework dependencies
only when called. Use the separate `interop-snntorch` or `interop-sinabs`
profiles documented in the [integration guide](../guides/nir_integration.md).
The installed snnTorch lane is CPU float64 and uses real Linear, Leaky and
Synaptic cells. It preserves supported clocks, reset conventions, gains and
thresholds, starts fresh state and refuses unsupported topologies or dynamics.

SC-NIR bitstream length, encoding, Q-format, random-source and correlation
contracts are explicitly refused rather than dropped into floating inference.
Attached stream declarations in metadata receive the same refusal. Exporting
ordinary SC subtract reset as snnTorch subtract is refused because their spike
decisions differ after overshoot. Hardware lowering supports reset to v_reset
and refuses subtract variants. Native Sinabs/exponential solver equivalence
is outside the legacy export/file profile.

### Other Interchange Formats

NeuroML and SONATA are supported for import only (see the adapters); the
library has no NeuroML or SONATA exporter. NIR and the qualified snnTorch
inference path are separate export surfaces.

### High-Level Hardware Path

`SCNNetwork` is the public alias for the parsed NIR `SCNetwork`. It supports
`SCNNetwork.from_nir(...)` for import and `network.to_hardware(...)` for
lowering through the same `from_scnetwork()` and `compile_network_to_fpga()`
pipeline used by the lower-level compiler API.

## Node Map

::: sc_neurocore.nir_bridge.node_map
    options:
      show_root_heading: true
      members:
        - map_node
        - SCLIFNode
        - SCIFNode
        - SCLINode
        - SCIntegratorNode
        - SCAffineNode
        - SCLinearNode
        - SCScaleNode
        - SCThresholdNode
        - SCFlattenNode
        - SCInputNode
        - SCOutputNode
        - SCDelayNode
        - SCCubaLIFNode
        - SCCubaLINode
        - SCConv1dNode
        - SCConv2dNode
        - SCSumPool2dNode
        - SCAvgPool2dNode
        - NODE_MAP

## Export

::: sc_neurocore.nir_bridge.export
    options:
      show_root_heading: true
      members:
        - to_nir

## Hardware Target Manifests

::: sc_neurocore.nir_bridge.hardware_targets
    options:
      show_root_heading: true
      members:
        - SCMappingConstraints
        - NeuromorphicHardwareProfile
        - HardwareNoiseAnnotation
        - available_hardware_profiles
        - get_hardware_profile
        - build_nir_hardware_manifest
        - build_noise_annotation

`build_nir_hardware_manifest()` records capability manifests for Akida,
Loihi 2, BrainScaleS-3, SpiNNaker2, and DYNAP-SE. These entries are planning
metadata, not live SDK integrations: each profile carries `backend_status:
capability_manifest` and only records NIR node support, SC bitstream ranges,
stream transport, stochastic sources, and noise channels that can be measured
and replayed in simulation.

```python
from sc_neurocore.nir_bridge import build_nir_hardware_manifest, build_noise_annotation

manifest = build_nir_hardware_manifest(("loihi2", "spinnaker2", "akida"))
noise = build_noise_annotation("loihi2", {"spike_drop_rate": 0.001})
```

Noise annotations validate channel names and reject non-finite or negative
measurements before they can influence simulation.

## Loihi 2 / SpiNNaker2 Adapter Packages

::: sc_neurocore.nir_bridge.neuromorphic_adapters
    options:
      show_root_heading: true
      members:
        - NeuromorphicAdapterPackage
        - build_neuromorphic_adapter_package
        - build_neuromorphic_adapter_bundle
        - write_neuromorphic_adapter_bundle

`build_neuromorphic_adapter_package()` turns a parsed NIR graph into a
deterministic handoff package for either `loihi2` or `spinnaker2`. The package
contains:

- `adapter_manifest.json` with lowering status, fallback requirements, selected
  bitstream length, and noise back-annotation hooks;
- `nir_silicon_mapping_report.json`, the full mapping report used to build the
  manifest;
- `README.md` documenting the vendor SDK boundary.

A report takes a `nir.NIRGraph`, a network from `from_nir()`, or a mapping of
node names to nodes, for example `graph.nodes`. The counts of its summary are estimates for planning:

| Field | What it counts |
| --- | --- |
| `estimated_model_neurons` | the neurons of `LIF`, `IF`, `LI`, `CubaLIF`, `CubaLI` and `I` nodes |
| `estimated_neurons` | one lane for each value of an `Input`, an `Output` or a neuron and for each output row of a weight; one for a pooling node, and at least one for a `Flatten` or `Delay` node |
| `estimated_synapses` | the elements of the weights and pooling windows, so a convolution counts its shared filter once |
| `estimated_state_bytes`, `estimated_weight_bytes` | eight bytes for a lane, two for a weight |

A nested network adds all its nodes. A feedback loop counts with the unit delay
that `from_nir()` networks put into it, as one more `Delay` node. A size that is
not a whole number from zero on is refused with the name of the node.

The adapter package is intentionally SDK-free. Loihi 2 execution still requires
Lava/Loihi access, and SpiNNaker2 execution still requires the SpiNNaker2 SDK
and board access. The package is therefore a reproducible planning and handoff
artefact, not a hardware-execution claim.

```python
import nir
import numpy as np

from sc_neurocore.nir_bridge import write_neuromorphic_adapter_bundle

nir_graph = nir.NIRGraph(
    nodes={
        "input": nir.Input(np.array([2])),
        "weights": nir.Linear(np.eye(2)),
        "output": nir.Output(np.array([2])),
    },
    edges=[("input", "weights"), ("weights", "output")],
)

write_neuromorphic_adapter_bundle(
    "build/neuromorphic_targets",
    nir_graph,
    targets=("loihi2", "spinnaker2"),
)
```
