# Hardware-Aware SNN NAS

`nas` searches the widths of the layers, the lengths of their bitstreams, their neuron models and their delays for
networks that no other one beats in both accuracy and energy. It is the evolutionary search NSGA-II (K. Deb et al.,
IEEE Transactions on Evolutionary Computation 6, 182–197, 2002) with a budget of LUTs. The accuracy comes from a
function of yours, LUTs and energy from the [energy model](energy.md).
[Tutorial 51](../tutorials/51_nas.md) goes through a search.

## Search Space

::: sc_neurocore.nas.search_space
    options:
      show_root_heading: true
      members:
        - Architecture
        - SearchSpace

## Search Engine

::: sc_neurocore.nas.search
    options:
      show_root_heading: true
      members:
        - nas
        - NASResult

## Hardware-Aware SC-NAS Engine

`sc_neurocore.nas.sc_nas_engine` provides the evolutionary SC-NAS surface used
for bitstream-length, decorrelator, neuron-family, and FPGA-resource search.
It evaluates candidate resource estimates, extracts a Pareto front, emits
SystemVerilog parameter shells for selected candidates, and can route
tournament selection through the optional Rust extension when that extension is
available at import time.

::: sc_neurocore.nas.sc_nas_engine
    options:
      show_root_heading: true
      members:
        - DecorrelationStrategy
        - NeuronType
        - FPGAResourceBudget
        - NASObjective
        - LayerConfig
        - SCCandidate
        - SCFitnessEvaluator
        - pareto_front
        - EvolutionaryNAS
        - NASReport
        - run_nas
        - NASVerilogEmitter

## Differentiable SC-NAS

`sc_neurocore.nas.darts_sc_nas` provides the DARTS relaxation used to train
bitstream-length choices through Gumbel-Softmax architecture weights. Its public
surface documents candidate variance injection, mixed-operation resource costs,
optimal bitstream extraction, and network-level hardware penalties.

::: sc_neurocore.nas.darts_sc_nas
    options:
      show_root_heading: true
      members:
        - BitstreamCandidate
        - SCMixedOp
        - SCNASNetwork

## Formal Equivalence

When checking a candidate, `check_equivalence` requires the final SymbiYosys
verdict and both exit codes to agree. A conflicting proof or counterexample
returns `status="ERROR"` and `passed=False`. The log includes both codes.

::: sc_neurocore.nas.equiv
    options:
      show_root_heading: true
      members:
        - check_equivalence
        - generate_miter
        - generate_sby
        - EquivResult
