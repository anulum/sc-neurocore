# Hardware-Aware SNN NAS

`nas` searches the widths of the layers, the lengths of their bitstreams, their neuron models and their delays for
networks that no other one beats in both accuracy and energy. It is the evolutionary search NSGA-II (K. Deb et al.,
IEEE Transactions on Evolutionary Computation 6, 182–197, 2002) with a budget of LUTs and multipliers. The accuracy
comes from a function of yours, LUTs, multipliers and energy from the [energy model](energy.md).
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

`sc_neurocore.nas.sc_nas_engine` searches layer widths, neuron models, bitstream lengths and decorrelators under
limits of LUTs, flip-flops, DSP blocks, block RAM and power. It selects as the search above does, over accuracy, LUTs
and power, and returns only networks that keep every limit and the least accuracy of `NASObjective`. When nothing
keeps them the front is empty. The same seed gives the same front, with and without the Rust engine.

Accuracy and resources come from formulas whose factors are assumptions, not from a simulation or a synthesis: the
accuracy falls with the variance of the bitstreams and knows no task. Use the front to choose what to train and to
synthesise, not as a result. A `SurrogateSCOptimizer` can estimate the accuracy and choose lengths and decorrelators
instead. Give it `decorrelators=("LFSR", "Sobol", "Halton")` and `modes=("SC", "Hybrid")`, because a layer of this
search knows no other ones.

`NASVerilogEmitter` writes the layers of a network as a SystemVerilog package of parameters. A design of yours reads
them, for example as `sc_nas_network::L0_NEURONS`. It is no circuit: a network of this search has no inputs and no
weights. Train it, then use the [HDL generator](hdl_gen.md) or `sc-neurocore deploy`.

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
