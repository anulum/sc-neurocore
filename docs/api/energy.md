# Energy Estimation

An estimate of the look-up tables, flip-flops, multipliers, block RAM, power and energy of a network
on an FPGA, without a synthesis. [Tutorial 41](../tutorials/41_energy_estimation.md) shows its use.

## What the block costs are worth

The resources come from syntheses with Yosys 0.70 for words of 16 bits. Two records in
`benchmarks/results` hold every measured design, and two tools derive the costs from them again:

```bash
python tools/dense_layer_resources.py --check
python tools/folded_network_resources.py --check
```

**Dense layers.** `estimate` adds up look-up tables that were fitted to 9 sizes of
`sc_dense_matrix_layer`, each a design with one encoder for every input and every weight:

| Part of a layer | iCE40 HX | ECP5 | Artix-7, Zynq |
|---|---|---|---|
| The layer itself | 104.3 | 159.4 | 46.2 |
| An input | 39.6 | 15.6 | 16.9 |
| A weight | 30.1 | 25.2 | 15.8 |
| A neuron | 1,433.9 | 176.4 | 100.5 |
| Multipliers of a neuron | 0 | 4 | 4 |
| Error, fitted sizes | −2% to +2% | −3% to +4% | −2% to +1% |
| Error, two larger sizes that the fit has not seen | −1% to +0% | −8% to −3% | −7% to −3% |
| Fastest routed layer | 36 MHz | 38 MHz | not routed |

An iCE40 HX has no multipliers; its look-up tables compute the products. The flip-flops follow exactly
from the size on every device: 34 for a layer, 17 for each input and each weight, 49 for each neuron.

**Blocks beside the layers.** The register interface is always counted, encoder and router only with
`event_driven=True`, which also puts the event-driven neuron in the place of the clocked one:

| Block | iCE40 HX | ECP5 | Artix-7, Zynq |
|---|---|---|---|
| `sc_lif_neuron` | 1,396 LUTs, 49 FFs | 229 LUTs, 49 FFs, 2 multipliers | 126 LUTs, 49 FFs, 2 multipliers |
| `sc_event_neuron` | 878 LUTs, 24 FFs | 242 LUTs, 24 FFs, 1 multiplier | 82 LUTs, 24 FFs, 1 multiplier |
| `sc_axil_cfg` | 489 LUTs, 311 FFs | 1,131 LUTs, 311 FFs | 272 LUTs, 311 FFs |
| `sc_aer_encoder` | 521 LUTs, 152 FFs | 704 LUTs, 152 FFs | 414 LUTs, 152 FFs |
| `sc_aer_router` | 765 LUTs, 156 FFs | 1,029 LUTs, 156 FFs, 1 multiplier | 359 LUTs, 156 FFs |

**Folded networks.** `estimate_folded_area` uses a fit over 9 networks of two populations of
leaky integrate-and-fire neurons, compiled with `interconnect="folded"`. Three further networks show how far
the fit carries. The three largest of the twelve were not measured for the iCE40, which could not hold them. Another
neuron type has a processing element of another size:

| Part of a folded network | iCE40 HX | ECP5 | Artix-7, Zynq |
|---|---|---|---|
| Sequencer and bus of the spikes | 30.0 | 586.2 | 152.6 |
| A source with values, for each neuron type | 6.1 | 22.7 | 24.8 |
| A source with spikes, for each neuron type | 31.2 | 87.4 | 28.6 |
| A weight | 2.2 | 2.6 | 2.3 |
| A product of two 16-bit words | 774 LUTs | 1 multiplier | 1 multiplier |
| Error, fitted networks | −14% to +5% | −11% to +19% | −14% to +15% |
| Error, networks that the fit has not seen | −5% | −7% to +13% | +26% to +31% |
| Fastest routed network | 12 MHz | 16 MHz | not routed |

For an Artix-7 or a Zynq the fit lies above all three networks that it has not seen, so it calls a device
full too early rather than too late.

**The clock.** Power and time stand for the clock that you pass, 100 MHz unless you say otherwise. No
design that was placed and routed with nextpnr 0.6 comes near it, so the summary names the fastest one
beside your clock. The energy of an inference does not change with the clock.

**Power and energy** are not measured. They follow from the look-up tables, a capacitance for each and an
assumed share of the cycles in which they switch. Static power, multipliers, routing and the traffic of
the block RAM are left out.

Synthesise and route the design before you choose a device.

## Estimator

::: sc_neurocore.energy.estimator
    options:
      show_root_heading: true
      members:
        - estimate
        - EnergyReport
        - LayerEstimate

## Folded networks

::: sc_neurocore.energy.folded_estimator
    options:
      show_root_heading: true
      members:
        - estimate_folded_area
        - FoldedAreaEstimate

## Measured costs

::: sc_neurocore.energy.fpga_costs
    options:
      show_root_heading: true
      members:
        - costs_of
        - folded_costs_of
        - FamilyCosts
        - FoldedCosts
        - BlockCost

## FPGA Target Models

::: sc_neurocore.energy.fpga_models
    options:
      show_root_heading: true
      members:
        - FPGATarget
        - TARGETS
