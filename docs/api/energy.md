# Energy Estimation

A rough estimate of the look-up tables, block RAM, power and energy of a network on an FPGA, without a
synthesis. [Tutorial 41](../tutorials/41_energy_estimation.md) shows its use.

## What the block costs are worth

The costs of the blocks are assumptions. The table sets them beside a synthesis of the shipped Verilog
modules, each alone with its default parameters, with Yosys 0.33. An iCE40 HX has no multipliers, so they
are built from look-up tables there.

| Block | Estimate | iCE40 HX | ECP5 | Artix-7, Zynq |
|-------|----------|----------|------|---------------|
| `sc_lif_neuron` | 120 LUTs, 48 FFs | 1,403 LUTs, 49 FFs | 189 LUTs, 49 FFs, 2 multipliers | 109 LUTs, 49 FFs, 2 DSP slices |
| `sc_event_neuron` | 85 LUTs, 32 FFs | 902 LUTs, 24 FFs | 137 LUTs, 24 FFs, 1 multiplier | 94 LUTs, 24 FFs, 1 DSP slice |
| `sc_dotproduct_to_current`, one for each neuron | not counted | 795 LUTs | 3,002 LUTs, 1 multiplier | 729 LUTs, 1 DSP slice |

The commands are `synth_ice40`, `synth_ecp5` and `synth_xilinx -family xc7`. The estimate for a whole
`sc_dense_matrix_layer` on an iCE40 is 7 to 9 times too low. Use it to compare variants of a network, and
synthesise the design before you choose a device.

## Estimator

::: sc_neurocore.energy.estimator
    options:
      show_root_heading: true
      members:
        - estimate
        - EnergyReport
        - LayerEstimate

## FPGA Target Models

::: sc_neurocore.energy.fpga_models
    options:
      show_root_heading: true
      members:
        - FPGATarget
        - TARGETS
