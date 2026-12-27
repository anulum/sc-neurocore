# Spike-Domain DSP

`spike_dsp` holds two filters that take spike trains and return spike trains, the spectrum of the firing rate, and
two ways to look at several time scales: a Haar wavelet transform and marks of activity. The computation uses
floating-point numbers. [Tutorial 67](../tutorials/67_spike_dsp.md) shows each function.

## Filters

::: sc_neurocore.spike_dsp.filters
    options:
      show_root_heading: true
      members:
        - SpikeFIR
        - SpikeIIR
        - spike_convolve

## Spectral

::: sc_neurocore.spike_dsp.spectral
    options:
      show_root_heading: true

## Time Scales

::: sc_neurocore.spike_dsp.wavelets
    options:
      show_root_heading: true
