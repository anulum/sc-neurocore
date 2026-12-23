# Spike-Level Training Profiler

Record the spikes of each layer during a training, and its voltages and gradients if you have them. The report names
neurons that hardly fire or always fire, silent layers, voltages that do not move, and gradients that explode or vanish.

A batch counts as separate samples: a neuron that fires in one step of ten has the rate 0.1, whatever the size of the
batch. Record the layers in the order from the input to the output, because the gradients of the first and the last
layer are compared. The fields `mean_isi`, `cv_isi` and `estimated_syn_ops` of `LayerStats` are not measured.

See [Tutorial 53: Spike Profiler](../tutorials/53_spike_profiler.md).

## Profiler

::: sc_neurocore.profiling.spike_profiler
    options:
      show_root_heading: true
      members:
        - SpikeProfiler
        - ProfileReport
        - LayerStats
        - Pathology
        - Severity
