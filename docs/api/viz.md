# Visualisation

12 publication-quality spike train plots: raster, voltage, ISI, cross-correlogram, PSD, firing rate, phase portrait, population activity, instantaneous rate, spike comparison, network graph, weight matrix.

```python
from sc_neurocore.network import Network, PoissonInput, Population, SpikeMonitor
from sc_neurocore.viz import isi_histogram, raster_plot

population = Population("AdExNeuron", n=20)
drive = PoissonInput(n=20, rate_hz=500.0, weight=2000.0)
drive.target = population
spikes = SpikeMonitor(population)
Network(population, drive, spikes).run(duration=0.5)

raster_plot(spikes)
isi_histogram(spikes, neuron_id=0)
```

::: sc_neurocore.viz
    options:
      show_root_heading: true
