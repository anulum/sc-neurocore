# Event-Driven Simulation

Event-driven simulation: only update neurons with pending events.

`EventDrivenSimulator` keeps the spikes on their way in a priority queue and touches a neuron only when one
reaches it. A spike puts one event into the queue for each connection of its neuron, and each of them costs
the logarithm of the queue's length. Whether this beats a clock-driven update depends on the activity.
[Tutorial 65](../tutorials/65_event_driven.md) counts the updates of both for weak and for strong connections.

For another algorithm with the same aim, SparseProp, Engelken reports runs of a sparse network of one million
neurons more than 10,000 times faster than with earlier event-based programs
([NeurIPS 2023](https://arxiv.org/abs/2312.17216)). This class does not contain it.

Each neuron relaxes exactly from its own last update, `v_rest + (v - v_rest) * exp(-dt / tau_mem)`, before an event's weight is added. A neuron at `threshold` spikes, resets to `v_reset` and discards inputs for `refractory` ms. Events due after a run's `duration` stay queued for the next run. Supports external spike and current injection and run statistics (events processed, spikes, queue peak, and the updates of a clock of 1 ms divided by the events). Invalid parameters, connections and inputs raise `ValueError`.

```python
from sc_neurocore.event_driven import EventDrivenSimulator

# (source, target, weight, delay_ms)
sim = EventDrivenSimulator(n_neurons=3, connectivity=[(0, 1, 1.5, 1.0), (1, 2, 1.5, 1.0)])
sim.inject_spikes([(0.0, 0)])  # (time_ms, neuron_id)
spikes, stats = sim.run(duration=10.0)
print(spikes)  # [(1.0, 1), (2.0, 2)]
print(f"Events processed: {stats.total_events_processed}")
```

::: sc_neurocore.event_driven
    options:
      show_root_heading: true
