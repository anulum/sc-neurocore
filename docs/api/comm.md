# Address events over UDP

Send spikes from one program to another, on one computer or between two.

- `AEREvent` is one spike: a timestamp, the number of a neuron and a value of your own.
- `AERSender` packs events into UDP packets, at most 183 in each, and refuses numbers that do not fit their field.
- `AERReceiver` reads one packet as events (`receive`), as a vector (`receive_as_vector`) or with its number and sender
  (`receive_packet`).
- `send_aer_packet` and `receive_aer_packet` transfer a whole compressed raster.

UDP does not promise that a packet arrives. The repository has no hardware that speaks UDP: a board needs a network core
of its own and the packing of the tutorial.

```python
from sc_neurocore.comm import AERReceiver, AERSender
```

See [Tutorial 50: AER Communication](../tutorials/50_aer_communication.md) and [Spike Codec Library](spike_codec.md).

::: sc_neurocore.comm.aer_udp
    options:
      show_root_heading: true

::: sc_neurocore.comm.aer_raster
    options:
      show_root_heading: true
