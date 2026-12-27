<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 50: Send Spikes Over UDP

When few neurons fire, it is shorter to send who fired and when than one bit for every neuron and step. This is
called address-event representation (AER). `sc_neurocore.comm` packs such events into UDP packets and reads them on
the other side. Both sides are Python programs; the examples run them in one process on this computer.

The examples build on one another; run them in order.

## 1. Send and receive

```python
import numpy as np
from sc_neurocore.comm import AEREvent, AERReceiver, AERSender

receiver = AERReceiver(port=0, timeout=1.0)  # 0: the system chooses a free port
sender = AERSender(host="127.0.0.1", port=receiver.bound_port)

sender.send([
    AEREvent(timestamp=100, neuron_id=5),
    AEREvent(timestamp=100, neuron_id=12),
    AEREvent(timestamp=200, neuron_id=7),
])
for event in receiver.receive():
    print(event)
```

```text
AEREvent(timestamp=100, neuron_id=5, data=0)
AEREvent(timestamp=100, neuron_id=12, data=0)
AEREvent(timestamp=200, neuron_id=7, data=0)
```

The unit of `timestamp` is yours to choose. `send_spikes` takes the spikes of one step as a vector of zeros and ones,
and `receive_as_vector` gives such a vector back:

```python
spikes = np.zeros(100, dtype=np.int8)
spikes[[5, 12, 47, 83]] = 1
sender.send_spikes(spikes, timestamp=300)

received, timestamp = receiver.receive_as_vector(n_neurons=100)
print("neurons:", np.flatnonzero(received), "at", timestamp)
```

```text
neurons: [ 5 12 47 83] at 300
```

`receive` returns the events of one packet, and an empty list when none came within `timeout`. Bind the receiver
before the sender starts: a packet that nobody waits for is lost. A receiver listens on this computer alone; to hear
others, give it `host="0.0.0.0"` or the address of the network card.

## 2. The packet

```text
header, 8 bytes
  0-1  0xAE01
  2-3  number of the packet
  4-5  number of events
  6-7  zero
each event, 8 bytes
  0-3  timestamp
  4-5  neuron
  6-7  data, zero unless you set it
```

All numbers have the high byte first. `send` puts at most 183 events into a packet, 1472 bytes. With the 28 bytes of the
IPv4 and UDP headers that is an ordinary Ethernet frame of 1500 bytes, which the network does not have to split. A longer
list goes out in several packets:

```python
events = [AEREvent(timestamp=t, neuron_id=t % 100) for t in range(400)]
print("packets sent:", sender.send(events))
print("events in each:", [len(receiver.receive_packet().events) for _ in range(3)])

try:
    sender.send([AEREvent(timestamp=0, neuron_id=65_536)])
except ValueError as refusal:
    print(refusal)
```

```text
packets sent: 3
events in each: [183, 183, 34]
AEREvent(timestamp=0, neuron_id=65536, data=0) does not fit an AER datagram: the timestamp has 32 bits, the neuron and the data 16 bits each
```

When one number does not fit its field, `send` refuses the whole list and sends nothing. A clock that runs beyond 32 bits
can start anew: pass `timestamp % 2**32`. `receive_packet` returns the number of the packet as well and refuses a
damaged one; `receive` drops it whole.

UDP does not promise that a packet arrives, nor in which order. Nothing here sends a lost packet again.

When is it shorter? One event takes 64 bits, one step of a raster one bit for each neuron. So events win when fewer
than one neuron in 64 fires in a step.

```python
sender.close()
receiver.close()
```

## Sending a compressed raster

`send_aer_packet` sends a whole recording that `AERSpikeCodec` has compressed, and `receive_aer_packet` puts it
together again:

```python
from contextlib import closing
from sc_neurocore.comm import receive_aer_packet, send_aer_packet
from sc_neurocore.spike_codec import AERSpikeCodec

codec = AERSpikeCodec()
spikes = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int8)
packet, _ = codec.compress(spikes)
with closing(AERReceiver(port=0)) as receiver:
    with closing(AERSender(port=receiver.bound_port)) as sender:
        transfer = send_aer_packet(sender, packet, timestamp_origin=100, ticks_per_sample=5)
        result = receive_aer_packet(receiver, transfer)
print(transfer)
print("the same:", np.array_equal(codec.decompress(result.packet), spikes))
```

```text
AERTransfer(rows=3, channels=2, first_sequence=0, packet_count=1, timestamp_origin=100, ticks_per_sample=5)
the same: True
```

The receiver needs the `transfer`, which holds the shape of the raster, the clock and the numbers of the packets.
Between two computers, pass an `announce` callback to `send_aer_packet`: it gets the transfer before the first
packet leaves, so that you can send it over a channel of your own. Start the receiver while the sender is active;
the queue of the socket is finite.

The function puts packets in order, refuses damaged or doubled ones and reports a loss after the timeout. It
checks rows × channels before it allocates the raster and admits up to 67,108,864 cells. Pass `max_raster_cells` with
the same number on both sides for another limit.

The [installed simulation example](../guides/spike_codec_cli.md#send-a-saved-simulation-over-aer-loopback) reopens a
recording and checks every received tick and channel. It also shows how to preserve the time origin of a late
monitor and the shape of a silent recording, which sends no packets. For a firing rate use the duration of the whole
window in seconds, quiet rows included: `rows * ticks_per_sample / ticks_per_second`.

## Address events in hardware

`hdl/sc_aer_encoder.v` turns the spikes of a population into events inside a chip, one per clock cycle and the
lowest pending neuron first; its timestamp is the cycle in which the event leaves. A neuron that fires again while its
event waits is sent once. `hdl/sc_aer_router.v` hands events on to their targets with the weights of a table.

The repository has no hardware that speaks Ethernet or UDP. To connect a board, you need a network core of your own
and the packing described above.

## Further reading

- [Communication](../api/comm.md) lists the parameters.
- [Tutorial 65: Event-Driven Simulation](65_event_driven.md) computes with events instead of steps.
- K. A. Boahen: Point-to-point connectivity between neuromorphic chips using address events. IEEE Transactions on
  Circuits and Systems II 47, 416–434, 2000.
