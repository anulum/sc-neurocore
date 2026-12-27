# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — AER-over-UDP spike communication protocol

"""AER-over-UDP: open protocol for inter-FPGA spike routing.

Pack AER (Address Event Representation) spike events into UDP packets
for communication between FPGA boards or between FPGA and host.

Packet format::

  Header: magic(16) | seq(16) | n_events(16) | reserved(16) = 8 bytes
  Events: timestamp(32) | neuron_id(16) | data(16) = 8 bytes each
  The sender puts at most 183 events into a datagram, so that with the headers
  of IPv4 and UDP it fits an Ethernet frame of 1500 bytes undivided.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

MAGIC = 0xAE01
HEADER_FMT = "!HHHH"  # magic, seq, n_events, reserved
EVENT_FMT = "!IHH"  # timestamp, neuron_id, data
HEADER_SIZE = struct.calcsize(HEADER_FMT)
EVENT_SIZE = struct.calcsize(EVENT_FMT)
#: Bytes of an Ethernet frame that the headers of IPv4 (20) and UDP (8) leave for the payload.
MAX_PAYLOAD = 1500 - 20 - 8
MAX_EVENTS_PER_PACKET = (MAX_PAYLOAD - HEADER_SIZE) // EVENT_SIZE


@dataclass
class AEREvent:
    """One spike of an address-event stream.

    Attributes
    ----------
    timestamp : int
        Time in ticks of the application, below 2**32.
    neuron_id : int
        Number of the neuron, below 65,536.
    data : int, default=0
        A value of the application, below 65,536.
    """

    timestamp: int
    neuron_id: int
    data: int = 0


@dataclass(frozen=True, slots=True)
class AERDatagram:
    """One strictly validated datagram and its unsigned 16-bit sequence.

    Attributes
    ----------
    sequence : int
        Number that the sender gave the datagram, modulo 65,536.
    events : tuple[AEREvent, ...]
        The events in the order of the datagram.
    source : tuple[str, int]
        Address and port of the sender.
    """

    sequence: int
    events: tuple[AEREvent, ...]
    source: tuple[str, int]


def _packed(event: AEREvent) -> bytes:
    """Pack one event, or name the event whose numbers do not fit the fields."""
    try:
        return struct.pack(EVENT_FMT, event.timestamp, event.neuron_id, event.data)
    except struct.error:
        raise ValueError(
            f"{event} does not fit an AER datagram: the timestamp has 32 bits, "
            "the neuron and the data 16 bits each"
        ) from None


class AERSender:
    """Send AER spike events over UDP.

    Parameters
    ----------
    host : str, default="127.0.0.1"
        Destination IP address.
    port : int, default=9000
        Destination UDP port.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.host = host
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._seq = 0

    @property
    def next_sequence(self) -> int:
        """Return the sequence that the next nonempty send will use."""
        return self._seq & 0xFFFF

    def send(self, events: list[AEREvent]) -> int:
        """Send events, in several datagrams when they do not fit one.

        Parameters
        ----------
        events : list[AEREvent]
            The events, in the order in which they are to be sent.

        Returns
        -------
        int
            Number of datagrams sent, zero for an empty list.

        Raises
        ------
        ValueError
            If a number does not fit its field. Nothing is sent then. For a clock
            that is to start anew after 2**32 ticks pass the timestamp modulo 2**32.
        """
        packed = [_packed(event) for event in events]
        packets_sent = 0
        for i in range(0, len(packed), MAX_EVENTS_PER_PACKET):
            batch = packed[i : i + MAX_EVENTS_PER_PACKET]
            header = struct.pack(HEADER_FMT, MAGIC, self._seq & 0xFFFF, len(batch), 0)
            self._sock.sendto(header + b"".join(batch), (self.host, self.port))
            self._seq += 1
            packets_sent += 1
        return packets_sent

    def send_spikes(self, spike_vector: np.ndarray[Any, Any], timestamp: int) -> int:
        """Send the active neurons of one step.

        Parameters
        ----------
        spike_vector : np.ndarray[Any, Any]
            One entry for each neuron, not zero where it fired.
        timestamp : int
            Time of the step in ticks, below 2**32.

        Returns
        -------
        int
            Number of datagrams sent, zero when no neuron fired.
        """
        return self.send(
            [AEREvent(timestamp=timestamp, neuron_id=int(i)) for i in np.nonzero(spike_vector)[0]]
        )

    def close(self) -> None:
        """Close the sending socket."""
        self._sock.close()


class AERReceiver:
    """Receive AER spike events over UDP.

    Parameters
    ----------
    host : str, default="127.0.0.1"
        Address of this computer to listen on; "0.0.0.0" for all of them.
    port : int, default=9000
        Port to listen on; 0 lets the system choose a free one.
    timeout : float, default=1.0
        Longest wait for a datagram, in seconds.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9000, timeout: float = 1.0) -> None:
        self.host = host
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(timeout)
        self._sock.bind((host, port))

    @property
    def bound_port(self) -> int:
        """Return the actual UDP port, including automatic allocation with port zero."""
        return int(self._sock.getsockname()[1])

    def receive_packet(self) -> AERDatagram | None:
        """Receive one complete datagram and its sequence, or None on timeout.

        Returns
        -------
        AERDatagram | None
            The datagram, also one with more events than :class:`AERSender` puts
            into one, or None when none came in time.

        Raises
        ------
        ValueError
            If the header is invalid or the body cannot hold exactly the
            announced number of events.
        """
        try:
            packet, endpoint = self._sock.recvfrom(65535)
        except TimeoutError:
            return None
        if len(packet) < HEADER_SIZE:
            raise ValueError("truncated AER UDP header")
        magic, sequence, count, reserved = struct.unpack_from(HEADER_FMT, packet)
        if magic != MAGIC or reserved:
            raise ValueError("invalid AER UDP header")
        body = memoryview(packet)[HEADER_SIZE:]
        if len(body) != count * EVENT_SIZE:
            raise ValueError("invalid AER UDP event body length")
        events = tuple(AEREvent(*fields) for fields in struct.iter_unpack(EVENT_FMT, body))
        return AERDatagram(sequence, events, (str(endpoint[0]), int(endpoint[1])))

    def receive(self) -> list[AEREvent]:
        """Receive the events of one datagram and drop a damaged one.

        Returns
        -------
        list[AEREvent]
            The events, or an empty list when no datagram came in time or the one
            that came is not a complete AER datagram. :meth:`receive_packet` tells
            these cases apart.
        """
        try:
            datagram = self.receive_packet()
        except ValueError:
            return []
        return [] if datagram is None else list(datagram.events)

    def receive_as_vector(self, n_neurons: int) -> tuple[np.ndarray[Any, Any], int]:
        """Receive the spikes of one datagram as a vector.

        Parameters
        ----------
        n_neurons : int
            Length of the vector. Events of neurons beyond it are left out.

        Returns
        -------
        tuple[np.ndarray[Any, Any], int]
            One for each neuron that fired and zero for the others, and the timestamp of
            the last event, or zeros and -1 when :meth:`receive` gives no event.
        """
        events = self.receive()
        vector = np.zeros(n_neurons, dtype=np.int8)
        ts = -1
        for e in events:
            if 0 <= e.neuron_id < n_neurons:
                vector[e.neuron_id] = 1
            ts = e.timestamp
        return vector, ts

    def close(self) -> None:
        """Close the receiving socket."""
        self._sock.close()
