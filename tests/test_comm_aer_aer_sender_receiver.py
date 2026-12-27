# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAERSenderReceiver from former test_comm_aer.py

"""Sending and receiving address events in real UDP datagrams on this computer."""

from __future__ import annotations

import socket
import struct
from collections.abc import Iterator
from contextlib import closing

import numpy as np
import pytest

from sc_neurocore.comm.aer_udp import (
    EVENT_FMT,
    HEADER_FMT,
    MAGIC,
    MAX_EVENTS_PER_PACKET,
    AEREvent,
    AERReceiver,
    AERSender,
)
from tools.host_limits import time_limit


@pytest.fixture()
def link() -> Iterator[tuple[AERSender, AERReceiver]]:
    """Yield a sender and a receiver on a port that the system chose."""
    with (
        closing(AERReceiver(port=0, timeout=time_limit(10))) as receiver,
        closing(AERSender(port=receiver.bound_port)) as sender,
    ):
        yield sender, receiver


class TestAERSenderReceiver:
    """Sending and receiving AER packets over UDP."""

    def test_send_receive_roundtrip(self, link: tuple[AERSender, AERReceiver]) -> None:
        """Three events arrive in one packet as they were sent."""
        sender, receiver = link
        events = [
            AEREvent(timestamp=100, neuron_id=1, data=10),
            AEREvent(timestamp=100, neuron_id=5, data=20),
            AEREvent(timestamp=100, neuron_id=10, data=30),
        ]
        assert sender.send(events) == 1
        assert receiver.receive() == events

    def test_send_spikes_vector(self, link: tuple[AERSender, AERReceiver]) -> None:
        """A spike vector is sent as events for its active neurons."""
        sender, receiver = link
        assert sender.send_spikes(np.array([0, 1, 0, 1, 0, 0, 1, 0]), timestamp=42) == 1
        assert receiver.receive() == [AEREvent(42, 1), AEREvent(42, 3), AEREvent(42, 6)]

    def test_send_empty_spikes(self, link: tuple[AERSender, AERReceiver]) -> None:
        """A step without a spike sends no packet and uses no sequence number."""
        sender, _ = link
        assert sender.send_spikes(np.zeros(10), timestamp=0) == 0
        assert sender.next_sequence == 0

    def test_receive_timeout(self) -> None:
        """A receive that times out returns no event, and a vector of zeros with time -1."""
        with closing(AERReceiver(port=0, timeout=0.05)) as receiver:  # expires: nothing is sent
            assert receiver.receive() == []
            assert receiver.receive_packet() is None
            vector, timestamp = receiver.receive_as_vector(n_neurons=10)
        np.testing.assert_array_equal(vector, np.zeros(10))
        assert timestamp == -1

    def test_receive_as_vector(self, link: tuple[AERSender, AERReceiver]) -> None:
        """Received events form a spike vector, without the neurons beyond its end."""
        sender, receiver = link
        sender.send([AEREvent(7, 2), AEREvent(7, 4), AEREvent(7, 999)])
        vector, timestamp = receiver.receive_as_vector(n_neurons=8)
        np.testing.assert_array_equal(vector, [0, 0, 1, 0, 1, 0, 0, 0])
        assert timestamp == 7

    @pytest.mark.parametrize(
        ("packet", "message"),
        [
            (struct.pack(HEADER_FMT, 0xDEAD, 0, 1, 0), "invalid AER UDP header"),
            (b"\x00\x01\x02", "truncated AER UDP header"),
            (
                struct.pack(HEADER_FMT, MAGIC, 0, 5, 0) + struct.pack(EVENT_FMT, 100, 1, 0),
                "invalid AER UDP event body length",
            ),
        ],
    )
    def test_a_damaged_packet_is_dropped_whole(self, packet: bytes, message: str) -> None:
        """A foreign or cut packet gives no event, also not those before the cut, or an error."""
        with (
            closing(AERReceiver(port=0, timeout=time_limit(10))) as receiver,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
        ):
            sock.sendto(packet, ("127.0.0.1", receiver.bound_port))
            assert receiver.receive() == []
            sock.sendto(packet, ("127.0.0.1", receiver.bound_port))
            with pytest.raises(ValueError, match=message):
                receiver.receive_packet()

    def test_a_packet_longer_than_ours_arrives_whole(self) -> None:
        """A sender that puts more events into a packet than this one is understood."""
        count = 1000
        packet = struct.pack(HEADER_FMT, MAGIC, 0, count, 0) + b"".join(
            struct.pack(EVENT_FMT, i, i, 0) for i in range(count)
        )
        with (
            closing(AERReceiver(port=0, timeout=time_limit(10))) as receiver,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
        ):
            sock.sendto(packet, ("127.0.0.1", receiver.bound_port))
            assert receiver.receive() == [AEREvent(i, i) for i in range(count)]

    @pytest.mark.parametrize(
        "event",
        [
            AEREvent(timestamp=2**32, neuron_id=0),
            AEREvent(timestamp=-1, neuron_id=0),
            AEREvent(timestamp=0, neuron_id=65_536),
            AEREvent(timestamp=0, neuron_id=0, data=65_536),
        ],
    )
    def test_a_number_beyond_its_field_is_refused_before_anything_is_sent(
        self, event: AEREvent
    ) -> None:
        """An event that the packet cannot hold is named, and no packet of the batch leaves."""
        good = [AEREvent(timestamp=1, neuron_id=2)] * MAX_EVENTS_PER_PACKET
        with (
            closing(AERReceiver(port=0, timeout=0.1)) as receiver,  # expires: nothing is sent
            closing(AERSender(port=receiver.bound_port)) as sender,
        ):
            with pytest.raises(ValueError, match="does not fit an AER datagram") as refusal:
                sender.send([*good, event])
            assert str(event) in str(refusal.value)
            assert sender.next_sequence == 0
            assert receiver.receive_packet() is None

    def test_the_largest_numbers_of_each_field_arrive(self) -> None:
        """The ends of the three fields are kept as they are."""
        event = AEREvent(timestamp=2**32 - 1, neuron_id=65_535, data=65_535)
        with (
            closing(AERReceiver(port=0, timeout=time_limit(10))) as receiver,
            closing(AERSender(port=receiver.bound_port)) as sender,
        ):
            sender.send([event])
            assert receiver.receive() == [event]

    def test_large_batch_multiple_packets(self, link: tuple[AERSender, AERReceiver]) -> None:
        """A large batch is split over two packets, in order."""
        sender, receiver = link
        events = [AEREvent(i, i % 100) for i in range(MAX_EVENTS_PER_PACKET + 10)]
        assert sender.send(events) == 2
        first, second = receiver.receive_packet(), receiver.receive_packet()
        assert first is not None and second is not None
        assert (first.sequence, second.sequence) == (0, 1)
        assert list(first.events) == events[:MAX_EVENTS_PER_PACKET]
        assert list(second.events) == events[MAX_EVENTS_PER_PACKET:]
