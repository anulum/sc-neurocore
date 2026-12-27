<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`AERSender.send` refuses an event whose timestamp, neuron or data does not fit its field of the packet, and sends
nothing. Until now the numbers were cut without a word: neuron 65,536 arrived as neuron 0. A clock beyond 32 bits can
start anew with `timestamp % 2**32`.

A packet now holds at most 183 events instead of 186. With the headers of IPv4 and UDP it fits an Ethernet frame of 1500
bytes, so the network no longer splits it. The receiver reads packets of every length.

`AERReceiver.receive` drops a cut packet whole. It used to return the events before the cut.
