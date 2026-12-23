<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`Hypervisor.preempt` refuses a victim whose `QoSPolicy.preemptible` is false and a region that is too small for the
preemptor. The first setting had no effect, and the second tenant got a region without the neurons its policy asks
for. A migration on a fabric without a firewall no longer writes a firewall rule.
