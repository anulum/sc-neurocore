<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The training benchmark page gives measured figures for the accuracy of exported weights on MNIST in place of a table
that had no recorded run: 96.1 % with 256 unipolar bits and 96.8 % with 1,024 bipolar bits, where the networks reach
97.2 % without bitstreams. It is a first measurement and names its limits. The tutorial on the SC bitstream pipeline now
lists all recorded runs of 2026-03-28, 50.0 % at best, and says why they stayed so far below: the scripts shifted the
input to a range the network was not trained on.
