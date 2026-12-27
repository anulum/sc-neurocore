<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout `BitstreamEncoder(mode="chaotic")` encodes every value for every seed. Without a seed it gave
only ones, whatever the value, and the seeds 249 and 749 gave only zeros for values below the middle of the range: the
logistic map had come to rest. Seeds that are 997 apart no longer give the same stream. The streams of the other seeds
change too.
