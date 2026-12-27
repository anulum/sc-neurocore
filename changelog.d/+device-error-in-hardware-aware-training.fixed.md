<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`HardwareAwareSCLayer` added the error of every device again at each update of the weights. After 100 updates with a
gradient of zero, nine of ten weights stood at 0 or 1. The error now belongs to the device and stays the same during
training. The tutorial on fault tolerance measures its figures: a flipped bit changes a Q8.8 number by 16 on average,
not by 32, and the example with three copies now compares copies of the same network.
