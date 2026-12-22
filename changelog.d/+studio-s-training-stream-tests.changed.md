<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's training stream tests reach their runs through public routes: the worker log test starts its run through
the public training route, so Studio runs the worker in its own process and registers the proxy itself, and the
verdict test runs its three in-process runs in an interpreter where torchvision is genuinely not installed, the
failed one refused because MNIST needs torchvision. The stop test keeps its release-gated workload, with the
measurements that rule out a real run of that length written beside it.
