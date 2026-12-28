<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's training stream tests no longer set a proxy's status by hand or call the stream's private verdict helper:
the worker log test runs Studio's real training worker body, the stop test leaves the record cancelling through
the public stop request until the worker reaches its stop boundary, and the verdict test drains three real
in-process runs that completed, stopped and failed, then times a manager-backed reader through the product's
own grace window.
