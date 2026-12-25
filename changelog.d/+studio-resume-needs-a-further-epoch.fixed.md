<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An exact resume in the Studio counts the epochs that the stored run already finished. A request whose total did not
exceed them trained nothing and ended as “Studio job failed” without a reason. The service now refuses it before a job
starts and names the smallest total that trains something, and the worker gives the reason too. A warm start counts
its own epochs from zero and may still ask for any number.
