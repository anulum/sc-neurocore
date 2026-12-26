<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio job that was cancelled, ran out of time or lost its worker left unfinished files
behind: parts of a recording in the job directory, and the working folders of synthesis,
co-simulation and other tools in the system's temporary directory. They took up space until
somebody removed them by hand. The embedded service now removes both once every process of the job is gone,
also after the service itself was killed and started again. Finished artefacts, inputs and the
records of the job are kept.
