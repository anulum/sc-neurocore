<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The wheel workflow builds the Linux wheels of the engine in the `manylinux_2_28` container and loads them there, for
x86-64 and ARM64, each on a runner of its own architecture. They need glibc 2.28; the wheels up to 4.3.0 need 2.39 and
do not install on RHEL 9, Debian 12 or Ubuntu 22.04. The release workflow follows after the first hosted run.
