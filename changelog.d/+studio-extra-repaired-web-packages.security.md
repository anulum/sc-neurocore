<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The `studio` and `full` extras ask for Starlette 1.11.2 and HTTPX2 2.18.4 or newer. The releases before them have
published denials of service, and Starlette before 1.11.1 takes a path with an encoded line break behind it for the
route itself. Studio decides who may use a route by the route that was matched, so such a path opened nothing in it. An
installation that holds an older Starlette or HTTPX2 has to raise both. They also ask for AnyIO 4.17.0. Releases
before it can run a command given as a path through the shell and can change the mode of another file while they create
a UNIX socket. Studio uses neither function.
