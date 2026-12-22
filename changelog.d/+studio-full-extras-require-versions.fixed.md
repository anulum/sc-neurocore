<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The `studio` and `full` extras now require the versions Studio starts with: FastAPI 0.141.1, AnyIO 4.14.2 and
Pydantic 2.12 as minimums, with Starlette 1.6. The earlier floors admitted FastAPI 0.100, with which the
application factory fails before serving, and Pydantic 2.9, which lacks the conditional field omission the
storage protocol uses. `full` also declares AnyIO, Pydantic and Starlette, which Studio imports directly.
