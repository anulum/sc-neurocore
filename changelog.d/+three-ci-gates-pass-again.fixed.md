<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Three CI gates pass again under CPython 3.14.11. A test reaches the engine ABI tool's signature-error path with
`ValueError`, a builtin class that still has no signature; the native Go image contract loads its bytes filename
through `_ctypes.dlopen`, because 3.14's `ctypes.CDLL` refuses a bytes name; and the Julia lane inventory records
the reference the switch moved in `tools/install_profile_audit.py`.
