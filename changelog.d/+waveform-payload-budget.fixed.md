<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The full waveform writer now corrects for rounding on earlier electrodes
to reduce the loss of detail across channels. You can read
WFC2 packets from 4.3.0 without converting them. Encoding the same recording
again can change the bytes and packet size. Compare the decoded samples and
check your transmission budget. For `backend="rust"` in full mode, install
the matching `sc_neurocore_engine` package. With an older engine,
`backend="auto"` can use its signal kernels and finish the packet in Python.

The electrode example now calculates the payload rate from the entire WFC2 packet
and the number of samples actually generated. The previous channel table could
report a fit for a packet that exceeded the budget. The example checks the decoded
event positions and reports the RMS and peak reconstruction errors. Use
`--budget-mbps` to set the limit, `--backend` to select the implementation and
`--json` for machine-readable results.
