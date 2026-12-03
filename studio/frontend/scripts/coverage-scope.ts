// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio frontend source files measured by the coverage ledger

/** Production source globs used by both V8 and the filesystem inventory. */
export const frontendCoverageScope = {
  include: ["src/**/*.{ts,tsx}"],
  exclude: [
    "src/**/*.test.{ts,tsx}",
    "src/**/*.d.ts",
    "src/candidateTestServer.ts",
    "src/equationIrTestSupport.ts",
    "src/plots/mockPlotContext.ts",
  ],
};
