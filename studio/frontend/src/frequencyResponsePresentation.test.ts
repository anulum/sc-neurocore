// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The phase reference a frequency response is exported with

import { expect, it } from "vitest";
import type { AnalysisResultMetadata, FreqResponse } from "./api/types";
import { frequencyResponseArtefact } from "./frequencyResponsePresentation";

const sweep: FreqResponse = {
  amplitude: 5, analysis_metadata: {} as AnalysisResultMetadata, bias: 10, cycles: [2], depth: 0.5,
  frequencies_hz: [10], gain: [8], modulation_hz: [40], phase_lag_deg: [12], phase_reference: "signed-drive-maximum",
  rates: [60], vector_strength: [0.3],
};

/** The phase reference column of the exported file's one data row. */
async function exportedReference(result: FreqResponse): Promise<string | undefined> {
  const [header = "", row = ""] = (await frequencyResponseArtefact("csv", result).blob.text()).split("\n");
  return row.split(",")[header.split(",").indexOf("phase_reference")];
}

it("exports the reference the service declared", async () => {
  expect(await exportedReference(sweep)).toBe("signed-drive-maximum");
});

it("exports the positive sine peak for a result stored before results named their phase reference", async () => {
  const stored: FreqResponse = { ...sweep };
  delete stored.phase_reference;
  expect(await exportedReference(stored)).toBe("positive-sine-peak");
});
