// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio tests of the words for a job without a result

import { expect, it } from "vitest";

import { jobWithoutResultText } from "./jobWithoutResult";

it.each([
  ["failed", "The analysis failed, and the service gave no reason."],
  ["cancelled", "The analysis was cancelled."],
  ["timed_out", "The analysis took longer than the service allows and was stopped."],
  ["interrupted", "The analysis was interrupted: the process that ran it is gone."],
  ["unknown", "The analysis may still be running: the service cannot tell its state at the moment."],
] as const)("says in a sentence that a job has no result because it is %s", (state, text) => {
  expect(jobWithoutResultText("The analysis", state)).toBe(text);
});
