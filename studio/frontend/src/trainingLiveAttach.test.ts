// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Words for what a run did with weights it was given

import { expect, it } from "vitest";

import { parseStudioTrainingStreamMessage } from "./studioTrainingStream";
import { trainingLiveAttachText } from "./trainingLiveAttach";

/** Read one event as the page does. */
const read = (event: string, data: object) => parseStudioTrainingStreamMessage(JSON.stringify({ event, data, timestamp: 1 }));

it("reads from a run's events what it did with weights that it was given", () => {
  expect(read("attach", { epoch: 3, mode: "live", loaded_key_count: 6 })).toEqual({ kind: "live-attach", outcome: { epoch: 3, refusal: null } });
  expect(read("attach_rejected", { epoch: 0, reason: "incompatible" })).toEqual({ kind: "live-attach", outcome: { epoch: 0, refusal: "incompatible" } });
  // A run that starts with the weights of another says so with the same event, without an epoch.
  expect(read("attach", { loaded_key_count: 6 })).toBeNull();
  expect(read("attach", { epoch: 3, loaded_key_count: 6 })).toBeNull();
  expect(read("progress", { epoch: 3 })).toBeNull();
});

it("says what became of the weights", () => {
  expect(trainingLiveAttachText(null, false)).toBe("requested for the run's next epoch");
  expect(trainingLiveAttachText(null, true)).toBe("not taken: the run ended before its next epoch");
  for (const ended of [false, true]) {
    expect(trainingLiveAttachText({ epoch: 4, refusal: null }, ended)).toBe("taken before epoch 4");
  }
  const refused = (refusal: string) => trainingLiveAttachText({ epoch: 4, refusal }, false);
  expect(refused("incompatible")).toBe("refused before epoch 4: they do not fit this run. The run goes on with its own weights.");
  expect(refused("invalid_command")).toBe("refused before epoch 4: the run could not read the request. The run goes on with its own weights.");
  expect(refused("a reason of a later service")).toBe("refused before epoch 4: a reason of a later service. The run goes on with its own weights.");
});
