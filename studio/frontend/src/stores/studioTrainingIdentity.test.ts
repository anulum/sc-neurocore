// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Training under settings that cannot be identified is refused before anything starts

import { afterEach, expect, it } from "vitest";
import { useStudioStore } from "./studio";

const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const REFUSAL = "Infinity is not a sealable JSON number.";

afterEach(() => { useStudioStore.setState(initial, true); });

/*
 * No Studio service answers in this runner, so a request that left would end in the client's own
 * network failure. The refusal of the settings in its place shows that none did.
 */
it("refuses to start and keeps the run on screen", async () => {
  useStudioStore.setState({ trainingJobId: "sj_0123456789abcdef", trainingStatus: "completed" });
  get().setTrainingConfig("lr", Number.POSITIVE_INFINITY);
  await expect(get().startTraining()).resolves.toBeUndefined();
  expect(get()).toMatchObject({ error: REFUSAL, trainingJobId: "sj_0123456789abcdef", trainingStatus: "completed" });
});

it.each(["warm_start", "exact_resume"] as const)("refuses to attach weights for a %s and keeps the run on screen", async (mode) => {
  useStudioStore.setState({ trainingJobId: "sj_0123456789abcdef", trainingStatus: "completed" });
  get().setTrainingConfig("lr", Number.POSITIVE_INFINITY);
  await expect(get().attachTrainingWeights(mode)).resolves.toBeUndefined();
  expect(get()).toMatchObject({ error: REFUSAL, trainingJobId: "sj_0123456789abcdef", trainingStatus: "completed" });
});
