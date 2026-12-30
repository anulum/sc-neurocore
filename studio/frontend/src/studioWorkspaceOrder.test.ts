// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what counts as an edit of the work on the page

import { describe, expect, it } from "vitest";

import type { PopulationNode } from "./api/types";
import { studioWorkEdited, type StudioEditableWork } from "./studioWorkspaceOrder";
import { studioInitialData } from "./stores/studioInitialState";

const work: StudioEditableWork = studioInitialData;
const population: PopulationNode = {
  id: "a", type: "population", label: "A", model: "LIFNeuron", count: 1, neuron_type: "excitatory", position: { x: 0, y: 0 }, params: {},
};

describe("the work on the page", () => {
  it.each<[string, Partial<StudioEditableWork>]>([
    ["an equation", { equations: ["dv/dt = -v"] }],
    ["the threshold", { threshold: "v > 1" }],
    ["the reset", { reset: "v = 0" }],
    ["a parameter of the equations", { odeParams: { ...work.odeParams, C: 11 } }],
    ["an initial value", { odeInit: { v: -60 } }],
    ["the hardware description", { equationIrConfig: { ...work.equationIrConfig, model: { ...work.equationIrConfig.model, spike_value: "2" } } }],
    ["a parameter of the model", { modelParams: { tau: 3 } }],
    ["the model's function units", { modelFunctionLowering: "lut-v1" }],
    ["the model's integrator", { modelIntegrator: "rk4" }],
    ["the model's number format", { modelQFormat: "Q4.12" }],
    ["the time step", { dt: 0.2 }],
    ["the duration", { duration: 110 }],
    ["the current", { current: 11 }],
    ["the protocol", { protocol: "sine" }],
    ["the frequency", { frequencyHz: 12 }],
    ["the seed", { seed: 5 }],
    ["a seed beyond the safe integers", { seed: 9223372036854775807n }],
    ["the kind of trial", { trial: "fresh" }],
    ["a population", { graphPopulations: [population] }],
    ["a projection", { graphProjections: [{ id: "a-a", source: "a", target: "a", weight: 1, delay: 1 }] }],
    ["the synthesis target", { synthTarget: "another" }],
    ["the training", { trainingConfig: { ...work.trainingConfig, epochs: work.trainingConfig.epochs + 1 } }],
    ["a drafted candidate", { candidates: [{ text: "{}" }] }],
  ])("is edited with %s, and not when that is taken back", (_, edit) => {
    expect(studioWorkEdited(work, { ...work, ...edit })).toBe(true);
    expect(studioWorkEdited(work, { ...work, ...edit, ...structuredClone(work) })).toBe(false);
  });

  it("is not edited by a choice of model or source, which is counted by itself", () => {
    const chosen = { ...studioInitialData, selectedModelName: "AdExNeuron", sourceMode: "ode" };
    expect(studioWorkEdited(work, chosen)).toBe(false);
  });
});
