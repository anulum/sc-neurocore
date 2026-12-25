// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio graph request builder tests

import { describe, expect, it } from "vitest";

import type { GraphSimResult, PipelineResult, PopulationNode, ProjectionEdge } from "./api/client";
import {
  STUDIO_DEFAULT_EXCITATORY_DRIVE,
  STUDIO_DEFAULT_POPULATION_MODEL,
  STUDIO_DEFAULT_INHIBITION_RATIO,
  STUDIO_DEFAULT_PSP_FRACTION,
  studioGraphFailureState,
  studioGraphImportedState,
  studioGraphModelsLoadedState,
  studioDefaultPopulationRequest,
  studioDefaultProjectionRequest,
  studioDefaultProjectionWeight,
  studioGraphSimulationCompletedState,
  studioGraphSimulationStartState,
  studioGraphRequest,
  studioGraphWithout,
  studioPipelineCompletedState,
  studioPipelineStartState,
  studioPopulationAddedState,
  studioPopulationDriveLabel,
  studioProjectionLabel,
  studioPopulationUpdatedState,
  studioProjectionAddedState,
  studioProjectionUpdatedState,
} from "./studioGraphRequests";

const population: PopulationNode = {
  id: "p1",
  type: "population",
  label: "Exc",
  model: "LIFNeuron",
  count: 80,
  neuron_type: "excitatory",
  position: { x: 100, y: 100 },
  params: {},
  drive: { kind: "constant", current: 1.2 },
};

const projection: ProjectionEdge = {
  id: "e1",
  source: "p1",
  target: "p2",
  weight: 40,
  delay: 1,
  rule: "random",
  probability: 0.2,
};

describe("Studio graph request builders", () => {
  it("builds the graph simulation request from current canvas state", () => {
    expect(studioGraphRequest([population], [projection], 250, 0.05)).toEqual({
      populations: [population],
      projections: [projection],
      duration: 250,
      dt: 0.05,
    });
    expect(studioGraphRequest([population], [projection], 250, 0.05, 7)).toEqual({
      populations: [population],
      projections: [projection],
      duration: 250,
      dt: 0.05,
      seed: 7,
    });
  });

  it("builds default population create requests on a catalogue model with an explicit drive", () => {
    expect(STUDIO_DEFAULT_POPULATION_MODEL).toBe("SCLapicqueLIFNeuron");
    expect(studioDefaultPopulationRequest("excitatory", 0)).toEqual({
      label: "Exc 0",
      model: "SCLapicqueLIFNeuron",
      count: 80,
      neuron_type: "excitatory",
      x: 100,
      y: 100,
      drive: STUDIO_DEFAULT_EXCITATORY_DRIVE,
    });
    expect(studioDefaultPopulationRequest("inhibitory", 2)).toEqual({
      label: "Inh 2",
      model: "SCLapicqueLIFNeuron",
      count: 20,
      neuron_type: "inhibitory",
      x: 500,
      y: 300,
      drive: { kind: "none" },
    });
  });

  it("signs the default projection weight by the source population type", () => {
    expect(studioDefaultProjectionRequest("p1", "p2", "excitatory", 0.1)).toEqual({
      source_id: "p1",
      target_id: "p2",
      weight: 40,
      delay: 0,
      rule: "random",
      probability: 0.2,
    });
    expect(studioDefaultProjectionRequest("p2", "p1", "inhibitory", 0.1).weight)
      .toBe(-STUDIO_DEFAULT_INHIBITION_RATIO * 40);
  });

  it("keeps the kick of one spike the same fraction of threshold at any time step", () => {
    // The weight is injected for one step, so its kick is weight × dt / tau:
    // a fixed weight was a five times larger kick at dt 0.5 than at 0.1.
    for (const dt of [0.05, 0.1, 0.5, 1]) {
      const kick = (studioDefaultProjectionWeight(dt) * dt) / 20;
      expect(kick).toBeCloseTo(STUDIO_DEFAULT_PSP_FRACTION, 12);
    }
    expect(studioDefaultProjectionWeight(0.5)).toBeCloseTo(8, 12);
  });

  it("labels drives and projections with their executed semantics", () => {
    expect(studioPopulationDriveLabel(undefined)).toBe("no input");
    expect(studioPopulationDriveLabel({ kind: "none" })).toBe("no input");
    expect(studioPopulationDriveLabel({ kind: "constant", current: 1.2 })).toBe("I = 1.2");
    expect(studioPopulationDriveLabel({ kind: "poisson", rate_hz: 50, weight: 2 }))
      .toBe("Poisson 50 Hz × 2");
    expect(studioProjectionLabel(projection)).toBe("w=40 p=0.2 d=1ms");
    expect(studioProjectionLabel({ ...projection, rule: "all_to_all", probability: undefined, delay: 0 }))
      .toBe("w=40 all");
  });

  it("removes a population and all incident projections from local graph state", () => {
    const unrelatedProjection = { ...projection, id: "e2", source: "p3", target: "p4" };

    expect(studioGraphWithout({
      populations: [population, { ...population, id: "p2" }],
      projections: [projection, unrelatedProjection],
    }, ["p1"], [])).toEqual({
      populations: [{ ...population, id: "p2" }],
      projections: [unrelatedProjection],
    });
  });

  it("removes several populations and single projections at once, and only those", () => {
    const [first, second, third] = ["p1", "p2", "p3"].map((id) => ({ ...population, id }));
    const joins = (id: string, source: string, target: string) => ({ ...projection, id, source, target });
    const graph = {
      populations: [first, second, third].filter((one) => one !== undefined),
      projections: [joins("in", "p2", "p1"), joins("out", "p1", "p3"), joins("there", "p2", "p3"), joins("back", "p3", "p2")],
    };
    expect(studioGraphWithout(graph, ["p1"], ["back"]))
      .toEqual({ populations: [second, third], projections: [joins("there", "p2", "p3")] });
    expect(studioGraphWithout(graph, ["p1", "p3"], [])).toEqual({ populations: [second], projections: [] });
    expect(studioGraphWithout(graph, [], [])).toEqual(graph);
  });

  it("builds pipeline and graph simulation lifecycle patches", () => {
    const pipelineResult: PipelineResult = { success: true, target: "ice40" };
    const simResult: GraphSimResult = { n_spikes: 10, success: true };

    expect(studioPipelineStartState()).toEqual({
      busyWith: "Network pipeline",
      error: null,
      isSimulating: true,
      pipelineResult: null,
      pipelineRunning: true,
    });
    expect(studioPipelineCompletedState(pipelineResult)).toEqual({
      isSimulating: false,
      pipelineResult,
      pipelineRunning: false,
    });
    expect(studioGraphSimulationStartState()).toEqual({
      busyWith: "Network simulation",
      error: null,
      graphErrors: [],
      graphIssues: [],
      isSimulating: true,
    });
    expect(studioGraphSimulationCompletedState(simResult)).toEqual({
      graphSimResult: simResult,
      isSimulating: false,
    });
  });

  it("builds graph model and element mutation patches", () => {
    const replacement = { ...population, label: "Renamed" };
    const updatedProjection = { ...projection, weight: 0.3 };
    const retainedProjection = { ...projection, id: "e2", weight: 0.5 };

    expect(studioGraphModelsLoadedState(["LIFNeuron"])).toEqual({ graphModels: ["LIFNeuron"] });
    expect(studioPopulationAddedState([], population)).toEqual({ graphPopulations: [population] });
    expect(studioPopulationUpdatedState([population], population.id, { label: "Renamed" }))
      .toEqual({ graphPopulations: [replacement] });
    expect(studioProjectionAddedState([], projection)).toEqual({ graphProjections: [projection] });
    expect(studioProjectionUpdatedState([projection, retainedProjection], projection.id, { weight: 0.3 }))
      .toEqual({ graphProjections: [updatedProjection, retainedProjection] });
    expect(studioGraphWithout({ populations: [population], projections: [projection, retainedProjection] }, [], [projection.id]))
      .toEqual({ populations: [population], projections: [retainedProjection] });
  });

  it("removes an emptied seed rather than keeping it as undefined", () => {
    const seeded: ProjectionEdge = { ...projection, seed: 7 };
    const [updated] = studioProjectionUpdatedState([seeded], seeded.id, { seed: undefined }).graphProjections;
    expect(updated).toEqual(projection);
    expect(updated !== undefined && Object.prototype.hasOwnProperty.call(updated, "seed")).toBe(false);
  });

  it("removes the probability the all_to_all rule drops, and takes the rule", () => {
    const [updated] = studioProjectionUpdatedState(
      [projection], projection.id, { probability: undefined, rule: "all_to_all" },
    ).graphProjections;
    expect(updated).toEqual({ ...projection, probability: undefined, rule: "all_to_all" });
    expect(updated !== undefined && Object.prototype.hasOwnProperty.call(updated, "probability")).toBe(false);
  });

  it.each([
    ["a zero seed", { seed: 0 }],
    ["a zero delay", { delay: 0 }],
    ["a zero weight", { weight: 0 }],
    ["autapses turned off", { autapses: false }],
  ])("keeps %s, a value the editor gives, rather than removing it as cleared", (_value, updates) => {
    // Only undefined clears a field: a falsy value the editor produces is a value.
    const seeded: ProjectionEdge = { ...projection, autapses: true, seed: 7 };
    const [updated] = studioProjectionUpdatedState([seeded], seeded.id, updates).graphProjections;
    expect(updated).toEqual({ ...seeded, ...updates });
    for (const [field, value] of Object.entries(updates)) {
      expect(updated !== undefined && Object.prototype.hasOwnProperty.call(updated, field)).toBe(true);
      expect(updated?.[field as keyof ProjectionEdge]).toBe(value);
    }
  });

  it("builds graph import and failure patches", () => {
    const imported = {
      populations: [population],
      projections: [projection],
    };
    // Nothing of the network it replaces stays selected.
    const read = {
      activeTab: "canvas",
      graphPopulations: [population],
      graphProjections: [projection],
      selectedPopulationId: null, selectedPopulationIds: [], selectedProjectionId: null,
    };
    const inSeconds = (step: number) => step / 1000;
    // A graph that states no step leaves the one of the open experiment alone.
    expect(studioGraphImportedState(imported, inSeconds)).toEqual(read);
    // The timestep, duration and seed a graph states come with it, the step as the open experiment counts it.
    expect(studioGraphImportedState({ ...imported, dt: 0.5, duration: 40, seed: 9 }, inSeconds)).toEqual({
      ...read,
      dt: 0.0005,
      duration: 40,
      seed: 9,
    });
    expect(studioGraphFailureState(new Error("graph offline"), "fallback")).toEqual({
      error: "graph offline",
    });
    expect(studioGraphFailureState("bad", "fallback", { clearBusy: true })).toEqual({
      error: "fallback",
      isSimulating: false,
    });
  });
});

describe("shared seed to graph seed domain", () => {
  it.each([0, 42, 4294967295, 0n, 42n, 4294967295n])("retains the exact uint32 graph seed %s", (seed) => {
    expect(studioGraphRequest([], [], 20, 0.1, seed).seed).toBe(Number(seed));
  });
  it.each([-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 32, -1n, 2n ** 32n, 9223372036854775807n, "42"])("refuses unsupported graph seed %s without clipping it", (seed) => {
    expect(() => studioGraphRequest([], [], 20, 0.1, seed)).toThrow("Network graph seed");
  });
});
