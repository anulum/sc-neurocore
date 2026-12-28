// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — short model labels stay distinct

import { describe, expect, it } from "vitest";

import { modelLabel, shortModelLabels } from "./modelShortName";

describe("shortModelLabels", () => {
  it("drops a trailing Neuron or Model suffix", () => {
    const labels = shortModelLabels(["AdExNeuron", "WilsonCowanModel", "WongWangUnit"]);
    expect([...labels.values()]).toEqual(["AdEx", "WilsonCowan", "WongWangUnit"]);
  });

  it("keeps the full names of models that would read alike", () => {
    const labels = shortModelLabels(["AstrocyteModel", "AstrocyteNeuron", "AstrocyteLIFNeuron"]);
    expect(labels.get("AstrocyteModel")).toBe("AstrocyteModel");
    expect(labels.get("AstrocyteNeuron")).toBe("AstrocyteNeuron");
    expect(labels.get("AstrocyteLIFNeuron")).toBe("AstrocyteLIF");
  });

  it("keeps a longer name when shortening it would hide a model with its own full label", () => {
    const chain = ["AstrocyteModel", "AstrocyteNeuron", "AstrocyteNeuronModel", "AstrocyteNeuronModelModel"];
    for (const names of [chain, [...chain].reverse()]) {
      const labels = shortModelLabels(names);
      expect([...labels.keys()]).toEqual(names);
      expect([...labels.values()]).toEqual(names);
    }
  });

  it("reserves the label of a model whose entire name is a suffix", () => {
    const names = ["NeuronNeuron", "Neuron", "Model", "ModelNeuron"];
    expect([...shortModelLabels(names).values()]).toEqual(names);
  });

  it("lets another model use a full name that the first one no longer displays", () => {
    const labels = shortModelLabels(["AdExNeuronModel", "AdExNeuron", "AdExNeuron"]);
    expect([...labels]).toEqual([["AdExNeuronModel", "AdExNeuron"], ["AdExNeuron", "AdEx"]]);
  });

  it("keeps an unsuffixed name alongside both suffixed forms", () => {
    const names = ["AdExNeuron", "AdEx", "AdExModel"];
    expect([...shortModelLabels(names).values()]).toEqual(names);
  });

  it("only removes the suffix, never a word inside the name", () => {
    expect(shortModelLabels(["NeuronModelBridge"]).get("NeuronModelBridge")).toBe("NeuronModelBridge");
    expect(shortModelLabels(["ModelNeuron"]).get("ModelNeuron")).toBe("Model");
  });

  it("never shows an empty label", () => {
    expect(shortModelLabels(["Neuron"]).get("Neuron")).toBe("Neuron");
  });

  it("gives every name of its list a label", () => {
    const names = ["AdExNeuron", "AstrocyteModel", "AstrocyteNeuron", "AdExNeuron", "Neuron", "WongWangUnit"];
    const labels = shortModelLabels(names);
    expect(names.filter((name) => !labels.has(name))).toEqual([]);
  });
});

describe("modelLabel", () => {
  const labels = shortModelLabels(["AdExNeuron", "AstrocyteModel", "AstrocyteNeuron"]);

  it("gives the label of a model that has one", () => {
    expect(modelLabel(labels, "AdExNeuron")).toBe("AdEx");
    expect(modelLabel(labels, "AstrocyteModel")).toBe("AstrocyteModel");
  });

  it("gives the full name of a model without a label, never an empty text", () => {
    expect(modelLabel(labels, "WilsonCowanModel")).toBe("WilsonCowanModel");
    expect(modelLabel(shortModelLabels([]), "AdExNeuron")).toBe("AdExNeuron");
  });
});
