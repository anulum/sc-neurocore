// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Saved compiler option migration

import { beforeAll, describe, expect, it } from "vitest";
import { startCandidateTestServer } from "./candidateTestServer";
import type { ModelDetail } from "./api/types";
import { readModelCompilerChoices, restoreModelCompilerChoices, snapshotModelCompilerChoices } from "./modelCompilerPersistence";

let adex: ModelDetail;
let uncompiled: ModelDetail;
let noFormat: ModelDetail;

beforeAll(async () => {
  const server = await startCandidateTestServer();
  try {
    const read = async (model: string) => {
      const response = await fetch(`${server.origin}/api/models/${model}`, {
        headers: { "sec-fetch-site": "none" },
      });
      expect(response.status, model).toBe(200);
      return await response.json() as ModelDetail;
    };
    adex = await read("AdExNeuron");
    uncompiled = await read("ATypeKNeuron");
    noFormat = await read("SCClippedRationalRecoveryMapNeuron");
  } finally {
    await server.stop();
  }
});

describe("catalogue compiler options in saved workspaces", () => {
  it("uses the restored catalogue defaults only for fields absent from the document", () => {
    expect(restoreModelCompilerChoices({}, adex, "model")).toEqual({
      modelFunctionLowering: "v2", modelIntegrator: "euler", modelQFormat: "Q16.16",
      modelCompilerNotice: "This saved workspace used the current catalogue defaults for integrator euler and Q-format Q16.16. No function choice was saved. Studio selected v2. Choose lut-v1 to reproduce an older table circuit.",
    });
    expect(restoreModelCompilerChoices({ modelIntegrator: "rk4" }, adex, "model")).toEqual({
      modelFunctionLowering: "v2", modelIntegrator: "rk4", modelQFormat: "Q16.16",
      modelCompilerNotice: "This saved workspace used the current catalogue defaults for Q-format Q16.16. No function choice was saved. Studio selected v2. Choose lut-v1 to reproduce an older table circuit.",
    });
  });

  it("preserves unavailable authored values for the compiler admission check", () => {
    const authored = { modelFunctionLowering: "future", modelIntegrator: "historical", modelQFormat: "Q8.8" };
    expect(restoreModelCompilerChoices(readModelCompilerChoices({ ...snapshotModelCompilerChoices(authored) }), adex, "model"))
      .toEqual({ ...authored, modelCompilerNotice: null });
  });

  it("keeps the existing precision default for ODE and catalogue models without an RTL path", () => {
    expect(restoreModelCompilerChoices({}, null, "ode")).toEqual({
      modelFunctionLowering: "", modelIntegrator: "", modelQFormat: "Q8.8", modelCompilerNotice: null,
    });
    expect(restoreModelCompilerChoices({}, uncompiled, "model"))
      .toEqual({ modelFunctionLowering: "", modelIntegrator: uncompiled.integration_method, modelQFormat: "Q8.8", modelCompilerNotice: null });
    expect(snapshotModelCompilerChoices(restoreModelCompilerChoices({}, null, "model"))).toEqual({});
    expect(restoreModelCompilerChoices({}, noFormat, "model"))
      .toMatchObject({ modelFunctionLowering: "v2", modelIntegrator: "map", modelQFormat: "" });
  });

  it.each(["", " v2", "lut-v1 ", 2, null])("refuses a damaged saved function choice %j", (value) => {
    expect(() => readModelCompilerChoices({ modelFunctionLowering: value }))
      .toThrow("Saved RTL function lowering must be a non-empty option.");
  });

  it.each(["", " euler", 2, null])("refuses a damaged explicit compiler choice %j", (value) => {
    expect(() => readModelCompilerChoices({ modelIntegrator: value })).toThrow("Saved RTL integrator must be a non-empty option.");
  });
});
