// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Saved compiler option migration

import { describe, expect, it } from "vitest";
import type { ModelDetail } from "./api/types";
import { readModelCompilerChoices, restoreModelCompilerChoices, snapshotModelCompilerChoices } from "./modelCompilerPersistence";

const adex = {
  integration_method: "euler",
  compile_configuration: {
    schema_name: "adex", default_integrator: "euler", integrators: ["euler", "rk4"], cosim_integrators: ["euler"],
    q_formats: ["Q16.16"], default_q_format: "Q16.16", numeric_contracts: {},
  },
} satisfies Pick<ModelDetail, "compile_configuration" | "integration_method">;

describe("catalogue compiler options in saved workspaces", () => {
  it("uses the restored catalogue defaults only for fields absent from the document", () => {
    expect(restoreModelCompilerChoices({}, adex, "model")).toEqual({
      modelIntegrator: "euler", modelQFormat: "Q16.16",
      modelCompilerNotice: "This saved workspace used the current catalogue defaults for integrator euler and Q-format Q16.16.",
    });
    expect(restoreModelCompilerChoices({ modelIntegrator: "rk4" }, adex, "model")).toEqual({
      modelIntegrator: "rk4", modelQFormat: "Q16.16",
      modelCompilerNotice: "This saved workspace used the current catalogue defaults for Q-format Q16.16.",
    });
  });

  it("preserves unavailable authored values for the compiler admission check", () => {
    const authored = { modelIntegrator: "historical", modelQFormat: "Q8.8" };
    expect(restoreModelCompilerChoices(readModelCompilerChoices({ ...snapshotModelCompilerChoices(authored) }), adex, "model"))
      .toEqual({ ...authored, modelCompilerNotice: null });
  });

  it("keeps the existing precision default for ODE and catalogue models without an RTL path", () => {
    expect(restoreModelCompilerChoices({}, null, "ode")).toEqual({
      modelIntegrator: "", modelQFormat: "Q8.8", modelCompilerNotice: null,
    });
    expect(restoreModelCompilerChoices({}, { integration_method: "map", compile_configuration: null }, "model"))
      .toEqual({ modelIntegrator: "map", modelQFormat: "Q8.8", modelCompilerNotice: null });
    expect(snapshotModelCompilerChoices(restoreModelCompilerChoices({}, null, "model"))).toEqual({});
    const noFormat = { ...adex, compile_configuration: { ...adex.compile_configuration, default_q_format: null, q_formats: [] } };
    expect(restoreModelCompilerChoices({}, noFormat, "model"))
      .toMatchObject({ modelIntegrator: "euler", modelQFormat: "" });
  });

  it.each(["", " euler", 2, null])("refuses a damaged explicit compiler choice %j", (value) => {
    expect(() => readModelCompilerChoices({ modelIntegrator: value })).toThrow("Saved RTL integrator must be a non-empty option.");
  });
});
