// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio selected-model compile configuration tests

import { beforeAll, describe, expect, it } from "vitest";

import type { CompileResponse, ModelDetail } from "./api/client";
import { startCandidateTestServer } from "./candidateTestServer";
import { modelDetailLoadedState } from "./modelSelectionStoreState";
import { modelCompileRequest, modelCosimRequest, qFormatRefusals } from "./modelCompileConfig";

/**
 * Serve the real numerical contracts for the read-only compiler tests.
 * Stop the server before the suites with their own job stores start.
 */
let lapicque: ModelDetail;
let adaptive: ModelDetail;
let adex: ModelDetail;
let clipped: ModelDetail;
beforeAll(async () => {
  const server = await startCandidateTestServer();
  try {
    const read = async (name: string) => {
      const response = await fetch(`${server.origin}/api/models/${name}`, {
        headers: { "sec-fetch-site": "none" },
      });
      expect(response.status, name).toBe(200);
      const detail = await response.json() as ModelDetail;
      expect(detail.name).toBe(name);
      return detail;
    };
    lapicque = await read("SCLapicqueLIFNeuron");
    adaptive = await read("AdaptiveThresholdIFNeuron");
    adex = await read("AdExNeuron");
    clipped = await read("SCClippedRationalRecoveryMapNeuron");
  } finally {
    await server.stop();
  }
});

describe("modelCompileRequest", () => {
  it("carries the selected configuration and excludes state initials from params", () => {
    expect(modelCompileRequest({
      dt: 1,
      integrator: "exp_euler",
      modelDetail: lapicque,
      modelParams: { tau: 15, v: -1 },
      qFormat: "Q16.16",
      selectedModelName: "SCLapicqueLIFNeuron",
    })).toEqual({
      dt: 1,
      integrator: "exp_euler",
      function_lowering: "v2",
      model_name: "SCLapicqueLIFNeuron",
      params: { v_rest: 0, v_reset: 0, v_threshold: 1, tau: 15, resistance: 1 },
      q_format: "Q16.16",
    });
  });

  it("builds co-simulation stimulus over the exact compile configuration", () => {
    expect(modelCosimRequest({
      dt: 0.1,
      integrator: "map",
      functionLowering: "lut-v1",
      modelDetail: adaptive,
      modelParams: { tau_m: 20, v: 0 },
      qFormat: "Q8.8",
      selectedModelName: "AdaptiveThresholdIFNeuron",
    }, { current: 7.5, nSteps: 64 })).toEqual({
      current: 7.5,
      dt: 0.1,
      integrator: "map",
      model_name: "AdaptiveThresholdIFNeuron",
      n_steps: 64,
      function_lowering: "lut-v1",
      params: { v_rest: -65, v_reset: -65, theta_rest: -50, delta_theta: 5, tau_m: 20, tau_theta: 50 },
      q_format: "Q8.8",
    });

    expect(() => modelCosimRequest({
      dt: 1,
      integrator: "exp_euler",
      modelDetail: lapicque,
      modelParams: { tau: 20 },
      qFormat: "Q8.8",
      selectedModelName: "SCLapicqueLIFNeuron",
    }, { current: 10 })).toThrow("no bit-exact selected-model co-simulation path");
  });

  it("blocks an obsolete function choice for both commands until the reader changes it", () => {
    const saved = {
      dt: adaptive.dt, integrator: "map", modelDetail: adaptive, modelParams: {},
      selectedModelName: adaptive.name, qFormat: "Q8.8", functionLowering: "future",
    };
    const refusal = "Function lowering future is unavailable. Choose v2 or lut-v1.";
    expect(() => modelCompileRequest(saved)).toThrow(refusal);
    expect(() => modelCosimRequest(saved, { current: 3 })).toThrow(refusal);
    const corrected = { ...saved, functionLowering: "v2" };
    expect(modelCompileRequest(corrected).function_lowering).toBe("v2");
    expect(modelCosimRequest(corrected, { current: 3 }).function_lowering).toBe("v2");
  });

  it("fails closed for an unsupported model or configuration", () => {
    expect(() => modelCompileRequest({
      dt: 1, integrator: "", modelDetail: null, modelParams: {}, qFormat: "Q8.8",
      selectedModelName: "",
    })).toThrow("Choose a catalogue model");
    expect(() => modelCompileRequest({
      dt: 1, integrator: "rk4", modelDetail: lapicque, modelParams: {}, qFormat: "Q8.8",
      selectedModelName: "SCLapicqueLIFNeuron",
    })).toThrow("Integrator rk4 is not declared");
  });
});

describe("Q-formats the model does not fit", () => {
  it("lists each refused format with the contract's reason", () => {
    const configuration = adex.compile_configuration;
    expect(configuration && qFormatRefusals(configuration)).toEqual([
      { qFormat: "Q8.8", refusal: "Q8.8 cannot hold this neuron (range [-128.0, 127.99609375], resolution 0.00390625): parameter C=200.0 becomes -56.0" },
    ]);
  });

  it("refuses a format the model does not fit, naming why", () => {
    const input = {
      dt: 1, integrator: "euler", modelParams: {}, selectedModelName: "AdExNeuron",
    };
    expect(() => modelCompileRequest({
      ...input, modelDetail: adex, qFormat: "Q8.8",
    })).toThrow("Q-format Q8.8 is not offered for the selected model. Q8.8 cannot hold this neuron (range [-128.0, 127.99609375], resolution 0.00390625): parameter C=200.0 becomes -56.0");
    expect(() => modelCompileRequest({
      ...input, modelDetail: adex, qFormat: "Q4.12",
    })).toThrow(/^Q-format Q4.12 is not offered for the selected model\.$/);
    expect(modelCompileRequest({
      ...input, modelDetail: adex, qFormat: "",
    }).q_format).toBe("Q16.16");
  });

  it("refuses to compile a model no format can hold instead of guessing one", () => {
    expect(() => modelCompileRequest({
      dt: clipped.dt, integrator: "map", modelDetail: clipped, modelParams: {}, qFormat: "",
      selectedModelName: clipped.name,
    })).toThrow(
      /No Q-format Studio compiles at can hold the selected model\. Q8\.8 cannot hold this neuron .*beta=0\.001 becomes 0\.0.*Q16\.16 cannot hold this neuron .*clip_bound=1000000\.0 becomes 16960\.0/u,
    );
  });
});

describe("selected catalogue clocks against Studio", () => {
  it("compiles an edited Poisson clock without reintroducing its constructor default", async () => {
    const server = await startCandidateTestServer();
    try {
      const headers = { "sec-fetch-site": "none", "content-type": "application/json" };
      const name = "PoissonNeuron";
      const response = await fetch(`${server.origin}/api/models/${name}`, { headers });
      expect(response.ok).toBe(true);
      const selected = modelDetailLoadedState(await response.json() as ModelDetail);
      const input = {
        dt: 0.5, modelDetail: selected.modelDetail, modelParams: selected.modelParams,
        selectedModelName: name, integrator: selected.modelIntegrator, qFormat: selected.modelQFormat,
      };
      const request = modelCompileRequest(input);
      expect(request.params).not.toHaveProperty("dt_ms");
      const compiled = await fetch(`${server.origin}/api/models/compile`, {
        headers, method: "POST", body: JSON.stringify(request),
      });
      const result = await compiled.json() as CompileResponse;
      expect(compiled.status, JSON.stringify(result)).toBe(200);
      expect(result).toMatchObject({ compile_configuration: { model_name: name, dt: 0.5 } });
      expect(result.verilog).toContain("module sc_");
      expect(selected.modelDetail.compile_configuration?.cosim_integrators).toContain(input.integrator);
      const cosim = modelCosimRequest(input, { current: 10 });
      expect(cosim.dt).toBe(0.5);
      expect(cosim.params).not.toHaveProperty("dt_ms");
      const comparison = await fetch(`${server.origin}/api/models/cosim`, {
        headers, method: "POST", body: JSON.stringify(cosim),
      });
      const report: unknown = await comparison.json();
      expect(comparison.status, JSON.stringify(report)).toBe(200);
      expect(report).toMatchObject({ bit_exact: true, sample_count: 128, first_mismatch: null });
    } finally {
      await server.stop();
    }
  });

  it("simulates Aihara at the display interval and compiles its declared recurrence", async () => {
    const server = await startCandidateTestServer();
    try {
      const headers = { "sec-fetch-site": "none", "content-type": "application/json" };
      const name = "AiharaMapNeuron";
      const detailResponse = await fetch(`${server.origin}/api/models/${name}`, { headers });
      expect(detailResponse.status).toBe(200);
      const selected = modelDetailLoadedState(await detailResponse.json() as ModelDetail);
      const input = {
        dt: selected.dt, modelDetail: selected.modelDetail, modelParams: selected.modelParams,
        selectedModelName: name, integrator: selected.modelIntegrator, qFormat: selected.modelQFormat,
      };
      const simulation = await fetch(`${server.origin}/api/models/simulate`, {
        headers, method: "POST",
        body: JSON.stringify({ name, dt: input.dt, params: input.modelParams, duration: 1, current: 0 }),
      });
      expect(await simulation.json()).toMatchObject({ dt: 0.1, n_steps: 10 });
      const request = modelCompileRequest(input);
      const compiled = await fetch(`${server.origin}/api/models/compile`, {
        headers, method: "POST", body: JSON.stringify(request),
      });
      const result = await compiled.json() as CompileResponse;
      expect(compiled.status, JSON.stringify(result)).toBe(200);
      expect(result).toMatchObject({
        compile_configuration: { model_name: name, dt: 1, integrator: "map" },
      });
      expect(result.verilog).toContain("module sc_");
      const cosim = modelCosimRequest({ ...input, integrator: "" }, { current: 0.125 });
      expect(cosim.n_steps).toBe(128);
      const comparison = await fetch(`${server.origin}/api/models/cosim`, {
        headers, method: "POST", body: JSON.stringify(cosim),
      });
      const report: unknown = await comparison.json();
      expect(comparison.status, JSON.stringify(report)).toBe(200);
      expect(report).toMatchObject({ bit_exact: true, sample_count: 128, first_mismatch: null });
      expect(modelCompileRequest({ ...input, dt: 0.25 }).dt).toBe(0.25);
    } finally {
      await server.stop();
    }
  });

  it("explains a missing executable schema for the selected catalogue model", async () => {
    const server = await startCandidateTestServer();
    try {
      const selectedModelName = "ATypeKNeuron";
      const response = await fetch(`${server.origin}/api/models/${selectedModelName}`, {
        headers: { "sec-fetch-site": "none" },
      });
      expect(response.status).toBe(200);
      const modelDetail = await response.json() as ModelDetail;
      expect(() => modelCompileRequest({
        selectedModelName, modelDetail, dt: modelDetail.dt, modelParams: {}, integrator: "", qFormat: "",
      })).toThrow("no canonical schema-backed RTL path");
    } finally {
      await server.stop();
    }
  });
});
