// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio state changes from the live compiler and circuit comparison
// @vitest-environment happy-dom

import { createHash } from "node:crypto";
import type { Window } from "happy-dom";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  buildIR, compileModelVerilog, compileVerilog, cosimModelVerilog, emitSV, emitSVDirect, verifyIR,
} from "./api/compilerApi";
import { StudioRequestError } from "./api/http";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import {
  compilerErrorState,
  compilerConfigurationInvalidatedState,
  compilerCosimInvalidatedState,
  compilerCosimLoadedState,
  compilerFailureState,
  compilerIRLoadedState,
  compilerRunStartState,
  compilerSVDirectLoadedState,
  compilerSVLoadedState,
  compilerVerilogLoadedState,
} from "./compilerStoreState";
import { defaultEquationIrConfiguration, equationIrRequest } from "./equationIrConfig";
import { canonicalSealText } from "./evidenceSeal";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const previous = { url: dom.location.href, headers: settings.requestHeaders };
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
    headers: { "sec-fetch-site": "same-origin" },
  }];
});

afterAll(async () => {
  settings.requestHeaders = previous.headers;
  dom.happyDOM.setURL(previous.url);
  await server?.stop();
});

const membrane = {
  equations: ["dv/dt = -(v - E_L) / tau_m + I / C"], init: { v: -65 },
  params: { C: 1, E_L: -65, tau_m: 10 }, threshold: "v > -50", reset: "v = -65",
};

describe("Studio compiler state", () => {
  it("reports mode errors, compilation in progress and each supported failure shape", () => {
    expect(compilerErrorState("IR build requires ODE mode")).toEqual({
      error: "IR build requires ODE mode",
    });
    expect(compilerRunStartState("verilog")).toEqual({
      activeTab: "verilog",
      busyWith: "Compilation",
      error: null,
      isSimulating: true,
    });
    expect(compilerRunStartState("ir")).toEqual({
      activeTab: "ir",
      busyWith: "Compilation",
      error: null,
      isSimulating: true,
    });
    expect(compilerFailureState(new Error("compiler unavailable"))).toEqual({
      error: "compiler unavailable",
      isSimulating: false,
    });
    expect(compilerFailureState(new Error())).toEqual({ error: "The failure has no printable description.", isSimulating: false });
    expect(compilerFailureState("compiler disconnected")).toEqual({
      error: "compiler disconnected", isSimulating: false,
    });
  });

  it("keeps the service's actual refusal of an empty graph", async () => {
    const refusal: unknown = await verifyIR("").catch((error: unknown) => error);
    expect(refusal).toBeInstanceOf(StudioRequestError);
    if (!(refusal instanceof StudioRequestError)) throw new Error("Expected a refused IR request");
    expect(refusal.status).toBe(422);
    expect(refusal.message).toMatch(/ir_text/);
    expect(compilerFailureState(refusal)).toEqual({ error: refusal.message, isSimulating: false });
  });

  it("pairs the submitted equations with their generated RTL and its checksum", async () => {
    const replay = { route: "/api/compile" as const, body: membrane };
    const response = await compileVerilog(replay.body);
    expect(response.compile_traceability.source_payload).toMatchObject(membrane);
    expect(response.verilog).toContain("module " + response.module_name);
    expect(response.compile_traceability.output.rtl_sha256)
      .toBe(createHash("sha256").update(response.verilog).digest("hex"));
    const { numeric_contract: contract, ...earlierResponse } = response;
    expect(contract?.q_format).toBe("Q8.8");
    expect(contract?.arithmetic_analysis?.verdict).toBe("proven_fit");
    const loaded = compilerVerilogLoadedState(response, replay);
    expect(loaded).toEqual({
      compileTraceability: response.compile_traceability,
      compiledRtlReplay: replay,
      compiledNumericContract: contract,
      isSimulating: false,
      verilogSrc: response.verilog,
    });

    // Earlier equation jobs stored the same RTL and checksum without numeric_contract.
    const restored = { ...loaded, ...compilerVerilogLoadedState(earlierResponse, replay) };
    expect(restored.compiledNumericContract).toBeNull();
    expect(restored.verilogSrc).toBe(response.verilog);
    expect(restored.compileTraceability).toEqual(response.compile_traceability);
  });

  it("refuses a successful compile or comparison for the other function implementation", async () => {
    const tables = {
      model_name: "AdExNeuron", integrator: "euler", q_format: "Q16.16", params: {},
      function_lowering: "lut-v1" as const,
    };
    const units = { ...tables, function_lowering: "v2" as const };
    const replay = { route: "/api/models/compile" as const, body: units };
    const earlier = await compileModelVerilog(tables);
    const requested = await compileModelVerilog(units);
    const compared = await cosimModelVerilog({ ...tables, current: 10, n_steps: 32 });
    expect(compared.bit_exact).toBe(true);
    expect(compared.rtl.source_sha256).toBe(earlier.compile_traceability.output.rtl_sha256);
    expect(earlier.verilog).not.toBe(requested.verilog);
    expect(compilerVerilogLoadedState(requested, replay).verilogSrc).toBe(requested.verilog);
    expect(compilerCosimLoadedState(compared, tables).cosimResult).toBe(compared);
    expect(() => compilerVerilogLoadedState(earlier, replay)).toThrow(/did not confirm.*v2/);
    expect(() => compilerCosimLoadedState(compared, units)).toThrow(/did not confirm.*v2/);

    // Keep the service's actual documents but mix the contracts or the compile records.
    const mixed = { ...compared, configuration: {
      ...compared.configuration, numeric_contract: requested.compile_configuration?.numeric_contract,
    } };
    expect(() => compilerCosimLoadedState(mixed, tables)).toThrow(/did not confirm.*lut-v1/);
    const stale = { ...requested, compile_traceability: earlier.compile_traceability };
    expect(() => compilerVerilogLoadedState(stale, replay)).toThrow(/record does not confirm.*v2/);

    // The earlier service returned a numeric contract without recording the choice.
    const { function_lowering, ...older } = compared.configuration;
    expect(function_lowering).toBe("lut-v1");
    expect(() => compilerCosimLoadedState({ ...compared, configuration: older }, tables))
      .toThrow(/Check the Studio service version/);
    const source = requested.compile_traceability.source_payload;
    if (!("function_lowering" in source)) throw new Error("Missing catalogue function choice");
    const { function_lowering: choice, ...unsignedChoice } = source;
    expect(choice).toBe("v2");
    const record = { ...requested.compile_traceability, source_payload: unsignedChoice };
    expect(() => compilerVerilogLoadedState({ ...requested, compile_traceability: record }, replay))
      .toThrow(/record does not confirm.*v2/);
  });

  it("loads the measurements of the circuit whose signals were compared and clears stale evidence", async () => {
    const model = {
      model_name: "AdaptiveThresholdIFNeuron", integrator: "map", q_format: "Q8.8", params: {},
    };
    const compiled = await compileModelVerilog(model);
    const replay = { route: "/api/models/compile" as const, body: model };
    const loaded = compilerVerilogLoadedState(compiled, replay);
    const report = await cosimModelVerilog({ ...model, current: 10, n_steps: 128 });
    expect(loaded.compiledNumericContract?.q_format).toBe("Q8.8");
    expect(loaded.compiledNumericContract).toEqual(report.configuration.numeric_contract);
    expect(loaded.compiledRtlReplay).toEqual(replay);
    expect(report.rtl.source_sha256).toBe(createHash("sha256").update(loaded.verilogSrc).digest("hex"));
    expect(report.sample_count).toBe(128);
    expect(report.bit_exact).toBe(true);
    expect(report.first_mismatch).toBeNull();
    expect(report.rtl.trace_sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(report.rtl.trace_sha256).toBe(report.reference.trace_sha256);
    expect(report.stress?.bit_exact).toBe(true);
    expect(report.stress?.rtl_trace_sha256).toBe(report.stress?.reference_trace_sha256);
    expect(compilerCosimLoadedState(report, model)).toEqual({
      cosimResult: report,
      isSimulating: false,
    });
    expect(compilerCosimInvalidatedState(false)).toEqual({ cosimResult: null });
    expect(compilerCosimInvalidatedState(true)).toEqual({ cosimResult: null,
      synthResult: null, multiTargetResult: null,
      latestSynthesisJobId: null, latestMultiTargetSynthesisJobId: null });
    expect(compilerConfigurationInvalidatedState()).toEqual({
      irResult: null, irRequestKey: null,
      svSource: "",
      irText: "",
      irErrors: [],
      compileEvidenceBundle: null,
      compileEvidenceBundleError: null,
      compileTraceability: null,
      compiledRtlReplay: null,
      compiledNumericContract: null,
      cosimResult: null,
      latestMultiTargetSynthesisJobId: null,
      latestSynthesisJobId: null,
      multiTargetResult: null,
      synthEstimate: null,
      synthResult: null,
      synthesisEvidenceBundle: null,
      synthesisEvidenceBundleError: null,
      verilogSrc: "",
    });
  });

  it("keeps the diagnostic of a reserved clock port in a standalone graph", async () => {
    const graph = 'sc.graph @clock_input {\n  %0 = sc.input "clk" : bool\n  sc.output "drive" %0\n}\n';
    const key = canonicalSealText({ ir_text: graph });
    const irResponse = await verifyIR(graph);
    expect(irResponse.ir_text).toBe(graph);
    expect(irResponse.source_present).toBe(false);
    expect(irResponse.valid).toBe(false);
    expect(irResponse.errors.join(" ")).toMatch(/reserved.*clk/);
    expect(compilerIRLoadedState(irResponse, key)).toEqual({
      irResult: irResponse,
      irRequestKey: key,
      irErrors: irResponse.errors,
      irText: irResponse.ir_text,
      isSimulating: false,
    });
  });

  it("rejects a changed graph and emits the original graph after source replay", async () => {
    const request = equationIrRequest({
      equations: ["dv/dt = I"], threshold: "", reset: "", dt: 0.5, odeInit: { v: 0 },
      odeParams: {}, equationIrConfig: defaultEquationIrConfiguration(),
    });
    const key = canonicalSealText(request);
    const built = await buildIR(request);
    expect(built.valid).toBe(true);
    expect(built.ir_text).toContain('sc.input "I_t"');
    const loaded = compilerIRLoadedState(built, key);
    expect(loaded.irRequestKey).toBe(key);
    expect(loaded.irText).toBe(built.ir_text);
    expect(loaded.irErrors).toEqual([]);
    const edited = loaded.irText.replace('sc.input "I_t"', 'sc.input "clk"');
    const refused: unknown = await verifyIR(edited).catch((error: unknown) => error);
    expect(refused).toBeInstanceOf(StudioRequestError);
    expect(refused).toMatchObject({
      status: 422, detail: { stage: "structure", code: "invalid_input" },
    });
    const svResponse = await emitSV(loaded.irText);
    expect(svResponse.source_replay).toBe("passed");
    expect(svResponse.source_sha256).toBe(built.source_sha256);
    expect(svResponse.systemverilog).toContain("module sc_equation_neuron");
    expect(compilerSVLoadedState(svResponse)).toEqual({ svSource: svResponse.systemverilog });
  });

  it("keeps the direct SystemVerilog and IR together without a stale model measurement", async () => {
    const response = await emitSVDirect({ ...membrane, module_name: "membrane_direct" });
    expect(response.verilog).toContain("module membrane_direct");
    expect(response.ir_repr.trim()).not.toBe("");
    expect(response.compile_traceability.output.rtl_sha256)
      .toBe(createHash("sha256").update(response.verilog).digest("hex"));
    expect(compilerSVDirectLoadedState(response)).toEqual({
      irResult: null, irRequestKey: null,
      compileTraceability: response.compile_traceability,
      compiledRtlReplay: null,
      compiledNumericContract: null,
      irText: response.ir_repr,
      isSimulating: false,
      svSource: response.verilog,
    });
  });
});
