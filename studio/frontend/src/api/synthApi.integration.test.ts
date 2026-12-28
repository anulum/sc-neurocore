// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the step to silicon on a running service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, beforeAll, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { compileModelVerilog, cosimModelVerilog } from "./compilerApi";
import { StudioRequestError } from "./http";
import { runPnR, runSynthesisTerminal } from "./synthApi";
import type { CompileResponse, ModelCosimReport } from "./types";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
/** A service with the compilers of this computer, and one that finds no tool at all. */
let equipped: CandidateTestServer | undefined, bare: CandidateTestServer | undefined;

beforeAll(async () => {
  [equipped, bare] = await Promise.all([startCandidateTestServer(), startCandidateTestServer(undefined, undefined, "empty")]);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

afterAll(async () => {
  settings.requestHeaders = headers;
  await Promise.all([equipped?.stop(), bare?.stop()]);
});

/**
 * Compile a model that draws random numbers, and compare the result with its reference.
 *
 * @param seed - Where the random numbers start.
 * @returns What was compiled, and the comparison.
 */
async function prepared(seed: number): Promise<{ compiled: CompileResponse; compared: ModelCosimReport }> {
  dom.happyDOM.setURL(equipped?.origin ?? "");
  const model = { model_name: "PoissonNeuron", integrator: "euler", q_format: "Q16.16", params: { seed } };
  const compiled = await compileModelVerilog(model);
  return { compiled, compared: await cosimModelVerilog({ ...model, current: 1, n_steps: 64 }) };
}

it("takes the source, the target and both records to the service unchanged, the seed among them", async () => {
  const { compiled, compared } = await prepared(1234);
  const trace = compiled.compile_traceability;
  expect(trace.source_payload).toMatchObject({ model_name: "PoissonNeuron", rng_seed: 1234 });
  expect(compared.configuration.rng_seed).toBe(1234);

  // The service recomputes the digests of both records and compares their settings before it looks
  // for a tool, so the missing tool is reported only for records that arrived as they were.
  dom.happyDOM.setURL(bare?.origin ?? "");
  const result = await runSynthesisTerminal(compiled.verilog, "ecp5", trace, compared);
  expect(result).toMatchObject({
    target: "ecp5",
    source_chain: {
      model_name: "PoissonNeuron", rtl_sha256: trace.output.rtl_sha256, compile_input_sha256: trace.input_sha256,
      compile_traceability_sha256: trace.traceability_sha256,
    },
  });
  expect(JSON.stringify(result)).toContain("yosys not found");

  // Records of two different seeds belong to two different circuits.
  const other = await prepared(1235);
  dom.happyDOM.setURL(bare?.origin ?? "");
  await expect(runSynthesisTerminal(compiled.verilog, "ecp5", trace, other.compared)).rejects.toBeInstanceOf(StudioRequestError);
  await expect(runSynthesisTerminal(other.compiled.verilog, "ecp5", trace, compared)).rejects.toBeInstanceOf(StudioRequestError);
});

it("places and routes the netlist of an earlier run again, and only one that the service keeps", async () => {
  dom.happyDOM.setURL(equipped?.origin ?? "");
  const model = { model_name: "PerfectIntegratorNeuron", integrator: "map", q_format: "Q8.8", params: { v_threshold: 1 } };
  const compiled = await compileModelVerilog(model);
  const compared = await cosimModelVerilog({ ...model, current: 0.5, n_steps: 64 });
  const run = await runSynthesisTerminal(compiled.verilog, "ice40", compiled.compile_traceability, compared);
  expect([run.success, run.place_and_route?.success], JSON.stringify(run.place_and_route)).toEqual([true, true]);

  const again = await runPnR(`${run.studio_job_receipt?.job_id ?? ""}/synthesis/terminal-netlist.json`, "ice40");
  // The same netlist, the same tool and the same seed: the same critical path.
  expect(again).toMatchObject({ success: true, max_freq_mhz: run.place_and_route?.max_freq_mhz });
  await expect(runPnR("../outside.json", "ice40")).rejects.toBeInstanceOf(StudioRequestError);
});
