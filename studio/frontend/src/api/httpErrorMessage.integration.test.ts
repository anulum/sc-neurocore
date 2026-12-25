// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio requests of a refused shape, on the live service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { submitAnalysisJob } from "./analysisApi";
import { StudioRequestError, compileModelVerilog, simulateModel, simulateODE } from "./client";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  // The header a browser sends by itself with a page's own requests.
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = headers;
  await server?.stop();
});

/**
 * The error a request fails with.
 *
 * @param request - The request.
 * @returns The error.
 */
async function refusalOf(request: Promise<unknown>): Promise<StudioRequestError> {
  const error: unknown = await request.then(() => null, (reason: unknown) => reason);
  if (!(error instanceof StudioRequestError)) throw new Error("The service did not refuse the request.");
  return error;
}

describe("a request the service refuses for its shape", () => {
  it("is refused with every field that is wrong and what is wrong with it", async () => {
    const refusal = await refusalOf(simulateODE({ equations: ["dv/dt = -v"], dt: 0, duration: -5 }));
    expect(refusal.status).toBe(422);
    expect(refusal.message.split("; ").sort()).toEqual([
      "dt: Input should be greater than 0", "duration: Input should be greater than 0",
    ]);
  });

  it("names the place inside a field", async () => {
    const refusal = await refusalOf(compileModelVerilog({
      model_name: "LapicqueNeuron", params: { tau: Number.NaN }, integrator: "exp_euler", q_format: "Q8.8",
    }));
    expect(refusal.message).toBe("params.tau: Input should be a valid number");
  });
});

describe("a request the service refuses for a value", () => {
  const model = { model_name: "AdExNeuron", current: 0, duration: 20, dt: 0.1 };
  const equations = { equations: ["dv/dt = -v"], init: { v: 0 }, current: 0, duration: 20, dt: 0.1 };

  it("names the field beside the reason, in a run and in a job alike", async () => {
    const params = { nonsense: 1 };
    expect((await refusalOf(simulateModel({ ...model, params }))).message).toBe("params.nonsense: unknown parameter");
    const job = await refusalOf(submitAnalysisJob({ analysis: "fi_curve", payload: { ...model, params, i_min: 0, i_max: 1, i_steps: 2 } }));
    expect(job.message).toBe("params.nonsense: unknown parameter");
  });

  it("names a model that it does not have", async () => {
    expect((await refusalOf(simulateModel({ ...model, model_name: "NoSuchNeuron", params: {} }))).message).toBe("NoSuchNeuron: unknown model");
  });

  it("does not say the field twice when the reason names it", async () => {
    const refusal = await refusalOf(simulateODE({ ...equations, threshold: "v > 1", reset: "v -= 15" }));
    expect(refusal.message).toMatch(/^Cannot parse reset: 'v -= 15'/);
  });
});
