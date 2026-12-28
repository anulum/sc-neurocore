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

import { candidateWorkers, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { hostTime } from "../hostTime";
import { createStudioEvidenceBundle, fetchStudioJobs } from "./adminApi";
import { submitAnalysisJob } from "./analysisApi";
import { compileVerilog } from "./compilerApi";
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
});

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

  it("says which record of a list cannot go into a bundle of evidence", async () => {
    const run: Record<string, unknown> = { ...await simulateODE(equations) };
    const refusal = await refusalOf(createStudioEvidenceBundle({
      audit_limit: 1, analysis_results: [], command_replay: null, default_flow_attestations: [], default_flow_runs: [], include_audit: false,
      job_ids: [], model_scan_results: [], project_name: null, simulation_results: [run, { states: run.states }],
      weight_restore_results: [], weight_restore_attach_results: [],
    }));
    const { reason } = refusal.detail as { reason: string };
    expect(refusal.detail).toMatchObject({ field: "simulation_results", index: 1 });
    expect(refusal.message).toBe(`simulation results, record 2: ${reason}`);
  });
});

describe("work that fails on the service", () => {
  it("is said with the number of its job", async () => {
    const before = await candidateWorkers(server);
    const failure = refusalOf(compileVerilog({ equations: ["dv/dt = I"] }));
    // The system ends the process that compiles, as it does when it runs out of memory.
    let own: number[] = [];
    await expect.poll(async () => {
      own = (await candidateWorkers(server)).filter((id) => !before.includes(id));
      return own.length;
    }, { interval: 5, timeout: hostTime(60_000) }).toBeGreaterThan(0);
    own.forEach((id) => process.kill(id, "SIGKILL"));
    const { message, status, detail } = await failure;

    const failed = (await fetchStudioJobs()).jobs.filter((job) => job.status === "failed");
    expect(failed).toHaveLength(1);
    expect(status).toBe(500);
    expect(message).toBe(`${(detail as { message: string }).message} Job ${String(failed[0]?.job_id)}.`);
  });
});
