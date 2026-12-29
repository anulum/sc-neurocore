// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio answers about another training run than the one asked for

// @vitest-environment happy-dom

import { createServer, request as httpRequest } from "node:http";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchTrainingJobs, fetchTrainingStatus, startTraining } from "../api/client";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { parseStudioJson } from "../studioJson";
import { trainingRequestBody } from "../trainingRequest";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const originalHeaders = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The address of the live service. */
let origin = "";
/** Two finished runs: the one the page asks about, and the one the service comes to answer about. */
let asked = "", other = "";

/**
 * Stand a proxy between the page and the service that sends a request on for something else.
 *
 * The page's request is changed on its way; the answer is the service's own, to the byte.
 *
 * @param from - What the page writes in the path or the body of its request.
 * @param to - What the service reads in its place.
 * @returns The proxy's address, every answer it has passed on, and how to take it away.
 */
async function misdirect(from: string, to: string): Promise<{ origin: string; answers: unknown[]; close: () => Promise<void> }> {
  const answers: unknown[] = [];
  const proxy = createServer((incoming, outgoing) => {
    const parts: Buffer[] = [];
    incoming.on("data", (part: Buffer) => { parts.push(part); });
    incoming.on("end", () => {
      const body = Buffer.concat(parts).toString("utf8").replace(from, to);
      const length = body === "" ? {} : { "content-length": String(Buffer.byteLength(body)) };
      const onward = httpRequest(`${origin}${(incoming.url ?? "").replace(from, to)}`, { method: incoming.method,
        headers: { ...incoming.headers, ...length, host: new URL(origin).host, origin } }, (reply) => {
        const said: Buffer[] = [];
        reply.on("data", (part: Buffer) => { said.push(part); });
        reply.on("end", () => {
          const answer = Buffer.concat(said);
          answers.push(parseStudioJson(answer.toString("utf8")));
          outgoing.writeHead(reply.statusCode ?? 0, reply.headers).end(answer);
        });
      });
      onward.end(body);
    });
  });
  await new Promise<void>((resolve) => { proxy.listen(0, "127.0.0.1", resolve); });
  const address = proxy.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  return { origin: `http://127.0.0.1:${String(address.port)}`, answers,
    close: async () => { await new Promise((resolve) => { proxy.close(resolve); proxy.closeAllConnections(); }); } };
}

beforeAll(async () => {
  server = await startCandidateTestServer();
  origin = server.origin;
  dom.happyDOM.setURL(origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  const settled = trainingRequestBody({ ...initial.trainingConfig, epochs: 1 });
  asked = (await startTraining(settled)).job_id;
  other = (await startTraining(settled)).job_id;
  for (const job of [asked, other]) {
    await jobReaches(() => fetchTrainingStatus(job), "completed");
  }
});

beforeEach(async () => {
  dom.happyDOM.setURL(origin);
  await get().loadTrainingJobs();
  await get().selectTrainingJob(asked);
  // Selection can update the inventory itself. Wait for the actual epoch and
  // the final list read before comparing the whole page across a refusal.
  const selected = get().trainingJobs;
  await expect.poll(() => get().trainingEpochs.map((row) => row.epoch)).toEqual([0]);
  await expect.poll(() => get().trainingJobs !== selected && !get().trainingJobsLoading).toBe(true);
  await dom.happyDOM.waitUntilComplete();
  get().setTrainingConfig("epochs", 1);
  expect(get()).toMatchObject({ trainingJobId: asked, trainingStatus: "completed", trainingJobsError: null, error: null });
});

afterEach(() => { dom.happyDOM.setURL(origin); useStudioStore.setState(initial, true); });

afterAll(async () => {
  // The run from the weights of the other one has been started, though the page does not follow it.
  while ((await fetchTrainingJobs()).some((job) => job.status === "running")) await new Promise((resolve) => { setTimeout(resolve, 250); });
  settings.requestHeaders = originalHeaders;
  await server?.stop();
});

describe("an answer on another run than the one asked for", () => {
  /**
   * Send what the page asks for on for something else, and see that the page says why it does not take the answer.
   *
   * @param from - What the page writes.
   * @param to - What the service reads in its place.
   * @param action - What the reader does.
   * @param answer - What the service answers.
   * @param told - Where the page says why, and what.
   */
  async function expectRefused(from: string, to: string, action: () => Promise<void>, answer: unknown, told: object): Promise<void> {
    const before = get();
    const proxy = await misdirect(from, to);
    try {
      dom.happyDOM.setURL(proxy.origin);
      await action();
      // The run on screen, the list and everything read of them stay, and the reader is told why.
      expect(get()).toEqual({ ...before, ...told });
      await dom.happyDOM.waitUntilComplete();
      // Nothing more was asked of the service, and nothing more was shown.
      expect(proxy.answers).toEqual([answer]);
      expect(get()).toEqual({ ...before, ...told });
    } finally { dom.happyDOM.setURL(origin); await proxy.close(); }
  }

  it("is not shown as the state of the run chosen", async () => {
    await expectRefused(`/status/${asked}`, `/status/${other}`, () => get().selectTrainingJob(asked),
      expect.objectContaining({ job_id: other, status: "completed" }), { trainingJobsError: "Selected training job status is invalid" });
  });

  it("is not shown as the end of the run to be stopped", async () => {
    await expectRefused(asked, other, () => get().stopTraining(),
      expect.objectContaining({ job_id: other, status: "completed" }), { error: "Training stop outcome is invalid" });
  });

  it("is not followed as a run from its weights", async () => {
    await expectRefused(asked, other, () => get().attachTrainingWeights(),
      expect.objectContaining({ source_job_id: other, status: "running", mode: "warm_start" }),
      { error: "Training attachment response does not identify the requested operation" });
  });

  it("is not shown as the list of runs when it lists something else", async () => {
    await expectRefused("/training/jobs", "/training/surrogates", () => get().loadTrainingJobs(),
      expect.arrayContaining([expect.objectContaining({ name: "atan_surrogate" })]), { trainingJobsError: "Training job list contains an invalid record" });
  });
});
