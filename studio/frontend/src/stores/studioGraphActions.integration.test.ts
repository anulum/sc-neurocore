// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The network's editing actions on the live service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;

let server: CandidateTestServer | undefined;
/** The requests the page has sent, by method and address. */
const requests: string[] = [];
/** The answers to keep from the page, by request. */
const holds = new Map<string, { arrived: () => void; gate: Promise<void> }>();
/** Lets every kept answer through; called again after each case, so a failed one leaves none behind. */
const releases: (() => void)[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  const lineOf = (request: { method: string; url: string }) => `${request.method} ${new URL(request.url).pathname}`;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(lineOf(request));
      return Promise.resolve(undefined);
    },
    afterAsyncResponse: async ({ request }) => {
      const held = holds.get(lineOf(request));
      if (held === undefined) return;
      holds.delete(lineOf(request));
      held.arrived();
      await held.gate;
    },
  };
}, 90_000);

beforeEach(() => { requests.length = 0; });
afterEach(async () => {
  for (const release of releases.splice(0)) release();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
});
afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Keep the next answer to a request from the page.
 *
 * @param line - The request's method and address.
 * @returns How to wait until the service has answered, and how to let the answer through.
 */
function holdAnswer(line: string): { answered: Promise<void>; release: () => void } {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  const answered = new Promise<void>((resolve) => { holds.set(line, { arrived: resolve, gate }); });
  return { answered, release };
}

/**
 * Add one population of each given model.
 *
 * @param models - Names from the catalogue, or any other.
 * @returns The populations' identities, in the same order.
 */
async function populationsOf(...models: string[]): Promise<string[]> {
  for (const model of models) {
    await get().addPopulation("excitatory");
    const id = get().graphPopulations.at(-1)?.id;
    if (id === undefined) throw new Error(`No population: ${String(get().error)}`);
    get().updatePopulation(id, { model });
  }
  return get().graphPopulations.map((population) => population.id);
}

const contractOf = (model: string) => `GET /api/graph/models/${model}`;
const shown = () => get().populationModelContract?.model ?? null;
/**
 * Wait until the editor holds a model's contract.
 *
 * @param model - The model.
 */
const shows = (model: string) => expect.poll(shown, { timeout: 30_000, interval: 10 }).toBe(model);

describe("the contract of the selected population's model", () => {
  const [SLOW, FAST, UNKNOWN] = ["AdExNeuron", "AdaptiveThresholdIFNeuron", "NoSuchNeuron"] as const;

  it("stays with the population selected last when an earlier answer arrives after it", async () => {
    const [slow = "", fast = ""] = await populationsOf(SLOW, FAST);
    const answer = holdAnswer(contractOf(SLOW));
    get().selectPopulation(slow);
    await answer.answered;
    get().selectPopulation(fast);
    await shows(FAST);
    answer.release();
    await dom.happyDOM.waitUntilComplete();
    expect(shown()).toBe(FAST);
  }, 60_000);

  it("stays when the reader has gone back to the model already shown", async () => {
    const [slow = "", fast = ""] = await populationsOf(SLOW, FAST);
    get().selectPopulation(fast);
    await shows(FAST);
    const answer = holdAnswer(contractOf(SLOW));
    get().selectPopulation(slow);
    await answer.answered;
    get().selectPopulation(fast);
    answer.release();
    await dom.happyDOM.waitUntilComplete();
    expect(shown()).toBe(FAST);
    expect(requests.filter((line) => line === contractOf(FAST))).toHaveLength(1);
  }, 60_000);

  it("does not report an earlier model's refusal over the one shown", async () => {
    const [unknown = "", fast = ""] = await populationsOf(UNKNOWN, FAST);
    const answer = holdAnswer(contractOf(UNKNOWN));
    get().selectPopulation(unknown);
    await answer.answered;
    get().selectPopulation(fast);
    await shows(FAST);
    answer.release();
    await dom.happyDOM.waitUntilComplete();
    expect(shown()).toBe(FAST);
    expect(get().error).toBeNull();
  }, 60_000);

  it("follows a model chosen in the editor, and only for the population it shows", async () => {
    const [edited = "", other = ""] = await populationsOf(SLOW, SLOW);
    get().selectPopulation(edited);
    await shows(SLOW);
    get().updatePopulation(edited, { model: FAST });
    await shows(FAST);
    requests.length = 0;
    get().updatePopulation(edited, { count: 12 });
    get().updatePopulation(other, { model: "AlphaMotorNeuron" });
    await dom.happyDOM.waitUntilComplete();
    expect(requests).toEqual([]);
    expect(shown()).toBe(FAST);
  }, 60_000);

  it("offers no parameters, and says why, when the service knows no such model", async () => {
    const [known = "", unknown = ""] = await populationsOf(FAST, UNKNOWN);
    get().selectPopulation(known);
    await shows(FAST);
    get().selectPopulation(unknown);
    await expect.poll(() => get().error, { timeout: 30_000, interval: 10 }).toMatch(/NoSuchNeuron/);
    expect(shown()).toBeNull();
  }, 60_000);
});
