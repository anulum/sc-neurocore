// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Population adds made before the first answer, against the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const ROUTE = "/api/graph/population";
let server: CandidateTestServer | undefined;
let gone: CandidateTestServer | undefined;

/** Each population add the page sends, with its body; recorded as it leaves. */
const sent: { origin: string; label: string; x: number }[] = [];
/** Holds the live service's answer to the next add until the test lets it through; the answer is never changed. */
let answerGate: { arrived: () => void; gate: Promise<void> } | null = null;
/** Holds an add addressed to the stopped service before it leaves, so the test can point the page back first. */
let departureGate: { arrived: () => void; gate: Promise<void> } | null = null;
/** Lets every held add through; called again after each test, so a failed assertion cannot leave one held. */
const releases: (() => void)[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  gone = await startCandidateTestServer();
  await gone.stop();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const url = new URL(request.url);
      if (request.method !== "POST" || url.pathname !== ROUTE) return;
      const body = parseStudioJson(await request.clone().text());
      if (typeof body !== "object" || body === null || !("label" in body) || !("x" in body)) throw new Error("Unexpected add body.");
      sent.push({ origin: url.origin, label: String(body.label), x: Number(body.x) });
      const held = departureGate;
      if (held !== null && url.origin === gone?.origin) {
        departureGate = null;
        held.arrived();
        await held.gate;
      }
    },
    afterAsyncResponse: async ({ request }) => {
      const held = answerGate;
      if (held === null || new URL(request.url).pathname !== ROUTE) return;
      answerGate = null;
      held.arrived();
      await held.gate;
    },
  };
}, 120_000);

beforeEach(() => {
  sent.length = 0;
  dom.happyDOM.setURL(server?.origin ?? "");
});

afterEach(async () => {
  for (const release of releases.splice(0)) release();
  answerGate = null;
  departureGate = null;
  dom.happyDOM.setURL(server?.origin ?? "");
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * A gate the interceptor waits at, and how to open it.
 *
 * @returns The gate, a promise that settles when a request reaches it, and its release.
 */
function gate() {
  let arrived!: () => void;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  let release!: () => void;
  const opened = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  return { held: { arrived, gate: opened }, reached, release };
}

describe("Studio population adds", () => {
  it("gives two adds made before the first answer their own labels and positions", async () => {
    const first = gate();
    answerGate = first.held;
    const adding = get().addPopulation("excitatory");
    const second = get().addPopulation("excitatory");
    await first.reached;
    // The second add waits for the first answer: had it not, it would have left with the first.
    expect(sent).toHaveLength(1);
    first.release();
    await Promise.all([adding, second]);
    expect(sent.map((add) => add.label)).toStrictEqual(["Exc 0", "Exc 1"]);
    expect(sent.map((add) => add.x)).toStrictEqual([100, 300]);
    expect(get().graphPopulations.map((population) => population.label)).toStrictEqual(["Exc 0", "Exc 1"]);
    expect(get().error).toBeNull();
  }, 60_000);

  it("does not spend a label on an add that fails", async () => {
    const departure = gate();
    departureGate = departure.held;
    dom.happyDOM.setURL(gone?.origin ?? "");
    const failing = get().addPopulation("inhibitory");
    await departure.reached;
    const next = get().addPopulation("inhibitory");
    // Point the page back at the live service before the failing add leaves, so only that one fails.
    dom.happyDOM.setURL(server?.origin ?? "");
    departure.release();
    await Promise.all([failing, next]);
    expect(sent.map((add) => [add.origin === gone?.origin ? "stopped" : "live", add.label])).toStrictEqual([
      ["stopped", "Inh 0"], ["live", "Inh 0"],
    ]);
    expect(get().graphPopulations.map((population) => population.label)).toStrictEqual(["Inh 0"]);
  }, 60_000);
});
