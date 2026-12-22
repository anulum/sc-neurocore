// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The training actions on the live Studio service

// @vitest-environment happy-dom

import { createServer } from "node:net";

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const originalHeaders = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";

beforeAll(async () => {
  const listener = createServer();
  await new Promise<void>((resolve) => { listener.listen(0, "127.0.0.1", resolve); });
  const address = listener.address();
  await new Promise((resolve) => { listener.close(resolve); });
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  server = await startCandidateTestServer();
  origin = server.origin;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 90_000);

beforeEach(() => { dom.happyDOM.setURL(origin); });
afterEach(() => { useStudioStore.setState(initial, true); });

afterAll(async () => {
  settings.requestHeaders = originalHeaders;
  await server?.stop();
});

/**
 * What the service itself answers a path with.
 *
 * @param path - The path.
 * @returns The parsed body.
 */
const answer = async (path: string) => parseStudioJson(await (await fetch(`${origin}${path}`)).text());

/**
 * The client's own message for a path nothing answers.
 *
 * @param path - The path.
 * @returns The message.
 */
async function refusal(path: string): Promise<string> {
  try { await fetch(`${gone}${path}`); } catch (error: unknown) { if (error instanceof Error) return error.message; }
  throw new Error(`Something answered ${path}.`);
}

describe.each([
  { action: "loadSurrogates", field: "trainingSurrogates", error: "trainingSurrogatesError", path: "/api/training/surrogates", list: "surrogate functions", known: "atan_surrogate" },
  { action: "loadTargetProfiles", field: "trainingTargetProfiles", error: "trainingTargetProfilesError", path: "/api/training/target-profiles", list: "target profiles", known: "loihi2" },
] as const)("the $list of the training form", ({ action, field, error, path, known }) => {
  it("are those of the service, and stay when a later load fails, which the reader is told", async () => {
    const offered = await answer(path);
    expect(offered).toContainEqual(expect.objectContaining({ name: known }));
    await get()[action]();
    expect(get()[field]).toEqual(offered);
    expect(get()[error]).toBeNull();

    dom.happyDOM.setURL(gone);
    await get()[action]();
    expect(get()[error]).toBe(await refusal(path));
    expect(get().error).toBeNull();
    expect(get()[field]).toEqual(offered);
  });
});
