// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — reading the registered hardware of a running service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:net";
import { afterAll, beforeAll, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { fetchHardwareCatalogue } from "./client";
import { setStudioAuthToken } from "./http";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.interceptor;
/** The path and the credential of every request. */
const sent: (string | null)[][] = [];
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer(crypto.randomUUID());
  // Observe only: the request passes unchanged.
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      sent.push([new URL(request.url).pathname, request.headers.get("authorization")]);
      return Promise.resolve();
    },
  };
}, 120_000);

afterAll(async () => {
  setStudioAuthToken(null);
  settings.interceptor = original;
  await server?.stop();
});

it("asks as the person who is signed in, and says so when nobody answers", async () => {
  dom.happyDOM.setURL(server?.origin ?? "");
  const everyone = await fetchHardwareCatalogue();
  expect(everyone).toMatchObject({ schema_version: "studio.hardware-catalogue.v1" });
  expect(everyone.entries.length).toBeGreaterThan(0);
  setStudioAuthToken("a-session");
  expect(await fetchHardwareCatalogue()).toEqual(everyone);
  expect(sent).toEqual([["/api/hardware/catalogue", null], ["/api/hardware/catalogue", "Bearer a-session"]]);

  // No catalogue is not an empty catalogue.
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("The listener has no port.");
  listener.close();
  await once(listener, "close");
  dom.happyDOM.setURL(`http://127.0.0.1:${String(address.port)}`);
  await expect(fetchHardwareCatalogue()).rejects.toThrow();
}, 60_000);
