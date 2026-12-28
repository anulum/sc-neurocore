// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a catalogue whose metadata could not be checked is not shown as a sound one

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchModelFacets } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { failureText } from "../failureText";
import { useStudioStore } from "../stores/studio";
import ModelBrowser from "./ModelBrowser";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const initial = useStudioStore.getState();
const waiting = { timeout: hostTime(120_000) };
let server: CandidateTestServer | undefined;
/** An address where nobody listens. */
let gone = "";
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  const closed = createServer().listen(0, "127.0.0.1");
  await once(closed, "listening");
  gone = `http://127.0.0.1:${String((closed.address() as AddressInfo).port)}`;
  closed.close();
  await once(closed, "close");
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await dom.happyDOM.waitUntilComplete();
  root.unmount();
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original;
  await server?.stop();
});

const notes = () => Array.from(host.querySelectorAll('[role="alert"]'), (note) => note.textContent);

describe("the health of the catalogue", () => {
  it("is not in doubt when the service answers that every entry reads", async () => {
    dom.happyDOM.setURL(server?.origin ?? "");
    expect((await fetchModelFacets()).invalid_models).toEqual([]);
    root.render(<ModelBrowser />);
    await expect.poll(() => host.querySelectorAll("button.model-row-select").length, waiting).toBeGreaterThan(100);
    await dom.happyDOM.waitUntilComplete();
    expect(notes()).toEqual([]);
  });

  it("is said to be unchecked, with the reason, when it could not be read", async () => {
    dom.happyDOM.setURL(gone);
    const reason = await fetchModelFacets().then(() => "", failureText);
    expect(reason).not.toBe("");
    root.render(<ModelBrowser />);
    await expect.poll(notes, waiting).toContain(`It could not be checked whether the metadata of every model can be read. Reason: ${reason}`);
  });
});
