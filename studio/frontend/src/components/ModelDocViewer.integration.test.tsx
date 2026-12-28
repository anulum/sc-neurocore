// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a model's reference page as the live service answers for it

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createServer } from "node:http";
import { once } from "node:events";
import type { AddressInfo } from "node:net";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchModelDoc } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import ModelDocViewer from "./ModelDocViewer";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
let server: CandidateTestServer | undefined;
/** An address where nobody listens. */
let gone = "";
let host: HTMLElement;
let root: Root;
/** The paths the page has asked for since the case began. */
const asked: string[] = [];
/** Holds the service's answers until they are let go; nothing in them is read or changed. */
let held: Promise<void> | null = null;
let letGo: () => void = () => undefined;
/** Hold every answer from now on. */
const hold = () => { held = new Promise<void>((settle) => { letGo = settle; }); };

beforeAll(async () => {
  server = await startCandidateTestServer();
  const closed = createServer().listen(0, "127.0.0.1");
  await once(closed, "listening");
  gone = `http://127.0.0.1:${String((closed.address() as AddressInfo).port)}`;
  closed.close();
  await once(closed, "close");
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      asked.push(new URL(request.url).pathname);
      return Promise.resolve();
    },
    afterAsyncResponse: async () => { await held; },
  };
});

beforeEach(() => {
  dom.happyDOM.setURL(server?.origin ?? "");
  useStudioStore.setState({ sourceMode: "model", selectedModelName: "AdExNeuron" });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<ModelDocViewer />);
  asked.length = 0;
});

afterEach(async () => {
  letGo();
  held = null;
  await dom.happyDOM.waitUntilComplete();
  root.unmount();
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

const toggle = () => host.querySelector("button");
const page = () => host.querySelector("pre");
/** Press the section's button once it is there. */
async function press(): Promise<void> {
  await expect.poll(toggle).not.toBeNull();
  toggle()?.click();
}
const waiting = { timeout: hostTime(120_000) };

describe("a model's reference page", () => {
  it("is asked for when its section is opened, and each time it is opened", async () => {
    await expect.poll(toggle).not.toBeNull();
    expect(toggle()?.getAttribute("aria-expanded")).toBe("false");
    expect(asked).toEqual([]);
    hold();
    await press();
    await expect.poll(() => host.textContent).toContain("Loading…");
    expect(toggle()?.getAttribute("aria-expanded")).toBe("true");
    letGo();
    await expect.poll(page, waiting).not.toBeNull();
    const { markdown } = await fetchModelDoc("AdExNeuron");
    expect(markdown).toContain("Brette & Gerstner (2005)");
    expect(page()?.textContent).toBe(markdown);
    expect(page()?.getAttribute("aria-label")).toBe("Reference documentation of AdExNeuron");
    expect(page()?.tabIndex).toBe(0);
    expect(host.textContent).not.toContain("Loading…");

    await press();
    await expect.poll(page).toBeNull();
    asked.length = 0;
    await press();
    await expect.poll(page, waiting).not.toBeNull();
    expect(asked).toEqual(["/api/models/AdExNeuron/doc"]);
  });

  it("is said to be missing only when the service says that the model has none", async () => {
    // The service has no page for a name that is not in its catalogue, whichever pages it carries.
    useStudioStore.setState({ selectedModelName: "NeuronWithoutPage" });
    await expect(fetchModelDoc("NeuronWithoutPage")).rejects.toMatchObject({ status: 404 });
    await press();
    await expect.poll(() => host.textContent, waiting).toContain("No reference page for this model yet.");
    expect(host.querySelector('[role="alert"]')).toBeNull();
  });

  it("that cannot be loaded says why, and is there when the section is opened again", async () => {
    dom.happyDOM.setURL(gone);
    const reason = await fetchModelDoc("AdExNeuron").then(() => "", (failure: unknown) => (failure as Error).message);
    expect(reason).not.toBe("");
    await press();
    await expect.poll(() => host.querySelector('[role="alert"]')?.textContent, waiting)
      .toBe(`The reference page could not be loaded. Open the section again to try once more. Reason: ${reason}`);
    expect(host.textContent).not.toContain("No reference page");
    dom.happyDOM.setURL(server?.origin ?? "");
    await press();
    await expect.poll(() => host.querySelector('[role="alert"]')).toBeNull();
    await press();
    await expect.poll(page, waiting).not.toBeNull();
  });

  it("is folded away when another model is chosen, and an answer for the former one is not shown", async () => {
    hold();
    await press();
    await expect.poll(() => asked).toEqual(["/api/models/AdExNeuron/doc"]);
    useStudioStore.setState({ selectedModelName: "LapicqueNeuron" });
    await expect.poll(() => toggle()?.getAttribute("aria-expanded")).toBe("false");
    letGo();
    await dom.happyDOM.waitUntilComplete();
    expect(asked).toHaveLength(1);
    expect(page()).toBeNull();
    held = null;
    await press();
    await expect.poll(() => page()?.textContent, waiting).toContain("# LapicqueNeuron");
    expect(page()?.getAttribute("aria-label")).toBe("Reference documentation of LapicqueNeuron");
  });

  it("is not offered while the equations are open or no model is chosen", async () => {
    await expect.poll(toggle).not.toBeNull();
    useStudioStore.setState({ sourceMode: "ode" });
    await expect.poll(toggle).toBeNull();
    useStudioStore.setState({ sourceMode: "model", selectedModelName: "" });
    await new Promise((resolve) => { setTimeout(resolve, 0); });
    expect(host.textContent).toBe("");
    useStudioStore.setState({ selectedModelName: "AdExNeuron" });
    await expect.poll(toggle).not.toBeNull();
  });
});
