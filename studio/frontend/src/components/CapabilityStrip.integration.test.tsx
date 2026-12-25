// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the running service can do, along the top of the page

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:net";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { publishedDocsUrl } from "../studioDocs";
import CapabilityStrip from "./CapabilityStrip";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** A service on a computer with Yosys, and one on a computer without any tool. */
let equipped: CandidateTestServer | undefined, bare: CandidateTestServer | undefined;
/** An address where nobody listens. */
let gone = "";
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  [equipped, bare] = await Promise.all([
    startCandidateTestServer(undefined, undefined, "yosys-only"), startCandidateTestServer(undefined, undefined, "empty"),
  ]);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("The listener has no port.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
}, 120_000);

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<CapabilityStrip />); });
});

afterEach(async () => {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = headers;
  await Promise.all([equipped?.stop(), bare?.stop()]);
});

/**
 * Ask a service what it can do.
 *
 * @param origin - Its address.
 */
async function ask(origin = ""): Promise<void> {
  dom.happyDOM.setURL(origin);
  await act(() => get().loadCapabilities());
}

const strip = () => host.querySelector(".capability-strip");
/** The rows of the list, one for each capability. */
const rows = () => [...host.querySelectorAll(".capability-menu-row")];

describe("CapabilityStrip", () => {
  it("shows nothing before the service was asked, and that it waits while it is", async () => {
    expect(host.innerHTML).toBe("");
    dom.happyDOM.setURL(equipped?.origin ?? "");
    let answered: Promise<void> | undefined;
    act(() => { answered = get().loadCapabilities(); });
    expect([strip()?.textContent, strip()?.getAttribute("title")]).toEqual(["capabilities...", "Loading Studio capability registry"]);
    await act(async () => { await answered; });
    expect(rows().length).toBeGreaterThan(0);
  }, 30_000);

  it("says that everything is there, and names each part with its state and its guide", async () => {
    await ask(equipped?.origin);
    const { capabilities } = get();
    expect([strip()?.className, strip()?.getAttribute("title")]).toEqual(["capability-strip", "All registered capabilities are available"]);
    expect(host.querySelector("summary")?.textContent).toBe("11/11 ready");
    expect(rows().map((row) => row.querySelector(".capability-menu-title")?.textContent)).toEqual(
      capabilities.map(({ title, status }) => `${title}${status}`));
    expect(rows().map((row) => row.querySelector(".capability-badge")?.className)).toEqual(
      capabilities.map(({ status }) => `capability-badge capability-badge-${status}`));
    // Both kinds of state are among them.
    expect(new Set(capabilities.map(({ status }) => status))).toEqual(new Set(["stable", "experimental"]));
    expect(rows().map((row) => row.querySelector("p")?.textContent)).toEqual(capabilities.map(({ summary }) => summary));
    expect(rows().map((row) => [...row.querySelectorAll(".capability-menu-meta span")].map(({ textContent }) => textContent))).toEqual(
      capabilities.map(({ ui_placement, evidence }) => [ui_placement, evidence.join(", ")]));
    const guides = [...host.querySelectorAll("a")];
    expect(guides.map((guide) => guide.getAttribute("href"))).toEqual(capabilities.map(({ docs_path }) => publishedDocsUrl(docs_path ?? "")));
    expect(guides.map((guide) => guide.getAttribute("aria-label"))).toEqual(
      capabilities.map(({ title }) => `${title} documentation (opens in a new tab)`));
    expect(guides.every((guide) => guide.target === "_blank" && guide.rel === "noreferrer")).toBe(true);
    expect(host.querySelector(".capability-menu-requirements")).toBeNull();
  }, 30_000);

  it("names the part that lacks something, and what it lacks", async () => {
    await ask(bare?.origin);
    expect(strip()?.className).toBe("capability-strip capability-strip-warning");
    expect(strip()?.getAttribute("title")).toBe("Synthesis Dashboard: One or more capability requirements are unavailable.");
    expect([...host.querySelectorAll("summary span")].map(({ textContent }) => textContent)).toEqual(
      ["10/11 ready", "Synthesis Dashboard"]);
    const lacking = rows().filter((row) => row.querySelector(".capability-menu-requirements") !== null);
    expect(lacking.map((row) => row.querySelector(".capability-menu-title")?.textContent)).toEqual(["Synthesis Dashboardunavailable"]);
    expect([...host.querySelectorAll(".capability-menu-requirements li")].map(({ textContent }) => textContent)).toEqual(
      ["yosys: executable not found on PATH"]);
  }, 30_000);

  it("offers no guide and no evidence where the registry names none", async () => {
    await ask(equipped?.origin);
    // The registry may leave both out; today it names them for every part.
    const [first, ...others] = get().capabilities;
    if (first === undefined) throw new Error("The registry is empty.");
    act(() => { useStudioStore.setState({ capabilities: [{ ...first, docs_path: null, evidence: [] }, ...others] }); });
    expect(rows()[0]?.querySelector("a")).toBeNull();
    expect(rows()[0]?.querySelector(".capability-menu-meta")?.textContent).toBe(`${first.ui_placement}no evidence`);
    expect(host.querySelectorAll("a")).toHaveLength(others.length);
  }, 30_000);

  it("says that the service could not be asked, and why", async () => {
    await ask(gone);
    expect(strip()?.className).toBe("capability-strip capability-strip-warning");
    expect(strip()?.textContent).toBe("capability check failed");
    expect(get().capabilitiesError).toBeTruthy();
    expect(strip()?.getAttribute("title")).toBe(get().capabilitiesError);
  }, 30_000);
});
