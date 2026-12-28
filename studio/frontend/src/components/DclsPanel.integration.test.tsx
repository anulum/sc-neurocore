// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the delay view on the live service: what it draws, and what it says when a part is missing

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { once } from "node:events";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { evaluateDcls, fetchDclsBenchmark, fetchDclsInfo } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { failureText } from "../failureText";
import DclsPanel from "./DclsPanel";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const EVALUATE = "/api/dcls/evaluate";
const waiting = { timeout: hostTime(120_000) };
let server: CandidateTestServer | undefined;
/** An address where nobody listens. */
let gone = "";
let host: HTMLElement;
let root: Root;
/** The kernels the page has asked for since the case began. */
let kernels: unknown[] = [];
/** Holds the answers for the first kernels until they are let go; nothing in them is read or changed. */
let held: { first: number; until: Promise<void> } | null = null;
let letGo: () => void = () => undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  const closed = createServer().listen(0, "127.0.0.1");
  await once(closed, "listening");
  gone = `http://127.0.0.1:${String((closed.address() as AddressInfo).port)}`;
  closed.close();
  await once(closed, "close");
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    // Notes the kernel of a departing request and leaves the request as it is.
    beforeAsyncRequest: async ({ request }) => {
      if (new URL(request.url).pathname !== EVALUATE) return;
      const place = kernels.push(null) - 1;
      kernels[place] = await request.clone().json();
    },
    afterAsyncResponse: async ({ request }) => {
      if (held !== null && new URL(request.url).pathname === EVALUATE && kernels.length <= held.first) await held.until;
    },
  };
});

beforeEach(() => {
  dom.happyDOM.setURL(server?.origin ?? "");
  kernels = [];
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  letGo();
  held = null;
  await dom.happyDOM.waitUntilComplete();
  root.unmount();
  host.remove();
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

const notes = () => Array.from(host.querySelectorAll('[role="alert"]'), (note) => note.textContent);
const gates = () => Array.from(host.querySelectorAll("rect title"), (title) => title.textContent);
/** The bars drawn as the centre of the kernel. */
const centres = () => Array.from(host.querySelectorAll("rect")).flatMap((bar, tap) => bar.getAttribute("fill") === "var(--accent)" ? [tap] : []);

/**
 * Find a slider and the value written beside it.
 *
 * @param label - The slider's label.
 * @returns The slider, and the text beside it.
 */
function slider(label: string): { input: HTMLInputElement; shown: string } {
  const row = Array.from(host.querySelectorAll("label")).find((item) => item.textContent.startsWith(label));
  const input = row?.querySelector("input");
  if (!row || !input) throw new Error(`There is no slider ${label}`);
  return { input, shown: row.lastElementChild?.textContent ?? "" };
}

/**
 * Move a slider the way a reader does.
 *
 * @param label - The slider's label.
 * @param value - Where to move it.
 */
function move(label: string, value: string): void {
  const { input } = slider(label);
  Reflect.set(HTMLInputElement.prototype, "value", value, input);
  input.dispatchEvent(new Event("input", { bubbles: true }));
}

/**
 * The titles that the service's own answer gives to the bars.
 *
 * @param centre_q88 - The centre.
 * @param sigma_q88 - The half-width.
 * @param n_taps - The number of taps.
 * @returns One title per tap.
 */
async function expected(centre_q88: number, sigma_q88: number, n_taps: number): Promise<string[]> {
  const { profile } = await evaluateDcls({ centre_q88, sigma_q88, n_taps });
  return profile.gates.map((gate, tap) => `tap ${String(tap)}: gate ${gate.toFixed(3)}`);
}

describe("the delay view", () => {
  it("draws the kernel of its sliders and says what it is, who computed it and what was recorded", async () => {
    root.render(<DclsPanel />);
    await expect.poll(gates, waiting).toHaveLength(12);
    expect(kernels).toEqual([{ centre_q88: 768, sigma_q88: 640, n_taps: 12 }]);
    const { profile, forward } = await evaluateDcls({ centre_q88: 768, sigma_q88: 640, n_taps: 12 });
    expect(gates()).toEqual(await expected(768, 640, 12));
    expect(profile.gates[3]).toBe(1);
    expect(centres()).toEqual([3]);
    expect(host.textContent).toContain(`output = ${forward.reference_output.toFixed(3)} (${String(forward.reference_output_q88)} Q8.8) · 12 active taps`);
    expect(Array.from(host.querySelectorAll("tr"), (row) => row.firstElementChild?.textContent)).toEqual(forward.backends.map(({ backend }) => backend));

    const info = await fetchDclsInfo(), benchmark = await fetchDclsBenchmark();
    await expect.poll(() => host.textContent, waiting).toContain(`${info.provenance.authors.join(", ")} (${String(info.provenance.year)}). ${info.provenance.title}.`);
    expect(host.querySelector("a")?.href).toBe(`https://doi.org/${info.provenance.doi}`);
    expect(host.textContent).toContain(`Backends: ${info.backend_order.join(" → ")}`);
    await expect.poll(() => host.textContent, waiting).toContain(`${benchmark.cpu} · ${benchmark.isolation_mode}`);
    expect(notes()).toEqual([]);
  });

  it("keeps the kernel within the taps there are, and gives back what was chosen when there is room again", async () => {
    root.render(<DclsPanel />);
    await expect.poll(gates, waiting).toHaveLength(12);
    move("centre", "11");
    move("sigma", "8");
    await expect.poll(centres, waiting).toEqual([11]);
    move("delay taps", "3");
    await expect.poll(gates, waiting).toHaveLength(3);
    expect([slider("centre").shown, slider("sigma").shown]).toEqual(["2.00", "3.00"]);
    expect([slider("centre").input.max, slider("sigma").input.max]).toEqual(["2", "3"]);
    expect(kernels.at(-1)).toEqual({ centre_q88: 512, sigma_q88: 768, n_taps: 3 });
    expect(gates()).toEqual(await expected(512, 768, 3));
    expect(centres()).toEqual([2]);
    move("delay taps", "12");
    await expect.poll(centres, waiting).toEqual([11]);
    expect([slider("centre").shown, slider("sigma").shown]).toEqual(["11.00", "8.00"]);
    expect(kernels.at(-1)).toEqual({ centre_q88: 2816, sigma_q88: 2048, n_taps: 12 });
  });

  it("draws the kernel that the sliders name now, also when the answer for an earlier one comes last", async () => {
    held = { first: 1, until: new Promise<void>((settle) => { letGo = settle; }) };
    root.render(<DclsPanel />);
    await expect.poll(() => kernels, waiting).toEqual([{ centre_q88: 768, sigma_q88: 640, n_taps: 12 }]);
    move("centre", "7");
    await expect.poll(centres, waiting).toEqual([7]);
    letGo();
    await dom.happyDOM.waitUntilComplete();
    await new Promise((resolve) => { setTimeout(resolve, 0); });
    expect(kernels).toHaveLength(2);
    expect(centres()).toEqual([7]);
  });

  it("says why a part is missing, and takes the reason back when the part comes", async () => {
    dom.happyDOM.setURL(gone);
    // The reason of this environment names the address that was asked.
    const refused = await fetchDclsInfo().then(() => "", failureText);
    expect(refused).toContain("/api/dcls/info");
    const reason = (path: string) => refused.replace("/api/dcls/info", path);
    root.render(<DclsPanel />);
    await expect.poll(() => notes().sort(), waiting).toEqual([
      `The contributed measurements could not be read: ${reason("/api/benchmarks/databank")} Read them again`,
      `The description of the kernel could not be loaded. Reason: ${refused}`,
      `The kernel could not be evaluated. Move a slider to try again. Reason: ${reason("/api/dcls/evaluate")}`,
      `The recorded benchmark could not be loaded. Reason: ${reason("/api/dcls/benchmark")}`,
    ]);
    expect(gates()).toEqual([]);
    dom.happyDOM.setURL(server?.origin ?? "");
    move("centre", "5");
    await expect.poll(centres, waiting).toEqual([5]);
    expect(notes()).toHaveLength(3);

    // The kernel of before does not stay under sliders that name another one.
    dom.happyDOM.setURL(gone);
    move("centre", "6");
    await expect.poll(gates, waiting).toEqual([]);
    expect(notes()).toHaveLength(4);
  });
});
