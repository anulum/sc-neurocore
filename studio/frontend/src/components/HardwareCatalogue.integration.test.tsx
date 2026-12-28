// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio tests of the hardware catalogue against the live service
// @vitest-environment happy-dom

import { once } from "node:events";
import { createServer } from "node:net";

import type { Window } from "happy-dom";
import { useCallback, useEffect, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import App from "../App";
import { fetchHardwareCatalogue } from "../api/hardwareApi";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import type { HardwareCatalogueResponse } from "../hardwareCatalogueTypes";
import { useStudioStore } from "../stores/studio";
import HardwareCatalogue from "./HardwareCatalogue";
import SynthesisDashboard from "./SynthesisDashboard";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { url: window.location.href, headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const CATALOGUE = "/api/hardware/catalogue";
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
/** What the service registers, read once beside the page. */
let registered: HardwareCatalogueResponse;
/** Every request of the page as it leaves, by method and path. */
const requests: string[] = [];
/** Holds the next answer about the catalogue until released; nothing in it is read or changed. */
let held: { arrived: () => void; until: Promise<void> } | null = null;
/** Holds the next question for the catalogue back before it leaves. */
let waiting: Promise<void> | null = null;
/** Lets the held answer or question through; also after a case that failed before it did. */
let release: () => void = () => undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
  server = await startCandidateTestServer();
  origin = server.origin;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  dom.happyDOM.setURL(origin);
  registered = await fetchHardwareCatalogue();
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const { pathname } = new URL(request.url);
      requests.push(`${request.method} ${pathname}`);
      if (waiting === null || pathname !== CATALOGUE) return;
      const until = waiting;
      waiting = null;
      await until;
    },
    afterAsyncResponse: async ({ request }) => {
      if (held === null || new URL(request.url).pathname !== CATALOGUE) return;
      const { arrived, until } = held;
      held = null;
      arrived();
      await until;
    },
  };
});

beforeEach(() => {
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  dom.happyDOM.setURL(origin);
  useStudioStore.setState({ sourceMode: "ode" });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  held = waiting = null;
  release();
  root.unmount();
  // Let requests made by the workbench finish before the next page inherits its store.
  await dom.happyDOM.waitUntilComplete();
  host.remove();
  localStorage.clear();
  useStudioStore.setState(initial, true);
  requests.length = 0;
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  dom.happyDOM.setURL(original.url);
  await server?.stop();
});

/**
 * Hold the next answer about the catalogue.
 *
 * @returns Settles once the service has answered.
 */
function holdCatalogue(): Promise<void> {
  let arrived: () => void = () => undefined;
  const reached = new Promise<void>((resolve) => { arrived = resolve; });
  held = { arrived, until: new Promise((resolve) => { release = resolve; }) };
  return reached;
}

/** Wait until the page shows something; it runs by itself, as it does for a reader. */
async function shows(seen: () => unknown): Promise<void> {
  await expect.poll(seen, { interval: 20 }).toBe(true);
}

const articles = () => [...host.querySelectorAll("article")];
/** The names of the registrations on view. */
const names = () => articles().map((article) => article.getAttribute("aria-label"));
/** The paragraphs of one registration. */
const told = (name: string) => [...host.querySelectorAll(`article[aria-label="${name}"] p`)].map(({ textContent }) => textContent);
const count = () => [...host.querySelectorAll('section[aria-label="Hardware catalogue"] [role="status"]')].map(({ textContent }) => textContent);

/**
 * Find one control of the page.
 *
 * @param selector - Where it is.
 * @param kind - What it is.
 * @returns The control.
 */
function control<Kind extends HTMLElement>(selector: string, kind: new () => Kind): Kind {
  const found = host.querySelector(selector);
  if (!(found instanceof kind)) throw new Error(`The page has no ${selector}.`);
  return found;
}

/** The button that chooses the target of a registration. */
const use = (name: string) => control(`article[aria-label="${name}"] button`, HTMLButtonElement);
/** The list of targets of the synthesis panel. */
const target = () => control('select[aria-label="FPGA target"]', HTMLSelectElement);

/** Type a search text as the reader does. */
function search(text: string): void {
  const field = control('section[aria-label="Hardware catalogue"] input', HTMLInputElement);
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(field, text);
  field.dispatchEvent(new Event("input", { bubbles: true }));
}

/** Choose a category as the reader does. */
function category(kind: string): void {
  const list = control('section[aria-label="Hardware catalogue"] select', HTMLSelectElement);
  list.value = kind;
  list.dispatchEvent(new Event("change", { bubbles: true }));
}

it("shows every registration of the service with its limits, and gives the synthesis panel its targets", async () => {
  const answered = holdCatalogue();
  root.render(<SynthesisDashboard />);
  await answered;
  await expect.poll(count).toEqual(["Loading hardware catalogue…"]);
  expect([...target().options].map(({ value }) => value)).toEqual(["ice40"]);
  release();
  await expect.poll(names).toEqual(registered.entries.map(({ name }) => name));

  expect(count()).toEqual([`${String(registered.entries.length)} matching registrations`]);
  expect(host.textContent).toContain(registered.evidence_scope);
  expect([...target().options].map(({ value }) => value).sort()).toEqual(["ecp5", "gowin", "ice40", "xilinx"]);
  for (const { name, kind, requirements, limitations, registration_sources } of registered.entries) {
    expect(told(name)).toContain(`Registered ${kind} path · Physical evidence: no receipts attached`);
    expect(told(name)).toContain(`Required: ${requirements.join("; ")}.`);
    expect(told(name)).toContain(`Registration source: ${registration_sources.join("; ")}.`);
    expect([...host.querySelectorAll(`article[aria-label="${name}"] li`)].map(({ textContent }) => textContent)).toEqual(limitations);
  }

  // One of each sort, with what the service registers for it.
  const planned = "Resource-planning profile; its assumptions are not measured specifications.";
  const handedOver = "Adapter handoff package exists; vendor runtime execution is not attested.";
  const loihi = registered.entries.find(({ target_id }) => target_id === "loihi2")?.nir_profile;
  expect(loihi?.supported_nir_nodes).toContain("LIF");
  expect(told("Loihi 2")).toEqual(expect.arrayContaining([
    planned, handedOver, `NIR manifest: capability_manifest. Declared nodes: ${String(loihi?.supported_nir_nodes.join(", "))}.`,
    `Unsupported nodes: ${String(loihi?.unsupported_nir_nodes.join(", "))}.`,
    `Declared transport: ${String(loihi?.sc_constraints.stream_transport)}.`,
    `Precision modes: ${String(loihi?.sc_constraints.precision_modes.join(", "))}.`,
    `Bitstream lengths: ${String(loihi?.sc_constraints.bitstream_lengths.join(", "))}.`,
  ]));
  expect(told("PYNQ-Z2")).toContain("Python driver: sc_neurocore.drivers.sc_neurocore_driver.SC_NeuroCore_Driver");
  expect(told("PYNQ-Z2").join(" ")).not.toMatch(/NIR manifest|Adapter handoff|Resource-planning|Synthesis command/);
  expect(told("ECP5 LFE5U-25F")).toEqual(expect.arrayContaining([
    "Synthesis command: synth_ecp5.", "Device selector: 25k. Package selector: CABGA381. Routing tool: nextpnr-ecp5.",
    "Reference capacity (ECP5 LFE5U-25F): luts: 24288, ffs: 24288, brams: 56, dsps: 28.",
  ]));
  expect(told("Gowin GW2A-18")).toContain(
    "Device selector: not device-bound. Package selector: not specified by this registration. Routing tool: not offered by this profile.",
  );
});

it("chooses the target of the synthesis panel, and starts nothing", async () => {
  root.render(<SynthesisDashboard />);
  await shows(() => articles().length > 0);
  await shows(() => requests.length >= 2);
  requests.length = 0;
  expect([use("iCE40 UP5K").getAttribute("aria-pressed"), use("Gowin GW2A-18").getAttribute("aria-pressed")]).toEqual(["true", "false"]);
  use("Gowin GW2A-18").click();
  await expect.poll(() => target().value).toBe("gowin");
  expect([use("iCE40 UP5K").getAttribute("aria-pressed"), use("Gowin GW2A-18").getAttribute("aria-pressed")]).toEqual(["false", "true"]);
  expect(requests).toEqual([]);
});

it("offers a catalogue model only the two targets it can be routed for", async () => {
  useStudioStore.setState({ sourceMode: "model" });
  root.render(<SynthesisDashboard />);
  await shows(() => articles().length > 0);
  expect(["iCE40 UP5K", "ECP5 LFE5U-25F", "Gowin GW2A-18", "Artix-7 XC7A35T"].map((name) => use(name).disabled)).toEqual([false, false, true, true]);
  use("Gowin GW2A-18").click();
  use("ECP5 LFE5U-25F").click();
  await expect.poll(() => target().value).toBe("ecp5");
});

it("finds registrations by name or identity in one category, and leaves the target alone", async () => {
  root.render(<SynthesisDashboard />);
  await shows(() => articles().length > 0);
  search("  DyNaP  ");
  await expect.poll(names).toEqual(["DYNAP-SE"]);
  expect(count()).toEqual(["1 matching registration"]);
  category("board");
  await expect.poll(count).toEqual(["0 matching registrations"]);
  search("");
  await expect.poll(names).toEqual(["PYNQ-Z2"]);
  search("board:pynq");
  await expect.poll(names).toEqual(["PYNQ-Z2"]);
  search("");
  for (const kind of ["fpga", "neuromorphic"]) {
    category(kind);
    await expect.poll(names).toEqual(registered.entries.filter((entry) => entry.kind === kind).map(({ name }) => name));
  }
  category("all");
  await expect.poll(() => articles().length).toBe(registered.entries.length);
  expect(target().value).toBe("ice40");
});

it("says why there is no catalogue, and reads it on request", async () => {
  dom.happyDOM.setURL(gone);
  root.render(<SynthesisDashboard />);
  const alert = () => host.querySelector('section[aria-label="Hardware catalogue"] [role="alert"]')?.textContent ?? "";
  await expect.poll(alert).toMatch(/ECONNREFUSED.*Retry hardware catalogue$/);
  expect([count(), articles().length]).toEqual([[], 0]);
  dom.happyDOM.setURL(origin);
  const answered = holdCatalogue();
  control('section[aria-label="Hardware catalogue"] [role="alert"] button', HTMLButtonElement).click();
  await answered;
  expect([alert(), count()]).toEqual(["", ["Loading hardware catalogue…"]]);
  release();
  await expect.poll(() => articles().length).toBe(registered.entries.length);
});

/** A panel that shows the catalogue for a time and learns the targets from it, as the synthesis panel does, but under one of two readings. */
function Panel({ open, reading = 0 }: { open: boolean; reading?: number }) {
  const [targets, setTargets] = useState<string[]>([]);
  const learn = useCallback((found: string[]) => { setTargets(reading === 0 ? found : [String(reading), ...found]); }, [reading]);
  // This runs after the clean-up of a catalogue that has been closed, which React does some time after it took it off the page.
  useEffect(() => { host.dataset.open = String(open); }, [open]);
  return (
    <>
      {open && <HardwareCatalogue selectedTarget="ice40" modelMode={false} onSelectTarget={() => undefined} onTargetsLoaded={learn} />}
      <output>{targets.join(" ")}</output>
    </>
  );
}

it("tells a panel nothing once it has left the page", async () => {
  const answered = holdCatalogue();
  root.render(<Panel open />);
  await answered;
  root.render(<Panel open={false} />);
  await shows(() => host.dataset.open === "false");
  expect(host.querySelector("section")).toBeNull();
  release();
  await dom.happyDOM.waitUntilComplete();
  await new Promise((resolve) => { setTimeout(resolve, 100); });
  expect(host.innerHTML).toBe("<output></output>");
  root.render(<Panel open />);
  await expect.poll(() => host.querySelector("output")?.textContent.split(" ").sort()).toEqual(["ecp5", "gowin", "ice40", "xilinx"]);
});

it("reads the catalogue again for another listener, and shows no refusal of the older reading", async () => {
  // The older question goes to an address where nobody listens, and is slow to leave.
  waiting = new Promise((resolve) => { release = resolve; });
  dom.happyDOM.setURL(gone);
  root.render(<Panel open />);
  await expect.poll(() => requests).toEqual([`GET ${CATALOGUE}`]);
  dom.happyDOM.setURL(origin);
  root.render(<Panel open reading={2} />);
  await shows(() => articles().length > 0);
  release();
  await dom.happyDOM.waitUntilComplete();
  await new Promise((resolve) => { setTimeout(resolve, 100); });
  expect([host.querySelector('[role="alert"]'), articles().length]).toEqual([null, registered.entries.length]);
  expect(host.querySelector("output")?.textContent).toMatch(/^2 /);

  // The list of the older reading does not stand beside the question for a new one.
  const answered = holdCatalogue();
  root.render(<Panel open reading={3} />);
  await answered;
  await expect.poll(count).toEqual(["Loading hardware catalogue…"]);
  expect(articles()).toEqual([]);
  release();
  await shows(() => articles().length > 0);
});

it("opens over the workbench, keeps its keys from it, and gives them back when it is closed", async () => {
  // The workbench as it starts, with a model of the catalogue.
  useStudioStore.setState(initial, true);
  root.render(<App />);
  const opener = () => [...host.querySelectorAll("button")].find(({ textContent }) => textContent === "Hardware catalogue");
  await shows(() => opener() !== undefined && useStudioStore.getState().capabilities.length > 0);
  opener()?.click();
  // The workbench has a second dialog, the list of its keys.
  const DIALOG = 'dialog[aria-labelledby="hardware-catalogue-title"]';
  await shows(() => host.querySelector(`${DIALOG} article`) !== null);
  expect(control(DIALOG, HTMLDialogElement).open).toBe(true);
  expect(host.querySelector(`${DIALOG} details`)?.hasAttribute("open")).toBe(true);
  const press = (at: EventTarget) => { at.dispatchEvent(new KeyboardEvent("keydown", { key: "3", bubbles: true })); };
  /** Hears what reaches the window at all. */
  const heard: string[] = [];
  const listen = (event: KeyboardEvent) => { heard.push(event.key); };
  window.addEventListener("keydown", listen);
  try {
    press(control(DIALOG, HTMLDialogElement));
    expect([heard, useStudioStore.getState().activeTab]).toEqual([[], "trace"]);
    use("ECP5 LFE5U-25F").click();
    await expect.poll(() => useStudioStore.getState().synthTarget).toBe("ecp5");
    control(DIALOG, HTMLDialogElement).close();
    await shows(() => host.querySelector(DIALOG) === null);
    press(document.body);
    await expect.poll(() => useStudioStore.getState().activeTab).toBe("fi-curve");
    expect(heard).toEqual(["3"]);
  } finally { window.removeEventListener("keydown", listen); }
});
