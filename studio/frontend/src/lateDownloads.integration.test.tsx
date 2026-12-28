// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — files that become ready while the person who asked for them signs out, on a live service
// @vitest-environment happy-dom

import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { readFileSync } from "node:fs";
import { createServer } from "node:net";
import { resolve } from "node:path";
import type { Window } from "happy-dom";
import { useEffect } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { candidateReviewPacket, getCandidateJob } from "./api/candidatesApi";
import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import CandidatePanel from "./components/CandidatePanel";
import RecordingsPanel from "./components/RecordingsPanel";
import { useStudioStore } from "./stores/studio";
import { useEvidenceCartSession } from "./useEvidenceCartSession";

const dom = window as unknown as Window;
const { fetch: settings, navigation } = dom.happyDOM.settings;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor, navigation: { ...navigation } };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = randomUUID();
const LOGOUT = /^POST \/api\/studio\/auth\/logout$/;
let server: CandidateTestServer;
/** An address where nothing listens. */
let gone = "";
let host: HTMLElement;
let root: Root;
/** The names of the files the page has saved. */
const saved: string[] = [];
const watch = (event: Event) => {
  if (event.target instanceof HTMLAnchorElement && event.target.download !== "") saved.push(event.target.download);
};

/** A request that waits: before it leaves for the lost address, or once the service has answered it. Nothing in it is changed. */
interface Hold { line: RegExp; reached: () => void; gate: Promise<void> }
const departures: Hold[] = [], answers: Hold[] = [];
/** Lets every request go that a case still holds, also after a case that failed. */
const releases: (() => void)[] = [];

/**
 * Hold the next request of a kind.
 *
 * @param held - Where it is to wait.
 * @param line - Its method and address.
 * @returns How to wait until it is there, and how to let it go on.
 */
function hold(held: Hold[], line: RegExp): { reached: Promise<void>; release: () => void } {
  let release: () => void = () => undefined;
  const gate = new Promise<void>((settle) => { release = settle; });
  releases.push(release);
  return { reached: new Promise((reached) => { held.push({ line, reached, gate }); }), release };
}

/**
 * Let a request wait when a case holds one of its kind.
 *
 * @param held - Those that are held at this point.
 * @param request - The request.
 */
async function pass(held: Hold[], request: { method: string; url: string }): Promise<void> {
  const line = `${request.method} ${new URL(request.url).pathname}`;
  const at = held.findIndex((one) => one.line.test(line));
  const [one] = at < 0 ? [] : held.splice(at, 1);
  if (one === undefined) return;
  one.reached();
  await one.gate;
}

/**
 * Wait until the page shows something.
 *
 * @param seen - Whether it does.
 */
async function shows(seen: () => boolean): Promise<void> {
  await expect.poll(seen, { interval: 20 }).toBe(true);
}

/** Give what was let go time to reach the page: at least until a question asked after it is answered. */
async function arrives(): Promise<void> {
  await (await fetch("/api/health")).text();
  await new Promise((settle) => { setTimeout(settle, 200); });
}

/** The button of the page with a text, if it has one. */
const find = (name: string) => [...host.querySelectorAll("button")].find((entry) => entry.textContent === name);

/**
 * Wait until a button can be pressed.
 *
 * @param name - Its text.
 */
const offers = (name: string) => shows(() => find(name)?.disabled === false);

/**
 * Press a button of the page once it can be pressed.
 *
 * @param name - Its text.
 */
async function press(name: string): Promise<void> {
  await offers(name);
  find(name)?.click();
}

/** Ask to sign out, and give the time in which the service has not confirmed it yet. */
async function leave(): Promise<{ release: () => void }> {
  const goodbye = hold(answers, LOGOUT);
  void get().logoutBrowserUser();
  await goodbye.reached;
  return goodbye;
}

let session: ReturnType<typeof useEvidenceCartSession> | undefined;
/** The part of the workspace that holds the evidence cart. */
function Cart() {
  const cart = useEvidenceCartSession();
  useEffect(() => { session = cart; });
  return cart.error === null ? null : <p role="alert">{cart.error}</p>;
}

/** What the page says in one place of a panel, or `null` where it says nothing. */
const said = (place: string) => () => {
  const text = host.querySelector(place)?.textContent ?? "";
  return text === "" ? null : text;
};

/** The files that wait for the service: how the page comes to offer each, how it is asked for and by which request, its name, and where a refusal is told. */
const FILES = [
  {
    file: "a recording", name: "recording.sc-codec", line: /^GET \/api\/recordings\/jobs\/[^/]+\/artifact$/,
    offer: async () => {
      root.render(<RecordingsPanel />);
      await shows(() => host.querySelector("fieldset")?.disabled === false);
      const header = `${"{'descr': '<i2', 'fortran_order': False, 'shape': (2, 2), }".padEnd(117)}\n`;
      const transfer = new DataTransfer();
      transfer.items.add(new File([Uint8Array.of(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, header.length, 0), header, new Int16Array([0, 5, 1, -2])], "source.npy"));
      const input = host.querySelector<HTMLInputElement>('input[type="file"]');
      if (input === null) throw new Error("The page takes no file.");
      input.files = transfer.files;
      input.dispatchEvent(new Event("change", { bubbles: true }));
      await press("Compress");
      await offers("Download verified recording");
    },
    ask: () => press("Download verified recording"), told: said('[role="alert"]'),
  },
  {
    file: "a candidate's review packet", name: "SlowAdaptationAdEx.review.json", line: /^GET \/api\/candidates\/jobs\/[^/]+\/artifacts\/result\.json$/,
    offer: async () => {
      const candidate = JSON.parse(readFileSync(resolve(import.meta.dirname, "../e2e/fixtures/SlowAdaptationAdEx.candidate.json"), "utf8")) as { reference_tests: { steps: number }[] };
      candidate.reference_tests = candidate.reference_tests.slice(0, 1).map((test) => ({ ...test, steps: 3 }));
      const { job: { job_id } } = await candidateReviewPacket(candidate);
      await jobReaches(() => getCandidateJob(job_id), "completed");
      root.render(<CandidatePanel />);
      const entry = () => [...host.querySelectorAll<HTMLElement>("li button")].find((each) => each.textContent.includes(job_id));
      await shows(() => entry() !== undefined);
      entry()?.click();
      await offers("Export review packet");
    },
    ask: () => press("Export review packet"), told: said("#candidate-outcome"),
  },
  {
    file: "an artefact of an evidence bundle", name: "project.json", line: /^GET \/api\/studio\/jobs\/[^/]+\/artifacts\//,
    offer: async () => {
      const project_name = `files-${randomUUID()}`;
      await get().saveProjectToServer(project_name);
      await get().createEvidenceBundleForSurface("project", {
        audit_limit: 100, analysis_results: [], command_replay: null, default_flow_attestations: [], default_flow_runs: [],
        include_audit: false, job_ids: [], model_scan_results: [], project_name, simulation_results: [],
        weight_restore_results: [], weight_restore_attach_results: [],
      });
      expect(get().projectEvidenceBundleError).toBeNull();
      expect(get().projectEvidenceBundle?.artifact_paths).toContain("evidence/project.json");
    },
    ask: async () => { void get().downloadEvidenceBundleArtifactForSurface("project", "evidence/project.json"); return Promise.resolve(); },
    told: () => get().projectEvidenceBundleError,
  },
];

beforeAll(async () => {
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
  // Only an administrator is given evidence bundles.
  server = await startCandidateTestServer(password, ["studio.admin"]);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => { await pass(departures, request); },
    afterAsyncResponse: async ({ request }) => { await pass(answers, request); },
  };
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
});

beforeEach(async () => {
  dom.happyDOM.setURL(server.origin);
  await get().loginBrowserUser("alice", password);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  session = undefined;
  departures.length = answers.length = 0;
  for (const release of releases.splice(0)) release();
  root.unmount();
  await dom.happyDOM.waitUntilComplete();
  await get().logoutBrowserUser();
  host.remove();
  saved.length = 0;
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  document.removeEventListener("click", watch, true);
  Object.assign(navigation, original.navigation);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server.stop();
});

describe.each(FILES)("$file", ({ name, line, offer, ask, told }) => {
  it("is saved for a person who stays, and for nobody else", async () => {
    await offer();
    await ask();
    await expect.poll(() => saved).toEqual([name]);
    const before = told();

    // Asked for before the sign-out, and ready during it.
    const early = hold(answers, line);
    await ask();
    await early.reached;
    const goodbye = await leave();
    early.release();
    // Asked for while the sign-out is on its way.
    const late = hold(answers, line);
    await ask();
    await late.reached;
    late.release();
    await arrives();
    expect(saved).toEqual([name]);
    expect(told()).toBe(before);

    goodbye.release();
    await dom.happyDOM.waitUntilComplete();
    expect(saved).toEqual([name]);
  });

  it("that cannot be had is told to a person who stays, and to nobody else", async () => {
    /** Ask for the file where nobody answers. */
    const lose = async () => {
      const departure = hold(departures, line);
      dom.happyDOM.setURL(gone);
      await ask();
      await departure.reached;
      dom.happyDOM.setURL(server.origin);
      return departure;
    };
    await offer();
    const before = told();
    const departure = await lose();
    const goodbye = await leave();
    departure.release();
    await arrives();
    expect(told()).toBe(before);
    goodbye.release();
    await dom.happyDOM.waitUntilComplete();
    root.render(null);
    await shows(() => host.textContent === "");

    await get().loginBrowserUser("alice", password);
    await offer();
    (await lose()).release();
    await expect.poll(told).toMatch(/ECONNREFUSED/);
    expect(saved).toEqual([]);
  });
});

it.each(FILES.slice(-1))("$file asked for before a sign-out the service never hears of is nobody's, and the next person gets theirs", async ({ name, line, offer, ask }) => {
  await offer();
  const early = hold(answers, line);
  await ask();
  await early.reached;
  dom.happyDOM.setURL(gone);
  await get().logoutBrowserUser();
  // The page signs the person out all the same, and says that the service has not confirmed it.
  expect(get().authSession?.authenticated).toBe(false);
  expect(get().authError).toMatch(/ECONNREFUSED/);
  dom.happyDOM.setURL(server.origin);
  early.release();
  await dom.happyDOM.waitUntilComplete();
  expect(saved).toEqual([]);

  await get().loginBrowserUser("alice", password);
  await offer();
  await ask();
  await expect.poll(() => saved).toEqual([name]);
});

describe("the evidence cart", () => {
  /** Put a run into the cart of the page. */
  async function fill(): Promise<void> {
    useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], duration: 20 });
    root.render(<Cart />);
    await shows(() => session?.cart.items.length === 0);
    await session?.runSimulationIntoCart();
    await expect.poll(() => [session?.error, session?.cart.items.length])
      .toEqual([null, 1]);
  }

  it("is saved for a person who stays, and for nobody else", async () => {
    await fill();
    await session?.exportSessionCart();
    expect(saved).toHaveLength(1);
    await expect.poll(() => session?.exportBundle).not.toBeNull();
    const bundle = session?.exportBundle;

    // Asked for before the sign-out: its check is still going on.
    const early = session?.exportSessionCart();
    const goodbye = await leave();
    await early;
    // Asked for while the sign-out is on its way.
    await session?.exportSessionCart();
    goodbye.release();
    await dom.happyDOM.waitUntilComplete();
    expect(saved).toHaveLength(1);
    expect(session?.exportBundle).toBe(bundle);
    expect(session?.error).toBeNull();
  });

  it("that is empty is refused with a reason to a person who stays, and nobody else is told", async () => {
    root.render(<Cart />);
    await shows(() => session?.cart.items.length === 0);
    await leave();
    await expect(session?.exportSessionCart()).resolves.toBeUndefined();
    expect(session?.error).toBeNull();
    for (const release of releases.splice(0)) release();
    await dom.happyDOM.waitUntilComplete();

    await expect(session?.exportSessionCart()).rejects.toThrow(/cart/i);
    await expect.poll(() => host.querySelector('[role="alert"]')?.textContent)
      .toMatch(/cart/i);
    expect(saved).toEqual([]);
  });
});
