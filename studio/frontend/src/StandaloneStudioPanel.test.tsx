// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — standalone public entry, its lost service and its refused saves
// @vitest-environment happy-dom

import { createServer } from "node:net";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

import type { Window } from "happy-dom";
import { act, StrictMode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { loadProject, saveProject } from "./api/client";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import RefusedProjectEdit from "./components/RefusedProjectEdit";
import SnnStudioPanel from "./SnnStudioPanel";
// The entry loads the workspace on demand; loaded here, it is there at the first render.
import "./StandaloneStudioPanel";
import { useStudioStore } from "./stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "./studioAutoSimulation";
import { parseStudioJson } from "./studioJson";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The live service, and an address where nothing listens. */
let origin = "", gone = "";
/** What the page has sent to keep a refused edit, each noted as it leaves. */
const branches: unknown[] = [];
/** Holds the service's next answer to such a request, once set, until released. */
let held: Promise<void> | null = null;
/** Lets the held answer through; also after a case that failed before it did, so that no later case waits for it. */
let release: () => void = () => undefined;
/** What the page has asked of a page that holds it. */
const bridged: unknown[] = [];
const receive = (event: MessageEvent) => {
  const data: unknown = event.data;
  if (typeof data === "object" && data !== null && "type" in data && data.type === "scpn:bridge:request") bridged.push(data);
};
let host: HTMLElement;
let root: Root;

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
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.url.endsWith("/branch-refused-edit")) branches.push(parseStudioJson(await request.clone().text()));
      return undefined;
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (held === null || !request.url.endsWith("/branch-refused-edit")) return;
      const until = held;
      held = null;
      await until;
    },
  };
});

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  window.addEventListener("message", receive);
  branches.length = 0;
  bridged.length = 0;
  dom.happyDOM.setURL(origin);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  held = null;
  release();
  dom.happyDOM.setURL(origin);
  await settled();
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  window.removeEventListener("message", receive);
  localStorage.clear();
  useStudioStore.setState(initial, true);
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/** Wait until no run is under way or about to start. */
async function settled(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
    await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 50 }).toBe(false);
  });
}

/** Show the public entry, including React's double effect cycle, and wait for what it asks the service. */
async function open(): Promise<void> {
  await act(async () => {
    root.render(<StrictMode><SnnStudioPanel /></StrictMode>);
    await dom.happyDOM.waitUntilComplete();
  });
  await settled();
}

/** Show the entry and wait for the run of its first model; opening a model takes the error of the page away. */
async function openAndRun(): Promise<void> {
  await open();
  await act(() => expect.poll(() => get().result !== null, { interval: 50 }).toBe(true));
  await settled();
}

/**
 * Find one element of the page.
 *
 * @param kind - What it is.
 * @param selector - Its selector.
 * @param scope - Where to look.
 * @returns The element.
 */
function find<Found extends Element>(kind: new () => Found, selector: string, scope: Element = host): Found {
  const found = scope.querySelector(selector);
  if (!(found instanceof kind)) throw new Error(`The page has no ${selector}.`);
  return found;
}

/**
 * Press a button and wait for what it asks the service.
 *
 * @param button - The button.
 */
async function press(button: HTMLButtonElement): Promise<void> {
  await act(async () => { button.click(); await dom.happyDOM.waitUntilComplete(); });
}

/** The alerts of the page as the reader sees them. */
const alerts = () => Array.from(host.querySelectorAll('[role="alert"]'));
/** The libraries of the page that say they could not be loaded. */
const missing = () => alerts().map(({ textContent }) => / *(.+) could not be loaded/.exec(textContent)?.[1]).filter((name) => name !== undefined);

/**
 * Keep an edit the service has refused, because another editor saved the project first.
 *
 * @param name - The project.
 * @param duration - The duration the refused edit holds.
 */
async function refuseEdit(name: string, duration: number): Promise<void> {
  await act(async () => {
    useStudioStore.setState({ projectRevision: null });
    await get().saveProjectToServer(name);
    await saveProject(name, { duration: 5 }, 1);
    useStudioStore.setState({ duration });
    await get().saveProjectToServer(name);
  });
  expect(get().refusedEdits.at(-1)).toMatchObject({ name, baseRevision: 1, projectId: expect.any(String) as unknown });
}

describe("the public entry on a page of its own", () => {
  it("is the workspace, says what a lost service leaves it without, and gets it with the retries", async () => {
    expect(window.parent).toBe(window);
    dom.happyDOM.setURL(gone);
    await open();
    expect(host.querySelector('[aria-label="Save project"]')).not.toBeNull();
    expect(host.querySelector('[aria-label="Save session"]')).not.toBeNull();
    expect(host.querySelector('[aria-label="Hosted SC-NeuroCore Studio"]')).toBeNull();
    expect(missing()).toEqual(expect.arrayContaining(["Model library", "Experiment library"]));

    const banner = '[data-testid="api-unreachable"]';
    await press(find(HTMLButtonElement, `${banner} button`));
    expect(missing()).toEqual(expect.arrayContaining(["Model library", "Experiment library"]));
    expect(host.querySelector(banner)).not.toBeNull();
    dom.happyDOM.setURL(origin);
    await press(find(HTMLButtonElement, `${banner} button`));
    expect(host.querySelector(banner)).toBeNull();
    expect(missing()).toEqual([]);
    expect(get().operatorStatus).not.toBeNull();
    expect(get().models.length).toBeGreaterThan(0);
    expect(host.querySelector('[aria-label="Load experiment Threshold Behaviour"]')).not.toBeNull();

    // Each library can be asked for again by itself.
    dom.happyDOM.setURL(gone);
    await act(async () => { await Promise.all([get().loadModels(), get().loadPresets()]); });
    expect(missing()).toEqual(["Model library", "Experiment library"]);
    dom.happyDOM.setURL(origin);
    await press(find(HTMLButtonElement, '[aria-label="Retry model library"]'));
    expect(missing()).toEqual(["Experiment library"]);
    await press(find(HTMLButtonElement, '[aria-label="Retry experiment library"]'));
    expect(missing()).toEqual([]);
    // It stands alone, so it asks nothing of a page around it.
    expect(bridged).toEqual([]);
  });

  it("offers the data of a frequency response, and no picture of it", async () => {
    await open();
    act(() => { useStudioStore.setState({ activeTab: "freq", freqResult: null }); });
    const offers = find(HTMLElement, '[aria-label="Import and export"]');
    expect(offers.querySelector('[title="Download the frequency response as JSON"]')).not.toBeNull();
    expect(find(HTMLButtonElement, '[title="Download the frequency response as JSON or CSV"]', offers).disabled).toBe(true);
  });
});

describe("a save the service refuses", () => {
  it("can be dismissed while an error of something else stays", async () => {
    await openAndRun();
    await act(() => get().saveProjectToServer("busy"));
    // Another process writes to the project for longer than the service waits.
    const other = new DatabaseSync(join(server?.root ?? "", "projects", ".locks", "busy.lock.sqlite3"));
    other.exec("BEGIN IMMEDIATE");
    try {
      act(() => { useStudioStore.setState({ error: "An export failed." }); });
      await act(() => get().saveProjectToServer("busy"));
    } finally { other.close(); }

    const said = get().projectSaveNotice?.message ?? "";
    expect(said).toContain("can be retried");
    const saying = (text: string) => alerts().filter(({ textContent }) => textContent.includes(text));
    expect([saying(said).length, saying("An export failed.").length]).toEqual([1, 1]);
    const [notice = host] = saying(said);
    expect(notice.textContent).not.toContain("An export failed.");
    const dismiss = find(HTMLButtonElement, "button", notice);
    expect(dismiss.textContent.trim()).toBe("Dismiss");
    await press(dismiss);

    expect([saying(said).length, saying("An export failed.").length]).toEqual([0, 1]);
    expect(get()).toMatchObject({ projectSaveNotice: null, error: "An export failed." });
  });

  it("keeps the edit as it was sent, under a name that is free, and asks for it once at a time", async () => {
    await openAndRun();
    await act(() => saveProject("occupied", {}));
    await refuseEdit("shared", 220);
    act(() => { useStudioStore.setState({ duration: 530 }); });
    const form = find(HTMLFormElement, 'form[aria-label="Keep refused edit"]');
    const name = find(HTMLInputElement, "input", form), keep = find(HTMLButtonElement, 'button[type="submit"]', form);
    expect(keep.disabled).toBe(false);

    held = new Promise((resolve) => { release = resolve; });
    name.value = "occupied";
    act(() => { keep.click(); });
    expect(keep.disabled).toBe(true);
    act(() => { keep.click(); form.requestSubmit(); });
    // The plot can announce the newer settings while the first save is still in flight.
    await act(async () => {
      await expect.poll(() => held === null, { interval: 5 }).toBe(true);
      release();
      await dom.happyDOM.waitUntilComplete();
    });
    expect(branches).toHaveLength(1);
    expect(host.textContent).toContain("That branch name is already in use.");
    expect(keep.disabled).toBe(false);

    name.value = "recovered";
    await press(keep);
    expect(branches).toMatchObject([
      { branch_name: "occupied", base_revision: 1, state: { duration: 220 } },
      { branch_name: "recovered", base_revision: 1, state: { duration: 220 } },
    ]);
    expect(host.contains(form)).toBe(false);
    await act(async () => {
      expect(await loadProject("recovered")).toMatchObject({ state: { duration: 220 } });
    });
    const told = () => Array.from(host.querySelectorAll('[role="status"]')).filter(({ textContent }) => textContent.includes('Kept as "recovered".'));
    expect(told()).toHaveLength(1);
    await press(find(HTMLButtonElement, "button", told()[0]));
    expect(told()).toEqual([]);
    expect(get().duration).toBe(530);
  });

  it.each(["blank", "absent"])("leaves the name of the branch to the service when the entry is %s", async (entry) => {
    act(() => { root.render(<RefusedProjectEdit />); });
    await refuseEdit(entry, 42);
    const projectId = get().refusedEdits[0]?.projectId;
    const name = find(HTMLInputElement, "input");
    name.value = "   ";
    name.disabled = entry === "absent";
    await press(find(HTMLButtonElement, 'button[type="submit"]'));

    expect(branches).toEqual([{ base_revision: 1, project_id: projectId, state: expect.objectContaining({ duration: 42 }) as unknown }]);
    expect(find(HTMLElement, '[role="status"]').textContent).toContain(`Kept as "${entry} (from revision 1)".`);
  });

  it("gives the refused edit of another project a form of its own, without the name entered for the first", async () => {
    act(() => { root.render(<RefusedProjectEdit />); });
    await refuseEdit("one", 42);
    find(HTMLInputElement, "input").value = "for one only";
    await refuseEdit("two", 43);
    const forms = Array.from(host.querySelectorAll("form"), (form) => [form.textContent, find(HTMLInputElement, "input", form).value]);
    expect(forms).toEqual([
      [expect.stringContaining("Keep the submitted edit of one from revision 1, 1 of 2."), "for one only"],
      [expect.stringContaining("Keep the submitted edit of two from revision 1, 2 of 2."), ""],
    ]);
  });
});
