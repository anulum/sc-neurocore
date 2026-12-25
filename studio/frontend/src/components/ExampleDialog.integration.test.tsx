// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests of the question before a template or an example replaces equations that were not saved
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { listProjects, loadProject, saveProject } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { studioEquationWork } from "../studioEquationWork";
import ExampleDialog from "./ExampleDialog";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor, url: dom.location.href };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const SAVE = "/api/project/save";
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;
/** Every request that changes or computes something, as it leaves. */
const requests: string[] = [];
/** Holds the service's next answer to a save, once set, until released; nothing in it is read or changed. */
let held: Promise<void> | null = null;

beforeAll(async () => {
  // React's documented flag for a test environment, so that act() waits for the page's updates.
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      if (request.method === "POST") requests.push(new URL(request.url).pathname);
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request }) => {
      if (held === null || new URL(request.url).pathname !== SAVE) return;
      const until = held;
      held = null;
      await until;
    },
  };
}, 90_000);

beforeEach(async () => {
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  act(() => { root.render(<ExampleDialog />); });
  await act(async () => { await Promise.all([get().loadTemplates(), get().loadPresets()]); });
}, 60_000);

/** Wait until nothing runs any more, and nothing is about to: an edit starts its run after a short delay. */
async function idle(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
    await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 25 }).toBe(false);
  });
}

afterEach(async () => {
  held = null;
  await idle();
  act(() => { root.unmount(); });
  host.remove();
  localStorage.clear();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  dom.happyDOM.setURL(original.url);
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/** The open question, or `null`. */
const dialog = () => host.querySelector<HTMLDialogElement>("dialog[open]");
/** The equations that the reader writes in these cases. */
const OWN = ["dv/dt = -v / 7 + I"];

/** Write equations of the reader's own, and let their run end. */
async function write(): Promise<void> {
  act(() => { get().setSourceMode("ode"); get().setEquations(OWN); });
  await idle();
  requests.length = 0;
}

/**
 * Choose from the library as the page does.
 *
 * @param kind - A template or an example.
 */
async function choose(kind: "template" | "example"): Promise<void> {
  await act(async () => {
    if (kind === "template") get().selectTemplate("lif");
    else await get().loadPreset("threshold");
  });
}

/**
 * Find a button of the question by its text.
 *
 * @param name - The text.
 * @returns The button.
 */
function button(name: string): HTMLButtonElement {
  const found = Array.from(dialog()?.querySelectorAll("button") ?? []).find((item) => item.textContent === name);
  if (found === undefined) throw new Error(`The question has no button "${name}".`);
  return found;
}

/**
 * Write a project's name into the question as a person does.
 *
 * @param text - The name.
 */
function name(text: string): void {
  const field = dialog()?.querySelector("input");
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(field, text);
    field?.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

/**
 * Press a button and let everything it brings come to its end.
 *
 * @param text - The button's text.
 */
async function press(text: string): Promise<void> {
  await act(async () => { button(text).click(); await dom.happyDOM.waitUntilComplete(); });
  await idle();
}

/** What the page holds once the template or the example is open. */
const OPENED = {
  template: () => ({ sourceMode: "ode", equations: get().templates.find((item) => item.name === "lif")?.equations, exampleWaiting: null }),
  example: () => ({ sourceMode: "ode", current: 15, duration: 200, exampleWaiting: null }),
};

describe.each(["template", "example"] as const)("equations that were written and not saved, before a %s", (kind) => {
  it("stay when the reader keeps them, and nothing runs", async () => {
    await write();
    const before = studioEquationWork(get());
    const title = kind === "template" ? get().templates.find((item) => item.name === "lif")?.description : "Threshold Behavior";
    for (const stay of [() => { button("Keep my equations").click(); }, () => { dialog()?.close(); }]) {
      await choose(kind);
      expect(dialog()?.querySelector("h2")?.textContent).toBe("Replace your equations?");
      expect(dialog()?.getAttribute("aria-labelledby")).toBe(dialog()?.querySelector("h2")?.id);
      expect(dialog()?.querySelector("p")?.textContent).toContain(`“${String(title)}” brings its own experiment.`);
      expect(dialog()?.querySelector("input")?.value).toBe("");
      expect(button("Save and open").disabled).toBe(true);
      await act(async () => { stay(); await dom.happyDOM.waitUntilComplete(); });
      expect(dialog()).toBeNull();
      await idle();
      expect(studioEquationWork(get())).toEqual(before);
      expect(get().exampleWaiting).toBeNull();
    }
    expect(requests).toEqual([]);
  }, 60_000);

  it("go when the reader opens it without saving, and nothing is stored", async () => {
    await write();
    await choose(kind);
    await press("Open without saving");
    expect(dialog()).toBeNull();
    expect(get()).toMatchObject(OPENED[kind]());
    expect(requests).toEqual(["/api/simulate"]);
  }, 60_000);

  it("are saved to a project first, and it opens once the service has them", async () => {
    await write();
    await choose(kind);
    name(` mine before a ${kind} `);
    held = new Promise((resolve) => { setTimeout(resolve, 200); });
    act(() => { button("Save and open").click(); });
    // While the save is on its way, nothing is replaced and nothing can be pressed.
    expect(get().equations).toEqual(OWN);
    expect(Array.from(dialog()?.querySelectorAll("button") ?? []).map((item) => item.disabled)).toEqual([true, true, true]);
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    await idle();
    expect(dialog()).toBeNull();
    expect(get()).toMatchObject(OPENED[kind]());
    expect(requests).toEqual([SAVE, "/api/simulate"]);
    expect(await loadProject(`mine before a ${kind}`)).toMatchObject({ revision: 1, state: { equations: OWN } });
  }, 60_000);

  it("stay with the reason on view when the service refuses to save them", async () => {
    await saveProject(`taken before a ${kind}`, { sourceMode: "ode", equations: ["dv/dt = 1"] }, null);
    await write();
    await choose(kind);
    name(`taken before a ${kind}`);
    await press("Save and open");
    expect(dialog()?.querySelector('[role="alert"]')?.textContent)
      .toBe(`Not saved, and nothing was replaced: ${String(get().projectSaveNotice?.message)}`);
    expect(get()).toMatchObject({ equations: OWN, exampleWaiting: { kind } });
    expect(requests).toEqual([SAVE]);
    expect(await loadProject(`taken before a ${kind}`)).toMatchObject({ revision: 1, state: { equations: ["dv/dt = 1"] } });
  }, 60_000);

  it("stay when the question is closed while they are being saved", async () => {
    await write();
    await choose(kind);
    name(`kept before a ${kind}`);
    let release: () => void = () => undefined;
    held = new Promise((resolve) => { release = resolve; });
    act(() => { button("Save and open").click(); });
    act(() => { dialog()?.close(); });
    await act(async () => { release(); await dom.happyDOM.waitUntilComplete(); });
    await idle();
    expect(get()).toMatchObject({ equations: OWN, exampleWaiting: null });
    expect((await listProjects()).map((project) => project.name)).toContain(`kept before a ${kind}`);
  }, 60_000);

  it("are asked about as well while they stand behind a model of the catalogue", async () => {
    await write();
    await act(async () => { await get().selectModel("LapicqueNeuron"); });
    expect(get()).toMatchObject({ sourceMode: "model", equations: OWN });
    await choose(kind);
    expect(dialog()).not.toBeNull();
    await press("Open without saving");
    expect(get()).toMatchObject(OPENED[kind]());
  }, 60_000);
});

describe("nothing is asked", () => {
  /** Let every run end, choose the template and check that it opened at once. */
  const opensAtOnce = async (): Promise<void> => {
    await idle();
    await choose("template");
    expect(dialog()).toBeNull();
    expect(get()).toMatchObject(OPENED.template());
  };

  it("on a fresh page, nor after another template or example, whatever run settings were changed", async () => {
    await opensAtOnce();
    act(() => { get().setCurrent(3); get().setDuration(50); });
    await opensAtOnce();
    await act(async () => { await get().loadPreset("threshold"); });
    await opensAtOnce();
  }, 60_000);

  it("after an edit that was taken back", async () => {
    const { equations } = get();
    await write();
    act(() => { get().setEquations([...equations]); });
    await opensAtOnce();
  }, 60_000);

  it("after the equations were saved to a project or a session, nor after one was opened", async () => {
    await write();
    await act(async () => { expect(await get().saveProjectToServer("saved")).toBeNull(); });
    await opensAtOnce();
    await write();
    act(() => { expect(get().saveSession("saved")).toMatchObject({ status: "ok" }); });
    await opensAtOnce();
    await act(async () => { await get().loadProjectFromServer("saved"); });
    expect(get().equations).toEqual(OWN);
    await opensAtOnce();
    act(() => { get().loadSession(get().savedSessions[0]?.id ?? ""); });
    expect(get().equations).toEqual(OWN);
    await opensAtOnce();
  }, 90_000);

  it("but it is, once a project that was opened is edited, or what was saved is another project by now", async () => {
    await saveProject("another", { sourceMode: "ode", equations: ["dv/dt = 2"], duration: 5 }, null);
    await act(async () => { await get().loadProjectFromServer("another"); });
    act(() => { get().setOdeInit("v", 1); });
    await idle();
    await choose("template");
    expect(dialog()?.querySelector("input")?.value).toBe("another");
    act(() => { dialog()?.close(); });
    // The answer to a save arrives after another project was opened and edited: that one is not saved by it.
    let release: () => void = () => undefined;
    held = new Promise((resolve) => { release = resolve; });
    const saving = get().saveProjectToServer("late");
    await act(async () => { await get().loadProjectFromServer("another"); });
    act(() => { get().setEquations(OWN); });
    await act(async () => { release(); await saving; });
    await idle();
    await choose("template");
    expect(dialog()).not.toBeNull();
  }, 60_000);
});

it("asks about each choice anew, with an empty name and no former reason", async () => {
  await saveProject("in use", { equations: ["dv/dt = 1"] }, null);
  await write();
  await choose("template");
  name("in use");
  await press("Save and open");
  expect(dialog()?.querySelector('[role="alert"]')).not.toBeNull();
  // The library stays within reach of a program, though not of a reader while the question is open.
  await choose("example");
  expect(dialog()?.querySelector("p")?.textContent).toContain("Threshold Behavior");
  expect(dialog()?.querySelector("input")?.value).toBe("");
  expect(dialog()?.querySelector('[role="alert"]')).toBeNull();
}, 60_000);
