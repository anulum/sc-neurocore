// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

// @vitest-environment happy-dom

import { randomUUID } from "node:crypto";

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";

import { fetchStudioAuthSession, listProjects, loadProject, logoutStudioBrowserUser, saveProject, setStudioAuthToken } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTH_STORAGE_KEY } from "../studioAuthSession";
import { useStudioStore } from "../stores/studio";
import AuthControl from "./AuthControl";

const dom = window as unknown as Window;
const { fetch: settings, navigation } = dom.happyDOM.settings;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const follows = { ...navigation };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = randomUUID();
const SAVE = "/api/project/save", LOGOUT = "/api/studio/auth/logout";
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
let host: HTMLElement;
let root: Root;
/** Every request as it leaves: its method and its path. */
const requests: string[] = [];
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;

beforeAll(async () => {
  // React's documented flag for a test environment, so that act() waits for the page's updates.
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer(password, ["studio.admin"]);
  stopServer = server.stop;
  // This DOM would load the fresh page into the window the test itself runs in. It takes over the
  // address and stays; that a browser loads the page is shown by e2e/sign-out-live.spec.ts.
  navigation.disableMainFrameNavigation = true;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      requests.push(`${request.method} ${new URL(request.url).pathname}`);
      return Promise.resolve();
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
}, 90_000);

beforeEach(async () => {
  dom.happyDOM.setURL(`${server.origin}/studio/?view=trace#s=an-experiment`);
  await get().loginBrowserUser("alice", password);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => { root.render(<AuthControl />); });
  requests.length = 0;
}, 30_000);

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  held = null;
  sessionStorage.clear();
  setStudioAuthToken(null);
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  Object.assign(navigation, follows);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await stopServer?.();
});

/** The open dialog, or `null`. */
const dialog = () => host.querySelector<HTMLDialogElement>("dialog[open]");
/** The reason the dialog gives, or `null`. */
const refusal = () => dialog()?.querySelector('[role="alert"]')?.textContent ?? null;
/** The token of the session in this tab's storage. */
const token = () => sessionStorage.getItem(STUDIO_AUTH_STORAGE_KEY);

/**
 * Find a button by its name.
 *
 * @param name - Its label or its text.
 * @returns The button.
 */
function button(name: string): HTMLButtonElement {
  const found = Array.from(host.querySelectorAll("button"))
    .find((item) => item.getAttribute("aria-label") === name || item.textContent === name);
  if (found === undefined) throw new Error(`The page has no button "${name}".`);
  return found;
}

/** The dialog's field for the project's name. */
function field(): HTMLInputElement {
  const found = dialog()?.querySelector("input");
  if (found == null) throw new Error("The dialog has no field.");
  return found;
}

/**
 * Write into the dialog's field as a person does.
 *
 * @param text - The name of the project.
 */
function write(text: string): void {
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(field(), text);
    field().dispatchEvent(new Event("input", { bubbles: true }));
  });
}

/** Press "Logout" and get the question. */
function askToLeave(): void {
  act(() => { button("Logout browser session").click(); });
  expect(dialog()).not.toBeNull();
}

/**
 * Press a button and let every request it brings come to its end.
 *
 * @param name - The button's text.
 */
async function press(name: string): Promise<void> {
  await act(async () => { button(name).click(); await dom.happyDOM.waitUntilComplete(); });
}

/**
 * Hold the service's next answer to a path.
 *
 * @param path - The path.
 * @returns Lets the answer through.
 */
function holdAnswer(path: string): () => void {
  let release: () => void = () => undefined;
  held = { path, until: new Promise((resolve) => { release = resolve; }) };
  return release;
}

/**
 * Act on the store as another part of the page does, and let the page follow.
 *
 * @param action - The action.
 */
async function elsewhere(action: () => unknown): Promise<void> {
  await act(async () => { await action(); });
}

/**
 * Change the work on the page. The run that follows by itself comes to its end first, so it is none of
 * the requests a case looks at.
 *
 * @param duration - The new duration of the experiment.
 */
async function change(duration: number): Promise<void> {
  requests.length = 0;
  await elsewhere(async () => {
    get().setDuration(duration);
    await expect.poll(() => requests, { timeout: 10_000 }).toContain("POST /api/simulate");
    await dom.happyDOM.waitUntilComplete();
  });
  requests.length = 0;
}

/** The names of the projects the service holds, asked for by the same person signed in again. */
async function heldProjects(): Promise<string[]> {
  await elsewhere(() => get().loginBrowserUser("alice", password));
  return (await listProjects()).map((project) => project.name);
}

/**
 * Sign in with the page's form.
 *
 * @param secret - What the person types as the password.
 */
async function signIn(secret: string): Promise<void> {
  const typed = { username: "alice", password: secret };
  for (const [name, value] of Object.entries(typed)) {
    const input = host.querySelector<HTMLInputElement>(`input[name="${name}"]`);
    if (input === null) throw new Error(`The form has no ${name}.`);
    input.value = value;
  }
  await press("Login browser session");
}

/** The store as the page starts with it when it is loaded afresh in this tab. */
async function freshStore() {
  vi.resetModules();
  return (await import("../stores/studio")).useStudioStore.getState();
}

it("signs in with what the form holds, and keeps the work of a session that ended by itself", async () => {
  await change(55);
  await logoutStudioBrowserUser();
  await elsewhere(() => get().loadAuthSession());
  expect(host.querySelector(".auth-error")?.textContent).toBeTruthy();
  await signIn("not the password");
  expect(host.querySelector('.auth-error[role="alert"]')?.textContent).toBe(get().authError);
  expect(token()).toBeNull();
  await signIn(password);
  expect(host.querySelector(".auth-error")).toBeNull();
  expect(host.querySelector(".auth-control")?.textContent).toContain("alice");
  expect((await fetchStudioAuthSession()).principal_id).toBe("alice");
  expect(get().duration).toBe(55);
}, 60_000);

it("asks what is to become of the work, and signs nobody out who stays", async () => {
  await change(123);
  const left = token();
  for (const stay of [() => { button("Stay signed in").click(); }, () => { dialog()?.close(); }]) {
    askToLeave();
    expect(field().value).toBe("");
    expect(button("Save and sign out").disabled).toBe(true);
    expect(document.activeElement).toBe(field());
    await act(async () => { stay(); await dom.happyDOM.waitUntilComplete(); });
    expect(dialog()).toBeNull();
  }
  expect(requests).toEqual([]);
  expect(token()).toBe(left);
  expect(get()).toMatchObject({ duration: 123, authSession: { principal_id: "alice" } });
  expect(window.location.hash).toBe("#s=an-experiment");
}, 60_000);

it("closes the work without saving it, ends the session and leaves nothing of it in the tab", async () => {
  const ended = token();
  sessionStorage.setItem("sc-studio-cohort-job", "a-laboratory-job");
  sessionStorage.setItem("sc-neurocore-current-graph-workspace", "a-workspace");
  sessionStorage.setItem("another-application", "its own");
  askToLeave();
  await press("Close without saving");
  expect(requests).toEqual([`POST ${LOGOUT}`]);
  expect(sessionStorage.getItem("another-application")).toBe("its own");
  expect(Object.keys(sessionStorage).filter((key) => sessionStorage.getItem(key) !== "")).toEqual(["another-application"]);
  expect(window.location.href).toBe(`${server.origin}/studio/?view=trace`);
  // The old page runs on until the fresh one arrives, so a late answer can store its receipts again.
  sessionStorage.setItem("sc-studio-fit-job", "a-late-receipt");
  sessionStorage.setItem("sc-neurocore-current-graph-workspace", "a-late-workspace");
  const fresh = await freshStore();
  expect(Object.keys(sessionStorage)).toEqual(["another-application"]);
  expect(fresh.authError).toBeNull();
  expect(fresh.graphWorkspaceId).not.toBe("a-late-workspace");
  setStudioAuthToken(ended);
  await expect(fetchStudioAuthSession()).rejects.toThrow();
  expect(await heldProjects()).toEqual([]);
}, 60_000);

it("saves the work to the project it was opened from, and signs out once the service has it", async () => {
  await saveProject("opened", { equations: ["dv/dt = -v"], duration: 5 }, null);
  await elsewhere(() => get().loadProjectFromServer("opened"));
  await change(321);
  askToLeave();
  expect(field().value).toBe("opened");
  // A stray blank does not make it another project, whose name would be taken.
  write(" opened ");
  requests.length = 0;
  await press("Save and sign out");
  expect(requests).toEqual([`POST ${SAVE}`, "GET /api/project/list", `POST ${LOGOUT}`]);
  expect(token()).toBeNull();
  expect(window.location.hash).toBe("");
  expect(await heldProjects()).toContain("opened");
  expect(await loadProject("opened")).toMatchObject({ revision: 2, state: { duration: 321 } });
}, 60_000);

it("tells why a save was refused, keeps the person signed in, and saves under another name", async () => {
  await saveProject("shared", { equations: ["dv/dt = -v"], duration: 5 }, null);
  await elsewhere(() => get().loadProjectFromServer("shared"));
  await saveProject("shared", { duration: 6 }, 1);
  await change(77);
  askToLeave();
  requests.length = 0;
  await press("Save and sign out");
  expect(requests).toEqual([`POST ${SAVE}`]);
  expect(get().projectSaveNotice?.message).toBeTruthy();
  expect(refusal()).toBe(`Not saved, and you are still signed in: ${String(get().projectSaveNotice?.message)}`);
  expect((await fetchStudioAuthSession()).principal_id).toBe("alice");
  expect(field().disabled).toBe(false);

  write("  shared by alice  ");
  const release = holdAnswer(SAVE);
  act(() => { button("Save and sign out").click(); });
  // While the save is on its way there is no old reason to read and nothing to press.
  expect(refusal()).toBeNull();
  expect([field(), button("Stay signed in"), button("Close without saving"), button("Save and sign out")]
    .map((control) => control.disabled)).toEqual([true, true, true, true]);
  await act(async () => { release(); await dom.happyDOM.waitUntilComplete(); });
  expect(token()).toBeNull();
  expect(await heldProjects()).toContain("shared by alice");
  expect(await loadProject("shared by alice")).toMatchObject({ state: { duration: 77 } });
  expect(await loadProject("shared")).toMatchObject({ revision: 2, state: { duration: 6 } });
}, 60_000);

it("signs nobody out who closes the question while the save is on its way", async () => {
  askToLeave();
  write("kept");
  const release = holdAnswer(SAVE);
  act(() => { button("Save and sign out").click(); });
  act(() => { dialog()?.close(); });
  expect(dialog()).toBeNull();
  await act(async () => { release(); await dom.happyDOM.waitUntilComplete(); });
  expect(requests).toEqual([`POST ${SAVE}`, "GET /api/project/list"]);
  expect((await fetchStudioAuthSession()).principal_id).toBe("alice");
  expect(await heldProjects()).toContain("kept");
}, 60_000);

it("ends only once while the sign-out is on its way", async () => {
  askToLeave();
  write("not saved");
  const release = holdAnswer(LOGOUT);
  act(() => { button("Close without saving").click(); });
  expect(button("Close without saving").disabled).toBe(true);
  expect(button("Save and sign out").disabled).toBe(true);
  await act(async () => { release(); await dom.happyDOM.waitUntilComplete(); });
  expect(requests).toEqual([`POST ${LOGOUT}`]);
}, 60_000);

it("leaves the page although the service refuses the sign-out, and the fresh page tells it once", async () => {
  // The same person has ended this session from somewhere else, so the service no longer knows it.
  await logoutStudioBrowserUser();
  const reason = await logoutStudioBrowserUser().then(() => "", (error: unknown) => error instanceof Error ? error.message : "");
  expect(reason).not.toBe("");
  askToLeave();
  await press("Close without saving");
  expect(token()).toBeNull();
  expect(window.location.hash).toBe("");

  const fresh = await freshStore();
  expect(fresh.authError).toBe(`This page has signed out, but the service did not confirm it: ${reason}`);
  // It is an ordinary start from now on: a receipt of the next person stays, and nothing is told again.
  sessionStorage.setItem("sc-studio-fit-job", "a-receipt-of-the-next-person");
  expect((await freshStore()).authError).toBeNull();
  expect(sessionStorage.getItem("sc-studio-fit-job")).toBe("a-receipt-of-the-next-person");
}, 60_000);

it("keeps what is typed into the dialog from the workbench's shortcuts", () => {
  const heard: string[] = [];
  const shortcut = (event: KeyboardEvent) => { heard.push(event.key); };
  window.addEventListener("keydown", shortcut);
  try {
    host.dispatchEvent(new KeyboardEvent("keydown", { key: "1", bubbles: true }));
    askToLeave();
    act(() => { button("Stay signed in").dispatchEvent(new KeyboardEvent("keydown", { key: "2", bubbles: true })); });
    expect(heard).toEqual(["1"]);
  } finally {
    window.removeEventListener("keydown", shortcut);
  }
});
