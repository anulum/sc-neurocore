// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the page asks for in its text prompt, and what it does with the answer

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import App from "../App";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;
/** The paths the page has written to since the case began. */
const written: string[] = [];

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    // Notes the way of a departing request and leaves it as it is.
    beforeAsyncRequest: ({ request }) => {
      if (request.method === "POST") written.push(new URL(request.url).pathname);
      return Promise.resolve();
    },
  };
}, 90_000);

beforeEach(async () => {
  localStorage.clear();
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  dom.happyDOM.setURL(server?.origin ?? "");
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await act(async () => { root.render(<App />); await dom.happyDOM.waitUntilComplete(); });
  written.length = 0;
}, 90_000);

afterEach(async () => {
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/**
 * Find the one element of a kind that a selector names.
 *
 * @param kind - The kind of element.
 * @param selector - The selector.
 * @param within - Where to look.
 * @returns The element.
 */
function one<T extends Element>(kind: abstract new () => T, selector: string, within: Element = host): T {
  const found = [...within.querySelectorAll(selector)];
  const [element] = found;
  if (found.length !== 1 || !(element instanceof kind)) throw new Error(`${String(found.length)} elements match ${selector}.`);
  return element;
}

/** The prompt. The page holds another dialog, the list of its keys. */
const prompt = () => one(HTMLDialogElement, "dialog.text-prompt");

/**
 * What the prompt asks for.
 *
 * @returns Its heading, the label of its field and the names of its buttons; nothing while it is closed.
 */
function asks(): string[] | null {
  if (!prompt().open) return null;
  return [
    one(HTMLHeadingElement, "h2", prompt()).textContent,
    one(HTMLSpanElement, "label > span", prompt()).textContent,
    ...Array.from(prompt().querySelectorAll("button"), (button) => button.textContent),
  ];
}

/**
 * Find a button by the name that a reader is told.
 *
 * @param name - Its name.
 * @param within - Where to look.
 * @returns The button.
 */
function button(name: string, within: Element = host): HTMLButtonElement {
  const found = [...within.querySelectorAll("button")].find((item) => (item.getAttribute("aria-label") ?? item.textContent.trim()) === name);
  if (found === undefined) throw new Error(`The page offers no "${name}".`);
  return found;
}

/**
 * Press a button and wait for what it asks the service.
 *
 * @param name - Its name.
 * @param within - Where to look.
 */
async function press(name: string, within: Element = host): Promise<void> {
  await act(async () => { button(name, within).click(); await dom.happyDOM.waitUntilComplete(); });
}

/** The field of the open prompt. */
const field = () => {
  const [found] = prompt().querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("label input, label textarea");
  if (found === undefined) throw new Error("The prompt has no field.");
  return found;
};

/**
 * Type a text into the prompt's field.
 *
 * @param text - The text.
 */
async function type(text: string): Promise<void> {
  const target = field();
  await act(async () => {
    Reflect.set(target instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype, "value", text, target);
    target.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

/** The names of the sessions that this browser holds. */
const sessions = () => get().savedSessions.map(({ name }) => name);

describe("the text prompt of the page", { timeout: 60_000 }, () => {
  it("is closed and empty until the page asks for something, and named by its heading then", async () => {
    expect([prompt().open, prompt().childElementCount]).toEqual([false, 0]);
    await press("Save session");
    expect(asks()).toEqual(["Save session", "Session name", "Cancel", "Save"]);
    const named = document.getElementById(prompt().getAttribute("aria-labelledby") ?? "");
    expect(named?.textContent).toBe("Save session");
    expect([field().tagName, field().getAttribute("type")]).toEqual(["INPUT", "text"]);
  });

  it("takes no empty answer, and gives the page the answer without the spaces around it", async () => {
    await press("Save session");
    for (const nothing of ["", "   "]) {
      await type(nothing);
      expect(button("Save", prompt()).disabled).toBe(true);
      // The key Enter sends the form also while its button is disabled.
      await act(async () => { one(HTMLFormElement, "form", prompt()).dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); });
      expect([prompt().open, sessions()]).toEqual([true, []]);
    }
    await type("  before the change ");
    expect(button("Save", prompt()).disabled).toBe(false);
    await press("Save", prompt());
    expect([asks(), prompt().childElementCount, sessions()]).toEqual([null, 0, ["before the change"]]);
  });

  it("asks for a project's name, and the service then holds the project", async () => {
    await press("Save project");
    expect(asks()).toEqual(["Save project", "Project name", "Cancel", "Save"]);
    await type(" asked for ");
    await press("Save", prompt());
    // The page runs the open model by itself as well; of projects it writes this one.
    expect([asks(), written.filter((path) => path.startsWith("/api/project/")), get().projectSaveResult?.name])
      .toEqual([null, ["/api/project/save"], "asked for"]);
  });

  it("takes several lines where a trace is pasted", async () => {
    await press("Import trace");
    expect(asks()).toEqual(["Import trace", "Voltage trace (one value per line, or CSV with time in ms)", "Cancel", "Import"]);
    expect([field().tagName, field().getAttribute("rows")]).toEqual(["TEXTAREA", "8"]);
    const voltage = [-65, -64.5, -60, -52, 20, -75, -72, -69, -67, -66];
    await type(`\n${voltage.join("\n")}\n`);
    await press("Import", prompt());
    expect([asks(), get().error, get().importedTrace?.voltage]).toEqual([null, null, voltage]);
  });

  it.each([
    ["with Cancel", () => press("Cancel", prompt())],
    // The key Escape makes the browser close the dialog, which tells the page so.
    ["with the browser's own close", () => act(async () => { prompt().close(); })],
  ])("is left %s without an answer, and can be opened again", async (_way, leave) => {
    await press("Save session");
    await type("not to be saved");
    await leave();
    expect([asks(), prompt().childElementCount, sessions()]).toEqual([null, 0, []]);
    await press("Save session");
    expect([asks()?.[0], field().value]).toEqual(["Save session", ""]);
  });

  it("keeps what is typed while the page behind it changes, and begins the next request with an empty field", async () => {
    await press("Save session");
    await type("half a na");
    await act(async () => { get().setDuration(120); });
    expect([asks()?.[0], field().value]).toEqual(["Save session", "half a na"]);
    // Asked for something else before it was answered, it does not offer the text for that.
    await press("Save project");
    expect([asks()?.[0], field().value]).toEqual(["Save project", ""]);
  });
});
