// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the keyboard help overlay and the keys it must leave to text controls
// @vitest-environment happy-dom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import KeyboardHelp from "./KeyboardHelp";

let root: Root | undefined;
let container: HTMLDivElement;

beforeEach(async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => { root?.render(<KeyboardHelp />); await Promise.resolve(); });
});

afterEach(async () => {
  await act(async () => { root?.unmount(); await Promise.resolve(); });
  document.body.replaceChildren();
  vi.unstubAllGlobals();
});

/**
 * Press a key on a target, as the browser delivers it, and report whether the help took it.
 *
 * @param key - The key's value.
 * @param target - Where focus is.
 * @returns Whether the key's default action was prevented.
 */
async function press(
  key: string, target: Element = document.activeElement ?? document.body, options: KeyboardEventInit = {},
): Promise<boolean> {
  const event = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...options });
  await act(async () => { target.dispatchEvent(event); await Promise.resolve(); });
  return event.defaultPrevented;
}

/**
 * Add a control to the page, outside the help.
 *
 * @param markup - The control's HTML, with the focused element marked ``data-focus``.
 * @returns The marked element.
 */
function control(markup: string): Element {
  const host = document.createElement("div");
  host.innerHTML = markup;
  document.body.append(host);
  const target = host.querySelector("[data-focus]");
  if (target === null) throw new Error("no element is marked data-focus");
  return target;
}

/** The help dialog, or null while it is closed. */
function help(): HTMLDialogElement | null {
  return document.querySelector<HTMLDialogElement>('dialog[open][aria-labelledby="keyboard-help-title"]');
}

describe("KeyboardHelp", () => {
  it("opens and closes on ? pressed outside a text control, and takes the key", async () => {
    expect(help()).toBeNull();
    expect(await press("?")).toBe(true);
    expect(help()).not.toBeNull();
    expect(await press("?")).toBe(true);
    expect(help()).toBeNull();
  });

  it("opens on / too, which is ? without Shift on many layouts", async () => {
    expect(await press("/")).toBe(true);
    expect(help()).not.toBeNull();
  });

  it("keeps commands and composed input available with the help open or closed", async () => {
    expect(await press("/", document.body, { ctrlKey: true })).toBe(false);
    expect(await press("?", document.body, { isComposing: true })).toBe(false);
    expect(help()).toBeNull();
    expect(await press("?", document.body, { shiftKey: true })).toBe(true);
    expect(await press("/", document.activeElement ?? document.body, { metaKey: true })).toBe(false);
    expect(await press("?", document.activeElement ?? document.body, { isComposing: true })).toBe(false);
    expect(help()).not.toBeNull();
    expect(await press("?", document.activeElement ?? document.body, { shiftKey: true })).toBe(true);
    expect(help()).toBeNull();
  });

  it("still opens with focus on a button or a link, which type no text", async () => {
    expect(await press("?", control("<button data-focus>Run</button>"))).toBe(true);
    expect(await press("?")).toBe(true);
    expect(await press("?", control('<a data-focus href="/docs">Manual</a>'))).toBe(true);
    expect(help()).not.toBeNull();
  });

  it.each([
    ['<input data-focus aria-label="Search models">', "a search field"],
    ["<textarea data-focus></textarea>", "a text area"],
    // Monaco in Chromium focuses a div with role textbox that receives text through EditContext.
    ['<div class="monaco-editor"><div class="native-edit-context" role="textbox" tabindex="0" data-focus></div></div>', "a code editor's EditContext element"],
    ['<div role="textbox" tabindex="0"><span data-focus>dv</span></div>', "content inside a textbox"],
    ['<div role="searchbox" tabindex="0" data-focus></div>', "a searchbox"],
    ['<div role="combobox" tabindex="0" data-focus></div>', "a combobox"],
    ['<div role="spinbutton" tabindex="0" data-focus></div>', "a spinbutton"],
    ["<select data-focus><option>synthetic</option></select>", "a select"],
    ['<div contenteditable="true" data-focus></div>', "an editable region"],
  ])("leaves / and ? to %s, so they are typed there", async (markup) => {
    const target = control(markup);
    expect(await press("/", target)).toBe(false);
    expect(await press("?", target)).toBe(false);
    expect(help()).toBeNull();
  });

  it("treats content marked not editable as outside a text control", async () => {
    expect(await press("?", control('<div contenteditable="false" data-focus>Read-only</div>'))).toBe(true);
    expect(help()).not.toBeNull();
  });

  it("contains forward and reverse tabbing on its named close control", async () => {
    await press("?");
    const close = help()?.querySelector<HTMLButtonElement>("button");
    if (close === undefined || close === null) throw new Error("the close control is missing");
    expect(close.textContent.trim()).toBe("Close keyboard shortcuts");
    expect(document.activeElement).toBe(close);
    expect(await press("Tab", close)).toBe(true);
    expect(await press("Tab", close, { shiftKey: true })).toBe(true);
    expect(document.activeElement).toBe(close);
    close.blur();
    expect(await press("Tab", document.body)).toBe(true);
    expect(document.activeElement).toBe(close);
    await act(async () => { close.click(); });
    expect(help()).toBeNull();
  });

  it.each(["Import trace", "Welcome to Studio", "Hardware catalogue"])(
    "keeps help closed for both buttons of an open %s dialogue",
    async (label) => {
      const modal = document.createElement("dialog");
      modal.setAttribute("aria-label", label);
      modal.innerHTML = "<button>Cancel</button><button>OK</button>";
      document.body.append(modal);
      modal.showModal();
      for (const button of modal.querySelectorAll("button")) {
        button.focus();
        expect(await press("?")).toBe(false);
        expect(await press("/")).toBe(false);
        expect(help()).toBeNull();
      }
      modal.close();
      expect(await press("?", document.body)).toBe(true);
      modal.showModal();
      modal.querySelector("button")?.focus();
      expect(await press("Tab")).toBe(false);
      expect(help()).not.toBeNull();
    },
  );

  it("opens only once for a held shortcut, and respects keys consumed by a host", async () => {
    const blocked = control("<button data-focus>Host control</button>");
    blocked.addEventListener("keydown", (event) => { event.preventDefault(); });
    expect(await press("?", blocked)).toBe(true);
    expect(help()).toBeNull();
    expect(await press("?", document.body, { repeat: true })).toBe(false);
    expect(help()).toBeNull();
    expect(await press("?", document.body)).toBe(true);
    expect(await press("?", document.activeElement ?? document.body, { repeat: true })).toBe(true);
    expect(help()).not.toBeNull();
  });

  it("is a labelled modal dialog that lists every shortcut", async () => {
    await press("?");
    const panel = help();
    expect(panel?.getAttribute("aria-modal")).toBe("true");
    expect(document.getElementById("keyboard-help-title")?.textContent.trim()).toBe("Keyboard shortcuts");
    expect(panel?.querySelectorAll("kbd").length ?? 0).toBeGreaterThanOrEqual(12);
    expect(panel?.textContent).toContain("Toggle this help");
  });

  it("closes when the backdrop is clicked, and not when the panel is", async () => {
    await press("?");
    await act(async () => { help()?.querySelector<HTMLElement>("h2")?.click(); });
    expect(help()).not.toBeNull();
    await act(async () => { help()?.click(); });
    expect(help()).toBeNull();
  });

  it("ignores other keys", async () => {
    expect(await press("a")).toBe(false);
    expect(await press("Enter")).toBe(false);
    expect(help()).toBeNull();
  });

  it("stops listening when it is removed", async () => {
    await act(async () => { root?.unmount(); await Promise.resolve(); });
    root = undefined;
    expect(await press("?")).toBe(false);
  });
});
