// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the view switcher as mounted: its tabs, its keys and its render timing mark
// @vitest-environment happy-dom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { ViewTab } from "../stores/studio";
import { viewTabGroups, viewTabId, VIEW_PANEL_ID } from "../viewTabs";
import ViewTabs from "./ViewTabs";
import type { ViewTabAvailability } from "./ViewTabs";

const GROUPS = viewTabGroups({ sourceMode: "model", hasPhase: true, hasIsi: true });
const ALL_AVAILABLE = (): ViewTabAvailability => ({ available: true, message: "" });

let root: Root | undefined;
let container: HTMLDivElement;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => { root?.unmount(); await Promise.resolve(); });
  document.body.replaceChildren();
  performance.clearMarks();
});

/**
 * Render the switcher with one view active.
 *
 * @param active - The active view.
 * @param onSelect - What a choice does.
 * @param availability - Each view's availability.
 * @param groups - The views that are listed.
 */
async function show(
  active: ViewTab,
  onSelect: (view: ViewTab) => void = () => undefined,
  availability: (view: ViewTab) => ViewTabAvailability = ALL_AVAILABLE,
  groups = GROUPS,
): Promise<void> {
  await act(async () => {
    root?.render(<ViewTabs active={active} availability={availability} groups={groups} onSelect={onSelect} />);
    await Promise.resolve();
  });
}

/** The view-drawn marks recorded so far. */
function viewMarks(): number {
  return performance.getEntriesByName("studio:view-drawn", "mark").length;
}

describe("ViewTabs", () => {
  it("is one tab list whose selected tab alone is in the Tab order and controls the view panel", async () => {
    await show("trace");
    const tabs = [...container.querySelectorAll<HTMLButtonElement>("[role=tab]")];
    expect(container.querySelectorAll("[role=tablist]")).toHaveLength(1);
    expect(tabs.length).toBe(GROUPS.flatMap((group) => group.views).length);
    const selected = tabs.filter((tab) => tab.getAttribute("aria-selected") === "true");
    expect(selected.map((tab) => tab.id)).toEqual([viewTabId("trace")]);
    expect(tabs.filter((tab) => tab.tabIndex === 0)).toEqual(selected);
    expect(tabs.every((tab) => tab.getAttribute("aria-controls") === VIEW_PANEL_ID)).toBe(true);
  });

  it("chooses a view by click and by arrow key, moving the focus with it", async () => {
    const chosen: ViewTab[] = [];
    await show("trace", (view) => { chosen.push(view); });
    const tabs = [...container.querySelectorAll<HTMLButtonElement>("[role=tab]")];
    const second = tabs[1];
    if (!second) throw new Error("the switcher has one tab only");
    await act(async () => { second.click(); await Promise.resolve(); });
    const next = GROUPS.flatMap((group) => group.views)[1]?.view;
    expect(chosen).toEqual([next]);
    await act(async () => {
      tabs[0]?.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
      await Promise.resolve();
    });
    expect(document.activeElement).toBe(second);
    expect(chosen).toEqual([next, next]);
  });

  it("leaves every other key to the browser", async () => {
    const chosen: ViewTab[] = [];
    await show("trace", (view) => { chosen.push(view); });
    const selected = container.querySelector<HTMLButtonElement>("[role=tab][aria-selected=true]");
    selected?.focus();
    const keys = ["a", "Tab", "ArrowDown", "Escape"].map((key) => new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
    await act(async () => { for (const key of keys) selected?.dispatchEvent(key); await Promise.resolve(); });
    expect(keys.map((key) => key.defaultPrevented)).toEqual([false, false, false, false]);
    expect(document.activeElement).toBe(selected);
    expect(chosen).toEqual([]);
  });

  it("is reached with Tab at its first open view while the active one is not listed", async () => {
    // As with a result that has no phase plane, while the page still shows that view.
    const listed = viewTabGroups({ sourceMode: "model", hasPhase: false, hasIsi: false });
    const [first, second] = listed.flatMap((group) => group.views).map(({ view }) => view);
    await show("phase", undefined, (view) => ({ available: view !== first, message: "" }), listed);
    const tabs = [...container.querySelectorAll<HTMLButtonElement>("[role=tab]")];
    expect(tabs.filter((tab) => tab.getAttribute("aria-selected") === "true")).toEqual([]);
    expect(tabs.filter((tab) => tab.tabIndex === 0).map((tab) => tab.id)).toEqual([viewTabId(second ?? "trace")]);
  });

  it("keeps an unavailable view out of reach and says why", async () => {
    await show("trace", undefined, (view) => (view === "trace" ? ALL_AVAILABLE() : { available: false, message: "Run first" }));
    const disabled = [...container.querySelectorAll<HTMLButtonElement>("[role=tab]")].filter((tab) => tab.disabled);
    expect(disabled.length).toBeGreaterThan(0);
    expect(disabled.every((tab) => tab.title === "Run first")).toBe(true);
  });

  it("marks a drawn view once per change of the active view, and not when first shown", async () => {
    await show("trace");
    expect(viewMarks()).toBe(0);
    await show("trace");
    expect(viewMarks()).toBe(0);
    await show("phase");
    expect(viewMarks()).toBe(1);
    await show("phase");
    await show("isi");
    expect(viewMarks()).toBe(2);
  });

  it("draws the same markup in a browser without such marks", async () => {
    await show("trace");
    await show("phase");
    const marked = container.innerHTML;
    await act(async () => { root?.unmount(); await Promise.resolve(); });
    root = createRoot(container);
    performance.clearMarks();
    // A page without User Timing has no such method; this DOM has it. The case above reads its real marks.
    Object.defineProperty(performance, "mark", { configurable: true, value: undefined });
    try {
      await show("trace");
      await show("phase");
    } finally {
      Reflect.deleteProperty(performance, "mark");
    }
    expect(container.innerHTML).toBe(marked);
    expect(viewMarks()).toBe(0);
  });
});
