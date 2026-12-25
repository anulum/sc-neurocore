// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The form of a refused edit when several saves are refused, on the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { loadProject, saveProject } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import RefusedProjectEdit from "./RefusedProjectEdit";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const SAVE = "/api/project/save", BRANCH = "/branch-refused-edit";
let server: CandidateTestServer | undefined;
/** Answers to keep from the page, in the order in which their requests are answered. */
const holds: { path: string; arrived: () => void; gate: Promise<void> }[] = [];
/** Lets every kept answer through; called after each case, so a failed one leaves none behind. */
const releases: (() => void)[] = [];
let host: HTMLElement;
let root: Root;
let name = "";

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    // The answer is held, not read and not changed.
    afterAsyncResponse: async ({ request }) => {
      const at = holds.findIndex(({ path }) => new URL(request.url).pathname.endsWith(path));
      const [held] = at < 0 ? [] : holds.splice(at, 1);
      held?.arrived();
      await held?.gate;
    },
  };
}, 90_000);

beforeEach(async () => {
  name = `shared-${crypto.randomUUID()}`;
  useStudioStore.setState({ sourceMode: "ode", duration: 100 });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<RefusedProjectEdit />);
  await get().saveProjectToServer(name);
  // Another editor moves the project on.
  await saveProject(name, { duration: 90 }, 1);
  expect(get()).toMatchObject({ projectRevision: { name, revision: 1 }, refusedEdits: [] });
}, 60_000);

afterEach(async () => {
  for (const release of releases.splice(0)) release();
  holds.length = 0;
  await dom.happyDOM.waitUntilComplete();
  root.unmount();
  host.remove();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Keep the next answer of a kind from the page.
 *
 * @param path - How its address ends.
 * @returns How to wait until the service has answered, and how to let the answer through.
 */
function holdAnswer(path: string): { answered: Promise<void>; release: () => void } {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  const answered = new Promise<void>((resolve) => { holds.push({ path, arrived: resolve, gate }); });
  return { answered, release };
}

/**
 * Save the work with a duration of its own, and keep the refusal from the page.
 *
 * @param duration - The duration.
 * @returns Lets the page have the refusal, and waits until it has it.
 */
async function submit(duration: number): Promise<() => Promise<void>> {
  useStudioStore.setState({ duration });
  const answer = holdAnswer(SAVE);
  const saving = get().saveProjectToServer(name);
  await answer.answered;
  return async () => { answer.release(); await saving; };
}

/** The button with a text, if the page has it. */
const button = (text: string) => [...host.querySelectorAll("button")].find((one) => one.textContent.trim() === text);
/** Open the project's newest revision and give the work there a duration of its own. */
async function reopen(duration: number): Promise<void> {
  await get().loadProjectFromServer(name);
  await expect.poll(() => get().projectRevision?.revision).toBe(2);
  useStudioStore.setState({ duration });
}

const forms = () => Array.from(host.querySelectorAll("form"));
const form = () => host.querySelector("form");
/** The field for the name of the branch. */
function field(): HTMLInputElement {
  const input = form()?.querySelector("input");
  if (!input) throw new Error("The page offers no refused edit.");
  return input;
}
const offered = () => get().refusedEdits.map(({ state }) => state.duration);
/** Whether the page lets the reader keep an edit now; it does not while another one is being kept. */
const canKeep = () => host.querySelector<HTMLButtonElement>("form button")?.disabled === false;
/** What the project holds that a refused edit was kept as. */
const keptAs = async (branch: string) => (await loadProject(branch)).state;

describe("a refused edit", () => {
  it("stays on offer when other work is saved under its name, and can still be kept", async () => {
    await (await submit(110))();
    await reopen(130);
    await get().saveProjectToServer(name);
    expect(get()).toMatchObject({ projectRevision: { name, revision: 3 }, projectSaveNotice: null });
    expect(offered()).toEqual([110]);
    await expect.poll(form).not.toBeNull();
    const branch = `${name}-kept`;
    field().value = branch;
    form()?.requestSubmit();
    await expect.poll(() => host.textContent, { timeout: 30_000 }).toContain(`Kept as "${branch}".`);
    expect(await keptAs(branch)).toMatchObject({ duration: 110 });
    expect(await loadProject(name)).toMatchObject({ state: { duration: 130 } });
  }, 60_000);

  it("is settled by a save that holds the same", async () => {
    await (await submit(110))();
    const [edit] = get().refusedEdits;
    await get().loadProjectFromServer(name);
    await expect.poll(() => get().projectRevision?.revision).toBe(2);
    useStudioStore.setState(edit?.state ?? {});
    await get().saveProjectToServer(name);
    expect(get()).toMatchObject({ projectRevision: { name, revision: 3 }, refusedEdits: [] });
  }, 60_000);

  it("is let go only after a second press, and not while an edit is being kept", async () => {
    await (await submit(110))();
    await expect.poll(form).not.toBeNull();
    button("Discard refused edit")?.click();
    await expect.poll(() => host.querySelector('[role="group"]')?.textContent).toContain("This edit is saved nowhere.");
    button("Leave it here")?.click();
    await expect.poll(() => button("Discard refused edit")).toBeDefined();
    expect(offered()).toEqual([110]);

    button("Discard refused edit")?.click();
    await expect.poll(() => button("Discard it for good")).toBeDefined();
    const answer = holdAnswer(BRANCH);
    form()?.requestSubmit();
    await answer.answered;
    await expect.poll(() => button("Discard it for good")?.disabled).toBe(true);
    const [edit] = get().refusedEdits;
    get().discardRefusedEdit(edit?.submission ?? NaN);
    expect(offered()).toEqual([110]);
    answer.release();
    await expect.poll(offered, { timeout: 30_000 }).toEqual([]);
    expect(await keptAs(`${name} (from revision 1)`)).toMatchObject({ duration: 110 });
  }, 60_000);

  it("that is discarded is gone, and the one beside it stays", async () => {
    await (await submit(110))();
    await reopen(130);
    await saveProject(name, { duration: 95 }, 2);
    await (await submit(130))();
    await expect.poll(() => forms().length).toBe(2);
    const discard = () => [...forms()[0]?.querySelectorAll("button") ?? []].at(-1);
    expect(discard()?.textContent).toBe("Discard refused edit");
    discard()?.click();
    await expect.poll(() => button("Discard it for good")).toBeDefined();
    button("Discard it for good")?.click();
    await expect.poll(() => forms().length).toBe(1);
    expect(offered()).toEqual([130]);
    expect(form()?.getAttribute("aria-label")).toBe("Keep refused edit");
  }, 60_000);
});

describe("two edits that are refused", () => {
  it("in the order they were submitted are offered one after the other, each with a name of its own", async () => {
    const [first, second] = [await submit(110), await submit(120)];
    await first();
    expect(offered()).toEqual([110]);
    await expect.poll(form).not.toBeNull();
    field().value = "for the first";
    await second();
    expect(offered()).toEqual([120]);
    await expect.poll(() => field().value).toBe("");
  }, 60_000);

  it("in the other order leave the later one and the name entered for it, and that one is kept", async () => {
    const [first, second] = [await submit(110), await submit(120)];
    await second();
    await expect.poll(form).not.toBeNull();
    const { refusedEdits, projectSaveNotice } = get();
    const branch = `${name}-kept`;
    field().value = branch;
    await first();
    expect(get()).toMatchObject({ projectSaveNotice, error: null });
    expect(get().refusedEdits).toBe(refusedEdits);
    expect(field().value).toBe(branch);
    form()?.requestSubmit();
    await expect.poll(() => host.textContent, { timeout: 30_000 }).toContain(`Kept as "${branch}".`);
    expect(await keptAs(branch)).toMatchObject({ duration: 120 });
    expect(form()).toBeNull();
  }, 60_000);

  it("are over when the later one was kept: the earlier refusal does not bring the form back", async () => {
    const [first, second] = [await submit(110), await submit(120)];
    await second();
    await expect.poll(form).not.toBeNull();
    const branch = `${name}-kept`;
    field().value = branch;
    form()?.requestSubmit();
    await expect.poll(() => host.textContent, { timeout: 30_000 }).toContain(`Kept as "${branch}".`);
    await first();
    expect(get()).toMatchObject({ refusedEdits: [], projectSaveNotice: null, error: null, duration: 120 });
    expect(host.textContent).toContain(`Kept as "${branch}".`);
    expect(form()).toBeNull();
    expect(await loadProject(name)).toMatchObject({ state: { duration: 90 } });
  }, 60_000);

  it("while the later one is being kept do not disturb it", async () => {
    const [first, second] = [await submit(110), await submit(120)];
    await second();
    await expect.poll(form).not.toBeNull();
    const branch = `${name}-kept`, answer = holdAnswer(BRANCH);
    field().value = branch;
    form()?.requestSubmit();
    await answer.answered;
    await first();
    answer.release();
    await expect.poll(() => host.textContent, { timeout: 30_000 }).toContain(`Kept as "${branch}".`);
    expect(offered()).toEqual([]);
    expect(await keptAs(branch)).toMatchObject({ duration: 120 });
  }, 60_000);

  it("say what became of the earlier one when it was being kept as the later refusal came", async () => {
    const [first, second] = [await submit(110), await submit(120)];
    await first();
    await expect.poll(form).not.toBeNull();
    const branch = `${name}-kept`, answer = holdAnswer(BRANCH);
    field().value = branch;
    form()?.requestSubmit();
    await answer.answered;
    await second();
    // The new form begins without the name, and waits for the answer to the one before it.
    await expect.poll(() => field().value).toBe("");
    expect(canKeep()).toBe(false);
    answer.release();
    await expect.poll(() => host.textContent, { timeout: 30_000 }).toContain(`The edit submitted before this one was kept as "${branch}".`);
    expect(await keptAs(branch)).toMatchObject({ duration: 110 });
    expect(offered()).toEqual([120]);
    await expect.poll(canKeep, { timeout: 30_000 }).toBe(true);
  }, 60_000);

  it("of different work have a form each, in the order they were submitted, and are kept apart", async () => {
    const left = await submit(110);
    await get().loadProjectFromServer(name, 1);
    const here = await submit(120);
    await here();
    await expect.poll(() => forms().length).toBe(1);
    const branch = `${name}-here`;
    field().value = branch;
    await left();
    await expect.poll(() => forms().map((one) => one.getAttribute("aria-label"))).toEqual(["Keep refused edit, 1 of 2", "Keep refused edit, 2 of 2"]);
    expect(offered()).toEqual([110, 120]);
    expect(forms().map((one) => one.querySelector("input")?.value)).toEqual(["", branch]);
    forms()[1]?.requestSubmit();
    await expect.poll(offered, { timeout: 30_000 }).toEqual([110]);
    expect(await keptAs(branch)).toMatchObject({ duration: 120 });
    await expect.poll(canKeep, { timeout: 30_000 }).toBe(true);
    form()?.requestSubmit();
    await expect.poll(offered, { timeout: 30_000 }).toEqual([]);
    expect(await keptAs(`${name} (from revision 1)`)).toMatchObject({ duration: 110 });
  }, 60_000);
});
