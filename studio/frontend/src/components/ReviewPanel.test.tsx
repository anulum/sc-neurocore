// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Review threads remain bound to their saved project revision
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { deleteProject } from "../api/client";
import { addReviewComment, listReviewComments, saveProject } from "../api/projectApi";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import ReviewPanel from "./ReviewPanel";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 90_000);
beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<ReviewPanel />);
});
afterEach(async () => {
  root.unmount();
  host.remove();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
});
afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Open a saved revision, as loading or saving it does.
 *
 * @param saved - What the service answered to the save.
 */
function open({ name, revision, project_id: projectId, state_sha256: stateSha256 }: Awaited<ReturnType<typeof saveProject>>): void {
  useStudioStore.setState({ projectRevision: { name, revision, projectId, stateSha256 } });
}

/** What the panel says is wrong, or nothing. */
const alert = () => host.querySelector('[role="alert"]')?.textContent ?? "";

/** The comments the panel shows, in reading order. */
const shown = () => Array.from(host.querySelectorAll("li p"), (comment) => comment.textContent);

/**
 * A button of the panel.
 *
 * @param label - Its text.
 * @returns The button.
 */
function button(label: string): HTMLButtonElement {
  const found = Array.from(host.querySelectorAll("button")).find((item) => item.textContent === label);
  if (found === undefined) throw new Error(`The panel has no ${label}: ${host.textContent}`);
  return found;
}

/** The field the comment is written in. */
function field(): HTMLTextAreaElement {
  const input = host.querySelector("textarea");
  if (input === null) throw new Error("The panel has no field for a comment.");
  return input;
}

/**
 * Write a comment as a person does.
 *
 * @param text - The comment.
 */
async function write(text: string): Promise<void> {
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set?.call(field(), text);
  field().dispatchEvent(new Event("input", { bubbles: true }));
  await expect.poll(() => button("Add comment").disabled).toBe(false);
}

it("shows a persisted reply under its parent and keeps it off a different revision", async () => {
  const name = "revision-review";
  const first = await saveProject(name, { duration: 120 });
  const question = "Why was the run window extended?";
  const { comment_id } = await addReviewComment(name, first.revision, question, null);
  const response = "The additional interval captures the full oscillation.";
  await addReviewComment(name, first.revision, response, comment_id);

  open(first);
  await expect.poll(shown).toEqual([question, response]);
  expect(host.querySelector('ul[aria-label="Comments"] > li > ul > li')?.textContent).toContain(response);

  open(await saveProject(name, { duration: 180 }, first.revision));
  await expect.poll(() => host.textContent).toContain("No comments on this revision yet.");
  expect(host.querySelector("h2")?.textContent).toBe(`Review of ${name}, revision 2`);
  expect(shown()).toEqual([]);

  const original = await listReviewComments(name, first.revision);
  expect(original.comments).toContainEqual(expect.objectContaining({ body: response, reply_to: comment_id }));
}, 65_000);

it("does not comment on another project that took the name of the one under review, and keeps what was written", async () => {
  const name = "replaced-review";
  const mine = await saveProject(name, { duration: 120 });
  await addReviewComment(name, 1, "Mine", null);
  open(mine);
  await expect.poll(shown).toEqual(["Mine"]);
  await write("Meant for the first project");

  // Another tab deletes the project and saves a new one under its name.
  await deleteProject(name);
  const other = await saveProject(name, { duration: 7 });
  expect(other).toMatchObject({ name, revision: mine.revision });
  button("Add comment").click();
  await expect.poll(alert).toMatch(/no longer holds the project .* Nothing was changed/);
  expect(field().value).toBe("Meant for the first project");
  expect((await listReviewComments(name, 1)).comments).toEqual([]);

  // Opened as what it is now, the revision of the same number is a discussion of its own.
  open(other);
  await expect.poll(() => host.textContent).toContain("No comments on this revision yet.");
  expect([field().value, alert()]).toEqual(["", ""]);
  await write("Meant for the second project");
  button("Add comment").click();
  await expect.poll(shown).toEqual(["Meant for the second project"]);

  // The first one, still open somewhere, does not show the other's discussion as its own.
  open(mine);
  await expect.poll(alert).toBe("This name holds another project now, so its comments are not shown here. "
    + "Save your work under another name, or open the project again.");
  expect(shown()).toEqual([]);
  expect(host.textContent).not.toContain("No comments");
  expect(button("Add comment").disabled).toBe(true);

  // A view that was never told which project it opened is judged by the name, as before.
  useStudioStore.setState({ projectRevision: { name, revision: 1, projectId: null, stateSha256: null } });
  await expect.poll(shown).toEqual(["Meant for the second project"]);
  expect(alert()).toBe("");
}, 65_000);

it("does not show a late answer about the project before under the one that took its name", async () => {
  const name = "late-review";
  const mine = await saveProject(name, { duration: 100 });
  await addReviewComment(name, 1, "Said about the first project", null);
  let release: () => void = () => undefined;
  let answered = false;
  const until = new Promise<void>((settle) => { release = settle; });
  // Holds the service's answer to the first view; nothing in it is read or changed.
  settings.interceptor = {
    afterAsyncResponse: async ({ request }) => {
      if (!new URL(request.url).pathname.endsWith("/comments") || answered) return;
      answered = true;
      await until;
    },
  };
  try {
    open(mine);
    await expect.poll(() => answered, { timeout: 10_000 }).toBe(true);
    await deleteProject(name);
    const other = await saveProject(name, { duration: 110 });
    await addReviewComment(name, 1, "Said about the second project", null);
    open(other);
    await expect.poll(shown).toEqual(["Said about the second project"]);
  } finally {
    release();
    settings.interceptor = original.interceptor;
  }
  await dom.happyDOM.waitUntilComplete();
  expect(shown()).toEqual(["Said about the second project"]);
  expect(alert()).toBe("");
}, 65_000);
