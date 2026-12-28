// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — A review comment on its way to the service and back
// @vitest-environment happy-dom

import { appendFile, readFile, writeFile } from "node:fs/promises";
import { once } from "node:events";
import { createServer as createHttpServer, request as forward } from "node:http";
import { createServer } from "node:net";
import { join } from "node:path";
import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { addReviewComment, listProjectRevisions, listReviewComments, saveProject } from "../api/projectApi";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { signOutBegins, signOutEnds } from "../personAtPage";
import { useStudioStore } from "../stores/studio";
import { studioProjectSignedOutState } from "../studioProjectState";
import ReviewPanel from "./ReviewPanel";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
let server: CandidateTestServer | undefined;
/** An address where nothing listens. */
let gone = "";
let host: HTMLElement;
let root: Root | null = null;
let name = "";
/** What is done, once, as the service's answer to a comment reaches the page; the answer is not changed. */
let whenAnswered: (() => Promise<void> | void) | null = null;
/** The comments that left the page. */
let sent = 0;

/** Show the view, as choosing it does. */
function look(): void {
  root = createRoot(host);
  root.render(<ReviewPanel />);
}

/** Choose another view. */
function lookAway(): void {
  root?.unmount();
  root = null;
}

/**
 * Open a revision.
 *
 * @param saved - What the service answered to its save.
 */
function open({ revision, project_id: projectId, state_sha256: stateSha256 }: Awaited<ReturnType<typeof saveProject>>): void {
  useStudioStore.setState({ projectRevision: { name, revision, projectId, stateSha256 } });
}

const alerts = () => Array.from(host.querySelectorAll('[role="alert"]'), ({ textContent }) => textContent);
const shown = () => Array.from(host.querySelectorAll("li p"), ({ textContent }) => textContent);
const stored = async (revision = 1) => (await listReviewComments(name, revision)).comments.map(({ body }) => body);

/** The button with a text, or nothing. */
const button = (label: string) => Array.from(host.querySelectorAll("button")).find(({ textContent }) => textContent === label);

/** The field that the comment is written in. */
function field(): HTMLTextAreaElement {
  const input = host.querySelector("textarea");
  if (input === null) throw new Error(`The view has no field: ${host.textContent}`);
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
  await expect.poll(() => field().value).toBe(text);
}

/** Match the field itself. The digits alone can also occur in the save time or the project name. */
const durationField = '"duration": 120';

/**
 * Change the state in the file of revision 2 by hand, as a repair does. The first one gives the project its identity.
 *
 * @param from - The value of the state that is changed.
 * @param to - What it becomes.
 */
async function changeRevision(from: string, to: string): Promise<void> {
  const path = join(server?.root ?? "", "projects", name, "revisions", "2.json");
  const text = await readFile(path, "utf-8");
  expect(text.split(from)).toHaveLength(2);
  await writeFile(path, text.replace(from, to));
}

/** What the service says when the revision holds another state than the one a comment is about. */
const CHANGED = "The comment was not saved: revision 2 no longer holds the state that this comment is about; open it again and write a new comment. Nothing was added.";

/**
 * Lead the page to the service over a line that breaks once: when the service has answered the first comment, the line
 * ends before a byte of the answer reaches the page. Everything else passes as it is.
 *
 * @returns Where the line begins, how it names the page to the service, and how to take it away.
 */
async function breakingLine(): Promise<{ origin: string; nameItself: (itself: boolean) => void; close: () => Promise<void> }> {
  const service = new URL(server?.origin ?? "");
  let whole = true;
  /** Whether the line gives its own address as the page's, which the service does not know. */
  let itself = false;
  const line = createHttpServer((incoming, outgoing) => {
    const { method, url: path } = incoming;
    const passed = forward({
      host: service.hostname, port: service.port, method, path, headers: {
        ...incoming.headers, host: service.host, origin: itself ? `http://${incoming.headers.host ?? ""}` : service.origin,
      },
    }, (answer) => {
      if (whole && method === "POST") {
        whole = false;
        answer.resume();
        outgoing.destroy();
        return;
      }
      outgoing.writeHead(answer.statusCode ?? 502, answer.headers);
      answer.pipe(outgoing);
    });
    passed.once("error", () => { outgoing.destroy(); });
    incoming.pipe(passed);
  }).listen(0, "127.0.0.1");
  await once(line, "listening");
  const address = line.address();
  if (address === null || typeof address === "string") throw new Error("The line has no port.");
  return {
    origin: `http://127.0.0.1:${String(address.port)}`,
    nameItself: (now) => { itself = now; },
    close: async () => {
      dom.happyDOM.setURL(service.origin);
      line.close();
      line.closeAllConnections();
      await once(line, "close");
    },
  };
}

/** Open revision 2 again with the button that the view offers, and wait until the page has it. */
async function openAgain(): Promise<void> {
  const before = useStudioStore.getState().projectRevision;
  button("Open revision 2 again")?.click();
  await expect.poll(() => useStudioStore.getState().projectRevision).not.toBe(before);
  expect(useStudioStore.getState().projectRevision).toMatchObject({ name, revision: 2 });
}

beforeAll(async () => {
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      if (request.method === "POST" && request.url.endsWith("/comments")) sent += 1;
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request }) => {
      if (request.method !== "POST" || !request.url.endsWith("/comments")) return;
      const act = whenAnswered;
      whenAnswered = null;
      await act?.();
    },
  };
});

beforeEach(async () => {
  dom.happyDOM.setURL(server?.origin ?? "");
  name = `discussed-${crypto.randomUUID()}`;
  open(await saveProject(name, { duration: 120 }));
  host = document.createElement("div");
  document.body.append(host);
  look();
  await expect.poll(() => host.textContent).toContain("No comments on this revision yet.");
  sent = 0;
});

afterEach(async () => {
  whenAnswered = null;
  // A project that was opened is run at once.
  await expect.poll(() => useStudioStore.getState().isSimulating || useStudioStore.getState().simulationQueued).toBe(false);
  await dom.happyDOM.waitUntilComplete();
  lookAway();
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

describe("a comment that is being written", () => {
  it("is still there after a look at another view or revision, with what it answers, and on no other revision", async () => {
    await addReviewComment(name, 1, "Why 120 ms?", null);
    lookAway();
    look();
    await expect.poll(() => button("Reply")).toBeDefined();
    button("Reply")?.click();
    await write("Because of the slow variable");
    lookAway();
    expect(host.textContent).toBe("");
    look();
    await expect.poll(() => button("Add reply")?.disabled).toBe(false);
    expect(field().value).toBe("Because of the slow variable");
    expect(host.querySelector("label")?.textContent).toBe("Reply to local");

    const first = useStudioStore.getState().projectRevision;
    open(await saveProject(name, { duration: 120 }, 1));
    await expect.poll(() => host.textContent).toContain("No comments on this revision yet.");
    expect(field().value).toBe("");
    expect(button("Add comment")?.disabled).toBe(true);
    expect(button("Cancel reply")).toBeUndefined();
    await write("About the second revision");
    useStudioStore.setState({ projectRevision: first });
    await expect.poll(() => button("Add reply")?.disabled).toBe(false);
    expect(field().value).toBe("Because of the slow variable");
  });

  it("is not changed while it is on its way, and its answer finds the view that was opened again meanwhile", async () => {
    await write("Sent and left");
    let letGo: () => void = () => undefined;
    const held = new Promise<void>((settle) => { letGo = settle; });
    let arrived = false;
    whenAnswered = () => { arrived = true; return held; };
    button("Add comment")?.click();
    await expect.poll(() => arrived).toBe(true);
    lookAway();
    look();
    await expect.poll(shown).toEqual(["Sent and left"]);
    expect([field().value, field().disabled, button("Add comment")?.disabled, button("Reply")?.disabled]).toEqual(["Sent and left", true, true, true]);
    useStudioStore.getState().writeReviewComment({ body: "Changed on its way" });
    await useStudioStore.getState().sendReviewComment();
    expect(sent).toBe(1);
    letGo();
    await expect.poll(() => field().value).toBe("");
    expect(field().disabled).toBe(false);
    await expect.poll(() => button("Reply")?.disabled).toBe(false);
    expect(await stored()).toEqual(["Sent and left"]);
    expect(alerts()).toEqual([]);
  });

  it("that was refused while another revision was open is found again on its own, with the reason", async () => {
    await write("x".repeat(4001));
    let letGo: () => void = () => undefined;
    const held = new Promise<void>((settle) => { letGo = settle; });
    let arrived = false;
    whenAnswered = () => { arrived = true; return held; };
    button("Add comment")?.click();
    await expect.poll(() => arrived).toBe(true);
    const first = useStudioStore.getState().projectRevision;
    open(await saveProject(name, { duration: 120 }, 1));
    await expect.poll(() => host.querySelector("h2")?.textContent).toContain("revision 2");
    await write("About the second revision");
    letGo();
    await dom.happyDOM.waitUntilComplete();
    expect([field().value, alerts()]).toEqual(["About the second revision", []]);
    useStudioStore.setState({ projectRevision: first });
    await expect.poll(alerts).toEqual(["The comment was not saved: a comment holds 1 to 4000 characters"]);
    expect(field().value).toHaveLength(4001);
  });

  it("does not become a reply for good: the choice can be taken back, and the words stay", async () => {
    await addReviewComment(name, 1, "Why 120 ms?", null);
    lookAway();
    look();
    await expect.poll(() => button("Reply")).toBeDefined();
    button("Reply")?.click();
    await write("In general");
    button("Cancel reply")?.click();
    await expect.poll(() => button("Add comment")).toBeDefined();
    expect([field().value, host.querySelector("label")?.textContent]).toEqual(["In general", "Comment on this revision"]);
    button("Add comment")?.click();
    await expect.poll(shown).toEqual(["Why 120 ms?", "In general"]);
    expect((await listReviewComments(name, 1)).comments.map(({ reply_to }) => reply_to)).toEqual([null, null]);
  });

  it("does not exist without a revision that is open", async () => {
    useStudioStore.setState({ projectRevision: null });
    await expect.poll(() => host.textContent).toContain("Save or open a project");
    useStudioStore.getState().writeReviewComment({ body: "About nothing" });
    await useStudioStore.getState().sendReviewComment();
    expect(useStudioStore.getState().reviewDrafts).toEqual({});
    expect(sent).toBe(0);
  });
});

describe("what became of a comment", () => {
  it("that was saved is said when the discussion cannot be read afterwards, and asking again only reads", async () => {
    await write("Saved, but not shown");
    whenAnswered = () => { dom.happyDOM.setURL(gone); };
    button("Add comment")?.click();
    await expect.poll(alerts).toEqual([expect.stringMatching(/^Comment saved\. Could not refresh the discussion: \S/)]);
    expect(field().value).toBe("");
    expect(host.textContent).not.toContain("No comments");
    button("Retry")?.click();
    await expect.poll(() => host.querySelector('[role="status"]')).toBeNull();
    await expect.poll(alerts).toHaveLength(1);

    dom.happyDOM.setURL(server?.origin ?? "");
    button("Retry")?.click();
    await expect.poll(shown).toEqual(["Saved, but not shown"]);
    expect(alerts()).toEqual([]);
    expect(button("Retry")).toBeUndefined();
    expect([sent, await stored()]).toEqual([1, ["Saved, but not shown"]]);
  });

  it.each([
    ["at once", false],
    ["after the discussion was read", true],
  ])("whose answer was lost behind the service is sent again %s, and is stored once", async (_, readFirst) => {
    const line = await breakingLine();
    try {
      dom.happyDOM.setURL(line.origin);
      await write("Stored, but nobody said so");
      button("Add comment")?.click();
      await expect.poll(alerts).toEqual([expect.stringMatching(/^It is not known whether the comment was saved: no answer came/)]);
      expect([await stored(), field().value]).toEqual([["Stored, but nobody said so"], "Stored, but nobody said so"]);
      if (readFirst) {
        button("Retry")?.click();
        await expect.poll(shown).toEqual(["Stored, but nobody said so"]);
        await expect.poll(alerts).toEqual([]);
      }
      await expect.poll(() => button("Add comment")?.disabled).toBe(false);
      button("Add comment")?.click();
      await expect.poll(() => field().value).toBe("");
      await expect.poll(shown).toEqual(["Stored, but nobody said so"]);
      expect([sent, await stored(), alerts()]).toEqual([2, ["Stored, but nobody said so"], []]);
      // The same words again are another comment, once the first one is known to be stored.
      await write("Stored, but nobody said so");
      button("Add comment")?.click();
      await expect.poll(shown).toHaveLength(2);
      expect(await stored()).toHaveLength(2);
    } finally {
      await line.close();
    }
  });

  it("stays unknown when the service refuses the second sending before it looks for the first", async () => {
    const line = await breakingLine();
    try {
      dom.happyDOM.setURL(line.origin);
      await write("Stored, but nobody said so");
      button("Add comment")?.click();
      await expect.poll(alerts).toEqual([expect.stringMatching(/no answer came/)]);
      // To a page at an address that it does not know the service refuses to write anything.
      line.nameItself(true);
      button("Add comment")?.click();
      await expect.poll(alerts)
        .toEqual([expect.stringMatching(/^It is not known whether the comment was saved: the service did not look for it \(.+\)\. Send it again as it is/)]);
      line.nameItself(false);
      expect(button("Add comment")?.disabled).toBe(false);
      button("Add comment")?.click();
      await expect.poll(() => field().value).toBe("");
      expect([sent, await stored()]).toEqual([3, ["Stored, but nobody said so"]]);
    } finally {
      await line.close();
    }
  });

  it("whose answer never came is not known, and a changed one is sent only after the discussion was read", async () => {
    await write("Is it there?");
    dom.happyDOM.setURL(gone);
    button("Add comment")?.click();
    const unknown = expect.stringMatching(/^It is not known whether the comment was saved: no answer came \(.+\)\. Send it again as it is, and it is stored only once\. Choose Retry to read the discussion before you change it\.$/) as string;
    await expect.poll(alerts).toEqual([unknown]);
    expect([field().value, button("Add comment")?.disabled]).toEqual(["Is it there?", false]);
    // With a word more it is another comment, which would stand beside the first one.
    await write("Is it there? I ask again");
    expect(button("Add comment")?.disabled).toBe(true);
    await useStudioStore.getState().sendReviewComment();
    button("Retry")?.click();
    await expect.poll(alerts).toEqual([expect.stringMatching(/^The discussion could not be loaded: \S/), unknown]);
    expect([sent, button("Add comment")?.disabled]).toEqual([1, true]);

    dom.happyDOM.setURL(server?.origin ?? "");
    button("Retry")?.click();
    await expect.poll(alerts).toEqual([]);
    await expect.poll(() => button("Add comment")?.disabled).toBe(false);
    expect([shown(), field().value]).toEqual([[], "Is it there? I ask again"]);
    button("Add comment")?.click();
    await expect.poll(shown).toEqual(["Is it there? I ask again"]);
    expect([sent, await stored()]).toEqual([2, ["Is it there? I ask again"]]);
  });

  it("that was refused is said with the reason of the service, and it stays to be corrected", async () => {
    await write("x".repeat(4001));
    button("Add comment")?.click();
    await expect.poll(alerts).toEqual(["The comment was not saved: a comment holds 1 to 4000 characters"]);
    expect([field().value.length, button("Add comment")?.disabled, button("Retry")]).toEqual([4001, false, undefined]);
    await write("Shorter");
    button("Add comment")?.click();
    await expect.poll(shown).toEqual(["Shorter"]);
    expect([alerts(), await stored()]).toEqual([[], ["Shorter"]]);
  });

  it("is told to nobody once the person who sent it has signed out", async () => {
    await write("Sent and gone");
    whenAnswered = () => {
      signOutBegins();
      useStudioStore.setState(studioProjectSignedOutState());
      signOutEnds();
    };
    button("Add comment")?.click();
    await expect.poll(() => field().value).toBe("");
    await dom.happyDOM.waitUntilComplete();
    expect(useStudioStore.getState().reviewDrafts).toEqual({});
    expect(await stored()).toEqual(["Sent and gone"]);
  });

  it("is told to the person who sent it, and not to one who signed in since", async () => {
    await write("From the first person");
    whenAnswered = () => { useStudioStore.setState({ authSession: { authenticated: true, principal_id: "next", roles: [] } }); };
    button("Add comment")?.click();
    await expect.poll(() => field().value).toBe("");
    await write("From the next person");
    await dom.happyDOM.waitUntilComplete();
    expect(field().value).toBe("From the next person");
    expect(await stored()).toEqual(["From the first person"]);
  });
});

describe("a discussion", () => {
  it("that cannot be loaded says so and why, never that there are no comments, and is read again when asked", async () => {
    await addReviewComment(name, 1, "Said before", null);
    lookAway();
    dom.happyDOM.setURL(gone);
    look();
    await expect.poll(alerts).toEqual([expect.stringMatching(/^The discussion could not be loaded: \S/)]);
    expect(host.textContent).not.toContain("No comments");
    await write("Written all the same");
    expect(button("Add comment")?.disabled).toBe(true);
    dom.happyDOM.setURL(server?.origin ?? "");
    button("Retry")?.click();
    await expect.poll(shown).toEqual(["Said before"]);
    expect([alerts(), field().value, button("Add comment")?.disabled]).toEqual([[], "Written all the same", false]);
  });

  it("that is damaged is refused with the line of the damage, and is not an empty one", async () => {
    await addReviewComment(name, 1, "Sound", null);
    await appendFile(join(server?.root ?? "", "projects", name, "review.jsonl"), '{"comment_id": "half');
    lookAway();
    look();
    await expect.poll(alerts).toEqual([
      "The discussion could not be loaded: line 2 of review.jsonl holds no complete comment. No comment was shown or added, and the file is unchanged.",
    ]);
    expect(host.textContent).not.toContain("No comments");
  });

  it("names an unreadable revision and shows its original comment again after repair", async () => {
    lookAway();
    const saved = await saveProject(name, { duration: 120 }, 1);
    open(saved);
    await addReviewComment(name, 2, "Why this duration?", null);
    const history = await listProjectRevisions(name);
    expect(history.revisions.map((row) => row.state_sha256)).toEqual([saved.state_sha256, saved.state_sha256]);

    // The revision, its state and 254 lists put the number beyond the 255 levels the service can return.
    const nested = `"duration": ${"[".repeat(254)}120${"]".repeat(254)}`;
    await changeRevision(durationField, nested);
    look();
    await expect.poll(alerts).toEqual([
      "The discussion could not be loaded: revision 2, which the review is about, cannot be read. No comment was shown or added, and the file is unchanged.",
    ]);
    expect(host.textContent).not.toContain("No comments");
    expect((await listProjectRevisions(name)).revisions.map((row) => row.state_sha256)).toEqual([saved.state_sha256, null]);

    await changeRevision(nested, durationField);
    button("Retry")?.click();
    await expect.poll(shown).toEqual(["Why this duration?"]);
    expect(alerts()).toEqual([]);
    expect(await listProjectRevisions(name)).toEqual(history);
  });

  it("on a state that the revision no longer has is shown without a reply, and a reply begun before is refused and kept", async () => {
    open(await saveProject(name, { duration: 120 }, 1));
    await addReviewComment(name, 2, "Why 120 ms?", null);
    lookAway();
    look();
    await expect.poll(() => button("Reply")).toBeDefined();
    button("Reply")?.click();
    await write("Because of the slow variable");
    await changeRevision(durationField, '"duration": 121');
    button("Add reply")?.click();
    await expect.poll(alerts).toEqual([CHANGED]);
    expect(field().value).toBe("Because of the slow variable");

    lookAway();
    look();
    await expect.poll(() => host.textContent).toContain("the revision no longer matches what was reviewed");
    expect(shown()).toEqual(["Why 120 ms?"]);
    expect(button("Reply")).toBeUndefined();
    expect(field().value).toBe("Because of the slow variable");
  });
});

describe("a comment on a revision whose file was changed by hand", () => {
  beforeEach(async () => {
    open(await saveProject(name, { duration: 120, note: "as read" }, 1));
    await expect.poll(() => host.querySelector("h2")?.textContent).toContain("revision 2");
    await expect.poll(() => host.textContent).toContain("No comments on this revision yet.");
  });

  it("is refused before anything is stored, stays, and is about the new state once the revision was opened again", async () => {
    // Only a remark is changed: name, number and project are the same as before.
    await changeRevision("as read", "as repaired");
    await write("I agree with what I read");
    button("Add comment")?.click();
    await expect.poll(alerts).toEqual([CHANGED]);
    expect([field().value, await stored(2)]).toEqual(["I agree with what I read", []]);
    expect(host.textContent).toContain("This replaces the work on the page. What you wrote here stays.");

    // Sent once more without opening it, it is refused once more.
    button("Add comment")?.click();
    await expect.poll(() => sent).toBe(2);
    await expect.poll(alerts).toEqual([CHANGED]);
    expect(await stored(2)).toEqual([]);

    await openAgain();
    await expect.poll(alerts).toEqual([]);
    expect(button("Open revision 2 again")).toBeUndefined();
    expect(field().value).toBe("I agree with what I read");
    await expect.poll(() => button("Add comment")?.disabled).toBe(false);
    button("Add comment")?.click();
    await expect.poll(shown).toEqual(["I agree with what I read"]);
    const { comments } = await listReviewComments(name, 2);
    expect(comments).toMatchObject([{ body: "I agree with what I read", revision_status: "matches" }]);
    expect(comments[0]?.state_sha256).toBe(useStudioStore.getState().projectRevision?.stateSha256);
  });

  it("is refused too when it follows others, and those on the state that is open stay marked for what they are", async () => {
    await write("On what I read");
    button("Add comment")?.click();
    await expect.poll(shown).toEqual(["On what I read"]);
    expect(button("Reply")).toBeDefined();

    await changeRevision("as read", "as repaired");
    await addReviewComment(name, 2, "On the repair", null);
    await write("And another thing");
    button("Add comment")?.click();
    await expect.poll(alerts).toEqual([CHANGED]);
    expect(await stored(2)).toEqual(["On what I read", "On the repair"]);

    // Read again without opening the revision, neither comment can be answered from here.
    lookAway();
    look();
    await expect.poll(shown).toEqual(["On what I read", "On the repair"]);
    expect(Array.from(host.querySelectorAll("li span"), ({ textContent }) => textContent.replace(/^[0-9-]{10} [0-9:]{8} UTC/, ""))).toEqual([
      " — the revision no longer matches what was reviewed", " — about another state of this revision than the one that is open here",
    ]);
    expect(button("Reply")).toBeUndefined();
    expect(alerts()).toEqual([CHANGED]);

    await openAgain();
    await expect.poll(() => host.querySelectorAll("li button")).toHaveLength(1);
    expect(host.querySelector("li button")?.getAttribute("aria-label")).toContain("On the repair");
    expect([field().value, alerts()]).toEqual(["And another thing", []]);
  });

  it("cannot answer what was said about the former state, and says so until the reply is taken back", async () => {
    await addReviewComment(name, 2, "Why 120 ms?", null);
    lookAway();
    look();
    await expect.poll(() => button("Reply")).toBeDefined();
    button("Reply")?.click();
    await write("Because of the slow variable");
    await changeRevision("as read", "as repaired");
    button("Add reply")?.click();
    await expect.poll(alerts).toEqual([CHANGED]);
    expect(host.textContent).not.toContain("is about a former state");

    await openAgain();
    await expect.poll(() => host.textContent).toContain("The comment that you answer is about a former state of this revision.");
    await expect.poll(() => host.textContent).toContain("the revision no longer matches what was reviewed");
    expect([alerts(), field().value, button("Add reply")?.disabled]).toEqual([[], "Because of the slow variable", true]);
    button("Cancel reply")?.click();
    await expect.poll(() => button("Add comment")?.disabled).toBe(false);
    expect(host.textContent).not.toContain("is about a former state");
    button("Add comment")?.click();
    await expect.poll(shown).toEqual(["Why 120 ms?", "Because of the slow variable"]);
    expect((await listReviewComments(name, 2)).comments.map(({ reply_to }) => reply_to)).toEqual([null, null]);
  });

  it("is compared with nothing when the service did not say which state was opened", async () => {
    const pointer = useStudioStore.getState().projectRevision;
    if (pointer === null) throw new Error("No revision is open.");
    await changeRevision("as read", "as repaired");
    useStudioStore.setState({ projectRevision: { ...pointer, stateSha256: null } });
    await write("From a page that was told no digest");
    await expect.poll(() => button("Add comment")?.disabled).toBe(false);
    button("Add comment")?.click();
    await expect.poll(shown).toEqual(["From a page that was told no digest"]);
    expect([alerts(), button("Reply") === undefined]).toEqual([[], false]);
  });
});
