// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The order of a review discussion, and whose comment is being written
import { describe, expect, it } from "vitest";

import type { ReviewComment } from "./api/projectApi";
import {
  studioReviewDraftOf, studioReviewElsewhere, studioReviewAsSent, studioReviewRefusalNow, studioReviewSubmission, studioReviewSubject, studioReviewThreads, type StudioReviewDraft,
  type StudioReviewThread,
} from "./studioReviewDiscussion";

const comment = (comment_id: string, reply_to: string | null = null, body = comment_id): ReviewComment => ({
  comment_id, reply_to, body, revision: 1, state_sha256: "a".repeat(64), author: "alice", created_at: 0, revision_status: "matches",
});
const ids = (comments: readonly ReviewComment[]) => comments.map(({ comment_id }) => comment_id);
/** The words of each thread, a comment with replies followed by those. */
const said = (threads: readonly StudioReviewThread[]): unknown[] =>
  threads.map(({ comment: { body }, replies }) => replies.length === 0 ? body : [body, ...said(replies)]);

describe("studioReviewThreads", () => {
  it("puts every reply under what it answers, in the order they were said", () => {
    const { threads, strays } = studioReviewThreads([
      comment("first"), comment("second"), comment("to-first", "first"), comment("deeper", "to-first"), comment("again", "first"),
    ]);
    expect(said(threads)).toEqual([["first", ["to-first", "deeper"], "again"], "second"]);
    expect(strays).toEqual([]);
  });

  it("has nothing to order in an empty discussion", () => {
    expect(studioReviewThreads([])).toEqual({ threads: [], strays: [] });
  });

  it.each([
    ["answers nothing that is there", [comment("lost", "nowhere")], ["lost"]],
    ["answers itself", [comment("loop", "loop")], ["loop"]],
    ["comes before what it answers", [comment("early", "late"), comment("late")], ["early"]],
    ["answers one that belongs to no thread", [comment("lost", "nowhere"), comment("lost-too", "lost")], ["lost", "lost-too"]],
    ["answers one that answers it", [comment("one", "other"), comment("other", "one")], ["one", "other"]],
  ])("keeps a reply apart that %s", (_, comments, apart) => {
    const { threads, strays } = studioReviewThreads([comment("sound"), ...comments]);
    expect(ids(strays)).toEqual(apart);
    expect(said(threads)).toEqual(["sound", ...comments.filter(({ reply_to }) => reply_to === null).map(({ comment_id }) => comment_id)]);
  });

  it("keeps the second of two comments apart that have one identifier, and the replies with the first", () => {
    const { threads, strays } = studioReviewThreads([
      comment("same", null, "said first"), comment("same", null, "said later"), comment("reply", "same"), comment("same", "reply", "said last"),
    ]);
    expect(said(threads)).toEqual([["said first", "reply"]]);
    expect(strays.map(({ body }) => body)).toEqual(["said later", "said last"]);
  });
});

describe("the comment that is being written", () => {
  const open = { name: "shared", revision: 2, projectId: "a".repeat(64), stateSha256: "d".repeat(64) };
  const about = studioReviewSubject("alice", open);

  it("is about one person, project and revision", () => {
    const others = [
      studioReviewSubject("bob", open), studioReviewSubject(undefined, open), studioReviewSubject("alice", { ...open, name: "other" }),
      studioReviewSubject("alice", { ...open, revision: 1 }), studioReviewSubject("alice", { ...open, projectId: null }),
      studioReviewSubject("alice", { ...open, projectId: "b".repeat(64) }),
    ];
    expect(new Set([about, ...others]).size).toBe(7);
    expect(studioReviewSubject("alice", { ...open })).toBe(about);
  });

  it("stays the same one when the revision turns out to hold another state", () => {
    expect(studioReviewSubject("alice", { ...open, stateSha256: "e".repeat(64) })).toBe(about);
  });

  it("keeps its refusal, but one for a changed state only until the revision is opened again", () => {
    const refused = { message: "No.", unconfirmed: false, outdated: null }, changed = { ...refused, outdated: open };
    expect(studioReviewRefusalNow(null, open)).toBeNull();
    expect(studioReviewRefusalNow(refused, open)).toBe(refused);
    expect(studioReviewRefusalNow(changed, open)).toBe(changed);
    // Opened again, it stands no more, even if the file has its former state back.
    expect(studioReviewRefusalNow(changed, { ...open })).toBeNull();
  });

  it("is the one that the page keeps on the subject, and an empty one where nothing was written", () => {
    const kept: StudioReviewDraft = {
      body: "Why?", replyTo: comment("asked"), sending: true, refusal: { message: "No.", unconfirmed: true, outdated: null }, submission: null, posted: "before",
    };
    expect(studioReviewDraftOf({ another: { ...kept, body: "Not this" }, [about]: kept }, about)).toBe(kept);
    expect(studioReviewDraftOf({ another: kept }, about)).toEqual({ body: "", replyTo: null, sending: false, refusal: null, submission: null, posted: null });
  });
});

describe("a comment that is sent", () => {
  const state = "a".repeat(64);
  const draft: StudioReviewDraft = { body: "Why?", replyTo: comment("asked"), sending: false, refusal: null, submission: null, posted: null };

  it("has a key that the service takes, and keeps it as long as nothing of it changes", () => {
    const submission = studioReviewSubmission(draft, state);
    expect(submission).toEqual({ key: expect.stringMatching(/^[0-9a-f]{32}$/) as string, body: "Why?", replyTo: "asked", stateSha256: state });
    expect([studioReviewAsSent(draft, state), studioReviewAsSent({ ...draft, submission }, state)]).toEqual([false, true]);
    expect(studioReviewSubmission({ ...draft, submission }, state)).toBe(submission);
    const others = Array.from({ length: 50 }, () => studioReviewSubmission(draft, state).key);
    expect(others.filter((key) => !/^[0-9a-f]{32}$/.test(key))).toEqual([]);
    expect(new Set([submission.key, ...others]).size).toBe(51);
  });

  it.each([
    ["its words", { body: "Why not?" }, state],
    ["the comment it answers", { replyTo: comment("other") }, state],
    ["that it answers one", { replyTo: null }, state],
    ["the state it is about", {}, null],
  ])("is another one when one changes %s", (_, change, open) => {
    const submission = studioReviewSubmission(draft, state), changed = { ...draft, submission, ...change };
    expect(studioReviewAsSent(changed, open)).toBe(false);
    expect(studioReviewSubmission(changed, open).key).not.toBe(submission.key);
  });
});

describe("a comment beside the state that is open", () => {
  it("is about another one when the digests differ, and not when the service named none", () => {
    expect(studioReviewElsewhere(comment("read"), "a".repeat(64))).toBe(false);
    expect(studioReviewElsewhere(comment("read"), "b".repeat(64))).toBe(true);
    expect(studioReviewElsewhere(comment("read"), null)).toBe(false);
  });
});
