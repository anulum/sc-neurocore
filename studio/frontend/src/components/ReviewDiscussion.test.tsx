// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What a reader sees of a review discussion
// @vitest-environment happy-dom

import { createRoot, type Root } from "react-dom/client";
import { flushSync } from "react-dom";
import { afterEach, beforeEach, expect, it } from "vitest";

import type { ReviewComment } from "../api/projectApi";
import ReviewDiscussion from "./ReviewDiscussion";

let host: HTMLElement;
let root: Root;
/** What a reply was begun to. */
let answered: ReviewComment[];

beforeEach(() => {
  answered = [];
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});
afterEach(() => { root.unmount(); host.remove(); });

const comment = (comment_id: string, more: Partial<ReviewComment> = {}): ReviewComment => ({
  comment_id, reply_to: null, body: `About ${comment_id}`, revision: 1, state_sha256: "a".repeat(64), author: "alice",
  created_at: 1_798_000_000, revision_status: "matches", ...more,
});

/**
 * Show a discussion.
 *
 * @param comments - Its comments.
 * @param sending - Whether a comment is on its way.
 * @param state - The digest of the state that is open.
 */
function show(comments: ReviewComment[], sending = false, state: string | null = "a".repeat(64)): void {
  flushSync(() => { root.render(<ReviewDiscussion comments={comments} state={state} sending={sending} reply={(to) => { answered.push(to); }} />); });
}

/** The parts of the discussion, by their names, and the comments in each. */
const parts = () => Array.from(host.querySelectorAll("[aria-label=Comments], section"), (part) =>
  [part.getAttribute("aria-label"), Array.from(part.querySelectorAll("li p"), ({ textContent }) => textContent)]);
const replyButtons = () => Array.from(host.querySelectorAll("button"));

it("offers a reply to each comment on the state that the revision has, and to no other", () => {
  const comments = [
    comment("now"), comment("before", { revision_status: "changed" }), comment("gone", { revision_status: "missing" }), comment("deeper", { reply_to: "now" }),
  ];
  show(comments);
  expect(parts()).toEqual([["Comments", ["About now", "About deeper", "About before", "About gone"]]]);
  expect(host.textContent).toContain("2026-12-23 04:26:40 UTC — the revision no longer matches what was reviewed");
  expect(host.textContent).toContain("2026-12-23 04:26:40 UTC — the reviewed revision is gone");
  expect(replyButtons().map((button) => button.getAttribute("aria-label"))).toEqual(["Reply to alice: About now", "Reply to alice: About deeper"]);
  replyButtons()[1]?.click();
  expect(answered).toEqual([comments[3]]);
});

it("marks a comment on another state than the one that is open, and offers no reply to it", () => {
  const former = "b".repeat(64);
  const comments = [
    comment("here"), comment("elsewhere", { state_sha256: former }), comment("below", { reply_to: "here", state_sha256: former }),
    comment("before", { state_sha256: former, revision_status: "changed" }),
  ];
  show(comments);
  expect(Array.from(host.querySelectorAll("li"), (item) => item.querySelector("span")?.textContent)).toEqual([
    "2026-12-23 04:26:40 UTC",
    "2026-12-23 04:26:40 UTC — about another state of this revision than the one that is open here",
    "2026-12-23 04:26:40 UTC — about another state of this revision than the one that is open here",
    "2026-12-23 04:26:40 UTC — the revision no longer matches what was reviewed",
  ]);
  expect(replyButtons().map((button) => button.getAttribute("aria-label"))).toEqual(["Reply to alice: About here"]);

  // A service that does not name the state that is open leaves nothing to compare.
  show(comments, false, null);
  expect(host.textContent).not.toContain("than the one that is open here");
  expect(replyButtons()).toHaveLength(3);

  // One that belongs to no thread is marked too.
  show([comment("lost", { reply_to: "nowhere", state_sha256: former })]);
  expect(host.querySelector("section li span")?.textContent).toContain("than the one that is open here");
});

it("begins no reply while a comment is on its way", () => {
  show([comment("now")], true);
  expect(replyButtons().map((button) => button.disabled)).toEqual([true]);
});

it("names what belongs to no thread as damage, and offers no reply to it", () => {
  // The service refuses such a history as a whole. Should one arrive all the same, nothing in it may be passed over.
  show([comment("lost", { reply_to: "nowhere", body: "Answers nothing" }), comment("lost", { reply_to: "lost", body: "Twice" })]);
  expect(parts()).toEqual([["Comments outside the discussion", ["Answers nothing", "Twice"]]]);
  expect(host.textContent).toContain("The stored discussion is damaged.");
  expect(replyButtons()).toEqual([]);

  show([comment("sound"), comment("lost", { reply_to: "nowhere" })]);
  expect(parts()).toEqual([["Comments", ["About sound"]], ["Comments outside the discussion", ["About lost"]]]);
});

it("shows nothing of an empty discussion", () => {
  show([]);
  expect(host.innerHTML).toBe("");
});
