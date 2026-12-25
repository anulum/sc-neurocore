// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What the page keeps of the discussion of a saved revision
/**
 * The rules of the discussion of one saved revision.
 *
 * A comment that is being written belongs to the person, the project and the revision it was begun on. It stays
 * while that person looks at another view or another revision, and it is shown nowhere else, so the page keeps one
 * for each of them. The discussion itself is read from the service each time; here it is only put in order, and what
 * fits into no thread is kept apart, so that it can be named instead of being left out.
 */

import type { ReviewComment } from "./api/projectApi";
import type { StudioProjectRevisionPointer } from "./studioProjectState";

/** Why a comment that was sent is still on the page. */
export interface StudioReviewRefusal {
  /** What the page says of it. */
  message: string;
  /** Whether the service may have it all the same, because its answer never came. */
  unconfirmed: boolean;
  /**
   * The revision as it was open, when the service refused because its state has changed since; otherwise null. Only
   * opening the revision again helps then, and from that moment the refusal does not stand any more.
   */
  outdated: StudioProjectRevisionPointer | null;
}

/** A comment as it was sent. The service stores one comment for a key, however often it arrives. */
export interface StudioReviewSubmission {
  key: string;
  body: string;
  /** The identifier of the comment it answers, or null. */
  replyTo: string | null;
  stateSha256: string | null;
}

/** The comment that is being written on a revision, or what became of the last one. */
export interface StudioReviewDraft {
  body: string;
  /** The comment it answers, or null for a comment on the revision. */
  replyTo: ReviewComment | null;
  /** Whether it is on its way to the service. */
  sending: boolean;
  refusal: StudioReviewRefusal | null;
  /** What was sent last and is not known to be stored, or null. */
  submission: StudioReviewSubmission | null;
  /** The identifier of the last comment that the service confirmed here, or null. */
  posted: string | null;
}

/** The comments that are being written, each under the person, project and revision it is about (`studioReviewSubject`). */
export type StudioReviewDrafts = Readonly<Record<string, StudioReviewDraft>>;

/** What a revision has as long as nobody has written anything. */
const NOTHING_WRITTEN: StudioReviewDraft = { body: "", replyTo: null, sending: false, refusal: null, submission: null, posted: null };

/**
 * Tell whether a comment is still what was sent last. Only then is it safe to send it again without looking.
 *
 * @param draft - The comment.
 * @param stateSha256 - The state of the revision that is open, or null when the service named none.
 * @returns Whether the words, the comment it answers and the state are the same.
 */
export function studioReviewAsSent({ body, replyTo, submission }: StudioReviewDraft, stateSha256: string | null): boolean {
  return submission !== null && submission.body === body && submission.replyTo === (replyTo?.comment_id ?? null)
    && submission.stateSha256 === stateSha256;
}

/**
 * Give what is sent for a comment: the same as before when nothing of it has changed, and otherwise a new submission.
 *
 * @param draft - The comment.
 * @param stateSha256 - The state of the revision that is open, or null when the service named none.
 * @returns What is sent, with its key.
 */
export function studioReviewSubmission(draft: StudioReviewDraft, stateSha256: string | null): StudioReviewSubmission {
  if (draft.submission !== null && studioReviewAsSent(draft, stateSha256)) return draft.submission;
  // A browser offers `randomUUID` only where the page came over a secure connection.
  const key = Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
  return { key, body: draft.body, replyTo: draft.replyTo?.comment_id ?? null, stateSha256 };
}

/** A comment, and what was said to it. */
export interface StudioReviewThread {
  comment: ReviewComment;
  /** The replies, the oldest first. */
  replies: StudioReviewThread[];
}

/** A discussion in reading order. */
export interface StudioReviewThreads {
  /** The comments on the revision itself, each with its replies. */
  threads: StudioReviewThread[];
  /** What belongs to no thread: a reply to nothing that was said before it, or a repeated identifier. */
  strays: ReviewComment[];
}

/**
 * Name what a comment is about.
 *
 * @param principal - Who is signed in, if anybody is.
 * @param revision - The project and revision that are open.
 * @returns The name, which differs for every person, project and revision.
 */
export function studioReviewSubject(principal: string | null | undefined, revision: StudioProjectRevisionPointer): string {
  return JSON.stringify([principal ?? null, revision.name, revision.revision, revision.projectId]);
}

/**
 * The comment that is being written on a subject.
 *
 * @param kept - Those that the page keeps.
 * @param about - The subject.
 * @returns The one on the subject, or an empty one.
 */
export function studioReviewDraftOf(kept: StudioReviewDrafts, about: string): StudioReviewDraft {
  return kept[about] ?? NOTHING_WRITTEN;
}

/**
 * What stands of a refusal.
 *
 * @param refusal - Why the last comment was refused, or null.
 * @param open - The revision that is open.
 * @returns The refusal, or null once the revision whose state had changed was opened again.
 */
export function studioReviewRefusalNow(
  refusal: StudioReviewRefusal | null, open: StudioProjectRevisionPointer,
): StudioReviewRefusal | null {
  return refusal?.outdated && refusal.outdated !== open ? null : refusal;
}

/**
 * Whether a comment is about another state of its revision than the one that is open.
 *
 * @param comment - The comment.
 * @param open - The digest of the state that is open, or null when the service did not say.
 * @returns Whether both digests are known and differ.
 */
export function studioReviewElsewhere(comment: ReviewComment, open: string | null): boolean {
  return open !== null && comment.state_sha256 !== open;
}

/**
 * Put the comments of a revision in reading order.
 *
 * @param comments - The comments as the service lists them, the oldest first.
 * @returns The threads, and what belongs to none.
 */
export function studioReviewThreads(comments: readonly ReviewComment[]): StudioReviewThreads {
  const threads: StudioReviewThread[] = [], strays: ReviewComment[] = [];
  const said = new Map<string, StudioReviewThread>();
  for (const comment of comments) {
    const place = comment.reply_to === null ? threads : said.get(comment.reply_to)?.replies;
    if (place === undefined || said.has(comment.comment_id)) {
      strays.push(comment);
    } else {
      const thread = { comment, replies: [] };
      place.push(thread);
      said.set(comment.comment_id, thread);
    }
  }
  return { threads, strays };
}
