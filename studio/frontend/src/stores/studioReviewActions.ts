// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Writing and sending a review comment
import { StudioRequestError } from "../api/client";
import { addReviewComment } from "../api/projectApi";
import { failureText } from "../failureText";
import { askedNow } from "../personAtPage";
import { isChangedRevision } from "../studioProjectState";
import {
  studioReviewAsSent, studioReviewDraftOf, studioReviewSubject, studioReviewSubmission, type StudioReviewDraft,
} from "../studioReviewDiscussion";
import type { StudioState, StudioStoreActions } from "./studioTypes";

/** The actions of the review: writing a comment, sending it, and taking note of a discussion that was read again. */
export type StudioReviewActions = Pick<StudioStoreActions, "writeReviewComment" | "sendReviewComment" | "noteReviewRead">;

/** With these statuses the service refuses after it has looked for the comment, or when it cannot be there any more. */
const LOOKED_FOR: ReadonlySet<number> = new Set([404, 409, 422]);

/**
 * Bind these actions to the Studio store.
 *
 * A comment that is being written is kept here and not in its view, so that it survives a look at another view and
 * the answer to it is not lost whatever is open by then. It is sent once for each time the person asks. A comment
 * whose answer never came may be stored: as it is, it can be sent again, because the service knows it by its key, but
 * a changed one waits until the discussion was read again. It names the state of the revision that the person has
 * open, and the service refuses it when the revision holds another one.
 *
 * @param set - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @returns The actions.
 */
export function createStudioReviewActions(
  set: (partial: Partial<StudioState> | ((state: StudioState) => Partial<StudioState>)) => void,
  get: () => StudioState,
): StudioReviewActions {
  /**
   * Find out what a comment written now is about.
   *
   * @returns The subject, or null when no revision is open.
   */
  const subject = (): string | null => {
    const { authSession, projectRevision } = get();
    return projectRevision && studioReviewSubject(authSession?.principal_id, projectRevision);
  };
  /**
   * Keep a comment under its subject, beside those on others.
   *
   * @param about - The subject.
   * @param draft - The comment.
   */
  const keep = (about: string, draft: StudioReviewDraft): void => {
    set({ reviewDrafts: { ...get().reviewDrafts, [about]: draft } });
  };
  return {
  writeReviewComment: (patch) => {
    const about = subject();
    if (about === null) return;
    const draft = studioReviewDraftOf(get().reviewDrafts, about);
    if (!draft.sending) keep(about, { ...draft, ...patch });
  },

  sendReviewComment: async () => {
    const about = subject();
    const { projectRevision, reviewDrafts } = get();
    if (about === null || projectRevision === null) return;
    const draft = studioReviewDraftOf(reviewDrafts, about);
    const { name, revision, projectId, stateSha256 } = projectRevision;
    const again = draft.refusal?.unconfirmed === true;
    if (draft.sending || (again && !studioReviewAsSent(draft, stateSha256))) return;
    const submission = studioReviewSubmission(draft, stateSha256);
    const awaited = askedNow();
    const settle = (patch: Partial<StudioReviewDraft>): void => {
      if (awaited()) keep(about, { ...draft, submission, sending: false, ...patch });
    };
    keep(about, { ...draft, submission, sending: true, refusal: null });
    try {
      const { body, key, replyTo } = submission;
      const { comment_id: posted } = await addReviewComment(name, revision, body, replyTo, projectId, stateSha256, key);
      settle({ body: "", replyTo: null, refusal: null, submission: null, posted });
    } catch (error) {
      const reason = failureText(error);
      const refused = error instanceof StudioRequestError;
      settle({ refusal: refused && (!again || LOOKED_FOR.has(error.status)) ? {
        message: `The comment was not saved: ${reason}`,
        unconfirmed: false,
        outdated: isChangedRevision(error) ? projectRevision : null,
      } : {
        message: `It is not known whether the comment was saved: ${refused ? "the service did not look for it" : "no answer came"} (${reason}). `
          + "Send it again as it is, and it is stored only once. Choose Retry to read the discussion before you change it.",
        unconfirmed: true,
        outdated: null,
      } });
    }
  },

  noteReviewRead: (about, refusal) => {
    const draft = studioReviewDraftOf(get().reviewDrafts, about);
    if (refusal?.unconfirmed && draft.refusal === refusal) keep(about, { ...draft, refusal: null });
  },
  };
}
