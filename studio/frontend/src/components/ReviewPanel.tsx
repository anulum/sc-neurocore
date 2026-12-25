// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Review comments on the open workspace revision

/**
 * Discuss the workspace revision that is open, and only that revision.
 *
 * Comments are bound on the server to the revision and its digest; this panel
 * shows them for the revision the editor loaded or last saved, says when a
 * revision is no longer what was reviewed, and threads replies under the
 * comment they answer. The comment being written is kept by the store, so it
 * survives a look at another view. Reading the discussion and sending a comment
 * fail separately, and the panel says which of them did. When the revision holds
 * another state by now than the one that is open, the comment stays and the
 * revision can be opened again.
 */

import { useEffect, useState, type CSSProperties } from "react";

import { listReviewComments, type ReviewComment } from "../api/projectApi";
import type { StudioProjectRevisionPointer } from "../studioProjectState";
import { studioReviewAsSent, studioReviewDraftOf, studioReviewElsewhere, studioReviewRefusalNow, studioReviewSubject } from "../studioReviewDiscussion";
import { useStudioStore } from "../stores/studio";
import { failureText } from "../failureText";
import ReviewDiscussion from "./ReviewDiscussion";

const button: CSSProperties = {
  background: "transparent", border: "1px solid var(--control-border)", borderRadius: 3,
  color: "var(--text-secondary)", cursor: "pointer", fontSize: "var(--fs-body)", padding: "2px 8px",
};

/** Said in place of a discussion that belongs to another project than the one that is open. */
const ANOTHER_PROJECT = "This name holds another project now, so its comments are not shown here. "
  + "Save your work under another name, or open the project again.";

/**
 * The review panel.
 *
 * @returns The panel.
 */
export default function ReviewPanel() {
  const projectRevision = useStudioStore(state => state.projectRevision);
  const principal = useStudioStore(state => state.authSession?.principal_id);
  if (projectRevision === null) {
    return (
      <section aria-label="Review" style={{ padding: "8px 12px", fontSize: "var(--fs-body)" }}>
        <h2 style={{ fontSize: 13, margin: 0 }}>Review</h2>
        <p>Save or open a project: comments are made on one saved revision.</p>
      </section>
    );
  }

  const about = studioReviewSubject(principal, projectRevision);
  return <RevisionReview key={about} about={about} open={projectRevision} />;
}

/** What the last reading of the discussion came to. */
interface Reading {
  /** Which reading it was. */
  asked: string;
  /** Why it brought nothing, or null. */
  failure: string | null;
}

/**
 * Show the discussion of one saved revision, and the comment that is being written on it.
 *
 * @param props - The workspace and revision being discussed, and the name of both.
 * @returns The discussion and composer.
 */
function RevisionReview({ about, open }: { about: string; open: StudioProjectRevisionPointer }) {
  const { name, revision, projectId, stateSha256 } = open;
  const draft = studioReviewDraftOf(useStudioStore(state => state.reviewDrafts), about);
  const { body, replyTo, sending, refusal: refused, posted } = draft;
  const refusal = studioReviewRefusalNow(refused, open);
  const load = useStudioStore(state => state.loadProjectFromServer);
  const write = useStudioStore(state => state.writeReviewComment);
  const send = useStudioStore(state => state.sendReviewComment);
  const noteRead = useStudioStore(state => state.noteReviewRead);
  const [comments, setComments] = useState<ReviewComment[] | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [reading, setReading] = useState<Reading | null>(null);
  // The discussion is read when it is opened, when the reader asks again, and after every comment the service confirmed.
  const asked = JSON.stringify([attempt, posted, stateSha256]);

  useEffect(() => {
    let current = true;
    const read = async () => {
      // Only a reading that began after a lost answer can tell whether the comment is there.
      const lost = studioReviewDraftOf(useStudioStore.getState().reviewDrafts, about).refusal;
      const result = await listReviewComments(name, revision).catch((error: unknown) => ({
        failure: `${posted === null ? "The discussion could not be loaded" : "Comment saved. Could not refresh the discussion"}: ${failureText(error)}`,
      }));
      if (!current) return;
      if ("failure" in result) {
        setReading({ asked, failure: result.failure });
      } else if (projectId !== null && result.project_id !== null && result.project_id !== projectId) {
        setReading({ asked, failure: ANOTHER_PROJECT });
      } else {
        setComments(result.comments);
        setReading({ asked, failure: null });
        noteRead(about, lost);
      }
    };
    void read();
    return () => { current = false; };
  }, [about, name, revision, projectId, posted, asked, noteRead]);

  const loading = reading?.asked !== asked;
  const failure = loading ? null : reading.failure;
  /** Whether the reply that was begun answers a comment on a state that the revision no longer had when it was opened again. */
  const answersFormer = replyTo !== null && studioReviewElsewhere(replyTo, stateSha256);
  const ready = !loading && failure === null && !sending && !answersFormer
    && (!refusal?.unconfirmed || studioReviewAsSent(draft, stateSha256));

  return (
    <section aria-label="Review" style={{ flex: 1, overflow: "auto", padding: "8px 12px", fontSize: "var(--fs-body)", display: "flex", flexDirection: "column", gap: 6 }}>
      <h2 style={{ fontSize: 13, margin: 0 }}>
        Review of {name}, revision {revision}
      </h2>
      {loading && <p role="status">Loading comments…</p>}
      {failure !== null && (
        <p role="alert" style={{ margin: 0 }}>{failure}</p>
      )}
      {!loading && (failure !== null || refusal?.unconfirmed) && (
        <button type="button" style={button} onClick={() => { setAttempt(attempt + 1); }}>Retry</button>
      )}
      {!loading && failure === null && comments?.length === 0 && <p style={{ margin: 0 }}>No comments on this revision yet.</p>}
      {comments !== null && <ReviewDiscussion comments={comments} state={stateSha256} sending={sending} reply={comment => { write({ replyTo: comment }); }} />}
      <label htmlFor="review-draft">
        {replyTo === null ? "Comment on this revision" : `Reply to ${replyTo.author}`}
      </label>
      <textarea id="review-draft" rows={3} disabled={sending} value={body} onChange={(event) => { write({ body: event.target.value }); }} />
      <div style={{ display: "flex", gap: 6 }}>
        <button type="button" style={button} disabled={!ready || !body.trim()} onClick={() => { void send(); }}>
          {replyTo === null ? "Add comment" : "Add reply"}
        </button>
        {replyTo !== null && (
          <button type="button" style={button} disabled={sending} onClick={() => { write({ replyTo: null }); }}>Cancel reply</button>
        )}
      </div>
      {answersFormer && (
        <p role="status" style={{ margin: 0 }}>
          The comment that you answer is about a former state of this revision. Cancel the reply to comment on the revision as it is now.
        </p>
      )}
      {refusal !== null && <p role="alert" style={{ margin: 0 }}>{refusal.message}</p>}
      {refusal?.outdated && (
        <div>
          <button type="button" style={button} onClick={() => { void load(name, revision); }}>Open revision {revision} again</button>
          {" "}This replaces the work on the page. What you wrote here stays.
        </div>
      )}
    </section>
  );
}
