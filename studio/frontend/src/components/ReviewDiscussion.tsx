// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The comments on a saved revision, in threads
import { useMemo, type CSSProperties } from "react";

import type { ReviewComment } from "../api/projectApi";
import { studioReviewElsewhere, studioReviewThreads, type StudioReviewThread } from "../studioReviewDiscussion";

const button: CSSProperties = {
  background: "transparent", border: "1px solid var(--control-border)", borderRadius: 3,
  color: "var(--text-secondary)", cursor: "pointer", fontSize: "var(--fs-body)", padding: "2px 8px",
};

const STATUS_WORDS: Record<ReviewComment["revision_status"], string> = {
  matches: "",
  changed: " — the revision no longer matches what was reviewed",
  missing: " — the reviewed revision is gone",
};

/** Said of a comment on the state that the revision has now, when another one is open. */
const ELSEWHERE = " — about another state of this revision than the one that is open here";

/**
 * Who wrote a comment, when, and what.
 *
 * @param props - The comment, and the digest of the state that is open.
 * @returns Its text.
 */
function Said({ comment, state }: { comment: ReviewComment; state: string | null }) {
  return (
    <>
      <strong>{comment.author}</strong>{" "}
      <span style={{ color: "var(--text-muted)" }}>
        {new Date(comment.created_at * 1000).toISOString().replace("T", " ").slice(0, 19)} UTC
        {comment.revision_status === "matches" && studioReviewElsewhere(comment, state) ? ELSEWHERE : STATUS_WORDS[comment.revision_status]}
      </span>
      <p style={{ margin: "2px 0" }}>{comment.body}</p>
    </>
  );
}

/**
 * Render one level of the discussion without remounting it on draft edits.
 *
 * @param props - Siblings with their descendants, the digest of the state that is open, and the current reply action.
 * @returns The items for this level.
 */
function Comments({ threads, state, reply, sending }: {
  threads: StudioReviewThread[]; state: string | null; reply: (comment: ReviewComment) => void; sending: boolean;
}) {
  return threads.map(({ comment, replies }) => (
    <li key={comment.comment_id}>
      <Said comment={comment} state={state} />
      {comment.revision_status === "matches" && !studioReviewElsewhere(comment, state) && (
        <button type="button" style={button} disabled={sending}
          aria-label={`Reply to ${comment.author}: ${comment.body.slice(0, 40)}`}
          onClick={() => { reply(comment); }}>Reply</button>
      )}
      {replies.length > 0 && (
        <ul style={{ paddingLeft: 16 }}>
          <Comments threads={replies} state={state} reply={reply} sending={sending} />
        </ul>
      )}
    </li>
  ));
}

/**
 * The discussion of one saved revision.
 *
 * A comment on a state that the revision no longer has, or on another one than is open, is shown and marked. It offers
 * no reply, which the service would refuse.
 * What belongs to no thread is shown apart and named as damage: left out, it would look as if nobody had said it.
 *
 * @param props - The comments, the digest of the state that is open, what to do with a reply that is begun, and whether
 *   a comment is on its way.
 * @returns The threads, and what belongs to none.
 */
export default function ReviewDiscussion({ comments, state, reply, sending }: {
  comments: readonly ReviewComment[]; state: string | null; reply: (comment: ReviewComment) => void; sending: boolean;
}) {
  const { threads, strays } = useMemo(() => studioReviewThreads(comments), [comments]);
  return (
    <>
      {threads.length > 0 && (
        <ul aria-label="Comments" style={{ margin: 0, paddingLeft: 16 }}>
          <Comments threads={threads} state={state} reply={reply} sending={sending} />
        </ul>
      )}
      {strays.length > 0 && (
        <section aria-label="Comments outside the discussion">
          <p style={{ margin: 0 }}>
            These comments belong to no thread: each answers something that was not said before it, or repeats the
            identifier of another. The stored discussion is damaged.
          </p>
          <ul style={{ margin: 0, paddingLeft: 16 }}>
            {strays.map((comment, index) => <li key={index}><Said comment={comment} state={state} /></li>)}
          </ul>
        </section>
      )}
    </>
  );
}
