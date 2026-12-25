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
 * comment they answer.
 */

import { useEffect, useMemo, useState, type CSSProperties } from "react";

import { addReviewComment, listReviewComments, type ReviewComment } from "../api/projectApi";
import type { StudioProjectRevisionPointer } from "../studioProjectState";
import { useStudioStore } from "../stores/studio";
import { failureText } from "../failureText";

const button: CSSProperties = {
  background: "transparent", border: "1px solid var(--control-border)", borderRadius: 3,
  color: "var(--text-secondary)", cursor: "pointer", fontSize: "var(--fs-body)", padding: "2px 8px",
};

const STATUS_WORDS: Record<ReviewComment["revision_status"], string> = {
  matches: "",
  changed: " — the revision no longer matches what was reviewed",
  missing: " — the reviewed revision is gone",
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

  const { name, revision, projectId } = projectRevision;
  return <RevisionReview key={JSON.stringify([principal, name, revision, projectId])} {...projectRevision} />;
}

/** A thread index shared by all levels, with null denoting top-level comments. */
type Threads = Map<string | null, ReviewComment[]>;

/**
 * Render one level of the discussion without remounting it on draft edits.
 *
 * @param props - Siblings, their descendants and the current reply action.
 * @returns The items for this level.
 */
function Comments({ items, threads, reply, sending }: {
  items: ReviewComment[]; threads: Threads; reply: (comment: ReviewComment) => void; sending: boolean;
}) {
  return items.map(comment => {
    const children = threads.get(comment.comment_id);
    return (
      <li key={comment.comment_id}>
        <strong>{comment.author}</strong>{" "}
        <span style={{ color: "var(--text-muted)" }}>
          {new Date(comment.created_at * 1000).toISOString().replace("T", " ").slice(0, 19)}
          {STATUS_WORDS[comment.revision_status]}
        </span>
        <p style={{ margin: "2px 0" }}>{comment.body}</p>
        <button type="button" style={button} disabled={sending}
          aria-label={`Reply to ${comment.author}: ${comment.body.slice(0, 40)}`}
          onClick={() => { reply(comment); }}>Reply</button>
        {children && (
          <ul style={{ paddingLeft: 16 }}>
            <Comments items={children} threads={threads} reply={reply} sending={sending} />
          </ul>
        )}
      </li>
    );
  });
}

/**
 * Keep the draft, reply target and requests local to one saved revision.
 *
 * @param props - The workspace and revision being discussed.
 * @returns The discussion and composer.
 */
function RevisionReview({ name, revision, projectId }: StudioProjectRevisionPointer) {
  const [comments, setComments] = useState<ReviewComment[]>([]);
  const [draft, setDraft] = useState("");
  const [replyTo, setReplyTo] = useState<ReviewComment | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const [load, setLoad] = useState<"loading" | "ready" | "failed">("loading");

  useEffect(() => {
    if (load !== "loading") return;
    let current = true;
    const refresh = async () => {
      const result = await listReviewComments(name, revision).catch((error: unknown) => ({ error: failureText(error) }));
      if (!current) return;
      if ("error" in result) {
        setMessage(result.error);
        setLoad("failed");
      } else if (projectId !== null && result.project_id !== null && result.project_id !== projectId) {
        setMessage(ANOTHER_PROJECT);
        setLoad("failed");
      } else {
        setComments(result.comments);
        setMessage(null);
        setLoad("ready");
      }
    };
    void refresh();
    return () => { current = false; };
  }, [name, revision, projectId, load]);

  const threads = useMemo(() => {
    const index: Threads = new Map();
    for (const comment of comments) {
      const siblings = index.get(comment.reply_to) ?? [];
      siblings.push(comment);
      index.set(comment.reply_to, siblings);
    }
    return index;
  }, [comments]);
  const roots = threads.get(null);

  /** Post once, retaining a refused draft for correction. */
  async function submit(): Promise<void> {
    setSending(true);
    setMessage(null);
    try {
      await addReviewComment(name, revision, draft, replyTo?.comment_id ?? null, projectId);
      setDraft("");
      setReplyTo(null);
      setLoad("loading");
    } catch (error) {
      setMessage(failureText(error));
    } finally {
      setSending(false);
    }
  }

  return (
    <section aria-label="Review" style={{ flex: 1, overflow: "auto", padding: "8px 12px", fontSize: "var(--fs-body)", display: "flex", flexDirection: "column", gap: 6 }}>
      <h2 style={{ fontSize: 13, margin: 0 }}>
        Review of {name}, revision {revision}
      </h2>
      {load === "loading" && <p role="status">Loading comments…</p>}
      {load === "failed" && (
        <button type="button" style={button} onClick={() => { setLoad("loading"); }}>Retry</button>
      )}
      {load === "ready" && !roots && <p style={{ margin: 0 }}>No comments on this revision yet.</p>}
      {roots && (
        <ul aria-label="Comments" style={{ margin: 0, paddingLeft: 16 }}>
          <Comments items={roots} threads={threads} reply={setReplyTo} sending={sending} />
        </ul>
      )}
      <label htmlFor="review-draft">
        {replyTo === null ? "Comment on this revision" : `Reply to ${replyTo.author}`}
      </label>
      <textarea id="review-draft" rows={3} disabled={sending} value={draft} onChange={(event) => { setDraft(event.target.value); }} />
      <div style={{ display: "flex", gap: 6 }}>
        <button type="button" style={button} disabled={sending || load !== "ready" || !draft.trim()} onClick={() => { void submit(); }}>
          {replyTo === null ? "Add comment" : "Add reply"}
        </button>
        {replyTo !== null && (
          <button type="button" style={button} disabled={sending} onClick={() => { setReplyTo(null); }}>Cancel reply</button>
        )}
      </div>
      {message !== null && <p role="alert" style={{ margin: 0 }}>{message}</p>}
    </section>
  );
}
