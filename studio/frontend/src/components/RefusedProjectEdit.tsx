// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — recover a submitted workspace after a save conflict

import { useState } from "react";

import { useStudioStore } from "../stores/studio";

/**
 * Let a refused edit go, after a second press: it is held nowhere but in this tab.
 *
 * @param props - Component props.
 * @param props.submission - The edit's place among the saves.
 * @param props.disabled - Whether an edit is being kept.
 * @returns The control.
 */
function DiscardEdit({ submission, disabled }: { submission: number; disabled: boolean }) {
  const discard = useStudioStore(s => s.discardRefusedEdit);
  const [asked, setAsked] = useState(false);
  const style = "btn-simulate btn btn--ghost";
  if (!asked) {
    return <button type="button" className={style} disabled={disabled} onClick={() => { setAsked(true); }}>Discard refused edit</button>;
  }
  return (
    <span role="group" aria-label="Discard this edit?">
      This edit is saved nowhere.{" "}
      <button type="button" className={style} disabled={disabled} onClick={() => { discard(submission); }}>Discard it for good</button>{" "}
      <button type="button" className={style} onClick={() => { setAsked(false); }}>Leave it here</button>
    </span>
  );
}

/**
 * Offer to save each refused submission under a separate project name, or to let it go.
 *
 * A name typed here is for the submission it was typed beside: each submission has a form of its own, and the one that
 * takes the place of an earlier one begins anew.
 *
 * @returns The recovery controls and the outcome of the last branch request.
 */
export default function RefusedProjectEdit() {
  const pending = useStudioStore(s => s.refusedEdits);
  const busy = useStudioStore(s => s.keepingRefusedEdit);
  const message = useStudioStore(s => s.projectBranchMessage);
  const keep = useStudioStore(s => s.keepRefusedEdit);
  return (
    <>
      {pending.map(({ submission, name: project, baseRevision }, index) => {
        const place = pending.length > 1 ? `, ${String(index + 1)} of ${String(pending.length)}` : "";
        return (
          <form className="error-banner" aria-label={`Keep refused edit${place}`} key={submission}
            onSubmit={event => {
              event.preventDefault();
              const name = new FormData(event.currentTarget).get("branchName");
              void keep(submission, typeof name === "string" ? name.trim() || undefined : undefined);
            }}>
            <span>Keep the submitted edit of {project} from revision {baseRevision}{place}.</span>
            <label>Branch name (optional) <input name="branchName" /></label>
            <button type="submit" className="btn-simulate btn btn--ghost" disabled={busy}>
              Keep refused edit
            </button>
            <DiscardEdit submission={submission} disabled={busy} />
          </form>
        );
      })}
      {message && (
        <div className="error-banner" role="status">
          {message}{" "}
          <button type="button" className="btn-simulate btn btn--ghost"
            onClick={() => { useStudioStore.setState({ projectBranchMessage: null }); }}>Dismiss</button>
        </div>
      )}
    </>
  );
}
