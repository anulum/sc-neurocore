// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — recover a submitted workspace after a save conflict

import { useStudioStore } from "../stores/studio";

/**
 * Offer to save the refused submission under a separate project name.
 *
 * @returns The recovery controls and the outcome of the last branch request.
 */
export default function RefusedProjectEdit() {
  const pending = useStudioStore(s => s.refusedEdit);
  const busy = useStudioStore(s => s.keepingRefusedEdit);
  const message = useStudioStore(s => s.projectBranchMessage);
  const keep = useStudioStore(s => s.keepRefusedEdit);
  return (
    <>
      {pending && (
        <form className="error-banner" aria-label="Keep refused edit"
          key={JSON.stringify([pending.name, pending.baseRevision])}
          onSubmit={event => {
            event.preventDefault();
            const name = new FormData(event.currentTarget).get("branchName");
            void keep(typeof name === "string" ? name.trim() || undefined : undefined);
          }}>
          <span>Keep the submitted edit of {pending.name} from revision {pending.baseRevision}.</span>
          <label>Branch name (optional) <input name="branchName" /></label>
          <button type="submit" className="btn-simulate btn btn--ghost" disabled={busy}>
            Keep refused edit
          </button>
        </form>
      )}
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
