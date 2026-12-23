// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { useCallback, useRef, useState } from "react";

/** What the dialog needs of the page. */
export interface SignOutDialogProps {
  /** The name of the project the work was opened from or last saved to, or an empty text. */
  projectName: string;
  /** Save the work to a project; resolves to why the service refused it, or `null` once it is saved. */
  onSave: (name: string) => Promise<string | null>;
  /** End the session and leave a fresh page. */
  onSignOut: () => Promise<void>;
  /** The dialog was closed: go on working. */
  onStay: () => void;
}

/**
 * Ask what is to become of the work on the page before the person signs out.
 *
 * The work belongs to the person who leaves, so it does not stay for the next one: it is saved to a
 * project or closed. A save the service refuses leaves the person signed in, with the reason on
 * view, so that nothing is lost by it. This is a native modal, which owns the focus and Escape; to
 * stay is to close it, so that the browser gives the focus back to where it was.
 *
 * @param props - The project's name and the actions.
 * @returns The dialog.
 */
export default function SignOutDialog({ projectName, onSave, onSignOut, onStay }: SignOutDialogProps) {
  const [name, setName] = useState(projectName);
  const [busy, setBusy] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);
  const dialog = useRef<HTMLDialogElement | null>(null);
  const open = useCallback((element: HTMLDialogElement | null) => {
    dialog.current = element;
    element?.showModal();
  }, []);

  /** Save the work and, once the service has it, sign out. */
  async function saveAndSignOut() {
    setBusy(true);
    setRefusal(null);
    const refused = await onSave(name.trim());
    // Whoever closed the dialog in the meantime has decided to stay.
    if (refused === null && dialog.current?.open === true) {
      await onSignOut();
      return;
    }
    setRefusal(refused);
    setBusy(false);
  }

  return (
    <dialog ref={open} aria-labelledby="sign-out-title" className="text-prompt"
      onClose={onStay} onKeyDown={(event) => { event.stopPropagation(); }}>
      <form onSubmit={(event) => { event.preventDefault(); void saveAndSignOut(); }}>
        <h2 id="sign-out-title">Sign out</h2>
        <p className="text-prompt-note">
          Your work does not stay on this page for the next person. Save it to a project, or close it without saving.
        </p>
        <p className="text-prompt-note">
          A project keeps the model or the equations, the network, the candidates and the settings of runs, training and
          synthesis. It does not keep results: export those you need before you sign out.
        </p>
        <label className="text-prompt-field">
          <span>Project name</span>
          <input type="text" autoFocus disabled={busy} value={name} onChange={(event) => { setName(event.target.value); }} />
        </label>
        {refusal !== null && <p role="alert" className="auth-error">Not saved, and you are still signed in: {refusal}</p>}
        <div className="text-prompt-actions">
          <button type="button" className="btn-simulate btn btn--ghost" disabled={busy}
            onClick={() => { dialog.current?.close(); }}>Stay signed in</button>
          <button type="button" className="btn-simulate btn btn--ghost" disabled={busy}
            onClick={() => { setBusy(true); void onSignOut(); }}>Close without saving</button>
          <button type="submit" className="btn-simulate btn btn--primary" disabled={busy || name.trim() === ""}>Save and sign out</button>
        </div>
      </form>
    </dialog>
  );
}
