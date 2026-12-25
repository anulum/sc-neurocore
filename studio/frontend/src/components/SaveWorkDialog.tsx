// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The question what becomes of the work on the page before something takes its place

import { useCallback, useId, useRef, useState, type ReactNode } from "react";

/** What the dialog says and does. */
export interface SaveWorkDialogProps {
  /** The heading, which names the dialog. */
  title: string;
  /** What the question says of the work and of what a project keeps. */
  children: ReactNode;
  /** The name of the project the work was opened from or last saved to, or an empty text. */
  projectName: string;
  /** What each button is called. */
  labels: { stay: string; leave: string; save: string };
  /** What still holds when the work could not be saved; the reason follows it. */
  refused: string;
  /** Save the work to a project; resolves to why the service refused it, or `null` once it is saved. */
  onSave: (name: string) => Promise<string | null>;
  /** Give the work up, which is saved by now or need not be. `close` closes the dialog and gives the focus back. */
  onLeave: (close: () => void) => Promise<void> | void;
  /** The dialog was closed: go on working. */
  onStay: () => void;
}

/**
 * Ask what is to become of the work on the page: it stays, it is saved to a project, or it is given up.
 *
 * A save the service refuses leaves everything as it is, with the reason on view, so that nothing is lost by it. This is
 * a native modal, which owns the focus and Escape; to stay is to close it, so that the browser gives the focus back to
 * where it was.
 *
 * @param props - The texts, the project's name and the actions.
 * @returns The dialog.
 */
export default function SaveWorkDialog(
  { title, children, projectName, labels, refused, onSave, onLeave, onStay }: SaveWorkDialogProps,
) {
  const [name, setName] = useState(projectName);
  const [busy, setBusy] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);
  const heading = useId();
  const dialog = useRef<HTMLDialogElement | null>(null);
  const open = useCallback((element: HTMLDialogElement | null) => {
    dialog.current = element;
    element?.showModal();
  }, []);

  /** Close the dialog, by which the browser gives the focus back. */
  function close() {
    dialog.current?.close();
  }

  /** Save the work and, once the service has it, give it up. */
  async function saveAndLeave() {
    setBusy(true);
    setRefusal(null);
    const reason = await onSave(name.trim());
    // Whoever closed the dialog in the meantime has decided to stay.
    if (reason === null && dialog.current?.open === true) {
      await onLeave(close);
      return;
    }
    setRefusal(reason);
    setBusy(false);
  }

  return (
    <dialog ref={open} aria-labelledby={heading} className="text-prompt"
      onClose={onStay} onKeyDown={(event) => { event.stopPropagation(); }}>
      <form onSubmit={(event) => { event.preventDefault(); void saveAndLeave(); }}>
        <h2 id={heading}>{title}</h2>
        {children}
        <label className="text-prompt-field">
          <span>Project name</span>
          <input type="text" autoFocus disabled={busy} value={name} onChange={(event) => { setName(event.target.value); }} />
        </label>
        {refusal !== null && <p role="alert" className="auth-error">{refused}: {refusal}</p>}
        <div className="text-prompt-actions">
          <button type="button" className="btn-simulate btn btn--ghost" disabled={busy} onClick={close}>{labels.stay}</button>
          <button type="button" className="btn-simulate btn btn--ghost" disabled={busy}
            onClick={() => { setBusy(true); void onLeave(close); }}>{labels.leave}</button>
          <button type="submit" className="btn-simulate btn btn--primary" disabled={busy || name.trim() === ""}>{labels.save}</button>
        </div>
      </form>
    </dialog>
  );
}
