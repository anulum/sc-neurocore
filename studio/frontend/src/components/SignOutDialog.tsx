// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The question what becomes of the work when a person signs out

import SaveWorkDialog from "./SaveWorkDialog";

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
 * project or closed. A save the service refuses leaves the person signed in.
 *
 * @param props - The project's name and the actions.
 * @returns The dialog.
 */
export default function SignOutDialog({ projectName, onSave, onSignOut, onStay }: SignOutDialogProps) {
  return (
    <SaveWorkDialog
      title="Sign out"
      projectName={projectName}
      labels={{ stay: "Stay signed in", leave: "Close without saving", save: "Save and sign out" }}
      refused="Not saved, and you are still signed in"
      onSave={onSave}
      onLeave={() => onSignOut()}
      onStay={onStay}
    >
      <p className="text-prompt-note">
        Your work does not stay on this page for the next person. Save it to a project, or close it without saving.
      </p>
      <p className="text-prompt-note">
        A project keeps the model or the equations, the network, the candidates and the settings of runs, training and
        synthesis. It does not keep results: export those you need before you sign out.
      </p>
    </SaveWorkDialog>
  );
}
