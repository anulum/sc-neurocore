// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The question about the reader's own equations before a template or an example replaces them

import { useStudioStore } from "../stores/studio";
import SaveWorkDialog from "./SaveWorkDialog";

/**
 * Ask before a template or an example replaces equations that the reader wrote and has not saved.
 *
 * @returns The dialog, or nothing while no example waits.
 */
export default function ExampleDialog() {
  const { exampleWaiting, loadPreset, projectRevision, saveProjectToServer, selectTemplate } = useStudioStore();
  if (exampleWaiting === null) return null;
  const { kind, id, title } = exampleWaiting;
  return (
    <SaveWorkDialog
      key={`${kind} ${id}`}
      title="Replace your equations?"
      projectName={projectRevision?.name ?? ""}
      labels={{ stay: "Keep my equations", leave: "Open without saving", save: "Save and open" }}
      refused="Not saved, and nothing was replaced"
      onSave={saveProjectToServer}
      onLeave={(close) => {
        close();
        if (kind === "template") selectTemplate(id, true);
        else void loadPreset(id, true);
      }}
      onStay={() => { useStudioStore.setState({ exampleWaiting: null }); }}
    >
      <p className="text-prompt-note">
        “{title}” brings its own experiment. The equations you wrote, with their threshold, reset, parameters and initial
        values, are not saved yet and would be lost. Save them to a project first, or open it without saving.
      </p>
    </SaveWorkDialog>
  );
}
