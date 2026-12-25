// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The list of equation templates, which names the one on the page

import { useEffect } from "react";
import { chooseListedTemplate, templateOnPage } from "../modelSelectionStoreState";
import { useStudioStore } from "../stores/studio";

/**
 * The editable ODE templates a session can start from.
 *
 * The list names a template only while the page holds it unchanged. After an
 * edit, or once other work is opened, it offers all of them again, also the
 * one chosen last.
 *
 * @returns The panel.
 */
export default function TemplateLibrary() {
  const { loadTemplates, selectTemplate, ...work } = useStudioStore();

  useEffect(() => { void loadTemplates(); }, [loadTemplates]);

  return (
    <select
      aria-label="ODE templates"
      value={templateOnPage(work.templates, work)}
      onChange={(e) => { chooseListedTemplate(e.target.value, selectTemplate); }}
    >
      <option value="" disabled>ODE templates...</option>
      {work.templates.map((t) => (
        <option key={t.name} value={t.name}>{t.description}</option>
      ))}
    </select>
  );
}
