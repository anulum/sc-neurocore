// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the notices of lists that could not be loaded

import { useStudioStore } from "../stores/studio";

/**
 * Every list the page reports on its own: its name, the state that holds the reason, and the action that loads it.
 *
 * The libraries offer no dismissal. Their notice goes when the library loads, and a retry of the
 * model library reads the noted failure to decide whether the first model has still to be opened.
 */
const LISTS = [
  { label: "Model library", error: "modelsError", load: "loadModels", dismissible: false },
  { label: "Experiment library", error: "presetsError", load: "loadPresets", dismissible: false },
  { label: "Template library", error: "templatesError", load: "loadTemplates", dismissible: false },
  { label: "Population model list", error: "graphModelsError", load: "loadGraphModels", dismissible: true },
  { label: "Surrogate function list", error: "trainingSurrogatesError", load: "loadSurrogates", dismissible: true },
  { label: "Target profile list", error: "trainingTargetProfilesError", load: "loadTargetProfiles", dismissible: true },
  { label: "Project list", error: "serverProjectsError", load: "listServerProjects", dismissible: true },
  { label: "Deleted project list", error: "deletedProjectsError", load: "listDeletedServerProjects", dismissible: true },
  { label: "Synthesis tool list", error: "toolsAvailableError", load: "checkSynthTools", dismissible: true },
] as const;

/**
 * Say which lists could not be loaded and why, each beside a button that loads that list again.
 *
 * @returns One notice for every list whose last request failed.
 */
export default function ListLoadNotices() {
  const s = useStudioStore();
  return (
    <>
      {LISTS.map(({ label, error, load, dismissible }) => s[error] !== null && (
        <div className="error-banner" role="alert" key={label}>
          {label} could not be loaded ({s[error]}). Previously loaded entries may be out of date.{" "}
          <button type="button" className="btn-simulate btn btn--ghost"
            aria-label={`Retry ${label.toLowerCase()}`} onClick={() => { void s[load](); }}>
            Retry
          </button>
          {dismissible && (
            <button type="button" className="btn-simulate btn btn--ghost"
              aria-label={`Dismiss the notice of the ${label.toLowerCase()}`}
              onClick={() => { useStudioStore.setState({ [error]: null }); }}>
              Dismiss
            </button>
          )}
        </div>
      ))}
    </>
  );
}
