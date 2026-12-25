// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — runs that ended with nothing to show, because the page had moved on

/**
 * An analysis, a compilation, a synthesis or a run of the network takes the
 * settings as they are when it starts. When they change while it runs, what it
 * brings belongs to no settings on the page and is not shown. Its view then
 * says so, until it is run again there or another experiment takes the page; an
 * empty view alone would read as if nothing had been started.
 */

import { panelTitle } from "./capabilityShell";
import type { StudioState, ViewTab } from "./stores/studioTypes";

/**
 * Say in the view of a run why it shows nothing of it.
 *
 * @param view - The view.
 * @returns The sentences.
 */
export function withdrawnRunText(view: ViewTab): string {
  if (view === "canvas") {
    return "The network or its settings changed during the run, so its outcome is not shown. Start it again for the network now on the page.";
  }
  // The phase plane itself shows the simulation; only its nullclines are a run of their own.
  const run = view === "phase" ? "Nullclines" : panelTitle(view);
  return `${run}: the settings changed during the run, so its outcome is not shown. Start it again for the settings now on the page.`;
}

/**
 * End a run whose settings are no longer those of the page.
 *
 * @param view - The view that it was for.
 * @param state - The store as it stands.
 * @returns The patch.
 */
export function runWithdrawnState(
  view: ViewTab, { withdrawnRuns }: Pick<StudioState, "withdrawnRuns">,
): Pick<StudioState, "isSimulating" | "withdrawnRuns"> {
  return { isSimulating: false, withdrawnRuns: [...withdrawnRuns, view] };
}

/**
 * Begin a run anew: what its view said of the former one has been dealt with.
 *
 * @param view - The view that it is for.
 * @param state - The store as it stands.
 * @returns The patch.
 */
export function runBegunState(
  view: ViewTab, { withdrawnRuns }: Pick<StudioState, "withdrawnRuns">,
): Pick<StudioState, "withdrawnRuns"> {
  return { withdrawnRuns: withdrawnRuns.filter((other) => other !== view) };
}
