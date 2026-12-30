// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Waiting for the run that follows an edit in browser tests

import type { Page } from "@playwright/test";

/** Settings of the awaited run, by their names in the request. */
type AskedSettings = Readonly<Partial<Record<"current" | "dt" | "duration", number>>>;

/**
 * Change settings and wait for the run that the page starts by itself.
 *
 * The page simulates its model again a moment after an edit and holds the run
 * buttons meanwhile. A press that arrives just as they close is lost, so a
 * case that edits and then presses one of them waits here first.
 *
 * @param page - The workbench with a catalogue model whose first run has ended.
 * @param edit - Changes one setting or more.
 * @param asked - What the awaited run has to be asked for.
 */
export async function editAndAwaitRun(page: Page, edit: () => Promise<void>, asked: AskedSettings): Promise<void> {
  await Promise.all([
    page.waitForResponse((reply) => {
      if (new URL(reply.url()).pathname !== "/api/models/simulate" || !reply.ok()) return false;
      const sent = reply.request().postDataJSON() as Record<string, unknown>;
      return Object.entries(asked).every(([name, value]) => sent[name] === value);
    }),
    edit(),
  ]);
}
