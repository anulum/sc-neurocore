// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — one storage folder for each browser run

/**
 * Keep what a browser run stores out of the folders of the person who runs it.
 *
 * The Studio service stores projects below the home folder unless it is told
 * otherwise. The live browser cases save projects, so each configuration that
 * starts the service tells it to use a folder made for that run alone.
 */

import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

/** Hands the folder on, together with the process that made it. */
const HANDED_ON = "SC_NEUROCORE_STUDIO_BROWSER_RUN_FOLDER";

/**
 * Give the folder of this browser run, and make it when there is none yet.
 *
 * Playwright reads its configuration again in each process it starts. Such a
 * process gets the folder of the run that started it. A value that any other
 * process left in the environment is not taken over. The process that made the
 * folder removes it when it ends, after it has stopped the service.
 *
 * @returns The absolute path of a folder that no other run uses.
 */
export function browserRunFolder(): string {
  const handed = process.env[HANDED_ON];
  for (const maker of [process.pid, process.ppid]) {
    const mark = `${String(maker)}:`;
    if (handed?.startsWith(mark) === true) return handed.slice(mark.length);
  }
  const folder = mkdtempSync(join(tmpdir(), "sc-neurocore-studio-browser-"));
  process.env[HANDED_ON] = `${String(process.pid)}:${folder}`;
  process.once("exit", () => { rmSync(folder, { force: true, recursive: true }); });
  return folder;
}
