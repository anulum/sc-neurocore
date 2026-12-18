// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — private Web Storage files for the Node storage projects

import { mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

/**
 * The private directory that holds this run's Web Storage file.
 *
 * It is named after the Vitest main process, so the configuration, which passes the
 * file to every worker as --localstorage-file, and the global setup below, which creates
 * and removes the directory, name the same one.
 *
 * @returns The directory path.
 */
export function webStorageDirectory(): string {
  return join(tmpdir(), `studio-web-storage-${String(process.pid)}`);
}

/**
 * The storage file one Node storage project's workers open.
 *
 * @param kind - `writable` lies in the private directory; `refused` lies under a
 *   directory that is never created, so Node cannot open it for reading or writing.
 * @returns The file path.
 */
export function webStorageFile(kind: "writable" | "refused"): string {
  return kind === "writable"
    ? join(webStorageDirectory(), "local.db")
    : join(webStorageDirectory(), "never-created", "local.db");
}

/**
 * Create the private directory, refusing one that already exists, and remove it after the run.
 *
 * @returns The teardown.
 */
export default function setup(): () => void {
  const directory = webStorageDirectory();
  mkdirSync(directory, { mode: 0o700 });
  return () => { rmSync(directory, { recursive: true, force: true }); };
}
