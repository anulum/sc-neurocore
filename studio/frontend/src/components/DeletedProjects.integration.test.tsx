// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — deleted projects of one name on the live service
// @vitest-environment happy-dom

import { readdir, rename } from "node:fs/promises";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { deleteProject, loadProject, saveProject } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import DeletedProjects from "./DeletedProjects";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const headers = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 90_000);

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});
afterEach(() => { root.unmount(); host.remove(); useStudioStore.setState(initial, true); });
afterAll(async () => { settings.requestHeaders = headers; await server?.stop(); });

/** The list as the page shows it: what the store holds, and the store's own way to bring a project back. */
function Trash() {
  const projects = useStudioStore((state) => state.deletedProjects);
  return <DeletedProjects projects={projects} restore={(token) => { void get().restoreDeletedServerProject(token); }} />;
}

/** The text of every row, and the name of its control. */
const rows = () => Array.from(host.querySelectorAll("button"), (button) => ({
  shown: button.previousElementSibling?.textContent, named: button.getAttribute("aria-label"),
}));

/**
 * Save a project and delete it, as if at a chosen time.
 *
 * @param name - The project's name.
 * @param duration - What tells its content apart.
 * @param stamp - What the service writes for the time, in milliseconds, or something it cannot read as one.
 */
async function deletedAt(name: string, duration: number, stamp: string): Promise<void> {
  await saveProject(name, { duration });
  await deleteProject(name);
  // The service keeps the time in the name of the folder; only that is changed.
  const trash = join(server?.root ?? "", "projects", ".trash");
  const written = (await readdir(trash)).filter((folder) => folder.startsWith(`${name}.`));
  const folder = written.find((entry) => Number(entry.slice(name.length + 1).split("-")[0]) > 1_750_000_000_000);
  if (folder === undefined) throw new Error("The trash does not hold the deleted project.");
  await rename(join(trash, folder), join(trash, folder.replace(/\.\d+-/, `.${stamp}-`)));
}

it("tells deleted projects of one name apart, and brings back the one that was chosen", async () => {
  await deletedAt("column", 11, "1700000000250");
  await deletedAt("column", 22, "1700000000750");
  await deletedAt("column", 33, "1700000001000");
  await deletedAt("column", 44, "unreadable");
  await deletedAt("layer", 55, "1700000000500");
  await get().listDeletedServerProjects();
  root.render(<Trash />);
  await expect.poll(() => rows().map(({ shown }) => shown)).toEqual([
    "column, deleted 2023-11-14 22:13:21 UTC",
    "column, deleted 2023-11-14 22:13:20 UTC (1 of 2)",
    "layer, deleted 2023-11-14 22:13:20 UTC",
    "column, deleted 2023-11-14 22:13:20 UTC (2 of 2)",
    "column, deleted at an unknown time",
  ]);
  expect(rows().map(({ named }) => named)).toEqual(rows().map(({ shown }) => `Restore ${String(shown)}`));

  // The older of the two that were deleted within one second.
  Array.from(host.querySelectorAll("button")).at(3)?.click();
  await expect.poll(() => rows().map(({ shown }) => shown)).toEqual([
    "column, deleted 2023-11-14 22:13:21 UTC",
    "column, deleted 2023-11-14 22:13:20 UTC",
    "layer, deleted 2023-11-14 22:13:20 UTC",
    "column, deleted at an unknown time",
  ]);
  expect(get().error).toBeNull();
  expect(await loadProject("column")).toMatchObject({ state: { duration: 11 } });
}, 60_000);
