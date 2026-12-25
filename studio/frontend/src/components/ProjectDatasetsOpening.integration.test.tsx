// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a project's recordings after each way of opening it, against a live service
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { join } from "node:path";
import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { storeDataset } from "../../e2e/storedDataset";
import { deleteProject, listDeletedProjects, restoreProject, saveProject } from "../api/client";
import { listProjectDatasets } from "../api/projectDatasetsApi";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import RecordingsPanel from "./RecordingsPanel";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const navigation = dom.happyDOM.settings.navigation;
const follows = { ...navigation };
const initial = useStudioStore.getState();
const get = () => useStudioStore.getState();
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;
/** How often the page has asked for the list of a project's recordings. */
let asked = 0;
/** Keeps the service's next list from the page until released; nothing in it is read or changed. */
let hold: Promise<void> | null = null;
let release: () => void = () => undefined;
/** The files the page saved, each read while its address was live. */
const saved: { name: string; text: Promise<string> }[] = [];
const watch = (event: Event) => {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  if (payload === undefined) throw new Error("The saved file has no content.");
  saved.push({ name: anchor.download, text: payload.text() });
};
const waiting = { timeout: 60_000, interval: 10 };

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    afterAsyncResponse: async ({ request }) => {
      if (request.method !== "GET" || !new URL(request.url).pathname.endsWith("/datasets")) return;
      asked += 1;
      const until = hold;
      hold = null;
      await until;
    },
  };
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
}, 60_000);

beforeEach(() => {
  asked = 0;
  saved.length = 0;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<RecordingsPanel />);
});

afterEach(async () => {
  release();
  root.unmount();
  await dom.happyDOM.waitUntilComplete();
  host.remove();
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  document.removeEventListener("click", watch, true);
  Object.assign(navigation, follows);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
}, 60_000);

/** Put a recording into a project of the service. */
const store = (project: string, revision: number, recording: string, eligibility: "eligible" | "refused") =>
  storeDataset(join(server?.root ?? "", "projects"), { project, revision, recording, eligibility });

/** The section of the project's recordings. */
const section = () => host.querySelector('[aria-labelledby="project-datasets-heading"]');
/** The recordings on the page. */
const rows = () => [...(section()?.querySelectorAll("li") ?? [])];
/** What each recording says of its standing, in the order of the page. */
const standing = () => rows().map((row) => /Current eligibility: (eligible|refused)/.exec(row.textContent)?.[1]);
/** What the section says when it shows no recording. */
const said = () => [...(section()?.querySelectorAll(":scope > p") ?? [])].map((line) => line.textContent);

describe("the recordings of a project", () => {
  it("are those it has each time it is opened, also under the same name and revision", async () => {
    const name = "opened-again";
    const { project_id: id } = await saveProject(name, { duration: 1 });
    await store(name, 1, "first recording", "eligible");
    await get().loadProjectFromServer(name);
    await expect.poll(standing, waiting).toEqual(["eligible"]);
    expect(rows()[0]?.textContent).toContain("AEDAT 2.0 to Spike Log · Revision 1 · Verified lossless");

    // Somebody else adds a recording, whose record says that its conversion is refused by now.
    await store(name, 1, "second recording", "refused");
    hold = new Promise((settle) => { release = settle; });
    await get().loadProjectFromServer(name);
    await expect.poll(said, waiting).toEqual(["Loading signed datasets…"]);
    expect(rows()).toEqual([]);
    release();
    const listed = await listProjectDatasets(name, id, new AbortController().signal);
    expect(listed.map((dataset) => dataset.artifact.current_eligibility).sort()).toEqual(["eligible", "refused"]);
    await expect.poll(standing, waiting).toEqual(listed.map((dataset) => dataset.artifact.current_eligibility));
  }, 180_000);

  it("go with the project that is replaced, and come back with it", async () => {
    const name = "replaced-and-restored";
    await saveProject(name, { duration: 1 });
    await store(name, 1, "recording of the first", "eligible");
    await get().loadProjectFromServer(name);
    await expect.poll(standing, waiting).toEqual(["eligible"]);

    await deleteProject(name);
    await saveProject(name, { duration: 2 });
    await get().loadProjectFromServer(name);
    await expect.poll(said, waiting).toEqual(["No signed datasets attached."]);
    expect(rows()).toEqual([]);

    const first = (await listDeletedProjects()).deleted.find((project) => project.name === name);
    await deleteProject(name);
    await restoreProject(first?.token ?? "");
    await get().loadProjectFromServer(name);
    await expect.poll(standing, waiting).toEqual(["eligible"]);
    [...host.querySelectorAll("button")].find((button) => button.textContent === "Download Spike Log")?.click();
    await expect.poll(() => saved.length, waiting).toBe(1);
    expect(saved[0]?.name).toBe("recording.slog");
    expect(await saved[0]?.text).toBe("recording of the first");
  }, 180_000);

  it("stay as they are when the project is saved, and when an opening fails", async () => {
    const name = "saved-meanwhile";
    await saveProject(name, { duration: 1 });
    await store(name, 1, "kept recording", "eligible");
    await get().loadProjectFromServer(name);
    await expect.poll(standing, waiting).toEqual(["eligible"]);
    const [row] = rows(), before = asked;

    await get().saveProjectToServer(name);
    expect(get().projectRevision).toMatchObject({ name, revision: 2 });
    await get().loadProjectFromServer("never-saved");
    expect(get().error).not.toBeNull();
    await new Promise((settle) => { setTimeout(settle, 200); });
    expect(rows()).toEqual([row]);
    expect(asked).toBe(before);
  }, 180_000);
});
