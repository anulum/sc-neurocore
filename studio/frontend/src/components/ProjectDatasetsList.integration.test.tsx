// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the list of a project's datasets says before, without and after an answer of a live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { buildAnalysisJobRequest } from "../analysisJobRequest";
import { deleteProject, saveProject, submitAnalysisJob } from "../api/client";
import { attachProjectDataset } from "../api/projectDatasetsApi";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import ProjectDatasets from "./ProjectDatasets";

const LOADING = "Loading signed datasets…", NONE = "No signed datasets attached.";
const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;
/** Holds the service's next list until released; nothing in it is read or changed. */
let hold: Promise<void> | null = null;
let release: () => void = () => undefined;

/** Keep the next list from the page until `release` is called. */
function holdList(): void {
  hold = new Promise((settle) => { release = settle; });
}

/** What the panel says below its heading. */
const said = () => [...host.querySelectorAll("p")].map((line) => [line.getAttribute("role"), line.textContent]);

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    afterAsyncResponse: async ({ request }) => {
      if (!new URL(request.url).pathname.endsWith("/datasets")) return;
      const until = hold;
      hold = null;
      await until;
    },
  };
}, 60_000);

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  release();
  root.unmount();
  await dom.happyDOM.waitUntilComplete();
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
}, 60_000);

it("says that it is waiting, why it was refused, and that there are none only when the service says so", async () => {
  holdList();
  root.render(<ProjectDatasets name="not-saved-yet" projectId={null} refresh={0} exportAvailable={false} />);
  await expect.poll(said).toEqual([[null, LOADING]]);
  release();
  await expect.poll(() => said()[0]?.[0], { timeout: 10_000 }).toBe("alert");
  expect(said()).toHaveLength(1);
  const [refusal] = said();

  await useStudioStore.getState().saveProjectToServer("not-saved-yet");
  expect(useStudioStore.getState().projectSaveResult?.name).toBe("not-saved-yet");
  holdList();
  root.render(<ProjectDatasets name="not-saved-yet" projectId={null} refresh={1} exportAvailable={false} />);
  await new Promise((settle) => { setTimeout(settle, 200); });
  expect(said()).toEqual([refusal]);
  release();
  await expect.poll(said, { timeout: 10_000 }).toEqual([[null, NONE]]);
}, 60_000);

it("neither lists the recordings of another project that has the name by now nor adds one to it", async () => {
  const name = "taken-recordings";
  const { project_id: mine } = await saveProject(name, { duration: 1 });
  await deleteProject(name);
  const { project_id: other } = await saveProject(name, { duration: 2 });
  expect(mine).toMatch(/^[0-9a-f]{64}$/);
  expect(other).not.toBe(mine);

  root.render(<ProjectDatasets name={name} projectId={mine} refresh={0} exportAvailable={false} />);
  await expect.poll(said, { timeout: 10_000 }).toEqual([["alert", expect.stringMatching(/no longer holds the project/)]]);
  // The service looks for the job first, so this is a real one, though not of a recording.
  const request = buildAnalysisJobRequest({ ...initial, sourceMode: "ode" }, { analysis: "fi_curve" });
  if (!request.ok) throw new Error(request.error);
  const { job_id: job } = await submitAnalysisJob(request.value);
  await expect(attachProjectDataset(name, 1, mine, job)).rejects.toMatchObject({ status: 409, detail: { error: "workspace_replaced" } });
  // The project that has the name is asked for itself, and only the recording is missing.
  await expect(attachProjectDataset(name, 1, other, job)).rejects.toMatchObject({ status: 404 });

  root.render(<ProjectDatasets name={name} projectId={other} refresh={0} exportAvailable={false} />);
  await expect.poll(said, { timeout: 10_000 }).toEqual([[null, NONE]]);
}, 60_000);
