// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — signed project dataset workflows and transport tests
// @vitest-environment happy-dom

import { createHash } from "node:crypto";
import { once } from "node:events";
import { createServer, type ServerResponse } from "node:http";
import type { Window as BrowserWindow } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { setStudioAuthToken } from "../api/http";
import { signOutBegins, signOutEnds } from "../personAtPage";
import {
  attachProjectDataset,
  downloadProjectDataset,
  exportProjectDataset,
  listProjectDatasets,
  type DatasetExportFormat,
  type ProjectDataset,
} from "../api/projectDatasetsApi";
import ProjectDatasets from "./ProjectDatasets";
import { hostTime } from "../hostTime";

const recording = Buffer.from("owned recording");
const archive = Buffer.from("owned export");
const recordingDigest = createHash("sha256").update(recording).digest("hex");
const archiveDigest = createHash("sha256").update(archive).digest("hex");
const project = "Signed camera / recording";
const collection = "/api/project/" + encodeURIComponent(project) + "/datasets";
const collectionList = "/api/projects/" + encodeURIComponent(project) + "/datasets";
const data: ProjectDataset = {
  dataset_id: "a".repeat(64),
  project,
  revision: 4,
  revision_digest: "sha256:" + "b".repeat(64),
  job_id: "sj_0123456789abcdef",
  source_kind: "nmnist",
  artifact: {
    source: { digest: "sha256:" + "c".repeat(64) },
    target: { digest: "sha256:" + recordingDigest, byte_length: String(recording.length) },
    conversion: { digest: "sha256:" + "d".repeat(64) },
    manifest: { digest: "sha256:" + "e".repeat(64) },
    verdict: "lossless-verified",
    evaluation_time: "2026-12-10T08:00:00Z",
    current_eligibility: "eligible",
  },
};
const jobId = "sj_0000000000001234";
const statusRoute = "/api/recordings/jobs/" + jobId;
const exportRoute = collection + "/" + data.dataset_id + "/export";
const recordingRoute = collection + "/" + data.dataset_id + "/recording";
const receipt = {
  artifact_sha256: archiveDigest,
  artifact_bytes: archive.length,
  verified: true,
  dataset_id: data.dataset_id,
  revision: data.revision,
  revision_digest: data.revision_digest,
  format: "npz" as DatasetExportFormat,
};

interface CapturedRequest {
  method: string;
  path: string;
  authorization: string | undefined;
  body: unknown;
}
type Respond = (request: CapturedRequest, response: ServerResponse) => void;
let respond: Respond;
let server: ReturnType<typeof createServer>;
let requests: CapturedRequest[];
let downloads: string[];
/** Note the name of a file the page hands to the browser. */
const keep = ({ target }: Event) => { if (target instanceof HTMLAnchorElement) downloads.push(target.download); };
// The files stay with the test; the page is not left for them.
Object.assign((window as unknown as BrowserWindow).happyDOM.settings.navigation, { disableMainFrameNavigation: true, disableFallbackToSetURL: true });
let root: Root | null;
/** How long an answer of the service, or the end of a request, may take. */
const waiting = { timeout: hostTime(120_000) };

/** Write one of the documented Studio JSON responses to the real HTTP connection. */
function json(response: ServerResponse, payload: unknown, status = 200): void {
  response.writeHead(status, { "Content-Type": "application/json" });
  response.end(JSON.stringify(payload));
}

/** Write the artifact bytes with the identity supplied by the Studio endpoint. */
function binary(response: ServerResponse, bytes: Buffer, digest?: string): void {
  response.setHeader("Content-Type", "application/octet-stream");
  if (digest !== undefined) response.setHeader("X-Studio-Artifact-SHA256", digest);
  response.writeHead(200);
  response.end(bytes);
}

/**
 * The service of these cases is invented: it answers in the documented form with a dataset that nobody has signed.
 * A real one exists only after `spike_format_bridge.bundle_catalogue` has verified a signed conversion, and no test
 * environment of this repository installs that package. The nearest real case is
 * ProjectDatasetsList.integration.test.tsx: the same panel with the live service, up to the empty list.
 */
beforeEach(async () => {
  root = null;
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  requests = [];
  downloads = [];
  respond = (_, response) => { json(response, { detail: "Unexpected request" }, 404); };
  server = createServer((request, response) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer) => { chunks.push(chunk); });
    request.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      const captured = {
        method: request.method ?? "",
        path: request.url ?? "",
        authorization: request.headers.authorization,
        body: body ? JSON.parse(body) as unknown : null,
      };
      requests.push(captured);
      respond(captured, response);
    });
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Expected a loopback server");
  (window as unknown as BrowserWindow).happyDOM.setURL("http://127.0.0.1:" + String(address.port));
  window.addEventListener("click", keep, true);
  setStudioAuthToken("dataset-test-actor");
});

afterEach(async () => {
  if (root !== null) {
    await act(async () => { root?.unmount(); });
    document.body.replaceChildren();
  }
  setStudioAuthToken(null);
  vi.unstubAllGlobals();
  window.removeEventListener("click", keep, true);
  await new Promise<void>((resolve, reject) => {
    server.close(error => { if (error) reject(error); else resolve(); });
    server.closeAllConnections();
  });
});

it("lists the actor's datasets, attaches the selected revision, and offers its checked recording", async () => {
  respond = (request, response) => {
    if (request.path === recordingRoute) binary(response, recording, recordingDigest);
    else if (request.method === "POST") json(response, data);
    else json(response, [data]);
  };
  const signal = new AbortController().signal, projectId = "d".repeat(64);
  expect(await listProjectDatasets(project, projectId, signal)).toEqual([data]);
  expect(await attachProjectDataset(project, data.revision, projectId, data.job_id, signal)).toEqual(data);
  await downloadProjectDataset(data);

  expect(requests).toEqual([
    { method: "GET", path: `${collectionList}?project_id=${projectId}`, authorization: "Bearer dataset-test-actor", body: null },
    { method: "POST", path: collection, authorization: "Bearer dataset-test-actor",
      body: { expected_revision: 4, job_id: data.job_id, project_id: projectId } },
    { method: "GET", path: recordingRoute, authorization: "Bearer dataset-test-actor", body: null },
  ]);
  expect(downloads).toEqual(["recording.slog"]);
});

it.each([
  ["service refusal", "The recording changed."],
  ["missing identity", "The download differs from the signed recording identity."],
  ["digest mismatch", "The download differs from the signed recording identity."],
  ["short body", "The recording download is incomplete."],
])("withholds the native download on %s", async (mode, message) => {
  respond = (_, response) => {
    if (mode === "service refusal") json(response, { detail: message }, 409);
    else if (mode === "missing identity") binary(response, recording);
    else if (mode === "digest mismatch") binary(response, recording, archiveDigest);
    else binary(response, recording.subarray(1), recordingDigest);
  };
  await expect(downloadProjectDataset(data)).rejects.toThrow(message);
  expect(downloads).toEqual([]);
});

it.each([
  ["npz", "recording.dvs-export.zip"],
  ["npy", "recording.npy-export.zip"],
  ["csv", "recording.csv-export.zip"],
] as const)("exports the bound %s revision and preserves its download filename", async (format, filename) => {
  const observed = format === "npz" ? ["pending", "running", "cancelling", "unknown", "completed"] : ["completed"];
  respond = (request, response) => {
    if (request.path === statusRoute + "/artifact") {
      binary(response, archive, archiveDigest);
      return;
    }
    const status = observed.shift();
    json(response, { job_id: jobId, status, error: null, result: status === "completed" ? { ...receipt, format } : null });
  };
  await exportProjectDataset(data, format, new AbortController().signal);
  expect(observed).toEqual([]);
  expect(requests[0]).toEqual({
    method: "POST", path: exportRoute, authorization: "Bearer dataset-test-actor",
    body: { expected_revision: 4, format },
  });
  const polled = format === "npz" ? Array<string>(4).fill(statusRoute) : [];
  expect(requests.map(item => item.path)).toEqual([exportRoute, ...polled, statusRoute + "/artifact"]);
  expect(downloads).toEqual([filename]);
});

it.each([
  ["missing receipt", null],
  ["unverified result", { ...receipt, verified: false }],
  ["other dataset", { ...receipt, dataset_id: "f".repeat(64) }],
  ["other revision", { ...receipt, revision: data.revision + 1 }],
  ["other revision digest", { ...receipt, revision_digest: data.artifact.source.digest }],
  ["other representation", { ...receipt, format: "csv" }],
])("refuses an export with %s before fetching its artifact", async (_, result) => {
  respond = (_, response) => { json(response, { job_id: jobId, status: "completed", error: null, result }); };
  await expect(exportProjectDataset(data, "npz", new AbortController().signal)).rejects.toThrow(
    "The selected dataset export did not complete verification.",
  );
  expect(requests.map(item => item.path)).toEqual([exportRoute]);
  expect(downloads).toEqual([]);
});

it("displays the terminal job refusal without attempting a download", async () => {
  respond = (_, response) => {
    json(response, { job_id: jobId, status: "failed", result: null, error: "Verified export unavailable." });
  };
  await expect(exportProjectDataset(data, "npz", new AbortController().signal)).rejects.toThrow("Verified export unavailable.");
  expect(requests.map(item => item.path)).toEqual([exportRoute]);
});

it.each([
  ["service refusal", "Export artifact unavailable."],
  ["digest mismatch", "The export download differs from the verified recording receipt."],
  ["short body", "The export download is incomplete."],
])("withholds the export download on %s", async (mode, message) => {
  respond = (request, response) => {
    if (request.path === exportRoute) {
      json(response, { job_id: jobId, status: "completed", error: null, result: receipt });
    } else if (mode === "service refusal") {
      json(response, { detail: message }, 409);
    } else if (mode === "digest mismatch") {
      binary(response, archive, recordingDigest);
    } else {
      binary(response, archive.subarray(1), archiveDigest);
    }
  };
  await expect(exportProjectDataset(data, "npz", new AbortController().signal)).rejects.toThrow(message);
  expect(requests.map(item => item.path)).toEqual([exportRoute, statusRoute + "/artifact"]);
  expect(downloads).toEqual([]);
});

/** Mount the actual dataset panel with a saved project and a ready export provider. */
async function mountPanel(exportAvailable = true): Promise<HTMLDivElement> {
  const panel = document.createElement("div");
  document.body.append(panel);
  root = createRoot(panel);
  await act(async () => { root?.render(<ProjectDatasets name={project} projectId={null} refresh={0} exportAvailable={exportAvailable} />); });
  return panel;
}

/** Await the visible result of a real loopback response. */
async function expectPanel(panel: HTMLElement, text: string): Promise<void> {
  await expect.poll(async () => {
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 10)); });
    return panel.textContent;
  }, { interval: 10 }).toContain(text);
}

/** Locate a real project action by its accessible button text. */
function action(panel: HTMLElement, label: string): HTMLButtonElement {
  const button = [...panel.querySelectorAll("button")].find(item => item.textContent === label);
  if (!button) throw new Error("Expected dataset action " + label);
  return button;
}

it("shows signed proof, exports the selected dataset, and hides DVS actions for NWB", async () => {
  const nwb = { ...data, dataset_id: "f".repeat(64), source_kind: "nwb" };
  respond = (request, response) => {
    if (request.path === collectionList) json(response, [data, nwb]);
    else if (request.path === exportRoute) {
      json(response, { job_id: jobId, status: "pending", error: null, result: null });
    } else if (request.path === statusRoute) {
      json(response, { job_id: jobId, status: "completed", error: null, result: { ...receipt, format: "csv" } });
    } else if (request.path === statusRoute + "/artifact") {
      binary(response, archive, archiveDigest);
    } else {
      json(response, { detail: "Recording changed." }, 409);
    }
  };
  const panel = await mountPanel();
  await expectPanel(panel, "N-MNIST to Spike Log");
  expect(panel.textContent).toContain("NWB to Spike Log");
  expect(panel.textContent).toContain(data.artifact.manifest.digest);
  expect(panel.querySelectorAll("li")[1]?.querySelectorAll("button")).toHaveLength(1);

  await act(async () => { action(panel, "Export CSV with evidence").click(); });
  expect(action(panel, "Preparing CSV export").disabled).toBe(true);
  expect(action(panel, "Export NPY with evidence").disabled).toBe(true);
  await expectPanel(panel, "Verified CSV export downloaded.");
  expect(downloads).toEqual(["recording.csv-export.zip"]);

  await act(async () => { action(panel, "Download Spike Log").click(); });
  await expectPanel(panel, "Recording changed.");
  expect(panel.querySelector("[role='alert']")?.textContent).toBe("Recording changed.");
  expect(downloads).toEqual(["recording.csv-export.zip"]);
});

// Only a signed bundle of an approved catalogue gives a real dataset, and there is none to run against here; what
// these cases show is that both downloads ask who is at the page, as the live cases of the other files do.
it.each([
  ["the recording", "Download Spike Log", recordingRoute, recording, recordingDigest, "recording.slog"],
  ["an export", "Export NPZ with evidence", statusRoute + "/artifact", archive, archiveDigest, "recording.dvs-export.zip"],
] as const)("hands %s, or why there is none, to nobody once a sign-out has begun", async (_, label, route, bytes, digest, filename) => {
  const held: ServerResponse[] = [];
  respond = (request, response) => {
    if (request.path === collectionList) json(response, [data]);
    else if (request.path === route) held.push(response);
    else json(response, { job_id: jobId, status: "completed", error: null, result: receipt });
  };
  /** Ask for the file, and wait until the service has the request. */
  async function ask(panel: HTMLElement): Promise<ServerResponse> {
    await act(async () => { action(panel, label).click(); });
    await expect.poll(() => held.length, waiting).toBe(1);
    const [response] = held.splice(0);
    if (response === undefined) throw new Error("The service has no request for the file.");
    return response;
  }
  const panel = await mountPanel();
  await expectPanel(panel, label);
  for (const answer of [
    (response: ServerResponse) => { binary(response, bytes, digest); },
    (response: ServerResponse) => { json(response, { detail: "Recording changed." }, 409); },
  ]) {
    const response = await ask(panel);
    signOutBegins();
    try {
      answer(response);
      await expectPanel(panel, label);
      await act(async () => { await (window as unknown as BrowserWindow).happyDOM.waitUntilComplete(); });
    } finally {
      signOutEnds();
    }
    expect(downloads).toEqual([]);
    expect(panel.textContent).not.toContain("export downloaded");
    expect(panel.querySelector("[role='alert']")).toBeNull();
  }

  binary(await ask(panel), bytes, digest);
  await expect.poll(async () => { await act(async () => { await Promise.resolve(); }); return downloads; }, waiting)
    .toEqual([filename]);
});

it("reports a refused project list without exposing dataset actions", async () => {
  respond = (_, response) => { json(response, { detail: "The project is unavailable." }, 404); };
  const panel = await mountPanel(false);
  await expectPanel(panel, "The project is unavailable.");
  expect(panel.querySelector("[role='alert']")?.textContent).toBe("The project is unavailable.");
  expect(panel.textContent).not.toContain("No signed datasets attached.");
  expect(panel.querySelector("button")).toBeNull();
});

it("keeps the datasets it has and the reason of a refused download while the list is asked for again", async () => {
  let list: (response: ServerResponse) => void = (response) => { json(response, [data]); };
  respond = (request, response) => {
    if (request.path === collectionList) list(response);
    else json(response, { detail: "Recording changed." }, 409);
  };
  /** Have the panel ask for the list again, as it does after an attachment. */
  const refresh = (count: number) => act(async () => {
    root?.render(<ProjectDatasets name={project} projectId={null} refresh={count} exportAvailable={false} />);
  });
  const alerts = () => [...panel.querySelectorAll("[role='alert']")].map((alert) => alert.textContent);
  const panel = await mountPanel(false);
  await expectPanel(panel, "Download Spike Log");
  await act(async () => { action(panel, "Download Spike Log").click(); });
  await expectPanel(panel, "Recording changed.");

  list = (response) => { json(response, { detail: "The project is unavailable." }, 404); };
  await refresh(1);
  await expectPanel(panel, "The project is unavailable.");
  expect(alerts()).toEqual(["The project is unavailable.", "Recording changed."]);
  expect(panel.querySelectorAll("li")).toHaveLength(1);

  list = (response) => { json(response, [data, { ...data, dataset_id: "f".repeat(64) }]); };
  await refresh(2);
  await expect.poll(async () => {
    await act(async () => { await Promise.resolve(); });
    return panel.querySelectorAll("li").length;
  }, waiting).toBe(2);
  expect(alerts()).toEqual(["Recording changed."]);
});

it("shows the service's export refusal and re-enables project actions", async () => {
  respond = (request, response) => {
    if (request.path === collectionList) json(response, [data]);
    else json(response, { job_id: jobId, status: "failed", error: "Export unavailable.", result: null });
  };
  const panel = await mountPanel();
  await expectPanel(panel, "Export NPZ with evidence");
  await act(async () => { action(panel, "Export NPZ with evidence").click(); });
  await expectPanel(panel, "Export unavailable.");
  expect(panel.querySelector("[role='alert']")?.textContent).toBe("Export unavailable.");
  expect(action(panel, "Export NPZ with evidence").disabled).toBe(false);
  expect(downloads).toEqual([]);
});

it("abandons an old workspace request when switching projects", async () => {
  let previousRequestClosed = false;
  respond = (request, response) => {
    if (request.path === collectionList) {
      response.once("close", () => { previousRequestClosed = true; });
    } else {
      json(response, [{ ...data, project: "Next workspace", revision: 8 }]);
    }
  };
  const panel = await mountPanel(false);
  await vi.waitFor(() => { expect(requests.map(item => item.path)).toEqual([collectionList]); }, waiting);
  await act(async () => {
    root?.render(<ProjectDatasets key="next" name="Next workspace" projectId={null} refresh={0} exportAvailable={false} />);
  });
  await expectPanel(panel, "Revision 8");
  await vi.waitFor(() => { expect(previousRequestClosed).toBe(true); }, waiting);
  expect(panel.textContent).not.toContain("Revision 4");
  expect(panel.textContent).not.toContain("Export NPZ with evidence");
});

it("stops polling and withholds the artifact when the panel closes", async () => {
  let pollClosed = false;
  respond = (request, response) => {
    if (request.path === collectionList) json(response, [data]);
    else if (request.path === exportRoute) {
      json(response, { job_id: jobId, status: "pending", error: null, result: null });
    } else {
      response.once("close", () => { pollClosed = true; });
    }
  };
  const panel = await mountPanel();
  await expectPanel(panel, "Export NPZ with evidence");
  await act(async () => { action(panel, "Export NPZ with evidence").click(); });
  await vi.waitFor(() => { expect(requests.map(item => item.path)).toContain(statusRoute); }, waiting);
  await act(async () => { root?.unmount(); });
  root = null;
  panel.remove();
  await vi.waitFor(() => { expect(pollClosed).toBe(true); }, waiting);
  expect(requests.map(item => item.path)).toEqual([collectionList, exportRoute, statusRoute]);
  expect(downloads).toEqual([]);
});

it("coalesces two export actions while the first selected format is in flight", async () => {
  let accepted = 0;
  respond = (request, response) => {
    if (request.path === collectionList) {
      json(response, [data]);
    } else if (request.path === exportRoute) {
      accepted += 1;
      json(response, { job_id: jobId, status: "pending", error: null, result: null });
    } else if (request.path === statusRoute) {
      json(response, { job_id: jobId, status: "completed", error: null, result: { ...receipt, format: accepted === 1 ? "npz" : "csv" } });
    } else {
      binary(response, archive, archiveDigest);
    }
  };
  const panel = await mountPanel();
  await expectPanel(panel, "Export NPZ with evidence");
  const npz = action(panel, "Export NPZ with evidence");
  const csv = action(panel, "Export CSV with evidence");
  await act(async () => {
    npz.click();
    csv.click();
  });
  await expectPanel(panel, "Verified NPZ export downloaded.");
  expect(requests.filter(item => item.path === exportRoute)).toHaveLength(1);
  expect(downloads).toEqual(["recording.dvs-export.zip"]);
  await act(async () => { action(panel, "Export CSV with evidence").click(); });
  await expectPanel(panel, "Verified CSV export downloaded.");
  expect(requests.filter(item => item.path === exportRoute)).toHaveLength(2);
  expect(downloads).toEqual(["recording.dvs-export.zip", "recording.csv-export.zip"]);
});
