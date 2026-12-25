// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the administration panel on the running service

// @vitest-environment happy-dom

import { createHash, randomUUID } from "node:crypto";
import { appendFile, mkdir, readFile, rename, rmdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchStudioCapabilities, fetchStudioJobStatus, fetchStudioOperatorStatus, loginStudioBrowserUser, setStudioAuthToken } from "../api/client";
import { loadRecordingCatalogue, recordingStatus, stageRecording, submitRecording } from "../api/recordingsApi";
import type { StudioJobStatus } from "../api/types";
import { jobReaches, loseServer, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import AdminPanel from "./AdminPanel";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = randomUUID();
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
/** Every request as it leaves: its method and path, and the body it sends. */
const requests: { call: string; body: unknown }[] = [];
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;
let root: Root;
let host: HTMLDivElement;

/** What these cases read of an account in the service's own file. */
interface IdentityOnDisk { principal_id: string; roles: string[]; active: boolean; expires_at_utc: string | null }

beforeAll(async () => {
  // Without synthesis tools one capability of the service is really unavailable.
  server = await startCandidateTestServer(password, ["studio.admin"], "empty");
  stopServer = server.stop;
  dom.happyDOM.setURL(server.origin);
  // Two machines' accounts, which only an operator's file can add, and a user; one of each ends on a day.
  const file = join(server.root, "identity.json");
  const identities = JSON.parse(await readFile(file, "utf-8")) as { service_accounts: unknown[]; browser_users: Record<string, unknown>[] };
  const lasting = { active: true, expires_at_utc: LAST_DAY, roles: ["studio.viewer"] };
  for (const [principal_id, expires_at_utc] of [["svc-1", LAST_DAY], ["svc-2", null]] as const) {
    identities.service_accounts.push({ ...lasting, principal_id, expires_at_utc, token_sha256: createHash("sha256").update(randomUUID()).digest("hex") });
  }
  identities.browser_users.push({ ...identities.browser_users.find((user) => user.username === "bob"), ...lasting, principal_id: "visitor", username: "visitor" });
  await writeFile(file, JSON.stringify(identities));
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const text = request.headers.get("content-type") === "application/json" ? await request.clone().text() : "";
      requests.push({ call: `${request.method} ${new URL(request.url).pathname}`, body: text === "" ? null : JSON.parse(text) as unknown });
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
}, 90_000);

beforeEach(async () => {
  dom.happyDOM.setURL(server.origin);
  await get().loginBrowserUser("alice", password);
  // Signing in reads the operator's view as well; leave the session alone, so that a case shows what its own action read.
  useStudioStore.setState({ ...initial, authSession: get().authSession }, true);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<AdminPanel />);
  await shows(() => host.querySelector(".admin-panel") !== null);
  requests.length = 0;
}, 60_000);

afterEach(() => {
  held = null;
  root.unmount();
  document.body.replaceChildren();
  sessionStorage.clear();
  setStudioAuthToken(null);
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await stopServer?.();
});

/**
 * Wait until the page shows something.
 *
 * @param seen - Whether it does.
 */
const shows = async (seen: () => boolean) => { await expect.poll(seen, { timeout: 30_000, interval: 20 }).toBe(true); };

/**
 * A field by its accessible name.
 *
 * @param name - The aria-label.
 * @returns The field.
 */
function field(name: string): HTMLInputElement | HTMLTextAreaElement {
  const found = host.querySelector(`[aria-label="${name}"]`);
  if (!(found instanceof HTMLInputElement || found instanceof HTMLTextAreaElement)) throw new Error(`No field is named ${name}.`);
  return found;
}

/**
 * Type into a field, as React hears it.
 *
 * @param name - The field's aria-label.
 * @param text - What to type.
 */
function type(name: string, text: string): void {
  const target = field(name);
  const prototype = target instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(prototype, "value")?.set?.call(target, text);
  target.dispatchEvent(new Event("input", { bubbles: true }));
}

/**
 * A button by its accessible name.
 *
 * @param name - The aria-label.
 * @returns The button.
 */
function button(name: string): HTMLButtonElement {
  const found = host.querySelector(`button[aria-label="${name}"]`);
  if (!(found instanceof HTMLButtonElement)) throw new Error(`No button is named ${name}.`);
  return found;
}

/**
 * One section of the panel.
 *
 * @param title - Its heading.
 * @returns The section.
 */
function section(title: string): Element {
  const found = [...host.querySelectorAll(".admin-section")].find((part) => part.querySelector("h2")?.textContent === title);
  if (found === undefined) throw new Error(`The panel has no section ${title}.`);
  return found;
}

/**
 * The figures of a section by their labels.
 *
 * @param title - The section's heading.
 * @returns What each figure reads.
 */
const figures = (title: string) => Object.fromEntries([...section(title).querySelectorAll(".admin-metrics > div")].map((figure): [string, string] => [
  figure.firstElementChild?.textContent ?? "", figure.lastElementChild?.textContent ?? "",
]));

/** Every warning on the panel, in its order. */
const warnings = () => [...host.querySelectorAll('.admin-warning[role="alert"]')].map((warning) => warning.textContent);
/** Wait until the panel's own request is over: its controls are locked while one is on its way. */
const settled = () => shows(() => !button("Refresh audit status").disabled && !get().auditLoading);
/**
 * What the figures of the job queue have to read, its health apart.
 *
 * @param status - The queue as the service tells it.
 * @returns The figures by their labels.
 */
const queue = (status: StudioJobStatus) => ({
  Active: `${status.active_count}`, Waiting: `${status.admission.queued}`, Refused: `${status.admission.refused}`,
  Completed: `${status.completed_count}`, Failed: `${status.failed_count}`, "Timed out": `${status.timed_out_count}`,
  Interrupted: `${status.interrupted_count}`, "Unknown outcome": `${status.unknown_count}`, "Unfinished purges": `${status.pending_purge_count}`,
  Process: `${status.process_count}`, Thread: `${status.thread_count}`,
});
/** The requests that change something. */
const changes = () => requests.filter((request) => !request.call.startsWith("GET "));
const USERS = "/api/studio/identity/browser-users";
/** The day on which the two temporary accounts end. */
const LAST_DAY = "2099-06-30T00:00:00Z";

/**
 * Hold the service's next answer to a path.
 *
 * @param path - The path.
 * @returns Lets the answer through.
 */
function holdAnswer(path: string): () => void {
  let release: () => void = () => undefined;
  held = { path, until: new Promise((resolve) => { release = resolve; }) };
  return release;
}

/** Show the accounts, and forget the requests that took. */
async function showAccounts(): Promise<void> {
  button("Refresh identity accounts").click();
  await shows(() => host.querySelector('[aria-label="bob browser roles"]') !== null);
  await settled();
  requests.length = 0;
}

/**
 * An account as the service has it on disk.
 *
 * @param principal - Its principal.
 * @returns The account.
 */
async function stored(principal: string): Promise<IdentityOnDisk> {
  const { service_accounts, browser_users } = JSON.parse(await readFile(join(server.root, "identity.json"), "utf-8")) as Record<string, IdentityOnDisk[]>;
  const found = [...(service_accounts ?? []), ...(browser_users ?? [])].find((account) => account.principal_id === principal);
  if (found === undefined) throw new Error(`The service has no account ${principal}.`);
  return found;
}

it("says unknown of everything the service was not asked for, and its answer after that", async () => {
  const audit = ["Sink", "Health", "Events", "Denied", "Browser auth", "Auth allowed", "Auth denied", "Latest auth",
    "Identity lifecycle", "Identity allowed", "Identity denied", "Latest identity"];
  const jobs = ["Health", "Active", "Waiting", "Refused", "Completed", "Failed", "Timed out", "Interrupted", "Unknown outcome", "Unfinished purges",
    "Process", "Thread"];
  const unknown = (labels: string[]) => Object.fromEntries(labels.map((label) => [label, "unknown"]));
  const firstRow = (title: string) => section(title).querySelector(".admin-audit-row")?.textContent;
  expect(figures("Audit")).toEqual(unknown(audit));
  expect(figures("Jobs")).toEqual(unknown(jobs));
  expect(firstRow("Jobs")).toBe("unknownunavailablePress Status to ask the local worker manager");
  expect(section("Capabilities").querySelector(".admin-section-header span")?.textContent).toBe("unknown");
  expect(firstRow("Capabilities")).toBe("unknownNo capability registry loadedThe service has not said what it can do");
  expect([...section("Identity").querySelectorAll("div.admin-audit-row")].map((row) => row.textContent)).toEqual([
    "unknownNo persistent accounts loadedPress Accounts to read them; there may be none",
    "unknownNo browser users loadedPress Accounts to read them; there may be none",
  ]);
  expect(host.querySelector(".admin-evidence-section .admin-section-header span")?.textContent).toBe("ready");
  expect(host.querySelectorAll(".admin-manifest-row, .admin-artifact-row, .admin-job-row")).toHaveLength(0);
  expect(warnings()).toEqual([]);

  // The status tells the log's health, and only the export what is in it.
  button("Refresh audit status").click();
  await shows(() => figures("Audit").Health !== "unknown");
  await settled();
  expect(figures("Audit")).toEqual({ ...unknown(audit), Sink: "jsonl", Health: "ready" });
  button("Export audit events").click();
  await shows(() => figures("Audit").Events !== "unknown");
  await settled();
  const exported = get().auditExport?.events ?? [];
  const those = (prefix: string, decision = "") => exported.filter((event) => event.action.startsWith(prefix) && event.decision.startsWith(decision));
  const latest = (prefix: string) => those(prefix).at(-1)?.action ?? "none";
  expect(those("studio.auth.").length).toBeGreaterThan(0);
  expect(figures("Audit")).toEqual({
    Sink: "jsonl", Health: "ready", Events: `${get().auditExport?.event_count ?? 0}`, Denied: `${those("", "deny").length}`,
    "Browser auth": `${those("studio.auth.").length}`, "Auth allowed": `${those("studio.auth.", "allow").length}`,
    "Auth denied": `${those("studio.auth.", "deny").length}`, "Latest auth": latest("studio.auth."),
    "Identity lifecycle": `${those("studio.identity.").length}`, "Identity allowed": `${those("studio.identity.", "allow").length}`,
    "Identity denied": `${those("studio.identity.", "deny").length}`, "Latest identity": latest("studio.identity."),
  });

  button("Refresh job status").click();
  await shows(() => figures("Jobs").Health !== "unknown");
  await settled();
  const status = await fetchStudioJobStatus();
  expect(figures("Jobs")).toEqual({ ...queue(status), Health: "ready" });
  expect(firstRow("Jobs")).toBe(`configured${status.allowed_kinds.join(", ")}job kinds the local worker manager accepts`);

  // A recording that is none: its inspection really fails in the worker.
  const { signal } = new AbortController();
  const unreadable = await stageRecording(new File(["data"], "notes.npy"), "npy", await loadRecordingCatalogue(signal), signal, () => undefined);
  const { job_id } = await submitRecording("inspect", unreadable, {}, signal);
  await expect.poll(async () => (await recordingStatus(job_id, signal)).status, { timeout: 60_000, interval: 50 }).toBe("failed");
  button("Refresh job status").click();
  await shows(() => figures("Jobs").Health !== "ready");
  await settled();
  expect(figures("Jobs")).toEqual({ ...queue(await fetchStudioJobStatus()), Health: "attention" });
  expect(firstRow("Jobs")).toBe(`configured${status.allowed_kinds.join(", ")}job kinds the local worker manager accepts`);

  // The operator status counts the capabilities, but only the registry names them.
  const { capabilities } = await fetchStudioCapabilities();
  const counted = () => section("Capabilities").querySelector(".admin-section-header span")?.textContent;
  button("Refresh operator status").click();
  await shows(() => counted() === `${capabilities.length} registered`);
  await settled();
  expect(firstRow("Capabilities")).toBe("unknownNo capability registry loadedThe service has not said what it can do");
  await get().loadCapabilities();
  await shows(() => firstRow("Capabilities")?.startsWith("unknown") === false);
  expect([...section("Capabilities").querySelectorAll(".admin-audit-row")].map((row) => row.textContent))
    .toEqual(["unavailableSynthesis DashboardOne or more capability requirements are unavailable."]);
}, 90_000);

it("calls every capability healthy only when the service has them all", async () => {
  const equipped = await startCandidateTestServer(undefined, undefined, "yosys-only");
  try {
    dom.happyDOM.setURL(equipped.origin);
    await get().loadCapabilities();
    await shows(() => section("Capabilities").querySelector(".admin-audit-row")?.textContent
      === "readyAll registered capabilities healthyCapability registry loaded from backend contract");
  } finally {
    await equipped.stop();
  }
}, 90_000);

it("names the jobs that the end of the service left open, and asks for the more pressing one", async () => {
  const lost = await startCandidateTestServer();
  let next: CandidateTestServer | null = null;
  try {
    dom.happyDOM.setURL(lost.origin);
    setStudioAuthToken(null);
    const { signal } = new AbortController(), catalogue = await loadRecordingCatalogue(signal);
    // A recording that takes the Python codec long enough for both jobs to be at work when their service dies.
    const header = `${"{'descr': '<i2', 'fortran_order': False, 'shape': (4000000, 8), }".padEnd(117)}\n`;
    const long = new File([Uint8Array.of(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, header.length, 0), header,
      new Int16Array(32_000_000).map((_, index) => (index * 7919) % 30_011)], "long.npy");
    const staged = await stageRecording(long, "npy", catalogue, signal, () => undefined);
    const start = async () => {
      const { job_id } = await submitRecording("encode", staged, { codec: "lossless_stream", variant: "lossless", backend: "python" }, signal);
      await jobReaches(() => recordingStatus(job_id, signal), "running");
      return job_id;
    };
    const here = await start(), elsewhere = await start();
    await loseServer(lost, elsewhere);
    next = await startCandidateTestServer(undefined, undefined, "host", undefined, undefined, lost.root);
    dom.happyDOM.setURL(next.origin);

    button("Refresh job status").click();
    await shows(() => figures("Jobs").Health !== "unknown");
    await settled();
    const status = await fetchStudioJobStatus();
    expect(status).toMatchObject({ interrupted_count: 1, unknown_count: 1, active_count: 0, failed_count: 0, timed_out_count: 0 });
    expect(figures("Jobs")).toEqual({ ...queue(status), Health: "attention" });
    const rows = () => [...section("Jobs").querySelectorAll("div.admin-audit-row")].map((row) => row.textContent);
    expect(status.recovery).toHaveLength(2);
    for (const [job, outcome] of [[here, "interrupted"], [elsewhere, "unknown"]] as const) {
      const decision = status.recovery.find(({ job_id }) => job_id === job);
      expect(decision).toMatchObject({ previous_status: "running", status: outcome, reason: expect.stringMatching(/\S/) as string });
      expect(rows()).toContain(`${outcome}${job}was running when the service started - ${decision?.reason ?? ""}`);
    }
    button("Refresh operator status").click();
    await shows(() => host.textContent.includes("Verify jobs of unknown outcome"));
    await settled();
    /*
     * A worker that outlives its job has to survive SIGKILL, and a purge stays unfinished when the service dies between
     * two of its writes: no test can bring that about at will, and a full queue takes over twenty of these jobs at once.
     * The service's own answer stands for them, with these figures filled in.
     */
    expect(rows().filter((row) => row.startsWith("worker left running"))).toEqual([]);
    const crowded = { ...status, admission: { ...status.admission, queued: 5, refused: 6 }, pending_purge_count: 7, unreaped_workers: [here] };
    useStudioStore.setState({ operatorStatus: null, jobStatus: crowded });
    await shows(() => rows().includes(`worker left running${here}the job has ended, but its worker had not`));
    expect(figures("Jobs")).toEqual({ ...queue(crowded), Health: "attention" });
  } finally {
    await (next ?? lost).stop();
  }
}, 120_000);

describe("the panel's refresh buttons", () => {
  const reading = (text: string) => {
    const found = [...section("Operator").querySelectorAll("button")].find((candidate) => candidate.textContent === text);
    if (found === undefined) throw new Error(`No button of the operator's section reads ${text}.`);
    return found;
  };
  const STATUS = ["GET /api/studio/jobs", "GET /api/studio/operator/status"];

  it.each([
    ["Refresh operator status", STATUS],
    ["Refresh", STATUS],
    ["Refresh status", STATUS],
    ["Refresh identity accounts", ["GET /api/studio/identity/browser-users", "GET /api/studio/identity/service-accounts"]],
    ["Refresh audit status", ["GET /api/studio/audit/status"]],
    ["Export audit events", ["GET /api/studio/audit/export"]],
    ["Refresh job status", ["GET /api/studio/jobs", "GET /api/studio/jobs/status"]],
  ])("ask the service once for what they name: %s", async (name, routes) => {
    (name === "Refresh" || name === "Refresh status" ? reading(name) : button(name)).click();
    await shows(() => requests.length > 0);
    await settled();
    expect(requests.map(({ call }) => call).sort()).toEqual(routes);
    expect(warnings()).toEqual([]);
  }, 60_000);

  it("are locked, with every control of the accounts, while such a request is on its way", async () => {
    await showAccounts();
    const controls = () => [
      ...section("Identity").querySelectorAll<HTMLButtonElement | HTMLInputElement>("button, input"),
      ...["Refresh operator status", "Refresh audit status", "Export audit events", "Refresh job status"].map(button),
    ];
    const names = (locked: boolean) => controls().filter(({ disabled }) => disabled === locked).map((control) => control.getAttribute("aria-label"));
    const all = names(false);
    expect(names(true)).toEqual([]);
    expect(all).toEqual(expect.arrayContaining([
      "Refresh identity accounts", "svc-1 roles", "svc-1 active", "Save svc-1 identity",
      "New browser username", "New browser principal", "New browser roles", "New browser secret", "New browser active", "Create browser user",
      "bob browser roles", "bob browser active", "bob new secret", "Save bob browser user",
    ]));
    const release = holdAnswer("/api/studio/audit/status");
    button("Refresh audit status").click();
    await shows(() => held === null && button("Refresh audit status").disabled);
    expect(names(true)).toEqual(all);
    release();
    await settled();
    expect(names(false)).toEqual(all);
  }, 60_000);
});

it("shows the operator the limits and policies the service runs with, and what is missing for a promotion", async () => {
  expect(new Set(Object.values(figures("Operator")))).toEqual(new Set(["unknown"]));
  // One wrong password, which the service remembers against the next ones.
  await expect(loginStudioBrowserUser("nobody", "wrong")).rejects.toThrow();
  button("Refresh operator status").click();
  await shows(() => figures("Operator").Profile !== "unknown");
  await settled();
  const { browser_login: login, resource_limits: limits, route_policies: routes, ...status } = await fetchStudioOperatorStatus();
  expect(figures("Operator")).toEqual({
    Profile: status.deployment_profile, Routes: "enforced", "Route audit": "audited", Identity: status.identity.mode,
    "Route inventory": `${routes.total_count} total / ${routes.protected_count} protected`,
    "EDA CPU": `${limits.eda_process_cpu_seconds}s`, "EDA memory": `${(limits.eda_process_memory_bytes ?? 0) / 2 ** 30} GiB`, "EDA limits": "supported",
    "Job timeout": `${limits.job_default_timeout_seconds}s`, "Artefact cap": `${limits.job_max_artifact_bytes / 2 ** 20} MiB`,
    "Login limit": `${login.max_failures}`, "Login window": `${login.failure_window_seconds}s`, "Login cooldown": `${login.cooldown_seconds}s`,
    "Login buckets": "1", "Login locked": "0", "Max retry": "0s",
  });
  // Every figure of the panel is marked up alike: some once looked like their labels.
  const marks = [...host.querySelectorAll(".admin-metrics > div")].map(({ lastElementChild }) => lastElementChild?.tagName);
  expect([marks.length > 30, new Set(marks)]).toEqual([true, new Set(["STRONG"])]);
  expect(section("Operator").querySelector(".admin-audit-row")?.textContent).toBe(`schema${status.schema_version}Operator status contract version`);
  // This service lacks a deployment profile and one capability; neither blocks, both are named with what to do.
  const heading = [...section("Operator").querySelectorAll(".studio-readiness-heading span, .studio-readiness-headline")].map((part) => part.textContent);
  expect(heading).toEqual(["Readiness has warnings", "0 blockers / 2 warnings"]);
  const open = [...section("Operator").querySelectorAll(".studio-readiness-row")].map((row) => row.textContent).filter((text) => !text.startsWith("ready"));
  expect(open).toEqual([
    `warningProfile${status.deployment_profile}Generate deployment profile`,
    `warningCapabilities${status.capabilities.healthy_count}/${status.capabilities.total_count} healthyResolve unavailable capability`,
  ]);
}, 60_000);

/**
 * Do something while the service cannot reach its audit log.
 *
 * @param work - What to do meanwhile.
 */
async function withoutAuditLog(work: () => Promise<void>): Promise<void> {
  const log = join(server.root, "audit.jsonl"), aside = join(server.root, "audit-aside.jsonl");
  await rename(log, aside);
  await mkdir(log);
  try { await work(); } finally {
    await rmdir(log);
    await rename(aside, log);
  }
}

describe("a newer answer about one part of the operator's status", () => {
  /** The rows of the readiness list by their labels: how each stands, its value and what to do. */
  const readiness = () => Object.fromEntries([...host.querySelectorAll(".studio-readiness-row")].map((row): [string, string[]] => {
    const [stands, label, ...rest] = [...row.children].map((part) => part.textContent);
    return [label ?? "", [stands ?? "", ...rest]];
  }));
  beforeEach(async () => {
    button("Refresh operator status").click();
    await shows(() => figures("Jobs").Health !== "unknown");
    await settled();
  });

  it("replaces the figures of the jobs, also in the readiness list", async () => {
    const before = figures("Jobs"), others = readiness();
    const { signal } = new AbortController();
    const header = `${"{'descr': '<i2', 'fortran_order': False, 'shape': (4, 2), }".padEnd(117)}\n`;
    const small = new File([Uint8Array.of(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, header.length, 0), header, Int16Array.of(1, 2, 3, 4, 5, 6, 7, 8)], "small.npy");
    const staged = await stageRecording(small, "npy", await loadRecordingCatalogue(signal), signal, () => undefined);
    const { job_id } = await submitRecording("inspect", staged, {}, signal);
    await jobReaches(() => recordingStatus(job_id, signal), "completed");
    button("Refresh job status").click();
    await shows(() => figures("Jobs").Completed !== before.Completed);
    await settled();
    const status = await fetchStudioJobStatus();
    expect(status.completed_count).toBe(Number(before.Completed) + 1);
    expect(figures("Jobs")).toMatchObject(queue(status));
    expect(readiness()).toEqual({ ...others, Jobs: [others.Jobs?.[0], `${status.completed_count} complete / 0 active`, others.Jobs?.[2]] });
  }, 90_000);

  it("replaces the health of the audit log, also in the readiness list", async () => {
    const others = readiness();
    expect(figures("Audit").Health).toBe("ready");
    expect(others.Audit).toEqual(["ready", "jsonl healthy", "Export audit bundle"]);
    await withoutAuditLog(async () => {
      button("Refresh audit status").click();
      await shows(() => figures("Audit").Health !== "ready");
      await settled();
      expect(figures("Audit").Health).toBe("unhealthy");
      expect(readiness()).toEqual({ ...others, Audit: ["warning", "unhealthy", "Repair audit sink"] });
    });
  }, 60_000);
});

describe("the audit log", () => {
  /** The events on the page: each one's decision, action and person with the reason. */
  const shown = () => [...section("Audit").querySelectorAll(".admin-audit-row")].map((row) => [...row.children].map((part) => part.textContent));
  /** The latest events of the last export as the page is to show them, the newest first. */
  const latest = () => (get().auditExport?.events ?? []).slice(-8).reverse()
    .map((event) => [event.decision, event.action, `${event.principal_id ?? "anonymous"} - ${event.reason}`]);

  it("shows its latest events, the newest first, and names nobody where nobody signed in", async () => {
    await expect(loginStudioBrowserUser("bob", "wrong")).rejects.toThrow();
    const { access_token: token } = await loginStudioBrowserUser("bob", password);
    const refused = await fetch("/api/studio/audit/export", { headers: { authorization: `Bearer ${token}` } });
    expect(refused.status).toBe(403);
    button("Export audit events").click();
    await shows(() => figures("Audit").Events !== "unknown");
    await settled();
    const rows = shown();
    expect(rows).toEqual(latest());
    expect(rows.slice(0, 4)).toEqual([
      ["allow", "studio.audit.export", "alice - authorized"],
      ["deny", "studio.audit.export", "bob - missing_admin_role"],
      ["allow", "studio.auth.login", "bob - authenticated"],
      ["deny", "studio.auth.login", "anonymous - invalid_browser_login"],
    ]);
    expect(rows).toHaveLength(8);
  }, 60_000);

  it("written before its events had digests shows each event once, also after newer ones", async () => {
    const log = join(server.root, "audit.jsonl"), aside = join(server.root, "audit-aside.jsonl");
    await expect(loginStudioBrowserUser("bob", "wrong")).rejects.toThrow();
    const last = (await readFile(log, "utf-8")).trimEnd().split("\n").at(-1) ?? "";
    const { event_hash: digest, previous_event_hash: before, ...event } = JSON.parse(last) as Record<string, unknown>;
    expect([typeof digest, typeof before]).toEqual(["string", "string"]);
    await rename(log, aside);
    // The same wrong password, sent several times within one second.
    await writeFile(log, `${JSON.stringify(event)}\n`.repeat(6), "utf-8");
    try {
      for (const newer of [1, 2, 3]) {
        button("Export audit events").click();
        await shows(() => get().auditExport?.events.length === 6 + newer);
        await settled();
        expect(shown()).toEqual(latest());
        expect(shown().filter(([decision]) => decision === "deny")).toHaveLength(Math.min(6, 8 - newer));
      }
    } finally { await rename(aside, log); }
  }, 60_000);

  it("says what its numbers count once it holds more events than an export", async () => {
    const log = join(server.root, "audit.jsonl"), aside = join(server.root, "audit-aside.jsonl");
    const note = () => [...section("Audit").querySelectorAll(".admin-note")].map(({ textContent }) => textContent);
    await expect(loginStudioBrowserUser("bob", "wrong")).rejects.toThrow();
    const refusal = (await readFile(log, "utf-8")).trimEnd().split("\n").at(-1) ?? "";
    await rename(log, aside);
    // With the first export itself these are the hundred events that an export holds.
    await writeFile(log, `${refusal}\n`.repeat(99), "utf-8");
    try {
      button("Export audit events").click();
      await shows(() => figures("Audit").Events === "100");
      await settled();
      expect([figures("Audit").Denied, note()]).toEqual(["99", []]);

      button("Export audit events").click();
      await shows(() => figures("Audit").Denied === "98");
      await settled();
      expect([figures("Audit").Events, note()]).toEqual(["100", ["Counted are the newest 100 of the 101 events in the log."]]);
      const held = (await readFile(log, "utf-8")).trimEnd().split("\n");
      expect([held.length, held.filter((row) => row.includes('"decision":"deny"')).length]).toEqual([101, 99]);
    } finally { await rename(aside, log); }
  }, 60_000);

  it("that cannot be read is called unhealthy with the reason, and an export says that it failed", async () => {
    await withoutAuditLog(async () => {
      button("Refresh audit status").click();
      await shows(() => figures("Audit").Health !== "unknown");
      await settled();
      expect(figures("Audit")).toMatchObject({ Sink: "jsonl", Health: "unhealthy", Events: "unknown" });
      expect(warnings()).toEqual(["The audit log cannot be written: a folder stands where its file should be."]);
      // The service does nothing it cannot record, so it refuses the export itself.
      button("Export audit events").click();
      await shows(() => warnings().length > 1);
      await settled();
      expect(figures("Audit")).toMatchObject({ Health: "unhealthy", Events: "unknown" });
      expect([...section("Audit").querySelectorAll('.admin-warning[role="alert"]')].map((warning) => warning.textContent)).toEqual([
        "The service could not write to its audit log, so it does not confirm this request.",
        "The audit log cannot be written: a folder stands where its file should be.",
      ]);
    });
  }, 60_000);
});

it("shows neither a secret of an account, nor its digest, nor a path of the service", async () => {
  await showAccounts();
  for (const name of ["Refresh operator status", "Export audit events", "Refresh audit status"]) {
    button(name).click();
    await settled();
  }
  expect(figures("Audit").Events).not.toBe("unknown");
  const kept = JSON.parse(await readFile(join(server.root, "identity.json"), "utf-8")) as Record<"service_accounts" | "browser_users", Record<string, unknown>[]>;
  const digests = [...kept.service_accounts, ...kept.browser_users].flatMap((account) => Object.entries(account)
    .filter(([key, value]) => typeof value === "string" && /sha256|salt|secret|password/.test(key)));
  expect(digests.length).toBeGreaterThanOrEqual(kept.service_accounts.length + kept.browser_users.length);
  for (const [key, value] of digests) expect(host.innerHTML, key).not.toContain(String(value));
  for (const text of [password, server.root, "sha256", "pbkdf2"]) expect(host.innerHTML).not.toContain(text);
}, 60_000);

describe("an account that ends on a day", () => {
  it.each([
    ["a machine's account", "svc-1", "svc-1 roles", "svc-1 active", "Save svc-1 identity"],
    ["a user", "visitor", "visitor browser roles", "visitor browser active", "Save visitor browser user"],
  ])("still ends on it after its roles and its activity were changed: %s", async (_kind, principal, roles, active, save) => {
    await showAccounts();
    expect(await stored(principal)).toMatchObject({ roles: ["studio.viewer"], expires_at_utc: LAST_DAY });
    type(roles, " studio.operator ,, studio.viewer, ");
    field(active).click();
    button(save).click();
    await shows(() => changes().length === 1 && !get().auditLoading);
    expect(warnings()).toEqual([]);
    expect(await stored(principal)).toMatchObject({ roles: ["studio.operator", "studio.viewer"], active: false, expires_at_utc: LAST_DAY });
    // The page shows the day, and an account without one as one that never ends.
    const ends = Object.fromEntries([...host.querySelectorAll("form.admin-identity-row")].map((row): [string, string] => [
      row.querySelector("strong")?.textContent ?? "", row.querySelector("small")?.textContent ?? "",
    ]));
    expect(ends).toMatchObject({ "svc-1": LAST_DAY, "svc-2": "never", visitor: `visitor - ${LAST_DAY}`, bob: "bob - never" });
  }, 90_000);
});

it("tells an administrator who changed their own account that it was changed, though it can no longer be shown", async () => {
  await showAccounts();
  // A change of roles or activity ends the sessions of that person, so what the page reads next is refused.
  button("Save alice browser user").click();
  await shows(() => warnings().length > 0);
  await settled();
  expect(changes().map((request) => request.call)).toEqual([`PATCH ${USERS}/alice`]);
  expect(warnings()[0]).toMatch(/^The change was made, but the accounts could not be read again: \S/);
}, 90_000);

describe("a new user", () => {
  it("is created as the form reads, which is then empty for the next one", async () => {
    const secret = randomUUID();
    type("New browser username", " ada ");
    type("New browser principal", " human-ada ");
    type("New browser roles", "studio.viewer, studio.operator");
    type("New browser secret", secret);
    field("New browser active").click();
    const release = holdAnswer(USERS);
    button("Create browser user").click();
    await shows(() => held === null);
    // Until the service has answered, what was typed stays, and nobody can send it twice.
    expect(field("New browser username").value).toBe(" ada ");
    expect(button("Create browser user").disabled).toBe(true);
    release();
    await shows(() => field("New browser username").value === "");
    await settled();
    expect(warnings()).toEqual([]);
    expect(await stored("human-ada")).toMatchObject({ username: "ada", roles: ["studio.operator", "studio.viewer"], active: false, expires_at_utc: null });
    expect(["New browser principal", "New browser roles", "New browser secret"].map((name) => field(name).value)).toEqual(["", "studio.viewer", ""]);
    expect(field("New browser active")).toHaveProperty("checked", true);
    expect(host.querySelector('[aria-label="ada browser active"]')).toHaveProperty("checked", false);
  }, 90_000);

  it("the service refuses is told with the reason, and the form stays as it was typed", async () => {
    type("New browser username", "bob");
    type("New browser principal", "bob-again");
    type("New browser roles", "studio.viewer, studio.operator");
    type("New browser secret", password);
    field("New browser active").click();
    button("Create browser user").click();
    await shows(() => warnings().length > 0);
    await settled();
    expect(changes().map((request) => request.call)).toEqual([`POST ${USERS}`]);
    expect(["New browser username", "New browser principal", "New browser roles", "New browser secret"].map((name) => field(name).value))
      .toEqual(["bob", "bob-again", "studio.viewer, studio.operator", password]);
    expect(field("New browser active")).toHaveProperty("checked", false);
  }, 90_000);
});

describe("a user's new secret", () => {
  /** Whether bob can sign in with a password. */
  const opens = async (secret: string) => loginStudioBrowserUser("bob", secret).then(() => true, () => false);

  it("is not sent when none was typed, and goes out after the roles, whereupon its field is empty", async () => {
    await showAccounts();
    field("bob browser active").click();
    button("Save bob browser user").click();
    await shows(() => changes().length > 0);
    await settled();
    expect(changes()).toEqual([{ call: `PATCH ${USERS}/bob`, body: { active: false, expires_at_utc: null, roles: ["viewer"] } }]);

    requests.length = 0;
    const next = randomUUID();
    field("bob browser active").click();
    type("bob new secret", next);
    const release = holdAnswer(`${USERS}/bob`);
    button("Save bob browser user").click();
    await shows(() => held === null);
    expect(changes().map((request) => request.call)).toEqual([`PATCH ${USERS}/bob`]);
    expect(field("bob new secret").value).toBe(next);
    release();
    await shows(() => field("bob new secret").value === "");
    await settled();
    expect(changes().map((request) => request.call)).toEqual([`PATCH ${USERS}/bob`, `POST ${USERS}/bob/password`]);
    expect(warnings()).toEqual([]);
    expect([await opens(password), await opens(next)]).toEqual([false, true]);
    await get().rotateIdentityBrowserUserPassword("bob", password);
  }, 90_000);

  it("changes nothing when the roles are refused: the reason and the typed secret stay on the page", async () => {
    await showAccounts();
    const next = randomUUID();
    type("bob browser roles", "");
    type("bob new secret", next);
    button("Save bob browser user").click();
    await shows(() => warnings().length > 0);
    await settled();
    const told = warnings();
    await new Promise((resolve) => { setTimeout(resolve, 500); });
    expect(changes().map((request) => request.call)).toEqual([`PATCH ${USERS}/bob`]);
    expect(warnings()).toEqual(told);
    expect(field("bob new secret").value).toBe(next);
    expect([await opens(password), await opens(next)]).toEqual([true, false]);
  }, 90_000);

  it("that is refused itself stays in its field, with the reason on the page", async () => {
    await showAccounts();
    type("bob new secret", "too short");
    button("Save bob browser user").click();
    await shows(() => changes().length === 2 && warnings().length > 0);
    await settled();
    expect(warnings()[0]).toContain("at least 12 characters");
    expect(field("bob new secret").value).toBe("too short");
  }, 90_000);

  it("is not sent once the person who typed it has signed out", async () => {
    await showAccounts();
    type("bob new secret", randomUUID());
    const release = holdAnswer(`${USERS}/bob`);
    button("Save bob browser user").click();
    await shows(() => held === null);
    await get().logoutBrowserUser();
    requests.length = 0;
    release();
    await new Promise((resolve) => { setTimeout(resolve, 500); });
    expect(changes()).toEqual([]);
    expect(await opens(password)).toBe(true);
  }, 90_000);
});

// The last case of this file: the log stays unhealthy after it.
it("calls the audit log unhealthy once it holds a row without a hash, and shows that row with the others", async () => {
  await appendFile(join(server.root, "audit.jsonl"), `${JSON.stringify({
    action: "studio.legacy", decision: "allow", principal_id: "operator", reason: "legacy row", request_id: "req-legacy",
    route: "/api/legacy", schema_version: "studio.audit.v1", timestamp_utc: null,
  })}\n`);
  button("Refresh audit status").click();
  await shows(() => figures("Audit").Health !== "unknown");
  await settled();
  expect(figures("Audit").Health).toBe("unhealthy");
  expect(warnings()).toEqual(["The audit log holds records without a digest, so nobody can tell whether they were changed."]);
  button("Export audit events").click();
  await shows(() => figures("Audit").Events !== "unknown");
  await settled();
  expect([...section("Audit").querySelectorAll(".admin-audit-row")].map((row) => row.textContent)).toContain("allowstudio.legacyoperator - legacy row");
}, 60_000);
