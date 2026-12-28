// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The administration panel's audit archives on the live service: review, purge, validation, restore

// @vitest-environment happy-dom

import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { chmod, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { promisify } from "node:util";

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { buildAdminShellModel } from "../adminShell";
import {
  createStudioAuditQuarantineArchive, fetchStudioAuditQuarantineArchiveRetention, fetchStudioJobs, logoutStudioBrowserUser,
  purgeStudioAuditQuarantineArchiveRetention, setStudioAuthToken,
} from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import AdminAuditArchiveSection from "./AdminAuditArchiveSection";
import AdminPanel from "./AdminPanel";
import { hostTime } from "../hostTime";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const password = randomUUID();
const ARCHIVE = "/api/studio/audit/quarantine/archive";
const PURGE = "Purge audit archive prune candidates";
const RETAIN = "Audit archive retain latest";
const LIMIT = "Audit archive limit";
const CREATE = "Create audit quarantine archive";
const REVIEW = "Review audit archive retention";
const VALIDATE = "Validate audit archive restore payload";
const RESTORE = "Materialize audit archive restore";
const NO_PLAN = "unavailableNo archive retention inventory loadedreview retention before executing a purge";
/** The service of these cases; none when it did not start, which then is the only error. */
let server: CandidateTestServer | undefined;
/** Every request as it leaves: its method, its path with the query, and the body it sends. */
const requests: { call: string; body: unknown }[] = [];
/** Holds the service's answer to the first request for a path, once set, until released. */
let held: { path: string; until: Promise<void> } | null = null;
let root: Root;
let host: HTMLDivElement;

// Rows from before the log kept hashes: the service cannot verify them, so it holds them as quarantined.
const legacy = ["1", "2", "3"].map((row) => JSON.stringify({
  action: "studio.legacy", decision: "allow", principal_id: "operator", reason: "legacy row",
  request_id: `req-legacy-${row}`, route: "/api/legacy", schema_version: "studio.audit.v1",
  timestamp_utc: `2026-06-20T00:00:0${row}Z`,
}));

/**
 * Sign the operator in at a service and open the panel there.
 *
 * @param origin - The address of the service.
 */
async function open(origin: string): Promise<void> {
  dom.happyDOM.setURL(origin);
  await get().loginBrowserUser("alice", password);
  // Signing in reads the operator's view as well; leave the session alone, so that a case shows what its own action read.
  useStudioStore.setState({ ...initial, authSession: get().authSession }, true);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<AdminPanel />);
  await shows(() => host.querySelector(".admin-panel") !== null);
  requests.length = 0;
}

beforeAll(async () => {
  server = await startCandidateTestServer(password, ["studio.admin"]);
  const log = join(server.root, "audit.jsonl");
  const later = await readFile(log, "utf-8").catch(() => "");
  await writeFile(log, `${legacy.join("\n")}\n${later}`);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const text = request.method === "GET" ? "" : await request.clone().text();
      const { pathname, search } = new URL(request.url);
      requests.push({ call: `${request.method} ${pathname}${search}`, body: text === "" ? null : JSON.parse(text) as unknown });
    },
    // Only the delivery of a real answer waits; nothing in it is read or changed.
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
});

beforeEach(async () => {
  if (server === undefined) throw new Error("The service did not start.");
  await open(server.origin);
});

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
  await server?.stop();
});

/**
 * Wait until the page shows something.
 *
 * @param seen - Whether it does.
 */
const shows = async (seen: () => boolean) => { await expect.poll(seen, { interval: 20 }).toBe(true); };

/** The panel's section on archives. */
function section(): HTMLElement {
  const found = [...host.querySelectorAll<HTMLElement>(".admin-section")].find((part) => part.querySelector("h2")?.textContent === "Audit archive");
  if (found === undefined) throw new Error("The panel has no section on archives.");
  return found;
}

/**
 * A field by its accessible name.
 *
 * @param name - The aria-label.
 * @returns The field.
 */
function field(name: string): HTMLInputElement | HTMLTextAreaElement {
  const found = section().querySelector(`[aria-label="${name}"]`);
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
  const found = section().querySelector(`button[aria-label="${name}"]`);
  if (!(found instanceof HTMLButtonElement)) throw new Error(`No button is named ${name}.`);
  return found;
}

/** Submit a field's form past the browser's own checks of the number, as a script can. */
const submitPast = (name: string) => field(name).form?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
/** Wait until the section's own request is over: its controls are locked while one is on its way. */
const settled = () => shows(() => !get().auditLoading && !button(CREATE).disabled);
/** The requests that change something, or ask the service to check something. */
const sent = () => requests.filter((request) => !request.call.startsWith("GET "));
/** Every warning of the section, in its order. */
const warnings = () => [...section().querySelectorAll('.admin-warning[role="alert"]')].map((warning) => warning.textContent);
/** What the section's list says, row by row. */
const rows = () => [...section().querySelectorAll(".admin-audit-row")].map((row) => row.textContent);
/** The section's figures by their labels. */
const figures = () => Object.fromEntries([...section().querySelectorAll(".admin-metrics > div")].map((figure): [string, string] => [
  figure.querySelector("span")?.textContent ?? "", figure.querySelector("strong")?.textContent ?? "",
]));
/** The archives the service has, the newest first. */
const kept = async () => (await fetchStudioAuditQuarantineArchiveRetention(1000)).entries;
/** The archives the page names as those a purge takes. */
const named = () => [...section().querySelectorAll(".admin-audit-row")]
  .filter((row) => row.querySelector("span")?.textContent === "prune_candidate")
  .map((row) => row.querySelector("strong")?.textContent);

/**
 * Press a button and wait until what it asks the service for is over.
 *
 * @param name - The button's aria-label.
 */
async function press(name: string): Promise<void> {
  const before = requests.length;
  button(name).click();
  await shows(() => requests.length > before);
  await settled();
}

/**
 * Make archives with the section's own button.
 *
 * @param count - How many.
 */
async function archive(count: number): Promise<void> {
  for (let made = 0; made < count; made += 1) await press(CREATE);
}

/**
 * Review what a purge would take.
 *
 * @param latest - How many of the newest archives stay, as typed.
 */
async function review(latest: string): Promise<void> {
  type(RETAIN, latest);
  await press(REVIEW);
}

/**
 * Put archives into the files of a service before it starts.
 *
 * The service's own job manager and archive writer make them, a job for each; over its route, which starts a process
 * for every archive, a thousand would take many minutes. The process that makes them ends before the case does: it is
 * stopped after four minutes, later on a busy host, and it stops by itself when the test run is gone. It is told which
 * process that is, since the run may end while it still loads the service. Without all archives the files are removed.
 *
 * @param files - The directory of the service.
 * @param count - How many archives.
 */
async function fill(files: string, count: number): Promise<void> {
  const code = [
    "import os, sys",
    "from pathlib import Path",
    "from sc_neurocore.studio.app import create_app",
    "from sc_neurocore.studio.platform import JsonlAuditSink, write_studio_audit_quarantine_archive",
    "from sc_neurocore.studio.platform.settings import StudioRuntimeSettings",
    "def go_on():",
    "    if os.getppid() != int(sys.argv[4]): raise SystemExit('The test run is gone.')",
    "go_on()",
    "files, log = Path(sys.argv[1]), Path(sys.argv[1], 'audit.jsonl')",
    "log.write_text(sys.argv[3])",
    "manager = create_app(StudioRuntimeSettings(job_root_path=str(files / 'jobs'), audit_log_path=str(log))).state.studio_job_manager",
    "rows = JsonlAuditSink(log).export_quarantine(limit=3).to_public_dict()",
    "def write(context): return write_studio_audit_quarantine_archive(context, quarantine_export=rows).to_public_dict()",
    "for _ in range(int(sys.argv[2])):",
    "    go_on()",
    "    job = manager.submit(kind='evidence', owner='studio-audit-quarantine', request_id=None, task=write)",
    "    ended = manager.wait(job.job_id, float(sys.argv[5]))",
    "    if ended.status != 'completed': raise RuntimeError('An archive was not written.')",
    "manager.close()",
  ].join("\n");
  const repo = resolve(import.meta.dirname, "../../../..");
  const words = [files, String(count), `${legacy.join("\n")}\n`, String(process.pid), String(hostTime(120_000) / 1_000)];
  await promisify(execFile)(process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python", ["-c", code, ...words], {
    cwd: repo, timeout: hostTime(240_000), env: { ...process.env, PYTHONPATH: `${repo}/src:${repo}/bridge:${repo}`, PYTHONDONTWRITEBYTECODE: "1" },
  }).catch(async (error: unknown) => {
    await rm(files, { recursive: true });
    throw error;
  });
}

/**
 * The archive document of the newest archive as the service wrote it.
 *
 * @returns The text of the archive and of its manifest.
 */
async function documents(): Promise<{ archive: string; manifest: string }> {
  const [newest] = await kept();
  const jobs = join(server?.root ?? "", "jobs");
  const files = await readdir(jobs, { recursive: true });
  const read = async (name: string) => {
    const file = files.find((entry) => entry.includes(newest?.job_id ?? "none") && entry.endsWith(`evidence/audit-quarantine/${name}`));
    if (file === undefined) throw new Error(`The service wrote no ${name}.`);
    return readFile(join(jobs, file), "utf-8");
  };
  return { archive: await read("archive.json"), manifest: await read("manifest.json") };
}

describe("the audit archives", () => {
  it("say what was archived, checked, restored and purged, figure by figure", async () => {
    const none = {
      "Latest archive": "none", "Archived rows": "0", "Archive artefacts": "0", Reasons: "none", Retain: "0", "Prune candidates": "0",
      Skipped: "0", "Last purge": "none", Validation: "not checked", "Validation archive": "none", "Restore archive": "none",
      "Restore artefacts": "0", "Restore rows": "0", "Restore job": "none",
    };
    expect(figures()).toEqual(none);
    expect(section().querySelector(".admin-section-header span")?.textContent).toBe("0 archives");
    expect(rows()).toEqual([NO_PLAN]);

    type(LIMIT, "2");
    await archive(2);
    const [newest, older] = await kept();
    expect(sent().map((request) => request.body)).toEqual([{ limit: 2 }, { limit: 2 }]);
    const archived = { ...none, "Latest archive": newest?.archive_id, "Archived rows": "2", "Archive artefacts": "2" };
    expect(figures()).toEqual({ ...archived, Reasons: expect.stringMatching(/^[a-z_]+:2$/) as string });
    const { Reasons } = figures();

    await review("1");
    expect(section().querySelector(".admin-section-header span")?.textContent).toBe("2 archives");
    const planned = { ...archived, Reasons, Retain: "1", "Prune candidates": "1" };
    expect(figures()).toEqual(planned);
    expect(rows()).toEqual([["retain", newest], ["prune_candidate", older]].map(([disposition, entry]) => {
      const { archive_id, job_id, finished_at_utc, retained_event_count } = entry as NonNullable<typeof newest>;
      return `${disposition as string}${archive_id}${job_id} - 2 rows - ${retained_event_count} retained - ${String(finished_at_utc)}`;
    }));

    const written = await documents();
    type("Audit archive JSON", written.archive);
    type("Audit archive manifest JSON", written.manifest);
    await press(VALIDATE);
    expect(figures()).toEqual({ ...planned, Validation: "valid", "Validation archive": newest?.archive_id });
    await press(RESTORE);
    const known = new Set([newest?.job_id, older?.job_id]);
    const [restored] = (await fetchStudioJobs()).jobs.filter((job) => !known.has(job.job_id));
    // The check belonged to the archive before it was restored, so it goes.
    expect(figures()).toEqual({
      ...planned, "Restore archive": newest?.archive_id, "Restore artefacts": "2", "Restore rows": "2", "Restore job": restored?.job_id,
    });
    await press(PURGE);
    expect(figures()).toMatchObject({ Retain: "1", "Prune candidates": "0", "Last purge": "1 purged / 1 retained" });
    expect(warnings()).toEqual([]);
  });

  it("are listed so that a plan names every archive a purge would take, however many stay", async () => {
    await archive(9 - (await kept()).length);
    await review("7");
    const all = (await kept()).map((entry) => entry.archive_id);
    expect(all).toHaveLength(9);
    const listed = [...section().querySelectorAll(".admin-audit-row strong")].map((name) => name.textContent);
    expect(listed).toEqual([...all.slice(0, 5), ...all.slice(7)]);
    expect(named()).toEqual(all.slice(7));
    expect(section().textContent).toContain("Kept and not listed: 2");
    await review("4");
    expect(named()).toEqual(all.slice(4));
    expect(section().textContent).not.toContain("Kept and not listed");
  });

  it("are made up to a number of rows, which the browser holds between one and a thousand", async () => {
    type(LIMIT, "5000");
    button(CREATE).click();
    type(LIMIT, "0");
    button(CREATE).click();
    await dom.happyDOM.waitUntilComplete();
    expect(sent()).toEqual([]);
    for (const [typed, limit] of [["5000", 1000], ["0", 1], ["2.7", 2], ["1e400", 100], ["", 100]] as const) {
      requests.length = 0;
      type(LIMIT, typed);
      submitPast(LIMIT);
      await shows(() => sent().length > 0);
      await settled();
      expect(sent()).toEqual([{ call: `POST ${ARCHIVE}`, body: { limit } }]);
    }
  });
});

describe("a purge of archives", () => {
  it("takes what the reviewed plan names, and nothing once another number is typed", async () => {
    await archive(3);
    const entries = await kept();
    const all = entries.map((entry) => entry.archive_id);
    const plan = String(all.length - 1);
    await review(plan);
    expect(named()).toEqual(all.slice(-1));
    requests.length = 0;
    for (const typed of ["", "1", String(all.length)]) {
      type(RETAIN, typed);
      await shows(() => button(PURGE).disabled);
      expect(section().querySelector('[role="status"]')?.textContent).toBe(`The reviewed plan keeps the latest ${plan}. Review again before a purge.`);
    }
    // A script can submit the form of a locked button; what goes is still the plan's own number.
    type(RETAIN, "1");
    button(PURGE).form?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await shows(() => sent().length > 0);
    await settled();
    expect(sent()).toEqual([{ call: `POST ${ARCHIVE}/purge`, body: { retain_latest: all.length - 1, reviewed_job_ids: [entries.at(-1)?.job_id] } }]);
    expect((await kept()).map((entry) => entry.archive_id)).toEqual(all.slice(0, -1));
    expect(warnings()).toEqual([]);
  });

  it("leaves an archive alone that the page showed as kept, also when another one was made meanwhile", async () => {
    await archive(2);
    const entries = await kept();
    const all = entries.map((entry) => entry.archive_id);
    await review(String(all.length - 1));
    expect(named()).toEqual(all.slice(-1));
    // Another page makes an archive, of which this one hears nothing: by number alone, a purge would take two now.
    await createStudioAuditQuarantineArchive(1);
    requests.length = 0;
    await press(PURGE);
    expect(sent()).toEqual([{ call: `POST ${ARCHIVE}/purge`, body: { retain_latest: all.length - 1, reviewed_job_ids: [entries.at(-1)?.job_id] } }]);
    expect((await kept()).slice(1).map((entry) => entry.archive_id)).toEqual(all.slice(0, -1));
    expect(figures()).toMatchObject({ "Last purge": `1 purged / ${all.length} retained`, "Prune candidates": "1" });
    // The plan was read again: the archive the new one displaced is a candidate now, for the reader to see before the next purge.
    expect(named()).toEqual(all.slice(-2, -1));
    expect(warnings()).toEqual([]);
  });

  it("names an archive that was gone already, and takes the others", async () => {
    await archive(3);
    const entries = await kept();
    await review(String(entries.length - 2));
    const [one, oldest] = entries.slice(-2);
    // Another page is quicker with one of the two.
    await purgeStudioAuditQuarantineArchiveRetention(entries.length - 1, [oldest?.job_id ?? ""]);
    await press(PURGE);
    expect(warnings()).toEqual([`${String(oldest?.job_id)} was not purged. There is no such archive.`]);
    expect(figures()["Last purge"]).toBe(`1 purged / ${entries.length - 2} retained / 1 not purged`);
    const left = (await kept()).map((entry) => entry.job_id);
    expect(left).toEqual(entries.slice(0, -2).map((entry) => entry.job_id));
    expect(left).not.toContain(one?.job_id);
  });

  it("stops at an archive that the system does not let go of, and does not say that it is still there", async () => {
    await archive(4);
    const entries = await kept();
    await review(String(entries.length - 3));
    const [gone = "", broken = "", untried = ""] = entries.slice(-3).map((entry) => entry.job_id);
    const jobs = join(server?.root ?? "", "jobs");
    await chmod(join(jobs, broken, "evidence"), 0o500);
    try {
      await press(PURGE);
      expect(warnings()).toEqual([
        `The purge of ${broken} ended with an error. The system refused a file operation during its removal, so it can be gone in whole or in part. The log of Studio has the error.`,
        `${untried} was not purged. The purge had stopped before it came to this archive.`,
      ]);
      expect(figures()["Last purge"]).toBe(`1 purged / ${entries.length - 2} retained / 1 not purged / 1 ended with an error`);
      const left = entries.map((entry) => entry.job_id).filter((id) => id !== gone && id !== broken);
      expect((await kept()).map((entry) => entry.job_id)).toEqual(left);
    } finally {
      // The purge moves the folder aside before it empties it; with the right back, the service's files can go.
      for (const folder of [broken, `.purge-${broken}`]) await chmod(join(jobs, folder, "evidence"), 0o700).catch(() => undefined);
    }
  });

  it("takes a thousand archives at once at most, the oldest ones, and leaves the rest to the next purge", async () => {
    const files = await mkdtemp(join(tmpdir(), "candidate-ui-"));
    await fill(files, 1002);
    const full = await startCandidateTestServer(password, ["studio.admin"], "host", undefined, undefined, files);
    try {
      root.unmount();
      await open(full.origin);
      await review("1");
      const entries = await kept();
      const [newest, second, ...oldest] = entries;
      expect(oldest).toHaveLength(1000);
      expect(oldest.every((entry) => String(entry.finished_at_utc) <= String(second?.finished_at_utc))).toBe(true);
      expect(named()).toEqual(entries.slice(1).map((entry) => entry.archive_id));
      expect(section().textContent).toContain("One purge takes the 1000 oldest of the 1001 candidates.");

      requests.length = 0;
      await press(PURGE);

      expect(sent()).toEqual([{ call: `POST ${ARCHIVE}/purge`, body: { retain_latest: 1, reviewed_job_ids: oldest.map((entry) => entry.job_id) } }]);
      expect(warnings()).toEqual([]);
      expect(figures()).toMatchObject({ "Last purge": "1000 purged / 2 retained", "Prune candidates": "1" });
      expect((await kept()).map((entry) => entry.job_id)).toEqual([newest?.job_id, second?.job_id]);
      expect((await readdir(join(files, "jobs"))).filter((name) => name.startsWith("sj_")).sort()).toEqual([newest?.job_id, second?.job_id].sort());
      // The plan was read again and names the one that is left for the next purge.
      expect(named()).toEqual([second?.archive_id]);
      expect(section().textContent).not.toContain("One purge takes");
      await press(PURGE);
      expect(figures()).toMatchObject({ "Last purge": "1 purged / 1 retained", "Prune candidates": "0" });
      expect((await kept()).map((entry) => entry.job_id)).toEqual([newest?.job_id]);
    } finally { await full.stop(); }
  });

  it("is open again when the plan's number is, and closed when the plan takes nothing", async () => {
    await archive(2);
    const count = (await kept()).length;
    await review(String(count - 1));
    type(RETAIN, "1000");
    await shows(() => button(PURGE).disabled);
    type(RETAIN, String(count - 1));
    await shows(() => !button(PURGE).disabled);
    expect(section().querySelector('[role="status"]')).toBeNull();
    await review(String(count));
    expect(button(PURGE).disabled).toBe(true);
    type(RETAIN, "1");
    // The page draws in order: once it shows what a later press has brought, it has followed the typing too.
    button(VALIDATE).click();
    await shows(() => warnings().includes("Audit archive JSON is required"));
    expect(section().querySelector('[role="status"]')).toBeNull();
  });

  it("waits for a new review once another archive was made, since it would take one the page did not name", async () => {
    await archive(2);
    const all = (await kept()).map((entry) => entry.archive_id);
    await review(String(all.length - 1));
    expect(named()).toEqual(all.slice(-1));
    await archive(1);
    expect(button(PURGE).disabled).toBe(true);
    expect(rows()).toEqual([NO_PLAN]);
    await review(String(all.length - 1));
    expect(named()).toEqual(all.slice(-2));
    expect(button(PURGE).disabled).toBe(false);
  });

  it.each([["a purge", PURGE], ["a new archive", CREATE]])("waits for a new review when nobody knows whether %s was made", async (_what, name) => {
    await archive(2);
    await review("1");
    expect(named()).not.toEqual([]);
    // Another page of the same person signs out, so the service refuses what this page asks for next.
    await logoutStudioBrowserUser();
    await press(name);
    expect(warnings()[0]).toMatch(/\S/);
    expect(rows()).toEqual([NO_PLAN]);
    expect(button(PURGE).disabled).toBe(true);
  });

  it("is reviewed for the number that was typed, held between one and a thousand, or for the one before when it was emptied", async () => {
    expect(field(RETAIN).value).toBe("10");
    for (const [typed, latest] of [["7", 7], ["", 7], ["5000", 1000], ["0", 1]] as const) {
      requests.length = 0;
      type(RETAIN, typed);
      submitPast(RETAIN);
      await shows(() => requests.length > 0);
      await settled();
      expect(requests.map((request) => request.call)).toEqual([`GET ${ARCHIVE}/retention?retain_latest=${latest}`]);
      expect(field(RETAIN).value).toBe(String(latest));
    }
  });
});

describe("an archive to check or restore", () => {
  it.each([
    ["", "Audit archive JSON is required"],
    ["   ", "Audit archive JSON is required"],
    ["{not json", "Audit archive JSON must be valid JSON"],
    ["[1, 2]", "Audit archive JSON must be a JSON object"],
    ["null", "Audit archive JSON must be a JSON object"],
    ["3", "Audit archive JSON must be a JSON object"],
  ])("is not sent when it reads %j, and the page names the field", async (typed, message) => {
    const waiting = { timeout: hostTime(120_000), interval: 20 };
    for (const name of [VALIDATE, RESTORE]) {
      type("Audit archive JSON", "{}");
      type("Audit archive manifest JSON", "[]");
      button(name).click();
      await expect.poll(warnings, waiting).toEqual(["Audit archive manifest JSON must be a JSON object"]);
      type("Audit archive JSON", typed);
      button(name).click();
      await expect.poll(warnings, waiting).toEqual([message]);
    }
    await dom.happyDOM.waitUntilComplete();
    expect(requests).toEqual([]);
  });

  it("goes out as it was pasted, with or without its manifest, and an older message goes", async () => {
    await archive(1);
    const written = await documents();
    button(VALIDATE).click();
    await shows(() => warnings().length === 1);
    requests.length = 0;
    type("Audit archive JSON", ` ${written.archive} `);
    await press(VALIDATE);
    expect(warnings()).toEqual([]);
    type("Audit archive manifest JSON", written.manifest);
    await press(RESTORE);
    const pasted = JSON.parse(written.archive) as unknown;
    expect(sent()).toEqual([
      { call: `POST ${ARCHIVE}/validate`, body: { archive: pasted, manifest: null } },
      { call: `POST ${ARCHIVE}/restore`, body: { archive: pasted, manifest: JSON.parse(written.manifest) as unknown } },
    ]);
    expect(get().auditArchiveRestore?.job_id).toMatch(/\S/);
  });

  it("that was changed is called invalid with the service's reasons, and restoring it is refused", async () => {
    await archive(1);
    const written = await documents();
    type("Audit archive JSON", written.archive.replace(/"archive_id": ?"[^"]+"/, '"archive_id": "another"'));
    type("Audit archive manifest JSON", written.manifest);
    await press(VALIDATE);
    expect(figures()).toMatchObject({ Validation: "invalid", "Validation archive": "another" });
    expect(warnings()).toEqual(["The manifest belongs to another archive."]);
    await press(RESTORE);
    // The refusal of the restore stands above what the check has found.
    expect(warnings()).toEqual(["The manifest belongs to another archive.", "The manifest belongs to another archive."]);
    expect(figures()["Restore job"]).toBe("none");
  });

  it("shows a warning of the check beside its errors", () => {
    // The answer has a place for warnings, but the service has none to give yet: validate_studio_audit_quarantine_archive
    // never fills it, so no real answer brings one. The nearest real case is the one above, with an error.
    const { auditArchive: archiveModel } = buildAdminShellModel({ ...initial, auditArchiveValidation: null });
    root.render(
      <AdminAuditArchiveSection
        archive={{ ...archiveModel, validationWarnings: "one row skipped" }} auditLoading={false}
        onCreateAuditArchive={get().createAuditQuarantineArchive} onLoadAuditArchiveRetention={get().loadAuditQuarantineArchiveRetention}
        onPurgeAuditArchiveRetention={get().purgeAuditQuarantineArchiveRetention} onRestoreAuditArchive={get().restoreAuditQuarantineArchive}
        onValidateAuditArchive={get().validateAuditQuarantineArchive}
      />,
    );
    return expect.poll(warnings).toEqual(["one row skipped"]);
  });
});

it("every control is locked while a request is on its way, and a form a script submits then sends the numbers it stood for", async () => {
  await archive(1);
  await review("5");
  const earlier = new Set((await kept()).map((entry) => entry.job_id));
  requests.length = 0;
  let release: () => void = () => undefined;
  held = { path: ARCHIVE, until: new Promise((resolve) => { release = resolve; }) };
  try {
    button(CREATE).click();
    await shows(() => held === null && button(CREATE).disabled);
    const controls = [...section().querySelectorAll<HTMLInputElement | HTMLTextAreaElement | HTMLButtonElement>("input, textarea, button")];
    expect(controls).toHaveLength(9);
    expect(controls.filter((control) => !control.disabled)).toEqual([]);
    requests.length = 0;
    submitPast(LIMIT);
    submitPast(RETAIN);
    await shows(() => requests.length >= 2);
  } finally {
    release();
  }
  expect(requests.map((request) => [request.call, request.body])).toEqual(expect.arrayContaining([
    [`POST ${ARCHIVE}`, { limit: 100 }], [`GET ${ARCHIVE}/retention?retain_latest=10`, null],
  ]));
  // A retention read can unlock the form before either archive has finished its own refresh.
  await shows(() => requests.filter(({ call }) => call === "GET /api/studio/jobs").length === 2);
  await dom.happyDOM.waitUntilComplete();
  await settled();
  const created = (await kept()).filter((entry) => !earlier.has(entry.job_id));
  expect(created).toHaveLength(2);
  const completed = get().jobRecords.filter((job) => job.status === "completed").map((job) => job.job_id);
  expect(completed).toEqual(expect.arrayContaining(created.map((entry) => entry.job_id)));
  expect(warnings()).toEqual([]);
});
